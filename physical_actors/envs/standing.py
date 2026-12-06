"""Batched Genesis humanoid with the RSL-RL 6 VecEnv interface."""

from dataclasses import asdict, replace
from math import ceil, isfinite, pi, radians
from random import Random

import genesis as gs
from genesis.utils.geom import inv_quat, transform_by_quat, transform_quat_by_quat
from rsl_rl.env import VecEnv
from tensordict import TensorDict
import torch

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.actors.humanoid.genesis import (
    HumanoidLinks, build_grounded_humanoid, joint_qpos_indices, motor_dofs, set_motor_parameters,
)
from physical_actors.actors.humanoid.rig import humanoid_v0
from physical_actors.envs.disturbance import apply_link_forces
from physical_actors.tasks import locomotion, step_stop
from physical_actors.tasks.standing import (
    DOMAIN_RANGES, FOOT_CONTACT_FLIP_PROBABILITY, OBSERVATION_NOISE, REWARD_WEIGHTS,
    LEGACY_SETTLING_RAMP,
    START_SPEED_LIMIT, START_STAGES, StandingConfig, standing_terms,
)


def _pack_observations(terms, values):
    return torch.cat([values[name] if scale == 1 else values[name] * scale
                      for name, _, _, _, scale in terms], dim=1)


LIMB_HEADING_MIN_PROJECTION = 0.1
WIDE_LEG_ACTION_ANCHOR = 0.75


def _pelvis_yaw_axes(quat, local_axes):
    axes = transform_by_quat(local_axes.expand(quat.shape[0], -1, -1), quat[:, None])
    right, forward = axes[..., :2].unbind(dim=1)
    forward_length = forward.norm(dim=1, keepdim=True)
    fallback = torch.stack((-right[:, 1], right[:, 0]), dim=1)
    heading = torch.where(forward_length >= LIMB_HEADING_MIN_PROJECTION, forward, fallback)
    forward = heading / heading.norm(dim=1, keepdim=True).clamp_min(1e-6)
    right = torch.stack((forward[:, 1], -forward[:, 0]), dim=1)
    return right, forward


class StandingEnv(VecEnv):
    """Flat-ground task. Genesis must be initialized before construction."""

    def __init__(self, cfg: StandingConfig, *, initial_yaw=None, start_stage=0, pose_bank_seed=None,
                 trial_seeds=None, trial_count=None, viewer_options=None, observation_noise_trial=None,
                 batch_dofs_info=False, actor_link_contacts=False, recovery_observations=False,
                 limb_observations=False, wide_leg_targets=False):
        if cfg.rig == AMP_RIG and not cfg.directional_action_scale:
            cfg = replace(cfg, directional_action_scale=True)
        if cfg.num_envs < 1 or not isfinite(cfg.illegal_contact_seconds) or cfg.illegal_contact_seconds <= 0:
            raise ValueError("positive batch size, timing and decimation are required")
        self.dt, self.max_episode_length = cfg.episode_timing()
        if not 0 <= start_stage < len(START_STAGES):
            raise ValueError("invalid standing reset stage")
        if not isfinite(cfg.horizontal_speed_penalty) or cfg.horizontal_speed_penalty < 0:
            raise ValueError("horizontal speed penalty must be finite and nonnegative")
        if not isfinite(cfg.settling_reward_weight) or cfg.settling_reward_weight < 0:
            raise ValueError("settling reward weight must be finite and nonnegative")
        if cfg.sustained_settling and not cfg.settling_reward_weight:
            raise ValueError("sustained settling requires a positive settling reward weight")
        if not 0 <= cfg.nominal_start_fraction <= 1 or (cfg.nominal_start_fraction and not cfg.perturbed_starts):
            raise ValueError("nominal start fraction must be in [0, 1] and requires perturbed starts when enabled")
        if any(not isfinite(value) or value <= 0 for value in
               (cfg.settling_speed_mps, cfg.settling_tilt_deg, cfg.settling_window_s)):
            raise ValueError("settling speed, tilt and duration must be finite and positive")
        self.cfg = cfg
        self.wide_leg_targets = wide_leg_targets
        self.device = gs.device
        self.num_envs = cfg.num_envs
        if cfg.step_and_stop and not cfg.forward_commands:
            raise ValueError("step-and-stop requires forward commands")
        if cfg.two_step and not cfg.step_and_stop:
            raise ValueError("two-step requires step-and-stop")
        if cfg.forward_commands:
            task_module = step_stop if cfg.step_and_stop else locomotion
            command_options = {"steps": 2} if cfg.two_step else {}
            command_contract = task_module.command_contract(self.dt, self.max_episode_length, **command_options)
            if cfg.horizontal_speed_penalty or cfg.settling_reward_weight:
                raise ValueError("forward commands require the locomotion reward without extra standing bonuses")
        self.push_rng = None
        if cfg.push_schedule is not None:
            self.push_steps = cfg.push_schedule.control_steps(self.dt, self.max_episode_length)
            seed = torch.initial_seed() if pose_bank_seed is None else pose_bank_seed
            self.push_rng = torch.Generator(device=self.device).manual_seed(Random(f"push:{seed}").getrandbits(63))
            self.next_push_step = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
            self.push_impulse_per_mass = torch.zeros((self.num_envs, 3), device=self.device)
            self.pushes_applied = 0
        self.illegal_contact_steps = ceil(cfg.illegal_contact_seconds / self.dt)
        sim = gs.options.SimOptions(dt=cfg.physics_dt)
        self.scene, self.ground, self.robot, metadata, rig_hash = build_grounded_humanoid(
            cfg.num_envs, sim, gs.options.RigidOptions(
                enable_self_collision=True, batch_dofs_info=cfg.domain_randomization or batch_dofs_info,
                batch_links_info=cfg.domain_randomization,
            ), viewer_options=viewer_options, rig=cfg.rig,
        )

        joints = metadata["joints"]
        semantics = metadata["semantics"]
        self.num_actions = len(joints)
        self.dofs = motor_dofs(self.robot, joints)
        self.links = HumanoidLinks(self.robot, semantics)
        self.root = self.links.root.idx_local
        self.torso = self.links.torso
        self.head = self.links.head
        self.feet = self.links.feet
        self.nonfeet = self.links.nonfeet
        self.n_links = len(self.links.names)
        self.mass_kg = metadata["mass_kg"]
        self.weight_n = self.mass_kg * abs(sim.gravity[2])

        def joint_values(key):
            return torch.tensor([joint[key] for joint in joints], device=self.device)

        self.neutral = joint_values("neutral")
        if "soles" in metadata:
            soles = metadata["soles"]
            forearm_tips = metadata["forearm_tips"]
        else:
            bodies = {body.name: body for body in humanoid_v0()}
            soles = {name: (bodies[name].offset, bodies[name].size) for name in semantics["feet"]}
            forearm_tips = {}
            for name in ("lower_arm_l", "lower_arm_r"):
                body = bodies[name]
                x, y, z = body.offset
                forearm_tips[name] = x, y, z - body.size[1]
        self.foot_offsets = self.neutral.new_tensor([soles[name][0] for name in semantics["feet"]])
        self.foot_half_extents = self.neutral.new_tensor([soles[name][1] for name in semantics["feet"]])
        self.action_scale = joint_values("action_scale")
        self.low, self.high = joint_values("limits").unbind(dim=1)
        self.caps = joint_values("torque_cap")
        if not isfinite(cfg.action_margin_rad) or cfg.action_margin_rad < 0 or (
            (self.low + cfg.action_margin_rad > self.neutral)
            | (self.high - cfg.action_margin_rad < self.neutral)
        ).any():
            raise ValueError("joint limit margin must leave every neutral target reachable")
        action = {"mode": "offset_from_neutral", "clip": 1.0, "margin_rad": cfg.action_margin_rad}
        task = asdict(cfg)
        if cfg.rig == "humanoid_v0":
            del task["rig"]
        for option in ("perturbed_starts", "observation_noise", "domain_randomization", "nominal_start_fraction",
                       "push_schedule", "forward_commands", "step_and_stop", "two_step"):
            if not task[option]:
                del task[option]
        if cfg.push_schedule is not None and cfg.push_schedule.heading_deg is None:
            del task["push_schedule"]["heading_deg"]
        self.reward_weights = dict(REWARD_WEIGHTS)
        if cfg.forward_commands:
            self.reward_weights.update(task_module.REWARD_WEIGHTS)
        if cfg.horizontal_speed_penalty:
            self.reward_weights["pelvis_horizontal_speed"] = -cfg.horizontal_speed_penalty
        else:
            del task["horizontal_speed_penalty"]
        if cfg.settling_reward_weight:
            self.reward_weights["settling"] = cfg.settling_reward_weight
        else:
            del task["settling_reward_weight"]
        if not cfg.sustained_settling:
            del task["sustained_settling"]
            for field in LEGACY_SETTLING_RAMP:
                del task[field]
        if cfg.directional_action_scale:
            self.negative_scale = ((self.neutral - self.low) / 2).clamp(max=0.4)
            self.positive_scale = ((self.high - self.neutral) / 2).clamp(max=0.4)
            action.update(mode="directional_offset_from_neutral",
                          negative_scale_rad=self.negative_scale.tolist(),
                          positive_scale_rad=self.positive_scale.tolist())
        else:
            self.negative_scale = self.positive_scale = self.action_scale
            # Preserve the contract hash of the original symmetric mapping.
            del task["directional_action_scale"]
        names = [joint["name"] for joint in joints]
        self.leg_joints = [i for i, name in enumerate(names) if name.startswith(("thigh_", "shin_", "foot_"))]
        original_limits = torch.stack([self._position_targets(sign * torch.ones_like(self.neutral),
                                                              wide_leg_targets=False) for sign in (-1, 1)])
        wide_limits = original_limits.clone()
        for i in self.leg_joints:
            name = names[i]
            if name.startswith("shin_"):
                wide_limits[0, i] = self.neutral[i] - 0.40
            else:
                extent = 0.50 if name.startswith("thigh_") and name.endswith("_x") else 0.32
                wide_limits[:, i] = self.neutral[i] + self.neutral.new_tensor([-extent, extent])
        wide_limits[0] = torch.minimum(wide_limits[0], original_limits[0])
        wide_limits[1] = torch.maximum(wide_limits[1], original_limits[1])
        self.wide_leg_limits = wide_limits.clamp(self.low + cfg.action_margin_rad, self.high - cfg.action_margin_rad)
        self.wide_leg_extension = self.wide_leg_limits - original_limits
        self.pose_weight = torch.tensor([
            0.3 if joint["body"] == semantics["head"] or "_arm_" in joint["body"] else 1.0
            for joint in joints
        ], device=self.device)
        self.kp = joint_values("kp")
        self.kd = joint_values("kd")
        if cfg.domain_randomization:
            self.domain = torch.empty((self.num_envs, len(DOMAIN_RANGES)), device=self.device)
            self.domain_low, self.domain_high = self.domain.new_tensor(list(DOMAIN_RANGES.values())).unbind(1)
            self.realized_caps = self.domain.new_empty((self.num_envs, self.num_actions))
            # Genesis takes the maximum coefficient of the two contacting geoms.
            self.ground.set_friction(1.0)
            self.robot.set_friction(1.0)
        else:
            set_motor_parameters(self.robot, self.dofs, self.kp, self.kd, self.caps)
            self.realized_caps = self.caps
        self.reset_qpos = self.robot.get_qpos()[0].clone()
        self.joint_qpos = joint_qpos_indices(self.robot, joints)
        self.reset_qpos[self.joint_qpos] = self.neutral
        root_joint = self.links.root.joints[0]
        root_dof = root_joint.dof_start - self.robot.dof_start
        self.root_dofs = list(range(root_dof, root_dof + 6))
        self.nominal_height = self.reset_qpos[2].item()
        self.reset_qpos[2] += cfg.reset_clearance_m
        self.previous_action = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        if cfg.forward_commands:
            self.commands = self.neutral.new_zeros((self.num_envs, 3))
            self.forward_speed = self.neutral.new_zeros(self.num_envs)
            self.move_steps = torch.zeros((self.num_envs, 2), dtype=torch.long, device=self.device)
            if cfg.step_and_stop:
                self.step_tracker = step_stop.StepTracker(self.neutral, self.num_envs, self.dt,
                                                           steps=command_contract.get("required_steps", 1))
                self.step_heading = self.neutral.new_zeros((self.num_envs, 2))
            else:
                self.foot_air_time = self.neutral.new_zeros((self.num_envs, len(self.feet)))
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.illegal_contact_count = torch.zeros_like(self.episode_length_buf)
        if cfg.sustained_settling:
            self.quiet_steps = torch.zeros_like(self.episode_length_buf)
            self.settling_window_steps = ceil(cfg.settling_window_s / self.dt)
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.term_sums = torch.zeros((self.num_envs, len(self.reward_weights)), device=self.device)
        self.gravity_dir = torch.tensor([0., 0., -1.], device=self.device)
        self.noise_rng = None
        self.noise_batch_size = self.num_envs
        self.noise_rows = slice(self.num_envs)
        if trial_seeds is not None:
            if len(trial_seeds) != self.num_envs or trial_count is None or trial_count < self.num_envs:
                raise ValueError("evaluation requires one trial seed per environment and a fixed split size")
            self.noise_batch_size = trial_count
            if cfg.observation_noise:
                self.noise_rng = torch.Generator(device=self.device)
        command_term = (locomotion.VELOCITY_COMMAND_OBSERVATION if cfg.forward_commands
                        else locomotion.STANDING_COMMAND_OBSERVATION)
        self.command_observation = command_term[0]
        self.contract = {
            "contract_version": 1, "actor": cfg.rig, "mjcf_sha256": rig_hash,
            "frame": metadata["frame"], "physics_dt": cfg.physics_dt,
            "decimation": cfg.decimation, "solver_substeps": sim.substeps,
            "joints": joints, "links": self.links.names, "semantics": semantics,
            "action": action,
            "obs_actor": [
                ["root_angular_velocity", 3, "root", "rad/s", 0.25],
                ["gravity_direction", 3, "root", "unit vector", 1.0],
                ["root_linear_velocity", 3, "root", "m/s", 2.0],
                command_term.copy(),
                ["joint_position_offset", self.num_actions, "joint", "rad", 1.0],
                ["joint_velocity", self.num_actions, "joint", "rad/s", 0.05],
                ["previous_clipped_action", self.num_actions, "joint", "unitless", 1.0],
                ["foot_contact", len(self.feet), "ground", "flag", 1.0],
            ],
            "obs_critic_extra": [
                ["root_height", 1, "world", "m", 1.0],
                ["root_linear_velocity", 3, "world", "m/s", 1.0],
                ["mean_foot_ground_force", 3 * len(self.feet), "world", "N", 1 / self.weight_n],
            ],
            "obs_term_fields": ["name", "dim", "frame", "unit_before_scaling", "scale"],
            "noise": False, "task": task, "reward_weights": self.reward_weights,
        }
        if self.wide_leg_targets:
            self.contract["wide_leg_targets"] = self.wide_leg_target_contract()
        link_contact_group = "obs_actor" if actor_link_contacts else "obs_critic_extra"
        self.contract[link_contact_group].append(["link_ground_contact", self.n_links, "ground", "flag", 1.0])
        self.recovery_observations = recovery_observations
        if recovery_observations:
            self.contract["obs_recovery"] = [
                ["link_ground_contact", self.n_links, "ground", "flag", 1.0],
                ["mean_upward_foot_load", len(self.feet), "world", "body weights", 1.0],
                ["pelvis_chest_clearance", 2, "world Z above plane", "m", 1.0],
                ["ground_up", 3, "chest", "unit vector", 1.0],
            ]
        self.limb_observations = limb_observations
        if limb_observations:
            forearms = ("lower_arm_l", "lower_arm_r")
            names = [*semantics["feet"], *forearms]
            self.limb_links = [self.robot.get_link(name).idx_local for name in names]
            offsets = [*(soles[name][0] for name in semantics["feet"]),
                       *(forearm_tips[name] for name in forearms)]
            self.limb_offsets = self.neutral.new_tensor(offsets)
            self.limb_heading_axes = self.neutral.new_tensor([[1., 0., 0.], [0., 1., 0.]])
            self.contract["obs_limbs"] = {
                "version": 1,
                "points": [{"link": name, "link_local_offset_m": list(offset)}
                           for name, offset in zip(names, offsets, strict=True)],
                "axes": ["right", "forward", "world_up"],
                "heading": "project pelvis +Y; below min_projection rotate projected pelvis +X toward +Y by 90 degrees",
                "min_projection": LIMB_HEADING_MIN_PROJECTION,
                "terms": [
                    ["point_position_relative_to_pelvis_origin", 3 * len(names), "pelvis yaw", "m", 1.0],
                    ["world_point_velocity", 3 * len(names), "pelvis yaw", "m/s", 1.0],
                ],
            }
        if cfg.forward_commands:
            self.contract["locomotion"] = command_contract
        if initial_yaw is not None:
            initial_yaw = torch.as_tensor(initial_yaw, dtype=self.reset_qpos.dtype, device=self.device)
            if initial_yaw.shape != (self.num_envs,) or not torch.isfinite(initial_yaw).all():
                raise ValueError("initial_yaw must contain one finite angle per environment")
        self.nominal_start_rng = None
        if cfg.perturbed_starts:
            self.start_stage = start_stage
            bank_seed = torch.initial_seed() if pose_bank_seed is None else pose_bank_seed
            if cfg.nominal_start_fraction:
                seed = Random(f"nominal:{bank_seed}").getrandbits(63)
                self.nominal_start_rng = torch.Generator(device=self.device).manual_seed(seed)
            if trial_seeds is None:
                self.reset_poses = self._build_reset_poses(bank_seed)
            else:
                self.reset_poses = {start_stage: self._build_trial_poses(trial_seeds, start_stage)}
            self.contract["reset_perturbations"] = {
                "stages_joint_rad_and_tilt_deg": START_STAGES,
                "root_linear_speed_limit_mps": START_SPEED_LIMIT,
                "root_angular_speed_limit_radps": START_SPEED_LIMIT,
                "pose_sampling": "collision-filtered bank per stage",
                "bank_seed_source": "run or scenario seed", "bank_size_per_stage": "num_envs",
                "fixed_yaw_pose_sampling": "one bank entry per environment",
            }
        if cfg.observation_noise:
            self.contract["noise"] = {
                "uniform_half_width_before_scaling": OBSERVATION_NOISE,
                "contact_flip_probability": FOOT_CONTACT_FLIP_PROBABILITY,
            }
            actor_terms = self.contract["obs_actor"]
            self.noise_scale = self.neutral.new_tensor([
                OBSERVATION_NOISE.get(name, 0) * scale
                for name, dim, _, _, scale in actor_terms
                for _ in range(dim)
            ])
            offset = 0
            for name, dim, *_ in actor_terms:
                if name == "foot_contact":
                    self.contact_observation = slice(offset, offset + dim)
                    break
                offset += dim
        if cfg.domain_randomization:
            self.contract["domain_randomization"] = DOMAIN_RANGES
            self.contract["obs_critic_extra"] += [
                [name, 1, "environment", "steps" if name == "action_delay_steps" else "unitless", 1.0]
                for name in DOMAIN_RANGES
            ]
        if cfg.perturbed_starts or cfg.observation_noise or cfg.domain_randomization:
            self.contract["contract_version"] = 2
        self._reset_all(self._reset_standing, yaw=initial_yaw, trial_seeds=trial_seeds,
                        observation_noise_trial=observation_noise_trial)

    def reset_all(self, *, yaw=None, trial_seeds=None, observation_noise_trial=None):
        self._reset_all(self._reset, yaw=yaw, trial_seeds=trial_seeds, observation_noise_trial=observation_noise_trial)

    def _reset_all(self, reset, *, yaw, trial_seeds, observation_noise_trial):
        if self.noise_rng is not None and trial_seeds is not None:
            first_seed, row = (trial_seeds[0], 0) if observation_noise_trial is None else observation_noise_trial
            if not 0 <= row <= self.noise_batch_size - self.num_envs:
                raise ValueError("observation noise rows must fit in the evaluation split")
            self.noise_rng.manual_seed(first_seed + 1)
            self.noise_rows = slice(row, row + self.num_envs)
        reset(torch.arange(self.num_envs, device=self.device), yaw=yaw, trial_seeds=trial_seeds)
        self.observations = self._with_observation_noise(self._observations(
            torch.zeros((self.num_envs, self.n_links, 3), device=self.device),
            torch.zeros((self.num_envs, self.n_links), dtype=torch.bool, device=self.device),
        ))

    def restart_trial(self, seed, yaw, *, observation_noise_trial=None):
        """Rewind the single-environment simulator and prepare the selected evaluation start."""
        if self.num_envs != 1:
            raise ValueError("trial restart requires one environment")
        self.scene.reset()
        if self.cfg.perturbed_starts:
            self.reset_poses[self.start_stage] = self._build_trial_poses([seed], self.start_stage)
        if self.push_rng is not None:
            self.push_rng.manual_seed(Random(f"push:{seed}").getrandbits(63))
        self.reset_all(yaw=self.reset_qpos.new_tensor([yaw]), trial_seeds=[seed],
                       observation_noise_trial=observation_noise_trial)

    def _build_reset_poses(self, seed):
        """Screen poses before rollouts so collision detection never touches live neighbors."""
        rng = torch.Generator(device=self.device).manual_seed(seed)
        n = self.num_envs
        banks = []
        for joint_rad, tilt_deg in START_STAGES:
            low = (self.low + self.cfg.action_margin_rad).clamp(min=-joint_rad)
            high = (self.high - self.cfg.action_margin_rad).clamp(max=joint_rad)
            accepted = []
            remaining = n
            for _ in range(64):
                pose = self.reset_qpos.repeat(n, 1)
                pose[:, self.joint_qpos] = low + torch.rand(
                    (n, self.num_actions), device=self.device, generator=rng
                ) * (high - low)
                axis = torch.rand(n, device=self.device, generator=rng) * (2 * pi)
                half_tilt = torch.rand(n, device=self.device, generator=rng) * (radians(tilt_deg) / 2)
                collided = self._screen_reset_poses(pose, axis, half_tilt)
                valid = pose[~collided][:remaining]
                accepted.append(valid)
                remaining -= len(valid)
                if remaining == 0:
                    break
            if remaining:
                raise RuntimeError(f"could not construct {n} collision-free standing poses at stage {tilt_deg} degrees")
            banks.append(torch.cat(accepted))
        return banks

    def _screen_reset_poses(self, pose, axis, half_tilt):
        pose[:, 3] = half_tilt.cos()
        pose[:, 4] = axis.cos() * half_tilt.sin()
        pose[:, 5] = axis.sin() * half_tilt.sin()
        pose[:, 6] = 0
        self.robot.set_qpos(pose, zero_velocity=True)
        lowest = self.robot.get_AABB(allow_fast_approx=True)[:, 0, 2]
        pose[:, 2] += self.cfg.reset_clearance_m - lowest
        self.robot.set_qpos(pose, zero_velocity=True)
        # Genesis runs detection for the full batch. Read the batched contact results.
        self.robot.detect_collision()
        return self.robot.get_contacts(is_padded=True)["valid_mask"].any(dim=1)

    def _build_trial_poses(self, seeds, stage):
        joint_rad, tilt_deg = START_STAGES[stage]
        low = (self.low + self.cfg.action_margin_rad).clamp(min=-joint_rad)
        high = (self.high - self.cfg.action_margin_rad).clamp(max=joint_rad)
        streams = [Random(f"pose:{seed}") for seed in seeds]
        poses = self.reset_qpos.repeat(self.num_envs, 1)
        pending = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        for _ in range(64):
            pose = self.reset_qpos.repeat(self.num_envs, 1)
            samples = pose.new_tensor([[rng.random() for _ in range(self.num_actions + 2)] for rng in streams])
            pose[:, self.joint_qpos] = low + samples[:, :-2] * (high - low)
            collided = self._screen_reset_poses(pose, samples[:, -2] * (2 * pi),
                                                samples[:, -1] * (radians(tilt_deg) / 2))
            accepted = pending & ~collided
            poses[accepted] = pose[accepted]
            pending &= collided
            if not pending.any():
                return poses
        failed = [seed for seed, remaining in zip(seeds, pending.tolist()) if remaining]
        raise RuntimeError(f"could not construct collision-free starts for trials {failed}")

    def _randomize_domain(self, ids, streams):
        if streams is None:
            samples = torch.rand((ids.numel(), len(DOMAIN_RANGES)), device=self.device)
        else:
            samples = self.domain.new_tensor([[rng.random() for _ in DOMAIN_RANGES] for rng in streams])
        params = self.domain_low + samples * (self.domain_high - self.domain_low)
        params[:, -1] = (params[:, -1] >= 0.5).float()
        self.domain[ids] = params
        friction, mass, kp, kd, torque, _ = params.T
        self.ground.set_friction_ratio(friction[:, None], envs_idx=ids)
        self.robot.set_friction_ratio(friction[:, None].expand(-1, self.n_links), envs_idx=ids)
        self.robot.set_mass(mass * self.mass_kg, envs_idx=ids)
        caps = torque[:, None] * self.caps
        set_motor_parameters(self.robot, self.dofs, kp[:, None] * self.kp, kd[:, None] * self.kd, caps, envs_idx=ids)
        self.realized_caps[ids] = caps

    def _reset_standing(self, ids, *, yaw=None, trial_seeds=None):
        if not ids.numel():
            return
        half_yaw = (torch.rand(ids.numel(), device=self.device) - 0.5) * pi if yaw is None else yaw / 2
        zero = torch.zeros_like(half_yaw)
        orientation = torch.stack((half_yaw.cos(), zero, zero, half_yaw.sin()), dim=1)
        if self.cfg.perturbed_starts:
            candidates = self.reset_poses[self.start_stage]
            poses = ids if yaw is not None or trial_seeds is not None else torch.randint(
                len(candidates), (ids.numel(),), device=self.device
            )
            qpos = candidates[poses]
            qpos[:, 3:7] = transform_quat_by_quat(qpos[:, 3:7], orientation)
            fraction = self.cfg.nominal_start_fraction
            if fraction:
                if trial_seeds is None:
                    nominal = torch.rand(ids.numel(), device=self.device, generator=self.nominal_start_rng) < fraction
                else:
                    nominal = torch.tensor([Random(f"nominal:{seed}").random() < fraction for seed in trial_seeds],
                                           device=self.device)
                neutral = self.reset_qpos.expand_as(qpos).clone()
                neutral[:, 3:7] = orientation
                qpos = torch.where(nominal[:, None], neutral, qpos)
        else:
            qpos = self.reset_qpos.repeat(ids.numel(), 1)
            qpos[:, 3:7] = orientation
        streams = None if trial_seeds is None else [Random(f"reset:{seed}") for seed in trial_seeds]
        if self.cfg.domain_randomization:
            self._randomize_domain(ids, streams)
        self.robot.set_qpos(qpos, envs_idx=ids, zero_velocity=True)
        if self.cfg.perturbed_starts:
            # Uniform directions and magnitudes, separately bounded for linear and angular velocity.
            if streams is None:
                velocity = torch.randn((ids.numel(), 2, 3), device=self.device)
                speed = torch.rand((ids.numel(), 2, 1), device=self.device)
            else:
                velocity = qpos.new_tensor([[rng.gauss(0, 1) for _ in range(6)] for rng in streams]).reshape(-1, 2, 3)
                speed = qpos.new_tensor([[rng.random(), rng.random()] for rng in streams]).unsqueeze(2)
            velocity = torch.nn.functional.normalize(velocity, dim=2) * (speed * START_SPEED_LIMIT)
            if fraction:
                velocity = torch.where(nominal[:, None, None], 0, velocity)
            self.robot.set_dofs_velocity(velocity.flatten(1), self.root_dofs, envs_idx=ids)
        self.robot.control_dofs_position(self.neutral.expand(ids.numel(), -1), self.dofs, envs_idx=ids)
        self.episode_length_buf[ids] = 0
        self.illegal_contact_count[ids] = 0
        if self.cfg.sustained_settling:
            self.quiet_steps[ids] = 0
        self.previous_action[ids] = 0
        if self.cfg.forward_commands:
            self.commands[ids] = 0
            if self.cfg.step_and_stop:
                yaw_angle = 2 * half_yaw
                self.step_heading[ids] = torch.stack((-yaw_angle.sin(), yaw_angle.cos()), dim=1)
                self.step_tracker.reset(ids)
            else:
                self.foot_air_time[ids] = 0
            self._schedule_commands(ids, trial_seeds)
        self.episode_return[ids] = 0
        self.term_sums[ids] = 0
        if self.push_rng is not None:
            self._schedule_pushes(ids, half_yaw)

    _reset = _reset_standing

    def _schedule_commands(self, ids, trial_seeds):
        contract = self.contract["locomotion"]
        begin, duration = contract["start_steps"], contract["move_duration_steps"]
        low, high = contract["forward_speed_mps"]
        quiet = contract["quiet_episode_fraction"]
        if trial_seeds is None:
            starts = torch.randint(begin[0], begin[1] + 1, (ids.numel(),), device=self.device)
            durations = torch.randint(duration[0], duration[1] + 1, (ids.numel(),), device=self.device)
            speeds = low + (high - low) * torch.rand(ids.numel(), device=self.device)
            speeds = speeds.masked_fill(torch.rand_like(speeds) < quiet, 0)
        else:
            streams = [Random(f"locomotion:{seed}") for seed in trial_seeds]
            starts = self.move_steps.new_tensor([rng.randint(*begin) for rng in streams])
            durations = self.move_steps.new_tensor([rng.randint(*duration) for rng in streams])
            speeds = self.forward_speed.new_tensor([0 if rng.random() < quiet else rng.uniform(low, high)
                                                   for rng in streams])
        self.move_steps[ids] = torch.stack((starts, starts + durations), dim=1)
        self.forward_speed[ids] = speeds

    def _schedule_pushes(self, ids, half_yaw):
        schedule = self.cfg.push_schedule
        draws = torch.rand((ids.numel(), 3), device=self.device, generator=self.push_rng)
        first, last = self.push_steps
        steps = torch.randint(first, last + 1, (ids.numel(),), device=self.device, generator=self.push_rng)
        self.next_push_step[ids] = torch.where(draws[:, 0] >= schedule.push_free_fraction, steps, -1)
        heading = draws[:, 1] * (2 * pi)
        if schedule.heading_deg is not None:
            lower, upper = schedule.heading_deg
            heading = (lower + (upper - lower) * draws[:, 1]) * (pi / 180) + pi / 2 + 2 * half_yaw
        low, high = schedule.impulse_per_mass_mps
        strength = low + (high - low) * draws[:, 2]
        self.push_impulse_per_mass[ids, :2] = torch.stack((heading.cos(), heading.sin()), dim=1) * strength[:, None]

    def _apply_scheduled_pushes(self, invalid_action):
        due = self.episode_length_buf == self.next_push_step
        ids = (due & ~invalid_action).nonzero(as_tuple=True)[0]
        if ids.numel():
            # Use realized link masses so the requested impulse per mass holds under randomization.
            mass = self.robot.get_links_mass().reshape(-1, self.n_links, 1)
            if mass.shape[0] != 1:
                mass = mass[ids]
            forces = self.push_impulse_per_mass[ids, None] * mass / self.cfg.physics_dt
            apply_link_forces(self.robot, forces, ids)
            self.pushes_applied += ids.numel()
        self.next_push_step.masked_fill_(due, -1)

    def _ground_forces(self):
        return self.links.ground_forces(self.ground)

    def _observations(self, forces, contact):
        root_quat = self.robot.get_links_quat([self.root])[:, 0]
        inverse = inv_quat(root_quat)
        velocity = self.robot.get_links_vel([self.root])[:, 0]
        angular = self.robot.get_links_ang([self.root])[:, 0]
        root_position = self.robot.get_links_pos([self.root])[:, 0]
        height = root_position[:, 2:3]
        link_contact = contact.float()
        actor = _pack_observations(self.contract["obs_actor"], {
            "root_angular_velocity": transform_by_quat(angular, inverse),
            "gravity_direction": transform_by_quat(self.gravity_dir.expand_as(velocity), inverse),
            "root_linear_velocity": transform_by_quat(velocity, inverse),
            self.command_observation: self.commands if self.cfg.forward_commands else torch.zeros_like(velocity),
            "joint_position_offset": self.robot.get_dofs_position(self.dofs) - self.neutral,
            "joint_velocity": self.robot.get_dofs_velocity(self.dofs),
            "previous_clipped_action": self.previous_action,
            "foot_contact": contact[:, self.feet].float(),
            "link_ground_contact": link_contact,
        })
        critic_values = {
            "root_height": height,
            "root_linear_velocity": velocity,
            # Keep the original division by body weight when packing critic inputs.
            "mean_foot_ground_force": forces[:, self.feet].flatten(1) / self.weight_n,
            "link_ground_contact": link_contact,
        }
        if self.cfg.domain_randomization:
            critic_values.update(zip(DOMAIN_RANGES, self.domain.split(1, dim=1), strict=True))
        critic_extra = torch.cat([critic_values[term[0]] for term in self.contract["obs_critic_extra"]], dim=1)
        observations = {"actor": actor, "critic_extra": critic_extra}
        if self.recovery_observations:
            chest_height = self.robot.get_links_pos([self.torso])[:, 0, 2:3]
            chest_quat = self.robot.get_links_quat([self.torso])[:, 0]
            weight = self.weight_n * self.domain[:, 1:2] if self.cfg.domain_randomization else self.weight_n
            observations["recovery"] = _pack_observations(self.contract["obs_recovery"], {
                "link_ground_contact": link_contact,
                "mean_upward_foot_load": forces[:, self.feet, 2].clamp_min(0) / weight,
                "pelvis_chest_clearance": torch.cat((height, chest_height), dim=1),
                "ground_up": transform_by_quat(-self.gravity_dir.expand_as(velocity), inv_quat(chest_quat)),
            })
        if self.limb_observations:
            observations["limbs"] = self._limb_features(root_position, root_quat)
        return TensorDict(observations, batch_size=[self.num_envs])

    def _limb_features(self, root_position, root_quat):
        links = self.limb_links
        xyz = self.robot.get_links_pos(links)
        offset = transform_by_quat(self.limb_offsets.expand_as(xyz), self.robot.get_links_quat(links))
        position = xyz + offset - root_position[:, None]
        velocity = (self.robot.get_links_vel(links, ref=gs.link_ref_frame.link_origin)
                    + torch.linalg.cross(self.robot.get_links_ang(links), offset))
        right, forward = _pelvis_yaw_axes(root_quat, self.limb_heading_axes)

        def in_yaw_frame(vectors):
            horizontal = vectors[..., :2]
            return torch.stack(((horizontal * right[:, None]).sum(dim=-1),
                                (horizontal * forward[:, None]).sum(dim=-1), vectors[..., 2]), dim=-1).flatten(1)

        return torch.cat((in_yaw_frame(position), in_yaw_frame(velocity)), dim=1)

    def _with_observation_noise(self, obs):
        if self.cfg.observation_noise:
            actor = obs["actor"]
            # Draw a full split during evaluation so shorter prefixes see the same noise.
            noise = torch.rand((self.noise_batch_size, actor.shape[1]), device=self.device, generator=self.noise_rng)
            actor += (noise[self.noise_rows] * 2 - 1) * self.noise_scale
            flags = actor[:, self.contact_observation]
            flips = torch.rand((self.noise_batch_size, len(self.feet)), device=self.device, generator=self.noise_rng)
            flips = flips[self.noise_rows] < FOOT_CONTACT_FLIP_PROBABILITY
            flags.copy_(torch.where(flips, 1 - flags, flags))
        return obs

    def get_observations(self):
        return self.observations

    def wide_leg_target_contract(self):
        return dict(version=1, anchor_abs_action=WIDE_LEG_ACTION_ANCHOR, limits_rad=self.wide_leg_limits.tolist())

    def _position_targets(self, clipped_actions, *, wide_leg_targets=None):
        scale = torch.where(clipped_actions < 0, self.negative_scale, self.positive_scale)
        margin = self.cfg.action_margin_rad
        targets = (self.neutral + clipped_actions * scale).clamp(self.low + margin, self.high - margin)
        wide_leg_targets = self.wide_leg_targets if wide_leg_targets is None else wide_leg_targets
        if wide_leg_targets:
            lower, upper = self.wide_leg_extension
            extension = torch.where(clipped_actions < 0, lower, upper)
            # Keep the warm-start mapping in the center while opening the same limits as the motor witness.
            travel = (clipped_actions.abs() - WIDE_LEG_ACTION_ANCHOR).clamp_min(0) / (1 - WIDE_LEG_ACTION_ANCHOR)
            targets = targets + travel * extension
        return targets

    def foot_geometry(self):
        """Return world-space collider centers and lowest box points."""
        xyz = self.robot.get_links_pos(self.feet)
        quat = self.robot.get_links_quat(self.feet)
        center = xyz + transform_by_quat(self.foot_offsets.expand_as(xyz), quat)
        world_up = self.neutral.new_tensor([0., 0., 1.]).expand_as(xyz)
        local_up = transform_by_quat(world_up, inv_quat(quat))
        return center, center[..., 2] - (local_up.abs() * self.foot_half_extents).sum(dim=-1)

    def step(self, actions, *, collect_metrics=False, collect_trace=False, collect_step=False, collect_foot_positions=False,
             auto_reset=True, update_visualizer=True):
        cfg = self.cfg
        if actions.shape != self.previous_action.shape:
            raise ValueError(f"expected actions with shape {tuple(self.previous_action.shape)}")
        invalid_action = ~torch.isfinite(actions).all(dim=1)
        actions = torch.where(invalid_action[:, None], 0, actions.clamp(-1, 1))
        applied = actions
        if cfg.domain_randomization:
            applied = torch.where(self.domain[:, -1:] == 1, self.previous_action, actions)
        target = self._position_targets(applied)
        self.robot.control_dofs_position(target, self.dofs)
        forces = torch.zeros((self.num_envs, self.n_links, 3), device=self.device)
        contact = torch.zeros((self.num_envs, self.n_links), dtype=torch.bool, device=self.device)
        torque_fraction = torch.zeros_like(actions)
        if collect_metrics:
            saturated_samples = torch.zeros_like(self.episode_length_buf)
        if self.push_rng is not None:
            self._apply_scheduled_pushes(invalid_action)
        for _ in range(cfg.decimation):
            self.scene.step(update_visualizer=update_visualizer)
            sample = self._ground_forces()
            forces += sample
            contact |= sample[..., 2] > cfg.contact_threshold_n
            torque_sample = (self.robot.get_dofs_control_force(self.dofs) / self.realized_caps).abs()
            torque_fraction = torch.maximum(torque_fraction, torque_sample)
            if collect_metrics:
                saturated_samples += (torque_sample >= 0.95).sum(dim=1)
        forces /= cfg.decimation
        self.episode_length_buf += 1
        illegal = contact[:, self.nonfeet].sum(dim=1)
        self.illegal_contact_count = torch.where(illegal > 0, self.illegal_contact_count + 1, 0)
        positions = self.robot.get_links_pos([self.root, self.head])
        velocities = self.robot.get_links_vel([self.root, *self.feet])
        angular = self.robot.get_links_ang([self.root])[:, 0]
        torso_quat = self.robot.get_links_quat([self.torso])[:, 0]
        tilt = (1 - 2 * torso_quat[:, 1:3].square().sum(dim=1)).clamp(-1, 1).acos()
        q = self.robot.get_dofs_position(self.dofs)
        qdot = self.robot.get_dofs_velocity(self.dofs)
        action_change = actions - self.previous_action
        self.previous_action = actions
        if cfg.forward_commands or collect_trace:
            root_quat = self.robot.get_links_quat([self.root])[:, 0]
            forward = transform_by_quat(self.gravity_dir.new_tensor([0., 1., 0.]).expand_as(angular), root_quat)
            heading_velocity = locomotion.heading_velocity(velocities[:, 0], forward)
        if cfg.forward_commands:
            command = self.commands
            start, end = self.move_steps.unbind(dim=1)
            moving = (self.episode_length_buf >= start) & (self.episode_length_buf < end)
            self.commands = torch.stack((command[:, 0], self.forward_speed * moving, command[:, 2]), dim=1)
        obs = self._observations(forces, contact)
        fault = torch.zeros_like(invalid_action)
        for values in (*obs.values(), positions.flatten(1), velocities.flatten(1), torso_quat,
                       forces.flatten(1), torque_fraction):
            fault |= ~torch.isfinite(values).all(dim=1)
        too_tilted = tilt > cfg.max_tilt_rad
        too_low = ((positions[:, 0, 2] < cfg.min_pelvis_height_m)
                   | (positions[:, 1, 2] < cfg.min_head_height_m))
        persistent_contact = self.illegal_contact_count >= self.illegal_contact_steps
        failed = fault | invalid_action | too_tilted | too_low | persistent_contact
        time_out = (self.episode_length_buf >= self.max_episode_length) & ~failed
        done = failed | time_out
        height_error = positions[:, 0, 2] - self.nominal_height
        foot_speed = velocities[:, 1:, :2].norm(dim=2)
        weight_n = self.weight_n * self.domain[:, 1] if cfg.domain_randomization else self.weight_n
        pose_error = ((q - self.neutral).square() * self.pose_weight).mean(dim=1)
        terms = standing_terms(
            tilt=tilt, height_error=height_error,
            pose_error=pose_error,
            root_velocity=velocities[:, 0], root_angular_velocity=angular,
            support=forces[:, self.feet, 2].sum(dim=1) / weight_n,
            illegal_contacts=illegal, foot_speed=foot_speed,
            foot_contact=contact[:, self.feet], action_change=action_change,
            torque_fraction=torque_fraction, joint_velocity=qdot,
            range_fraction=2 * (q - self.low) / (self.high - self.low) - 1, failed=failed,
            penalize_horizontal_speed=bool(cfg.horizontal_speed_penalty),
            reward_settling=bool(cfg.settling_reward_weight),
        )
        if cfg.step_and_stop or collect_step:
            center, lowest = self.foot_geometry()
            feet = contact[:, self.feet]
            load = sample[:, self.feet, 2] / (weight_n[:, None] if cfg.domain_randomization else weight_n)
            step_quiet = (~failed & (tilt.rad2deg() < step_stop.QUIET_TILT_DEG)
                          & (velocities[:, 0, :2].norm(dim=1) < step_stop.QUIET_SPEED_MPS)
                          & feet.all(dim=1) & (illegal == 0))
        if cfg.step_and_stop:
            step = self.episode_length_buf - 1
            window = (self.forward_speed > 0) & (step >= start) & (
                step < end + self.contract["locomotion"]["after_cue_steps"]
            ) & ~failed
            cue = command[:, 1] > 0
            terms["still"] *= ~cue
            terms.update(self.step_tracker.update(
                onset=step == start, window=window, cue=cue, forward=(center[..., :2] * self.step_heading[:, None]).sum(-1),
                lowest=lowest, contact=feet, load=load, quiet=step_quiet,
            ))
        elif cfg.forward_commands:
            self.foot_air_time = locomotion.locomotion_terms(
                terms, command=command, velocity=heading_velocity, yaw_rate=angular[:, 2],
                tilt=tilt, pose_error=pose_error, feet=contact[:, self.feet], air_time=self.foot_air_time, dt=self.dt,
            )
        if cfg.sustained_settling or collect_trace:
            quiet = (~failed & (tilt.rad2deg() < cfg.settling_tilt_deg)
                     & (velocities[:, 0, :2].norm(dim=1) < cfg.settling_speed_mps)
                     & contact[:, self.feet].any(dim=1))
        if cfg.sustained_settling:
            self.quiet_steps = torch.where(quiet, (self.quiet_steps + 1).clamp_max(self.settling_window_steps), 0)
            # Preserve half of the dense bonus and ramp the rest over consecutive quiet steps.
            terms["settling"] *= 0.5 + 0.5 * (self.quiet_steps / self.settling_window_steps)
        weighted = {name: weight * torch.where(fault | invalid_action, 0, terms[name])
                    for name, weight in self.reward_weights.items() if name != "failure"}
        weighted["failure"] = self.reward_weights["failure"] * terms["failure"]
        matrix = torch.stack(list(weighted.values()), dim=1)
        rewards = matrix.sum(dim=1)
        self.term_sums += matrix
        self.episode_return += rewards
        log = {f"/reward/{name}": value.mean() for name, value in weighted.items()}
        if cfg.sustained_settling:
            log["/settling/full_quiet_window_fraction"] = (self.quiet_steps == self.settling_window_steps).float().mean()
        log.update({"/end/failure": failed.float().mean(), "/end/timeout": time_out.float().mean(),
                    "/end/tilt": too_tilted.float().mean(), "/end/low_height": too_low.float().mean(),
                    "/end/illegal_contact": persistent_contact.float().mean(),
                    "/end/simulation_fault": fault.float().mean(),
                    "/end/invalid_action": invalid_action.float().mean()})
        ids = done.nonzero(as_tuple=True)[0]
        extras = {"time_outs": time_out, "log": log}
        if collect_foot_positions:
            extras["foot_xy"] = self.robot.get_links_pos(self.feet)[..., :2].clone()
        if collect_step:
            extras["step_sample"] = {"center": center, "lowest": lowest, "contact": feet, "load": load,
                                     "quiet": step_quiet}
        if collect_metrics:
            extras["standing_metrics"] = {
                "tilt_deg": tilt.rad2deg(),
                "height_error_m": height_error.abs(),
                "saturated_fraction": saturated_samples.float() / (self.num_actions * cfg.decimation),
                "joint_limit_fraction": ((q <= self.low) | (q >= self.high)).float().mean(dim=1),
                "foot_slip_m": (foot_speed * contact[:, self.feet]).sum(dim=1) * self.dt,
                "pelvis_xy_m": positions[:, 0, :2],
                "pelvis_horizontal_speed_mps": velocities[:, 0, :2].norm(dim=1),
                "simulation_fault": fault,
                "invalid_action": invalid_action,
            }
        if collect_trace:
            # Reset clears the contact buffer in place after capturing this frame.
            extras["standing_trace"] = {
                "left_foot_contact": contact[:, self.feet[0]].clone(),
                "right_foot_contact": contact[:, self.feet[1]].clone(),
                "nonfoot_contact_count": illegal,
                "pelvis_height_m": positions[:, 0, 2],
                "head_height_m": positions[:, 1, 2],
                "failed_tilt": too_tilted,
                "failed_height": too_low,
                "failed_contact": persistent_contact,
                "training_quiet": quiet,
                "pelvis_right_mps": heading_velocity[:, 0],
                "pelvis_forward_mps": heading_velocity[:, 1],
                "pelvis_yaw_rate_radps": angular[:, 2],
            }
        if ids.numel():
            log["/episode/return"] = self.episode_return[ids].mean()
            log.update({f"/episode_reward/{name}": self.term_sums[ids, index].mean()
                        for index, name in enumerate(weighted)})
            if auto_reset:
                self._reset(ids)
                forces[ids] = 0
                contact[ids] = False
                obs = self._observations(forces, contact)
        self.observations = self._with_observation_noise(obs)
        return self.observations, rewards, done, extras
