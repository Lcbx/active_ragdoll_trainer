"""Learn recovery from independently sampled moving handoff states."""

from math import ceil, cos, radians

import torch

from physical_actors.envs.fall import enable_motors
from physical_actors.envs.handoff import handoff_contacts
from physical_actors.envs.standing import StandingEnv
from physical_actors.tasks.recovery import (
    DISTURBED_RESET_WEIGHTS, FAILURE_LIMITS, MOTOR_DEVELOPMENT_PANEL, QUIET_UP, RESET_WEIGHTS, REWARD_WEIGHTS, STEP_RESET_WEIGHTS, SUPPORT_BW,
    phase_training_cases, recovery_terms, step_training_cases, training_pools,
)
from physical_actors.tasks.standing import RECOVERY_SPEED_MPS, RECOVERY_WINDOW_S


class RecoveryEnv(StandingEnv):
    def __init__(self, cfg, report, seed, *, recovery_observations=False, limb_observations=False,
                 wide_leg_targets=False, step_bank=None, phase_bank=None, disturbed_only=False):
        if any((cfg.perturbed_starts, cfg.domain_randomization, cfg.observation_noise, cfg.forward_commands,
                cfg.push_schedule, cfg.sustained_settling)):
            raise ValueError("recovery requires the nominal standing policy contract")
        super().__init__(cfg, recovery_observations=recovery_observations, limb_observations=limb_observations,
                         wide_leg_targets=wide_leg_targets)
        training_panel = report["panel"] == MOTOR_DEVELOPMENT_PANEL and report.get("split") == "train"
        if (not (report["panel"] == "moving_handoff_development_v2" or training_panel)
                or report["rig_sha256"] != self.contract["mjcf_sha256"]
                or report["joints"] != [j["name"] for j in self.contract["joints"]]
                or report["feet"] != [self.links.names[i] for i in self.feet]
                or report["physics_dt_s"] != cfg.physics_dt or self.contract["solver_substeps"] != 1):
            raise ValueError("development report does not match the recovery rig or physics")
        if disturbed_only and step_bank is None:
            raise ValueError("disturbed-only training requires a verified step bank")
        pools = training_pools(report["cases"], disturbed_only=disturbed_only)
        self.reset_mix = RESET_WEIGHTS
        if step_bank is not None:
            if (not wide_leg_targets or step_bank.get("wide_bounds_rad") != self.wide_leg_limits.tolist()
                    or step_bank.get("rig_sha256") != report["rig_sha256"]
                    or step_bank.get("joints") != report["joints"] or step_bank.get("feet") != report["feet"]
                    or step_bank.get("physics_dt_s") != cfg.physics_dt or step_bank.get("control_dt_s") != self.dt
                    or step_bank.get("solver_substeps") != 1 or step_bank.get("floor_friction") != 1.0
                    or step_bank.get("episode_seconds") != cfg.episode_seconds
                    or step_bank.get("failure_limits") != FAILURE_LIMITS):
                raise ValueError("step bank does not match the recovery rig, physics, or wider leg targets")
            pools["step"] = step_training_cases(step_bank)
            self.reset_mix = DISTURBED_RESET_WEIGHTS if disturbed_only else STEP_RESET_WEIGHTS
        if phase_bank is not None:
            identity = ("rig_sha256", "joints", "feet", "physics_dt_s", "control_dt_s", "solver_substeps",
                        "floor_friction", "episode_seconds", "failure_limits", "wide_bounds_rad")
            if step_bank is None or any(phase_bank.get(key) != step_bank[key] for key in identity):
                raise ValueError("phase bank does not match the step bank rig, physics, or wider leg targets")
            phases = phase_training_cases(phase_bank, pools["step"])
            pools.update(phases)
            share = self.reset_mix["step"] / 2
            self.reset_mix = self.reset_mix | {"step": share}
            self.reset_mix.update({phase: share / len(phases) for phase in phases})
        self.reset_counts = {name: len(rows) for name, rows in pools.items()}
        rows = [row for group in pools.values() for row in group]
        self.reset_weights = self.neutral.new_tensor([self.reset_mix[name] / len(group)
                                                     for name, group in pools.items() for _ in group])
        self.reset_poses = self.neutral.new_tensor([row["handoff_qpos"] for row in rows])
        self.reset_velocity = self.neutral.new_tensor([row["handoff_dof_velocity"] for row in rows])
        self.reset_foot_loads = self.neutral.new_tensor([row["handoff_foot_load_bw"] for row in rows]) * self.weight_n
        self.reset_forces, self.reset_contacts = handoff_contacts(self, rows, size=len(rows))
        if (self.reset_poses.shape[1:] != self.reset_qpos.shape
                or self.reset_velocity.shape[1:] != self.robot.get_dofs_velocity().shape[1:]
                or self.reset_foot_loads.shape[1:] != (len(self.feet),)
                or not all(t.isfinite().all() for t in (self.reset_poses, self.reset_velocity, self.reset_foot_loads))):
            raise ValueError("invalid moving handoff state in development report")
        self.reset_rng = torch.Generator(device=self.device).manual_seed(seed)
        self.hold_ticks = torch.zeros_like(self.episode_length_buf)
        self.required_ticks = ceil(RECOVERY_WINDOW_S / cfg.physics_dt)
        self.failure_up = cos(radians(FAILURE_LIMITS["torso_tilt_deg"]))
        self.scene.reset()
        self.reset_all()

    def reset_all(self):
        ids = torch.arange(self.num_envs, device=self.device)
        forces = self.neutral.new_zeros((self.num_envs, self.n_links, 3))
        contact = torch.zeros_like(forces[..., 2], dtype=torch.bool)
        self._reset_handoffs(ids, forces, contact)
        self.observations = self._observations(forces, contact)

    def _reset_handoffs(self, ids, forces, contact):
        rows = torch.multinomial(self.reset_weights, len(ids), replacement=True, generator=self.reset_rng)
        self.robot.set_qpos(self.reset_poses[rows], envs_idx=ids, zero_velocity=True)
        self.robot.set_dofs_velocity(self.reset_velocity[rows], envs_idx=ids)
        enable_motors(self, ids)
        self.episode_length_buf[ids] = 0
        self.hold_ticks[ids] = 0
        self.previous_action[ids] = 0
        forces[ids] = self.reset_forces[rows]
        contact[ids] = self.reset_contacts[rows]

    def step(self, actions):
        invalid = ~actions.isfinite().all(dim=1)
        actions = torch.where(invalid[:, None], 0, actions.clamp(-1, 1))
        action_change = actions - self.previous_action
        self.previous_action.copy_(actions)
        self.robot.control_dofs_position(self._position_targets(actions), self.dofs)
        forces = actions.new_zeros((self.num_envs, self.n_links, 3))
        contact = torch.zeros_like(forces[..., 2], dtype=torch.bool)
        body_load = actions.new_zeros(self.num_envs)
        fault = torch.zeros_like(invalid)
        slip = torch.zeros_like(body_load)
        for _ in range(self.cfg.decimation):
            self.scene.step(update_visualizer=False)
            sample = self._ground_forces()
            forces += sample
            contact |= sample[..., 2] > self.cfg.contact_threshold_n
            foot_load = sample[:, self.feet, 2].clamp_min(0) / self.weight_n
            support = foot_load.sum(dim=1)
            nonfoot_load = sample[:, self.nonfeet].norm(dim=2)
            nonfoot = (nonfoot_load > self.cfg.contact_threshold_n).any(dim=1)
            body_load = torch.maximum(body_load, nonfoot_load.amax(dim=1) / self.weight_n)
            velocity = self.robot.get_links_vel([self.root, *self.feet])
            speed = velocity[:, 0].norm(dim=1)
            slip += (velocity[:, 1:, :2].norm(dim=2) * (foot_load >= 0.2)).sum(dim=1)
            torso = self.robot.get_links_quat([self.torso])[:, 0]
            up = 1 - 2 * torso[:, 1:3].square().sum(dim=1)
            quiet = (up > QUIET_UP) & (speed < RECOVERY_SPEED_MPS) & (support >= SUPPORT_BW) & ~nonfoot
            self.hold_ticks = torch.where(quiet, (self.hold_ticks + 1).clamp_max(self.required_ticks), 0)
            fault |= ~(sample.isfinite().all(dim=(1, 2)) & velocity.isfinite().all(dim=(1, 2))
                       & torso.isfinite().all(dim=1))
        forces /= self.cfg.decimation
        self.episode_length_buf += 1
        heights = self.robot.get_links_pos([self.root, self.head])[..., 2]
        obs = self._observations(forces, contact)
        for val in obs.values():
            fault |= ~val.isfinite().all(dim=1)
        fault |= ~heights.isfinite().all(dim=1)
        failed = (invalid | fault | (up < self.failure_up) | (heights[:, 0] < FAILURE_LIMITS["pelvis_height_m"])
                  | (heights[:, 1] < FAILURE_LIMITS["head_height_m"]))
        time_out = (self.episode_length_buf >= self.max_episode_length) & ~failed
        done = failed | time_out
        pose_error = ((self.robot.get_dofs_position(self.dofs) - self.neutral).square() * self.pose_weight).mean(dim=1)
        terms = recovery_terms(up=up, speed=speed, support=support, nonfoot=contact[:, self.nonfeet].any(dim=1),
                               streak=self.hold_ticks / self.required_ticks, pose_error=pose_error,
                               slip=slip / self.cfg.decimation, action_change=action_change, body_load=body_load,
                               failed=failed)
        weighted = {name: weight * torch.where(fault | invalid, 0, terms[name])
                    for name, weight in REWARD_WEIGHTS.items() if name != "failure"}
        weighted["failure"] = REWARD_WEIGHTS["failure"] * terms["failure"]
        reward = torch.stack(tuple(weighted.values())).sum(dim=0)
        log = {f"/reward/{name}": val.mean() for name, val in weighted.items()}
        log.update({"/recovery/full_hold": (self.hold_ticks == self.required_ticks).float().mean(),
                    "/end/timeout": time_out.float().mean(), "/end/failure": failed.float().mean(),
                    "/end/fault": fault.float().mean(), "/end/invalid_action": invalid.float().mean()})
        ids = done.nonzero(as_tuple=True)[0]
        if ids.numel():
            self._reset_handoffs(ids, forces, contact)
            obs = self._observations(forces, contact)
        self.observations = obs
        return obs, reward, done, {"time_outs": time_out, "log": log}
