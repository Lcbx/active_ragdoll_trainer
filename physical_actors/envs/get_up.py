"""Batched free-root get-up task backed by settled fallen poses."""

from math import ceil

import genesis as gs
import torch

from physical_actors.envs.fall import reset_passive
from physical_actors.envs.standing import StandingEnv
from physical_actors.refs.fallen import load_bank
from physical_actors.refs.get_up import CLIP_MIN_PELVIS_FRACTIONS, FINAL_FALLEN_FRACTION, load_resets
from physical_actors.tasks import get_up
from physical_actors.tasks.standing import REWARD_WEIGHTS, standing_terms


WIDE_LEG_JOINTS = ("thigh_l_x", "thigh_r_x", "shin_l_x", "shin_r_x")
WIDE_ANKLE_JOINTS = ("foot_l_x", "foot_r_x")


class GetUpEnv(StandingEnv):
    def __init__(self, cfg, bank, *, split, seed, clip_resets=None, curriculum_steps=None,
                 contract_version=get_up.CONTRACT_VERSION, wide_leg_targets=False, wide_ankle_targets=False,
                 viewer_options=None, expected_manifest_sha256=None):
        legacy = contract_version == get_up.LEGACY_CONTRACT_VERSION
        if contract_version != get_up.CONTRACT_VERSION and (not legacy or split not in ("val", "test")):
            raise ValueError("unsupported get-up observation contract for this split")
        if (wide_leg_targets or wide_ankle_targets) and (legacy or not cfg.directional_action_scale):
            raise ValueError("wide targets require the current get-up contract and directional action scales")
        if clip_resets is not None:
            if split != "train":
                raise ValueError("clip resets require the training split")
            _, episode_steps = cfg.episode_timing()
            # A slot can go a full episode between resets, so each phase needs that many steps.
            minimum_steps = 3 * episode_steps
            if curriculum_steps is None or curriculum_steps < minimum_steps:
                raise ValueError(f"clip curriculum requires at least {minimum_steps} control steps "
                                 f"({episode_steps} per phase)")
        if (cfg.forward_commands or cfg.perturbed_starts or cfg.observation_noise or cfg.domain_randomization
                or cfg.push_schedule is not None or cfg.episode_seconds < get_up.RECOVERY_WINDOW_S):
            raise ValueError("get-up requires clean proprioception and a full standing-hold window")
        super().__init__(cfg, actor_link_contacts=not legacy, viewer_options=viewer_options)
        if self.joint_qpos != list(range(7, 7 + self.num_actions)):
            raise ValueError("fallen reset bank requires the active free-root joint order")
        self.contract["get_up"] = get_up.contract(contract_version)
        if wide_leg_targets or wide_ankle_targets:
            self._widen_targets(wide_leg_targets, wide_ankle_targets)
        poses, self.postures, self.walking_frames = load_bank(
            bank, split, self.contract, include_sources=True, expected_manifest_sha256=expected_manifest_sha256
        )
        self.poses = self.neutral.new_tensor(poses)
        self.split = split
        self.reset_rng = torch.Generator(device=self.device).manual_seed(seed)
        self.hold_steps = ceil(get_up.RECOVERY_WINDOW_S / self.dt)
        self.streak = torch.zeros_like(self.episode_length_buf)
        self.start_height = self.neutral.new_zeros(self.num_envs)
        self.progress = torch.zeros_like(self.start_height)
        self.finished = torch.zeros_like(self.streak, dtype=torch.bool)
        self.nominal_torso = self.robot.get_links_pos([self.torso])[0, 0, 2].item() - cfg.reset_clearance_m
        self.clip_pools = None
        if clip_resets is not None:
            poses = self.neutral.new_tensor(load_resets(clip_resets, self.contract))
            heights = poses[:, 2] / self.nominal_height
            self.clip_pools = tuple(poses[heights >= fraction] for fraction in CLIP_MIN_PELVIS_FRACTIONS) + (poses,)
            if not len(self.clip_pools[0]):
                raise ValueError("clip curriculum requires a screened near-standing start")
            self.curriculum_steps = curriculum_steps
            self.training_steps = 0
        if split == "train":
            self.reset_all()

    def _widen_targets(self, wide_leg_targets, wide_ankle_targets):
        names = [joint["name"] for joint in self.contract["joints"]]
        margin = self.cfg.action_margin_rad
        if wide_leg_targets:
            leg = [names.index(name) for name in WIDE_LEG_JOINTS]
            self.negative_scale[leg] = self.neutral[leg] - (self.low[leg] + margin)
            self.positive_scale[leg] = (self.high[leg] - margin) - self.neutral[leg]
            self.contract["get_up"]["wide_leg_targets"] = True
        if wide_ankle_targets:
            ankle = [names.index(name) for name in WIDE_ANKLE_JOINTS]
            self.positive_scale[ankle] = (self.high[ankle] - margin) - self.neutral[ankle]
            self.contract["get_up"]["wide_ankle_targets"] = True
        self.contract["action"].update(negative_scale_rad=self.negative_scale.tolist(),
                                       positive_scale_rad=self.positive_scale.tolist())

    def _reset_poses(self, ids, poses):
        if not len(ids):
            return
        reset_passive(self, ids, poses)
        self.episode_length_buf[ids] = 0
        self.streak[ids] = 0
        self.start_height[ids] = self.robot.get_links_pos([self.torso], envs_idx=ids)[:, 0, 2]
        self.progress[ids] = 0
        self.finished[ids] = False

    def _reset(self, ids, *, yaw=None, trial_seeds=None):
        if self.split != "train" or yaw is not None or trial_seeds is not None:
            raise ValueError("sampled get-up resets are available only on the training split")
        rows = torch.randint(len(self.poses), (len(ids),), device=self.device, generator=self.reset_rng)
        poses = self.poses[rows]
        if self.clip_pools is not None:
            stage = min(3 * self.training_steps // self.curriculum_steps, 2)
            pool = self.clip_pools[stage]
            clip_rows = torch.randint(len(pool), rows.shape, device=self.device, generator=self.reset_rng)
            if stage < 2:
                poses = pool[clip_rows]
            else:
                fallen = torch.rand(rows.shape, device=self.device, generator=self.reset_rng) < FINAL_FALLEN_FRACTION
                poses = torch.where(fallen[:, None], poses, pool[clip_rows])
        self._reset_poses(ids, poses)

    def reset_trials(self, rows, *, upright=False):
        if len(rows) != self.num_envs:
            raise ValueError("get-up replay requires one fixed start per slot")
        poses = self.reset_qpos.expand(self.num_envs, -1) if upright else self.poses[rows]
        self.reset_replay(poses)

    def reset_replay(self, poses):
        if self.split == "train" or poses.shape != (self.num_envs, self.reset_qpos.numel()):
            raise ValueError("evaluation requires one fixed start per slot from a held-out split")
        self.scene.reset()
        ids = torch.arange(self.num_envs, device=self.device)
        self._reset_all(lambda selected, **_: self._reset_poses(selected, poses),
                        yaw=None, trial_seeds=None, observation_noise_trial=None)

    def step(self, actions, *, passive=False, auto_reset=True):
        if actions.shape != self.previous_action.shape:
            raise ValueError(f"expected actions with shape {tuple(self.previous_action.shape)}")
        active = ~self.finished
        invalid = active & ~actions.isfinite().all(dim=1)
        actions = torch.where((active & ~invalid)[:, None], actions.clamp(-1, 1), 0)
        if passive:
            self.robot.control_dofs_force(torch.zeros_like(actions), self.dofs)
        else:
            self.robot.control_dofs_position(self._position_targets(actions), self.dofs)
        action_change = actions - self.previous_action
        self.previous_action.copy_(actions)

        forces = actions.new_zeros((self.num_envs, self.n_links, 3))
        contact = torch.zeros_like(forces[..., 0], dtype=torch.bool)
        feet_held = torch.ones_like(contact[:, self.feet])
        torque = torch.zeros_like(actions)
        fault = torch.zeros_like(active)
        for _ in range(self.cfg.decimation):
            self.scene.step(update_visualizer=False)
            sample = self._ground_forces()
            forces += sample
            touching = sample[..., 2] > self.cfg.contact_threshold_n
            contact |= touching
            feet_held &= touching[:, self.feet]
            torque = torch.maximum(torque, (self.robot.get_dofs_control_force(self.dofs) / self.caps).abs())
            fault |= ~sample.isfinite().all(dim=(1, 2))
        forces /= self.cfg.decimation
        self.episode_length_buf += active.long()

        positions = self.robot.get_links_pos([self.root, self.torso])
        velocity = self.robot.get_links_vel([self.root, *self.feet])
        angular = self.robot.get_links_ang([self.root])[:, 0]
        torso_quat = self.robot.get_links_quat([self.torso])[:, 0]
        tilt = (1 - 2 * torso_quat[:, 1:3].square().sum(dim=1)).clamp(-1, 1).acos()
        com = self.robot.get_links_pos([self.root], ref=gs.link_ref_frame.root_COM)[:, 0, :2]
        foot_centers, _ = self.foot_geometry()
        distance = (com - foot_centers[:, :, :2].mean(dim=1)).norm(dim=1)
        height_error = positions[:, 0, 2] - self.nominal_height
        progress = get_up.torso_progress(positions[:, 1, 2], self.start_height, self.nominal_torso)
        illegal = contact[:, self.nonfeet].sum(dim=1)
        obs = self._observations(forces, contact)
        for values in (*obs.values(), positions.flatten(1), velocity.flatten(1), torso_quat, torque, distance[:, None]):
            fault |= ~values.isfinite().all(dim=1)
        fault &= active
        failed = fault | invalid
        valid = active & ~failed
        standing = valid & get_up.standing_gate(tilt, height_error, velocity[:, 0].norm(dim=1),
                                              feet_held, illegal > 0)
        self.streak, success = get_up.update_hold(self.streak, standing, self.hold_steps)
        timeout = valid & ~success & (self.episode_length_buf >= self.max_episode_length)
        done = failed | success | timeout

        q = self.robot.get_dofs_position(self.dofs)
        terms = standing_terms(
            tilt=tilt, height_error=height_error, pose_error=((q - self.neutral).square() * self.pose_weight).mean(dim=1),
            root_velocity=velocity[:, 0], root_angular_velocity=angular,
            support=forces[:, self.feet, 2].sum(dim=1) / self.weight_n, illegal_contacts=illegal,
            foot_speed=velocity[:, 1:, :2].norm(dim=2), foot_contact=contact[:, self.feet],
            action_change=action_change, torque_fraction=torque, joint_velocity=self.robot.get_dofs_velocity(self.dofs),
            range_fraction=2 * (q - self.low) / (self.high - self.low) - 1, failed=failed,
        )
        # Fade in standing quality and non-foot contact penalties as the torso rises.
        standing_weight = torch.maximum(progress, terms["height"])
        for name in ("upright", "height", "pose", "still", "support", "illegal_contact"):
            terms[name] = terms[name] * standing_weight
        # Bound the dense reward over the horizon so waiting cannot outscore a successful hold.
        dense_scale = get_up.DENSE_SCALE_PER_SECOND * self.dt
        weighted = {name: torch.where(valid, dense_scale * weight * terms[name], 0)
                    for name, weight in REWARD_WEIGHTS.items() if name != "failure"}
        weighted.update(
            failure=REWARD_WEIGHTS["failure"] * failed.float(),
            progress=torch.where(valid, get_up.PROGRESS_WEIGHT * (progress - self.progress), 0),
            alignment=torch.where(valid, dense_scale * get_up.ALIGNMENT_WEIGHT * standing_weight
                                  * (1 - distance / get_up.FEET_DISTANCE_M).clamp(0, 1), 0),
            success=get_up.SUCCESS_REWARD * success.float(),
            time=-get_up.TIME_COST * valid.float(),
        )
        self.progress = torch.where(valid, progress, self.progress)
        reward = torch.stack(tuple(weighted.values())).sum(dim=0)
        metrics = {"success": success, "simulation_fault": fault, "invalid_action": invalid,
                   "standing_steps": self.streak.clone(), "torso_progress": self.progress.clone()}
        self.finished |= done
        if auto_reset:
            if self.clip_pools is not None:
                self.training_steps += 1
            ids = done.nonzero(as_tuple=True)[0]
            if len(ids):
                self._reset(ids)
                forces[ids] = 0
                contact[ids] = False
                obs = self._observations(forces, contact)
        self.observations = obs
        log = {f"/reward/{name}": value.mean() for name, value in weighted.items()}
        log.update({"/end/success": success.float().mean(), "/end/timeout": timeout.float().mean(),
                    "/end/simulation_fault": fault.float().mean(), "/end/invalid_action": invalid.float().mean()})
        return obs, reward, done, {"time_outs": timeout, "log": log, "get_up": metrics}
