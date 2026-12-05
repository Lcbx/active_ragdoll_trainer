"""Reset and motor handoff primitives for the humanoid fall task."""

import numpy as np
import torch

from physical_actors.envs.disturbance import apply_link_forces
from physical_actors.envs.standing import StandingEnv
from physical_actors.tasks.fall import (
    CONTACT_THRESHOLD_N, HEAD_WINDOW_NS, PASSIVE_STEPS, PILOT_SPLITS, SETTLED_SPEED_MPS,
    chest_descent_cost, headings, peak_penalty_terms, reward_weights, validate_neutral_residual_rad,
)


def screened_poses(path, env):
    """Load screened poses for the active rig and verify their joint state."""
    with np.load(path, allow_pickle=False) as archive:
        names = [joint["name"] for joint in env.contract["joints"]]
        if (archive["rig_sha256"].item() != env.contract["mjcf_sha256"]
                or archive["joint_names"].tolist() != names
                or env.joint_qpos != list(range(7, 7 + len(names)))):
            raise ValueError("Walking reference does not match the active rig and joint order")
        poses, mask = archive["reset_qpos"], archive["reset_eligible"]
    if poses.ndim != 2 or poses.shape[1] != len(names) + 7 or mask.shape != (len(poses),) or mask.dtype != bool:
        raise ValueError("invalid Walking reset bank")
    frames = np.flatnonzero(mask)
    if not len(frames):
        raise ValueError("Walking reset bank contains no eligible poses")
    poses = env.neutral.new_tensor(poses[frames])
    if (not poses.isfinite().all() or not torch.allclose(poses[:, 3:7].norm(dim=1), torch.ones_like(poses[:, 0]))
            or ((poses[:, 7:] < env.low - 1e-6) | (poses[:, 7:] > env.high + 1e-6)).any()):
        raise ValueError("screened poses contain invalid states or exceed mechanical joint limits")
    return frames.tolist(), poses


def reset_passive(env, ids, poses):
    env.robot.set_qpos(poses, envs_idx=ids, zero_velocity=True)
    env.previous_action[ids] = 0
    env.robot.control_dofs_force(torch.zeros_like(env.previous_action[ids]), env.dofs, envs_idx=ids)


def kick_passive(env, ids, delta_v):
    """Apply one physics step of mass-proportional force at each link COM."""
    masses = env.robot.get_links_mass(envs_idx=ids if env.cfg.domain_randomization else None)
    forces = masses.reshape(-1, env.n_links, 1) * delta_v[:, None, :] / env.cfg.physics_dt
    apply_link_forces(env.robot, forces, ids)


def enable_motors(env, ids):
    """Switch selected hinges to position control without writing simulator state."""
    target = env.robot.get_dofs_position(env.dofs, envs_idx=ids)
    env.robot.control_dofs_position(target, env.dofs, envs_idx=ids)


def fall_position_targets(env, actions, neutral_residual_rad):
    """Map clipped actions to motor targets using the checkpoint's control mode."""
    if neutral_residual_rad is None:
        return env._position_targets(actions)
    margin = env.cfg.action_margin_rad
    return (env.neutral + neutral_residual_rad * actions).clamp(env.low + margin, env.high - margin)


class FallEnv(StandingEnv):
    """Train with asynchronous passive intervals in the ordinary physics loop."""

    def __init__(self, cfg, reference, seed, *, peak_reward="additive", chest_descent=False,
                 neutral_residual_rad=None):
        self.peak_reward = peak_reward
        self.chest_descent = chest_descent
        validate_neutral_residual_rad(neutral_residual_rad)
        self.neutral_residual_rad = neutral_residual_rad
        self.fall_reward_weights = reward_weights(peak_reward, chest_descent=chest_descent)
        super().__init__(cfg)
        if (cfg.decimation != 2 or self.contract["solver_substeps"] != 1
                or cfg.perturbed_starts or cfg.domain_randomization or cfg.observation_noise
                or cfg.forward_commands or cfg.push_schedule is not None):
            raise ValueError("the P4a pilot requires clean standing observations and two single-substep physics ticks")
        eligible, bank = screened_poses(reference, self)
        frames, offset, strengths = PILOT_SPLITS["train"]
        self.fall_poses = bank[[eligible.index(frame) for frame in frames]]
        for row, pose in enumerate(self.fall_poses):
            ids = torch.tensor([row % self.num_envs], device=self.device)
            reset_passive(self, ids, pose[None])
            if len(self.robot.detect_collision(env_idx=int(ids.item()))):
                raise ValueError(f"training frame {frames[row]} has a collision on the active backend")
        self.kicks = bank.new_tensor([tuple(strength * v for v in heading)
                                     for heading in headings(offset).values() for strength in strengths])
        self.passive_options = torch.tensor(PASSIVE_STEPS, device=self.device)
        self.fall_rng = torch.Generator(device=self.device).manual_seed(seed)
        self.passive_left = torch.zeros_like(self.episode_length_buf)
        self.kick_delta_v = bank.new_zeros((self.num_envs, 3))
        self.landed = torch.zeros_like(self.passive_left, dtype=torch.bool)
        self.peaks = bank.new_zeros((self.num_envs, 2))
        self.scene.reset()
        self.reset_all()

    def _reset(self, ids, *, yaw=None, trial_seeds=None):
        # StandingEnv initializes its scene before the fall bank is available.
        if not hasattr(self, "fall_rng"):
            super()._reset(ids, yaw=yaw, trial_seeds=trial_seeds)
            return
        if yaw is not None or trial_seeds is not None:
            raise ValueError("fall resets sample from the configured pose and kick banks")
        self._reset_fall(ids)

    def _reset_fall(self, ids):
        count = len(ids)
        if not count:
            return
        poses = torch.randint(len(self.fall_poses), (count,), device=self.device, generator=self.fall_rng)
        kicks = torch.randint(len(self.kicks), (count,), device=self.device, generator=self.fall_rng)
        durations = torch.randint(len(self.passive_options), (count,), device=self.device, generator=self.fall_rng)
        reset_passive(self, ids, self.fall_poses[poses])
        self.kick_delta_v[ids] = self.kicks[kicks]
        self.passive_left[ids] = self.passive_options[durations]
        self.episode_length_buf[ids] = 0
        self.landed[ids] = False
        self.peaks[ids] = 0

    def step(self, actions):
        active = self.passive_left == 0
        driven = active.nonzero(as_tuple=True)[0]
        invalid = active & ~actions.isfinite().all(dim=1)
        actions = torch.where((active & ~invalid)[:, None], actions.clamp(-1, 1), 0)
        if len(driven):
            targets = fall_position_targets(self, actions[driven], self.neutral_residual_rad)
            self.robot.control_dofs_position(targets, self.dofs, envs_idx=driven)
        kicked = (self.kick_delta_v != 0).any(dim=1).nonzero(as_tuple=True)[0]
        if len(kicked):
            kick_passive(self, kicked, self.kick_delta_v[kicked])
            self.kick_delta_v[kicked] = 0

        forces = actions.new_zeros((self.num_envs, self.n_links, 3))
        contact = torch.zeros_like(forces[..., 0], dtype=torch.bool)
        head_load = actions.new_zeros(self.num_envs)
        downward = torch.zeros_like(head_load)
        descent = torch.zeros_like(head_load)
        quiet = torch.ones_like(active)
        fault = torch.zeros_like(active)
        peaks_before = self.peaks.clone()
        tracked_links = [self.root, self.torso] if self.chest_descent else [self.root]
        velocity = self.robot.get_links_vel(tracked_links)
        for _ in range(self.cfg.decimation):
            if self.chest_descent:
                chest_height = self.robot.get_links_pos([self.torso])[:, 0, 2]
                chest_speed = velocity[:, 1, 2]
                descent += chest_descent_cost(chest_height, chest_speed, self.peaks[:, 1], self.cfg.physics_dt)
                fault |= ~(chest_height.isfinite() & chest_speed.isfinite())
            self.scene.step(update_visualizer=False)
            sample = self._ground_forces()
            forces += sample
            contact |= sample[..., 2] > self.cfg.contact_threshold_n
            load = sample.norm(dim=2)
            nonfoot = (load[:, self.nonfeet] > CONTACT_THRESHOLD_N).any(dim=1)
            downward += torch.where(active & nonfoot & ~self.landed, (-velocity[:, 0, 2]).clamp(0, 5), 0)
            self.landed |= nonfoot
            head_load += load[:, self.head] * self.cfg.physics_dt
            self.peaks = torch.maximum(self.peaks, torch.where(active[:, None], load[:, [self.head, self.torso]], 0))
            velocity = self.robot.get_links_vel(tracked_links)
            quiet &= velocity[:, 0].norm(dim=1) < SETTLED_SPEED_MPS
            fault |= ~(velocity.isfinite().all(dim=(1, 2)) & load.isfinite().all(dim=1))

        self.passive_left.sub_(self.cfg.decimation).clamp_min_(0)
        handoff = (~active & (self.passive_left == 0)).nonzero(as_tuple=True)[0]
        if len(handoff):
            enable_motors(self, handoff)
        forces /= self.cfg.decimation
        self.episode_length_buf += active.long()
        chest, head = self.robot.get_links_pos([self.torso, self.head])[:, :, 2].unbind(1)
        torso_quat = self.robot.get_links_quat([self.torso])[:, 0]
        upright = (1 - 2 * torso_quat[:, 1:3].square().sum(dim=1)) > 0.996
        supported = upright & contact[:, self.feet].any(dim=1)
        terms = {
            **peak_penalty_terms(self.peaks, peaks_before, self.peak_reward),
            "head_load": head_load / HEAD_WINDOW_NS,
            "downward_speed": downward,
            "head_clearance": ((head - 0.1) / 0.4).clamp(0, 1) * (chest < 0.55),
            "settling": quiet * (self.landed | supported),
            "action_rate": (actions - self.previous_action).square().mean(dim=1),
        }
        if self.chest_descent:
            terms["chest_descent"] = descent
        self.previous_action.copy_(actions)
        obs = self._observations(forces, contact)
        for values in obs.values():
            fault |= ~values.isfinite().all(dim=1)
        failed = invalid | fault
        weighted = {name: weight * torch.where(active & ~failed, terms[name], 0)
                    for name, weight in self.fall_reward_weights.items() if name != "failure"}
        weighted["failure"] = self.fall_reward_weights["failure"] * failed.float()
        reward = torch.stack(tuple(weighted.values())).sum(dim=0)
        time_out = (self.episode_length_buf >= self.max_episode_length) & ~failed
        done = failed | time_out
        ids = done.nonzero(as_tuple=True)[0]
        if len(ids):
            self._reset_fall(ids)
            forces[ids] = 0
            contact[ids] = False
            obs = self._observations(forces, contact)
        self.observations = obs
        log = {f"/reward/{name}": value.mean() for name, value in weighted.items()}
        log.update({"/fall/active_fraction": active.float().mean(), "/end/timeout": time_out.float().mean(),
                    "/end/simulation_fault": fault.float().mean(), "/end/invalid_action": invalid.float().mean()})
        return obs, reward, done, {"time_outs": time_out, "log": log}
