"""Batched Genesis humanoid with the RSL-RL 6 VecEnv interface."""

from dataclasses import asdict
from hashlib import sha256
from math import ceil, isfinite, pi
from pathlib import Path
from tempfile import TemporaryDirectory

import genesis as gs
from genesis.utils.geom import inv_quat, transform_by_quat
from rsl_rl.env import VecEnv
from tensordict import TensorDict
import torch

from physical_actors.actors.humanoid.rig import write_rig
from physical_actors.tasks.standing import REWARD_WEIGHTS, StandingConfig, standing_terms


class StandingEnv(VecEnv):
    """Nominal flat-ground task. Genesis must be initialized before construction."""

    def __init__(self, cfg: StandingConfig):
        if min(cfg.num_envs, cfg.decimation) < 1 or any(
            not isfinite(value) or value <= 0
            for value in (cfg.physics_dt, cfg.episode_seconds, cfg.illegal_contact_seconds)
        ):
            raise ValueError("positive batch size, timing and decimation are required")
        self.cfg = cfg
        self.device = gs.device
        self.num_envs = cfg.num_envs
        self.dt = cfg.physics_dt * cfg.decimation
        self.max_episode_length = ceil(cfg.episode_seconds / self.dt)
        self.illegal_contact_steps = ceil(cfg.illegal_contact_seconds / self.dt)
        sim = gs.options.SimOptions(dt=cfg.physics_dt)
        self.scene = gs.Scene(sim_options=sim,
                              rigid_options=gs.options.RigidOptions(enable_self_collision=True),
                              show_viewer=False)
        self.ground = self.scene.add_entity(gs.morphs.Plane())
        with TemporaryDirectory(prefix="physical-actor-stand-") as directory:
            metadata = write_rig(directory)
            mjcf = Path(directory) / "humanoid.xml"
            rig_hash = sha256(mjcf.read_bytes()).hexdigest()
            self.robot = self.scene.add_entity(gs.morphs.MJCF(file=str(mjcf)))
            self.scene.build(n_envs=cfg.num_envs)

        joints = metadata["joints"]
        semantics = metadata["semantics"]
        self.num_actions = len(joints)
        self.dofs = [self.robot.get_joint(joint["name"]).dof_start - self.robot.dof_start for joint in joints]
        self.root = self.robot.get_link(semantics["root"]).idx_local
        self.torso = self.robot.get_link(semantics["torso"]).idx_local
        self.head = self.robot.get_link(semantics["head"]).idx_local
        self.feet = [self.robot.get_link(name).idx_local for name in semantics["feet"]]
        link_names = [link.name for link in self.robot.links]
        self.nonfeet = [link.idx_local for link in self.robot.links if link.idx_local not in self.feet]
        self.link_start = self.robot.links[0].idx
        self.n_links = len(link_names)
        self.weight_n = metadata["mass_kg"] * abs(sim.gravity[2])

        def joint_values(key):
            return torch.tensor([joint[key] for joint in joints], device=self.device)

        self.neutral = joint_values("neutral")
        self.action_scale = joint_values("action_scale")
        self.low, self.high = joint_values("limits").unbind(dim=1)
        self.caps = joint_values("torque_cap")
        if not isfinite(cfg.action_margin_rad) or cfg.action_margin_rad < 0 or (
            (self.low + cfg.action_margin_rad > self.neutral)
            | (self.high - cfg.action_margin_rad < self.neutral)
        ).any():
            raise ValueError("joint limit margin must leave every neutral target reachable")
        self.pose_weight = torch.tensor([
            0.3 if joint["body"] == semantics["head"] or "_arm_" in joint["body"] else 1.0
            for joint in joints
        ], device=self.device)
        self.robot.set_dofs_kp(joint_values("kp"), self.dofs)
        self.robot.set_dofs_kv(joint_values("kd"), self.dofs)
        self.robot.set_dofs_force_range(-self.caps, self.caps, self.dofs)
        self.reset_qpos = self.robot.get_qpos()[0].clone()
        neutral_indices = [self.robot.get_joint(joint["name"]).q_start - self.robot.q_start for joint in joints]
        self.reset_qpos[neutral_indices] = self.neutral
        self.nominal_height = self.reset_qpos[2].item()
        self.reset_qpos[2] += cfg.reset_clearance_m
        self.previous_action = torch.zeros((self.num_envs, self.num_actions), device=self.device)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.illegal_contact_count = torch.zeros_like(self.episode_length_buf)
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.term_sums = torch.zeros((self.num_envs, len(REWARD_WEIGHTS)), device=self.device)
        self.gravity_dir = torch.tensor([0., 0., -1.], device=self.device)
        self.contract = {
            "contract_version": 1, "actor": "humanoid_v0", "mjcf_sha256": rig_hash,
            "frame": metadata["frame"], "physics_dt": cfg.physics_dt,
            "decimation": cfg.decimation, "solver_substeps": sim.substeps,
            "joints": joints, "links": link_names, "semantics": semantics,
            "action": {"mode": "offset_from_neutral", "clip": 1.0, "margin_rad": cfg.action_margin_rad},
            "obs_actor": [
                ["root_angular_velocity", 3, "root", "rad/s", 0.25],
                ["gravity_direction", 3, "root", "unit vector", 1.0],
                ["root_linear_velocity", 3, "root", "m/s", 2.0],
                ["command (zero for standing)", 3, "heading", "m/s, m/s, rad/s", 1.0],
                ["joint_position_offset", self.num_actions, "joint", "rad", 1.0],
                ["joint_velocity", self.num_actions, "joint", "rad/s", 0.05],
                ["previous_clipped_action", self.num_actions, "joint", "unitless", 1.0],
                ["foot_contact", len(self.feet), "ground", "flag", 1.0],
            ],
            "obs_critic_extra": [
                ["root_height", 1, "world", "m", 1.0],
                ["root_linear_velocity", 3, "world", "m/s", 1.0],
                ["mean_foot_ground_force", 3 * len(self.feet), "world", "N", 1 / self.weight_n],
                ["link_ground_contact", self.n_links, "ground", "flag", 1.0],
            ],
            "obs_term_fields": ["name", "dim", "frame", "unit_before_scaling", "scale"],
            "noise": False, "task": asdict(cfg), "reward_weights": REWARD_WEIGHTS,
        }
        self._reset(torch.arange(self.num_envs, device=self.device))
        self.observations = self._observations(
            torch.zeros((self.num_envs, self.n_links, 3), device=self.device),
            torch.zeros((self.num_envs, self.n_links), dtype=torch.bool, device=self.device),
        )

    def _reset(self, ids):
        if not ids.numel():
            return
        qpos = self.reset_qpos.repeat(ids.numel(), 1)
        half_yaw = (torch.rand(ids.numel(), device=self.device) - 0.5) * pi
        qpos[:, 3] = half_yaw.cos()
        qpos[:, 4:6] = 0
        qpos[:, 6] = half_yaw.sin()
        self.robot.set_qpos(qpos, envs_idx=ids, zero_velocity=True)
        self.robot.control_dofs_position(self.neutral.expand(ids.numel(), -1), self.dofs, envs_idx=ids)
        self.episode_length_buf[ids] = 0
        self.illegal_contact_count[ids] = 0
        self.previous_action[ids] = 0
        self.episode_return[ids] = 0
        self.term_sums[ids] = 0

    def _ground_forces(self):
        contacts = self.robot.get_contacts(with_entity=self.ground, is_padded=True)
        a = contacts["link_a"] - self.link_start
        b = contacts["link_b"] - self.link_start
        actor_is_a = (a >= 0) & (a < self.n_links)
        links = torch.where(actor_is_a, a, b)
        valid = contacts["valid_mask"]
        force = torch.where(actor_is_a[..., None], contacts["force_a"], contacts["force_b"])
        force = torch.where(valid[..., None], force, 0)
        links = torch.where(valid, links, 0).long()
        return force.new_zeros((self.num_envs, self.n_links, 3)).scatter_add_(
            1, links[..., None].expand_as(force), force
        )

    def _observations(self, forces, contact):
        root_quat = self.robot.get_links_quat([self.root])[:, 0]
        inverse = inv_quat(root_quat)
        velocity = self.robot.get_links_vel([self.root])[:, 0]
        angular = self.robot.get_links_ang([self.root])[:, 0]
        height = self.robot.get_links_pos([self.root])[:, 0, 2:3]
        actor = torch.cat((
            transform_by_quat(angular, inverse) * 0.25,
            transform_by_quat(self.gravity_dir.expand_as(velocity), inverse),
            transform_by_quat(velocity, inverse) * 2,
            torch.zeros_like(velocity),
            self.robot.get_dofs_position(self.dofs) - self.neutral,
            self.robot.get_dofs_velocity(self.dofs) * 0.05,
            self.previous_action, contact[:, self.feet].float(),
        ), dim=1)
        critic_extra = torch.cat((
            height, velocity, forces[:, self.feet].flatten(1) / self.weight_n, contact.float(),
        ), dim=1)
        return TensorDict({"actor": actor, "critic_extra": critic_extra}, batch_size=[self.num_envs])

    def get_observations(self):
        return self.observations

    def step(self, actions):
        cfg = self.cfg
        if actions.shape != self.previous_action.shape:
            raise ValueError(f"expected actions with shape {tuple(self.previous_action.shape)}")
        invalid_action = ~torch.isfinite(actions).all(dim=1)
        actions = torch.where(invalid_action[:, None], 0, actions.clamp(-1, 1))
        target = (self.neutral + actions * self.action_scale).clamp(
            self.low + cfg.action_margin_rad, self.high - cfg.action_margin_rad
        )
        self.robot.control_dofs_position(target, self.dofs)
        forces = torch.zeros((self.num_envs, self.n_links, 3), device=self.device)
        contact = torch.zeros((self.num_envs, self.n_links), dtype=torch.bool, device=self.device)
        torque_fraction = torch.zeros_like(actions)
        for _ in range(cfg.decimation):
            self.scene.step()
            sample = self._ground_forces()
            forces += sample
            contact |= sample[..., 2] > cfg.contact_threshold_n
            torque_fraction = torch.maximum(
                torque_fraction, (self.robot.get_dofs_control_force(self.dofs) / self.caps).abs()
            )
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
        terms = standing_terms(
            tilt=tilt, height_error=positions[:, 0, 2] - self.nominal_height,
            pose_error=((q - self.neutral).square() * self.pose_weight).mean(dim=1),
            root_velocity=velocities[:, 0], root_angular_velocity=angular,
            support=forces[:, self.feet, 2].sum(dim=1) / self.weight_n,
            illegal_contacts=illegal, foot_speed=velocities[:, 1:, :2].norm(dim=2),
            foot_contact=contact[:, self.feet], action_change=action_change,
            torque_fraction=torque_fraction, joint_velocity=qdot,
            range_fraction=2 * (q - self.low) / (self.high - self.low) - 1, failed=failed,
        )
        weighted = {name: weight * torch.where(fault | invalid_action, 0, terms[name])
                    for name, weight in REWARD_WEIGHTS.items() if name != "failure"}
        weighted["failure"] = REWARD_WEIGHTS["failure"] * terms["failure"]
        matrix = torch.stack(list(weighted.values()), dim=1)
        rewards = matrix.sum(dim=1)
        self.term_sums += matrix
        self.episode_return += rewards
        log = {f"/reward/{name}": value.mean() for name, value in weighted.items()}
        log.update({"/end/failure": failed.float().mean(), "/end/timeout": time_out.float().mean(),
                    "/end/tilt": too_tilted.float().mean(), "/end/low_height": too_low.float().mean(),
                    "/end/illegal_contact": persistent_contact.float().mean(),
                    "/end/simulation_fault": fault.float().mean(),
                    "/end/invalid_action": invalid_action.float().mean()})
        ids = done.nonzero(as_tuple=True)[0]
        if ids.numel():
            log["/episode/return"] = self.episode_return[ids].mean()
            log.update({f"/episode_reward/{name}": self.term_sums[ids, index].mean()
                        for index, name in enumerate(weighted)})
            self._reset(ids)
            forces[ids] = 0
            contact[ids] = False
            obs = self._observations(forces, contact)
        self.observations = obs
        return obs, rewards, done, {"time_outs": time_out, "log": log}
