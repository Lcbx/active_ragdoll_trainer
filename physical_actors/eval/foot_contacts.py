"""Diagnostics derived from loaded floor contact points."""

import numpy as np
import torch

from physical_actors.tasks.step_stop import LOAD_BW


def loaded_foot_motion(env, floor_force):
    """Return per-foot slip speed, loaded status, and mean horizontal contact velocity."""
    robot = env.robot
    contacts = robot.get_contacts(with_entity=env.ground, is_padded=True)
    feet = torch.as_tensor(env.feet, device=env.device) + robot.link_start
    at_a = contacts["link_a"][..., None] == feet
    at_b = contacts["link_b"][..., None] == feet
    valid = contacts["valid_mask"][..., None]
    weights = (torch.where(valid & at_a, contacts["force_a"][..., 2, None], 0)
               + torch.where(valid & at_b, contacts["force_b"][..., 2, None], 0)).clamp_min(0)
    origin = robot.get_links_pos(env.feet)
    radius = torch.where(weights[..., None] > 0, contacts["position"][:, :, None] - origin[:, None], 0)
    angular = robot.get_links_ang(env.feet)
    velocity = robot.get_links_vel(env.feet)[:, None] + torch.linalg.cross(angular[:, None], radius)
    horizontal = velocity[..., :2]
    total = weights.sum(dim=1)
    speed = (horizontal.norm(dim=-1) * weights).sum(dim=1) / total.clamp_min(1e-6)
    mean = (horizontal * weights[..., None]).sum(dim=1) / total[..., None].clamp_min(1e-6)
    loaded = (floor_force[:, env.feet, 2] >= LOAD_BW * env.weight_n) & (total > 0)
    return torch.where(loaded, speed, 0), loaded, mean


class BalanceTrace:
    def __init__(self, env):
        self.env = env
        mass = env.robot.get_links_mass()
        self.mass_fraction = (mass / mass.sum(dim=-1, keepdim=True))[..., None]
        self.samples = []

    def sample(self, force):
        import genesis as gs

        env = self.env
        slip, loaded, foot_velocity = loaded_foot_motion(env, force)
        link_velocity = env.robot.get_links_vel(ref=gs.link_ref_frame.link_COM)[..., :2]
        com_velocity = (link_velocity * self.mass_fraction).sum(dim=1)
        loads = torch.where(loaded, force[:, env.feet, 2], 0)
        mean = (foot_velocity * loads[..., None]).sum(dim=1) / loads.sum(dim=1, keepdim=True).clamp_min(1e-6)
        speed = (com_velocity - mean).norm(dim=1)
        speed = torch.where(loaded.any(dim=1), speed, torch.nan)
        self.samples.append(torch.cat((speed[:, None], slip), dim=1).cpu().numpy())

    def summary(self, column, start, length):
        samples = np.stack([sample[column] for sample in self.samples[start:start + length]])
        speed, slip = samples[:, 0], samples[:, 1:]
        supported = speed[np.isfinite(speed)]
        return dict(com_relative_horizontal_speed_mean_mps=float(supported.mean()) if supported.size else None,
                    supported_samples=int(supported.size),
                    loaded_sole_slip_m=(slip.sum(axis=0) * self.env.cfg.physics_dt).tolist())
