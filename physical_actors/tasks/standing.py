"""Nominal standing task and reward terms."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StandingConfig:
    num_envs: int = 64
    physics_dt: float = 1 / 120
    decimation: int = 2
    episode_seconds: float = 10.0
    reset_clearance_m: float = 0.01
    contact_threshold_n: float = 10.0
    illegal_contact_seconds: float = 0.1
    max_tilt_rad: float = 1.13
    min_pelvis_height_m: float = 0.45
    min_head_height_m: float = 0.65
    action_margin_rad: float = 0.02


REWARD_WEIGHTS = {
    "upright": 1.0, "height": 1.0, "pose": 0.5, "still": 0.5, "support": 0.5,
    "illegal_contact": -1.0, "foot_slip": -0.1, "action_rate": -0.01,
    "torque": -0.1, "joint_velocity": -0.02, "limit_proximity": -0.2,
    "saturation": -0.1, "failure": -10.0,
}


def standing_terms(*, tilt, height_error, pose_error, root_velocity, root_angular_velocity,
                   support, illegal_contacts, foot_speed, foot_contact, action_change,
                   torque_fraction, joint_velocity, range_fraction, failed):
    upright = (-(tilt / 0.3).square()).exp()
    return {
        "upright": upright,
        "height": (-(height_error / 0.1).square()).exp(),
        "pose": upright * (-pose_error / 0.3**2).exp(),
        "still": upright * (
            -(root_velocity[:, :2] / 0.15).square().sum(dim=1)
            - (root_angular_velocity / 0.5).square().sum(dim=1)
        ).exp(),
        "support": support.clamp(0, 1),
        "illegal_contact": illegal_contacts.clamp(max=3),
        "foot_slip": (foot_speed * foot_contact).sum(dim=1),
        "action_rate": action_change.square().sum(dim=1),
        "torque": torque_fraction.square().mean(dim=1),
        "joint_velocity": (joint_velocity / 5).square().mean(dim=1),
        "limit_proximity": ((range_fraction.abs() - 0.9) / 0.1).clamp(0, 1).mean(dim=1),
        "saturation": (torque_fraction.abs() >= 0.95).float().mean(dim=1),
        "failure": failed.float(),
    }
