"""Standing task settings and reward terms."""

from dataclasses import dataclass
from math import ceil, isfinite


# Sustained-settling checkpoints predating these fields used these values.
LEGACY_SETTLING_RAMP = {
    "settling_speed_mps": 0.1,
    "settling_tilt_deg": 5.0,
    "settling_window_s": 1.0,
}


@dataclass(frozen=True)
class PushSchedule:
    """One horizontal, mass-proportional impulse per selected training episode."""

    time_s: tuple[float, float] = (3.0, 8.0)
    impulse_per_mass_mps: tuple[float, float] = (0.1, 0.3)
    push_free_fraction: float = 0.25
    heading_deg: tuple[float, float] | None = None

    def control_steps(self, dt, horizon):
        earliest, latest = self.time_s
        weakest, strongest = self.impulse_per_mass_mps
        if not (0 < earliest <= latest < float("inf") and 0 < weakest <= strongest < float("inf")
                and isfinite(self.push_free_fraction) and 0 <= self.push_free_fraction < 1):
            raise ValueError("pushes require positive ordered times and strengths and a push-free fraction in [0, 1)")
        if self.heading_deg is not None:
            lower, upper = self.heading_deg
            if not (isfinite(lower) and isfinite(upper) and 0 <= upper - lower <= 360):
                raise ValueError("push headings require finite ordered bounds spanning at most 360 degrees")
        # Compare actual control times so a rounded division cannot exclude an exact boundary.
        first, last = round(earliest / dt), round(latest / dt)
        if first * dt < earliest:
            first += 1
        if last * dt > latest:
            last -= 1
        if first > last:
            raise ValueError("push schedule must contain a control boundary")
        if last + ceil(RECOVERY_WINDOW_S / dt) > horizon:
            raise ValueError("push schedule must leave a full recovery window after the latest push")
        return first, last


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
    directional_action_scale: bool = False
    perturbed_starts: bool = False
    observation_noise: bool = False
    domain_randomization: bool = False
    horizontal_speed_penalty: float = 0.0
    settling_reward_weight: float = 0.0
    sustained_settling: bool = False
    settling_speed_mps: float = LEGACY_SETTLING_RAMP["settling_speed_mps"]
    settling_tilt_deg: float = LEGACY_SETTLING_RAMP["settling_tilt_deg"]
    settling_window_s: float = LEGACY_SETTLING_RAMP["settling_window_s"]
    nominal_start_fraction: float = 0.0
    push_schedule: PushSchedule | None = None
    forward_commands: bool = False
    step_and_stop: bool = False
    two_step: bool = False
    rig: str = "humanoid_v0"

    def episode_timing(self):
        if self.decimation < 1 or any(
            not isfinite(value) or value <= 0 for value in (self.physics_dt, self.episode_seconds)
        ):
            raise ValueError("positive episode timing and decimation are required")
        dt = self.physics_dt * self.decimation
        return dt, ceil(self.episode_seconds / dt)


START_STAGES = ((0.1, 5), (0.2, 10), (0.3, 15))
START_SPEED_LIMIT = 0.3
RECOVERY_WINDOW_S = 1.0
RECOVERY_TILT_DEG = 5.0
RECOVERY_SPEED_MPS = 0.1
OBSERVATION_NOISE = {
    "root_angular_velocity": 0.2,
    "gravity_direction": 0.05,
    "root_linear_velocity": 0.1,
    "joint_position_offset": 0.01,
    "joint_velocity": 1.5,
}
FOOT_CONTACT_FLIP_PROBABILITY = 0.01
DOMAIN_RANGES = {
    "friction": (0.5, 1.25),
    "mass_scale": (0.9, 1.1),
    "kp_scale": (0.9, 1.1),
    "kd_scale": (0.9, 1.1),
    "torque_cap_scale": (0.9, 1.1),
    "action_delay_steps": (0, 1),
}


REWARD_WEIGHTS = {
    "upright": 1.0, "height": 1.0, "pose": 0.5, "still": 0.5, "support": 0.5,
    "illegal_contact": -1.0, "foot_slip": -0.1, "action_rate": -0.01,
    "torque": -0.1, "joint_velocity": -0.02, "limit_proximity": -0.2,
    "saturation": -0.1, "failure": -10.0,
}


def standing_terms(*, tilt, height_error, pose_error, root_velocity, root_angular_velocity,
                   support, illegal_contacts, foot_speed, foot_contact, action_change,
                   torque_fraction, joint_velocity, range_fraction, failed,
                   penalize_horizontal_speed=False, reward_settling=False):
    upright = (-(tilt / 0.3).square()).exp()
    terms = {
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
    if penalize_horizontal_speed:
        terms["pelvis_horizontal_speed"] = root_velocity[:, :2].norm(dim=1)
    if reward_settling:
        speed_squared = (root_velocity[:, :2] / 0.15).square().sum(dim=1)
        terms["settling"] = upright * terms["support"] * (1 + speed_squared).reciprocal()
    return terms
