"""Reward and standing gate for recovery from settled fallen states."""

from physical_actors.tasks.standing import RECOVERY_SPEED_MPS, RECOVERY_TILT_DEG, RECOVERY_WINDOW_S, REWARD_WEIGHTS


EPISODE_SECONDS = 12.0
HEIGHT_TOLERANCE_M = 0.10
FEET_DISTANCE_M = 0.30
PROGRESS_WEIGHT = 4.0
ALIGNMENT_WEIGHT = 0.5
DENSE_SCALE_PER_SECOND = 0.2
SUCCESS_REWARD = 10.0
TIME_COST = 0.01
LEGACY_CONTRACT_VERSION = 1
CONTRACT_VERSION = 2


def torso_progress(height, start, nominal):
    return ((height - start) / (nominal - start).clamp_min(0.01)).clamp(0, 1)


def standing_gate(tilt, height_error, root_speed, feet, nonfoot):
    return ((tilt.rad2deg() < RECOVERY_TILT_DEG) & (height_error.abs() < HEIGHT_TOLERANCE_M)
            & (root_speed < RECOVERY_SPEED_MPS) & feet.all(dim=1) & ~nonfoot)


def update_hold(streak, standing, required_steps):
    next_streak = (streak + 1).clamp_max(required_steps) * standing
    return next_streak, standing & (streak == required_steps - 1)


def contract(version=CONTRACT_VERSION):
    return {
        "version": version, "hold_seconds": RECOVERY_WINDOW_S, "tilt_deg": RECOVERY_TILT_DEG,
        "speed_mps": RECOVERY_SPEED_MPS, "height_tolerance_m": HEIGHT_TOLERANCE_M,
        "feet_distance_m": FEET_DISTANCE_M, "progress_weight": PROGRESS_WEIGHT,
        "alignment_weight": ALIGNMENT_WEIGHT, "dense_scale_per_second": DENSE_SCALE_PER_SECOND,
        "success_reward": SUCCESS_REWARD,
        "time_cost": TIME_COST, "standing_reward_weights": REWARD_WEIGHTS,
    }
