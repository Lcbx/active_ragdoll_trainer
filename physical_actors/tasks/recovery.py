"""Reset split and reward for the first moving-handoff recovery pilot."""

from math import cos, radians

from physical_actors.tasks.standing import RECOVERY_SPEED_MPS, RECOVERY_TILT_DEG


TRAIN_TICKS = (2, 8)
VALIDATION_TICKS = 16
EPISODE_SECONDS = 4.0
SUPPORT_BW = 0.1
RESET_WEIGHTS = {"quiet": 0.25, "kick": 0.30, "action_pose": 0.30, "single_support": 0.15}
REWARD_WEIGHTS = {"upright_support": 0.6, "settling_progress": 0.6, "hold": 1.5, "pose": 0.15,
                  "slip": -0.08, "action_rate": -0.05, "heavy_body_load": -0.12, "failure": -5.0}
FAILURE_LIMITS = {"pelvis_height_m": 0.32, "head_height_m": 0.35, "torso_tilt_deg": 80.0}
QUIET_UP = cos(radians(RECOVERY_TILT_DEG))


def training_pools(cases):
    pools = {name: [] for name in RESET_WEIGHTS}
    for row in cases:
        family = row["family"]
        if row["passive_steps"] not in TRAIN_TICKS or family == "air_to_ground":
            continue
        if family == "quiet":
            pools["quiet"].append(row)
        elif family == "off_balance":
            pools["kick"].append(row)
        elif family == "action_pose":
            name = "single_support" if row["handoff_loaded_feet"] == 1 else "action_pose"
            pools[name].append(row)
    if any(not pool for pool in pools.values()):
        raise ValueError("the development report must supply every recovery reset pool")
    return pools


def recovery_terms(*, up, speed, support, nonfoot, streak, pose_error, slip, action_change, body_load, failed):
    upright_support = up.clamp(0, 1).pow(4) * support.clamp(0, 1)
    slowing = (1 + (speed / (3 * RECOVERY_SPEED_MPS)).square()).reciprocal()
    return dict(upright_support=upright_support, settling_progress=upright_support * slowing * ~nonfoot,
                hold=streak, pose=streak * (-pose_error / 0.3**2).exp(), slip=slip,
                action_rate=action_change.square().mean(dim=1), heavy_body_load=(body_load - 1).clamp(0, 4),
                failure=failed.float())
