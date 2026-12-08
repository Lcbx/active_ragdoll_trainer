"""Reset split and reward for the first moving-handoff recovery pilot."""

from math import cos, radians

from physical_actors.tasks.standing import RECOVERY_SPEED_MPS, RECOVERY_TILT_DEG


TRAIN_TICKS = (2, 8)
VALIDATION_TICKS = 16
EPISODE_SECONDS = 4.0
SUPPORT_BW = 0.1
STEP_TRAINING_PANEL = "motor_verified_step_training_v1"
PHASE_TRAINING_PANEL = "motor_verified_step_phases_v1"
STEP_PHASES = ("swing", "touchdown", "load_transfer")
MOTOR_DEVELOPMENT_PANEL = "motor_action_recovery_train_v1"
RESET_WEIGHTS = {"quiet": 0.25, "kick": 0.30, "action_pose": 0.30, "single_support": 0.15}
STEP_RESET_WEIGHTS = {"quiet": 0.25, "kick": 0.20, "action_pose": 0.20, "single_support": 0.10, "step": 0.25}
DISTURBED_RESET_WEIGHTS = {"kick": 0.25, "action_pose": 0.15, "single_support": 0.10, "fall": 0.20, "step": 0.30}
REWARD_WEIGHTS = {"upright_support": 0.6, "settling_progress": 0.6, "hold": 1.5, "pose": 0.15,
                  "slip": -0.08, "action_rate": -0.05, "heavy_body_load": -0.12, "failure": -5.0}
FAILURE_LIMITS = {"pelvis_height_m": 0.32, "head_height_m": 0.35, "torso_tilt_deg": 80.0}
QUIET_UP = cos(radians(RECOVERY_TILT_DEG))
ACTOR_OBSERVATION_GROUPS = {"recovery": "obs_recovery", "limbs": "obs_limbs"}


def training_pools(cases, *, disturbed_only=False):
    pools = {name: [] for name in (DISTURBED_RESET_WEIGHTS if disturbed_only else RESET_WEIGHTS) if name != "step"}
    for row in cases:
        family = row["family"]
        if row["passive_steps"] not in TRAIN_TICKS:
            continue
        if family == "quiet":
            if not disturbed_only:
                pools["quiet"].append(row)
        elif family == "air_to_ground":
            if disturbed_only:
                pools["fall"].append(row)
        elif family == "off_balance":
            pools["kick"].append(row)
        elif family == "action_pose":
            name = "single_support" if row["handoff_loaded_feet"] == 1 else "action_pose"
            pools[name].append(row)
    if any(not pool for pool in pools.values()):
        raise ValueError("the development report must supply every recovery reset pool")
    return pools


def step_training_cases(report):
    if report.get("panel") != STEP_TRAINING_PANEL or report.get("split") != "train":
        raise ValueError("a training-only motor-verified step bank is required")
    rows = report["cases"]
    outcomes = ("foot_only_recovery", "recovered_after_nonfoot_contact")
    if (not rows or len({row["id"] for row in rows}) != len(rows)
            or any(row["passive_steps"] not in TRAIN_TICKS or row["family"] not in ("off_balance", "action_pose")
                   or row["parent"]["outcome"] not in ("timeout", "settled_landing")
                   or row["correction"]["outcome"] not in outcomes
                   or not row["correction"]["load_bearing_steps"] for row in rows)):
        raise ValueError("step bank must contain distinct verified saves at training timings")
    return rows


def phase_training_cases(report, step_rows):
    if report.get("panel") != PHASE_TRAINING_PANEL or report.get("split") != "train":
        raise ValueError("a training-only motor-verified step phase bank is required")
    rows = report["cases"]
    keys = {(row["source_id"], row["phase"]) for row in rows}
    sources = {row["id"] for row in step_rows}
    if (len(keys) != len(rows) or {phase for _, phase in keys} != set(STEP_PHASES)
            or any(source not in sources for source, _ in keys)
            or any(row["verification"]["outcome"] != "foot_only_recovery"
                   or row["verification"]["crossed_training_failure_limit"] is not False for row in rows)):
        raise ValueError("phase bank must supply distinct, verified resets for each step phase")
    return {phase: [row for row in rows if row["phase"] == phase] for phase in STEP_PHASES}


def recovery_terms(*, up, speed, support, nonfoot, streak, pose_error, slip, action_change, body_load, failed):
    upright_support = up.clamp(0, 1).pow(4) * support.clamp(0, 1)
    slowing = (1 + (speed / (3 * RECOVERY_SPEED_MPS)).square()).reciprocal()
    return dict(upright_support=upright_support, settling_progress=upright_support * slowing * ~nonfoot,
                hold=streak, pose=streak * (-pose_error / 0.3**2).exp(), slip=slip,
                action_rate=action_change.square().mean(dim=1), heavy_body_load=(body_load - 1).clamp(0, 4),
                failure=failed.float())
