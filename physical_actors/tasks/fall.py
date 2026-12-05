"""P4a pilot scenarios and simulated load criteria."""

from math import cos, isfinite, radians, sin


CONTACT_THRESHOLD_N = 1.0
HARD_CONTACT_N = 1000.0
IMPACT_WINDOW_S = 0.05
SETTLED_SPEED_MPS = 0.1
SETTLED_WINDOW_S = 1.0
PILOT_SECONDS = 6.0
PASSIVE_STEPS = (2, 4)

# Pose frames, heading offset from the cardinal directions, kick speeds.
# The original cardinal sweep was a development panel, not a held-out result.
PILOT_SPLITS = {
    "train": ((6, 8, 10, 12, 14, 17, 19, 21, 23, 25, 27, 29), 0, (0.8, 1.4)),
    "val": ((7, 11, 18, 22, 26), 22.5, (0.9, 1.5)),
    "test": ((9, 13, 20, 24, 28), -22.5, (1.0, 1.6)),
}
EVALUATION_SPLITS = {
    "val": PILOT_SPLITS["val"],
    "test": PILOT_SPLITS["test"],
    "confirm": (PILOT_SPLITS["test"][0], 35, (1.1, 1.7)),
    "residual-confirm": (PILOT_SPLITS["test"][0], 33, (1.15, 1.65)),
    "leg-gain-confirm": (PILOT_SPLITS["test"][0], -18, (1.05, 1.55)),
}

# Rounded from the passive reference panel's 90th percentiles.
HEAD_PEAK_N = 7000.0
CHEST_PEAK_N = 9000.0
HEAD_WINDOW_NS = 70.0
REWARD_WEIGHTS = {
    "head_peak": -2.0, "head_load": -0.5, "chest_peak": -2.0,
    "downward_speed": -0.2, "head_clearance": 0.015, "settling": 0.03,
    "action_rate": -0.01, "failure": -10.0,
}
PEAK_REWARDS = ("additive", "worst_normalized")
CHEST_DESCENT = {
    "height_ramp_m": (0.30, 0.55),
    "downward_speed_band_mps": (0.5, 4.0),
    "stop_at_chest_load_n": HARD_CONTACT_N,
}


def leg_joint_indices(joints):
    return [i for i, joint in enumerate(joints) if joint["body"].startswith(("thigh_", "shin_", "foot_"))]


def validate_neutral_residual_rad(radius):
    if radius is not None and (not isfinite(radius) or radius <= 0):
        raise ValueError("the neutral residual radius must be positive and finite")


def reward_weights(peak_reward, *, chest_descent=False):
    if peak_reward not in PEAK_REWARDS:
        raise ValueError(f"unknown peak reward: {peak_reward}")
    weights = REWARD_WEIGHTS.copy()
    if peak_reward == "worst_normalized":
        weights["worst_normalized_peak"] = weights.pop("head_peak")
        del weights["chest_peak"]
    if chest_descent:
        weights["chest_descent"] = -1.0
    return weights


def chest_descent_cost(height, vertical_speed, chest_peak, dt):
    low, high = CHEST_DESCENT["height_ramp_m"]
    onset, cap = CHEST_DESCENT["downward_speed_band_mps"]
    proximity = ((high - height) / (high - low)).clamp(0, 1)
    excess_speed = (-vertical_speed - onset).clamp(0, cap - onset)
    return proximity * excess_speed.square() * dt * (chest_peak < CHEST_DESCENT["stop_at_chest_load_n"])


def peak_penalty_terms(peaks, previous, peak_reward):
    if peak_reward == "worst_normalized":
        worst = (peaks[:, 0] / HEAD_PEAK_N).maximum(peaks[:, 1] / CHEST_PEAK_N)
        old_worst = (previous[:, 0] / HEAD_PEAK_N).maximum(previous[:, 1] / CHEST_PEAK_N)
        return {"worst_normalized_peak": worst - old_worst}
    return {
        "head_peak": ((peaks[:, 0] - HEAD_PEAK_N).relu() - (previous[:, 0] - HEAD_PEAK_N).relu()) / HEAD_PEAK_N,
        "chest_peak": (peaks[:, 1] - previous[:, 1]) / CHEST_PEAK_N,
    }


def headings(offset):
    return {
        name: (-sin(radians(heading + offset)), cos(radians(heading + offset)), 0.0)
        for name, heading in (("forward", 0), ("backward", 180), ("left", 90), ("right", -90))
    }
