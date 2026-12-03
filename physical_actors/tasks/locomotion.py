"""First P2 curriculum on flat ground."""

from math import ceil, floor


STANDING_COMMAND_OBSERVATION = ["command (zero for standing)", 3, "heading", "m/s, m/s, rad/s", 1.0]
VELOCITY_COMMAND_OBSERVATION = ["velocity_command", 3, "heading", "right m/s, forward m/s, yaw rad/s", 1.0]
START_TIME_S = (1.0, 3.0)
MOVE_DURATION_S = (3.0, 5.0)
FORWARD_SPEED_MPS = (0.15, 0.4)
QUIET_EPISODE_FRACTION = 0.2
TRACKING_SIGMA = 0.25
POSE_SIGMA_RAD = 0.6
MOVING_POSE_WEIGHT_RATIO = 0.4
AIR_TIME_BASELINE_S = 0.25
AIR_TIME_MAX_REWARD = 0.15
REWARD_WEIGHTS = {
    "linear_tracking": 2.0, "yaw_tracking": 1.0, "air_time": 1.0,
    "flight": -1.0, "action_rate": -0.02,
}


def command_contract(dt, horizon):
    start, duration = command_steps(dt, horizon)
    return {
        "version": 2, "start_steps": start, "move_duration_steps": duration,
        "forward_speed_mps": FORWARD_SPEED_MPS, "quiet_episode_fraction": QUIET_EPISODE_FRACTION,
        "tracking_sigma": TRACKING_SIGMA, "moving_pose_sigma_rad": POSE_SIGMA_RAD,
        "moving_to_standing_pose_weight_ratio": MOVING_POSE_WEIGHT_RATIO,
        "air_time_baseline_s": AIR_TIME_BASELINE_S, "air_time_max_reward": AIR_TIME_MAX_REWARD,
    }


def command_steps(dt, horizon):
    start = ceil(START_TIME_S[0] / dt), floor(START_TIME_S[1] / dt)
    duration = ceil(MOVE_DURATION_S[0] / dt), floor(MOVE_DURATION_S[1] / dt)
    if start[0] > start[1] or duration[0] > duration[1]:
        raise ValueError("P2 start and duration ranges must contain control steps")
    if start[1] + duration[1] + ceil(1.0 / dt) > horizon:
        raise ValueError("P2 training requires at least one second after every command ends")
    return start, duration


def heading_velocity(world_velocity, forward_axis):
    """Horizontal m/s in the yaw frame, ordered right then forward."""
    import torch

    forward = forward_axis[:, :2]
    forward = forward / forward.norm(dim=1, keepdim=True).clamp_min(1e-8)
    x, y = world_velocity[:, :2].unbind(dim=1)
    fx, fy = forward.unbind(dim=1)
    return torch.stack((fy * x - fx * y, fx * x + fy * y), dim=1)


def locomotion_terms(terms, *, command, velocity, yaw_rate, tilt, pose_error, feet, air_time, dt):
    moving = command[:, 1] > 0
    terms["linear_tracking"] = (-((velocity - command[:, :2]) / TRACKING_SIGMA).square().sum(dim=1)).exp()
    terms["yaw_tracking"] = (-((yaw_rate - command[:, 2]) / TRACKING_SIGMA).square()).exp()
    # Keep the quieter standing objective during zero commands.
    moving_pose = (-(tilt / 0.3).square() - pose_error / POSE_SIGMA_RAD**2).exp()
    terms["pose"] = terms["pose"].where(~moving, MOVING_POSE_WEIGHT_RATIO * moving_pose)
    terms["still"] *= ~moving
    touchdown = feet & (air_time > 0)
    landing_reward = ((air_time - AIR_TIME_BASELINE_S) * touchdown).sum(dim=1)
    terms["air_time"] = landing_reward.clamp(0, AIR_TIME_MAX_REWARD) * moving
    terms["flight"] = ~feet.any(dim=1)
    return (air_time + dt).masked_fill(feet, 0)
