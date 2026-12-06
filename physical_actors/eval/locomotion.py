"""Paired P2 start, forward motion and stop replay on flat ground."""

import argparse
import json
from math import ceil, isfinite
from pathlib import Path

from physical_actors.checkpoints import file_sha256
from physical_actors.eval.gates import STAGE_SUCCESS_FRACTION
from physical_actors.eval.standing import SPLIT_STARTS, TRACE_COLUMNS, _rollout, scenarios, standing_session
from physical_actors.tasks.standing import RECOVERY_WINDOW_S


START_S = 2.0
STOP_S = 6.0
EPISODE_S = 10.0
VELOCITY_COLUMNS = ("pelvis_right_mps", "pelvis_forward_mps", "pelvis_yaw_rate_radps")
LOCOMOTION_COLUMNS = TRACE_COLUMNS + VELOCITY_COLUMNS


def set_forward_command(env, speed):
    first, stop = ceil(START_S / env.dt), ceil(STOP_S / env.dt)
    if first >= stop or stop + ceil(RECOVERY_WINDOW_S / env.dt) > env.max_episode_length:
        raise ValueError("control interval must allow a moving phase and a full post-stop window")
    if env.cfg.forward_commands:
        env.move_steps[:, 0] = first
        env.move_steps[:, 1] = stop
        env.forward_speed[:] = speed
    return first, stop


def score(trace, rows, *, first, stop, speed, actor_receives_command=True):
    import numpy as np

    def column(name):
        return trace[:, :, LOCOMOTION_COLUMNS.index(name)]

    valid = np.isfinite(column("pelvis_forward_mps"))
    moving = slice(first, stop)
    error_squared = column("pelvis_right_mps")[moving] ** 2 + (column("pelvis_forward_mps")[moving] - speed) ** 2
    valid_move = valid[moving]
    contacts = np.stack((column("left_foot_contact") == 1, column("right_foot_contact") == 1), axis=-1)
    feet = contacts[moving]
    transitions = valid[first - 1:stop - 1] & valid_move
    touchdowns = ((~contacts[first - 1:stop - 1] & feet) & transitions[..., None]).sum(axis=0)
    single_support = ((feet.sum(axis=2) == 1) & valid_move).sum(axis=0)
    no_support = ((feet.sum(axis=2) == 0) & valid_move).sum(axis=0)
    survived = sum(row["outcome"] == "survived" for row in rows)
    settled = sum(row["supported_recovery"] for row in rows)
    survived_with_forward_motion = 0
    for index, row in enumerate(rows):
        samples = valid_move[:, index]
        mean_forward = (float(column("pelvis_forward_mps")[moving][samples, index].mean())
                        if samples.any() else None)
        if row["outcome"] == "survived" and samples.all() and mean_forward >= 0.5 * speed:
            survived_with_forward_motion += 1
        row.update(
            move_samples=int(samples.sum()),
            tracking_rmse_mps=float(np.sqrt(error_squared[samples, index].mean())) if samples.any() else None,
            mean_forward_speed_mps=mean_forward,
            touchdown_counts=touchdowns[index].tolist(), single_support_steps=int(single_support[index]),
            unsupported_steps=int(no_support[index]),
        )
    rmse = float(np.sqrt(error_squared[valid_move].mean())) if valid_move.any() else None
    sample_fraction = float(valid_move.mean())
    return {
        "episodes": len(rows), "tracking_rmse_mps": rmse, "move_sample_fraction": sample_fraction,
        "survived": survived, "settled_after_stop": settled,
        "survived_with_forward_motion": survived_with_forward_motion,
        "episodes_with_moving_touchdown": int((touchdowns.sum(axis=1) > 0).sum()),
        "episodes_with_both_feet_touching_down": int((touchdowns > 0).all(axis=1).sum()),
        "gate_fractions": {"survived_with_forward_motion": STAGE_SUCCESS_FRACTION},
        "pilot_thresholds_met": (actor_receives_command and rmse is not None and rmse < 0.2
                                 and survived_with_forward_motion >= STAGE_SUCCESS_FRACTION * len(rows)),
    }


def evaluate(checkpoint, *, backend="cpu", split="val", episodes=64, speed=0.3, trace_output=None):
    import numpy as np
    import torch

    if not isfinite(speed) or speed <= 0:
        raise ValueError("forward command must be finite and positive")
    if trace_output is not None and Path(trace_output).exists():
        raise FileExistsError(trace_output)
    trials = scenarios(split, episodes)
    with standing_session(trials, checkpoint=checkpoint, ankle_feedback=False, episode_seconds=EPISODE_S,
                          backend=backend, scenario="nominal") as (env, policy, name, versions, iteration):
        import genesis as gs

        first, stop = set_forward_command(env, speed)
        qpos = env.robot.get_qpos().tolist()
        dof_velocity = env.robot.get_dofs_velocity().tolist()
        trace = torch.full((env.max_episode_length, episodes, len(LOCOMOTION_COLUMNS)), torch.nan, device=env.device)
        rows = _rollout(env, policy, trials, track_support=True, trace=trace, trace_columns=LOCOMOTION_COLUMNS)
        trace = trace.cpu().numpy()
        report = {
            "checkpoint": name, "checkpoint_sha256": file_sha256(checkpoint),
            "checkpoint_iteration": iteration, "versions": versions, "backend": gs.backend.name,
            "split": split, "control_dt_s": env.dt, "control_steps": env.max_episode_length,
            "start_step": first, "stop_step": stop, "forward_speed_mps": speed,
            "actor_receives_command": env.cfg.forward_commands, "action_selection": "mean",
            "initial_qpos": qpos, "initial_dof_velocity": dof_velocity,
            "summary": score(trace, rows, first=first, stop=stop, speed=speed,
                             actor_receives_command=env.cfg.forward_commands), "trials": rows,
        }
    if trace_output is not None:
        command = np.zeros((len(trace), 3))
        command[first:stop, 1] = speed
        with Path(trace_output).open("xb") as file:
            np.savez_compressed(file, trace=trace, columns=LOCOMOTION_COLUMNS, target_command=command,
                                seeds=[seed for seed, _ in trials], control_dt_s=report["control_dt_s"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--split", choices=SPLIT_STARTS, default="val")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--speed", type=float, default=0.3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-output", type=Path)
    args = parser.parse_args()
    if args.trace_output is not None and args.output is not None and args.trace_output.resolve() == args.output.resolve():
        parser.error("--output and --trace-output must be different files")
    if args.output is not None and args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = evaluate(args.checkpoint, backend=args.backend, split=args.split, episodes=args.episodes,
                      speed=args.speed, trace_output=args.trace_output)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
