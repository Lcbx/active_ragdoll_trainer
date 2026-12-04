"""Map quiet supported recovery on paired standing starts and horizontal pushes."""

import argparse
from hashlib import file_digest
import json
from math import pi
from pathlib import Path
from statistics import median

from physical_actors.eval.gates import STAGE_SUCCESS_FRACTION
from physical_actors.eval.standing import (
    FOOT_POSITION_COLUMNS, SPLIT_STARTS, TRACE_COLUMNS, _rollout, kick_window, scenarios, standing_session,
)
from physical_actors.tasks.standing import RECOVERY_SPEED_MPS, RECOVERY_TILT_DEG, RECOVERY_WINDOW_S, START_STAGES


DIRECTIONS = ("forward", "forward-left", "left", "back-left", "back", "back-right", "right", "forward-right")
STRENGTHS = (0.20, 0.25, 0.275, 0.30, 0.35)
TIMINGS = (0.10, 4.0)
SEEDS_PER_CELL = 20
MILD_STAGE = 0
MIN_AIR_STEPS = 2
MIN_STEP_TRAVEL_M = 0.05
GRID_COLUMNS = (*TRACE_COLUMNS, *FOOT_POSITION_COLUMNS)


def conditions():
    # +Y is forward and +X is right. Positive yaw rotates forward toward the left.
    return [("none", 0.0, 0.0)] + [
        (name, strength, pi / 2 + index * pi / 4)
        for index, name in enumerate(DIRECTIONS)
        for strength in STRENGTHS
    ]


def trace_diagnostics(trace, kick_step, recovery_steps, dt):
    import numpy as np

    def column(name):
        return trace[:, :, GRID_COLUMNS.index(name)]

    speed = column("pelvis_horizontal_speed_mps")
    tilt = column("tilt_deg")
    contacts = np.stack((column("left_foot_contact") == 1, column("right_foot_contact") == 1), axis=-1)
    quiet = (speed < RECOVERY_SPEED_MPS) & (tilt < RECOVERY_TILT_DEG) & contacts.any(axis=-1)
    # The first full supported window can end before the final recovery window.
    quiet_windows = np.lib.stride_tricks.sliding_window_view(quiet[kick_step:], recovery_steps, axis=0).all(axis=-1)
    first = quiet_windows.argmax(axis=0) + recovery_steps
    first = np.where(quiet_windows.any(axis=0), first * dt, np.nan)

    feet = trace[:, :, -len(FOOT_POSITION_COLUMNS):].reshape(*trace.shape[:2], 2, 2)
    # Compare each touchdown to the last observed contact. A foot without a prior
    # observed contact has no displacement reference.
    frame = np.arange(len(trace))[:, None, None]
    prior = np.maximum.accumulate(np.where(contacts, frame, -1), axis=0)[:-1]
    anchor = np.take_along_axis(feet, prior.clip(min=0)[..., None], axis=0)
    travel = np.linalg.norm(feet[1:] - anchor, axis=-1)
    landings = (contacts[1:] & (prior >= 0) & (frame[1:] - prior > MIN_AIR_STEPS)
                & (travel >= MIN_STEP_TRAVEL_M) & (frame[1:] >= kick_step))

    return {"pre_push_speed_mps": speed[kick_step - 1], "pre_push_tilt_deg": tilt[kick_step - 1],
            "pre_push_quiet_supported": quiet[kick_step - 1],
            "first_supported_window_seconds": first, "estimated_post_push_steps": landings.sum(axis=(0, 2)),
            "peak_post_push_touchdown_travel_m": np.where(landings, travel, 0).max(axis=(0, 2))}


def summarize(rows, controls):
    delivered = [row for row in rows if row["reached_push_time"]]
    settled = [row["first_supported_window_seconds"] for row in delivered
               if row["supported_recovery"] and row["first_supported_window_seconds"] is not None]
    outcomes = {name: sum(row["outcome"] == name for row in rows)
                for name in ("survived", "fell", "simulation_fault", "invalid_action")}
    count = sum(row["supported_recovery"] for row in rows)
    return {
        "trials": len(rows), "reached_push_time": len(delivered), "outcomes": outcomes,
        "supported_recoveries": count, "supported_recovery_fraction": count / len(rows),
        "pre_push_quiet_supported": sum(row["pre_push_quiet_supported"] for row in delivered),
        "median_first_supported_window_s_among_recovered": median(settled) if settled else None,
        "recovered_with_estimated_step": sum(row["supported_recovery"] and row["estimated_post_push_steps"] > 0
                                             for row in rows),
        "gains_vs_push_free": sum(row["supported_recovery"] and not control["supported_recovery"]
                                 for row, control in zip(rows, controls, strict=True)),
        "losses_vs_push_free": sum(control["supported_recovery"] and not row["supported_recovery"]
                                  for row, control in zip(rows, controls, strict=True)),
    }


def evaluate_checkpoint(checkpoint, *, split, backend, start, episode_seconds, cells=None,
                        seeds_per_cell=SEEDS_PER_CELL):
    import genesis as gs
    import numpy as np
    import torch

    starts = scenarios(split, seeds_per_cell)
    cells = conditions() if cells is None else cells
    if not cells or cells[0][1] != 0:
        raise ValueError("the first push grid cell must be a push-free control")
    trials = starts * len(cells)
    seeds, yaw = map(list, zip(*trials, strict=True))
    kicks = [(angle + offset, strength) for _, strength, offset in cells for _, angle in starts]
    varied = start == "off-balance"
    with standing_session(trials, checkpoint=checkpoint, ankle_feedback=False, episode_seconds=episode_seconds,
                          backend=backend, scenario="varied-kick" if varied else "kick",
                          start_stage=MILD_STAGE if varied else None) as session:
        env, policy, policy_name, versions, iteration = session
        yaw_tensor = env.previous_action.new_tensor(yaw)
        initial = [env.robot.get_qpos().clone(), env.robot.get_dofs_velocity().clone()]
        for state in initial:
            if not torch.equal(state.reshape(len(cells), seeds_per_cell, -1),
                               state[:seeds_per_cell].expand(len(cells), -1, -1)):
                raise RuntimeError("paired starts differ across push conditions")
        trace = torch.empty((env.max_episode_length, len(trials), len(GRID_COLUMNS)), device=env.device)
        results = []
        for timing_index, timing in enumerate(TIMINGS):
            if timing_index:
                with torch.inference_mode():
                    env.scene.reset()
                    env.reset_all(yaw=yaw_tensor, trial_seeds=seeds)
                if not all(torch.equal(a, b) for a, b in zip(
                    initial, (env.robot.get_qpos(), env.robot.get_dofs_velocity()), strict=True,
                )):
                    raise RuntimeError("paired starts differ across push times")
            kick_step, window = kick_window(env, timing)
            trace.fill_(torch.nan)
            rows = _rollout(env, policy, trials, kick=True, track_support=True, kick_conditions=kicks,
                            kick_time_seconds=timing, trace=trace, trace_columns=GRID_COLUMNS, trace_feet=True)
            samples = trace.cpu().numpy()
            for index, row in enumerate(rows):
                if row["outcome"] == "fell":
                    samples[round(row["duration_seconds"] / env.dt) - 1, index] = np.nan
            diagnostics = trace_diagnostics(samples, kick_step, window, env.dt)
            for index, row in enumerate(rows):
                row["reached_push_time"] = round(row["duration_seconds"] / env.dt) > kick_step
                for key, values in diagnostics.items():
                    value = values[index].item()
                    row[key] = None if isinstance(value, float) and not np.isfinite(value) else value
            controls = rows[:seeds_per_cell]
            pre_push = samples[:kick_step, :, :].reshape(kick_step, len(cells), seeds_per_cell, -1)
            valid_matches = np.array_equal(np.isfinite(pre_push), np.broadcast_to(np.isfinite(pre_push[:, :1]),
                                                                                 pre_push.shape))
            max_difference = float(np.nan_to_num(np.abs(pre_push - pre_push[:, :1]), nan=0).max())
            if not valid_matches or max_difference > 1e-4:
                raise RuntimeError(f"paired trajectories diverged before the push by {max_difference:g}")
            grouped = []
            for index, (direction, strength, _) in enumerate(cells):
                group = rows[index * seeds_per_cell:(index + 1) * seeds_per_cell]
                grouped.append({"direction": direction, "strength_mps": strength,
                                "summary": summarize(group, controls), "episodes": group})
            results.append({"requested_push_seconds": timing, "push_seconds": kick_step * env.dt,
                            "max_pre_push_trace_difference": max_difference, "cells": grouped})
            print(f"{checkpoint.name} {start} at {timing:g}s done", flush=True)
        with Path(checkpoint).open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        poses, velocities = (state[:seeds_per_cell].tolist() for state in initial)
        return {"policy": policy_name, "checkpoint_sha256": digest, "checkpoint_iteration": iteration,
                "start": start, "start_stage": MILD_STAGE if varied else None, "backend": gs.backend.name,
                "requested_backend": backend, "device": str(env.device), "versions": versions,
                "rig_sha256": env.contract["mjcf_sha256"], "task": env.contract["task"],
                "control_dt_seconds": env.dt, "time_limit_seconds": env.max_episode_length * env.dt,
                "initial_states": [{"seed": seed, "yaw_rad": angle, "qpos": pose, "dof_velocity": velocity}
                                   for (seed, angle), pose, velocity in zip(starts, poses, velocities, strict=True)],
                "timings": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--start", choices=("quiet", "off-balance"), required=True)
    parser.add_argument("--split", choices=SPLIT_STARTS, default="val")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--directions", nargs="+", choices=DIRECTIONS, default=DIRECTIONS)
    parser.add_argument("--strengths", nargs="+", type=float, choices=STRENGTHS, default=STRENGTHS)
    parser.add_argument("--seeds-per-cell", type=int, default=SEEDS_PER_CELL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    cells = [cell for cell in conditions() if cell[1] == 0
             or (cell[0] in args.directions and cell[1] in args.strengths)]
    report = evaluate_checkpoint(args.checkpoint, split=args.split, backend=args.backend, start=args.start,
                                 episode_seconds=20, cells=cells, seeds_per_cell=args.seeds_per_cell)
    report.update(split=args.split, heading_frame="pelvis heading at reset",
                  recovery_window_seconds=RECOVERY_WINDOW_S, recovery_speed_limit_mps=RECOVERY_SPEED_MPS,
                  recovery_tilt_limit_deg=RECOVERY_TILT_DEG, stage_reference_fraction=STAGE_SUCCESS_FRACTION,
                  step_min_air_control_intervals=MIN_AIR_STEPS, step_min_travel_m=MIN_STEP_TRAVEL_M,
                  start_stage_joint_rad_and_tilt_deg=START_STAGES[MILD_STAGE] if args.start == "off-balance" else None)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
