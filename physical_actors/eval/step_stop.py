"""Replay a brief forward cue and paired zero-cue trials with mean actions."""

import argparse
from hashlib import sha256
import json
from math import cos, sin
from pathlib import Path
from random import Random

from physical_actors.eval.standing import SPLIT_STARTS, scenarios, standing_session
from physical_actors.tasks import step_stop
from physical_actors.tasks.standing import START_STAGES


STEP_GATE = 0.80
ZERO_CUE_GATE = 0.95
TRACE_COLUMNS = (
    "left_clearance_m", "right_clearance_m", "left_advance_m", "right_advance_m",
    "left_contact", "right_contact", "left_load_bw", "right_load_bw", "quiet", "command_forward_mps",
)


def _replay(env, policy, onsets, cue_steps, after_steps, forward_axis, *, collect_trace):
    import torch

    count = env.num_envs // 2
    requested = torch.arange(env.num_envs, device=env.device) < count
    if env.cfg.forward_commands:
        env.move_steps[:, 0] = onsets
        env.move_steps[:, 1] = onsets + cue_steps
        env.forward_speed[:] = step_stop.SPEED_MPS * requested
    end = onsets + cue_steps + after_steps
    tracker = step_stop.StepTracker(env.neutral, env.num_envs, env.dt)
    prequiet = torch.zeros_like(requested)
    settled = torch.zeros_like(requested)
    quiet_without_cue = torch.ones_like(requested)
    advance = env.neutral.new_zeros((env.num_envs, 2))
    first_landing = torch.zeros_like(onsets)
    outcome = torch.zeros_like(onsets)
    traces = []
    obs = env.get_observations()
    zero = torch.zeros_like(env.previous_action)
    zero_speed = torch.zeros_like(onsets, dtype=env.neutral.dtype)
    for step in range(int(end.max().item())):
        active = (outcome == 0) & (step < end)
        if not active.any():
            break
        command = env.commands[:, 1] if env.cfg.forward_commands else zero_speed
        obs, _, done, extras = env.step(torch.where(active[:, None], policy(obs), zero), collect_step=True,
                                        collect_metrics=True, auto_reset=False)
        metrics = extras["standing_metrics"]
        sample = extras["step_sample"]
        fault, invalid = metrics["simulation_fault"], metrics["invalid_action"]
        usable = active & ~fault & ~invalid & (~done | extras["time_outs"])
        quiet = usable & sample["quiet"]
        onset = step == onsets
        prequiet |= onset & (tracker.quiet_run >= tracker.quiet_steps)
        window = usable & (step >= onsets)
        forward = (sample["center"][..., :2] * forward_axis[:, None]).sum(dim=-1)
        tracker.update(onset=onset, window=window, cue=command > 0, forward=forward,
                       lowest=sample["lowest"], contact=sample["contact"], load=sample["load"], quiet=quiet)
        first_landing = torch.where((first_landing == 0) & tracker.landings.any(dim=1), step + 1 - onsets, first_landing)
        quiet_without_cue &= ~(active & (step >= onsets)) | quiet
        last = step + 1 == end
        settled |= last & (tracker.quiet_run >= tracker.quiet_steps)
        advance = torch.where(last[:, None], forward - tracker.origin, advance)
        status = torch.where(fault, 3, torch.where(invalid, 4, torch.where(usable, 1, 2)))
        outcome = torch.where(active & (done | last), status, outcome)
        if collect_trace:
            frame = torch.cat((sample["lowest"], forward - tracker.origin, sample["contact"], sample["load"],
                               quiet[:, None], command[:, None]), dim=1)
            traces.append(torch.where((active & ~fault & ~invalid)[:, None], frame, torch.nan))
    retained = (tracker.loaded & (advance >= step_stop.RETAIN_M)).any(dim=1)
    single_step = tracker.landings.sum(dim=1) == 1
    success = prequiet & (outcome == 1) & single_step & tracker.first_started_on_cue & retained & settled
    quiet_control = prequiet & (outcome == 1) & quiet_without_cue & ~tracker.landings.any(dim=1)
    return {
        "outcome": outcome.tolist(), "prequiet": prequiet.tolist(), "settled": settled.tolist(),
        "qualified_landings": tracker.landings.tolist(), "loaded": tracker.loaded.tolist(),
        "first_swing_started_on_cue": tracker.first_started_on_cue.tolist(),
        "retained": retained.tolist(), "first_touchdown_step": first_landing.tolist(),
        "success": success.tolist(), "quiet_control": quiet_control.tolist(),
    }, torch.stack(traces).cpu().numpy() if collect_trace else None


def evaluate(checkpoint, *, backend="cpu", split="val", episodes=64, start_stage=None, trace_output=None):
    import numpy as np
    import torch

    if trace_output is not None and Path(trace_output).exists():
        raise FileExistsError(trace_output)
    trials = scenarios(split, episodes)
    scenario = "nominal" if start_stage is None else "varied-clean"
    with standing_session(trials * 2, checkpoint=checkpoint, ankle_feedback=False, episode_seconds=10.0,
                          backend=backend, scenario=scenario, start_stage=start_stage) as (
                              env, policy, name, versions, iteration):
        import genesis as gs

        schedule = step_stop.command_contract(env.dt, env.max_episode_length)
        cue_steps = schedule["move_duration_steps"][0]
        after_steps = schedule["after_cue_steps"]
        onsets = [Random(f"step-stop:{seed}").randint(*schedule["start_steps"]) for seed, _ in trials]
        qpos = env.robot.get_qpos().clone()
        velocity = env.robot.get_dofs_velocity().clone()
        if not torch.equal(qpos[:episodes], qpos[episodes:]) or not torch.equal(velocity[:episodes], velocity[episodes:]):
            raise RuntimeError("paired step-and-stop trials started from different physical states")
        with torch.inference_mode():
            directions = env.neutral.new_tensor([(-sin(yaw), cos(yaw)) for _, yaw in trials]).repeat(2, 1)
            result, trace = _replay(env, policy, torch.tensor(onsets * 2, device=env.device), cue_steps,
                                    after_steps, directions, collect_trace=trace_output is not None)
        outcomes = ("incomplete", "survived", "fell", "simulation_fault", "invalid_action")
        rows = []
        for index, (seed, yaw) in enumerate(trials):
            row = {"seed": seed, "yaw_rad": yaw, "cue_start_step": onsets[index]}
            for label, slot in (("cue", index), ("zero_cue", episodes + index)):
                outcome = outcomes[result["outcome"][slot]]
                row[label] = {key: values[slot] for key, values in result.items() if key != "outcome"}
                row[label]["outcome"] = outcome
            rows.append(row)
        cue_success = sum(row["cue"]["success"] for row in rows)
        zero_quiet = sum(row["zero_cue"]["quiet_control"] for row in rows)
        report = {
            "checkpoint": name, "checkpoint_sha256": sha256(Path(checkpoint).read_bytes()).hexdigest(),
            "checkpoint_iteration": iteration, "versions": versions, "backend": gs.backend.name,
            "split": split, "start_stage": start_stage, "action_selection": "mean",
            "control_dt_s": env.dt, "schedule": schedule, "actor_receives_command": env.cfg.forward_commands,
            "gate_fractions": {"cue_success": STEP_GATE, "zero_cue_quiet": ZERO_CUE_GATE},
            "initial_qpos": qpos[:episodes].tolist(), "initial_dof_velocity": velocity[:episodes].tolist(),
            "summary": {
                "episodes": episodes, "cue_success": cue_success, "zero_cue_quiet": zero_quiet,
                "cue_survived": sum(row["cue"]["outcome"] == "survived" for row in rows),
                "zero_cue_survived": sum(row["zero_cue"]["outcome"] == "survived" for row in rows),
                "cue_with_qualified_landing": sum(any(row["cue"]["qualified_landings"]) for row in rows),
                "zero_cue_with_qualified_landing": sum(any(row["zero_cue"]["qualified_landings"]) for row in rows),
                "paired_success": sum(row["cue"]["success"] and row["zero_cue"]["quiet_control"] for row in rows),
                "pilot_gate_met": (env.cfg.forward_commands and cue_success >= STEP_GATE * episodes
                                   and zero_quiet >= ZERO_CUE_GATE * episodes),
            },
            "trials": rows,
        }
    if trace_output is not None:
        with Path(trace_output).open("xb") as file:
            np.savez_compressed(file, trace=trace, columns=TRACE_COLUMNS, onsets=onsets, control_dt_s=report["control_dt_s"],
                                seeds=[seed for seed, _ in trials])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--split", choices=SPLIT_STARTS, default="val")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--start-stage", type=int, choices=range(len(START_STAGES)))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-output", type=Path)
    args = parser.parse_args()
    if args.output is not None:
        if args.trace_output is not None and args.trace_output.resolve() == args.output.resolve():
            parser.error("--output and --trace-output must be different files")
        if args.output.exists():
            parser.error(f"output already exists: {args.output}")
    report = evaluate(args.checkpoint, backend=args.backend, split=args.split, episodes=args.episodes,
                      start_stage=args.start_stage, trace_output=args.trace_output)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
