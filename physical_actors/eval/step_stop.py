"""Replay a brief forward cue and paired zero-cue trials with mean actions."""

import argparse
import json
from math import cos, sin
from pathlib import Path
from random import Random

from physical_actors.checkpoints import file_sha256
from physical_actors.eval.gates import STAGE_SUCCESS_FRACTION
from physical_actors.eval.outcomes import OUTCOME_NAMES, PENDING, SURVIVED, finish_replay, outcome_codes
from physical_actors.eval.standing import SPLIT_STARTS, scenarios, standing_session
from physical_actors.tasks import step_stop
from physical_actors.tasks.standing import START_STAGES


STEP_GATE = STAGE_SUCCESS_FRACTION
ZERO_CUE_GATE = STAGE_SUCCESS_FRACTION
TRACE_COLUMNS = (
    "left_clearance_m", "right_clearance_m", "left_advance_m", "right_advance_m",
    "left_contact", "right_contact", "left_load_bw", "right_load_bw", "quiet", "command_forward_mps",
)


def _replay(env, policy, onsets, cue_steps, after_steps, forward_axis, *, collect_trace, steps=1):
    import torch

    count = env.num_envs // 2
    requested = torch.arange(env.num_envs, device=env.device) < count
    return finish_replay(cue_steps_replay(env, policy, onsets, cue_steps, after_steps, forward_axis,
                                         requested=requested, collect_trace=collect_trace, steps=steps))


def cue_steps_replay(env, policy, onsets, cue_steps, after_steps, forward_axis, *, requested,
                     collect_trace=False, steps=1, live=False):
    import torch

    if env.cfg.forward_commands:
        env.move_steps[:, 0] = onsets
        env.move_steps[:, 1] = onsets + cue_steps
        env.forward_speed[:] = step_stop.SPEED_MPS * requested
    end = onsets + cue_steps + after_steps
    tracker = step_stop.StepTracker(env.neutral, env.num_envs, env.dt, steps=steps)
    prequiet = torch.zeros_like(requested)
    settled = torch.zeros_like(requested)
    quiet_without_cue = torch.ones_like(requested)
    retained = torch.zeros_like(requested)
    first_landing = torch.zeros_like(onsets)
    second_landing = torch.zeros_like(onsets)
    outcome = torch.zeros_like(onsets)
    traces = []
    obs = env.get_observations()
    zero = torch.zeros_like(env.previous_action)
    zero_speed = torch.zeros_like(onsets, dtype=env.neutral.dtype)
    step_options = {"update_visualizer": False} if live else {}
    horizon = int(end.max().item())
    for step in range(horizon):
        active = (outcome == PENDING) & (step < end)
        if not active.any():
            break
        command = env.commands[:, 1] if env.cfg.forward_commands else zero_speed
        obs, _, done, extras = env.step(torch.where(active[:, None], policy(obs), zero), collect_step=True,
                                        collect_metrics=True, auto_reset=False, **step_options)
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
        landings = tracker.landings.sum(dim=1)
        first_landing = torch.where((first_landing == 0) & (landings >= 1), step + 1 - onsets, first_landing)
        if steps == 2:
            second_landing = torch.where((second_landing == 0) & (landings >= 2), step + 1 - onsets, second_landing)
        quiet_without_cue &= ~(active & (step >= onsets)) | quiet
        last = step + 1 == end
        settled |= last & (tracker.quiet_run >= tracker.quiet_steps)
        retained |= last & tracker.retained(forward)
        status = outcome_codes(fault, invalid, usable)
        outcome = torch.where(active & (done | last), status, outcome)
        if collect_trace:
            frame = torch.cat((sample["lowest"], forward - tracker.origin, sample["contact"], sample["load"],
                               quiet[:, None], command[:, None]), dim=1)
            traces.append(torch.where((active & ~fault & ~invalid)[:, None], frame, torch.nan))
        if step + 1 < horizon and (not live or (outcome == PENDING).any()):
            yield
    success = prequiet & (outcome == SURVIVED) & tracker.completed_landings() & retained & settled
    quiet_control = prequiet & (outcome == SURVIVED) & quiet_without_cue & ~tracker.landings.any(dim=1)
    return {
        "outcome": outcome.tolist(), "prequiet": prequiet.tolist(), "settled": settled.tolist(),
        "qualified_landings": tracker.landings.tolist(), "loaded": tracker.loaded.tolist(),
        "first_swing_started_on_cue": tracker.first_started_on_cue.tolist(),
        "retained": retained.tolist(), "first_touchdown_step": first_landing.tolist(),
        **({"second_touchdown_step": second_landing.tolist(),
            "second_step_qualified": tracker.second_started_on_cue.tolist()} if steps == 2 else {}),
        "success": success.tolist(), "quiet_control": quiet_control.tolist(),
    }, torch.stack(traces).cpu().numpy() if collect_trace else None


def evaluate(checkpoint, *, backend="cpu", split="val", episodes=64, start_stage=None, pose_only=False,
             trace_output=None, steps=None):
    if pose_only and start_stage is None:
        raise ValueError("pose-only starts require a start stage")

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

        steps = (2 if env.cfg.two_step else 1) if steps is None else steps
        schedule = step_stop.command_contract(env.dt, env.max_episode_length, steps=steps)
        cue_steps = schedule["move_duration_steps"][0]
        after_steps = schedule["after_cue_steps"]
        onsets = [Random(f"step-stop:{seed}").randint(*schedule["start_steps"]) for seed, _ in trials]
        if pose_only:
            env.robot.set_dofs_velocity(env.neutral.new_zeros((env.num_envs, len(env.root_dofs))), env.root_dofs)
            # Reset observations were cached before the velocity ablation.
            env.observations = env._observations(
                env.neutral.new_zeros((env.num_envs, env.n_links, 3)),
                torch.zeros((env.num_envs, env.n_links), dtype=torch.bool, device=env.device),
            )
        qpos = env.robot.get_qpos().clone()
        velocity = env.robot.get_dofs_velocity().clone()
        if not torch.equal(qpos[:episodes], qpos[episodes:]) or not torch.equal(velocity[:episodes], velocity[episodes:]):
            raise RuntimeError("paired step-and-stop trials started from different physical states")
        with torch.inference_mode():
            directions = env.neutral.new_tensor([(-sin(yaw), cos(yaw)) for _, yaw in trials]).repeat(2, 1)
            result, trace = _replay(env, policy, torch.tensor(onsets * 2, device=env.device), cue_steps,
                                    after_steps, directions, collect_trace=trace_output is not None, steps=steps)
        outcomes = ("incomplete", *OUTCOME_NAMES[1:])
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
            "checkpoint": name, "checkpoint_sha256": file_sha256(checkpoint),
            "checkpoint_iteration": iteration, "versions": versions, "backend": gs.backend.name,
            "split": split, "start_stage": start_stage, "pose_only": pose_only, "action_selection": "mean",
            "control_dt_s": env.dt, "schedule": schedule, "actor_receives_command": env.cfg.forward_commands,
            "gate_fractions": {"cue_success": STEP_GATE, "zero_cue_quiet": ZERO_CUE_GATE},
            "initial_qpos": qpos[:episodes].tolist(), "initial_dof_velocity": velocity[:episodes].tolist(),
            "summary": {
                "episodes": episodes, "cue_success": cue_success, "zero_cue_quiet": zero_quiet,
                "cue_survived": sum(row["cue"]["outcome"] == "survived" for row in rows),
                "zero_cue_survived": sum(row["zero_cue"]["outcome"] == "survived" for row in rows),
                "cue_with_qualified_landing": sum(any(row["cue"]["qualified_landings"]) for row in rows),
                "zero_cue_with_qualified_landing": sum(any(row["zero_cue"]["qualified_landings"]) for row in rows),
                **({"cue_with_second_qualified_step": sum(row["cue"]["second_step_qualified"] for row in rows),
                    "cue_with_two_loaded_steps": sum(all(row["cue"]["loaded"]) for row in rows)} if steps == 2 else {}),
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
    parser.add_argument("--steps", type=int, choices=(1, 2), help="Defaults to the checkpoint's step target")
    parser.add_argument("--start-stage", type=int, choices=range(len(START_STAGES)))
    parser.add_argument("--pose-only", action="store_true", help="Keep varied poses and clear initial root velocity")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-output", type=Path)
    args = parser.parse_args()
    if args.pose_only and args.start_stage is None:
        parser.error("--pose-only requires --start-stage")
    if args.output is not None:
        if args.trace_output is not None and args.trace_output.resolve() == args.output.resolve():
            parser.error("--output and --trace-output must be different files")
        if args.output.exists():
            parser.error(f"output already exists: {args.output}")
    report = evaluate(args.checkpoint, backend=args.backend, split=args.split, episodes=args.episodes,
                      start_stage=args.start_stage, pose_only=args.pose_only, trace_output=args.trace_output,
                      steps=args.steps)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
    print(json.dumps(report["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
