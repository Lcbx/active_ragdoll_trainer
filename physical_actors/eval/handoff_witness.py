"""Search bounded motor corrections on recorded moving-handoff failures."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
import torch

from physical_actors.checkpoints import file_sha256
from physical_actors.eval.fall import DIRECTIONS, fall_steps, reset_fall
from physical_actors.eval.handoff import SUPPORT_BW, score_motion
from physical_actors.eval.outcomes import finish_replay
from physical_actors.eval.standing import standing_session
from physical_actors.refs.walking import load_walking_reset_bank
from physical_actors.tasks.fall import CONTACT_THRESHOLD_N
from physical_actors.tasks.step_stop import CLEARANCE_M, CLEAR_S, TRAVEL_M


ROOT = Path("build/moving-handoff")
SOURCE = ROOT / "paired-development-v2.json"
CHECKPOINT = Path("build/p1a/seed-0/model_149.pt")
REFERENCE = Path("build/walking-reference/walking.npz")
CASES = (20, 21, 24, 32)
RESERVED_SPEEDS = ((0.45, 0.60), (0.20, 0.30), (0.45, 0.60), (0.30, 0.40))
RESERVED_FRAMES = (19, 21)
SEED = 67594
WIDTH = 24
ELITES = 5
KNOTS = 6
PREFIX_S = 0.6


def target_limits(env):
    names = [entry["name"] for entry in env.contract["joints"]]
    original = torch.stack([env._position_targets(torch.full_like(env.neutral, sign), wide_leg_targets=False)
                            for sign in (-1, 1)])
    chest = [names.index(f"chest_{axis}") for axis in "xy"]
    return original, env.wide_leg_limits, env.leg_joints + chest


def interpolated_corrections(knots, control_dt):
    knots = torch.cat((knots, torch.zeros_like(knots[:, :1])), dim=1)
    return torch.nn.functional.interpolate(
        knots.transpose(1, 2), size=round(PREFIX_S / control_dt), mode="linear", align_corners=True,
    ).permute(2, 0, 1)


def phase_targets(base, corrections, steps, bounds, motors):
    """Apply each row's remaining correction at its source control tick."""
    active = steps < len(corrections)
    rows = torch.arange(len(base), device=base.device)
    requested = base.clone()
    requested[:, motors] += corrections[steps.clamp_max(len(corrections) - 1), rows]
    return torch.where(active[:, None], requested.clamp(bounds[0], bounds[1]), base), active


def roll(env, parent, cases, knots, bounds, motors, seconds, *, observe_sample=None, leg_gain=None,
         source_tolerance=5e-5):
    width = knots.shape[1]
    poses = env.neutral.new_tensor([row["reset_qpos"] for row in cases]).repeat_interleave(width, 0)
    kicks = env.neutral.new_tensor([row["kick_world_delta_v_mps"] for row in cases]).repeat_interleave(width, 0)
    passive, = {row["passive_steps"] for row in cases}
    dt = env.cfg.physics_dt
    steps = round(seconds / dt)
    ticks = passive + steps
    shape = (ticks, env.num_envs)
    positions = poses.new_empty((*shape, 2, 2))
    clearance, loads_bw = (poses.new_empty((*shape, 2)) for _ in range(2))
    tilt_up, saturation = (poses.new_empty(shape) for _ in range(2))
    target_peak = poses.new_zeros((env.num_envs, env.num_actions))
    target_min, target_max = torch.full_like(target_peak, torch.inf), torch.full_like(target_peak, -torch.inf)
    clipped = torch.zeros_like(target_peak)
    original_min, original_max = target_limits(env)[0]
    residuals = interpolated_corrections(knots.flatten(0, 1), env.dt)
    step = 0

    def targets(group, base):
        nonlocal step
        if step >= len(residuals):
            return base
        # The parent observes its own previous action. The correction acts on its motor targets.
        requested = base.clone()
        requested[:, motors] += residuals[step, group]
        step += 1
        applied = requested.clamp(bounds[group, 0], bounds[group, 1])
        target_peak[group] = torch.maximum(target_peak[group], torch.maximum(original_min - applied,
                                                                              applied - original_max))
        target_min[group] = torch.minimum(target_min[group], applied)
        target_max[group] = torch.maximum(target_max[group], applied)
        clipped[group] += requested != applied
        return applied

    def observe(tick, sample, torso, motor_force):
        centers, lowest = env.foot_geometry()
        positions[tick], clearance[tick] = centers[..., :2], lowest
        loads_bw[tick] = sample[:, env.feet, 2].clamp_min(0) / env.weight_n
        tilt_up[tick] = 1 - 2 * torso[:, 1:3].square().sum(dim=1)
        saturation[tick] = (motor_force.abs() >= 0.95 * env.realized_caps).float().mean(dim=1)
        if observe_sample is not None:
            observe_sample(tick, sample)

    reset_fall(env, poses, kicks, 1)
    modes = {"controller": "policy"} if leg_gain is None else {
        "controller": f"neutral_pd_leg_gain_{leg_gain}", "leg_gain_scales": (leg_gain,),
    }
    samples = finish_replay(fall_steps(
        env, parent, poses, kicks, passive, steps, observe_motion=observe, return_trace=True,
        adjust_policy_targets=targets, **modes,
    ))
    loads, velocities, _, invalid, fault, qpos, qvel, _, _, _ = samples
    if invalid.any() or fault.any():
        raise RuntimeError("motor search encountered a simulator fault or invalid action")
    pair_errors = np.stack([np.ptp(np.asarray(state).reshape(len(cases), width, -1), axis=1).max(axis=1)
                            for state in (qpos, qvel)], axis=1)
    if pair_errors.max() > 1e-5:
        raise RuntimeError(f"paired handoff states diverged: {pair_errors.max(axis=0)}")
    source_errors = None
    if "handoff_qpos" in cases[0]:
        source_errors = np.empty_like(pair_errors)
        for i, (state, key) in enumerate(((qpos, "handoff_qpos"), (qvel, "handoff_dof_velocity"))):
            expected = np.repeat([row[key] for row in cases], width, axis=0)
            source_errors[:, i] = np.abs(state - expected).reshape(len(cases), width, -1).max(axis=(1, 2))
        if source_errors.max() > source_tolerance:
            raise RuntimeError(f"recorded handoff state changed: {source_errors.max(axis=0)}")
    motion = [x.cpu().numpy() for x in (positions, clearance, loads_bw, tilt_up, saturation)]
    speeds = np.linalg.norm(velocities[1:, :, 0], axis=2)
    results = [score_motion([x[:, i] for x in motion], loads[:, i], speeds[:, i], passive, dt, env.feet,
                            env.nonfeet) for i in range(env.num_envs)]
    state = dict(pair_errors=pair_errors.tolist(), handoff_qpos=qpos[::width], handoff_dof_velocity=qvel[::width],
                 source_errors=None if source_errors is None else source_errors.tolist())
    target_stats = [x.cpu().numpy() for x in (target_peak, target_min, target_max, clipped)]
    return results, motion, loads, speeds, state, target_stats


def search_values(trace, env, passive):
    results, (xy, clearance, loads_bw, tilt_up, _), loads, speeds, _, _ = trace
    final = round(0.7 / env.cfg.physics_dt)
    tilt = np.arccos(tilt_up.clip(-1, 1))
    body = (loads[passive:, :, env.nonfeet] > CONTACT_THRESHOLD_N).any(axis=2)
    clear = ((clearance > CLEARANCE_M) & (loads_bw[..., ::-1] >= SUPPORT_BW)
             & (loads[:, :, env.feet] <= CONTACT_THRESHOLD_N))
    streak = ceil(CLEAR_S / env.cfg.physics_dt)
    start = passive - 1
    displacement = np.linalg.norm(xy[start + streak:] - xy[start:-streak], axis=3)
    supported = np.lib.stride_tricks.sliding_window_view(clear[passive:], streak, axis=0).all(axis=3)
    swing = (displacement * supported).max(axis=(0, 2))
    progress = 0.9 * np.minimum(swing / TRAVEL_M, 2)
    step = np.array([bool(row["load_bearing_steps"]) for row in results])
    recovery = np.array([recovered(row) for row in results])
    return (5 * recovery + 3 * step + 15 * (recovery & step) + progress
            - 3 * tilt[-final:].mean(axis=0) - 0.5 * speeds[-final:].mean(axis=0)
            - 3 * body.mean(axis=0))


def recovered(row):
    return row["outcome"] in ("foot_only_recovery", "recovered_after_nonfoot_contact")


def witness(row):
    return recovered(row) and bool(row["load_bearing_steps"])


def describe(trace, row, names, feet):
    results, _, _, _, _, (excess, low, high, clipped) = trace
    result = results[row]
    return result | dict(
        load_bearing_steps=[step | {"foot": names[feet[step["foot"]]]} for step in result["load_bearing_steps"]],
        prefix_max_target_outside_original_rad=excess[row].tolist(),
        prefix_target_low_rad=low[row].tolist(), prefix_target_high_rad=high[row].tolist(),
        prefix_target_clip_count=clipped[row].astype(int).tolist(),
    )


def search(env, parent, cases, original, wide, motors, rounds, *, seed=SEED, width=WIDTH):
    rng = torch.Generator(device=env.device).manual_seed(seed)
    count = len(cases)
    limits = torch.stack((original, wide)).repeat_interleave(width, dim=0).repeat(count, 1, 1)
    shape = (count * 2, width, KNOTS, len(motors))
    spread = env.neutral.new_tensor([0.24 if i in motors[:-2] else 0.14 for i in motors])
    archive = env.neutral.new_zeros((count * 2, ELITES, KNOTS, len(motors)))
    history = []
    for iteration in range(rounds):
        noise = torch.randn(shape, device=env.device, generator=rng)
        if iteration == 0:
            candidates = noise * spread
        else:
            centers = archive[:, torch.arange(width, device=env.device) % ELITES]
            scale = max(0.20, 1 - iteration / rounds)
            candidates = centers + scale * spread * noise
            candidates[:, :ELITES] = archive
        candidates[:, -1] = 0
        candidates = candidates.clamp(-0.65, 0.65)
        trace = roll(env, parent, cases, candidates.reshape(count, 2 * width, KNOTS, -1),
                     limits, motors, 3.0)
        values = torch.as_tensor(search_values(trace, env, cases[0]["passive_steps"]).reshape(count * 2, width),
                                 device=env.device)
        top = values.topk(ELITES, dim=1).indices
        archive = candidates[torch.arange(count * 2, device=env.device)[:, None], top]
        wins = np.array([witness(row) for row in trace[0]]).reshape(count, 2, width).sum(axis=2)
        history.append(dict(max_score=values.amax(dim=1).reshape(count, 2).tolist(), step_saves=wins.tolist()))
        print(f"round {iteration + 1}/{rounds}: {history[-1]}", flush=True)
    return archive.reshape(count, 2, ELITES, KNOTS, -1), history


def verify(env, parent, cases, archive, original, wide, motors, seconds, *, observe_sample=None):
    zero = torch.zeros_like(archive[:, 0, :1])
    # Replay the wider-range candidates under both sets of target bounds.
    knots = torch.cat((zero, archive[:, 0], archive[:, 1], archive[:, 1]), dim=1)
    modes = ["parent"] + ["original"] * ELITES + ["wide"] * ELITES + ["wide_clamped"] * ELITES
    limits = torch.stack([wide if mode == "wide" else original for mode in modes]).repeat(len(cases), 1, 1)
    trace = roll(env, parent, cases, knots, limits, motors, seconds, observe_sample=observe_sample)
    names = env.contract["links"]
    rows = [[dict(mode=mode, knots=knots[i, j].tolist(),
                  **describe(trace, i * len(modes) + j, names, env.feet))
             for j, mode in enumerate(modes)] for i in range(len(cases))]
    state = trace[4]
    state["handoff_foot_load_bw"] = trace[1][2][cases[0]["passive_steps"] - 1, ::len(modes)].tolist()
    return rows, state


def session(backend, count, seconds, checkpoint):
    return standing_session([(0, 0.)] * count, checkpoint=checkpoint, ankle_feedback=False, episode_seconds=seconds,
                            backend=backend, scenario="nominal", batch_dofs_info=True)


def confirmation_starts(cases, results):
    modes = ("original", "wide")
    starts = []
    for label, case, rows, speeds in zip(CASES, cases, results, RESERVED_SPEEDS, strict=True):
        chosen = [next((row["knots"] for row in rows if row["mode"] == mode and witness(row)), None)
                  for mode in modes]
        if not any(chosen):
            continue
        frames = RESERVED_FRAMES if case["frame"] is not None else (None,)
        for frame in frames:
            for speed in speeds:
                kick = [speed * value for value in DIRECTIONS[case["kick_direction"]]]
                starts.append(dict(development_case=label, frame=frame, kick_world_delta_v_mps=kick,
                                   corrections=dict(zip(modes, chosen, strict=True))))
    return starts


def confirm(cases, results, reference, backend, checkpoint):
    from physical_actors.envs.fall import screened_poses

    starts = confirmation_starts(cases, results)
    if not starts:
        return []
    bank = load_walking_reset_bank(reference)
    panel = []
    modes = ("parent", "original", "wide", "wide_clamped")
    width = len(modes)
    for timing in (4, 12):
        with session(backend, len(starts) * width, 4.0, checkpoint) as (env, parent, _, _, _):
            frames, poses = screened_poses(bank, env)
            by_frame = dict(zip(frames, poses, strict=True)) | {None: env.reset_qpos}
            reserved = [start | dict(reset_qpos=by_frame[start["frame"]].tolist(), passive_steps=timing)
                        for start in starts]
            original, wide, motors = target_limits(env)
            zero = env.neutral.new_zeros((KNOTS, len(motors))).tolist()
            corrections = [case["corrections"] for case in reserved]
            # Use a zero correction in a missing winner's slot and omit that result.
            knots = env.neutral.new_tensor([[zero, entry["original"] or zero, entry["wide"] or zero,
                                             entry["wide"] or zero] for entry in corrections])
            limits = torch.stack((original, original, wide, original)).repeat(len(starts), 1, 1)
            trace = roll(env, parent, reserved, knots, limits, motors, 4.0)
            names = env.contract["links"]
            state = trace[4]
            for i, case in enumerate(reserved):
                chosen = case["corrections"]
                available = (True, chosen["original"] is not None, chosen["wide"] is not None,
                             chosen["wide"] is not None)
                panel.append(case | dict(handoff_qpos=state["handoff_qpos"][i],
                                         handoff_dof_velocity=state["handoff_dof_velocity"][i],
                                         pair_errors=state["pair_errors"][i],
                                         controllers={mode: describe(trace, i * width + j, names, env.feet)
                                                      for j, mode in enumerate(modes) if available[j]}))
    return panel


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", default=16, type=int)
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--archive", type=Path, help="Verify an existing search report without searching again")
    args = parser.parse_args()
    if args.rounds < 1 or args.output.exists():
        parser.error("use positive rounds and a fresh output path")
    source = json.loads(args.source.read_text(encoding="utf-8"))
    source_hash = file_sha256(args.source)
    checkpoint_hash = file_sha256(args.checkpoint)
    if checkpoint_hash != source["checkpoints"]["policy"]["sha256"]:
        raise ValueError("the P1a checkpoint differs from the benchmark")
    cases = [source["cases"][i] for i in CASES]
    if args.archive:
        previous = json.loads(args.archive.read_text(encoding="utf-8"))
        if (previous["source_sha256"], previous["checkpoint_sha256"]) != (source_hash, checkpoint_hash):
            raise ValueError("the archived search used different source data or checkpoint")
        archive, history = previous["archive"], previous["history"]
    else:
        with session(args.backend, len(cases) * 2 * WIDTH, 3.0, args.checkpoint) as (env, parent, _, _, _):
            original, wide, motors = target_limits(env)
            archive, history = search(env, parent, cases, original, wide, motors, args.rounds)
            archive = archive.tolist()
    with session(args.backend, len(cases) * (1 + 3 * ELITES), 4.0, args.checkpoint) as (env, parent, _, versions, _):
        original, wide, motors = target_limits(env)
        if args.archive and (original.tolist(), wide.tolist()) != (previous["original_bounds"], previous["wide_bounds"]):
            raise ValueError("the archived search used different target bounds")
        results, state = verify(env, parent, cases, env.neutral.new_tensor(archive), original, wide, motors, 4.0)
        names = [entry["name"] for entry in env.contract["joints"]]
        report = dict(source=str(args.source), source_sha256=source_hash, checkpoint=str(args.checkpoint),
                      checkpoint_sha256=checkpoint_hash,
                      backend=str(env.device), versions=versions, seed=SEED, width=WIDTH, elites=ELITES,
                      rig_sha256=env.contract["mjcf_sha256"], physics_dt_s=env.cfg.physics_dt, control_dt_s=env.dt,
                      prefix_s=PREFIX_S, original_bounds=original.tolist(), wide_bounds=wide.tolist(),
                      action_order=names, correction_joints=[names[i] for i in motors],
                      archive=archive, history=history, state=state, results=dict(zip(CASES, results, strict=True)))
    for case, rows in zip(CASES, results, strict=True):
        print(case, rows[0]["outcome"], [(row["mode"], row["outcome"], len(row["load_bearing_steps"]))
                                         for row in rows[1:]], flush=True)
    selected = [previous["results"][str(case)] for case in CASES] if args.archive else results
    report["confirmation"] = confirm(cases, selected, args.reference, args.backend, args.checkpoint)
    report["reference"] = dict(path=str(args.reference), sha256=file_sha256(args.reference))
    if args.archive:
        report["search_archive"] = dict(path=str(args.archive), sha256=file_sha256(args.archive))
    print(f"confirmed on {len(report['confirmation'])} reserved conditions", flush=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
