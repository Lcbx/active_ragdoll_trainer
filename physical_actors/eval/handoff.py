"""Compare standing and PD baselines on development or held-out moving handoffs."""

import argparse
from collections import Counter
from functools import partial
from itertools import product
import json
from math import ceil, cos, isfinite, radians
from pathlib import Path

import numpy as np

from physical_actors.checkpoints import file_sha256, load_checkpoint
from physical_actors.eval.fall import COMPARISON_MODE, CONTROLLERS, DIRECTIONS, _phase, fall_steps
from physical_actors.eval.outcomes import finish_replay
from physical_actors.eval.standing import standing_actor, standing_session
from physical_actors.refs.walking import load_walking_reset_bank
from physical_actors.tasks.fall import CONTACT_THRESHOLD_N
from physical_actors.tasks.standing import RECOVERY_SPEED_MPS, RECOVERY_TILT_DEG, RECOVERY_WINDOW_S
from physical_actors.tasks.step_stop import CLEARANCE_M, CLEAR_S, LOAD_BW, LOAD_S, TRAVEL_M


SOFT_LEG_GAIN = 0.5
MODES = (*CONTROLLERS, f"neutral_pd_leg_gain_{SOFT_LEG_GAIN}", COMPARISON_MODE)
SEED = 4_510_000
SUPPORT_BW = 0.1


def development_cases():
    """Use previously inspected Walking frames and reserve new sources for confirmation."""
    for ticks in (2, 8, 16):
        cases = []

        def add(family, frame, lift, direction, speed):
            cases.append(dict(family=family, frame=frame, lift_m=lift, kick_direction=direction,
                              kick_world_delta_v_mps=[speed * v for v in DIRECTIONS[direction]],
                              passive_steps=ticks))

        if ticks == 8:
            add("quiet", None, 0, "forward", 0)
        for direction, speed in product(DIRECTIONS, (0.25, 0.55)):
            add("off_balance", None, 0, direction, speed)
        for frame, direction in product((9, 20), ("forward", "left", "backward", "right")):
            add("action_pose", frame, 0, direction, 0.35)
        for frame, direction in ((9, "forward"), (20, "left")):
            add("air_to_ground", frame, 0.10, direction, 0.35)
        yield cases


def load_bearing_steps(positions, clearance, loads_bw, contact, first_active, dt):
    """Count relocated feet that swung with opposite support and then carried load."""
    clear_ticks = ceil(CLEAR_S / dt)
    load_ticks = ceil(LOAD_S / dt)
    events = []
    for foot in range(2):
        supported_clear = ((clearance[:, foot] > CLEARANCE_M) & (loads_bw[:, 1 - foot] >= SUPPORT_BW))
        loaded = loads_bw[:, foot] >= LOAD_BW
        edges = np.flatnonzero(np.diff(np.r_[False, ~contact[:, foot], False]))
        for start, touchdown in edges.reshape(-1, 2):
            active_start = max(start, first_active)
            if touchdown - active_start < clear_ticks or touchdown == len(contact):
                continue
            clear_edges = np.flatnonzero(np.diff(np.r_[False, supported_clear[active_start:touchdown], False]))
            if not (np.diff(clear_edges)[::2] >= clear_ticks).any():
                continue
            # Samples are taken after a physics tick, so the prior sample gives the swing origin.
            origin = positions[max(0, active_start - 1), foot]
            travel = np.linalg.norm(positions[touchdown, foot] - origin)
            if travel < TRAVEL_M:
                continue
            end = min(len(contact), touchdown + load_ticks + clear_ticks)
            for landing in range(touchdown, end - load_ticks + 1):
                if not contact[touchdown:landing + load_ticks, foot].all():
                    break
                if loaded[landing:landing + load_ticks].all():
                    events.append((touchdown, foot, landing, float(travel)))
                    break
    return [dict(foot=foot, touchdown_s=(touchdown - first_active + 1) * dt,
                 load_start_s=(landing - first_active + 1) * dt, travel_m=travel)
            for touchdown, foot, landing, travel in sorted(events)]


def score_motion(samples, loads, root_speed, passive_steps, dt, feet, nonfeet):
    positions, clearance, loads_bw, tilt_up, saturation = samples
    foot_support = loads_bw.sum(axis=1) >= SUPPORT_BW
    nonfoot_contact = (loads[:, nonfeet] > CONTACT_THRESHOLD_N).any(axis=1)
    quiet = ((root_speed < RECOVERY_SPEED_MPS) & (tilt_up > cos(radians(RECOVERY_TILT_DEG)))
             & foot_support & ~nonfoot_contact)
    tail = ceil(RECOVERY_WINDOW_S / dt)
    active_quiet = quiet[passive_steps:]
    recovered = bool(active_quiet[-tail:].all())
    if recovered:
        outcome = "recovered_after_nonfoot_contact" if nonfoot_contact.any() else "foot_only_recovery"
    elif (nonfoot_contact.any() and (root_speed[-tail:] < RECOVERY_SPEED_MPS).all()
          and (foot_support | nonfoot_contact)[-tail:].all()):
        outcome = "settled_landing"
    else:
        outcome = "timeout"
    moves = np.linalg.norm(np.diff(positions[passive_steps - 1:], axis=0), axis=-1)
    loaded = loads_bw >= LOAD_BW
    planted = (loaded[passive_steps - 1:-1] & loaded[passive_steps:]
               & (clearance[passive_steps - 1:-1] <= CLEARANCE_M) & (clearance[passive_steps:] <= CLEARANCE_M))
    recovery_time = None
    if recovered:
        interruptions = np.flatnonzero(~active_quiet)
        recovery_time = ((int(interruptions[-1]) + 1 if interruptions.size else 0) + tail) * dt
    return dict(outcome=outcome, recovery_time_s=recovery_time,
                load_bearing_steps=load_bearing_steps(
                    positions, clearance, loads_bw, loads[:, feet] > CONTACT_THRESHOLD_N, passive_steps, dt),
                planted_foot_center_travel_m=(moves * planted).sum(axis=0).tolist(),
                torque_saturation_fraction=float(saturation[passive_steps:].mean()),
                final_window_peak_root_speed_mps=float(root_speed[-tail:].max()))


def evaluate(checkpoint, comparison, reference, *, backend, seconds, action_panel=None, validation_panel=None,
             passive_steps=None, balance_diagnostics=False):
    if sum(value is not None for value in (reference, action_panel, validation_panel)) != 1:
        raise ValueError("select a Walking reference, frozen action panel, or frozen validation kicks")
    if passive_steps is not None and reference is None:
        raise ValueError("select passive timing only with a Walking reference")
    if not isfinite(seconds) or seconds < RECOVERY_WINDOW_S:
        raise ValueError("the active horizon must contain the full recovery window")
    import genesis as gs
    import torch

    from physical_actors.envs.fall import screened_poses

    checkpoint, comparison = load_checkpoint(checkpoint), load_checkpoint(comparison)
    if reference is not None:
        bank = load_walking_reset_bank(reference)
        batches, seed = development_cases(), SEED
        source = dict(panel="moving_handoff_development_v2", reference=str(reference))
        if passive_steps is not None:
            batches = [batch for batch in batches if batch[0]["passive_steps"] == passive_steps]
            if not batches:
                raise ValueError("the development panel lacks the requested passive duration")
    else:
        from physical_actors.eval.handoff_actions import PANEL, VALIDATION_PANEL, action_batches, panel_identity, prefix
        from physical_actors.tasks.recovery import VALIDATION_TICKS

        panel_path = action_panel if action_panel is not None else validation_panel
        panel = json.loads(panel_path.read_text(encoding="utf-8"))
        expected = (PANEL, "test") if action_panel is not None else (VALIDATION_PANEL, "val")
        if (panel.get("panel"), panel.get("split")) != expected or not panel.get("cases"):
            message = "held-out action panel" if action_panel is not None else "validation kick panel"
            raise ValueError(f"expected a frozen {message}")
        seed = panel["seed"]
        source = dict(panel=panel["panel"], split=panel["split"])
        if action_panel is not None:
            batches = action_batches(panel["cases"])
            source.update(action_panel=str(action_panel), settle_steps=panel["settle_steps"],
                          ramp_steps=panel["ramp_steps"])
        else:
            if any(row["passive_steps"] != VALIDATION_TICKS or row["family"] != "off_balance" for row in panel["cases"]):
                raise ValueError("validation requires off-balance kicks at the reserved passive timing")
            batches = [panel["cases"]]
            source.update(validation_panel=str(validation_panel))
    cases = []
    for batch in batches:
        count = len(batch)
        passive_steps = batch[0]["passive_steps"]
        trials = [(seed + i % count, 0.) for i in range(count * len(MODES))]
        with standing_session(trials, checkpoint=checkpoint, ankle_feedback=False, episode_seconds=seconds,
                              backend=backend, scenario="nominal", batch_dofs_info=True,
                              recovery_observations="obs_recovery" in comparison.contract,
                              limb_observations="obs_limbs" in comparison.contract) as (
                                  env, policy, _, versions, _):
            if env.contract["solver_substeps"] != 1 or env.cfg.forward_commands:
                raise ValueError("moving handoffs require a standing policy and one solver substep")
            other_policy = standing_actor(env, comparison, versions, scenario_override=True,
                                          paired_target_mapping=True)
            comparison_wide = "wide_leg_targets" in comparison.contract
            comparison_targets = partial(env._position_targets, wide_leg_targets=comparison_wide)
            wide_modes = {mode for mode, wide in (("policy", env.wide_leg_targets), (COMPARISON_MODE, comparison_wide))
                          if wide}
            dt = env.cfg.physics_dt
            steps = ceil(seconds / dt)
            prepare_passive = None
            if reference is not None:
                frames, available = screened_poses(bank, env)
                by_frame = dict(zip(frames, available, strict=True))
                by_frame[None] = env.reset_qpos
                missing = {c["frame"] for c in batch} - by_frame.keys()
                if missing:
                    raise ValueError(f"Walking bank lacks screened frames: {sorted(missing)}")
                poses = torch.stack([by_frame[c["frame"]] for c in batch])
                poses[:, 2] += poses.new_tensor([c["lift_m"] for c in batch])
            else:
                if any(panel[key] != value for key, value in panel_identity(env, versions, backend).items()):
                    raise ValueError("frozen panel does not match the replay rig, backend or simulator settings")
                poses = env.neutral.new_tensor([c["reset_qpos"] for c in batch])
                if not torch.equal(poses, env.reset_qpos.expand(count, -1)):
                    raise ValueError("frozen panel must begin at the nominal reset pose")
                if action_panel is not None:
                    prepare_passive = partial(prefix, cases=batch, modes=len(MODES),
                                              settle_steps=panel["settle_steps"], ramp_steps=panel["ramp_steps"])
            kicks = poses.new_tensor([c["kick_world_delta_v_mps"] for c in batch])
            shape = (passive_steps + steps, env.num_envs)
            positions = poses.new_empty((*shape, 2, 2))
            clearance = poses.new_empty((*shape, 2))
            loads_bw = torch.empty_like(clearance)
            tilt_up = poses.new_empty(shape)
            saturation = torch.empty(shape, dtype=torch.float32, device=env.device)
            unit = torch.ones_like(env.neutral)
            lower = env._position_targets(-unit).expand(env.num_envs, -1).clone()
            upper = env._position_targets(unit).expand_as(lower).clone()
            comparison_start = MODES.index(COMPARISON_MODE) * count
            lower[comparison_start:] = comparison_targets(-unit)
            upper[comparison_start:] = comparison_targets(unit)
            bound_hits, target_count, clipped_actions, action_count, widened_targets = torch.zeros(
                (5, env.num_envs), dtype=torch.long, device=env.device)
            original_lower = env._position_targets(-unit, wide_leg_targets=False)
            original_upper = env._position_targets(unit, wide_leg_targets=False)
            balance = None
            handoff_forces = poses.new_zeros((count, env.n_links, 3))
            handoff_contacts = torch.zeros((count, env.n_links), dtype=torch.bool, device=env.device)
            handoff_samples = min(passive_steps, env.cfg.decimation)
            if balance_diagnostics:
                from physical_actors.eval.foot_contacts import BalanceTrace

                balance = BalanceTrace(env)

            def observe(tick, sample, torso, motor_force):
                if passive_steps - handoff_samples <= tick < passive_steps:
                    handoff_forces.add_(sample[:count])
                    handoff_contacts.logical_or_(sample[:count, :, 2] > env.cfg.contact_threshold_n)
                centers, lowest = env.foot_geometry()
                positions[tick], clearance[tick] = centers[..., :2], lowest
                loads_bw[tick] = sample[:, env.feet, 2].clamp_min(0) / env.weight_n
                tilt_up[tick] = 1 - 2 * torso[:, 1:3].square().sum(dim=1)
                saturation[tick] = (motor_force.abs() >= 0.95 * env.realized_caps).float().mean(dim=1)
                if balance is not None:
                    balance.sample(sample)

            def observe_targets(group, targets, raw_actions):
                at_bound = ((targets - lower[group]).abs() <= 1e-6) | ((targets - upper[group]).abs() <= 1e-6)
                bound_hits[group] += at_bound.sum(dim=1)
                target_count[group] += env.num_actions
                if raw_actions is not None:
                    clipped_actions[group] += (raw_actions.abs() > 1).sum(dim=1)
                    action_count[group] += env.num_actions
                    if wide_modes:
                        outside_original = (targets < original_lower - 1e-6) | (targets > original_upper + 1e-6)
                        widened_targets[group] += outside_original.sum(dim=1)

            with torch.inference_mode():
                loads, velocities, _, invalid, fault, qpos, qvel, error, _, _ = finish_replay(fall_steps(
                    env, policy, poses, kicks, passive_steps, steps, leg_gain_scales=(SOFT_LEG_GAIN,),
                    comparison_policy=other_policy, observe_motion=observe, observe_targets=observe_targets,
                    prepare_passive=prepare_passive, comparison_targets=comparison_targets))
            motion = tuple(tensor.cpu().numpy() for tensor in (positions, clearance, loads_bw, tilt_up, saturation))
            bound_hits, target_count = bound_hits.tolist(), target_count.tolist()
            clipped_actions, action_count = clipped_actions.tolist(), action_count.tolist()
            widened_targets = widened_targets.tolist()
            names = env.contract["links"]
            root_speed = np.linalg.norm(velocities[1:, :, 0], axis=2)
            for i, case in enumerate(batch):
                handoff_load = motion[2][passive_steps - 1, i]
                if reference is None:
                    case["max_frozen_qpos_error"] = frozen_state_error(case["handoff_qpos"], qpos[i], 1e-5)
                    case["max_frozen_dof_velocity_error"] = frozen_state_error(
                        case["handoff_dof_velocity"], qvel[i], 1e-5)
                    has_force = "handoff_mean_ground_forces_n" in case
                    has_contact = "handoff_body_contacts" in case
                    if has_force != has_contact:
                        raise ValueError("frozen handoff requires both forces and contact flags")
                    if has_force:
                        expected = np.asarray(case["handoff_mean_ground_forces_n"], dtype=float)
                        actual = (handoff_forces[i] / handoff_samples).cpu().numpy()
                        if expected.shape != actual.shape or not np.isfinite(expected).all():
                            raise ValueError("invalid frozen handoff forces")
                        if not np.allclose(expected, actual, rtol=1e-4, atol=1e-3):
                            raise RuntimeError("replayed handoff ground forces differ from the frozen panel")
                        if case["handoff_body_contacts"] != handoff_contacts[i].tolist():
                            raise RuntimeError("replayed handoff contacts differ from the frozen panel")
                support = (int((handoff_load >= SUPPORT_BW).sum()) if np.isfinite(handoff_load).all()
                           else None)
                case.update(reset_qpos=poses[i].tolist(), handoff_qpos=qpos[i], handoff_dof_velocity=qvel[i],
                            handoff_foot_load_bw=handoff_load.tolist() if support is not None else None,
                            handoff_mean_ground_forces_n=((handoff_forces[i] / handoff_samples).tolist()
                                                          if handoff_forces[i].isfinite().all() else None),
                            handoff_body_contacts=(handoff_contacts[i].tolist()
                                                   if handoff_forces[i].isfinite().all() else None),
                            handoff_loaded_feet=support,
                            max_paired_qpos_error=error[i][0], max_paired_dof_velocity_error=error[i][1],
                            controllers={})
                for j, mode in enumerate(MODES):
                    col = j * count + i
                    trace = [a[:, col] for a in motion]
                    if fault[col] or not all(np.isfinite(a).all() for a in (*trace, loads[:, col], root_speed[:, col])):
                        case["controllers"][mode] = {"outcome": "simulator_fault"}
                    elif invalid[col]:
                        case["controllers"][mode] = {"outcome": "invalid_action"}
                    else:
                        result = score_motion(trace, loads[:, col], root_speed[:, col], passive_steps, dt,
                                              env.feet, env.nonfeet)
                        result["target_bound_hit_fraction"] = (
                            bound_hits[col] / target_count[col] if target_count[col] else None)
                        result["action_clip_fraction"] = (
                            clipped_actions[col] / action_count[col] if action_count[col] else None)
                        if mode in wide_modes:
                            leg_target_count = target_count[col] // env.num_actions * len(env.leg_joints)
                            result["outside_original_leg_target_fraction"] = (
                                widened_targets[col] / leg_target_count if leg_target_count else None)
                        for step in result["load_bearing_steps"]:
                            if balance is not None:
                                start = passive_steps + round(step["load_start_s"] / dt) - 1
                                step["load_window_balance"] = balance.summary(col, start, ceil(LOAD_S / dt))
                            step["foot"] = names[env.feet[step["foot"]]]
                        result["post_handoff_loads"] = _phase(
                            loads[passive_steps:, col], velocities[passive_steps:-1, col, 0], names, env.nonfeet, dt,
                            calibrated=False, impact_metrics=())
                        case["controllers"][mode] = result
            cases.extend(batch)
            print(f"{passive_steps} passive ticks: {count} handoffs per controller", flush=True)
            metadata = dict(backend=gs.backend.name, device=str(env.device), versions=versions,
                            physics_dt_s=dt, control_dt_s=env.dt, post_handoff_seconds=steps * dt,
                            rig_sha256=env.contract["mjcf_sha256"], joints=[j["name"] for j in env.contract["joints"]],
                            feet=[names[f] for f in env.feet])
    outcomes = {family: {mode: dict(Counter(c["controllers"][mode]["outcome"] for c in cases
                                            if c["family"] == family))
                         for mode in MODES}
                for family in dict.fromkeys(c["family"] for c in cases)}
    return dict(seed=seed, requested_backend=backend, soft_leg_gain=SOFT_LEG_GAIN,
                criteria=dict(recovery_window_s=RECOVERY_WINDOW_S, recovery_speed_mps=RECOVERY_SPEED_MPS,
                              recovery_tilt_deg=RECOVERY_TILT_DEG, support_bw=SUPPORT_BW,
                              nonfoot_contact_n=CONTACT_THRESHOLD_N, step_clearance_m=CLEARANCE_M,
                              step_clear_s=CLEAR_S, step_travel_m=TRAVEL_M, step_load_bw=LOAD_BW, step_load_s=LOAD_S),
                checkpoints={name: dict(path=str(loaded.path.resolve()), sha256=file_sha256(loaded.path),
                                        iteration=loaded.state["iter"])
                             for name, loaded in zip(("policy", COMPARISON_MODE), (checkpoint, comparison), strict=True)},
                outcomes_by_family=outcomes, cases=cases, **source, **metadata)


def frozen_state_error(expected, actual, tolerance):
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    if actual.ndim != 1 or not actual.size or actual.shape != expected.shape or not np.isfinite([actual, expected]).all():
        raise RuntimeError("action replay has a missing or invalid takeover state")
    error = float(np.abs(actual - expected).max())
    if error > tolerance:
        raise RuntimeError(f"action replay differs from the frozen takeover state by {error:g}")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "comparison", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", type=Path)
    source.add_argument("--action-panel", type=Path)
    source.add_argument("--validation-panel", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--balance-diagnostics", action="store_true",
                        help="measure center-of-mass motion and sole slip during scored step load windows")
    parser.add_argument("--passive-steps", type=int, choices=(2, 8, 16),
                        help="select one takeover timing from the Walking development panel")
    args = parser.parse_args()
    if args.passive_steps is not None and args.reference is None:
        parser.error("--passive-steps requires --reference")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = evaluate(args.checkpoint, args.comparison, args.reference, backend=args.backend, seconds=args.seconds,
                      action_panel=args.action_panel, validation_panel=args.validation_panel,
                      passive_steps=args.passive_steps, balance_diagnostics=args.balance_diagnostics)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
