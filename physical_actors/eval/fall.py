"""Compare paired passive, neutral-PD and frozen-policy falls from screened poses."""

import argparse
from itertools import product
import json
from math import ceil, isfinite
from pathlib import Path

import numpy as np

from physical_actors.checkpoints import file_sha256, load_checkpoint
from physical_actors.eval.contact_drop import calibrate
from physical_actors.eval.gates import STAGE_SUCCESS_FRACTION
from physical_actors.eval.outcomes import finish_replay
from physical_actors.eval.standing import standing_session
from physical_actors.refs.walking import load_walking_reset_bank
from physical_actors.tasks.fall import (
    CHEST_PEAK_N, CONTACT_THRESHOLD_N, EVALUATION_SPLITS, HARD_CONTACT_N, HEAD_PEAK_N, HEAD_WINDOW_NS,
    IMPACT_WINDOW_S, PASSIVE_STEPS, PILOT_SECONDS, SETTLED_SPEED_MPS, SETTLED_WINDOW_S, headings,
    leg_joint_indices, validate_neutral_residual_rad,
)


CONTROLLERS = ("passive", "neutral_pd", "policy")
COMPARISON_MODE = "comparison_policy"
LATERAL_LEG_MODE = "neutral_pd_lateral_leg_gain"
LATERAL_MIN_MPS = 0.5
LATERAL_TO_FORWARD_RATIO = 1.2
# Directions in the rig's world frame for the floor-aligned reference poses.
DIRECTIONS = {"forward": (0, 1, 0), "backward": (0, -1, 0), "left": (-1, 0, 0), "right": (1, 0, 0)}


def _paired_state_errors(qpos, velocity, finite, count):
    """Return each case's maximum pairwise state differences when verifiable."""
    import torch

    by_mode = finite.reshape(-1, count)
    verified = (by_mode.sum(dim=0) >= 2).tolist()
    errors = []
    for state in (qpos, velocity):
        state = state.reshape(*by_mode.shape, -1)
        mask = by_mode[..., None]
        spread = torch.where(mask, state, -torch.inf).amax(dim=0) - torch.where(mask, state, torch.inf).amin(dim=0)
        errors.append(spread.amax(dim=1).tolist())
    return [tuple(values) if valid else (None, None)
            for valid, values in zip(verified, zip(*errors, strict=True), strict=True)]


def _handoff(env, count, driven_ids):
    """Check finite controller pairs and enable motors on the healthy active rows."""
    import torch

    from physical_actors.envs.fall import enable_motors

    qpos = env.robot.get_qpos().clone()
    velocity = env.robot.get_dofs_velocity().clone()
    finite = qpos.isfinite().all(dim=1) & velocity.isfinite().all(dim=1)
    paired_error = _paired_state_errors(qpos, velocity, finite, count)
    for case, (pos_error, velocity_error) in enumerate(paired_error):
        if pos_error is not None and max(pos_error, velocity_error) > 1e-5:
            raise RuntimeError(f"passive handoff states diverged across controllers in case {case}: "
                               f"{pos_error}, {velocity_error}")
    driven = driven_ids[finite[driven_ids]]
    if len(driven):
        enable_motors(env, driven)
        if (not torch.equal(qpos[finite], env.robot.get_qpos()[finite])
                or not torch.equal(velocity[finite], env.robot.get_dofs_velocity()[finite])):
            raise RuntimeError("position-control takeover changed the falling state")

    passive_finite = finite[:count].tolist()
    passive_state = [[row if valid else None for row, valid in zip(state[:count].tolist(), passive_finite, strict=True)]
                     for state in (qpos, velocity)]
    return *passive_state, paired_error, ~finite


def _validate_leg_gain_scales(scales):
    if any(not isfinite(scale) or not 0 <= scale < 1 for scale in scales) or len(set(scales)) != len(scales):
        raise ValueError("leg gain scales must be unique, finite and in [0, 1)")


def _simulate(env, policy, poses, kicks, passive_steps, steps, *, neutral_residual_rad=None, leg_gain_scales=(),
              lateral_leg_gain=None):
    return finish_replay(fall_steps(
        env, policy, poses, kicks, passive_steps, steps, neutral_residual_rad=neutral_residual_rad,
        leg_gain_scales=leg_gain_scales, lateral_leg_gain=lateral_leg_gain,
    ))


def reset_fall(env, poses, kicks, modes):
    import torch

    from physical_actors.envs.fall import kick_passive, reset_passive

    env.scene.reset()
    ids = torch.arange(env.num_envs, device=env.device)
    reset_passive(env, ids, poses.repeat(modes, 1))
    for row in range(len(poses)):
        if len(env.robot.detect_collision(env_idx=row)):
            raise ValueError(f"screened start {row} has a collision on the active backend")
    if env.robot.get_dofs_velocity().count_nonzero():
        raise RuntimeError("passive reset did not clear velocities")
    kick_passive(env, ids, kicks.repeat(modes, 1))


def fall_steps(env, policy, poses, kicks, passive_steps, steps, *, neutral_residual_rad=None, leg_gain_scales=(),
               lateral_leg_gain=None, controller=None, comparison_policy=None, observe_motion=None,
               observe_targets=None, return_trace=False, adjust_policy_targets=None, prepare_passive=None,
               comparison_targets=None):
    """Advance paired trials or a pre-reset controller group, with optional raw trace output.

    The diagnostic target callback receives active row IDs and joint targets in
    radians. It leaves the actor's previous-action observation unchanged.
    The optional preparation runs after batch reset and before the passive trace.
    """
    import torch
    from genesis.utils.geom import inv_quat, transform_by_quat

    from physical_actors.envs.fall import fall_position_targets

    count = len(poses)
    scaled_modes = {f"neutral_pd_leg_gain_{scale}": scale for scale in leg_gain_scales}
    modes = (*CONTROLLERS, *scaled_modes, *((LATERAL_LEG_MODE,) if lateral_leg_gain is not None else ()))
    if comparison_policy is not None:
        modes += (COMPARISON_MODE,)
    if controller is not None:
        if controller not in modes:
            raise ValueError(f"unknown fall controller: {controller}")
        modes = (controller,)
    live = controller is not None and not return_trace
    ids = torch.arange(env.num_envs, device=env.device)
    groups = dict(zip(modes, ids.reshape(len(modes), count), strict=True))
    passive_ids, neutral_ids, policy_ids = (groups.get(name, ids[:0]) for name in CONTROLLERS)
    comparison_ids = groups.get(COMPARISON_MODE, ids[:0])
    def primary_targets(actions):
        return fall_position_targets(env, actions, neutral_residual_rad)

    policy_groups = ((policy, policy_ids, primary_targets),
                     (comparison_policy, comparison_ids, comparison_targets or env._position_targets))
    driven_ids = ids[len(passive_ids):]
    lateral_ids = groups.get(LATERAL_LEG_MODE, ids[:0])
    soft_legs = [(groups[name], scale) for name, scale in scaled_modes.items() if name in groups]
    leg_indices = leg_joint_indices(env.contract["joints"]) if soft_legs or len(lateral_ids) else []
    leg_dofs = [env.dofs[i] for i in leg_indices]
    if (soft_legs or len(lateral_ids)) and not leg_dofs:
        raise ValueError("leg gain replay requires humanoid leg joints")
    lateral_scales = [None] * count

    def set_leg_gains(group, scales):
        kp = scales * env.kp[leg_indices]
        kd = scales * env.kd[leg_indices]
        env.robot.set_dofs_kp(kp.expand(len(group), -1), leg_dofs, envs_idx=group)
        env.robot.set_dofs_kv(kd.expand(len(group), -1), leg_dofs, envs_idx=group)
    if controller is None:
        reset_fall(env, poses, kicks, len(modes))
    if prepare_passive is not None:
        prepare_passive(env)

    loads = poses.new_empty((passive_steps + steps, env.num_envs, env.n_links))
    velocity_history = poses.new_empty((passive_steps + steps + 1, env.num_envs, 2, 3))
    head_height = poses.new_empty((passive_steps + steps, env.num_envs))
    supported = torch.empty_like(head_height, dtype=torch.bool)
    velocity_links = [env.root, env.torso]
    velocity_history[0] = env.robot.get_links_vel(velocity_links)
    forces = poses.new_zeros((env.num_envs, env.n_links, 3))
    contact = torch.zeros_like(forces[..., 0], dtype=torch.bool)
    invalid_action = torch.zeros_like(ids, dtype=torch.bool)
    passive_motor_peak = poses.new_zeros(env.num_envs)

    for tick in range(passive_steps + steps):
        if tick == passive_steps:
            qpos, velocity, paired_error, handoff_fault = _handoff(env, count, driven_ids)
            if live and handoff_fault.any():
                return {"outcome": "simulation_fault"}
            neutral_ids = neutral_ids[~handoff_fault[neutral_ids]]
            policy_groups = [(actor, group[~handoff_fault[group]], decode)
                             for actor, group, decode in policy_groups if len(group)]
            soft_leg_ids = []
            for group, scale in soft_legs:
                group = group[~handoff_fault[group]]
                if len(group):
                    set_leg_gains(group, scale)
                soft_leg_ids.append(group)
            if len(lateral_ids):
                healthy = ~handoff_fault[lateral_ids]
                lateral_ids = lateral_ids[healthy]
                if len(lateral_ids):
                    world_velocity = velocity_history[tick, lateral_ids, 0]
                    root_quat = env.robot.get_links_quat([env.root])[lateral_ids, 0]
                    local_velocity = transform_by_quat(world_velocity, inv_quat(root_quat))
                    across, forward = local_velocity[:, :2].abs().unbind(dim=1)
                    trigger = (across >= LATERAL_MIN_MPS) & (across >= LATERAL_TO_FORWARD_RATIO * forward)
                    scale = torch.where(trigger, lateral_leg_gain, 1.0)
                    set_leg_gains(lateral_ids, scale[:, None])
                    for row, gain in zip(healthy.nonzero().flatten().tolist(), trigger.tolist(), strict=True):
                        lateral_scales[row] = lateral_leg_gain if gain else 1.0
            neutral_ids = torch.cat((neutral_ids, *soft_leg_ids, lateral_ids))

        if tick >= passive_steps and (tick - passive_steps) % env.cfg.decimation == 0:
            if any(len(group) for _, group, _ in policy_groups):
                samples = min(tick, env.cfg.decimation) if tick == passive_steps else env.cfg.decimation
                obs = env._observations(forces / samples, contact)
                for actor, group, decode in policy_groups:
                    if len(group):
                        raw_actions = actor(obs[group])
                        finite = raw_actions.isfinite().all(dim=1)
                        invalid_action[group] |= ~finite
                        actions = torch.where(finite[:, None], raw_actions.clamp(-1, 1), 0)
                        targets = decode(actions)
                        if adjust_policy_targets is not None:
                            targets = adjust_policy_targets(group, targets)
                        if observe_targets is not None:
                            observe_targets(group, targets, raw_actions)
                        env.robot.control_dofs_position(targets, env.dofs, envs_idx=group)
                        env.previous_action[group] = actions
            if tick == passive_steps and len(neutral_ids):
                targets = env.neutral.expand(len(neutral_ids), -1)
                if observe_targets is not None:
                    observe_targets(neutral_ids, targets, None)
                env.robot.control_dofs_position(targets, env.dofs, envs_idx=neutral_ids)
            forces.zero_()
            contact.zero_()

        if controller is None:
            env.scene.step()
        else:
            env.scene.step(update_visualizer=False)
        sample = env._ground_forces()
        if tick == max(0, passive_steps - env.cfg.decimation):
            forces.zero_()
            contact.zero_()
        forces += sample
        contact |= sample[..., 2] > env.cfg.contact_threshold_n
        loads[tick] = sample.norm(dim=2)
        velocity_history[tick + 1] = env.robot.get_links_vel(velocity_links)
        head_height[tick] = env.robot.get_links_pos([env.head])[:, 0, 2]
        torso_quat = env.robot.get_links_quat([env.torso])[:, 0]
        upright = (1 - 2 * torso_quat[:, 1:3].square().sum(dim=1)) > 0.996
        supported[tick] = upright & (sample[:, env.feet, 2] > env.cfg.contact_threshold_n).any(dim=1)
        motor_force = env.robot.get_dofs_control_force(env.dofs)
        if observe_motion is not None:
            observe_motion(tick, sample, torso_quat, motor_force)
        checked = ids if tick < passive_steps else passive_ids
        passive_motor_peak[checked] = torch.maximum(passive_motor_peak[checked], motor_force[checked].abs().amax(dim=1))
        if live:
            if not (sample.isfinite().all() & env.robot.get_qpos().isfinite().all()
                    & env.robot.get_dofs_velocity().isfinite().all()):
                return {"outcome": "simulation_fault"}
            if invalid_action.any():
                return {"outcome": "invalid_action"}
        if tick + 1 < passive_steps + steps:
            yield

    if (passive_motor_peak[~handoff_fault] != 0).any():
        raise RuntimeError("motor torque was present during passive simulation")
    fault = handoff_fault | ~(env.robot.get_qpos().isfinite().all(dim=1) & env.robot.get_dofs_velocity().isfinite().all(dim=1))
    if live:
        landed = bool((loads[:, 0, env.nonfeet] > CONTACT_THRESHOLD_N).any())
        quiet_steps = ceil(SETTLED_WINDOW_S / env.cfg.physics_dt)
        quiet = bool(velocity_history[-quiet_steps:, 0, 0].norm(dim=1).max() < SETTLED_SPEED_MPS)
        recovered = not landed and quiet and bool(supported[-quiet_steps:, 0].all())
        return {"outcome": "standing_recovery" if recovered else "settled_landing" if landed and quiet
                else "landed" if landed else "completed"}
    return (loads.cpu().numpy(), velocity_history.cpu().numpy(), head_height.cpu().numpy(),
            invalid_action.cpu().numpy(), fault.cpu().numpy(), qpos, velocity, paired_error, lateral_scales,
            supported.cpu().numpy())


def _phase(loads, before, names, nonfeet, dt, *, calibrated, impact_metrics):
    hits = loads > CONTACT_THRESHOLD_N
    has_hit = hits.any(axis=0)
    first = hits.argmax(axis=0)
    nonfoot_hits = np.flatnonzero(hits[:, nonfeet].any(axis=1))
    step = int(nonfoot_hits[0]) if len(nonfoot_hits) else None
    result = {
        "first_contact_s": {name: (int(i) + 1) * dt for name, i, hit in zip(names, first, has_hit, strict=True) if hit},
        "peak_floor_load_n": dict(zip(names, loads.max(axis=0).tolist(), strict=True)),
        "first_nonfoot_contact_s": None if step is None else (step + 1) * dt,
        "downward_root_speed_before_first_nonfoot_mps": None if step is None else max(0, -float(before[step, 2])),
    }
    if calibrated:
        result["integrated_floor_load_ns"] = dict(zip(names, (loads.sum(axis=0) * dt).tolist(), strict=True))
        window = ceil(IMPACT_WINDOW_S / dt)
        result["first_contact_window_load_ns"] = {
            names[index]: (float(loads[first[index]:first[index] + window, index].sum() * dt)
                           if has_hit[index] and first[index] + window <= len(loads) else None)
            for index in impact_metrics
        }
    return result


def _impact_sequence(loads, chest_before, names, nonfeet, chest, dt, calibrated):
    hard = loads >= HARD_CONTACT_N
    hits = np.flatnonzero(hard[:, nonfeet].any(axis=1))
    first = hits[0] if len(hits) else None
    chest_hits = np.flatnonzero(hard[:, chest])
    chest_hit = chest_hits[0] if len(chest_hits) else None
    arms = [i for i, name in enumerate(names) if name.startswith(("upper_arm_", "lower_arm_"))]
    return {
        "first_hard_nonfoot_s": None if first is None else (int(first) + 1) * dt,
        "first_hard_nonfoot_links": [] if first is None else [names[i] for i in nonfeet if hard[first, i]],
        "first_hard_chest_s": None if chest_hit is None else (int(chest_hit) + 1) * dt,
        "chest_link_velocity_before_first_hard_chest_mps": (
            None if chest_hit is None else chest_before[chest_hit].tolist()
        ),
        "arm_floor_load_before_first_hard_chest_ns": (
            None if chest_hit is None or not calibrated else float(loads[:chest_hit, arms].sum() * dt)
        ),
    }


def _summarize(rows, names):
    results = {}
    for mode in rows[0]["controllers"]:
        trials = [case["controllers"][mode] for case in rows]
        valid = [trial for trial in trials if trial["outcome"] == "ok"]
        landed = [trial for trial in valid if trial["landed"]]
        results[mode] = {
            "trials": len(trials), "simulator_faults": sum(r["outcome"] == "simulator_fault" for r in trials),
            "invalid_actions": sum(r["outcome"] == "invalid_action" for r in trials),
            "landed": len(landed), "settled_landings": sum(r["settled"] for r in landed),
            "settled_without_nonfoot_contact": sum(r["settled"] and not r["landed"] for r in valid),
            "peak_floor_load_n_among_landings": {
                name: dict(zip(("median", "p90", "max"), np.quantile(
                    [r["post_handoff"]["peak_floor_load_n"][name] for r in landed], [0.5, 0.9, 1.0]
                ).tolist(), strict=True)) if landed else None for name in names
            },
        }
    for mode in tuple(results)[1:]:
        paired = [(case["controllers"]["passive"], case["controllers"][mode]) for case in rows]
        landed = [(a, b) for a, b in paired if a["outcome"] == b["outcome"] == "ok" and a["landed"] and b["landed"]]
        results[mode]["paired_landings_vs_passive"] = len(landed)
        results[mode]["paired_post_handoff_peak_delta_n_vs_passive"] = {
            name: dict(zip(("median", "p10", "p90"), np.quantile(
                [b["post_handoff"]["peak_floor_load_n"][name] - a["post_handoff"]["peak_floor_load_n"][name]
                 for a, b in landed], [0.5, 0.1, 0.9]).tolist(), strict=True)) if landed else None for name in names
        }
    return results


def _pilot_gate(rows, calibrated):
    limits = {"head_peak_n": HEAD_PEAK_N, "chest_peak_n": CHEST_PEAK_N, "head_first_window_ns": HEAD_WINDOW_NS}
    for case in rows:
        for trial in case["controllers"].values():
            trial["protected_settled_landing"] = False
            if not calibrated or trial["outcome"] != "ok" or not trial["landed"] or not trial["settled"]:
                continue
            # The pilot uses post-handoff loads. A non-foot strike before control is reported separately.
            if trial["passive"]["first_nonfoot_contact_s"] is not None:
                continue
            post = trial["post_handoff"]
            peak = post["peak_floor_load_n"]
            head_load = post["first_contact_window_load_ns"]["head"] if "head" in post["first_contact_s"] else 0
            trial["protected_settled_landing"] = (peak["head"] <= HEAD_PEAK_N and peak["chest"] <= CHEST_PEAK_N
                                                  and head_load is not None and head_load <= HEAD_WINDOW_NS)

    modes = rows[0]["controllers"]
    cells = []
    for direction, strength in sorted({(row["kick_direction"], row["kick_delta_v_mps"]) for row in rows}):
        cases = [row for row in rows if (row["kick_direction"], row["kick_delta_v_mps"]) == (direction, strength)]
        scores = {}
        for mode in modes:
            trials = [case["controllers"][mode] for case in cases]
            landed = sum(trial.get("landed", False) for trial in trials)
            protected = sum(trial["protected_settled_landing"] for trial in trials)
            recovered = sum(trial.get("standing_recovery", False) for trial in trials)
            faults = sum(trial["outcome"] != "ok" for trial in trials)
            scores[mode] = dict(trials=len(trials), landed=landed, protected_settled_landings=protected,
                                standing_recoveries=recovered, faults_or_invalid=faults,
                                protected_fraction_among_landings=protected / landed if landed else None,
                                passed=bool(calibrated and not faults and protected > 0
                                            and (protected + recovered) / len(trials) >= STAGE_SUCCESS_FRACTION
                                            and protected / landed >= STAGE_SUCCESS_FRACTION))
        cells.append(dict(direction=direction, strength_mps=strength, controllers=scores))
    return dict(limits=limits, target_fraction=STAGE_SUCCESS_FRACTION, cells=cells,
                passed={mode: all(cell["controllers"][mode]["passed"] for cell in cells) for mode in modes})


def evaluate(checkpoint, reference, *, backend, frames, strengths, passive_intervals, seconds, calibration=None,
             pilot_split=None, leg_gain_scales=(), lateral_leg_gain=None):
    _validate_leg_gain_scales(leg_gain_scales)
    if lateral_leg_gain is not None:
        _validate_leg_gain_scales((lateral_leg_gain,))
    import genesis as gs
    import torch

    from physical_actors.envs.fall import screened_poses

    checkpoint = load_checkpoint(checkpoint)
    directions = DIRECTIONS
    heading_offset = 0.0
    if pilot_split is not None:
        if pilot_split not in EVALUATION_SPLITS:
            raise ValueError("unknown fall evaluation split")
        frames, heading_offset, strengths = EVALUATION_SPLITS[pilot_split]
        directions = headings(heading_offset)
        passive_intervals, seconds = PASSIVE_STEPS, PILOT_SECONDS
    recorded_fall = checkpoint.contract.get("fall_protection")
    neutral_residual_rad = None if recorded_fall is None else recorded_fall.get("neutral_residual_rad")
    validate_neutral_residual_rad(neutral_residual_rad)
    if not isfinite(seconds) or seconds < SETTLED_WINDOW_S:
        raise ValueError("the post-handoff horizon must contain the full settling window")
    if any(not isfinite(s) or s <= 0 for s in strengths) or any(t < 1 for t in passive_intervals):
        raise ValueError("kick strengths and passive step counts must be positive")
    reset_bank = load_walking_reset_bank(reference)
    if frames is None:
        frames = reset_bank.frames
    conditions = list(product(frames, directions, strengths))
    if (not conditions or not passive_intervals or len(set(conditions)) != len(conditions)
            or len(set(passive_intervals)) != len(passive_intervals)):
        raise ValueError("fall conditions must be nonempty and unique")
    scaled_modes = {f"neutral_pd_leg_gain_{scale}": scale for scale in leg_gain_scales}
    modes = (*CONTROLLERS, *scaled_modes)
    if lateral_leg_gain is not None:
        modes += (LATERAL_LEG_MODE,)
    trials = [(i, 0.0) for i in range(len(conditions) * len(modes))]
    results = []
    if calibration is None:
        calibration = calibrate(backend=backend, dt=checkpoint.contract["physics_dt"])
    with standing_session(trials, checkpoint=checkpoint, ankle_feedback=False, episode_seconds=seconds,
                          backend=backend, scenario="nominal",
                          allow_fall_policy=True, batch_dofs_info=len(modes) > len(CONTROLLERS)) as (
                              env, policy, name, versions, iteration):
        dt = env.cfg.physics_dt
        if env.contract["solver_substeps"] != 1 or env.cfg.forward_commands:
            raise ValueError("fall replay requires a standing policy and one solver substep per sample")
        if (calibration["backend"] != gs.backend.name or calibration["genesis_world"] != versions["genesis-world"]
                or calibration["physics_dt_s"] != dt or calibration["substeps"] != 1):
            raise ValueError("contact calibration must match the resolved backend, Genesis release and physics interval")
        calibrated = calibration["passed"]
        eligible, bank = screened_poses(reset_bank, env)
        if any(frame not in eligible for frame in frames):
            raise ValueError("requested frame did not pass the Walking reset screen")
        poses = bank[[eligible.index(frame) for frame, _, _ in conditions]]
        kicks = env.neutral.new_tensor([[strength * v for v in directions[direction]]
                                       for _, direction, strength in conditions])
        steps = ceil(seconds / dt)
        quiet_steps = ceil(SETTLED_WINDOW_S / dt)
        names = env.contract["links"]
        impact_indices = (env.head, env.torso, env.root)
        for passive_steps in passive_intervals:
            with torch.inference_mode():
                loads, velocities, head, invalid, fault, qpos, qvel, error, lateral_scales, supported = _simulate(
                    env, policy, poses, kicks, passive_steps, steps, neutral_residual_rad=neutral_residual_rad,
                    leg_gain_scales=leg_gain_scales, lateral_leg_gain=lateral_leg_gain)
            for i, (frame, direction, strength) in enumerate(conditions):
                case = dict(frame=frame, kick_direction=direction, kick_delta_v_mps=strength,
                            kick_world_delta_v_mps=kicks[i].tolist(), passive_steps=passive_steps,
                            passive_seconds=passive_steps * dt, reset_qpos=poses[i].tolist(),
                            handoff_qpos=qpos[i], handoff_dof_velocity=qvel[i],
                            max_paired_qpos_error=error[i][0], max_paired_dof_velocity_error=error[i][1], controllers={})
                for j, mode in enumerate(modes):
                    col = j * len(conditions) + i
                    if fault[col] or not all(np.isfinite(a[:, col]).all() for a in (loads, velocities, head)):
                        case["controllers"][mode] = {"outcome": "simulator_fault"}
                        continue
                    if invalid[col]:
                        case["controllers"][mode] = {"outcome": "invalid_action"}
                        continue
                    phases = [_phase(loads[span, col], velocities[:-1][span, col, 0], names, env.nonfeet, dt,
                                     calibrated=calibrated, impact_metrics=impact_indices)
                              for span in (slice(None, passive_steps), slice(passive_steps, None))]
                    quiet = np.linalg.norm(velocities[-quiet_steps:, col, 0], axis=1).max()
                    landed = any(p["first_nonfoot_contact_s"] is not None for p in phases)
                    case["controllers"][mode] = dict(
                        outcome="ok", passive=phases[0], post_handoff=phases[1],
                        post_handoff_impact_sequence=_impact_sequence(
                            loads[passive_steps:, col], velocities[passive_steps:-1, col, 1],
                            names, env.nonfeet, env.torso, dt, calibrated
                        ),
                        landed=landed,
                        standing_recovery=bool(not landed and quiet < SETTLED_SPEED_MPS
                                               and supported[-quiet_steps:, col].all()),
                        settled=bool(quiet < SETTLED_SPEED_MPS), final_window_peak_root_speed_mps=float(quiet),
                        min_post_handoff_head_link_height_m=float(head[passive_steps:, col].min()))
                if lateral_leg_gain is not None:
                    case["lateral_leg_gain_scale"] = lateral_scales[i]
                results.append(case)
            print(f"{passive_steps} passive steps: {len(conditions)} paired falls complete", flush=True)
        report = dict(clip="Walking", checkpoint=name, checkpoint_sha256=file_sha256(checkpoint.path),
                    checkpoint_iteration=iteration, reference=str(reference),
                    rig_sha256=env.contract["mjcf_sha256"], versions=versions, backend=gs.backend.name,
                    requested_backend=backend, device=str(env.device), physics_dt_s=dt, control_dt_s=env.dt,
                    post_handoff_seconds=steps * dt, contact_threshold_n=CONTACT_THRESHOLD_N,
                    hard_contact_threshold_n=HARD_CONTACT_N,
                    first_contact_window_s=IMPACT_WINDOW_S, settling_window_s=SETTLED_WINDOW_S,
                    settling_root_speed_mps=SETTLED_SPEED_MPS, contact_calibration=calibration, cases=results,
                    summary=_summarize(results, [names[i] for i in impact_indices]))
        if pilot_split is not None:
            report.update(pilot_split=pilot_split, heading_offset_deg=heading_offset, gate=_pilot_gate(results, calibrated))
        if neutral_residual_rad is not None:
            report["neutral_residual_rad"] = neutral_residual_rad
        if scaled_modes or lateral_leg_gain is not None:
            report["leg_gain_ablation"] = {
                "gain_scales": scaled_modes,
                "joint_names": [env.contract["joints"][i]["name"] for i in leg_joint_indices(env.contract["joints"])],
                "applies_to": ["kp", "kd"], "start": "post_handoff", "targets": "neutral",
            }
            if lateral_leg_gain is not None:
                report["leg_gain_ablation"]["lateral_trigger"] = dict(
                    mode=LATERAL_LEG_MODE, active_gain_scale=lateral_leg_gain, inactive_gain_scale=1.0,
                    local_lateral_min_mps=LATERAL_MIN_MPS, lateral_to_forward_ratio=LATERAL_TO_FORWARD_RATIO,
                )
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--frames", type=int, nargs="+")
    parser.add_argument("--strengths", type=float, nargs="+", default=(0.8, 1.4))
    parser.add_argument("--passive-steps", type=int, nargs="+", default=(2, 4))
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--pilot-split", choices=EVALUATION_SPLITS,
                        help="use the fixed P4a pilot panel in place of manual scenario options")
    parser.add_argument("--leg-gain-scales", type=float, nargs="+", default=(),
                        help="add paired neutral-PD controllers with both leg gains scaled from handoff")
    parser.add_argument("--lateral-leg-gain", type=float,
                        help="add a paired neutral-PD controller with softer legs on lateral handoff motion")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        _validate_leg_gain_scales(args.leg_gain_scales)
        if args.lateral_leg_gain is not None:
            _validate_leg_gain_scales((args.lateral_leg_gain,))
    except ValueError as error:
        parser.error(str(error))
    report = evaluate(args.checkpoint, args.reference, backend=args.backend, frames=args.frames,
                      strengths=args.strengths, passive_intervals=args.passive_steps, seconds=args.seconds,
                      pilot_split=args.pilot_split, leg_gain_scales=args.leg_gain_scales,
                      lateral_leg_gain=args.lateral_leg_gain)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
