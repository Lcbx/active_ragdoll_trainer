"""Generate separate tilted, rotating airborne recovery handoffs."""

import argparse
import json
import re
from itertools import product
from math import cos, radians, sin
from pathlib import Path

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.eval.handoff_actions import _record_handoffs, panel_identity
from physical_actors.eval.standing import standing_session
from physical_actors.tasks.recovery import MOTOR_DEVELOPMENT_PANEL
from physical_actors.train.recovery_settling import snapshot


def batches(split, difficulty="moderate"):
    settings = {
        ("train", "moderate"): ((4, 8), (2, 8), (0, 60, 120, 180, 240, 300), 0.16, 0.25),
        ("val", "moderate"): ((6, 11), (10, 14), (30, 90, 150, 210, 270, 330), 0.20, 0.4),
        ("train", "hard"): ((8, 14), (2, 8), (0, 60, 120, 180, 240, 300), 0.30, 0.55),
        ("val", "hard"): ((11, 17), (10, 14), (30, 90, 150, 210, 270, 330), 0.34, 0.7),
    }
    if (split, difficulty) not in settings:
        raise ValueError("only train and validation panels are available")
    angles, ticks, headings, lift, spin = settings[split, difficulty]
    for angle, passive in product(angles, ticks):
        rows = []
        for heading in headings:
            a = radians(heading)
            rows.append(dict(family="air_to_ground", passive_steps=passive, lift_m=lift,
                             initial_tilt_deg=angle, fall_heading_deg=heading,
                             initial_angular_velocity_rad_s=[spin * cos(a), spin * sin(a), 0.],
                             kick_world_delta_v_mps=[0.25 * sin(a), -0.25 * cos(a), 0.]))
        yield rows


def record_moving_batch(env, batch, action_states, offset):
    indices = [(offset + i) % len(action_states) for i in range(len(batch))]
    rejected = [set() for _ in batch]
    while True:
        for row, index in zip(batch, indices, strict=True):
            source_row = action_states[index]
            row.update(source_action_family=source_row.get("action_family", source_row["family"]),
                       source_action_index=index, source_action_scale=1.,
                       source_action_qpos=source_row["handoff_qpos"],
                       source_action_dof_velocity=source_row["handoff_dof_velocity"])
        try:
            _record_handoffs(env, batch)
            break
        except (ValueError, RuntimeError) as exc:
            match = (re.fullmatch(r"screened start (\d+) has a collision on the active backend", str(exc))
                     or re.fullmatch(r"invalid handoff after \d+ passive ticks at row (\d+)", str(exc)))
            if not match:
                raise
            index = int(match.group(1))
            rejected[index].add(indices[index])
            if len(rejected[index]) == len(action_states):
                raise ValueError(f"no valid action state for start {index}") from exc
            indices[index] = (indices[index] + 1) % len(action_states)
    for row, refused in zip(batch, rejected, strict=True):
        row["rejected_source_action_indices"] = sorted(refused)


def freeze(split, backend, bank_path=None, *, difficulty="moderate", moving=False,
           action_panel_path=None, source_offset=0):
    import torch

    if (split == "train") != (bank_path is not None):
        raise ValueError("training requires an existing training bank; validation must not use one")
    if source_offset < 0 or (action_panel_path is not None and (not moving or split != "val")):
        raise ValueError("an action panel is only supported for moving validation starts")
    if moving and split == "val" and action_panel_path is None:
        raise ValueError("moving validation starts require a separate validation action panel")
    bank, source = snapshot(bank_path) if bank_path is not None else (None, None)
    if bank is not None and (bank.get("panel"), bank.get("split")) != (MOTOR_DEVELOPMENT_PANEL, "train"):
        raise ValueError("expected a motor development training bank")
    action_panel, action_source = snapshot(action_panel_path) if action_panel_path else (None, None)
    if action_panel is not None and (action_panel.get("panel"), action_panel.get("split")) != ("amp_action_validation_44", "val"):
        raise ValueError("expected the separate motor-driven action validation panel")
    seed = 4_523_000 if split == "train" else 4_524_000
    trials = [(seed + i, 0.) for i in range(6)]
    cases = []
    with standing_session(trials, checkpoint=None, ankle_feedback=False, episode_seconds=4., backend=backend,
                          scenario="nominal", rig=AMP_RIG) as (env, _, _, versions, _):
        identity = panel_identity(env, versions, backend)
        if bank is not None and any(bank.get(key) != value for key, value in identity.items()):
            raise ValueError("training bank does not match the generation setup")
        if action_panel is not None and any(action_panel.get(key) != value for key, value in identity.items()):
            raise ValueError("action validation panel does not match the generation setup")
        with torch.inference_mode():
            action_states = ([row for row in bank["cases"] if row["family"] == "action_pose"] if bank
                             else action_panel["cases"]) if moving else []
            if moving and len(action_states) < 4:
                raise ValueError("training bank must contain at least four action handoffs")
            for batch_index, batch in enumerate(batches(split, difficulty)):
                if moving:
                    record_moving_batch(env, batch, action_states, source_offset + batch_index * len(batch))
                else:
                    _record_handoffs(env, batch)
                cases.extend(batch)
        if bank is not None:
            return bank | dict(cases=bank["cases"] + cases, tilted_fall_source=source)
        return dict(panel="amp_tilted_falls_validation_v1", split="val", seed=seed, cases=cases,
                    action_source=action_source, **identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--bank", type=Path, help="existing training bank to extend")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--difficulty", choices=("moderate", "hard"), default="moderate")
    parser.add_argument("--moving", action="store_true", help="initialize limbs from same-split action handoffs")
    parser.add_argument("--action-panel", type=Path, help="separate action validation panel for moving validation starts")
    parser.add_argument("--source-offset", type=int, default=0, help="offset into the same-split action states")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    panel = freeze(args.split, args.backend, args.bank, difficulty=args.difficulty, moving=args.moving,
                   action_panel_path=args.action_panel, source_offset=args.source_offset)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(panel, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {len(panel['cases'])} handoffs to {args.output}")


if __name__ == "__main__":
    main()
