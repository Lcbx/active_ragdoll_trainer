"""Evaluate frozen kick, action, or airborne handoffs using one scoring contract."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from physical_actors.checkpoints import file_sha256, load_checkpoint
from physical_actors.eval.handoff_actions import panel_identity
from physical_actors.eval.outcomes import usable
from physical_actors.eval.standing import standing_session
from physical_actors.tasks.standing import RECOVERY_WINDOW_S
from physical_actors.train.recovery_imitation import rollout


def summarize(scores):
    return dict(total=len(scores), outcomes=dict(Counter(score["outcome"] for score in scores)),
                holds=sum(map(usable, scores)),
                step_holds=sum(usable(score) and bool(score["load_bearing_steps"]) for score in scores),
                stepping=sum(bool(score["load_bearing_steps"]) for score in scores),
                crossed_failure=sum(score["crossed_training_failure_limit"] for score in scores))


def evaluate(panel_path, checkpoints, *, split, backend, seconds):
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")
    if not isfinite(seconds) or seconds < RECOVERY_WINDOW_S:
        raise ValueError("the active horizon must contain the full recovery window")
    panel_path = Path(panel_path)
    payload = panel_path.read_bytes()
    panel = json.loads(payload)
    rows = panel.get("cases")
    if panel.get("split") != split or not isinstance(rows, list) or not rows:
        raise ValueError("panel split must match the requested split and contain cases")
    if not checkpoints:
        raise ValueError("at least one checkpoint is required")
    trials = [(panel["seed"] + i, 0.) for i in range(len(rows))]
    results = []
    for path in checkpoints:
        checkpoint = load_checkpoint(path)
        with standing_session(trials, checkpoint=checkpoint, backend=backend, scenario="nominal",
                              batch_dofs_info=True, ankle_feedback=False, episode_seconds=seconds) as (
                                  env, actor, _, versions, _):
            if any(panel.get(key) != value for key, value in panel_identity(env, versions, backend).items()):
                raise ValueError("frozen panel does not match the replay rig, backend or simulator settings")
            scores, _ = rollout(env, actor, rows, trials, seconds=seconds)
        families = dict.fromkeys(row["family"] for row in rows)
        results.append(dict(checkpoint=str(Path(path).resolve()), sha256=file_sha256(path),
                            overall=summarize(scores),
                            by_family={family: summarize([score for row, score in zip(rows, scores, strict=True)
                                                         if row["family"] == family]) for family in families},
                            scores=scores))
    return dict(panel=str(panel_path.resolve()), panel_sha256=sha256(payload).hexdigest(), split=split,
                seed=panel["seed"], backend=backend, versions=versions, seconds=seconds,
                contact_snapshot=["full" if "handoff_mean_ground_forces_n" in row else "legacy_foot_only"
                                  for row in rows], cases=rows, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--seconds", type=float, default=7.)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = evaluate(args.panel, args.checkpoint, split=args.split, backend=args.backend, seconds=args.seconds)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
