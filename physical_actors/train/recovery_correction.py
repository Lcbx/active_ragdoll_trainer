"""Fit the bounded AMP recovery correction from verified training replays."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.actors.recovery_correction import RECOVERY_CORRECTION_ACTOR, RecoveryCorrectionActor, correction_contract
from physical_actors.actors.settling_residual import MAX_ACTION_DELTA, motor_indices
from physical_actors.checkpoints import encode_contract, file_sha256, load_checkpoint, save_state
from physical_actors.eval.handoff_actions import panel_identity
from physical_actors.eval.outcomes import usable
from physical_actors.eval.handoff_witness import KNOTS, PREFIX_S
from physical_actors.eval.standing import standing_session, standing_trial
from physical_actors.tasks.recovery import ACTOR_OBSERVATION_GROUPS
from physical_actors.train.recovery_imitation import fit, rollout
from physical_actors.train.recovery_relabel import POOL_NAMES, replay
from physical_actors.train.recovery_residual import write_json
from physical_actors.train.recovery_settling import snapshot
from physical_actors.train.recovery_takeover import QUIET_SEEDS, demonstration, training_examples
from physical_actors.train.standing import _git_state


# Prioritize disturbed recoveries; keep quiet rollouts as diagnostics only.
SAMPLE_MIX = (0.08, 0.32, 0.10, 0.15, 0., 0.35)


def sampling(fall_weight):
    if not 0 <= fall_weight < 1:
        raise ValueError("fall weight must be at least zero and less than one")
    if not fall_weight:
        return POOL_NAMES, SAMPLE_MIX
    if round(256 * fall_weight) == 0:
        raise ValueError("fall weight must select at least one example per batch")
    return (*POOL_NAMES[:-1], "falls", POOL_NAMES[-1]), (
        *(weight * (1 - fall_weight) for weight in SAMPLE_MIX[:-1]), fall_weight,
        SAMPLE_MIX[-1] * (1 - fall_weight))


def hashes(record):
    return tuple(record[key]["sha256"] for key in ("parent", "bank", "timing_report"))


def extra_sources(bank_paths, report_paths, timing, parent_hash, original_cases):
    def paths(value):
        return [] if value is None else list(value) if isinstance(value, (list, tuple)) else [value]

    banks, reports = paths(bank_paths), paths(report_paths)
    if len(banks) != len(reports):
        raise ValueError("extra bank and timing report must be supplied together for each source")
    seen = {json.dumps(case["start"], sort_keys=True) for case in original_cases}
    sources = []
    for bank_path, report_path in zip(banks, reports, strict=True):
        bank, bank_meta = snapshot(bank_path)
        report, report_meta = snapshot(report_path)
        cases = training_examples(report, bank, bank_meta["sha256"], parent_hash)
        if (report["versions"] != timing["versions"] or report["joints"] != timing["joints"]
                or report["seconds"] != timing["seconds"]
                or report["search"]["seed"] != timing["search"]["seed"]
                or any(case["start"]["family"] not in ("action_pose", "air_to_ground") for case in cases)):
            raise ValueError("extra action or fall demonstrations must match the original replay configuration")
        for case in cases:
            key = json.dumps(case["start"], sort_keys=True)
            if key in seen:
                raise ValueError("duplicate training handoff across demonstration sources")
            seen.add(key)
        sources.append((bank, bank_meta, report_meta, cases))
    return sources


def saved_branches(search, cases, dt, seconds):
    ids = [case["id"] for case in cases]
    if search["split"] != "train" or search["cases"] != ids:
        raise ValueError("the learner search must use the original training handoffs")
    starts = {case["id"]: case["start"] for case in cases}
    rows, knots, expected = [], [], []
    seen = set()
    for row in search["branches"]:
        if row["selected"] is None:
            continue
        tick = row["branch_control"]
        score = row["finalists"][row["selected"]]
        key = (row["id"], tick)
        if (row["id"] not in starts or key in seen or type(tick) is not int or tick < 1
                or tick * dt + PREFIX_S > seconds or not usable(score)):
            raise ValueError("expected distinct CPU-verified learner branches within the training rollout")
        seen.add(key)
        rows.append(starts[row["id"]] | dict(id=row["id"], branch_control=tick, phase=row["phase"]))
        knots.append(row["knots"])
        expected.append([step["foot"] for step in score["load_bearing_steps"]])
    if not rows:
        raise ValueError("learner search contains no verified corrections")
    return rows, knots, expected


@torch.no_grad()
def label_diagnostics(actor, pools, names=POOL_NAMES):
    diagnostics = {}
    for name, (obs, target) in zip(names, pools, strict=True):
        baseline = actor.base(obs).clamp(-1, 1)
        gate = actor.gate(obs)
        # Project each label onto the action range attainable at this observation.
        reach = torch.zeros_like(baseline)
        reach[:, actor.motors] = MAX_ACTION_DELTA * gate[:, None]
        projected = torch.maximum(baseline - reach, torch.minimum(baseline + reach, target))
        diagnostics[name] = dict(examples=len(gate), gate_zero_fraction=float((gate == 0).float().mean()),
                                 mean_gate=float(gate.mean()),
                                 baseline_rmse=float((baseline - target).square().mean().sqrt()),
                                 lower_bound_rmse=float((projected - target).square().mean().sqrt()))
    return diagnostics


def train(args):
    names, sample_mix = sampling(getattr(args, "fall_weight", 0.))
    if args.output.exists():
        raise FileExistsError(args.output)
    parent, learner = (load_checkpoint(path) for path in (args.parent, args.learner))
    parent_meta = dict(path=str(args.parent.resolve()), sha256=file_sha256(args.parent))
    learner_meta = dict(path=str(args.learner.resolve()), sha256=file_sha256(args.learner))
    timing, timing_meta = snapshot(args.timing_report)
    bank, bank_meta = snapshot(args.bank)
    search, search_meta = snapshot(args.relabel_run / "search.json")
    source, source_meta = snapshot(args.relabel_run / "run.json")
    cases = training_examples(timing, bank, bank_meta["sha256"], parent_meta["sha256"])
    extra = extra_sources(getattr(args, "extra_bank", None), getattr(args, "extra_timing_report", None),
                          timing, parent_meta["sha256"], cases)
    ppo = deepcopy(parent.state["identity"]["ppo"])
    if (parent.contract["actor"] != AMP_RIG or "wide_leg_targets" in parent.contract
            or ppo["actor"]["class_name"] != "MLPModel" or ppo["obs_groups"]["actor"] != ["actor"]):
        raise ValueError("expected the original narrow-target AMP standing MLP")
    inputs = dict(parent=parent_meta, bank=bank_meta, timing_report=timing_meta)
    learner_source = learner.state["identity"]["recovery_takeover"]
    seconds, seed = timing["seconds"], timing["search"]["seed"]
    if (hashes(source) != hashes(inputs) or hashes(learner_source) != hashes(inputs)
            or source["learner"]["sha256"] != learner_meta["sha256"]
            or source["verify_backend"] != "cpu" or source["joints"] != timing["joints"]
            or (source["knots"], source["prefix_s"], source["max_action_delta"], source["replay_seconds"],
                source["search_seed"]) != (KNOTS, PREFIX_S, MAX_ACTION_DELTA, seconds, seed)):
        raise ValueError("use the learner checkpoint and search from the original CPU-verified relabel run")
    dt = parent.contract["physics_dt"] * parent.contract["decimation"]
    rows, knots, steps = saved_branches(search, cases, dt, seconds)
    session = dict(ankle_feedback=False, episode_seconds=seconds, scenario="nominal", batch_dofs_info=True,
                   backend="cpu")
    examples = []
    with standing_session([(seed, 0.)] * len(rows), checkpoint=learner, **session) as (env, actor, _, versions, _):
        if (any(bank.get(key) != value for key, value in panel_identity(env, versions, "cpu").items())
                or versions != source["versions"] or versions != timing["versions"]
                or timing["joints"] != [env.contract["joints"][i]["name"] for i in motor_indices(env.contract)]):
            raise ValueError("saved demonstrations must match the replay rig, physics and correction joints")
        corrections = env.neutral.new_tensor(knots)
        if (corrections.shape != (len(rows), KNOTS, len(timing["joints"])) or not corrections.isfinite().all()
                or (corrections.abs() > MAX_ACTION_DELTA + 1e-7).any()):
            raise ValueError("invalid bounded normalized learner corrections")
        scores = replay(env, actor, rows, [(seed, 0.)] * len(rows), seconds=seconds, knots=corrections,
                        examples=examples)
        for row, score, feet in zip(rows, scores, steps, strict=True):
            if not usable(score) or [step["foot"] for step in score["load_bearing_steps"]] != feet:
                raise RuntimeError(f"learner correction failed CPU verification at case {row['id']}, tick {row['branch_control']}")
    learner_pool = tuple(torch.cat(parts) for parts in zip(*examples, strict=True))
    print(f"Verified {len(rows)} learner branch replays", flush=True)

    ppo["actor"]["class_name"] = RECOVERY_CORRECTION_ACTOR
    ppo["obs_groups"]["actor"].extend(ACTOR_OBSERVATION_GROUPS)
    original_ids = [case["id"] for case in cases]
    for extra_source in extra:
        cases = cases + extra_source[3]
    trials = [(seed, 0.)] * len(cases) + [standing_trial(quiet_seed) for quiet_seed in QUIET_SEEDS]
    starts = [case["start"] for case in cases]
    torch.manual_seed(args.seed)
    with standing_session(trials, checkpoint=parent, recovery_observations=True, limb_observations=True, **session) as (
            env, base, _, versions, _):
        if any(any(source[0].get(key) != value for key, value in panel_identity(env, versions, "cpu").items())
               for source in extra):
            raise ValueError("extra training bank does not match the replay setup")
        _, pools = demonstration(env, base, None, cases, trials, seconds, split_falls="falls" in names)
        pools.append(learner_pool)
        contract = parent.contract | {key: env.contract[key] for key in ACTOR_OBSERVATION_GROUPS.values()}
        floor = getattr(args, "gate_floor", 0.)
        contract["recovery_correction"] = correction_contract(contract | {"recovery_correction": {"gate_floor": floor}})
        actor = RecoveryCorrectionActor(base, contract).to(env.device).eval()
        initial = deepcopy(actor.head.state_dict())
        labels = label_diagnostics(actor, pools, names)
        print(f"Verified {len(starts)} takeover demonstrations, label diagnostics {labels}", flush=True)

        args.output.mkdir(parents=True)
        encoded = encode_contract(contract)
        (args.output / "contract.json").write_bytes(encoded)
        run = dict(**inputs, learner=learner_meta, relabel_search=search_meta, relabel_run=source_meta, versions=versions,
                   seed=args.seed, fit_device=args.fit_device, replay_backend="cpu", replay_seconds=seconds,
                   quiet_seeds=list(QUIET_SEEDS), epochs=args.epochs, steps_per_epoch=32,
                   batch_size=sum(round(256 * weight) for weight in sample_mix),
                   learning_rate=args.learning_rate, sample_mix=dict(zip(names, sample_mix, strict=True)),
                   code=_git_state())
        if extra:
            run["extra_sources"] = [dict(bank=source[1], timing_report=source[2],
                                         cases=[case["id"] for case in source[3]]) for source in extra]
            if len(extra) == 1:
                run.update(extra_bank=extra[0][1], extra_timing_report=extra[0][2])
        write_json(args.output / "run.json", run)
        identity = parent.state["identity"] | dict(contract_sha256=sha256(encoded).hexdigest(),
                                                   ppo=ppo, recovery_correction=run, versions=versions)
        results = dict(split="train", cases=original_ids, label_diagnostics=labels, fits=[])
        if extra:
            results["extra_sources"] = run["extra_sources"]
            if len(extra) == 1:
                results["extra_cases"] = [case["id"] for case in extra[0][3]]
        for epoch in [0, *args.epochs]:
            actor.head.load_state_dict(initial)
            errors = None
            if epoch:
                errors = fit(actor, pools, seed=args.seed, epochs=epoch, device=args.fit_device,
                             learning_rate=args.learning_rate, sample_mix=sample_mix)
                actor.to(env.device)
            scores, _ = rollout(env, actor, starts, trials, seconds=seconds)
            for name, tensor in actor.base.state_dict().items():
                torch.testing.assert_close(tensor.cpu(), parent.state["actor_state_dict"][name], rtol=0, atol=0)
            save_state(args.output / f"model_{epoch}.pt",
                       dict(iter=epoch, identity=identity, actor_state_dict=actor.state_dict()))
            results["fits"].append(dict(epoch=epoch, scores=scores,
                                        action_rmse=dict(zip(names, errors, strict=True)) if errors else None))
            handoffs = scores[:len(starts)]
            holds = sum(map(usable, handoffs))
            steps = sum(usable(score) and bool(score["load_bearing_steps"]) for score in handoffs)
            quiet = sum(map(usable, scores[len(starts):]))
            print(f"Epoch {epoch}: {holds}/{len(starts)} handoff holds ({steps} with steps), "
                  f"{quiet}/{len(QUIET_SEEDS)} quiet holds", flush=True)
        write_json(args.output / "training_replay.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "timing-report", "parent", "learner", "relabel-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gate-floor", type=float, default=0., help="Minimum correction gate activation")
    parser.add_argument("--fall-weight", type=float, default=0., help="Fraction of batches drawn from a separate fall pool")
    parser.add_argument("--extra-bank", type=Path, action="append")
    parser.add_argument("--extra-timing-report", type=Path, action="append")
    args = parser.parse_args()
    if (args.epochs != sorted(set(args.epochs)) or args.epochs[0] < 1
            or not 0 <= args.seed < 1_000_000 or not 0 < args.learning_rate < 1
            or not 0 <= args.gate_floor < 1 or not 0 <= args.fall_weight < 1
            or (args.fall_weight > 0 and round(256 * args.fall_weight) == 0)):
        parser.error("use increasing positive epochs, a training seed and a learning rate below one")
    train(args)


if __name__ == "__main__":
    main()
