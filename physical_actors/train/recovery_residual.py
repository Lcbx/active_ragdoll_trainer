"""Search and imitate bounded motor corrections from live AMP touchdowns."""

import argparse
from functools import partial
from hashlib import sha256
from itertools import repeat
import json
from pathlib import Path

import numpy as np
import torch

from physical_actors.actors.settling_residual import (
    MAX_ACTION_DELTA, SETTLING_RESIDUAL_ACTOR, SettlingGate, SettlingResidualActor, corrected_actions,
    motor_indices, residual_contract,
)
from physical_actors.checkpoints import encode_contract, load_checkpoint, save_state
from physical_actors.eval.handoff_actions import panel_identity
from physical_actors.eval.handoff_post_step import (
    BRANCH_SECONDS, collect, correction_value, inputs, restore_branch, usable,
)
from physical_actors.eval.handoff_witness import ELITES, KNOTS, PREFIX_S, interpolated_corrections
from physical_actors.eval.standing import standing_session
from physical_actors.tasks.fall import CONTACT_THRESHOLD_N
from physical_actors.tasks.recovery import EPISODE_SECONDS, MOTOR_DEVELOPMENT_PANEL, TRAIN_TICKS
from physical_actors.tasks.standing import RECOVERY_WINDOW_S
from physical_actors.train.recovery_imitation import rollout
from physical_actors.train.recovery_settling import snapshot
from physical_actors.train.standing import _git_state


WIDTH = 24
SEED = 68722
FIT_SEED = 43


def training_kicks(bank):
    if (bank.get("panel"), bank.get("split"), bank.get("backend")) != (MOTOR_DEVELOPMENT_PANEL, "train", "cpu"):
        raise ValueError("use the CPU AMP training bank")
    rows = [row | {"id": i} for i, row in enumerate(bank["cases"]) if row["family"] == "off_balance"]
    if not rows or any(row["passive_steps"] not in TRAIN_TICKS for row in rows):
        raise ValueError("expected off-balance kicks at training timings")
    return rows


def branch(env, actor, starts, trials, *, knots=None, examples=None):
    gate = SettlingGate(env.contract)
    motors = motor_indices(env.contract)
    offsets = None if knots is None else interpolated_corrections(knots, env.dt)
    step = 0
    tails = {}

    def policy(obs):
        nonlocal step
        base = actor(obs)
        if offsets is None:
            return base
        if step >= len(offsets) and examples is None:
            return base
        weight = gate(obs)
        target = offsets[step] if step < len(offsets) else torch.zeros_like(offsets[0])
        step += 1
        base = base.clamp(-1, 1)
        actions = corrected_actions(base, target, motors, weight)
        if examples is not None:
            mask = weight > 0
            if mask.any():
                features = actor.get_latent(obs)[mask]
                examples.append((features, base[mask][:, motors], actions[mask][:, motors], weight[mask]))
        return actions

    def measure(motion, loads, speeds):
        final = round(RECOVERY_WINDOW_S / env.cfg.physics_dt)
        tails.update(final_mean_tilt_rad=np.arccos(motion[3][-final:].clip(-1, 1)).mean(axis=0),
                     final_mean_speed_mps=speeds[-final:].mean(axis=0),
                     nonfoot_fraction=(loads[1:, :, env.nonfeet] > CONTACT_THRESHOLD_N).any(axis=2).mean(axis=0))

    scores, _ = rollout(env, policy, starts, trials, seconds=BRANCH_SECONDS, initialize=restore_branch,
                        observe_trace=measure)
    return [score | {key: values[i].item() for key, values in tails.items()} for i, score in enumerate(scores)]


def search(session, starts, rounds, backend, seed, *, replay=branch, rank=correction_value, label="Search"):
    rows = [row for start in starts for row in repeat(start, WIDTH)]
    trials = [(seed, 0.)] * len(rows)
    with session(trials, backend=backend) as (env, actor, _, _, _):
        motors = motor_indices(env.contract)
        shape = (len(starts), WIDTH, KNOTS, len(motors))
        rng = torch.Generator(device=env.device).manual_seed(seed)
        archive = env.neutral.new_zeros((len(starts), ELITES, KNOTS, len(motors)))
        groups = torch.arange(len(starts), device=env.device)[:, None]
        slots = torch.arange(WIDTH, device=env.device) % ELITES
        for iteration in range(rounds):
            spread = 0.26 * max(0.25, 1 - iteration / rounds)
            candidates = archive[:, slots] + spread * torch.randn(shape, device=env.device, generator=rng)
            candidates[:, :ELITES] = archive
            candidates[:, -1] = 0
            candidates.clamp_(-MAX_ACTION_DELTA, MAX_ACTION_DELTA)
            scores = replay(env, actor, rows, trials, knots=candidates.flatten(0, 1))
            values = env.neutral.new_tensor([rank(score) for score in scores]).reshape(shape[:2])
            archive = candidates[groups, values.topk(ELITES, dim=1).indices]
            saves = np.array([usable(score) for score in scores]).reshape(shape[:2]).sum(axis=1)
            print(f"{label} {iteration + 1}/{rounds}, {backend} strict saves per case {saves.tolist()}", flush=True)
        return archive.cpu()


def verify(session, starts, archive, seed):
    rows = [row for start in starts for row in repeat(start, ELITES)]
    trials = [(seed, 0.)] * len(rows)
    with session(trials, backend="cpu") as (env, actor, _, _, _):
        scores = branch(env, actor, rows, trials, knots=archive.flatten(0, 1))
    for i, start in enumerate(starts):
        candidates = scores[i * ELITES:(i + 1) * ELITES]
        valid = [j for j, score in enumerate(candidates) if usable(score)]
        if valid:
            winner = max(valid, key=lambda j: correction_value(candidates[j]))
            start["correction"] = dict(knots=archive[i, winner].tolist(), score=candidates[winner])
        start["cpu_finalist_outcomes"] = [score["outcome"] for score in candidates]


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def fit(env, actor, verified, trials, epochs):
    demos = []
    knots = env.neutral.new_tensor([row["correction"]["knots"] for row in verified])
    demonstration = branch(env, actor, verified, trials, knots=knots, examples=demos)
    if not all(map(usable, demonstration)):
        raise RuntimeError("CPU demonstrations changed when replayed for fitting")
    features, base, targets, gate = map(torch.cat, zip(*demos, strict=True))
    torch.manual_seed(FIT_SEED)
    policy = SettlingResidualActor(actor, env.contract).to(env.device)
    optimizer = torch.optim.Adam(policy.head.parameters(), lr=3e-4)
    generator = torch.Generator(device=env.device).manual_seed(FIT_SEED)
    for _ in range(epochs):
        for ids in torch.randperm(len(features), generator=generator, device=env.device).split(128):
            delta = MAX_ACTION_DELTA * policy.head(features[ids])
            predicted = (base[ids] + gate[ids, None] * delta).clamp(-1, 1)
            loss = (predicted - targets[ids]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        delta = MAX_ACTION_DELTA * policy.head(features)
        error = ((base + gate[:, None] * delta).clamp(-1, 1) - targets).square().mean().sqrt()
    return policy.eval(), dict(samples=len(features), action_rmse=error.item(), epochs=epochs,
                               seed=FIT_SEED, learning_rate=3e-4, batch_size=128)


def fit_verified(session, parent, verified, epochs, output, search_path):
    trials = [(SEED, 0.)] * len(verified)
    with session(trials, backend="cpu") as (env, actor, _, _, _):
        policy, stats = fit(env, actor, verified, trials, epochs)
        learned = branch(env, policy, verified, trials)
    contract = parent.contract | {"settling_residual": residual_contract(parent.contract)}
    encoded = encode_contract(contract)
    (output / "contract.json").write_bytes(encoded)
    identity = parent.state["identity"] | dict(contract_sha256=sha256(encoded).hexdigest(),
                                               settling_residual=dict(fit=stats, search=inputs(search_path)))
    ppo = identity["ppo"]
    identity["ppo"] = ppo | {"actor": ppo["actor"] | {"class_name": SETTLING_RESIDUAL_ACTOR}}
    save_state(output / "model.pt", dict(iter=epochs, identity=identity, actor_state_dict=policy.state_dict()))
    write_json(output / "fit.json", stats | dict(cases=[row["id"] for row in verified], scores=learned))
    print(f"Fit {sum(map(usable, learned))}/{len(verified)} verified touchdown holds", flush=True)


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    bank, bank_info = snapshot(args.bank)
    rows = training_kicks(bank)
    parent = load_checkpoint(args.parent)
    if (parent.contract["task"]["rig"] != "mimickit_amp" or "wide_leg_targets" in parent.contract
            or parent.contract["task"].get("forward_commands", False)
            or any(key in parent.contract for key in ("obs_recovery", "obs_limbs"))
            or parent.state["identity"]["ppo"]["actor"]["class_name"] != "MLPModel"):
        raise ValueError("use the original AMP standing MLP")
    session = partial(standing_session, checkpoint=parent, ankle_feedback=False, episode_seconds=EPISODE_SECONDS,
                      scenario="nominal", batch_dofs_info=True)
    trials = [(bank["seed"], 0.)] * len(rows)
    with session(trials, backend="cpu") as (env, actor, _, versions, _):
        if any(bank[key] != value for key, value in panel_identity(env, versions, "cpu").items()):
            raise ValueError("training bank does not match the replay setup")
        with torch.no_grad():
            starts, rejected = collect(env, actor, rows, trials, at_touchdown=True)
    kicks = {row["id"]: row for row in rows}
    for start in starts:
        start["unbroken_standing"] = start.pop("unbroken_imitation")
        start.update({key: kicks[start["id"]][key] for key in ("passive_steps", "kick_world_delta_v_mps")})
    print(f"Collected {len(starts)}/{len(rows)} touchdowns, rejected {len(rejected)} events", flush=True)
    args.output.mkdir(parents=True)
    write_json(args.output / "touchdowns.json", dict(cases=starts, rejected=rejected, bank=bank_info,
                                                     checkpoint=inputs(args.parent), split="train"))
    if not starts:
        return
    branch_trials = [(SEED, 0.)] * len(starts)
    with session(branch_trials, backend="cpu") as (env, actor, _, _, _):
        for start, score in zip(starts, branch(env, actor, starts, branch_trials), strict=True):
            start["restored_standing"] = score
    unresolved = [row for row in starts if not usable(row["restored_standing"])]
    if unresolved and args.rounds:
        archive = search(session, unresolved, args.rounds, args.search_backend, SEED)
        verify(session, unresolved, archive, SEED)
    verified = [row for row in starts if "correction" in row]
    print(f"Verified {len(verified)}/{len(unresolved)} CPU corrections", flush=True)
    run = dict(bank=bank_info, parent=inputs(args.parent), versions=versions, code=_git_state(), split="train",
               residual=residual_contract(parent.contract),
               search=dict(seed=SEED, width=WIDTH, rounds=args.rounds, elites=ELITES, prefix_s=PREFIX_S,
                           backend=args.search_backend, verify_backend="cpu", action_bound=MAX_ACTION_DELTA),
               branch_seconds=BRANCH_SECONDS, cases=starts, rejected=rejected)
    write_json(args.output / "search.json", run)
    if verified and args.epochs:
        fit_verified(session, parent, verified, args.epochs, args.output, args.output / "search.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "parent", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--search-backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    if min(args.rounds, args.epochs) < 0:
        parser.error("search rounds and fit epochs must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
