"""Replay paired get-up trials from held-out settled fallen states."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from physical_actors.actors.humanoid.genesis import genesis_session
from physical_actors.checkpoints import file_sha256, load_checkpoint
from physical_actors.eval.outcomes import finish_replay
from physical_actors.eval.standing import check_contract
from physical_actors.refs.fallen import POSTURES
from physical_actors.tasks.get_up import CONTRACT_VERSION, EPISODE_SECONDS
from physical_actors.tasks.standing import StandingConfig


CONTROLLERS = ("passive", "neutral_pd")


def select_rows(postures, frames, count, seed):
    """Keep posture totals balanced and include both sources where available."""
    rng = np.random.default_rng(seed)
    chosen = []
    for code in range(len(POSTURES)):
        walking = rng.permutation(np.flatnonzero((postures == code) & (frames >= 0)))
        drops = rng.permutation(np.flatnonzero((postures == code) & (frames == -1)))
        walking_count = min(len(walking), max(count - len(drops), (count + 1) // 2))
        chosen.extend(walking[:walking_count])
        chosen.extend(drops[:count - walking_count])
    return sorted(map(int, chosen))


def _rollout(env, policy, *, passive=False):
    return finish_replay(get_up_steps(env, policy, passive=passive))


def get_up_steps(env, policy, *, passive=False):
    import torch

    obs = env.get_observations()
    zero = torch.zeros_like(env.previous_action)
    returns = env.neutral.new_zeros(env.num_envs)
    peak_progress = torch.zeros_like(returns)
    longest = torch.zeros_like(env.episode_length_buf)
    outcomes = torch.zeros_like(longest)
    for step in range(env.max_episode_length):
        actions = zero if policy is None else policy(obs)
        obs, rewards, done, extras = env.step(actions, passive=passive, auto_reset=False)
        sample = extras["get_up"]
        end = torch.where(sample["simulation_fault"], 3, torch.where(sample["invalid_action"], 2,
                          torch.where(sample["success"], 1, 0)))
        outcomes = torch.where(done, end, outcomes)
        returns += rewards
        longest = torch.maximum(longest, sample["standing_steps"])
        peak_progress = torch.maximum(peak_progress, sample["torso_progress"])
        if env.finished.all():
            break
        if step + 1 < env.max_episode_length:
            yield
    names = ("timeout", "success", "invalid_action", "simulator_fault")
    return [dict(outcome=names[result], seconds=steps * env.dt, reward=reward,
                 longest_hold_s=hold * env.dt, peak_torso_progress=progress)
            for result, steps, reward, hold, progress in zip(outcomes.tolist(), env.episode_length_buf.tolist(),
                                                            returns.tolist(), longest.tolist(), peak_progress.tolist())]


def _summary(trials, controllers):
    summary = {}
    for name in controllers:
        rows = [trial["controllers"][name] for trial in trials]
        successes = sum(row["outcome"] == "success" for row in rows)
        summary[name] = dict(trials=len(rows), successes=successes, success_rate=successes / len(rows) if rows else None,
                             timeouts=sum(row["outcome"] == "timeout" for row in rows),
                             invalid_actions=sum(row["outcome"] == "invalid_action" for row in rows),
                             simulator_faults=sum(row["outcome"] == "simulator_fault" for row in rows),
                             mean_reward=float(np.mean([row["reward"] for row in rows])) if rows else None)
    return summary


@contextmanager
def get_up_session(bank, *, split, backend, seed, num_envs, checkpoint=None, viewer_options=None,
                   expected_manifest_sha256=None):
    from rsl_rl.models import MLPModel

    from physical_actors.envs.get_up import GetUpEnv

    loaded = load_checkpoint(checkpoint) if checkpoint is not None else None
    versions = {name: version(name) for name in ("genesis-world", "rsl-rl-lib", "torch", "tensordict")}
    cfg = StandingConfig(episode_seconds=EPISODE_SECONDS)
    contract_version = CONTRACT_VERSION
    wide_leg_targets = False
    wide_ankle_targets = False
    if loaded is not None:
        identity = loaded.state["identity"]
        if any(identity["versions"][name] != versions[name] for name in ("genesis-world", "rsl-rl-lib")):
            raise ValueError("checkpoint Genesis or RSL-RL version differs from evaluation")
        cfg = StandingConfig(**loaded.contract["task"])
        get_up = loaded.contract.get("get_up", {})
        contract_version = get_up.get("version")
        wide_leg_targets = get_up.get("wide_leg_targets", False)
        wide_ankle_targets = get_up.get("wide_ankle_targets", False)

    with genesis_session(backend, seed=seed) as gs:
        if backend == "gpu" and gs.backend == gs.cpu:
            raise RuntimeError("GPU requested but Genesis resolved to CPU")
        env = GetUpEnv(replace(cfg, num_envs=num_envs), bank, split=split, seed=seed,
                       contract_version=contract_version, wide_leg_targets=wide_leg_targets,
                       wide_ankle_targets=wide_ankle_targets, viewer_options=viewer_options,
                       expected_manifest_sha256=expected_manifest_sha256)
        policy = None
        if loaded is not None:
            check_contract(env.contract, loaded.contract)
            ppo = identity["ppo"]
            options = dict(ppo["actor"])
            if options.pop("class_name") != "MLPModel" or ppo["obs_groups"]["actor"] != ["actor"]:
                raise ValueError("expected a get-up PPO MLP with proprioceptive observations")
            model = MLPModel(env.get_observations(), ppo["obs_groups"], "actor", env.num_actions, **options)
            model.load_state_dict(loaded.state["actor_state_dict"], strict=True)
            policy = model.to(env.device).eval()
            neutral = identity.get("experimental_neutral_motors", ())
            if neutral:
                policy = _neutral_motor_policy(model, env.contract["joints"], neutral)
        yield env, policy, loaded, versions, gs.backend.name


def _neutral_motor_policy(model, joints, neutral):
    import torch

    ordered = [joint["name"] for joint in joints]
    indices = [ordered.index(name) for name in neutral]

    def policy(obs):
        actions = model(obs)
        selected = actions[:, indices]
        actions[:, indices] = torch.where(selected.isfinite(), 0, selected)
        return actions

    return policy


def evaluate(bank, *, split, backend, seed, per_posture, checkpoint=None):
    import torch

    if split not in ("val", "test") or per_posture < 1:
        raise ValueError("use a held-out split and a positive trial count per posture")
    manifest_hash = file_sha256(bank / "manifest.json")
    with torch.inference_mode(), get_up_session(
        bank, split=split, backend=backend, seed=seed, num_envs=per_posture * len(POSTURES), checkpoint=checkpoint,
        expected_manifest_sha256=manifest_hash,
    ) as (env, policy, loaded, versions, resolved_backend):
        rows = select_rows(env.postures, env.walking_frames, per_posture, seed)
        if len(rows) != env.num_envs:
            raise ValueError("requested more starts per posture than the split contains")
        trials = [dict(row=row, posture=POSTURES[env.postures[row]], walking_frame=int(env.walking_frames[row]),
                       source="walking_fall" if env.walking_frames[row] >= 0 else "relaxed_drop", controllers={})
                  for row in rows]
        controllers = dict.fromkeys(CONTROLLERS)
        if loaded is not None:
            controllers["policy"] = policy
        for name, policy in controllers.items():
            env.reset_trials(rows)
            results = _rollout(env, policy, passive=name == "passive")
            for trial, result in zip(trials, results, strict=True):
                trial["controllers"][name] = result
            print(f"{name}: {sum(row['outcome'] == 'success' for row in results)}/{len(results)} held standing",
                  flush=True)
        env.reset_trials(rows, upright=True)
        upright = _rollout(env, None)
        report = dict(split=split, sample_seed=seed, bank=str(bank),
                      bank_manifest_sha256=manifest_hash, backend=resolved_backend, versions=versions,
                      contract=env.contract["get_up"], rig_sha256=env.contract["mjcf_sha256"],
                      control_dt_s=env.dt, episode_seconds=env.cfg.episode_seconds, trials=trials,
                      upright_sanity=_summary([{"controllers": {"neutral_pd": row}} for row in upright], ("neutral_pd",)),
                      overall=_summary(trials, controllers),
                      by_posture={name: _summary([row for row in trials if row["posture"] == name], controllers)
                                  for name in POSTURES},
                      by_source={name: _summary([row for row in trials if row["source"] == name], controllers)
                                 for name in ("walking_fall", "relaxed_drop")})
        if loaded is not None:
            report.update(checkpoint=str(loaded.path), checkpoint_sha256=file_sha256(loaded.path),
                          checkpoint_iteration=loaded.state["iter"])
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--seed", type=int, default=907)
    parser.add_argument("--per-posture", type=int, default=24)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = evaluate(args.bank, split=args.split, backend=args.backend, seed=args.seed,
                      per_posture=args.per_posture, checkpoint=args.checkpoint)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
