"""Warm-start the P4a protection pilot from a nominal standing PPO actor."""

import argparse
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

from physical_actors.eval.contact_drop import calibrate
from physical_actors.eval.fall import _digest
from physical_actors.eval.standing import check_contract
from physical_actors.tasks.fall import (
    CHEST_DESCENT, CHEST_PEAK_N, CONTACT_THRESHOLD_N, HEAD_PEAK_N, HEAD_WINDOW_NS, IMPACT_WINDOW_S,
    PASSIVE_STEPS, PEAK_REWARDS, PILOT_SECONDS, PILOT_SPLITS, SETTLED_SPEED_MPS, validate_neutral_residual_rad,
)
from physical_actors.tasks.standing import StandingConfig
from physical_actors.train.standing import _git_state, _rescale_action_std, ppo_config


def train(output, *, source, reference, backend, seed, num_envs, iterations, steps,
          learning_rate, std_scale, peak_reward="additive", chest_descent=False, neutral_residual_rad=None):
    import genesis as gs
    from rsl_rl.runners import OnPolicyRunner
    import torch

    from physical_actors.envs.fall import FallEnv

    if output.exists():
        raise FileExistsError(output)
    if min(num_envs, iterations, steps) < 1 or not 0 <= seed < 1_000_000 or not 0 < std_scale < 1:
        raise ValueError("use a training seed in [0, 1000000), positive budgets and a std scale in (0, 1)")
    validate_neutral_residual_rad(neutral_residual_rad)
    ppo = ppo_config(steps, learning_rate=learning_rate, schedule="fixed")
    if num_envs * steps % ppo["algorithm"]["num_mini_batches"]:
        raise ValueError("rollout size must be divisible by the number of PPO mini-batches")
    source_bytes = (source.parent / "contract.json").read_bytes()
    state = torch.load(source, weights_only=True, map_location="cpu")
    identity = state["identity"]
    versions = {name: version(name) for name in ("genesis-world", "rsl-rl-lib", "torch", "tensordict")}
    if (sha256(source_bytes).hexdigest() != identity["contract_sha256"]
            or any(identity["versions"][name] != versions[name] for name in ("genesis-world", "rsl-rl-lib"))
            or identity["ppo"]["actor"] != ppo["actor"] or identity["ppo"]["obs_groups"] != ppo["obs_groups"]):
        raise ValueError("warm start requires the matching standing contract and PPO actor")
    source_contract = json.loads(source_bytes)
    cfg = replace(StandingConfig(**source_contract["task"]), num_envs=num_envs, episode_seconds=PILOT_SECONDS)
    calibration = calibrate(backend=backend, dt=cfg.physics_dt)
    if not calibration["passed"]:
        raise RuntimeError("P4a training requires calibrated floor contact loads")
    gs.init(backend={"cpu": gs.cpu, "gpu": gs.gpu}[backend], seed=seed, logging_level="warning")
    try:
        if gs.backend.name != calibration["backend"] or (backend == "gpu" and gs.backend == gs.cpu):
            raise RuntimeError("training requires the requested, calibrated simulator backend")
        env = FallEnv(cfg, reference, seed, peak_reward=peak_reward, chest_descent=chest_descent,
                      neutral_residual_rad=neutral_residual_rad)
        check_contract(env.contract, source_contract)
        contract = dict(env.contract, fall_protection={
            "version": 2, "reference_sha256": _digest(reference), "clip": "Walking",
            "training_split": PILOT_SPLITS["train"], "passive_physics_steps": PASSIVE_STEPS,
            "contact_threshold_n": CONTACT_THRESHOLD_N, "head_peak_n": HEAD_PEAK_N,
            "chest_peak_n": CHEST_PEAK_N, "head_window_ns": HEAD_WINDOW_NS,
            "impact_window_s": IMPACT_WINDOW_S, "settled_speed_mps": SETTLED_SPEED_MPS,
            "peak_reward": peak_reward, "reward_weights": env.fall_reward_weights,
        })
        if chest_descent:
            contract["fall_protection"]["chest_descent"] = CHEST_DESCENT
        if neutral_residual_rad is not None:
            contract["fall_protection"]["neutral_residual_rad"] = neutral_residual_rad
        encoded = (json.dumps(contract, indent=2, sort_keys=True) + "\n").encode()
        identity = dict(contract_sha256=sha256(encoded).hexdigest(), ppo=ppo,
                        backend=gs.backend.name, torch_device_type=torch.device(env.device).type, versions=versions)

        class FallRunner(OnPolicyRunner):
            def save(self, path, infos=None, *, iteration=None):
                path = Path(path)
                tmp = path.with_suffix(".tmp")
                iteration = self.current_learning_iteration if iteration is None else iteration
                torch.save(dict(self.alg.save(), iter=iteration, identity=identity, infos=infos), tmp)
                tmp.replace(path)
                self.logger.save_model(str(path), iteration)

        output.mkdir(parents=True)
        (output / "contract.json").write_bytes(encoded)
        metadata = dict(identity, seed=seed, envs=num_envs, iterations=iterations,
                        transitions=iterations * num_envs * steps, requested_backend=backend,
                        warm_start=str(source.resolve()), warm_start_sha256=_digest(source),
                        warm_start_std_scale=std_scale, calibration=calibration, code=_git_state())
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        runner = FallRunner(env, deepcopy(ppo), str(output), str(env.device))
        runner.alg.actor.load_state_dict(state["actor_state_dict"], strict=True)
        _rescale_action_std(runner.alg.actor.distribution, std_scale)
        if neutral_residual_rad is not None:
            # Keep the observation normalizer and hidden features, and start with zero mean correction.
            with torch.no_grad():
                head = runner.alg.actor.mlp[-1]
                head.weight.zero_()
                head.bias.zero_()
            runner.save(output / "model_initial.pt", iteration=-1)
        runner.learn(iterations)
    finally:
        gs.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm-start", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--std-scale", type=float, default=0.25)
    parser.add_argument("--peak-reward", choices=PEAK_REWARDS, default="additive")
    parser.add_argument("--chest-descent", action="store_true", help="penalize fast chest descent near the floor")
    parser.add_argument("--neutral-residual-rad", type=float,
                        help="train bounded per-joint corrections to neutral PD, starting from a zero mean correction")
    args = parser.parse_args()
    train(args.output, source=args.warm_start, reference=args.reference, backend=args.backend,
          seed=args.seed, num_envs=args.envs, iterations=args.iterations, steps=args.steps,
          learning_rate=args.learning_rate, std_scale=args.std_scale, peak_reward=args.peak_reward,
          chest_descent=args.chest_descent, neutral_residual_rad=args.neutral_residual_rad)


if __name__ == "__main__":
    main()
