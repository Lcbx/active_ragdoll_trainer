"""Warm-start PPO on moving handoffs while retaining the standing policy contract."""

import argparse
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

from physical_actors.actors.humanoid.genesis import genesis_session
from physical_actors.checkpoints import encode_contract, file_sha256, load_checkpoint, save_state
from physical_actors.eval.standing import check_contract
from physical_actors.tasks.recovery import (
    EPISODE_SECONDS, FAILURE_LIMITS, RESET_WEIGHTS, REWARD_WEIGHTS, TRAIN_TICKS, VALIDATION_TICKS,
)
from physical_actors.tasks.standing import StandingConfig
from physical_actors.train.standing import _git_state, _rescale_action_std, ppo_config


def train(output, *, source, development, backend, seed, num_envs, iterations, steps, learning_rate, std_scale):
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from physical_actors.envs.recovery import RecoveryEnv

    if output.exists():
        raise FileExistsError(output)
    if min(num_envs, iterations, steps) < 1 or not 0 <= seed < 1_000_000 or not 0 < std_scale <= 1:
        raise ValueError("use positive budgets, a training seed in [0, 1000000) and a std scale in (0, 1]")
    ppo = ppo_config(steps, learning_rate=learning_rate, schedule="fixed")
    if num_envs * steps % ppo["algorithm"]["num_mini_batches"]:
        raise ValueError("rollout size must be divisible by the number of PPO mini-batches")
    checkpoint = load_checkpoint(source)
    state = checkpoint.state
    source_identity = state["identity"]
    versions = {name: version(name) for name in ("genesis-world", "rsl-rl-lib", "torch", "tensordict")}
    if (any(versions[name] != source_identity["versions"][name] for name in ("genesis-world", "rsl-rl-lib"))
            or any(ppo[key] != source_identity["ppo"][key] for key in ("actor", "obs_groups"))):
        raise ValueError("warm start requires the matching standing actor and observation groups")
    cfg = replace(StandingConfig(**checkpoint.contract["task"]), num_envs=num_envs, episode_seconds=EPISODE_SECONDS)
    raw_report = development.read_bytes()
    report = json.loads(raw_report)
    torch.manual_seed(seed)
    with genesis_session(backend, seed=seed) as gs:
        if backend == "gpu" and gs.backend == gs.cpu:
            raise RuntimeError("GPU requested but Genesis resolved to CPU")
        env = RecoveryEnv(cfg, report, seed)
        check_contract(env.contract, checkpoint.contract)
        encoded = encode_contract(env.contract)
        recovery = dict(version=1, training_passive_ticks=TRAIN_TICKS, validation_passive_ticks=VALIDATION_TICKS,
                        bank_sha256=sha256(raw_report).hexdigest(), reset_counts=env.reset_counts,
                        reset_weights=RESET_WEIGHTS, reward_weights=REWARD_WEIGHTS, failure_limits=FAILURE_LIMITS,
                        reset_contact="last stored upward foot loads", floor_friction=1.0)
        identity = dict(contract_sha256=sha256(encoded).hexdigest(), ppo=ppo, recovery=recovery,
                        backend=gs.backend.name, torch_device_type=torch.device(env.device).type, versions=versions)

        class RecoveryRunner(OnPolicyRunner):
            def save(self, path, infos=None):
                iteration = self.current_learning_iteration
                save_state(path, dict(self.alg.save(), iter=iteration, identity=identity, infos=infos))
                self.logger.save_model(str(path), iteration)

        output.mkdir(parents=True)
        (output / "contract.json").write_bytes(encoded)
        run = dict(identity, seed=seed, envs=num_envs, iterations=iterations,
                   transitions=iterations * num_envs * steps, requested_backend=backend,
                   development=str(development.resolve()), warm_start=str(source.resolve()),
                   warm_start_sha256=file_sha256(source), warm_start_std_scale=std_scale, code=_git_state())
        (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        runner = RecoveryRunner(env, deepcopy(ppo), str(output), str(env.device))
        runner.alg.actor.load_state_dict(state["actor_state_dict"], strict=True)
        _rescale_action_std(runner.alg.actor.distribution, std_scale)
        runner.learn(iterations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm-start", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--std-scale", type=float, default=0.25)
    args = parser.parse_args()
    train(args.output, source=args.warm_start, development=args.development, backend=args.backend, seed=args.seed,
          num_envs=args.envs, iterations=args.iterations, steps=args.steps,
          learning_rate=args.learning_rate, std_scale=args.std_scale)


if __name__ == "__main__":
    main()
