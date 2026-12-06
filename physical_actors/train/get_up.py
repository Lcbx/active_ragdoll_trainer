"""Train a PPO get-up policy on settled fallen states."""

import argparse
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

from physical_actors.actors.humanoid.genesis import genesis_session
from physical_actors.checkpoints import encode_contract, file_sha256, save_state
from physical_actors.refs.get_up import CLIP_MIN_PELVIS_FRACTIONS, FINAL_FALLEN_FRACTION
from physical_actors.tasks.get_up import EPISODE_SECONDS
from physical_actors.tasks.standing import StandingConfig
from physical_actors.train.standing import _git_state, ppo_config


def train(output, *, bank, backend, seed, num_envs, iterations, steps, learning_rate, clip_resets=None,
          wide_leg_targets=False, wide_ankle_targets=False):
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from physical_actors.envs.get_up import GetUpEnv

    if output.exists():
        raise FileExistsError(output)
    if min(num_envs, iterations, steps) < 1 or not 0 <= seed < 1_000_000:
        raise ValueError("use positive training budgets and a training seed in [0, 1000000)")
    ppo = ppo_config(steps, learning_rate=learning_rate)
    if num_envs * steps % ppo["algorithm"]["num_mini_batches"]:
        raise ValueError("rollout size must be divisible by the number of PPO mini-batches")
    cfg = StandingConfig(num_envs=num_envs, episode_seconds=EPISODE_SECONDS, directional_action_scale=True)
    torch.manual_seed(seed)
    with genesis_session(backend, seed=seed) as gs:
        if backend == "gpu" and gs.backend == gs.cpu:
            raise RuntimeError("GPU requested but Genesis resolved to CPU")
        env = GetUpEnv(cfg, bank, split="train", seed=seed, clip_resets=clip_resets,
                       curriculum_steps=iterations * steps, wide_leg_targets=wide_leg_targets,
                       wide_ankle_targets=wide_ankle_targets)
        encoded = encode_contract(env.contract)
        versions = {name: version(name) for name in ("genesis-world", "rsl-rl-lib", "torch", "tensordict")}
        identity = dict(contract_sha256=sha256(encoded).hexdigest(), ppo=ppo,
                        backend=gs.backend.name, torch_device_type=torch.device(env.device).type, versions=versions)

        class GetUpRunner(OnPolicyRunner):
            def save(self, path, infos=None):
                iteration = self.current_learning_iteration
                save_state(path, dict(self.alg.save(), iter=iteration, identity=identity, infos=infos))
                self.logger.save_model(str(path), iteration)

        output.mkdir(parents=True)
        (output / "contract.json").write_bytes(encoded)
        metadata = dict(identity, seed=seed, envs=num_envs, iterations=iterations,
                        transitions=iterations * num_envs * steps, requested_backend=backend,
                        bank=str(bank.resolve()), training_split="train",
                        bank_manifest_sha256=file_sha256(bank / "manifest.json"), code=_git_state())
        if clip_resets is not None:
            metadata["clip_curriculum"] = dict(
                path=str(clip_resets.resolve()),
                phase_reset_rows=[len(pool) for pool in env.clip_pools],
                phase_min_pelvis_fraction=[*CLIP_MIN_PELVIS_FRACTIONS, None],
                final_fallen_fraction=FINAL_FALLEN_FRACTION,
            )
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        runner = GetUpRunner(env, deepcopy(ppo), str(output), str(env.device))
        runner.learn(iterations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--clip-resets", type=Path, help="screened animation resets for the training curriculum")
    parser.add_argument("--wide-leg-targets", action="store_true",
                        help="allow hip and knee pitch targets up to the rig limits minus the action margin")
    parser.add_argument("--wide-ankle-targets", action="store_true",
                        help="allow positive ankle pitch targets up to the rig limit minus the action margin")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()
    train(args.output, bank=args.bank, backend=args.backend, seed=args.seed, num_envs=args.envs,
          iterations=args.iterations, steps=args.steps, learning_rate=args.learning_rate, clip_resets=args.clip_resets,
          wide_leg_targets=args.wide_leg_targets, wide_ankle_targets=args.wide_ankle_targets)


if __name__ == "__main__":
    main()
