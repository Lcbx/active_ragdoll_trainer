"""Train a nominal standing policy with Genesis and RSL-RL PPO."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import random
import subprocess

from physical_actors.tasks.standing import StandingConfig


def ppo_config(steps):
    model = {"class_name": "MLPModel", "hidden_dims": [512, 256, 128],
             "activation": "elu", "obs_normalization": True}
    return {
        "num_steps_per_env": steps, "save_interval": 50, "logger": "tensorboard",
        "obs_groups": {"actor": ["actor"], "critic": ["actor", "critic_extra"]},
        "actor": {**model, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.6}},
        "critic": dict(model),
        "algorithm": {
            "class_name": "PPO", "learning_rate": 1e-3, "schedule": "adaptive",
            "desired_kl": 0.01, "clip_param": 0.2, "gamma": 0.99, "lam": 0.95,
            "num_learning_epochs": 5, "num_mini_batches": 4,
            "entropy_coef": 0.005, "max_grad_norm": 1.0,
        },
    }


def _git_state():
    try:
        repo = Path(__file__).resolve().parents[2]
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
        return {"revision": revision, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return None


def train(output, *, env_cfg, backend, seed, iterations, steps, resume=None):
    import genesis as gs
    import numpy as np
    from rsl_rl.runners import OnPolicyRunner
    import torch

    from physical_actors.envs.standing import StandingEnv

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"run directory already exists: {output}")
    config = ppo_config(steps)
    batches = config["algorithm"]["num_mini_batches"]
    if iterations < 1 or steps < 1 or env_cfg.num_envs * steps % batches:
        raise ValueError(f"iterations and steps must be positive and rollout size divisible by {batches}")
    gs.init(backend={"cpu": gs.cpu, "gpu": gs.gpu}[backend], seed=seed, logging_level="warning")
    try:
        if backend == "gpu" and gs.backend == gs.cpu:
            raise RuntimeError("GPU requested but Genesis resolved to CPU")
        env = StandingEnv(env_cfg)
        device = torch.device(env.device)
        use_cuda = device.type == "cuda"
        contract = json.dumps(env.contract, indent=2, sort_keys=True) + "\n"
        identity = {
            "contract_sha256": sha256(contract.encode()).hexdigest(),
            "ppo": config, "backend": gs.backend.name, "torch_device_type": device.type,
            "versions": {name: version(name) for name in ("genesis-world", "rsl-rl-lib", "torch", "tensordict")},
        }

        class StandingRunner(OnPolicyRunner):
            def save(self, path, infos=None):
                path = Path(path)
                tmp = path.with_suffix(".tmp")
                state = self.alg.save()
                kind, keys, position, has_gauss, cached = np.random.get_state()
                state.update(
                    iter=self.current_learning_iteration, infos=infos, identity=identity,
                    rng={"torch": torch.get_rng_state(), "python": random.getstate(),
                         "numpy": (kind, keys.tolist(), position, has_gauss, cached),
                         "cuda": torch.cuda.get_rng_state(device) if use_cuda else None},
                )
                torch.save(state, tmp)
                tmp.replace(path)
                self.logger.save_model(str(path), self.current_learning_iteration)

            def resume_from(self, path):
                state = torch.load(path, weights_only=True, map_location="cpu")
                if state["identity"] != identity:
                    raise ValueError("checkpoint environment, PPO config, backend or versions differ")
                self.alg.load(state, load_cfg=None, strict=True)
                self.current_learning_iteration = state["iter"] + 1
                rng = state["rng"]
                torch.set_rng_state(rng["torch"])
                random.setstate(rng["python"])
                kind, keys, position, has_gauss, cached = rng["numpy"]
                np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
                if use_cuda:
                    torch.cuda.set_rng_state(rng["cuda"], device)

        runner = StandingRunner(env, deepcopy(config), str(output), str(device))
        if resume is not None:
            runner.resume_from(resume)
        metadata = {
            **identity, "environment": asdict(env_cfg), "seed": seed,
            "requested_backend": backend, "device": str(device),
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if use_cuda else None,
            "code": _git_state(), "resume_from": str(Path(resume).resolve()) if resume is not None else None,
            "start_iteration": runner.current_learning_iteration, "iterations": iterations,
            "planned_env_steps": iterations * steps * env.num_envs,
        }
        output.mkdir(parents=True, exist_ok=False)
        (output / "contract.json").write_bytes(contract.encode())
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        runner.learn(num_learning_iterations=iterations)
        return output / f"model_{runner.current_learning_iteration}.pt"
    finally:
        gs.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    checkpoint = train(args.output, env_cfg=StandingConfig(num_envs=args.envs, episode_seconds=args.episode_seconds),
                       backend=args.backend, seed=args.seed, iterations=args.iterations,
                       steps=args.steps, resume=args.resume)
    print(f"Saved {checkpoint}")


if __name__ == "__main__":
    main()
