"""Train a standing or forward-command policy with Genesis and RSL-RL PPO."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil, isfinite
from pathlib import Path
import random
import subprocess
import sys

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.checkpoints import encode_contract, file_sha256, load_checkpoint, load_state, save_state
from physical_actors.eval.gates import STAGE_SUCCESS_FRACTION
from physical_actors.tasks.locomotion import STANDING_COMMAND_OBSERVATION, VELOCITY_COMMAND_OBSERVATION
from physical_actors.tasks.step_stop import COMMAND_INITIAL_STD
from physical_actors.tasks.standing import LEGACY_SETTLING_RAMP, START_STAGES, PushSchedule, StandingConfig


CURRICULUM_BOUNDARIES = (30_000_000, 60_000_000)
ACTOR_CONTRACT_FIELDS = ("actor", "mjcf_sha256", "frame", "physics_dt", "decimation",
                         "joints", "obs_actor", "action")


def _warm_start_command_columns(source, target):
    source_obs = source["obs_actor"]
    target_obs = target["obs_actor"]
    columns = None
    if ("locomotion" not in source and "locomotion" in target
            and STANDING_COMMAND_OBSERVATION in source_obs):
        index = source_obs.index(STANDING_COMMAND_OBSERVATION)
        if target_obs[index:index + 1] == [VELOCITY_COMMAND_OBSERVATION]:
            offset = sum(term[1] for term in source_obs[:index])
            columns = slice(offset, offset + STANDING_COMMAND_OBSERVATION[1])
            source = {**source, "obs_actor": [
                *source_obs[:index], VELOCITY_COMMAND_OBSERVATION, *source_obs[index + 1:],
            ]}
    if any(source[field] != target[field] for field in ACTOR_CONTRACT_FIELDS):
        raise ValueError("warm-start actor contract differs")
    return columns


def _resume_contract_hashes(contract, *, add_settling_reward):
    task = dict(contract["task"])
    if add_settling_reward:
        del task["settling_reward_weight"]
        task.pop("sustained_settling", None)
        for field in LEGACY_SETTLING_RAMP:
            task.pop(field, None)
        weights = dict(contract["reward_weights"])
        del weights["settling"]
        contracts = [{**contract, "task": task, "reward_weights": weights}]
    else:
        contracts = [contract]
        if task.get("sustained_settling") and all(task.get(key) == value for key, value in LEGACY_SETTLING_RAMP.items()):
            # A legacy hash is valid only with the objective used before the settings were recorded.
            for field in LEGACY_SETTLING_RAMP:
                del task[field]
            contracts.append({**contract, "task": task})
    if contract.get("actor") == AMP_RIG and task.get("directional_action_scale") is True:
        # Early AMP runs could save the flag as false with the same directional motor targets.
        contracts += [{**item, "task": {**item["task"], "directional_action_scale": False}}
                      for item in contracts]
    return {sha256(encode_contract(item)).hexdigest() for item in contracts}


def ppo_config(steps, *, learning_rate=1e-3, schedule="adaptive"):
    if schedule not in ("adaptive", "fixed"):
        raise ValueError("PPO schedule must be adaptive or fixed")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning rate must be positive and finite")
    if schedule == "adaptive" and not 1e-5 <= learning_rate <= 1e-2:
        raise ValueError("initial learning rate must be within the PPO adaptive schedule bounds [1e-5, 1e-2]")
    model = {"class_name": "MLPModel", "hidden_dims": [512, 256, 128],
             "activation": "elu", "obs_normalization": True}
    return {
        "num_steps_per_env": steps, "save_interval": 50, "logger": "tensorboard",
        "obs_groups": {"actor": ["actor"], "critic": ["actor", "critic_extra"]},
        "actor": {**model, "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.6}},
        "critic": dict(model),
        "algorithm": {
            "class_name": "PPO", "learning_rate": learning_rate, "schedule": schedule,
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


def _validation_report(checkpoint, backend, episode_seconds, scenario):
    suffix = ".val.json" if scenario == "recorded" else f".val-{scenario}.json"
    report_path = checkpoint.with_suffix(suffix)
    subprocess.run([
        sys.executable, "-m", "physical_actors.eval.standing", "--backend", backend,
        "--split", "val", "--episodes", "1000", "--episode-seconds", str(episode_seconds),
        "--checkpoint", str(checkpoint), "--output", str(report_path), "--scenario", scenario,
    ], check=True)
    return json.loads(report_path.read_text(encoding="utf-8"))


def _validate(checkpoint, backend, episode_seconds, *, perturbed=False):
    report = _validation_report(checkpoint, backend, episode_seconds, "varied" if perturbed else "recorded")
    if perturbed:
        kick = _validation_report(checkpoint, backend, episode_seconds, "kick")
        return (report["survival_fraction"] >= STAGE_SUCCESS_FRACTION
                and kick["recovery_fraction"] >= STAGE_SUCCESS_FRACTION
                and all(result["counts"]["simulation_fault"] == result["counts"]["invalid_action"] == 0
                        for result in (report, kick)))
    return (
        report["survival_fraction"] >= STAGE_SUCCESS_FRACTION and report["episode_means"]["tilt_deg"] < 5
        and report["episode_means"]["saturated_fraction"] < 0.01
        and report["counts"]["simulation_fault"] == report["counts"]["invalid_action"] == 0
    )


def _resolve_seed(seed, varied, resume, state, *, pushed=False):
    if varied and state is not None:
        identity = state["identity"]
        if "pose_bank_seed" in identity:
            bank_seed = identity["pose_bank_seed"]
        else:
            try:
                run = json.loads((Path(resume).parent / "run.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise ValueError("legacy P1b resume requires the original run.json to recover the pose-bank seed") from error
            if any(run.get(key) != value for key, value in identity.items()):
                raise ValueError("legacy P1b run.json does not match the checkpoint identity")
            bank_seed = run.get("seed")
        if type(bank_seed) is not int:
            raise ValueError("checkpoint is missing a valid P1b pose-bank seed")
        if seed is not None and seed != bank_seed:
            raise ValueError(f"P1b resume requires the original pose-bank seed {bank_seed}")
        return bank_seed
    if pushed and state is not None:
        push_seed = state["identity"].get("push_seed")
        if type(push_seed) is not int or (seed is not None and seed != push_seed):
            raise ValueError("push-training resume requires the original run seed")
        return push_seed
    return 0 if seed is None else seed


def _rescale_action_std(distribution, scale):
    import torch

    # Scale the same effective standard deviation that RSL-RL samples from.
    with torch.no_grad():
        lower, upper = distribution.std_range
        parameter = distribution.std_param
        target = parameter.clamp(lower, upper) * scale
        if not ((target > lower) & (target < upper)).all():
            raise ValueError(f"scaled action standard deviations must lie strictly within ({lower:g}, {upper:g})")
        parameter.copy_(target)


def train(output, *, env_cfg, backend, seed=None, iterations, steps, learning_rate=1e-3, schedule="adaptive", resume=None,
          validate_every=None, profile=None, warm_start=None, initial_start_stage=None, add_settling_reward=False,
          resume_action_std_scale=None, warm_start_action_std_scale=None, cue_residual=False):
    if env_cfg.step_and_stop and env_cfg.perturbed_starts:
        raise ValueError("step-and-stop training requires nominal starts until the paired validation gate is met")
    if env_cfg.step_and_stop and validate_every is not None:
        raise ValueError("--validate-every is unavailable for step-and-stop. Use the paired step-and-stop evaluator "
                         "(python -m physical_actors.eval.step_stop)")

    import genesis as gs
    import numpy as np
    from rsl_rl.runners import OnPolicyRunner
    import torch

    from physical_actors.actors.cue_residual import CUE_RESIDUAL_ACTOR, cue_command_start
    from physical_actors.envs.standing import StandingEnv

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"run directory already exists: {output}")
    config = ppo_config(steps, learning_rate=learning_rate, schedule=schedule)
    batches = config["algorithm"]["num_mini_batches"]
    if iterations < 1 or steps < 1 or env_cfg.num_envs * steps % batches:
        raise ValueError(f"iterations and steps must be positive and rollout size divisible by {batches}")
    if resume is not None and warm_start is not None:
        raise ValueError("resume and warm start are mutually exclusive")
    if add_settling_reward and (resume is None or not env_cfg.settling_reward_weight > 0):
        raise ValueError("adding a settling reward requires a resume checkpoint and positive settling reward weight")
    if resume_action_std_scale is not None and (resume is None or not 0 < resume_action_std_scale < 1):
        raise ValueError("reducing action standard deviation requires a resume checkpoint and a scale in (0, 1)")
    if warm_start_action_std_scale is not None and (warm_start is None or not 0 < warm_start_action_std_scale < 1):
        raise ValueError("scaling warm-start action standard deviation requires a warm start and a scale in (0, 1)")
    varied = env_cfg.perturbed_starts
    pushed = env_cfg.push_schedule is not None
    commanded = env_cfg.forward_commands
    resume_state = None if resume is None else load_state(resume)
    if resume_state is not None:
        if "rng" not in resume_state:
            raise ValueError("resume requires a PPO training checkpoint; use --warm-start for actor weights")
        resume_residual = resume_state["identity"]["ppo"]["actor"]["class_name"] == CUE_RESIDUAL_ACTOR
        if cue_residual and not resume_residual:
            raise ValueError("cue-residual resumption requires a cue-residual checkpoint")
        cue_residual = resume_residual
    if cue_residual and (not env_cfg.step_and_stop or (warm_start is None and resume_state is None)):
        raise ValueError("cue-residual training requires step-and-stop and a warm start or residual resume")
    seed = _resolve_seed(seed, varied, resume, resume_state, pushed=pushed)
    if initial_start_stage is None:
        initial_start_stage = 0 if resume_state is None else resume_state["identity"].get("initial_start_stage", 0)
    if type(initial_start_stage) is not int or not 0 <= initial_start_stage < len(START_STAGES):
        raise ValueError("invalid initial standing reset stage")
    if initial_start_stage and not varied:
        raise ValueError("a nonzero initial reset stage requires P1b")
    validation_seconds = 20.0 if varied else 10.0
    if commanded and validate_every is not None:
        raise ValueError("use the locomotion evaluator for P2 checkpoints")
    if validate_every is not None and (validate_every < 1 or env_cfg.episode_seconds != validation_seconds):
        raise ValueError(f"validation requires a positive interval and {validation_seconds:g}-second episodes")
    if varied and validate_every is not None and not (env_cfg.observation_noise and env_cfg.domain_randomization):
        raise ValueError("P1b validation requires observation noise and domain randomization")
    steps_per_update = env_cfg.num_envs * steps
    boundaries = [ceil(count / steps_per_update) for count in CURRICULUM_BOUNDARIES] if varied else []
    if (varied or pushed or commanded) and (1_000_000 <= seed < 1_001_000 or 2_000_000 <= seed < 2_001_000):
        raise ValueError("training seed overlaps a reserved evaluation range")
    gs.init(backend={"cpu": gs.cpu, "gpu": gs.gpu}[backend], seed=seed, logging_level="warning")
    try:
        if backend == "gpu" and gs.backend == gs.cpu:
            raise RuntimeError("GPU requested but Genesis resolved to CPU")
        env = StandingEnv(env_cfg, start_stage=initial_start_stage, pose_bank_seed=seed)
        device = torch.device(env.device)
        use_cuda = device.type == "cuda"
        contract = encode_contract(env.contract)
        target_contract = json.loads(contract)
        residual_warm_start = False
        if cue_residual:
            config["actor"].update(class_name=CUE_RESIDUAL_ACTOR, command_start=cue_command_start(target_contract))
            if resume_state is not None:
                saved_actor = resume_state["identity"]["ppo"]["actor"]
                if "freeze_residual_normalization" in saved_actor:
                    config["actor"]["freeze_residual_normalization"] = saved_actor["freeze_residual_normalization"]
        if warm_start is not None:
            warm_start = Path(warm_start)
            source = load_checkpoint(warm_start, mismatch="warm-start checkpoint and contract.json do not match")
            state, source_contract = source.state, source.contract
            command_columns = _warm_start_command_columns(source_contract, target_contract)
            source_actor = dict(state["identity"]["ppo"]["actor"])
            residual_warm_start = source_actor["class_name"] == CUE_RESIDUAL_ACTOR
            expected_actor = config["actor"]
            if residual_warm_start:
                source_schedule = source_contract.get("locomotion")
                target_schedule = target_contract.get("locomotion")
                compatible_schedule = source_schedule == target_schedule
                if env_cfg.two_step and source_schedule and "required_steps" not in source_schedule:
                    extension_fields = {"move_duration_steps", "required_steps", "travel_reference"}
                    compatible_schedule = (
                        {key: value for key, value in source_schedule.items() if key not in extension_fields}
                        == {key: value for key, value in target_schedule.items() if key not in extension_fields}
                    )
                if not cue_residual or not source_contract["task"].get("step_and_stop") or not compatible_schedule:
                    raise ValueError("a residual warm start requires compatible step-and-stop and --cue-residual")
                source_actor.pop("freeze_residual_normalization", None)
            elif cue_residual:
                if command_columns is None:
                    raise ValueError("cue-residual training needs a standing checkpoint with a zero command slot")
                expected_actor = {key: value for key, value in expected_actor.items() if key != "command_start"}
                expected_actor["class_name"] = "MLPModel"
            if source_actor != expected_actor:
                raise ValueError("warm-start actor contract differs")
            if residual_warm_start:
                config["actor"]["freeze_residual_normalization"] = True
        identity = {
            "contract_sha256": sha256(contract).hexdigest(),
            "ppo": config, "backend": gs.backend.name, "torch_device_type": device.type,
            "versions": {name: version(name) for name in ("genesis-world", "rsl-rl-lib", "torch", "tensordict")},
        }
        if cue_residual:
            if warm_start is None:
                base_sha = resume_state["identity"]["cue_residual_source_sha256"]
            elif residual_warm_start:
                base_sha = state["identity"]["cue_residual_source_sha256"]
            else:
                base_sha = file_sha256(warm_start)
            identity["cue_residual_source_sha256"] = base_sha
        if varied:
            identity["start_curriculum_update_boundaries"] = boundaries
            identity["pose_bank_seed"] = seed
            if initial_start_stage:
                identity["initial_start_stage"] = initial_start_stage
        if pushed:
            identity["push_seed"] = seed

        class StandingRunner(OnPolicyRunner):
            def save(self, path, infos=None):
                path = Path(path)
                state = self.alg.save()
                kind, keys, position, has_gauss, cached = np.random.get_state()
                state.update(
                    iter=self.current_learning_iteration, infos=infos, identity=identity,
                    rng={"torch": torch.get_rng_state(), "python": random.getstate(),
                         "numpy": (kind, keys.tolist(), position, has_gauss, cached),
                         "cuda": torch.cuda.get_rng_state(device) if use_cuda else None},
                )
                if resume_action_std_scale is not None:
                    state["resume_action_std_scale"] = resume_action_std_scale
                if env.nominal_start_rng is not None:
                    state["rng"]["nominal_start"] = env.nominal_start_rng.get_state()
                if env.push_rng is not None:
                    state["rng"]["push"] = env.push_rng.get_state()
                save_state(path, state)
                self.logger.save_model(str(path), self.current_learning_iteration)

            def resume_from(self, state):
                saved_identity = state["identity"]
                if varied and "pose_bank_seed" not in saved_identity:
                    saved_identity = {**saved_identity, "pose_bank_seed": seed}
                hashes = _resume_contract_hashes(env.contract, add_settling_reward=add_settling_reward)
                if all(saved_identity != {**identity, "contract_sha256": digest} for digest in hashes):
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
                if env.nominal_start_rng is not None:
                    env.nominal_start_rng.set_state(rng["nominal_start"])
                if env.push_rng is not None:
                    env.push_rng.set_state(rng["push"])

        runner = StandingRunner(env, deepcopy(config), str(output), str(device))
        if resume_state is not None:
            runner.resume_from(resume_state)
        if resume_action_std_scale is not None:
            _rescale_action_std(runner.alg.actor.distribution, resume_action_std_scale)
        if warm_start is not None:
            actor = runner.alg.actor
            weights = dict(state["actor_state_dict"])
            if cue_residual and not residual_warm_start:
                actor.base.load_state_dict({key: value for key, value in weights.items()
                                            if not key.startswith("distribution.")}, strict=True)
                if warm_start_action_std_scale is not None:
                    actor.distribution.load_state_dict({"std_param": weights["distribution.std_param"]}, strict=True)
            elif command_columns is not None:
                # The standing policy never trained on nonzero commands.
                weights["mlp.0.weight"] = weights["mlp.0.weight"].clone()
                weights["mlp.0.weight"][:, command_columns] = 0
                if env_cfg.step_and_stop:
                    # The observation count is inherited, so seed the new forward channel's scale.
                    forward_column = command_columns.start + 1
                    for key, value in (("obs_normalizer._std", COMMAND_INITIAL_STD),
                                       ("obs_normalizer._var", COMMAND_INITIAL_STD**2)):
                        weights[key] = weights[key].clone()
                        weights[key][..., forward_column] = value
            if not cue_residual or residual_warm_start:
                if warm_start_action_std_scale is None:
                    # Keep the current run's initialized exploration distribution by default.
                    weights.update({key: value for key, value in actor.state_dict().items()
                                    if key.startswith("distribution.")})
                actor.load_state_dict(weights, strict=True)
            if warm_start_action_std_scale is not None:
                _rescale_action_std(actor.distribution, warm_start_action_std_scale)
        metadata = {
            **identity, "environment": asdict(env.cfg), "seed": seed,
            "requested_backend": backend, "device": str(device),
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if use_cuda else None,
            "code": _git_state(), "resume_from": str(Path(resume).resolve()) if resume is not None else None,
            "warm_start_from": str(warm_start.resolve()) if warm_start is not None else None,
            "start_iteration": runner.current_learning_iteration, "iterations": iterations,
            "planned_env_steps": iterations * steps * env.num_envs,
        }
        if validate_every is not None:
            metadata["validation_interval"] = validate_every
        if add_settling_reward:
            metadata["added_settling_reward_on_resume"] = True
        if resume_action_std_scale is not None:
            metadata["resume_action_std_scale"] = resume_action_std_scale
        if warm_start_action_std_scale is not None:
            metadata["warm_start_action_std_scale"] = warm_start_action_std_scale
        if residual_warm_start:
            metadata["warm_start_sha256"] = file_sha256(warm_start)
        if profile is not None:
            metadata["profile"] = profile
        output.mkdir(parents=True, exist_ok=False)
        (output / "contract.json").write_bytes(contract)
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if validate_every is None and not varied and not pushed and not commanded:
            runner.learn(num_learning_iterations=iterations)
            return output / f"model_{runner.current_learning_iteration}.pt"

        remaining = iterations
        passed = False
        if varied:
            start_stage = max(initial_start_stage,
                              sum(runner.current_learning_iteration >= boundary for boundary in boundaries))
            env.start_stage = start_stage
        if resume_state is not None and (commanded or env.push_rng is not None or varied and start_stage):
            env.reset_all()
        while remaining:
            start = runner.current_learning_iteration
            end = start + remaining
            if varied and env.start_stage < len(boundaries):
                end = min(end, boundaries[env.start_stage])
            validation_due = validate_every is not None and (
                not varied or env.start_stage == len(START_STAGES) - 1
            )
            if validation_due:
                end = min(end, start + validate_every)
            count = end - start
            runner.learn(num_learning_iterations=count)
            runner.logger.writer.close()
            checkpoint = output / f"model_{runner.current_learning_iteration}.pt"
            remaining -= count
            passed = validation_due and _validate(checkpoint, backend, env_cfg.episode_seconds, perturbed=varied)
            if passed or not remaining:
                break
            # RSL-RL records the last completed index. Continue with the next index.
            runner.current_learning_iteration += 1
            if varied:
                env.start_stage = max(initial_start_stage, sum(end >= boundary for boundary in boundaries))
        (output / "outcome.json").write_text(json.dumps({
            "validation_gate_passed": passed, "final_checkpoint": checkpoint.name,
            **({"validation_success_fraction_required": STAGE_SUCCESS_FRACTION}
               if validate_every is not None else {}),
            "completed_env_steps": (iterations - remaining) * steps * env.num_envs,
            **({"pushes_applied": env.pushes_applied} if env.push_rng is not None else {}),
        }, indent=2) + "\n", encoding="utf-8")
        return checkpoint
    finally:
        gs.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--envs", type=int, default=64)
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--seed", type=int, help="Defaults to 0 for a fresh run or the recorded seed for P1b resume")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--schedule", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--directional-action-scale", action="store_true")
    parser.add_argument("--rig", choices=(AMP_RIG, "humanoid_v0"),
                        help="Fresh runs default to MimicKit AMP. Continuations use the checkpoint rig.")
    parser.add_argument("--p1b", action="store_true", help="Enable the perturbed-start standing curriculum")
    locomotion_mode = parser.add_mutually_exclusive_group()
    locomotion_mode.add_argument("--p2", action="store_true", help="Train start, low forward speed and stop commands")
    locomotion_mode.add_argument("--p2-step", action="store_true", help="Train one supported step and stop on a brief cue")
    locomotion_mode.add_argument("--p2-two-step", action="store_true",
                                 help="Train two alternating supported steps and stop on a longer cue")
    parser.add_argument("--cue-residual", action="store_true",
                        help="For P2 step-and-stop, learn a cue correction from a standing or residual warm start")
    parser.add_argument("--p3", action="store_true", help="Add random mid-episode pushes during training")
    parser.add_argument("--push-time", type=float, nargs=2, metavar=("EARLIEST", "LATEST"))
    parser.add_argument("--push-strength", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Horizontal impulse per unit mass in m/s")
    parser.add_argument("--push-free-fraction", type=float, help="Probability of a training episode without a push")
    parser.add_argument("--push-heading", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Heading in degrees from reset forward toward the actor's left. 180 is backward.")
    parser.add_argument("--observation-noise", action=argparse.BooleanOptionalAction,
                        help="Enable or disable sensor noise, enabled by default for P1b")
    parser.add_argument("--domain-randomization", action=argparse.BooleanOptionalAction,
                        help="Enable or disable dynamics randomization, enabled by default for P1b")
    parser.add_argument("--nominal-start-fraction", type=float, default=0.0,
                        help="Probability of a nominal pose and zero velocities at a P1b training reset")
    parser.add_argument("--initial-start-stage", type=int, choices=range(len(START_STAGES)),
                        help="P1b reset stage to begin at for a fresh run. Resume uses the recorded stage.")
    parser.add_argument("--horizontal-speed-penalty", type=float, default=0.0,
                        help="Additional per-step reward penalty per m/s of horizontal pelvis speed")
    parser.add_argument("--settling-reward-weight", type=float, default=0.0,
                        help="Reward slow horizontal pelvis motion when upright and supported by the feet")
    parser.add_argument("--sustained-settling", action="store_true",
                        help="Ramp half the settling bonus over a full second of quiet, supported stance")
    parser.add_argument("--add-settling-reward", action="store_true",
                        help="Add this reward term while restoring PPO state from a checkpoint")
    parser.add_argument("--resume-action-std-scale", type=float,
                        help="Scale the restored Gaussian standard deviation once before resuming PPO")
    parser.add_argument("--warm-start-action-std-scale", type=float,
                        help="Initialize exploration from a fraction of the source policy's standard deviation")
    parser.add_argument("--validate-every", type=int, help="Check the 1,000-episode standing gate every N updates")
    parser.add_argument("--profile", type=Path, help="Record the batch-size selection and profile results in run.json")
    checkpoint_source = parser.add_mutually_exclusive_group()
    checkpoint_source.add_argument("--resume", type=Path)
    checkpoint_source.add_argument("--warm-start", type=Path)
    args = parser.parse_args()
    step_and_stop = args.p2_step or args.p2_two_step
    if step_and_stop and args.p1b:
        parser.error("step-and-stop and --p1b cannot be combined until the paired validation gate is met")
    push_options = {key: value for key, value in {
        "time_s": tuple(args.push_time) if args.push_time is not None else None,
        "impulse_per_mass_mps": tuple(args.push_strength) if args.push_strength is not None else None,
        "push_free_fraction": args.push_free_fraction,
        "heading_deg": tuple(args.push_heading) if args.push_heading is not None else None,
    }.items() if value is not None}
    if push_options and not args.p3:
        parser.error("push options require --p3")
    if args.episode_seconds is not None:
        episode_seconds = args.episode_seconds
    elif args.p1b or args.p3:
        episode_seconds = 20.0
    else:
        episode_seconds = 6.5 if args.p2_two_step else 5.3 if args.p2_step else 10.0
    source = args.resume or args.warm_start
    rig = args.rig or (AMP_RIG if source is None else "humanoid_v0")
    if source is not None:
        contract_path = source.with_name("contract.json")
        # Resume can also validate a standalone checkpoint against the rebuilt contract.
        if contract_path.is_file() or args.warm_start is not None:
            rig = json.loads(contract_path.read_bytes())["actor"]
            if args.rig is not None and args.rig != rig:
                parser.error("--rig must match the checkpoint rig")
    env_cfg = StandingConfig(num_envs=args.envs, episode_seconds=episode_seconds, rig=rig,
                             directional_action_scale=args.directional_action_scale, perturbed_starts=args.p1b,
                             observation_noise=args.p1b if args.observation_noise is None else args.observation_noise,
                             domain_randomization=args.p1b if args.domain_randomization is None else args.domain_randomization,
                             push_schedule=PushSchedule(**push_options) if args.p3 else None,
                             forward_commands=args.p2 or step_and_stop, step_and_stop=step_and_stop,
                             two_step=args.p2_two_step,
                             nominal_start_fraction=args.nominal_start_fraction,
                             horizontal_speed_penalty=args.horizontal_speed_penalty,
                             settling_reward_weight=args.settling_reward_weight, sustained_settling=args.sustained_settling)
    checkpoint = train(args.output, env_cfg=env_cfg,
                       backend=args.backend, seed=args.seed, iterations=args.iterations,
                       steps=args.steps, learning_rate=args.learning_rate, schedule=args.schedule, resume=args.resume,
                       validate_every=args.validate_every, warm_start=args.warm_start,
                       initial_start_stage=args.initial_start_stage, add_settling_reward=args.add_settling_reward,
                       resume_action_std_scale=args.resume_action_std_scale,
                       warm_start_action_std_scale=args.warm_start_action_std_scale,
                       cue_residual=args.cue_residual,
                       profile=json.loads(args.profile.read_text(encoding="utf-8")) if args.profile else None)
    print(f"Saved {checkpoint}")


if __name__ == "__main__":
    main()
