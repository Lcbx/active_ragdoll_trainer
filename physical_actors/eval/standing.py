"""Evaluate a standing checkpoint or baseline on paired standing scenarios."""

import argparse
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil, cos, pi, sin
from pathlib import Path
from random import Random
from statistics import mean

from physical_actors.tasks.standing import DOMAIN_RANGES, START_STAGES, StandingConfig


SPLIT_STARTS = {"val": 1_000_000, "test": 2_000_000}
SPLIT_SIZE = 1_000
METRICS = ("tilt_deg", "height_error_m", "saturated_fraction", "joint_limit_fraction", "foot_slip_m")
ANKLE_GAINS = {"kp": 3.0, "kd": 0.15}
KICK_TIME_S = 2.0
KICK_IMPULSE_PER_MASS = 0.3
RECOVERY_WINDOW_S = 1.0
RECOVERY_TILT_DEG = 5.0
RECOVERY_SPEED_MPS = 0.1


def scenarios(split, count):
    """Fixed yaw starts, stable when the requested episode count changes."""
    if not 1 <= count <= SPLIT_SIZE:
        raise ValueError(f"episodes must be between 1 and {SPLIT_SIZE}")
    return [(seed, Random(seed).uniform(-pi, pi)) for seed in range(SPLIT_STARTS[split], SPLIT_STARTS[split] + count)]


def check_contract(current, recorded, *, scenario_override=False):
    """Allow evaluation batch changes and explicit standing scenario overrides."""
    def comparable(contract):
        contract = json.loads(json.dumps(contract))
        for field in ("num_envs", "episode_seconds"):
            del contract["task"][field]
        if scenario_override:
            if contract.get("contract_version") not in (1, 2):
                raise ValueError("unsupported standing checkpoint contract version")
            for field in ("perturbed_starts", "observation_noise", "domain_randomization"):
                contract["task"].pop(field, None)
            for field in ("contract_version", "reset_perturbations", "noise", "domain_randomization"):
                contract.pop(field, None)
            contract["obs_critic_extra"] = [
                term for term in contract["obs_critic_extra"] if term[0] not in DOMAIN_RANGES
            ]
        return contract

    if comparable(current) != comparable(recorded):
        raise ValueError("environment differs from the checkpoint's rig or standing contract")


def _ankle_feedback(env):
    names = [joint["name"] for joint in env.contract["joints"]]
    pitch = [names.index(f"foot_{side}_x") for side in ("l", "r")]
    roll = [names.index(f"foot_{side}_y") for side in ("l", "r")]
    slices = {}
    start = 0
    for name, size, _, _, scale in env.contract["obs_actor"]:
        slices[name] = (slice(start, start + size), scale)
        start += size
    angular_slice, angular_scale = slices["root_angular_velocity"]
    gravity_slice, gravity_scale = slices["gravity_direction"]
    # Only the four ankle hinges receive corrective joint-position offsets.
    actions = env.previous_action.new_zeros(env.previous_action.shape)
    pitch_scale = env.action_scale[pitch]
    roll_scale = env.action_scale[roll]

    def policy(obs, *, stochastic_output=False):
        angular = obs["actor"][:, angular_slice] / angular_scale
        gravity = obs["actor"][:, gravity_slice] / gravity_scale
        # Root-frame gravity is approximately (+roll, -pitch, -1) near upright.
        pitch_offset = -ANKLE_GAINS["kp"] * gravity[:, 1] + ANKLE_GAINS["kd"] * angular[:, 0]
        roll_offset = ANKLE_GAINS["kp"] * gravity[:, 0] + ANKLE_GAINS["kd"] * angular[:, 1]
        actions[:, pitch] = pitch_offset[:, None] / pitch_scale
        actions[:, roll] = roll_offset[:, None] / roll_scale
        return actions

    return policy


def _rollout(env, policy, trials, *, kick=False):
    import torch

    with torch.inference_mode():
        obs = env.get_observations()
        active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        steps = torch.zeros_like(active, dtype=torch.long)
        measured = torch.zeros_like(steps)
        # 0 active, 1 timeout (survived), 2 fell, 3 simulator fault, 4 invalid policy action.
        outcome = torch.zeros_like(steps)
        sums = torch.zeros((env.num_envs, len(METRICS)), device=env.device)
        zero = torch.zeros_like(env.previous_action)
        max_drift = torch.zeros_like(active, dtype=torch.float)
        settled = torch.ones_like(active)
        if kick:
            kick_step = ceil(KICK_TIME_S / env.dt)
            recovery_start = env.max_episode_length - ceil(RECOVERY_WINDOW_S / env.dt)
            # Each link receives its share of the impulse at its center of mass.
            from genesis.constants import link_ref_frame

            angles = [yaw + Random(seed + SPLIT_SIZE).uniform(-pi, pi) for seed, yaw in trials]
            direction = zero.new_tensor([(cos(angle), sin(angle), 0.) for angle in angles])
            link_forces = (direction[:, None] * env.robot.get_links_mass().reshape(-1, env.n_links, 1)
                           * (KICK_IMPULSE_PER_MASS / env.cfg.physics_dt))
        for step_index in range(env.max_episode_length):
            actions = zero if policy is None else policy(obs, stochastic_output=False)
            if kick and step_index == kick_step:
                ids = active.nonzero(as_tuple=True)[0]
                if ids.numel():
                    for link in env.robot.links:
                        link.apply_external_force(link_forces[ids, link.idx_local], envs_idx=ids,
                                                  ref=link_ref_frame.link_COM)
            obs, _, done, extras = env.step(torch.where(active[:, None], actions, zero), collect_metrics=True)
            sample = extras["standing_metrics"]
            fault = sample["simulation_fault"]
            invalid = sample["invalid_action"]
            valid = active & ~fault & ~invalid
            values = torch.stack([sample[key] for key in METRICS], dim=1)
            sums += torch.where(valid[:, None], values, 0)
            measured += valid
            steps += active
            drift = torch.where(valid, sample["pelvis_xy_m"].norm(dim=1), 0)
            max_drift = torch.maximum(max_drift, drift)
            if kick and step_index >= recovery_start:
                settled &= (valid & (sample["tilt_deg"] < RECOVERY_TILT_DEG)
                            & (sample["pelvis_horizontal_speed_mps"] < RECOVERY_SPEED_MPS))
            end = torch.where(fault, 3, torch.where(invalid, 4, torch.where(extras["time_outs"], 1, 2)))
            outcome = torch.where(active & done, end, outcome)
            active &= ~done
            if not active.any():
                break
        if active.any():
            raise RuntimeError("standing episode did not terminate at its time limit")

        # Slip is integrated distance. Other metrics are means over measured control steps.
        sums[:, :-1] /= measured.clamp_min(1)[:, None]
        names = ("active", "survived", "fell", "simulation_fault", "invalid_action")
        return [
            {"seed": seed, "start_yaw_rad": yaw, "outcome": names[end],
             "duration_seconds": step * env.dt, "measured_steps": count, "max_pelvis_drift_m": drift,
             **({"recovered": end == 1 and stable, "kick_heading_rad": heading} if kick else {}),
             **dict(zip(METRICS, values if count else [None] * len(METRICS)))}
            for (seed, yaw), end, step, count, values, drift, stable, heading in zip(
                trials, outcome.tolist(), steps.tolist(), measured.tolist(), sums.tolist(), max_drift.tolist(),
                settled.tolist(), angles if kick else [None] * len(trials),
            )
        ]


def evaluate(*, checkpoint=None, ankle_feedback=False, split="val", episodes=64, episode_seconds=None,
             backend="cpu", scenario="recorded"):
    if checkpoint is not None and ankle_feedback:
        raise ValueError("select either a checkpoint or ankle feedback")
    if scenario not in ("recorded", "nominal", "varied", "kick"):
        raise ValueError(f"unknown standing scenario: {scenario}")
    import genesis as gs
    from rsl_rl.models import MLPModel
    import torch

    from physical_actors.envs.standing import StandingEnv

    trials = scenarios(split, episodes)
    versions = {name: version(name) for name in ("genesis-world", "rsl-rl-lib", "torch", "tensordict")}
    cfg = StandingConfig()
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        contract_bytes = (checkpoint.parent / "contract.json").read_bytes()
        identity = state["identity"]
        if sha256(contract_bytes).hexdigest() != identity["contract_sha256"]:
            raise ValueError("checkpoint and contract.json do not match")
        if any(identity["versions"][name] != versions[name] for name in ("genesis-world", "rsl-rl-lib")):
            raise ValueError("checkpoint Genesis or RSL-RL version differs from evaluation")
        recorded = json.loads(contract_bytes)
        cfg = StandingConfig(**recorded["task"])
        model_cfg = dict(identity["ppo"]["actor"])
        groups = identity["ppo"]["obs_groups"]
        if (groups["actor"] != ["actor"] or model_cfg.pop("class_name") != "MLPModel"
                or model_cfg["distribution_cfg"]["class_name"] != "GaussianDistribution"
                or model_cfg.get("network_cfg") is not None):
            raise ValueError("expected the nominal standing MLP with proprioceptive actor observations")
    if scenario != "recorded":
        varied = scenario == "varied"
        cfg = replace(cfg, perturbed_starts=varied, observation_noise=varied, domain_randomization=varied)
    if episode_seconds is None:
        episode_seconds = 20.0 if cfg.perturbed_starts or scenario == "kick" else 10.0
    if scenario == "kick" and episode_seconds <= KICK_TIME_S + RECOVERY_WINDOW_S:
        raise ValueError("kick evaluation must include time for the disturbance and recovery window")
    cfg = replace(cfg, num_envs=episodes, episode_seconds=episode_seconds)
    gs.init(backend={"cpu": gs.cpu, "gpu": gs.gpu}[backend], seed=trials[0][0], logging_level="warning")
    try:
        if backend == "gpu" and gs.backend == gs.cpu:
            raise RuntimeError("GPU requested but Genesis resolved to CPU")
        env = StandingEnv(cfg, initial_yaw=[yaw for _, yaw in trials], start_stage=len(START_STAGES) - 1,
                          trial_seeds=[seed for seed, _ in trials], trial_count=SPLIT_SIZE)
        policy = None
        policy_name = "zero_action"
        if checkpoint is not None:
            check_contract(env.contract, recorded, scenario_override=scenario != "recorded")
            policy = MLPModel(env.get_observations(), groups, "actor", env.num_actions, **model_cfg)
            policy.load_state_dict(state["actor_state_dict"], strict=True)
            policy = policy.to(env.device).eval()
            policy_name = str(checkpoint.resolve())
        elif ankle_feedback:
            policy = _ankle_feedback(env)
            policy_name = "ankle_feedback"
        if cfg.perturbed_starts or cfg.domain_randomization:
            start_pose = env.robot.get_qpos().tolist()
            start_velocity = env.robot.get_dofs_velocity().tolist()
            domain_values = env.domain.tolist() if cfg.domain_randomization else [None] * episodes
        records = _rollout(env, policy, trials, kick=scenario == "kick")
        if cfg.perturbed_starts or cfg.domain_randomization:
            for row, pose, velocity, domain in zip(records, start_pose, start_velocity, domain_values):
                row.update(initial_qpos=pose, initial_dof_velocity=velocity)
                if domain is not None:
                    row["domain"] = dict(zip(DOMAIN_RANGES, domain))
        counts = {end: sum(row["outcome"] == end for row in records)
                  for end in ("survived", "fell", "simulation_fault", "invalid_action")}
        observed = [row for row in records if row["measured_steps"]]
        fall_times = [row["duration_seconds"] for row in records if row["outcome"] == "fell"]
        return {
            "split": split, "policy": policy_name, "scenario": scenario,
            "trial_sampling": "per_trial_v2" if cfg.perturbed_starts or cfg.domain_randomization else "fixed_yaw",
            "ankle_feedback_gains": ANKLE_GAINS if ankle_feedback else None,
            "checkpoint_iteration": None if checkpoint is None else state["iter"],
            "requested_backend": backend, "backend": gs.backend.name, "device": str(env.device),
            "versions": versions, "rig_sha256": env.contract["mjcf_sha256"],
            "task": env.contract["task"], "control_dt_seconds": env.dt,
            "start_stage": env.start_stage if cfg.perturbed_starts else None,
            "actual_time_limit_seconds": env.max_episode_length * env.dt,
            "counts": counts, "survival_fraction": counts["survived"] / episodes,
            "mean_time_to_fall_seconds": mean(fall_times) if fall_times else None,
            "episode_means": {key: mean(row[key] for row in observed) if observed else None
                              for key in (*METRICS, "max_pelvis_drift_m")},
            **({"kick_time_seconds": ceil(KICK_TIME_S / env.dt) * env.dt,
                "kick_impulse_per_mass_mps": KICK_IMPULSE_PER_MASS,
                "recovery_window_seconds": RECOVERY_WINDOW_S,
                "recovery_tilt_limit_deg": RECOVERY_TILT_DEG,
                "recovery_speed_limit_mps": RECOVERY_SPEED_MPS,
                "recovery_fraction": sum(row["recovered"] for row in records) / episodes}
               if scenario == "kick" else {}),
            "episodes": records,
        }
    finally:
        gs.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--checkpoint", type=Path, help="Defaults to zero action")
    policy.add_argument("--ankle-feedback", action="store_true", help="Use root tilt and rate to correct the ankle targets")
    parser.add_argument("--split", choices=SPLIT_STARTS, default="val")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--scenario", choices=("recorded", "nominal", "varied", "kick"), default="recorded")
    parser.add_argument("--output", type=Path, help="Write the full report to a new JSON file")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"output already exists: {args.output}")
    report = evaluate(checkpoint=args.checkpoint, ankle_feedback=args.ankle_feedback, split=args.split, episodes=args.episodes,
                      episode_seconds=args.episode_seconds, backend=args.backend, scenario=args.scenario)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        report = {key: value for key, value in report.items() if key != "episodes"}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
