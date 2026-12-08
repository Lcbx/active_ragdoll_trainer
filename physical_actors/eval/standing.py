"""Evaluate a standing checkpoint or baseline on paired standing scenarios."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from importlib.metadata import version
import json
from math import ceil, cos, pi, sin
from pathlib import Path
from random import Random
from statistics import mean

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.checkpoints import Checkpoint, load_checkpoint
from physical_actors.envs.disturbance import apply_link_forces
from physical_actors.eval.outcomes import FELL, OUTCOME_NAMES, SURVIVED, finish_replay, outcome_codes
from physical_actors.tasks.recovery import ACTOR_OBSERVATION_GROUPS
from physical_actors.tasks.standing import (
    DOMAIN_RANGES, LEGACY_SETTLING_RAMP, RECOVERY_SPEED_MPS, RECOVERY_TILT_DEG, RECOVERY_WINDOW_S,
    START_STAGES, PushSchedule, StandingConfig,
)


SPLIT_STARTS = {"val": 1_000_000, "test": 2_000_000}
SPLIT_SIZE = 1_000
METRICS = ("tilt_deg", "height_error_m", "saturated_fraction", "joint_limit_fraction", "foot_slip_m")
TRACE_COLUMNS = (
    "pelvis_horizontal_speed_mps", "pelvis_displacement_m", "tilt_deg", "pelvis_height_m", "head_height_m",
    "left_foot_contact", "right_foot_contact", "nonfoot_contact_count", "saturated_fraction",
    "joint_limit_fraction", "action_clipped_fraction", "training_quiet", "failed_tilt", "failed_height",
    "failed_contact",
)
FOOT_POSITION_COLUMNS = ("left_foot_x_m", "left_foot_y_m", "right_foot_x_m", "right_foot_y_m")
ANKLE_GAINS = {"kp": 3.0, "kd": 0.15}
KICK_TIME_S = 2.0
KICK_IMPULSE_PER_MASS = 0.3
STANDING_SCENARIOS = ("recorded", "nominal", "varied", "varied-clean", "kick", "varied-kick")
KICK_SCENARIOS = ("kick", "varied-kick")


def scenarios(split, count):
    """Fixed yaw starts, stable when the requested episode count changes."""
    if not 1 <= count <= SPLIT_SIZE:
        raise ValueError(f"episodes must be between 1 and {SPLIT_SIZE}")
    return [standing_trial(seed) for seed in range(SPLIT_STARTS[split], SPLIT_STARTS[split] + count)]


def standing_trial(seed):
    return seed, Random(seed).uniform(-pi, pi)


def kick_heading(seed, yaw):
    return yaw + Random(seed + SPLIT_SIZE).uniform(-pi, pi)


def kick_window(env, time_seconds=None):
    kick_step = ceil((KICK_TIME_S if time_seconds is None else time_seconds) / env.dt)
    recovery_steps = ceil(RECOVERY_WINDOW_S / env.dt)
    if env.max_episode_length - recovery_steps < kick_step:
        raise ValueError("kick evaluation requires a full post-kick recovery window in control steps")
    return kick_step, recovery_steps


def check_contract(current, recorded, *, scenario_override=False):
    """Allow evaluation batch changes and explicit standing scenario overrides."""
    def comparable(contract):
        contract = json.loads(json.dumps(contract))
        if (contract.get("actor") == AMP_RIG
                and contract["action"]["mode"] == "directional_offset_from_neutral"
                and contract["task"].get("directional_action_scale") is False):
            # Early AMP checkpoints recorded the flag even though the rig always used directional scaling.
            contract["task"]["directional_action_scale"] = True
        for field in ("num_envs", "episode_seconds"):
            del contract["task"][field]
        # Evaluation owns its disturbance schedule.
        contract["task"].pop("push_schedule", None)
        if scenario_override:
            if contract.get("contract_version") not in (1, 2):
                raise ValueError("unsupported standing checkpoint contract version")
            for field in ("perturbed_starts", "observation_noise", "domain_randomization", "nominal_start_fraction"):
                contract["task"].pop(field, None)
            for field in ("contract_version", "reset_perturbations", "noise", "domain_randomization"):
                contract.pop(field, None)
            contract["obs_critic_extra"] = [
                term for term in contract["obs_critic_extra"] if term[0] not in DOMAIN_RANGES
            ]
        return contract

    current = comparable(current)
    recorded = comparable(recorded)
    if current.get("locomotion", {}).get("version") == 2 and recorded.get("locomotion", {}).get("version") == 1:
        # Both version 2 tasks change reward and scoring while preserving policy inputs and dynamics.
        recorded["locomotion"]["version"] = 2
    if current != recorded:
        raise ValueError("environment differs from the checkpoint's rig or standing contract")


def _sampled_policy(policy, device, seed, std_scale=1.0):
    import torch

    rng = torch.Generator(device=device).manual_seed(seed)
    sample_with_generator = getattr(policy, "sample_with_generator", None)
    if sample_with_generator is not None:
        return lambda obs: sample_with_generator(obs, rng, std_scale)

    def sample(obs):
        # The supported RSL-RL Gaussian uses the MLP output as its mean.
        policy.distribution.update(policy(obs))
        location, scale = policy.output_distribution_params
        # Draw for the whole batch at every control step, including completed slots.
        noise = torch.randn(location.shape, dtype=location.dtype, device=location.device, generator=rng)
        # Nonfinite scales propagate into the environment's invalid-action check.
        return location + noise * (scale * std_scale)

    return sample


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

    def policy(obs):
        angular = obs["actor"][:, angular_slice] / angular_scale
        gravity = obs["actor"][:, gravity_slice] / gravity_scale
        # Root-frame gravity is approximately (+roll, -pitch, -1) near upright.
        pitch_offset = -ANKLE_GAINS["kp"] * gravity[:, 1] + ANKLE_GAINS["kd"] * angular[:, 0]
        roll_offset = ANKLE_GAINS["kp"] * gravity[:, 0] + ANKLE_GAINS["kd"] * angular[:, 1]
        actions[:, pitch] = pitch_offset[:, None] / pitch_scale
        actions[:, roll] = roll_offset[:, None] / roll_scale
        return actions

    return policy


def rollout_steps(env, policy, trials, *, kick=False, track_settling=False, track_support=False,
                  trace=None, trace_columns=TRACE_COLUMNS, live=False, kick_time_seconds=None,
                  kick_conditions=None, trace_feet=False, trace_include_falls=True):
    """Advance one control interval per iteration and return scored rows on completion."""
    import torch

    if kick:
        kick_step, recovery_steps = kick_window(env, kick_time_seconds)
        recovery_start = env.max_episode_length - recovery_steps
    elif track_support:
        recovery_steps = ceil(RECOVERY_WINDOW_S / env.dt)
        recovery_start = env.max_episode_length - recovery_steps
        if recovery_start < 0:
            raise ValueError("supported recovery requires a full recovery window")

    obs = env.get_observations()
    active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    steps = torch.zeros_like(active, dtype=torch.long)
    measured = torch.zeros_like(steps)
    outcome = torch.zeros_like(steps)
    sums = torch.zeros((env.num_envs, len(METRICS)), device=env.device)
    zero = torch.zeros_like(env.previous_action)
    max_drift = torch.zeros_like(active, dtype=torch.float)
    if trace is not None:
        start_xy = env.robot.get_links_pos([env.root])[:, 0, :2].clone()
    trace_options = {"collect_trace": True} if trace is not None or track_support else {}
    if trace is not None and trace_feet:
        trace_options["collect_foot_positions"] = True
    if track_support:
        supported_window = torch.ones_like(active)
    if live:
        if env.num_envs != 1:
            raise ValueError("live rollout requires one environment")
        trace_options.update(auto_reset=False, update_visualizer=False)
    if kick:
        final_window_peak = zero.new_zeros((env.num_envs, 2))
        # Each link receives its share of the impulse at its center of mass.
        if kick_conditions is None:
            kick_conditions = [(kick_heading(seed, yaw), KICK_IMPULSE_PER_MASS) for seed, yaw in trials]
        if len(kick_conditions) != env.num_envs:
            raise ValueError("kick conditions must match the environment batch size")
        angles, strengths = zip(*kick_conditions, strict=True)
        direction = zero.new_tensor([(cos(angle), sin(angle), 0.) for angle in angles])
        force_per_mass = zero.new_tensor([strength / env.cfg.physics_dt for strength in strengths])
        link_forces = (direction[:, None] * env.robot.get_links_mass().reshape(-1, env.n_links, 1)
                       * force_per_mass[:, None, None])
    if track_settling:
        quiet_streak = torch.zeros_like(steps)
        longest_quiet_streak = torch.zeros_like(steps)
        first_settled = torch.zeros_like(steps)
    for step_index in range(env.max_episode_length):
        actions = zero if policy is None else policy(obs)
        if kick and step_index == kick_step:
            ids = (active & (force_per_mass > 0)).nonzero(as_tuple=True)[0]
            if ids.numel():
                apply_link_forces(env.robot, link_forces[ids], ids)
        obs, _, done, extras = env.step(torch.where(active[:, None], actions, zero), collect_metrics=True,
                                        **trace_options)
        sample = extras["standing_metrics"]
        fault = sample["simulation_fault"]
        invalid = sample["invalid_action"]
        valid = active & ~fault & ~invalid
        end = outcome_codes(fault, invalid, extras["time_outs"])
        if trace is not None:
            trace_sample = {
                **sample, **extras["standing_trace"],
                "pelvis_displacement_m": (sample["pelvis_xy_m"] - start_xy).norm(dim=1),
                "action_clipped_fraction": (actions.abs() > 1).float().mean(dim=1),
            }
            if trace_feet:
                feet_xy = extras["foot_xy"].flatten(1).unbind(dim=1)
                trace_sample.update(zip(FOOT_POSITION_COLUMNS, feet_xy, strict=True))
            frame = torch.stack([trace_sample[key] for key in trace_columns], dim=1)
            trace_valid = valid if trace_include_falls else valid & ~(done & (end == FELL))
            trace[step_index] = torch.where(trace_valid[:, None], frame, torch.nan)
        values = torch.stack([sample[key] for key in METRICS], dim=1)
        sums += torch.where(valid[:, None], values, 0)
        measured += valid
        steps += active
        drift = torch.where(valid, sample["pelvis_xy_m"].norm(dim=1), 0)
        max_drift = torch.maximum(max_drift, drift)
        if kick and step_index >= recovery_start:
            recovery_sample = torch.stack((sample["tilt_deg"], sample["pelvis_horizontal_speed_mps"]), dim=1)
            final_window_peak = torch.maximum(final_window_peak, torch.where(valid[:, None], recovery_sample, 0))
        if track_support and step_index >= recovery_start:
            contacts = extras["standing_trace"]
            supported_window &= (valid & (contacts["left_foot_contact"] | contacts["right_foot_contact"])
                                 & (sample["tilt_deg"] < RECOVERY_TILT_DEG)
                                 & (sample["pelvis_horizontal_speed_mps"] < RECOVERY_SPEED_MPS))
        if track_settling and step_index >= kick_step:
            quiet = (valid & (~done | extras["time_outs"])
                     & (sample["tilt_deg"] < RECOVERY_TILT_DEG)
                     & (sample["pelvis_horizontal_speed_mps"] < RECOVERY_SPEED_MPS))
            quiet_streak = torch.where(active, torch.where(quiet, quiet_streak + 1, 0), quiet_streak)
            longest_quiet_streak = torch.maximum(longest_quiet_streak, quiet_streak)
            first_settled = torch.where((first_settled == 0) & (quiet_streak >= recovery_steps),
                                        step_index + 1 - kick_step, first_settled)
        outcome = torch.where(active & done, end, outcome)
        active &= ~done
        if not active.any():
            break
        yield
    if active.any():
        raise RuntimeError("standing episode did not terminate at its time limit")

    # Slip is integrated distance. Other metrics are means over measured control steps.
    sums[:, :-1] /= measured.clamp_min(1)[:, None]
    recovery = [{} for _ in trials]
    if kick:
        recovery = [
            {"kick_heading_rad": heading,
             "recovered": end == SURVIVED and tilt < RECOVERY_TILT_DEG and speed < RECOVERY_SPEED_MPS,
             "final_window_peak_tilt_deg": tilt if end == SURVIVED else None,
             "final_window_peak_pelvis_horizontal_speed_mps": speed if end == SURVIVED else None}
            for heading, end, (tilt, speed) in zip(angles, outcome.tolist(), final_window_peak.tolist(), strict=True)
        ]
    if track_settling:
        for row, first, longest, final in zip(recovery, first_settled.tolist(), longest_quiet_streak.tolist(),
                                             quiet_streak.tolist(), strict=True):
            row.update(first_settled_seconds_after_kick=first * env.dt if first else None,
                       longest_quiet_streak_seconds=longest * env.dt,
                       final_quiet_streak_seconds=final * env.dt)
    if track_support:
        for row, supported, end in zip(recovery, supported_window.tolist(), outcome.tolist(), strict=True):
            row["supported_recovery"] = supported and end == SURVIVED
    return [
        {"seed": seed, "start_yaw_rad": yaw, "outcome": OUTCOME_NAMES[end],
         "duration_seconds": step * env.dt, "measured_steps": count, "max_pelvis_drift_m": drift,
         **kick_result,
         **dict(zip(METRICS, values if count else [None] * len(METRICS)))}
        for (seed, yaw), end, step, count, values, drift, kick_result in zip(
            trials, outcome.tolist(), steps.tolist(), measured.tolist(), sums.tolist(), max_drift.tolist(),
            recovery,
        )
    ]


def _rollout(env, policy, trials, **options):
    import torch

    with torch.inference_mode():
        return finish_replay(rollout_steps(env, policy, trials, **options))


def standing_actor(env, checkpoint, versions, *, scenario_override, allow_fall_policy=False,
                   paired_target_mapping=False):
    """Load a frozen standing actor against an existing evaluation scene."""
    from rsl_rl.models import MLPModel

    from physical_actors.actors.cue_residual import CUE_RESIDUAL_ACTOR, CueResidualActor, cue_command_start
    from physical_actors.actors.recovery_correction import (
        RECOVERY_CORRECTION_ACTOR, RecoveryCorrectionActor, correction_contract,
    )
    from physical_actors.actors.settling_residual import (
        SETTLING_RESIDUAL_ACTOR, SettlingResidualActor, residual_contract,
    )

    recorded = deepcopy(checkpoint.contract)
    settling = recorded.pop("settling_residual", None)
    correction = recorded.pop("recovery_correction", None)
    identity = checkpoint.state["identity"]
    if any(identity["versions"][name] != versions[name] for name in ("genesis-world", "rsl-rl-lib")):
        raise ValueError("checkpoint Genesis or RSL-RL version differs from evaluation")
    if allow_fall_policy:
        recorded.pop("fall_protection", None)
    if recorded["task"].get("sustained_settling") and not LEGACY_SETTLING_RAMP.keys() & recorded["task"].keys():
        recorded["task"].update(LEGACY_SETTLING_RAMP)
    current = env.contract.copy()
    if paired_target_mapping:
        if "wide_leg_targets" in recorded:
            current["wide_leg_targets"] = env.wide_leg_target_contract()
        else:
            current.pop("wide_leg_targets", None)
    expected_groups = ["actor"]
    for group, key in ACTOR_OBSERVATION_GROUPS.items():
        if key in recorded:
            expected_groups.append(group)
        else:
            current.pop(key, None)
    check_contract(current, recorded, scenario_override=scenario_override)
    model_cfg = dict(identity["ppo"]["actor"])
    groups = identity["ppo"]["obs_groups"]
    actor_type = model_cfg.pop("class_name")
    if (groups["actor"] != expected_groups
            or actor_type not in ("MLPModel", CUE_RESIDUAL_ACTOR, SETTLING_RESIDUAL_ACTOR, RECOVERY_CORRECTION_ACTOR)
            or model_cfg["distribution_cfg"]["class_name"] != "GaussianDistribution"
            or model_cfg.get("network_cfg") is not None):
        raise ValueError("expected the nominal standing MLP with proprioceptive actor observations")
    if actor_type == SETTLING_RESIDUAL_ACTOR:
        if (recorded["actor"] != AMP_RIG or expected_groups != ["actor"] or env.cfg.forward_commands
                or "wide_leg_targets" in recorded or settling != residual_contract(recorded)):
            raise ValueError("settling residual does not match the recorded AMP standing contract")
    elif settling is not None:
        raise ValueError("settling residual contract requires a settling residual actor")
    if actor_type == RECOVERY_CORRECTION_ACTOR:
        if (recorded["actor"] != AMP_RIG or expected_groups != ["actor", *ACTOR_OBSERVATION_GROUPS]
                or env.cfg.forward_commands or "wide_leg_targets" in recorded
                or correction != correction_contract(recorded | {"recovery_correction": correction})):
            raise ValueError("recovery correction does not match the recorded AMP standing contract")
        groups = groups | dict(actor=correction["base_groups"])
    elif correction is not None:
        raise ValueError("recovery correction contract requires a recovery correction actor")
    actor_class = MLPModel
    if actor_type == CUE_RESIDUAL_ACTOR:
        if not env.cfg.step_and_stop or model_cfg.get("command_start") != cue_command_start(recorded):
            raise ValueError("cue-residual actor does not match the recorded step-and-stop observation layout")
        actor_class = CueResidualActor
    policy = actor_class(env.get_observations(), groups, "actor", env.num_actions, **model_cfg)
    if actor_type == SETTLING_RESIDUAL_ACTOR:
        policy = SettlingResidualActor(policy, recorded)
    elif actor_type == RECOVERY_CORRECTION_ACTOR:
        policy = RecoveryCorrectionActor(policy, recorded | {"recovery_correction": correction})
    policy.load_state_dict(checkpoint.state["actor_state_dict"], strict=True)
    return policy.to(env.device).eval()


@contextmanager
def standing_session(trials, *, checkpoint, ankle_feedback, episode_seconds, backend, scenario, viewer_options=None,
                     start_stage=None, observation_noise_trial=None, allow_fall_policy=False,
                     batch_dofs_info=False, training_settings=False, recovery_observations=False,
                     limb_observations=False, rig="humanoid_v0"):
    """Open the same policy and simulator for live playback and batched evaluation."""
    import genesis as gs
    from physical_actors.envs.standing import StandingEnv

    versions = {name: version(name) for name in ("genesis-world", "rsl-rl-lib", "torch", "tensordict")}
    cfg = StandingConfig(rig=rig)
    if checkpoint is not None:
        loaded = checkpoint if isinstance(checkpoint, Checkpoint) else load_checkpoint(checkpoint)
        recovery_observations |= "obs_recovery" in loaded.contract
        limb_observations |= "obs_limbs" in loaded.contract
        task = dict(loaded.contract["task"])
        if task.get("sustained_settling") and not LEGACY_SETTLING_RAMP.keys() & task.keys():
            task.update(LEGACY_SETTLING_RAMP)
        push_schedule = task.pop("push_schedule", None)
        cfg = StandingConfig(**task)
        if training_settings and push_schedule is not None:
            cfg = replace(cfg, push_schedule=PushSchedule(**push_schedule))
    if scenario != "recorded":
        varied = scenario in ("varied", "varied-clean", "varied-kick")
        randomized = scenario == "varied"
        cfg = replace(cfg, perturbed_starts=varied, observation_noise=randomized, domain_randomization=randomized,
                      nominal_start_fraction=0.0)
    if episode_seconds is None:
        if training_settings:
            episode_seconds = cfg.episode_seconds
        else:
            episode_seconds = 20.0 if cfg.perturbed_starts or scenario in KICK_SCENARIOS else 10.0
    if start_stage is None:
        start_stage = len(START_STAGES) - 1
    elif not cfg.perturbed_starts or not 0 <= start_stage < len(START_STAGES):
        raise ValueError("start stage requires a varied-start scenario and a valid stage index")
    cfg = replace(cfg, num_envs=len(trials), episode_seconds=episode_seconds)
    gs.init(backend={"cpu": gs.cpu, "gpu": gs.gpu}[backend], seed=trials[0][0], logging_level="warning")
    try:
        if backend == "gpu" and gs.backend == gs.cpu:
            raise RuntimeError("GPU requested but Genesis resolved to CPU")
        env = StandingEnv(cfg, initial_yaw=[yaw for _, yaw in trials], start_stage=start_stage,
                          trial_seeds=[seed for seed, _ in trials], trial_count=SPLIT_SIZE,
                          viewer_options=viewer_options, observation_noise_trial=observation_noise_trial,
                          batch_dofs_info=batch_dofs_info, recovery_observations=recovery_observations,
                          limb_observations=limb_observations,
                          wide_leg_targets=checkpoint is not None and "wide_leg_targets" in loaded.contract)
        policy = None
        policy_name = "zero_action"
        if checkpoint is not None:
            policy = standing_actor(env, loaded, versions, scenario_override=scenario != "recorded",
                                    allow_fall_policy=allow_fall_policy)
            policy_name = str(loaded.path.resolve())
        elif ankle_feedback:
            policy = _ankle_feedback(env)
            policy_name = "ankle_feedback"
        yield env, policy, policy_name, versions, loaded.state["iter"] if checkpoint is not None else None
    finally:
        gs.destroy()


def evaluate(*, checkpoint=None, ankle_feedback=False, split="val", episodes=64, episode_seconds=None,
             backend="cpu", scenario="recorded", track_settling=False, action_sample_seed=None,
             action_std_scale=1.0, trace_path=None, start_stage=None):
    if checkpoint is not None and ankle_feedback:
        raise ValueError("select either a checkpoint or ankle feedback")
    if scenario not in STANDING_SCENARIOS:
        raise ValueError(f"unknown standing scenario: {scenario}")
    kick = scenario in KICK_SCENARIOS
    if track_settling and not kick:
        raise ValueError("settling diagnostics require the kick scenario")
    if action_sample_seed is not None and (checkpoint is None or split != "val"):
        raise ValueError("sampled actions require a checkpoint and the validation split")
    if action_sample_seed is not None and not 0 <= action_sample_seed < 2**63:
        raise ValueError("action sample seed must be in [0, 2**63)")
    if not 0 < action_std_scale <= 1 or (action_std_scale != 1 and action_sample_seed is None):
        raise ValueError("scaling action standard deviation requires a sample seed and a scale in (0, 1]")
    if trace_path is not None and split != "val":
        raise ValueError("replay traces require the validation split")
    import genesis as gs
    import torch

    trials = scenarios(split, episodes)
    with standing_session(trials, checkpoint=checkpoint, ankle_feedback=ankle_feedback,
                          episode_seconds=episode_seconds, backend=backend, scenario=scenario,
                          start_stage=start_stage) as session:
        env, policy, policy_name, versions, iteration = session
        cfg = env.cfg
        track_support = (scenario != "recorded"
                         and env.max_episode_length >= ceil(RECOVERY_WINDOW_S / env.dt))
        if cfg.perturbed_starts or cfg.domain_randomization:
            start_pose = env.robot.get_qpos().tolist()
            start_velocity = env.robot.get_dofs_velocity().tolist()
            domain_values = env.domain.tolist() if cfg.domain_randomization else [None] * episodes
        trace = None if trace_path is None else torch.full(
            (env.max_episode_length, episodes, len(TRACE_COLUMNS)), torch.nan, device=env.device, dtype=torch.float32,
        )
        if action_sample_seed is not None:
            policy = _sampled_policy(policy, env.device, action_sample_seed, action_std_scale)
        records = _rollout(env, policy, trials, kick=kick, track_settling=track_settling,
                           track_support=track_support, trace=trace)
        if trace is not None:
            import numpy as np

            with Path(trace_path).open("xb") as stream:
                np.savez_compressed(stream, samples=trace.cpu().numpy(), columns=TRACE_COLUMNS,
                                    seeds=[seed for seed, _ in trials], control_dt_seconds=env.dt)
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
            "checkpoint_iteration": iteration,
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
                "recovery_fraction": sum(row["recovered"] for row in records) / episodes}
               if kick else {}),
            **({"supported_recovery_fraction": sum(row["supported_recovery"] for row in records) / episodes,
                "recovery_window_seconds": RECOVERY_WINDOW_S, "recovery_tilt_limit_deg": RECOVERY_TILT_DEG,
                "recovery_speed_limit_mps": RECOVERY_SPEED_MPS}
               if track_support else {}),
            "episodes": records,
            **({"action_sample_seed": action_sample_seed, "action_std_scale": action_std_scale,
                "action_sampling_rng": "dedicated_torch_generator"}
               if action_sample_seed is not None else {}),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--checkpoint", type=Path, help="Defaults to zero action")
    policy.add_argument("--ankle-feedback", action="store_true", help="Use root tilt and rate to correct the ankle targets")
    parser.add_argument("--split", choices=SPLIT_STARTS, default="val")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--scenario", choices=STANDING_SCENARIOS, default="recorded")
    parser.add_argument("--start-stage", type=int, choices=range(len(START_STAGES)),
                        help="Pose difficulty for varied-start evaluation. Defaults to the hardest stage.")
    parser.add_argument("--track-settling", action="store_true", help="Record post-kick settling time and quiet streaks")
    parser.add_argument("--action-sample-seed", type=int, help="Sample actions for a validation-only replay")
    parser.add_argument("--action-std-scale", type=float, default=1.0,
                        help="Multiply the saved Gaussian standard deviation by a factor in (0, 1]")
    parser.add_argument("--trace-output", type=Path, help="Write per-step validation traces to a new NPZ file")
    parser.add_argument("--output", type=Path, help="Write the full report to a new JSON file")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.trace_output is not None and args.trace_output.exists():
        parser.error(f"trace output already exists: {args.trace_output}")
    if args.trace_output is not None and args.output is not None and args.trace_output.resolve() == args.output.resolve():
        parser.error("trace and report outputs must be different paths")
    report = evaluate(checkpoint=args.checkpoint, ankle_feedback=args.ankle_feedback, split=args.split, episodes=args.episodes,
                      episode_seconds=args.episode_seconds, backend=args.backend, scenario=args.scenario,
                      track_settling=args.track_settling, action_sample_seed=args.action_sample_seed,
                      action_std_scale=args.action_std_scale,
                      trace_path=args.trace_output, start_stage=args.start_stage)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        report = {key: value for key, value in report.items() if key != "episodes"}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
