"""Screen a causal touchdown gate on AMP training kicks and quiet starts."""

import argparse
from functools import partial
import json
from math import ceil
from pathlib import Path

import numpy as np

from physical_actors.checkpoints import load_checkpoint
from physical_actors.eval.handoff import SUPPORT_BW
from physical_actors.eval.handoff_actions import panel_identity
from physical_actors.eval.handoff_post_step import inputs
from physical_actors.eval.standing import standing_session, standing_trial
from physical_actors.tasks.fall import CONTACT_THRESHOLD_N
from physical_actors.tasks.recovery import EPISODE_SECONDS
from physical_actors.tasks.step_stop import CLEARANCE_M, CLEAR_S, TRAVEL_M
from physical_actors.train.recovery_imitation import rollout
from physical_actors.train.recovery_residual import training_kicks
from physical_actors.train.recovery_settling import snapshot
from physical_actors.train.standing import _git_state


QUIET_SEEDS = range(711_000, 711_064)
QUIET_SECONDS = 10.0


class TouchdownGate:
    def __init__(self, initial_positions, physics_dt):
        self.clear_ticks = ceil(CLEAR_S / physics_dt)
        self.previous_positions = initial_positions.copy()
        self.origin = initial_positions.copy()
        self.swinging = np.zeros(initial_positions.shape[:-1], dtype=bool)
        self.clear_run = np.zeros_like(self.swinging, dtype=int)
        self.supported_swing = np.zeros_like(self.swinging)

    def sample(self, positions, clearance, loads_bw, contact):
        """Return first touchdowns predicted to transfer load using samples so far."""
        liftoff = ~contact & ~self.swinging
        self.origin[liftoff] = self.previous_positions[liftoff]
        supported_clear = ~contact & (clearance > CLEARANCE_M) & (loads_bw[:, ::-1] >= SUPPORT_BW)
        self.clear_run = np.where(supported_clear, self.clear_run + 1, 0)
        self.supported_swing |= self.clear_run >= self.clear_ticks
        travel = np.linalg.norm(positions - self.origin, axis=-1)
        landed = contact & self.supported_swing & (travel >= TRAVEL_M)
        self.supported_swing &= ~contact
        self.swinging = ~contact
        self.previous_positions = positions.copy()
        return landed


def quiet_reset(env, rows, trials):
    env.scene.reset()
    env.reset_all(yaw=env.neutral.new_tensor([yaw for _, yaw in trials]))
    forces = env.neutral.new_zeros((env.num_envs, env.n_links, 3))
    return forces, forces[..., 2] > env.cfg.contact_threshold_n


def screen(env, actor, rows, trials, seconds, **options):
    feet = [env.links.names[i] for i in env.feet]
    dt, decimation = env.cfg.physics_dt, env.cfg.decimation
    failures = []
    events = [{} for _ in trials]
    reference = []

    def observe_control(step, frames, forces, contact, failed):
        failures.append(failed.cpu().numpy().copy())

    def observe_trace(motion, loads, speeds):
        positions, clearance, loads_bw, _, _ = motion
        contact = loads[:, :, env.feet] > CONTACT_THRESHOLD_N
        nonfoot = np.maximum.accumulate((loads[:, :, env.nonfeet] > CONTACT_THRESHOLD_N).any(axis=-1), axis=0)
        eligible = ~(np.stack(failures) | nonfoot[:len(failures) * decimation:decimation])
        reference.append(eligible)
        gate = TouchdownGate(positions[0], dt)
        for tick in range(1, len(positions)):
            boundary = (tick + decimation - 1) // decimation
            if boundary >= len(eligible):
                break
            landed = gate.sample(positions[tick], clearance[tick], loads_bw[tick], contact[tick])
            for row, foot in zip(*np.nonzero(landed & eligible[boundary, :, None]), strict=True):
                events[row][tick, feet[foot]] = dict(foot=feet[foot], touchdown_s=tick * dt,
                                                     enabled_s=boundary * env.dt,
                                                     touchdown_load_bw=float(loads_bw[tick, row, foot]))

    scores, _ = rollout(env, actor, rows, trials, seconds=seconds, observe_control=observe_control,
                        observe_trace=observe_trace, **options)
    eligible, = reference
    for i, (predicted, score) in enumerate(zip(events, scores, strict=True)):
        confirmed = {}
        for event in score["load_bearing_steps"]:
            tick = round(event["touchdown_s"] / dt)
            boundary = (tick + decimation - 1) // decimation
            if boundary < len(eligible) and eligible[boundary, i]:
                confirmed[tick, event["foot"]] = event
        score["gate_events"] = [event | {"confirmed_load": key in confirmed} for key, event in predicted.items()]
        score["missed_touchdowns"] = [event for key, event in confirmed.items() if key not in predicted]
    return scores


def assess(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    bank, bank_info = snapshot(args.bank)
    rows = training_kicks(bank)
    parent = load_checkpoint(args.parent)
    if (parent.contract["task"]["rig"] != "mimickit_amp" or "wide_leg_targets" in parent.contract
            or parent.state["identity"]["ppo"]["actor"]["class_name"] != "MLPModel"):
        raise ValueError("use the narrow-target AMP standing MLP")
    session = partial(standing_session, checkpoint=parent, ankle_feedback=False, backend="cpu",
                      scenario="nominal", batch_dofs_info=True)
    kicks = [(bank["seed"], 0.)] * len(rows)
    with session(kicks, episode_seconds=EPISODE_SECONDS) as (env, actor, _, versions, _):
        if any(bank[key] != value for key, value in panel_identity(env, versions, "cpu").items()):
            raise ValueError("training bank does not match the replay setup")
        scores = screen(env, actor, rows, kicks, EPISODE_SECONDS)
        physics_dt, control_dt = env.cfg.physics_dt, env.dt
    kick_cases = [score | {key: row[key] for key in ("id", "kick_world_delta_v_mps", "passive_steps")}
                  for row, score in zip(rows, scores, strict=True)]
    print(f"Gate enabled on {sum(bool(row['gate_events']) for row in kick_cases)}/{len(kick_cases)} kicks", flush=True)
    quiet = [standing_trial(seed) for seed in QUIET_SEEDS]
    with session(quiet, episode_seconds=QUIET_SECONDS) as (env, actor, _, _, _):
        scores = screen(env, actor, [], quiet, QUIET_SECONDS, initialize=quiet_reset)
    quiet_cases = [score | dict(seed=seed, yaw_rad=yaw) for (seed, yaw), score in zip(quiet, scores, strict=True)]
    print(f"Gate enabled on {sum(bool(row['gate_events']) for row in quiet_cases)}/{len(quiet_cases)} quiet starts")
    report = dict(split="train", backend="cpu", bank=bank_info, parent=inputs(args.parent), versions=versions,
                  code=_git_state(), physics_dt_s=physics_dt, control_dt_s=control_dt,
                  gate=dict(clearance_m=CLEARANCE_M, clearance_s=CLEAR_S, opposite_load_bw=SUPPORT_BW,
                            travel_m=TRAVEL_M),
                  kick_seconds=EPISODE_SECONDS, quiet_seconds=QUIET_SECONDS, kicks=kick_cases, quiet=quiet_cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "parent", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    assess(parser.parse_args())


if __name__ == "__main__":
    main()
