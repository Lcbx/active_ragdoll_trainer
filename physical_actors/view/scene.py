"""Play one physical actor in the live Genesis task scene."""

import argparse
from collections import deque
import json
from math import cos, degrees, isfinite, sin
from pathlib import Path
from time import perf_counter, sleep

from physical_actors.eval.standing import (
    KICK_SCENARIOS, STANDING_SCENARIOS,
    SPLIT_STARTS, _sampled_policy, kick_heading, kick_window,
    rollout_steps, standing_session, standing_trial,
)
from physical_actors.view import scenarios

SEED_LIMIT = 2**32
STANDING_VIEW_SCENARIOS = (*STANDING_SCENARIOS, "training")


class ScenePlayer:
    """Control a single live standing rollout at control-step boundaries."""

    def __init__(self, env, policy, seed, *, scenario, sample_seed=None, std_scale=1.0, yaw=None,
                 observation_noise_trial=None):
        self.env = env
        self.policy = policy
        self.sample_seed = sample_seed
        self.std_scale = std_scale
        self.observation_noise_trial = observation_noise_trial
        self.kick = scenario in KICK_SCENARIOS
        self.kick_step = kick_window(env)[0] if self.kick else None
        self.arrow = None
        self._start(standing_trial(seed) if yaw is None else (seed, yaw))

    def _start(self, trial):
        self.seed, self.yaw = trial
        self.steps = 0
        self.playing = False
        self.result = None
        policy = self.policy
        if self.sample_seed is not None:
            policy = _sampled_policy(policy, self.env.device, self.sample_seed, self.std_scale)
        self.rollout = rollout_steps(self.env, policy, [trial], kick=self.kick, live=True)

    def restart(self, trial=None):
        self.rollout.close()
        if self.arrow is not None:
            self.env.scene.clear_debug_object(self.arrow)
            self.arrow = None
        if trial is None:
            trial = self.seed, self.yaw
        else:
            self.observation_noise_trial = None
        self.env.restart_trial(*trial, observation_noise_trial=self.observation_noise_trial)
        self._start(trial)

    @property
    def trial_id(self):
        return self.seed

    @property
    def dt(self):
        return self.env.dt

    def new_trial(self):
        self.restart(standing_trial((self.seed + 1) % SEED_LIMIT))

    def toggle_play(self):
        if self.result is None:
            self.playing = not self.playing

    def advance(self):
        import torch

        if self.result is not None:
            return
        at_kick = self.steps == self.kick_step
        if at_kick and self.env.scene.viewer is not None:
            origin = self.env.robot.get_links_pos([self.env.root])[0, 0].tolist()
            heading = kick_heading(self.seed, self.yaw)
            self.arrow = self.env.scene.draw_debug_arrow(
                origin, (0.65 * cos(heading), 0.65 * sin(heading), 0), radius=0.025, color=(1., 0.3, 0.1, 1.),
            )
        # Viewer refreshes and trial resets also use tensors produced by this step.
        with torch.no_grad():
            try:
                next(self.rollout)
            except StopIteration as finished:
                self.result = finished.value[0]
                self.playing = False
        self.steps += 1

    def single_step(self):
        self.playing = False
        self.advance()

    def status(self):
        state = "playing" if self.playing else "paused"
        if self.result is not None:
            state = self.result["outcome"].replace("_", " ")
            if self.kick and self.result["outcome"] == "survived":
                state += ", recovered" if self.result["recovered"] else ", unsettled"
        status = f"seed {self.seed} | {self.steps * self.env.dt:.2f} s | {state}"
        if self.kick:
            kick_time = self.kick_step * self.env.dt
            if self.steps > self.kick_step:
                heading = degrees(kick_heading(self.seed, self.yaw)) % 360
                status += f" | kick {heading:.0f}° at {kick_time:.2f} s"
            elif self.result is None:
                status += f" | kick due at {kick_time:.2f} s"
            else:
                status += " | ended before kick"
        return status


def _play_window(player, scenario, policy_name, backend, source):
    from genesis.vis.keybindings import Key, Keybind
    from genesis.vis.viewer_plugins.base import ViewerPlugin

    viewer = player.env.scene.viewer
    if viewer is None or not viewer.is_alive():
        raise RuntimeError("Genesis could not open a window for the live scene")
    caption = ViewerPlugin()
    viewer.add_plugin(caption)
    commands = deque()
    viewer.register_keybinds(
        Keybind("play_pause", Key.SPACE, callback=commands.append, args=(player.toggle_play,)),
        Keybind("control_step", Key.PERIOD, callback=commands.append, args=(player.single_step,)),
        Keybind("restart_trial", Key.R, callback=commands.append, args=(player.restart,)),
        Keybind("next_trial", Key.N, callback=commands.append, args=(player.new_trial,)),
    )
    actor = player.env.contract["actor"]
    policy_label = Path(policy_name).name
    controls = "Space play/pause | . step | R restart | N next trial"
    print(controls + " | drag to orbit | scroll to zoom", flush=True)
    identity = f"{actor} | {scenario} | {policy_label} | {backend}"
    launch_trial = player.trial_id
    deadline = perf_counter()
    previous_title = None
    while viewer.is_alive():
        while commands:
            commands.popleft()()
        now = perf_counter()
        if player.playing and now >= deadline:
            player.advance()
            deadline = max(now, deadline + player.dt)
        elif not player.playing:
            deadline = now
        trial_source = source if player.trial_id == launch_trial else "trial"
        title = f"Live {trial_source} | {player.status()} | {identity}"
        if title != previous_title:
            caption.viewer.set_caption(title)
            previous_title = title
        if player.result is not None and player.result["outcome"] in ("simulation_fault", "simulator_fault"):
            # Keep the last drawn state if a solver frame has nonfinite transforms.
            caption.viewer.refresh()
        else:
            viewer.update()
        sleep(0.002 if player.playing else 0.01)


def _launch_inputs(args, report=None):
    checkpoint, ankle = args.checkpoint, args.ankle_feedback
    scenario, duration, seed = args.scenario, args.episode_seconds, args.seed
    yaw = sample_seed = start_stage = observation_noise_trial = None
    std_scale = 1.0
    source = "trial"
    if args.report is not None:
        if report is None:
            report = json.loads(args.report.read_text(encoding="utf-8"))
        rows = report["episodes"]
        selected = next(((index, row) for index, row in enumerate(rows)
                         if seed is None or row["seed"] == seed), None)
        if selected is None:
            raise ValueError("the report does not contain the selected trial seed")
        index, row = selected
        observation_noise_trial = rows[0]["seed"], index
        seed, yaw = row["seed"], row["start_yaw_rad"]
        scenario = report["scenario"]
        duration = report["task"]["episode_seconds"]
        start_stage = report.get("start_stage")
        policy = report["policy"]
        ankle = checkpoint is None and policy == "ankle_feedback"
        if checkpoint is None and policy not in ("zero_action", "ankle_feedback"):
            checkpoint = Path(policy)
        sample_seed = report.get("action_sample_seed")
        std_scale = report.get("action_std_scale", 1.0)
        source = f"from {report['split']} report (1 env)"
    else:
        seed = SPLIT_STARTS[getattr(args, "split", None) or "val"] if seed is None else seed
        scenario = scenario or "nominal"
        start_stage = getattr(args, "start_stage", None)
    if not 0 <= seed < SEED_LIMIT:
        raise ValueError("seed must be in [0, 2**32)")
    if yaw is not None and not isfinite(yaw):
        raise ValueError("report yaw must be finite")
    if scenario not in STANDING_VIEW_SCENARIOS:
        raise ValueError(f"unknown standing scenario: {scenario}")
    if duration is not None and (not isfinite(duration) or duration <= 0):
        raise ValueError("episode seconds must be finite and positive")
    trial = standing_trial(seed) if yaw is None else (seed, yaw)
    return trial, checkpoint, ankle, scenario, duration, sample_seed, std_scale, source, start_stage, observation_noise_trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("standing", *scenarios.SCENARIOS), help="Defaults to standing, or inferred from a report")
    parser.add_argument("--scenario", help="Standing includes " + ", ".join(STANDING_VIEW_SCENARIOS)
                        + ". " + ". ".join(f"{task} includes {', '.join(names)}"
                                          for task, names in scenarios.SCENARIOS.items()))
    controller = parser.add_mutually_exclusive_group()
    controller.add_argument("--checkpoint", type=Path)
    controller.add_argument("--ankle-feedback", action="store_true")
    parser.add_argument("--report", type=Path, help="Open a trial from a standing, fall or get-up evaluation JSON")
    parser.add_argument("--seed", type=int, help="Trial seed. Defaults to the first report row or 1000000")
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    scenarios.add_options(parser)
    args = parser.parse_args()
    if args.report and args.ankle_feedback:
        parser.error("--report cannot be combined with --ankle-feedback")
    try:
        report = json.loads(args.report.read_text(encoding="utf-8")) if args.report else None
        report_task = scenarios.report_task(report) if report is not None else None
        if args.task is not None and report_task is not None and args.task != report_task:
            raise ValueError(f"the report contains {report_task} trials")
        args.task = args.task or report_task or "standing"
        scenarios.validate_options(args, report)
        inputs = None
        if args.task == "standing":
            if report is not None and any(value is not None for value in (args.scenario, args.episode_seconds,
                                                                          args.split, args.start_stage)):
                raise ValueError("--report supplies the scenario, start stage, split and episode duration")
            inputs = _launch_inputs(args, report)
            checkpoint = inputs[1]
            if args.scenario == "training" and checkpoint is None:
                raise ValueError("the training scenario requires --checkpoint")
            if checkpoint is not None and not checkpoint.is_file():
                raise ValueError(f"checkpoint is unavailable at {checkpoint}; use --checkpoint to open a local copy")
        _play(args, report, inputs)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


def _play(args, report, inputs):
    import genesis as gs

    viewer_options = gs.options.ViewerOptions(
        res=(1000, 720), run_in_thread=False, camera_pos=(2.7, -3.2, 1.9), camera_lookat=(0., 0., 0.82),
        enable_help_text=False, enable_default_keybinds=False, update_on_setters=False, realtime_factor=None,
    )

    def play_window(player, scenario, policy, source):
        _play_window(player, scenario, policy, gs.backend.name, source)

    if args.task in ("fall", "handoff"):
        scenarios.play_fall(args, report, viewer_options, play_window)
        return
    if args.task == "get-up":
        scenarios.play_get_up(args, report, viewer_options, play_window)
        return
    if args.task != "standing":
        scenarios.play_command_task(args, viewer_options, play_window)
        return
    (trial, checkpoint, ankle, scenario, duration, sample_seed, std_scale,
     source, start_stage, observation_noise_trial) = inputs
    training = scenario == "training"
    with standing_session([trial], checkpoint=checkpoint, ankle_feedback=ankle, episode_seconds=duration,
                          backend=args.backend, scenario="recorded" if training else scenario, viewer_options=viewer_options,
                          start_stage=start_stage, observation_noise_trial=observation_noise_trial,
                          training_settings=training) as session:
        env, policy, policy_name, _, _ = session
        player = ScenePlayer(env, policy, trial[0], scenario=scenario, sample_seed=sample_seed,
                             std_scale=std_scale, yaw=trial[1], observation_noise_trial=observation_noise_trial)
        play_window(player, f"standing/{scenario}", policy_name, source)


if __name__ == "__main__":
    main()
