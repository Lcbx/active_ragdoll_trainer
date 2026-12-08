"""Single-actor playback adapters for the task evaluators."""

from itertools import product
from math import ceil, cos, isfinite, sin
from pathlib import Path
from random import Random

from physical_actors.eval import fall, get_up, locomotion, push_grid, step_stop
from physical_actors.eval.outcomes import OUTCOME_NAMES
from physical_actors.eval.standing import SPLIT_STARTS, rollout_steps, standing_session, standing_trial
from physical_actors.refs.fallen import POSTURES
from physical_actors.tasks.fall import PASSIVE_STEPS, PILOT_SECONDS, PILOT_SPLITS, SETTLED_WINDOW_S, headings
from physical_actors.tasks.standing import START_STAGES
from physical_actors.tasks.step_stop import command_contract


TASK_OPTIONS = {
    "standing": ("start_stage",),
    "push": ("direction", "strength", "push_time", "start_stage"),
    "locomotion": ("speed",),
    "step-stop": ("start_stage", "pose_only", "steps"),
    "fall": ("reference", "pilot_split", "frame", "direction", "strength", "passive_steps",
             "controller", "leg_gain", "index"),
    "handoff": ("controller", "leg_gain", "index"),
    "get-up": ("bank", "clip_resets", "controller", "index"),
}
SCENARIOS = {
    "push": ("quiet", "off-balance"),
    "locomotion": ("forward", "zero-command"),
    "step-stop": ("cue", "zero-cue"),
    "fall": ("walking",),
    "handoff": ("recorded",),
    "get-up": (*POSTURES, "upright", "clip", "settled"),
}


def add_options(parser):
    group = parser.add_argument_group("task-specific replay options")
    group.add_argument("--split", choices=SPLIT_STARTS, help="Seed range or held-out get-up bank split")
    group.add_argument("--start-stage", type=int, choices=range(len(START_STAGES)))
    group.add_argument("--direction", help="Push or fall direction (use 'none' for a push-free control)")
    group.add_argument("--strength", type=float, help="Push or fall horizontal velocity change in m/s")
    group.add_argument("--push-time", type=float, help="Push time in seconds (default: 0.10 off-balance, 4 quiet)")
    group.add_argument("--speed", type=float, help="Locomotion command in m/s (default: 0.3)")
    group.add_argument("--steps", type=int, choices=(1, 2), help="Number of steps requested by the cue")
    group.add_argument("--pose-only", action="store_true", default=None, help="Zero initial root velocity for cue trials")
    group.add_argument("--reference", type=Path, help="Screened Walking NPZ (report poses are used by default)")
    group.add_argument("--pilot-split", choices=(*PILOT_SPLITS, *[s for s in fall.EVALUATION_SPLITS if s not in PILOT_SPLITS]))
    group.add_argument("--frame", type=int, help="Walking frame number")
    group.add_argument("--passive-steps", type=int, help="Physics steps before fall handoff")
    group.add_argument("--leg-gain", type=float, help="Fall leg gain scale (default: 0.5 without a report)")
    group.add_argument("--bank", type=Path, help="Settled get-up reset bank directory")
    group.add_argument("--clip-resets", type=Path, help="Screened get-up clip resets.npz")
    group.add_argument("--controller", choices=("policy", "passive", "neutral-pd", "soft-legs", "lateral-soft-legs"))
    group.add_argument("--index", type=int, help="Zero-based case or pose index (default: 0)")


def validate_options(args, report):
    allowed = TASK_OPTIONS.get(args.task, ())
    names = set().union(*TASK_OPTIONS.values())
    unexpected = sorted(name for name in names - set(allowed) if getattr(args, name) is not None)
    if unexpected:
        raise ValueError(f"--{unexpected[0].replace('_', '-')} does not apply to {args.task}")
    if args.task == "standing":
        return
    if args.ankle_feedback:
        raise ValueError("--ankle-feedback is available for standing replay")
    if args.scenario is not None and args.scenario not in SCENARIOS[args.task]:
        raise ValueError(f"{args.task} scenarios: {', '.join(SCENARIOS[args.task])}")
    if args.episode_seconds is not None and (not isfinite(args.episode_seconds) or args.episode_seconds <= 0):
        raise ValueError("--episode-seconds must be positive and finite")
    if args.index is not None and args.index < 0:
        raise ValueError("--index must be nonnegative")
    if report is not None and args.task not in ("fall", "handoff", "get-up"):
        raise ValueError("use scenario options for push, locomotion and step-stop playback")
    if args.task in ("fall", "handoff", "get-up") and args.seed is not None:
        raise ValueError("select a fall or get-up case with --index")
    if args.task == "fall" and args.split is not None:
        raise ValueError("select a fall panel with --pilot-split")


def report_task(report):
    if "cases" in report and "post_handoff_seconds" in report and "checkpoints" in report:
        return "handoff"
    if "cases" in report and "post_handoff_seconds" in report:
        return "fall"
    if "trials" in report and "bank" in report:
        return "get-up"
    if "scenario" in report and "episodes" in report:
        return "standing"
    raise ValueError("expected a standing, fall or get-up evaluation report")


class TrialPlayer:
    """Run one single-environment trial at a time and rewind to its reset."""

    def __init__(self, env, start, describe, index, *, dt=None, trial_count=None):
        self.env = env
        self.start = start
        self.describe = describe
        self.dt = env.dt if dt is None else dt
        self.trial_count = trial_count
        self.trial_id = index
        self.rollout = None
        self.restart()

    def restart(self):
        if self.rollout is not None:
            self.rollout.close()
        self.steps = 0
        self.playing = False
        self.result = None
        self.rollout = self.start(self.trial_id)

    def new_trial(self):
        limit = (1 << 32) if self.trial_count is None else self.trial_count
        self.trial_id = (self.trial_id + 1) % limit
        self.restart()

    def toggle_play(self):
        if self.result is None:
            self.playing = not self.playing

    def single_step(self):
        self.playing = False
        self.advance()

    def advance(self):
        import torch

        if self.result is not None:
            return
        with torch.no_grad():
            try:
                next(self.rollout)
            except StopIteration as finished:
                self.result = finished.value
                self.playing = False
        self.steps += 1

    def status(self):
        state = "playing" if self.playing else "paused"
        if self.result is not None:
            state = self.result["outcome"].replace("_", " ")
        trial = self.describe(self.trial_id, self.steps)
        return f"{trial} | {self.steps * self.dt:.2f} s | {state}"


def _case_index(args, cases):
    index = 0 if args.index is None else args.index
    if index >= len(cases):
        raise ValueError(f"case index {index} is outside the {len(cases)} available cases")
    return index


def _fall_cases(args, frames, report):
    if report is not None:
        if any(value is not None for value in (args.frame, args.direction, args.strength,
                                                args.passive_steps, args.pilot_split, args.episode_seconds)):
            raise ValueError("--report supplies fall conditions and duration")
        return report["cases"], report["post_handoff_seconds"]
    panel = {**PILOT_SPLITS, **fall.EVALUATION_SPLITS}
    frames, offset, strengths = panel[args.pilot_split] if args.pilot_split else (frames, 0, (0.8, 1.4))
    directions = headings(offset) if args.pilot_split else fall.DIRECTIONS
    if args.frame is not None:
        if args.frame not in frames:
            raise ValueError("frame is unavailable in the selected Walking panel")
        frames = (args.frame,)
    if args.direction is not None:
        if args.direction not in directions:
            raise ValueError(f"fall directions: {', '.join(directions)}")
        directions = {args.direction: directions[args.direction]}
    if args.strength is not None:
        if not isfinite(args.strength) or args.strength <= 0:
            raise ValueError("fall strength must be positive and finite")
        strengths = (args.strength,)
    intervals = PASSIVE_STEPS if args.passive_steps is None else (args.passive_steps,)
    if min(intervals) < 1:
        raise ValueError("passive step count must be positive")
    cases = [dict(frame=frame, kick_direction=direction, kick_delta_v_mps=strength, passive_steps=delay,
                  kick_world_delta_v_mps=[v * strength for v in directions[direction]])
             for delay, frame, direction, strength in product(intervals, frames, directions, strengths)]
    return cases, args.episode_seconds or PILOT_SECONDS


def _fall_leg_gain(controller, scale, report):
    if scale is None and report is not None and controller in ("soft-legs", "lateral-soft-legs"):
        if controller == "soft-legs" and "soft_leg_gain" in report:
            scale = report["soft_leg_gain"]
    if scale is None and report is not None and controller in ("soft-legs", "lateral-soft-legs"):
        gains = report.get("leg_gain_ablation", {})
        if controller == "soft-legs":
            recorded = set(gains.get("gain_scales", {}).values())
        else:
            lateral = gains.get("lateral_trigger", {}).get("active_gain_scale")
            recorded = set() if lateral is None else {lateral}
        if len(recorded) != 1:
            choices = ", ".join(map(str, sorted(recorded)))
            hint = f" (recorded scales: {choices})" if choices else ""
            raise ValueError(f"--leg-gain is required when the report has no unique scale for {controller}{hint}")
        scale = next(iter(recorded))
    scale = 0.5 if scale is None else scale
    fall._validate_leg_gain_scales((scale,))
    return scale


def play_fall(args, report, viewer_options, play_window):
    from physical_actors.checkpoints import load_checkpoint
    from physical_actors.envs.fall import screened_poses
    from physical_actors.refs.walking import load_walking_reset_bank
    from physical_actors.tasks.fall import validate_neutral_residual_rad
    from physical_actors.eval.handoff_actions import prefix
    from functools import partial

    handoff = getattr(args, "task", "fall") == "handoff"
    if handoff and report is None:
        raise ValueError("handoff playback requires a report")

    reference = args.reference
    if reference is None and report is None:
        raise ValueError("fall replay requires --reference")
    controller = args.controller or ("policy" if args.checkpoint or report is not None else "neutral-pd")
    scale = _fall_leg_gain(controller, args.leg_gain, report)
    controller_label = controller
    if controller in ("soft-legs", "lateral-soft-legs"):
        controller_label = f"{controller} (leg gain {scale})"
    checkpoint = args.checkpoint
    if checkpoint is None and report is not None:
        checkpoint = Path(report["checkpoints"]["policy"]["path"] if handoff else report["checkpoint"])
    if controller == "policy" and checkpoint is None:
        raise ValueError("policy fall replay requires --checkpoint")
    checkpoint = load_checkpoint(checkpoint) if checkpoint else None
    residual = None if checkpoint is None else checkpoint.contract.get("fall_protection", {}).get("neutral_residual_rad")
    validate_neutral_residual_rad(residual)
    bank = load_walking_reset_bank(reference) if reference is not None else None
    cases, duration = _fall_cases(args, bank.frames if bank is not None else (), report)
    index = _case_index(args, cases)
    if not isfinite(duration) or duration < SETTLED_WINDOW_S:
        raise ValueError("fall playback requires a full post-handoff settling window")
    modes = {"passive": "passive", "policy": "policy", "neutral-pd": "neutral_pd",
             "soft-legs": f"neutral_pd_leg_gain_{scale}", "lateral-soft-legs": fall.LATERAL_LEG_MODE}
    per_leg = (scale,) if controller == "soft-legs" else ()
    lateral = scale if controller == "lateral-soft-legs" else None
    with standing_session([(0, 0.0)], checkpoint=checkpoint, ankle_feedback=False, episode_seconds=duration,
                          backend=args.backend, scenario="nominal", viewer_options=viewer_options,
                          allow_fall_policy=True, batch_dofs_info=bool(per_leg) or lateral is not None) as session:
        env, policy, name, *_ = session
        if env.contract["solver_substeps"] != 1 or env.cfg.forward_commands:
            raise ValueError("fall replay requires a standing policy and one solver substep per sample")
        dt = env.cfg.physics_dt
        if report is not None and (report["rig_sha256"] != env.contract["mjcf_sha256"] or report["physics_dt_s"] != dt):
            raise ValueError("fall report rig or physics interval differs from the active scene")
        steps = round(duration / dt) if report is not None else ceil(duration / dt)
        if bank is None:
            poses = env.neutral.new_tensor([case["reset_qpos"] for case in cases])
            if (poses.shape != (len(cases), env.reset_qpos.numel()) or not poses.isfinite().all()
                    or not ((poses[:, 3:7].norm(dim=1) - 1).abs() <= 1e-5).all()
                    or ((poses[:, 7:] < env.low - 1e-6) | (poses[:, 7:] > env.high + 1e-6)).any()):
                raise ValueError("fall report contains invalid reset poses")
        else:
            eligible, bank_poses = screened_poses(bank, env)
            if any(case["frame"] not in eligible for case in cases):
                raise ValueError("selected Walking panel contains frames outside the reset screen")
            poses = bank_poses[[eligible.index(case["frame"]) for case in cases]]
            if report is not None and not poses.equal(poses.new_tensor([case["reset_qpos"] for case in cases])):
                raise ValueError("Walking bank reset poses differ from the fall report")

        def start(case_index):
            case = cases[case_index]
            pose = poses[case_index:case_index + 1]
            kick = poses.new_tensor([case["kick_world_delta_v_mps"]])
            if kick.shape != (1, 3) or not kick.isfinite().all() or case["passive_steps"] < 1:
                raise ValueError("fall report contains an invalid kick or passive interval")
            fall.reset_fall(env, pose, kick, 1)
            prepare = None
            if handoff and "target_offsets_rad" in case:
                prepare = partial(prefix, cases=[case], modes=1, settle_steps=report["settle_steps"],
                                  ramp_steps=report["ramp_steps"])
            return fall.fall_steps(env, policy, pose, kick, case["passive_steps"], steps,
                                   neutral_residual_rad=residual, leg_gain_scales=per_leg,
                                   lateral_leg_gain=lateral, controller=modes[controller], prepare_passive=prepare)

        def describe(case_index, step):
            case = cases[case_index]
            phase = "passive" if step <= case["passive_steps"] else controller
            if handoff:
                return f"case {case_index}, {case['family']} | {phase}"
            return f"case {case_index}, frame {case['frame']} | {case['kick_direction']} {case['kick_delta_v_mps']:g} m/s | {phase}"

        player = TrialPlayer(env, start, describe, index, dt=dt, trial_count=len(cases))
        play_window(player, "handoff/recorded" if handoff else "fall/walking", name if controller == "policy" else controller_label,
                    "report" if report else "trial")


def play_get_up(args, report, viewer_options, play_window):
    from physical_actors.refs.get_up import load_resets

    bank = args.bank or (Path(report["bank"]) if report is not None else None)
    if bank is None:
        raise ValueError("get-up replay requires --bank")
    checkpoint = args.checkpoint
    if checkpoint is None and report is not None and "checkpoint" in report:
        checkpoint = Path(report["checkpoint"])
    scenario = args.scenario or ("clip" if args.clip_resets else "settled")
    if (scenario == "clip") != (args.clip_resets is not None):
        raise ValueError("clip replay requires --clip-resets with the clip scenario")
    if report is not None and (args.split is not None or scenario in ("clip", "upright")):
        raise ValueError("get-up reports supply held-out settled starts and their split")
    if args.episode_seconds is not None:
        raise ValueError("get-up uses the checkpoint's episode duration")
    controller = args.controller or ("policy" if checkpoint and scenario != "upright" else "neutral-pd")
    if controller not in ("policy", "passive", "neutral-pd") or (controller == "policy" and checkpoint is None):
        raise ValueError("get-up supports passive, neutral-pd or policy with --checkpoint")
    split = report["split"] if report is not None else args.split or "val"
    manifest_sha256 = None if report is None else report.get("bank_manifest_sha256")
    if report is not None and not manifest_sha256:
        raise ValueError("get-up report is missing its reset bank manifest hash")
    with get_up.get_up_session(bank, split=split, backend=args.backend, seed=907, num_envs=1,
                               checkpoint=checkpoint, viewer_options=viewer_options,
                               expected_manifest_sha256=manifest_sha256) as (env, policy, *_):
        if report is not None and report["rig_sha256"] != env.contract["mjcf_sha256"]:
            raise ValueError("get-up report rig differs from the active scene")
        clip = env.neutral.new_tensor(load_resets(args.clip_resets, env.contract)) if args.clip_resets else None
        if clip is not None:
            rows = range(len(clip))
        elif scenario == "upright":
            rows = (0,)
        else:
            candidates = report["trials"] if report is not None else [
                {"row": row, "posture": POSTURES[posture]} for row, posture in enumerate(env.postures)
            ]
            rows = [trial["row"] for trial in candidates if scenario == "settled" or trial["posture"] == scenario]
        index = _case_index(args, rows)

        def reset(case_index):
            row = rows[case_index]
            if not 0 <= row < (len(env.poses) if clip is None else len(clip)):
                raise ValueError("get-up report row is outside the reset bank")
            if clip is None:
                env.reset_trials([row], upright=scenario == "upright")
            else:
                env.reset_replay(clip[row:row + 1])
            return replay()

        def replay():
            results = yield from get_up.get_up_steps(env, policy if controller == "policy" else None,
                                                     passive=controller == "passive")
            return results[0]

        def describe(case_index, _):
            row = rows[case_index]
            posture = POSTURES[env.postures[row]] if scenario == "settled" else scenario
            return f"case {case_index}, row {row} | {posture}"

        player = TrialPlayer(env, reset, describe, index, trial_count=len(rows))
        label = checkpoint if controller == "policy" else controller
        play_window(player, f"get-up/{scenario}", label, "report" if report else split)


def play_command_task(args, viewer_options, play_window):
    import torch

    task = args.task
    if not args.checkpoint:
        raise ValueError(f"{task} replay requires --checkpoint")
    scenario = args.scenario or SCENARIOS[task][0]
    seed = SPLIT_STARTS[args.split or "val"] if args.seed is None else args.seed
    if not 0 <= seed < 1 << 32:
        raise ValueError("seed must be in [0, 2**32)")
    stage = args.start_stage
    duration = args.episode_seconds or (20.0 if task == "push" else locomotion.EPISODE_S)
    if task == "push":
        off_balance = scenario == "off-balance"
        if off_balance and stage is None:
            stage = push_grid.MILD_STAGE
        direction = args.direction or "forward"
        strength = (0.3 if direction != "none" else 0.0) if args.strength is None else args.strength
        matches = [angle for name, value, angle in push_grid.conditions() if name == direction and value == strength]
        if not matches:
            raise ValueError("choose a push-grid direction and strength, or --direction none")
        offset = matches[0]
        timing = args.push_time if args.push_time is not None else push_grid.TIMINGS[0 if off_balance else 1]
        if not isfinite(timing) or timing <= 0:
            raise ValueError("push time must be positive and finite")
    elif task == "locomotion":
        speed = 0.3 if args.speed is None else args.speed
        if not isfinite(speed) or speed < 0:
            raise ValueError("locomotion speed must be nonnegative and finite")
        if scenario == "zero-command":
            speed = 0.0
    elif args.pose_only and stage is None:
        raise ValueError("--pose-only requires --start-stage")

    trial = standing_trial(seed)
    env_scenario = "varied-clean" if stage is not None else "nominal"
    with standing_session([trial], checkpoint=args.checkpoint, ankle_feedback=False, episode_seconds=duration,
                          backend=args.backend, scenario=env_scenario, viewer_options=viewer_options,
                          start_stage=stage) as (env, policy, name, *_):
        if task == "step-stop" and not env.cfg.forward_commands:
            raise ValueError(f"{task} replay requires a checkpoint with command observations")

        def start(trial_seed):
            trial = standing_trial(trial_seed)
            _, yaw = trial
            env.restart_trial(*trial)
            if task == "push":
                return standing_result(rollout_steps(env, policy, [trial], live=True, kick=True, track_support=True,
                                                     kick_time_seconds=timing, kick_conditions=[(yaw + offset, strength)]))
            if task == "locomotion":
                locomotion.set_forward_command(env, speed)
                return standing_result(rollout_steps(env, policy, [trial], live=True, track_support=True))
            steps = args.steps or (2 if env.cfg.two_step else 1)
            schedule = command_contract(env.dt, env.max_episode_length, steps=steps)
            onset = Random(f"step-stop:{trial_seed}").randint(*schedule["start_steps"])
            if args.pose_only:
                env.robot.set_dofs_velocity(env.neutral.new_zeros((1, len(env.root_dofs))), env.root_dofs)
                env.observations = env._observations(env.neutral.new_zeros((1, env.n_links, 3)),
                                                     torch.zeros((1, env.n_links), dtype=torch.bool, device=env.device))
            return cue_result(step_stop.cue_steps_replay(
                env, policy, torch.tensor([onset], device=env.device), schedule["move_duration_steps"][0],
                schedule["after_cue_steps"], env.neutral.new_tensor([[-sin(yaw), cos(yaw)]]),
                requested=torch.tensor([scenario == "cue"], device=env.device), steps=steps, live=True,
            ))

        def describe(trial_seed, _):
            label = f"{direction} {strength:g} m/s at {timing:g} s" if task == "push" else scenario
            if task == "locomotion" and not env.cfg.forward_commands:
                label += " | standing baseline (no command)"
            return f"seed {trial_seed} | {label}"

        play_window(TrialPlayer(env, start, describe, seed), f"{task}/{scenario}", name, "trial")


def standing_result(replay):
    rows = yield from replay
    result = rows[0]
    if result.get("supported_recovery"):
        result["outcome"] = "supported_recovery"
    return result


def cue_result(replay):
    result, _ = yield from replay
    outcome = OUTCOME_NAMES[result["outcome"][0]]
    if result["success"][0]:
        outcome = "step_and_stop"
    elif result["quiet_control"][0]:
        outcome = "quiet_control"
    return {"outcome": outcome}
