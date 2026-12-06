# Physical actor training: refined design plan

*Nominal standing and a learned single step on cue are demonstrated. Recovery from clean off-balance starts and kicks remains sensitive to the starting state, kick direction and training setup. Reduced leg gains meet the P4a pilot gate on screened Walking starts. The P4b get-up task and standing-hold evaluator are implemented. The humanoid rig remains provisional.*

## 1. Goal and scope

Build a Python module that trains physically simulated actors with GPU-batched Genesis World (`genesis-world`), RSL-RL (`rsl_rl`) and PyTorch. The first actor is a believable active ragdoll. The humanoid should balance when it can, take a recovery step when needed, brace or control its body during an unavoidable fall, and eventually get up. Commanded walking and animation tracking are optional diagnostics or later capabilities. Other actors are added through their own rig and task configuration; a general morphology framework is not a prerequisite for the humanoid.

The starting assets are `dummy_rigged.glb` and `dummy_animations.npz`. Initial inspection and remaining uncertainties are documented in [the humanoid asset notes](physical_actors/actors/humanoid/README.md). A visual rig is not a physical model: collision geometry, joint axes and limits, mass properties and actuators must be authored or derived, then validated.

**Hard rules.** The root is free and every joint is driven by physically applied motors; nothing moves the actor kinematically during a rollout. Autonomous evaluation uses no reference phase, scripted steps, root assistance or advance knowledge of disturbances.

**Out of scope for the first milestone:** sim-to-real transfer, terrain, vision, object interaction, finger control and a generic morphology framework.

## 2. Decisions at a glance

| Topic | Starting decision |
| --- | --- |
| Timing | 120 Hz physics, 60 Hz control (decimation 2), both configurable |
| Actuation | PD joint-position targets with per-joint torque caps, applied by simulated motors |
| Action | N values in \[-1, 1\] (N = actuated DoF, roughly 20 to 28), mapped to offsets from the neutral pose |
| Actor observation | Egocentric proprioception, about 90 dims for N = 26; no world position or world yaw |
| Critic observation | Actor observation plus privileged simulator state (asymmetric actor-critic) |
| Rewards | Bounded exponential task terms, small normalized penalties, per-term logging, penalty only on failure terminations |
| Algorithm | RSL-RL PPO with feed-forward MLP actor and critic |
| Scale | 64 to 256 envs for smoke tests; 2048 to 4096 for training once throughput is profiled |

## 3. Module layout

```
physical_actors/
  actors/humanoid/  rig definition (bodies, joints, limits, gains, torque caps, neutral pose,
                    semantic names), GLB-to-sim asset build, mapping to the visual skeleton
  envs/             scene, step/reset loop, observation, action, reward, termination,
                    disturbance and randomization terms
  tasks/            stand, locomotion, track_clip, recover, fall, getup (term lists, weights,
                    reset distributions, command sampling)
  train/            RSL-RL adapter, train entry point, run directory and contract writer
  eval/             scenario suites, deterministic rollouts, metrics, replay
  view/             live task scenes, evaluation comparisons and recorded-pose playback
  refs/             clip import, retargeting, feasibility checks (optional)
```

- The environment reads semantic names (feet, pelvis, torso, head, hands, illegal-contact bodies) from the actor definition. No hard-coded link or DoF indices.
- A task config selects observation terms, reward terms and weights, terminations, reset distributions, command sampling and disturbances. A new actor supplies a rig definition and a task config.
- Every training run writes a **contract file** next to its checkpoints. It is the single source of truth for ordering, units and scaling:

```
contract_version: 1
actor: humanoid_v0            # plus rig file hash
dt_physics: 0.008333
decimation: 2
joints: [ ...N names in fixed order... ]
action: {mode: offset_from_neutral, clip: 1.0, scale_rad: [...], kp: [...], kd: [...], torque_cap: [...]}
obs_actor: [{name: root_ang_vel, dim: 3, frame: root, scale: 0.25, noise: 0.2}, ...]
obs_critic_extra: [...]
```

## 4. Timing and simulation budget

### 4.1 Definitions and the control loop

- **Physics step:** one `dt` of 1/120 s. **Control step:** `decimation` (2) physics steps, 1/60 s. **Rollout:** `num_steps_per_env` control steps per env (24 to start). **Iteration:** one rollout across all envs plus one PPO update. **Env-step:** one control step of one env; budgets below are counted in env-steps.
- Genesis has its own solver substeps setting. Keep it at the default unless stability demands more, and record it in the run metadata so it is not confused with decimation.

One control step, in order:

1. Policy outputs `a_t` in \[-1, 1\]^N (clipped).
2. Targets: `q_target = clip(q_neutral + s * a_t, limits with margin)`.
3. For each of the 2 physics steps: hold the PD target, step physics, and accumulate contact forces (keep both the maximum and the sum so brief impacts are not lost between control steps).
4. Compute rewards, failure terminations and time-limit truncations; log terms.
5. Reset finished envs independently (state, previous action, air-time counters, push timers, any history buffers).
6. Compute the next observation, after reset for the envs that reset.

### 4.2 Budgets per training phase

With 4096 envs and 24 steps per rollout, one iteration is 98,304 env-steps, about 27 minutes of simulated actor time (1M env-steps is about 4.6 hours). Phases map to the implementation steps in section 11: P0 to P1b belong to step 2, P2 to step 3, P3 to P4b to step 4.

| Phase | Task | Envs | Episode | Iterations | Env-steps |
| --- | --- | --- | --- | --- | --- |
| P0 | Smoke and integration (not evidence of skill) | 64 to 256 | 5 s (300) | 20 to 50 | 0.03 to 0.3 M |
| P1a | Quiet standing, fixed valid start | 4096 | 10 s (600) | 300 to 1,000 | 30 to 100 M |
| P1b | Standing with start variation, noise, mild randomization | 4096 | 20 s (1,200) | 1,000 to 2,000 | 100 to 200 M |
| P2 | Optional commanded movement, start and stop | 4096 | 20 s (1,200) | 5,000 to 15,000 | 0.5 to 1.5 B |
| P2T | Optional clip tracking (per clip set) | 4096 | clip length, 10 s max | 3,000 to 10,000 | 0.3 to 1 B |
| P3 | Push recovery, initialized from the strongest standing or recovery checkpoint | 4096 | 20 s (1,200) | 2,000 to 5,000 | 0.2 to 0.5 B |
| P4a | Fall protection | 4096 | 6 s (360) | 1,000 to 3,000 | 0.1 to 0.3 B |
| P4b | Get-up | 4096 | 12 s (720) | 3,000 to 10,000 | 0.3 to 1 B |
| P5 | Second morphology (interface validation) | 256 to 1024 | task-specific | smoke, then 100 to 300 | under 0.03 B |

How to use these numbers:

- Budgets are **caps**. Use the stage targets in section 10 to move on once the behavior is useful on held-out starts. Later stages can revisit earlier skills through mixed training and paired regression replay. Budgets are per seed; three seeds triple them.
- Wall clock for training is env-steps divided by measured throughput, plus evaluation and setup. The nominal standing profile reached 156,366 env-steps/s on the RTX 5060 Ti at 8,192 envs. Later phases need their own measurements.
- Before P1a, profile throughput and GPU memory at 256, 1024, 4096 and 8192 envs. Choose the smallest env count on the throughput plateau, and record the result in the run metadata.
- Use 32 to 48 steps per env for get-up and fall protection, where credit must span longer horizons.

## 5. Observations

### 5.1 Principles

- Egocentric and yaw-invariant: no world position, no world yaw. Heading enters only through the command.
- The **dimension and order stay stable across phases**. Terms a phase does not use are zero-filled (for example the command during standing) so a checkpoint can warm-start the next phase.
- The actor never sees disturbances, reference phase or the future, except in tracking mode, which gets its own contract version.
- Fixed per-term scales plus RSL-RL empirical normalization (ablate whether both are needed). Observation noise is off in P1a and on from P1b.

### 5.2 Actor observation (example for N = 26, 92 dims)

| Term | Dim | Frame and unit | Scale | Noise from P1b |
| --- | --- | --- | --- | --- |
| Root angular velocity | 3 | root frame, rad/s | 0.25 | 0.2 |
| Gravity direction | 3 | unit vector in root frame | 1 | 0.05 |
| Root linear velocity | 3 | root frame, m/s | 2.0 | 0.1 |
| Command (vx, vy, yaw rate) | 3 | heading-aligned frame; zeros in standing | 1 | none |
| Joint positions minus neutral | N | rad | 1 | 0.01 |
| Joint velocities | N | rad/s | 0.05 | 1.5 |
| Previous action | N | \[-1, 1\] | 1 | none |
| Foot contact flags | 2 | left and right, force above threshold | 1 | 1% random flip |

Decisions to record in the contract:

- Root linear velocity is not available from an IMU. It is included by default because this is a simulated character with full state, and removing it is a planned ablation.
- Start with a single frame plus previous action. Add a short history (3 to 5 frames) or a recurrent policy only if recovery or get-up needs it, as a new contract version.
- Fall protection and get-up add per-body contact flags (M bodies) to the actor observation, since foot flags alone are not enough there.

### 5.3 Critic extras (privileged)

Root height above ground (1), world-frame root linear velocity (3), per-foot contact force vectors (6), per-body contact flags (M), current external push force or velocity kick (3), time since last push (1), and the randomized parameters of the env: friction, mass scale, kp/kd scale, torque-cap scale (about 4). Use the asymmetric observation-group mechanism of the installed RSL-RL version (verify the name and format).

## 6. Actions

**Mapping.** The policy emits N values, clipped to \[-1, 1\]. Each becomes a joint target: `q_target_j = clip(q_neutral_j + s_j * a_j, q_min_j + m, q_max_j - m)` with margin `m` of about 0.02 rad. Start with `s_j` of 0.25 to 0.5 rad per joint group, never more than half the available range on either side. Use larger scales for get-up and fall protection, which need big excursions.

**Motors.** Per-joint `kp`, `kd` and torque cap live in the rig definition. Starting values for a human-scale rig of about 75 kg (placeholders; scale with mass and validate with step responses):

| Group | kp (N\*m/rad) | Torque cap (N\*m) |
| --- | --- | --- |
| Hips | 200 to 300 | 200 |
| Knees | 250 to 350 | 250 to 300 |
| Ankles | 60 to 100 | 80 to 100 |
| Spine | 150 to 250 | 150 |
| Neck | 20 to 40 | 30 |
| Shoulders | 50 to 100 | 60 |
| Elbows | 40 to 80 | 50 |

Set `kd` to about `kp/20` to `kp/40` initially, then tune until a step response of about 0.3 rad overshoots under 10% and settles within about 0.15 s.

**Implementation notes.**

- Prefer Genesis's batched DOF position control with per-DOF gains and force ranges. First confirm that the force range also caps the PD output. If it does not, fall back to explicit torque PD, `tau = clip(kp*(q_target - q) - kd*qdot, +-cap)`, and check stability at 120 Hz: explicit PD with low-inertia joints can go unstable.
- Ball joints: decompose into three orthogonal hinges unless the installed Genesis supports PD targets on spherical joints. Order the hinges so the large-range axis is not near a gimbal singularity.
- Contract tests: per-joint sign test (positive action moves the joint the documented way), saturation test (large step stays under the cap, no NaN), neutral-pose hold under gravity with zero action (record the sag), step response per joint group.
- Later phases may add a one-step action delay and a low-pass filter; record them in the contract.

## 7. Rewards

### 7.1 Framework

- Each term is a registered function `f(env) -> Tensor[n_envs]` with a weight, parameters and an on/off switch. Total reward is the weighted sum, computed once per control step.
- Positive task terms are bounded kernels `exp(-(error/sigma)^2)` in \[0, 1\]. Penalties are non-positive, normalized by physical limits so weights are comparable across joints.
- Rewards are per control step, not scaled by `dt`. If the control rate changes, rescale the weights (or multiply by `dt/dt_ref`) and note it.
- Failure terminations add a one-time penalty. Time-limit truncations do not, and they must be passed to PPO as truncations for value bootstrapping (RSL-RL has used a time-outs entry in the step info; verify in the installed version).
- Log per term: mean per step, per-episode sum, fraction of envs where it is active, and total reward before and after any clipping. Also log termination reasons.
- Bring up in this order: task terms with all penalties at zero, then add penalties one at a time while watching behavior.

```
@reward_term('upright', weight=1.0, sigma=0.3)
def upright(env, sigma):
    return torch.exp(-(env.tilt / sigma) ** 2)

rew = sum(t.weight * t.fn(env, **t.params) for t in env.reward_terms if t.enabled)
rew = rew - failure_penalty * env.failed          # failures only, never timeouts
```

**Gating.** Multiply pose, stillness and support terms by the upright term, so they cannot be earned while the actor is on the floor.

### 7.2 Standing (P1a and P1b)

`tilt` is the angle between the torso up axis and world up. Positive terms sum to 3.5 per step.

| Term | Definition | Weight |
| --- | --- | --- |
| Upright | `exp(-(tilt/0.3)^2)` | 1.0 |
| Height | `exp(-((h_pelvis - h_neutral)/0.1)^2)` | 1.0 |
| Pose | `exp(-mean_j(c_j (q_j - q_neutral_j)^2) / 0.3^2)`, c\_j = 1 legs and spine, 0.3 arms and neck; gated | 0.5 |
| Still | `exp(-(norm(v_xy)/0.15)^2 - (norm(w)/0.5)^2)`; gated | 0.5 |
| Support | `min(1, sum of foot normal forces / body weight)` | 0.5 |
| Illegal contact | count of non-foot bodies touching the ground, capped at 3 | -1.0 |
| Foot slip | `sum over feet of contact * norm(v_foot_xy)` | -0.1 |
| Action rate | `sum((a_t - a_t-1)^2)` | -0.01 |
| Torque | `mean((tau/cap)^2)` | -0.1 |
| Joint velocity | `mean((qdot/5 rad/s)^2)` | -0.02 |
| Limit proximity | `mean(clip((abs(q_n) - 0.9)/0.1, 0, 1))`, q\_n = position normalized to \[-1, 1\] over the range | -0.2 |
| Saturation | fraction of joints with abs(tau) at or above 0.95 cap | -0.1 |
| Failure | one-time, on failure termination | -10 |

### 7.3 Command following (P2)

Keep upright, height and the penalties above; change or add:

| Term | Definition | Weight |
| --- | --- | --- |
| Linear velocity tracking | `exp(-norm(v_cmd_xy - v_xy)^2 / 0.25^2)`, heading-aligned frame | 2.0 |
| Yaw-rate tracking | `exp(-(w_cmd - w_z)^2 / 0.25^2)` | 1.0 |
| Pose | sigma widened to 0.6 rad, arms at 0.1; weight 0.5 when command is near zero, 0.2 otherwise | 0.2 to 0.5 |
| Foot air time | `sum over feet of (t_air - 0.25) * first_contact`, clipped to \[0, 0.15\], only when command norm exceeds 0.05 | 1.0 |
| Flight | 1 if no foot is in contact | -1.0 |
| Flat foot | `sum over feet of contact * foot_tilt^2` | -0.5 |
| Feet spacing and self-contact | `max(0, d_min - d_feet)^2` plus any leg-leg or foot-foot contact | -1.0 |
| Energy | `mean(abs(tau/cap) * abs(qdot)/5)` | -0.05 |
| Action rate | as before, stronger for smooth stepping | -0.02 |

**Command sampling.** Resample every 4 to 8 s. Start with vx in \[-0.3, 0.6\] m/s, vy in \[-0.2, 0.2\], yaw rate in \[-0.6, 0.6\] rad/s, and widen toward vx \[-0.6, 1.2\], vy \[-0.5, 0.5\], yaw rate \[-1.0, 1.0\] when tracking stays above 80% of the maximum. Make 15 to 20% of commands zero. Heading mode samples a target heading `psi*` and sets `w_cmd = clip(1.0 * wrap(psi* - psi), +-w_max)`. Low-pass the training command (time constant 0.3 to 0.5 s) but also evaluate on step commands, since starting and stopping must work for abrupt inputs.

**Step-and-stop pilot.** Warm-start from P1a and begin with a 1.2 s forward
cue followed by about 1.8 s at zero command. Vary cue onset and mix in
zero-cue episodes to check that quiet standing survives the transition.
Keep the existing command and proprioceptive observations. During
training, reward a supported swing that begins during the forward cue and
allow it to land after the cue ends. Reward only the first qualifying
touchdown for sustained load and end the quiet-stop bonus at a second
qualifying touchdown. Apply the
[one-step diagnostic's scoring criteria](physical_actors/actors/humanoid/README.md#p2-one-step-feasibility)
in autonomous replays, including missed steps and loss of quiet
standing. The pilot trainer requires nominal starts. Widen the initial poses
and lengthen the moving cue only after
the actor can reliably step on cue and settle on fresh starts. The
multi-step P2 tracking and start-stop gates still apply.

The nominal two-step pilot lengthens the forward cue to 2.4 s and keeps
the 1.8 s stop window. Each supported swing must start on cue and move
far enough from its own liftoff position. The second qualifying landing
must use the opposite foot and follow sustained load on the first.
Require sustained load and retained placement on both feet, no third
qualifying landing, and the same quiet approach, final stop, and paired
zero-cue gates. Keep starts nominal for this optional command-tracking pilot.

For the follow-up pilot, keep P1a's actor and observation normalization
frozen. Train an additive policy correction and apply it only under the
forward cue. Give P1a its original zero command slot throughout the trial.
Apply the paired gate to the resulting mean-action policy on the same
nominal validation starts.

### 7.4 Optional clip tracking (P2T)

A separate contract version. Observation adds clip phase (sin and cos) and K future reference frames (for example at +1, +2 and +4 control steps): reference joint targets and root-relative reference pose. Reward follows the DeepMimic structure as starting weights: pose `exp(-2 * sum_j angle_error_j^2)` at 0.65, joint velocity `exp(-0.1 * sum_j err^2)` at 0.1, end-effector positions in a root-relative frame `exp(-40 * sum_e err^2)` at 0.15, centre of mass `exp(-10 * err^2)` at 0.1. Initialize episodes from random clip phases (reference-state initialization) with small noise, and terminate early on large pose error or a fall. The reference is a target only; the physical root stays free. Validate the clip first (section 11, step 3) and regenerate it when the rig contract changes.

### 7.5 Push recovery (P3)

Rewards stay those of standing or command following. A push-specific reward would leak the disturbance, so the push schedule is the training stimulus, not a reward input.

- **Push types:** a root velocity kick, or an external force on the pelvis, torso or shoulder for 0.1 to 0.3 s. Define strength as an impulse equal to `m_total * delta_v` so configs do not depend on actor mass.
- **Schedule:** start with one push between 3 and 8 s in a random horizontal direction in the actor frame. Use a mild-to-moderate `delta_v` band informed by the frozen baseline. Widen it when about 80% of held-out trials achieve quiet supported recovery, and reduce difficulty below 60% recovery. Keep stronger pushes that cause falls in the P4a evaluation.
- **Keep 25% of envs push-free** with a mix of nominal and off-balance starts to retain quiet standing and clean-start recovery.
- Measure, do not reward, in-place versus stepped recovery (count steps, peak foot displacement).

### 7.6 Fall protection and get-up (P4a, P4b)

Use relaxed termination: relevant contacts are allowed and episodes end on timeout, settling or success.

**Fall protection.** Start from a push or lean large enough to cause a fall. Penalize head contact force above a threshold and head impulse; penalize peak torso and spine load; penalize root downward speed at first non-foot contact; reward head height or head-to-ground distance while the torso is low. Allowed contacts (forearms, hands, hips) are not penalized. Contact force samples are not impulses: integrate force over time and validate with a drop test (a known mass dropped from a known height has impulse `m * delta_v`) before claiming protection. Settling means root speed under 0.1 m/s for 1 s.

**Mid-fall handoff.** Initialize the free-root actor from a validated animation frame retargeted to the physical rig. Screen the pose for joint-limit violations and collider penetration. Apply a kick with the motors disabled, then let the ragdoll simulate passively for a few milliseconds, measured in whole physics substeps. Enable policy control from the resulting state, preserving the root and joint positions and velocities and initializing motor targets at the current joint angles. Use the clip only for initialization. Record the clip and frame, kick parameters, and passive duration for reproducible trials. Track any contacts during the passive interval separately from contacts after the policy takes control.

**Get-up.** Start from a buffer (10k or more) of settled fallen states (supine, prone, lateral) generated by simulating falls and random relaxed-motor drops, filtered for no penetration and low speed. Reward potential-style progress `clip((h_torso - h_start)/(h_stand - h_start), 0, 1)`, upright, feet-under-body (centre of mass close to feet centre), then the standing terms. Success is the standing gate held for 1 s, worth a one-time +10 and counted as success, not failure. Add a small time penalty (-0.01 per step) so lying still is not optimal.

### 7.7 Reward sanity tests (automated, run before long training)

1. A scripted upright, still pose earns close to the per-step maximum.
2. The same actor collapsed or lying earns under 25% of that over 10 s.
3. Zero-torque and random-action policies earn less than the upright pose and less than a trained policy.
4. Standing motionless with a non-zero command earns well under the tracking maximum (for example under 40%).
5. Immediate-fall return is lower than stable-standing return.
6. Every positive term stays within \[0, 1\], every penalty is finite, no NaN.
7. Rewards are invariant to world yaw rotation and xy translation.

## 8. Resets, terminations, curriculum and randomization

**Reset distributions.**

| Phase | Start state |
| --- | --- |
| P1a | Neutral pose, pelvis 1 cm above contact, zero velocity, random yaw |
| P1b | Joint offsets 0.1 rising to 0.3 rad, root tilt 5 to 15 degrees, linear velocity up to 0.3 m/s, angular velocity up to 0.3 rad/s; resample states with penetration or limit violations |
| P2 and P3 | Mix of neutral and P1b-style starts, plus states sampled from recent stable rollouts |
| P4a | Push or lean starts, plus retargeted animation poses with a kick and a brief passive ragdoll interval before policy control (section 7.6) |
| P4b | Sampled settled fallen states (section 7.6) |

Resets use per-env indices only, set root pose and velocity, joint state and PD targets, and clear all per-env buffers. Test that resetting a subset does not disturb the others.

**Terminations (per task, configurable).** Standing and locomotion: tilt above 60 to 70 degrees, pelvis or head below a height threshold, an illegal body in ground contact for more than about 0.1 s, or non-finite state (counted and logged separately as a simulation fault). Fall protection and get-up: only timeout, settle, success or non-finite state.

**Domain randomization** (from P1b, moderate; wider from P3): ground friction 0.5 to 1.25, mass scale 10%, kp and kd 10%, torque cap 10%, action delay 0 to 1 control steps, observation noise as in 5.2. Randomized values go to the critic. Keep a nominal, un-randomized evaluation split.

## 9. Training configuration (RSL-RL PPO starting point)

Key names depend on the installed version; verify against it.

- Actor and critic MLPs `[512, 256, 128]`, ELU, observation normalization on, initial action std about 0.5 to 0.8.
- PPO: learning rate 1e-3 with adaptive schedule (desired KL 0.01), clip 0.2, gamma 0.99 (0.995 for get-up), lambda 0.95, 5 epochs, 4 minibatches, entropy coefficient 0.005, max gradient norm 1.0.
- 24 steps per env (32 to 48 for P4), checkpoint every 50 iterations.
- Each run directory holds: resolved config, contract file, seeds, versions (`genesis-world`, `rsl_rl`, PyTorch, CUDA, GPU), code revision, checkpoints, training metrics, and per-term reward logs.
- Resume restores model, optimizer, iteration and RNG state. Test save, kill and resume in P0.
- Warm-start between phases through the stable contract. Reset the action std when the task changes sharply.
- Genesis GPU simulation may not be bit-reproducible. Seed everything, but compare with statistics across seeds, not single runs.

## 10. Evaluation

- **Protocol:** deterministic policy (mean action), fixed seed ranges, disjoint `val` and `test` sets. Checkpoint selection uses `val` only; reported numbers come from `test`. Paired scenarios: the same starts, commands and push schedules for every checkpoint and every ablation. Evaluation scores are never part of the training reward.
- **Metrics (as applicable):** survival to time limit and time to fall; tilt and height error; command RMSE and start or stop settling time; centre-of-mass margin to the support polygon; foot slip distance; joint-limit hits; actuator saturation fraction; contacts by body; peak force and integrated impulse (validated); recovery time, step count and recovery type (in place or stepped) by push direction, strength and timing.
- **Comparisons:** matched training budgets, at least 3 seeds (5 for claims), report mean with spread. Report smoke runs as integration checks only. Inspect representative rollouts, including the worst ones.
- **Push grid for P3:** 8 directions × 5 strengths × timings × 20 seeds in the actor frame. Start with quiet and off-balance approaches. Publish each direction and strength separately so easy trials cannot hide weak directions.

**Stage advancement targets.** Use 80% as the default success rate on each declared held-out scenario or paired control group. Keep the behavioral criteria for a successful episode and report the full distribution. The target is a reason to broaden training; retain earlier scenarios to measure whether that actually improves generalization. Keep invalid actions and simulator faults as separate integrity failures. P1 periodic checks use 1,000 validation episodes, and the existing step pilots use 128 paired starts.

| Phase | Gate |
| --- | --- |
| P1a | At least 80% survive 10 s; mean tilt under 5 degrees; saturated fraction under 1% |
| P1b | At least 80% survive 20 s over start variation and at least 80% achieve quiet supported recovery after the separate standard 0.3 m/s kick. Report quiet recovery on varied starts separately. |
| P2 (optional) | At least 80% complete the step task and at least 80% of the paired zero-cue trials stay quiet. Forward tracking uses RMSE under 0.2 m/s and at least 80% survival with forward motion. |
| P3 | At least 80% achieve quiet supported recovery in the predeclared moderate push band. Compare with the frozen parent on the same starts and kicks, and report nominal and clean varied-start retention separately. |
| P4a | Target about 80% protected, settled landings on a predeclared set of falls once head and torso impact criteria are calibrated. Compare directly with passive ragdoll and standing-controller baselines and report contact order, peak loads and their upper tails. |
| P4b | Target about 80% standing recovery held for one second on held-out settled fallen states. Report prone, supine and lateral results separately. |

### Results and current priorities

- **Standing and off-balance recovery.** The frozen P1a parent recovered on 81.7% of the nominal standard kicks and 190/256 (74.2%) of the clean mild pose-and-velocity starts. The best clean-start curriculum snapshot reached 197/256 (77.0%) on the combined starts and 224/256 (87.5%) on pose-only starts, but recovered from 183/256 standard kicks versus 205/256 for the parent on the same panel. Keep both as baselines. Mixed training needs to retain nominal stance and recover across directions. Past long continuations have often raised survival while reducing quiet recovery.
- **Stepping.** The learned single-step actor completed 127/128 nominal test trials with all zero-cue trials quiet. Two-step work reached 99/128 on the latest ankle-settling panel with a scripted teacher, and the selective hip pulse improved loading but did not improve completion. The one-step result shows that the rig can transfer support. Use it as a diagnostic; put further timed two-step tuning and sustained walking on hold.
- **Pushes and falls.** The existing P3 pilots did not beat the frozen P1a parent. First establish a paired recovery grid around its measured direction-dependent boundary, including mild off-balance starts. Use that grid and a matched push-free control to evaluate any short follow-up. In parallel, build the P4a passive-to-active handoff and validate per-physics-step contact measurements. Compare the same falling states under passive, neutral PD and active control. This provides a baseline for judging bracing and settling when recovery to standing is no longer feasible.

### 10.1 Actor performance visualizer

Build a local viewer for comparing actor definitions and policies across tasks.
Start with standing reports for the humanoid and treat nominal standing, varied
standing and kick recovery as distinct scenarios. Use the same viewer for later
tasks as their evaluators become available.

**Play a task scene.** Live scene inspection is the first milestone. The command
`python -m physical_actors.view.scene --task standing --scenario kick --checkpoint PATH --seed 1000000`
opens one running Genesis environment with the actual collision shapes and
floor visible. The window starts paused with an orbit camera. Space plays or
pauses, period advances a step, R restarts the trial, and N advances to the
next seed or case. The title shows simulated time, the actor, policy,
backend and outcome. Kick scenes show the applied direction and time. The
[scene player](physical_actors/view/scene.py) covers standing, the push grid,
forward locomotion, one- and two-step cues, Walking falls, and get-up from
settled or screened clip poses. It accepts standing, fall and get-up reports
for selecting live trials. See the
[launch commands](physical_actors/actors/humanoid/README.md#live-task-viewer).

Use the existing actor rig, task reset, policy loading, motor step and kick
schedule. Each single step advances one control interval with the configured
physics substeps. Fall playback advances one physics sample so the handoff is
visible. Pause and render pacing affect wall time only. Hold the
terminal frame until restart so the fall or final stance stays visible. Label
the launched seed, resolved backend and scenario as a live run. Keep saved
evaluation results tied to their original batch and label changed live
parameters in the window. The live player uses the native Genesis collision
display and pumps the window while paused.

**Compare runs.** Open explicitly selected reports or discover them under a
chosen run directory. Show an actor and checkpoint by task and scenario matrix
with the split, trial count, evaluation horizon and applicable gates. Let the
user filter by actor, policy, checkpoint, split and outcome. Show survival and
time to fall, kick recovery and time to settle for standing, then add task
metrics such as velocity tracking RMSE or get-up time when measured. Leave
unevaluated cells empty and distinguish failures, timeouts, simulator faults and
invalid actions. Where training steps are recorded, plot checkpoint progress on
the environment-step axis.

**Compare trials.** Select a trial from a cell or a chart and open its result,
telemetry and available replay. Support sorting by outcome or metric so failures
and typical trials are easy to find. Offer side-by-side 3D views with a shared
time cursor, play/pause, scrubbing, single-step controls and a shared camera.
Draw the recorded physical bodies, a floor grid and the kick direction or
command when present. Put tilt, pelvis speed and foot support on the same
timeline, with kick, settling and termination markers where available. End each
replay at its last valid sample and retain the outcome beside it.

**Pairing.** Check the split, scenario and protocol version, actual horizon,
control timing, action mode and external inputs before presenting paired
deltas or offering a matched trial. For current standing reports, also verify
the recorded initial conditions and disturbance schedule as applicable. A
matching seed alone is insufficient. Across different rigs, a task can define
a shared scenario case and seed with documented actor-specific reset mappings.
Until that mapping is available, show the results side by side with their
protocol details and calculate deltas only for verified pairs. Keep metrics and
gates scoped to their tasks, with no combined score across tasks.

**Artifacts and boundaries.** Read current evaluation JSON and optional scalar
trace NPZ files for the first version. Add a versioned report identity for new
outputs with actor and rig hash, task and scenario IDs, policy/checkpoint
identity, trial inputs, metric units and recorded protocol. Have the evaluator
write an optional pose sidecar for selected validation trials from the same
scored batch. Record sample times, world link poses in semantic order, local
collider geometry and transforms, coordinate conventions and applicable
events. Capture the initial pose and terminal state before auto-reset where
valid. Bound capture by trial selection and verify report/sidecar identity on
load. Older JSON still supports summaries and trial tables, and an older scalar
trace can supply plots when associated with its report. An older trial without
recorded poses has no 3D playback. Keep artifact reading and playback usable
without Genesis, PyTorch or a checkpoint load.

**Reuse from Graaal.** The [live physics example](../graaal/scenes/physics_example.py)
shows how to pump the window and render independently of a fixed simulation
step. Follow that loop structure for scene controls. Genesis provides a
collision display through its viewer options. If its window cannot support
the required controls, a Graaal render adapter can consume the same live
Genesis poses through `viewing_target` and `draw_frame`. Keep evaluation
stepping and scoring in this project.

- Use `view_poses` to prototype a single recorded replay. It already accepts
  position and orientation samples and static floor geometry. For synchronized
  replays, follow `Playback` and the overlay hook in `play_frames` with a
  shared time cursor. Its current loop advances through an existing clip and
  wraps automatically, so live stepping needs its own loop and terminal hold.
  Reuse `read_pixels` for offscreen render checks. [Viewing helpers](../graaal/scenes/physics_viewing_utils.py)
- Reuse primitive mesh generation for boxes, capsules and spheres through
  a thin adapter using the exported MJCF dimensions and collider-local
  transforms. For example, convert box half extents to full dimensions and
  capsule half-length to cylinder length, align the Graaal capsule mesh's
  local Y axis with the collider axis, and convert Genesis WXYZ rotations to
  Graaal XYZW at the renderer boundary. Use a Z-up camera. Check an off-center
  foot box and a rotated capsule against Genesis's native collision display.
  [Primitive geometry](../graaal/scenes/physics_geometry.py)
- Follow the report filters and matched trial selector in the
  [recovery viewer](../graaal/scenes/ragdoll_recovery_viewer.py) with this
  project's report schema and pairing rules. The example's
  `ragdoll_collider_instances` expects Graaal bone and shape objects. Build
  draw instances from this project's collider descriptions.

The Graaal renderer is optional. Its rendering helpers use the Graaal render
stack, and the example scripts live outside the installed package. If we use
them, adapt the small required helpers at the renderer boundary and check the
upstream terms before copying code. Keep the report reader and task scene
usable from this project's checkout alone.

- [x] Launch nominal and kick standing scenes with visible colliders. Scripted
  keyboard checks exercised start paused, one-step, same-seed restart,
  kick timing, next seed and clean close on Genesis 1.5.0. CPU tests verified
  terminal-frame hold and matching scored rows against headless evaluation.
- [ ] Load existing P1a and P1b JSON reports, browse the scenario matrix and
  trials, and validate pairs from the varied-only and mixed pilots.
- [ ] Record selected standing poses and implement synchronized playback and
  telemetry. Verify frame times, geometry and outcome against one surviving
  trial and one early failure. Verify that enabling capture preserves scores
  and that mismatched traces and protocols are flagged.
- [ ] Exercise the viewer with another task metric set and a second rig
  contract when available. Check missing metrics, different link sets and
  comparisons with and without a shared scenario definition.

## 11. Implementation sequence

### 1. Inspect assets and establish a humanoid

- Initial implementation: the [humanoid package](physical_actors/actors/humanoid/README.md) inspects the assets and exports a provisional 13-body, 26-hinge MJCF with motor metadata. A short two-environment CPU integration probe loads the model and exercises motor control and subset reset. A separate zero-gravity joint-response probe found all 52 directions moved as commanded, but up to about 44% sampled overshoot; doubling damping reduced overshoot while increasing settling times. An initial pelvis/forearm neutral-overlap warning disappeared after increasing shoulder spacing; geometry, self-collision across joint ranges, visual alignment, anatomical joint signs and motor tuning remain unvalidated.
- [ ] Inspect the GLB hierarchy, bind pose, scale and axes, and the NPZ clip names, shapes, timing and conventions. Document how the assets correspond.
- [ ] Convert to a Genesis-compatible articulated humanoid (MJCF or URDF generated from the rig) with a mapping to the visual skeleton. Define collision shapes, joint frames and ranges, mass and inertia, neutral pose and motor parameters; validate the approximations.
- [ ] Verify the installed `genesis-world` and `rsl_rl` APIs and compatible versions: batched build, per-env reset indices, PD gain and force-range setters, contact force getters, external force application, spherical joint support.
- [ ] Run the contract tests of section 6 plus gravity, ground and self-collision, joint-limit and stable-reset tests. Check that batched envs reset independently.

### 2. Establish training and standing

- [x] Bring up the nominal batched standing env, RSL-RL PPO entry point, run metadata, checkpoint save and resume, and a short integration smoke. See the [standing run instructions](physical_actors/actors/humanoid/README.md#standing-training).
- [x] Add deterministic nominal standing evaluation with paired validation and test starts and per-episode metrics. See the [evaluation commands](physical_actors/actors/humanoid/README.md#standing-evaluation).
- The initial PPO run and two equal-budget fixed-rate reruns fell sooner than neutral PD on paired validation starts. An ankle feedback baseline survived all 64 pilot test starts on the same rig, with 0.089 degrees mean tilt. See the [pilot results](physical_actors/actors/humanoid/README.md#standing-evaluation).
- [x] Freeze the nominal P1a contract version 1 and run the applicable reward sanity checks (7.7). Seed 0 outscored zero torque and random actions. The nonzero-command check belongs to P2.
- [x] Profile throughput and memory (4.2). [Standing profile](physical_actors/actors/humanoid/README.md#p1a-batch-profile)
- [x] Train P1a and evaluate validation-selected checkpoints on 1,000 paired test starts per seed. [P1a results](physical_actors/actors/humanoid/README.md#p1a-learned-standing)
- [x] Implement collision-screened P1b starts, observation noise, mild randomization and the standing curriculum.
- [x] Train P1b at the lower planned budget across three seeds and compare them on paired validation scenarios. Best varied survival was 80.3% and best kick recovery was 1.8%, below the respective 98% and 95% gates. [P1b validation results](physical_actors/actors/humanoid/README.md#matched-three-seed-validation)
- [x] Compare a horizontal pelvis speed penalty against the original reward in a matched fine-tuning pilot. The penalty reduced final-second speed relative to the control. Both runs regressed from the starting checkpoint and recovered from 0 of 1,000 kicks each. [Settling pilot](physical_actors/actors/humanoid/README.md#settling-pilot)
- [x] Resume seed 1 with the original reward and full PPO state for the same 50-update budget. The resumed checkpoint reached 72.8% varied survival, 97.0% kick survival and 6.6% kick recovery on paired validation. [Full-state continuation check](physical_actors/actors/humanoid/README.md#full-state-continuation-check)
- [x] Extend the resumed seed 1 run by 100 updates. At 119.1M environment steps, varied survival was 58.5%, kick survival was 88.7%, and kick recovery was 1.2% on paired validation. [Continued training results](physical_actors/actors/humanoid/README.md#continued-training-to-1191m-steps)
- [x] Add a bonus for settling while upright and supported by the feet. From the same full-state checkpoint and 50-update budget, the combined reward raised varied survival from 52.3% to 62.1% and kick recovery from 3.1% to 7.4% on paired validation. [Standing and settling reward](physical_actors/actors/humanoid/README.md#standing-and-settling-reward)
- [x] Replay the same validation kicks for 40 s. With the combined reward, 739 of 1,000 trials achieved a quiet second by 20 s and 126 first did so later. Only 63 recovered in the final second at 40 s, compared with 74 at the official 20 s horizon. [Kick settling over 40 seconds](physical_actors/actors/humanoid/README.md#kick-settling-over-40-seconds)
- [x] Ramp half of the settling bonus over a full second of quiet, supported stance. A matched 50-update run reached 63.9% varied survival and 22.1% kick recovery. Median longest quiet streak among trials that settled rose from 2.45 s to 5.43 s. [Sustained settling reward](physical_actors/actors/humanoid/README.md#sustained-settling-reward)
- [x] Compare the ramp against a flat 0.25 bonus on seed 1. The flat bonus reached 63.5% varied survival and 8.7% kick recovery, with a median longest quiet streak of 2.87 s among trials that settled. [Flat 0.25 settling control](physical_actors/actors/humanoid/README.md#flat-025-settling-control)
- [x] Replicate the flat 0.25 versus ramp comparison on seeds 0 and 2, using matched starts and training budgets. Kick recovery with the ramp was 0.0% on seed 0 and 0.3% on seed 2. Seed 0 also lost 31.8 percentage points of varied survival relative to the flat bonus. [Three-seed settling comparison](physical_actors/actors/humanoid/README.md#three-seed-settling-comparison)
- [x] Diagnose the regression with matched validation traces and frozen-policy mean and sampled action replays. Mean actions exposed earlier instability on seed 0 and persistent drift on seed 2. Sampling disrupted sustained quiet stance in the seed 1 positive control while improving survival. [Standing replay diagnostics](physical_actors/actors/humanoid/README.md#standing-replay-diagnostics)
- [x] Sweep action noise on the frozen seed 1 ramp policy, then compare matched 50-update PPO continuations. Starting at one quarter of the saved standard deviation improved varied survival from 69.8% to 74.9% and kick recovery from 26.0% to 36.9% on paired validation. [Action noise and P1b continuation](physical_actors/actors/humanoid/README.md#action-noise-and-p1b-continuation)
- [x] Replicate the quarter-noise continuation and its full-noise control on the seed 0 and seed 2 ramp checkpoints. Reducing noise improved varied and kick survival on all three seeds. Kick recovery reached 36.9% on seed 1 and 0.5% on each replication seed. [Three-seed action noise comparison](physical_actors/actors/humanoid/README.md#three-seed-action-noise-comparison)
- [x] Match seed 1's starting mean action standard deviation on seeds 0 and 2. Compared with each seed's quarter-noise continuation, starting at 0.283 reduced the frequency of supported quiet windows in training and lowered kick recovery on both seeds. [Matched starting action standard deviation](physical_actors/actors/humanoid/README.md#matched-starting-action-standard-deviation)
- [x] Compare two P1b runs from the same P1a checkpoint with matched reward, PPO settings, randomization and budget. Mixing in 25% nominal resets raised kick recovery from 8.5% to 58.1% and hardest-stage varied survival from 0.0% to 8.3% after 50 updates. Both branches remained below the P1a warm start on both measures. [Nominal starts mixed into P1b](physical_actors/actors/humanoid/README.md#nominal-starts-mixed-into-p1b)
- [x] Continue both nominal-reset pilot branches through the first P1b curriculum transition. At 39.9M steps, the 25% nominal branch reached 49.2% hardest-stage varied survival and 99.5% kick survival, compared with 35.3% and 60.3% for varied-only. Kick recovery fell to 0.1% and 0.3%, respectively. [Nominal-reset curriculum transition](physical_actors/actors/humanoid/README.md#nominal-reset-curriculum-transition)
- [x] Compare the sustained settling bonus against the original reward in a matched 50-update continuation of the 25% nominal branch. Kick recovery rose from 4.4% to 19.9%, while varied survival fell from 51.0% to 38.9% and kick survival fell from 98.8% to 82.6%. [Settling bonus with 25% nominal resets](physical_actors/actors/humanoid/README.md#settling-bonus-with-25-nominal-resets)
- [x] Sweep action noise on the frozen 39.9M-step mixed checkpoint. Quarter noise raised varied survival from 29.3% to 48.1% and kick survival from 91.3% to 99.8% versus full noise. Every sampled condition produced zero full quiet windows in both scenarios. [Action-noise sweep on the mixed checkpoint](physical_actors/actors/humanoid/README.md#action-noise-sweep-on-the-mixed-checkpoint)
- [x] Compare the P1a warm start and the mixed checkpoint on paired stage-1 training starts. Neither reached a half-second of quiet supported stance at mean, full or quarter action noise. Pelvis speed crossed the quiet cutoff in over 99% of streak breaks in every condition. [Quiet stance on stage-1 training starts](physical_actors/actors/humanoid/README.md#quiet-stance-on-stage-1-training-starts)
- [x] Isolate observation noise and domain randomization on matched nominal starts. P1a held the final quiet second on 2,048 clean trials and 2,047 domain-only trials, and on zero trials when observation noise was enabled. Mixed P1b missed the final quiet second on all clean starts. [Observation noise and domain randomization on nominal starts](physical_actors/actors/humanoid/README.md#observation-noise-and-domain-randomization-on-nominal-starts)
- [x] Measure dose and channel sensitivity on frozen P1a. Quarter observation noise retained 48.7% kick recovery, half noise retained zero, and gravity direction, root linear velocity, and joint velocity noise each eliminated recovery at their full individual dose. [P1a dose sweep](physical_actors/actors/humanoid/README.md#observation-noise-dose-sweep-on-p1a)
- [x] Calibrate the observation noise profile and check it across three frozen P1a checkpoints. The selected profile retained 99.4% nominal quiet stance and 81.6% kick recovery on seed 0. Seeds 1 and 2 reached zero on both measures even with clean observations. The cross-seed screen did not qualify the profile for a ramp pilot. [Observation noise profile calibration](physical_actors/actors/humanoid/README.md#observation-noise-profile-calibration)
- [x] Compare retaining the P1a critic and Adam state with fresh initialization in a matched clean P1b continuation. At 4.9M steps per branch, retaining state raised nominal kick recovery from 174/256 to 188/256 and mild varied-start recovery from 173/256 to 177/256. The parent reached 205/256 and 190/256, respectively, and remains the recovery baseline. [P1b critic and optimizer transfer](physical_actors/actors/humanoid/README.md#p1b-critic-and-optimizer-transfer)
- [x] Separate pose and root velocity disturbances on paired P1b validation starts. Hard pose offsets reduced the parent's recovery to 68/256, with 69/256 on combined hard starts. A 4.9M-step mild pose-only continuation kept all nominal recoveries but reduced mild pose-only recovery from 211/256 to 202/256 and standard kick recovery from 205/256 to 186/256. [P1b pose and velocity ablation](physical_actors/actors/humanoid/README.md#p1b-pose-and-velocity-ablation)
- [x] Compare an early stabilization reward against the matched mild pose-only continuation. At 4.9M steps per branch it raised combined mild recovery from 170/256 to 180/256, while mild pose-only recovery went from 202/256 to 198/256 and standard kick recovery from 186/256 to 185/256. The parent recovered on 190/256, 211/256, and 205/256 in those scenarios and remains the recovery baseline. [P1b early stabilization reward pilot](physical_actors/actors/humanoid/README.md#p1b-early-stabilization-reward-pilot)
- [x] Diagnose the frozen parent's mild pose-only falls. During the first two seconds, all 45 falls and 7/211 recoveries spent at least 0.2 s continuously with the pelvis at least 2 cm outside the projected foot collider hull. No actuator reached 95% of its torque cap. Use recovery step timing and placement as the next P1b target. [Mild pose-only failure diagnosis](physical_actors/actors/humanoid/README.md#mild-pose-only-failure-diagnosis)
- [x] Check touchdown timing and foot placement under the existing motor target bounds. The geometry screen found a forward placement in 17/24 falls with a step. On a separate 256-trial diagnostic batch, commanding the swing foot increased its touchdown lead by a paired median of 1.8 cm, with zero recoveries gained and three lost. Keep the parent baseline and defer a placement reward until a motor command produces both braking and recovery gains. [P1b touchdown timing and target reach](physical_actors/actors/humanoid/README.md#p1b-touchdown-timing-and-target-reach)
- [x] Check early stance-leg braking alone and with swing-foot placement on a fresh diagnostic panel. Both commands lowered velocity along the initial drift by about 0.034 m/s at 250 ms, with little change in total horizontal speed. Supported recovery was 198/256 for the parent, 191/256 with stance correction and 190/256 with stance and swing. Keep the parent recovery baseline and defer training on these corrections. [P1b stance-leg braking probe](physical_actors/actors/humanoid/README.md#p1b-stance-leg-braking-probe)
- [x] Search for coordinated motor commands on 32 fresh mild pose-only starts where the frozen parent falls. The top sequence ranked by a three-second rollout recovered 31/32 in full 20-second replays, with the original rig and the frozen parent in control after 0.9 s. This supports investigating how to learn the early correction from observations. The recovery count comes from per-start search and the P1b validation gates remain open. [P1b coordinated motor search](physical_actors/actors/humanoid/README.md#p1b-coordinated-motor-search)
- [x] Fit an observation-based correction to the motor-search demonstrations and evaluate it on held-out starts. The frozen parent recovered on 211/256 mild pose-only starts and 205/256 standard kick starts. The learned correction reached 208/256 and 175/256, with all nominal trials still recovered. Keep the parent baseline and stop this branch before PPO fine-tuning. [P1b observation-based imitation pilot](physical_actors/actors/humanoid/README.md#p1b-observation-based-imitation-pilot)
- [x] Search for motor corrections after 0.4 s of control by the imitation policy. Direct handoff to the parent recovered 206/256 fresh mild pose-only starts. Across 32 selected handoff failures, the search found 13 full 20 s recoveries, including 12 with the top-ranked sequence. This fell below the majority threshold for refitting. [P1b motor search after learned control](physical_actors/actors/humanoid/README.md#p1b-motor-search-after-learned-control)
- [x] Match the motor-search budget and reset poses across correction onsets on the same 32 handoff failures. Full 20 s recovery was 29/32 at reset, 10/32 after 0.4 s of parent control and 13/32 after 0.4 s of learned control. The reset-time search recovered every delayed success on this diagnostic panel. Prioritize correction during the first 0.4 s and keep PPO paused. [P1b matched motor-search timing](physical_actors/actors/humanoid/README.md#p1b-matched-motor-search-timing)
- [x] Test motor search after 0.1 s and 0.2 s of learned control on the same 32 starts. Search recovered 23/32 and 19/32, respectively, including every start that search recovered at 0.4 s. Neither timing retained the 24 of 29 reset-time recoveries required to collect demonstrations and refit. Keep the frozen parent as the evaluation baseline. [P1b early learned handoff](physical_actors/actors/humanoid/README.md#p1b-early-learned-handoff)
- [x] Refit the imitation policy with searched actions at reset and in the first nine learner steps, plus parent examples of quiet standing and kick recovery. The refit held nominal standing at 256/256, recovered 192/256 mild pose-only starts versus 211/256 for the parent, and recovered 197/256 standard kicks versus 205/256 for the parent. PPO stayed paused. [P1b imitation on early learner states](physical_actors/actors/humanoid/README.md#p1b-imitation-on-early-learner-states)
- [x] Compare fresh PPO training with nominal starts and with a gated pose curriculum at the original 29.5M-step P1a budget. At 100 updates the curriculum recovered on 224/256 mild pose-only and 197/256 pose-and-velocity validation starts, versus 211/256 and 190/256 for the frozen parent. It recovered on 183/256 standard kicks versus 205/256 for the parent. After 50 more updates at larger offsets, survival improved on both varied-start panels while quiet supported recovery dropped to zero. Retain the 100-update checkpoint for clean off-balance starts and the frozen parent as the evaluation baseline. [P1b PPO from scratch with varied starts](physical_actors/actors/humanoid/README.md#p1b-ppo-from-scratch-with-varied-starts)
- [x] Resume the 100-update curriculum checkpoint for 50 matched PPO updates with small versus larger pose-only resets. At update 150 the larger branch kept 256/256 nominal recoveries and improved mild pose-only and pose-and-velocity recovery from 224 to 234 and 197 to 205. Its standard kick recovery fell from 183 to 127, with all additional losses due to falls. The small branch lost nominal settling at update 150. Both branches started fresh episodes; this comparison does not isolate live-episode carryover in the original run. [P1b continuation with matched pose resets](physical_actors/actors/humanoid/README.md#p1b-continuation-with-matched-pose-resets)
- [x] Diagnose the 56 lost kick recoveries after the larger-offset continuation. On 256 matched clean trials, the update-150 policy recovered all 183 update-100 successes when switched in at the kick. The reverse swap recovered 125 and rescued none of the 56 losses. Of those losses, 52 were kicks toward the actor's left. The pre-kick rollout explains the regression on this panel. The contribution of individual stance and motion changes remains open. [Curriculum kick regression diagnosis](physical_actors/actors/humanoid/README.md#curriculum-kick-regression-diagnosis)
- [x] Calibrate reciprocal lateral stance shifts through the hip and ankle motors. The untreated foot midpoint differed by about 2.7 cm between checkpoints. The largest adjustment toward the other checkpoint left only 0.65–0.69 cm of shift 350 ms after release. At 100 ms it still added over 0.05 m/s of lateral pelvis speed change for each checkpoint. Neither adjustment qualified for a paired kick test. Leave lateral stance unvalidated as a training target. [Lateral stance intervention preflight](physical_actors/actors/humanoid/README.md#lateral-stance-intervention-preflight)
- [ ] Recheck P1b on paired varied, nominal and kick test trials as push and fall training progresses.
- [x] Inspect P1a rewards and representative rollouts. Preserve the selected checkpoints and the ankle-feedback baseline. For P1b, track the floor drift seen in seed 2 and the knee-limit exposure seen in seed 0.

### 3. Diagnose coordinated movement (optional)

- [x] Validate the supplied Walking clip against the physical rig. The fit stayed within the mechanical hinge limits. Genesis screened in 22 of 36 floor-aligned frames as static, zero-velocity reset candidates. The unmodified root motion is nearly in place, the near-floor soles slide, and every frame exceeds the symmetric standing controller's target range at the knees. Reserve the screened frames for P4a initialization and require a new validation before using a clip for tracking or after changing the rig. [Walking reference validation](physical_actors/actors/humanoid/README.md#walking-reference-validation)
- [x] Add a forward-only P2 training task and paired start–walk–stop replay. The first 14.7M-step PPO pilot reduced pre-cue drift and, by update 150, registered one right-foot touchdown per trial. All 256 validation trials still fell before the stop cue, with 0.462 m/s tracking RMSE over the measured portion of the moving interval. The frozen P1a baseline survived all trials and stayed nearly stationary. [Forward command following pilot](physical_actors/actors/humanoid/README.md#forward-command-following-p2-pilot)
- [x] Run a P2 warm-start pilot from the frozen P1a actor with the corrected touchdown reward. Balance regressed by update 51 and all 256 validation trials fell. By update 150 all survived and settled, with mean forward speed of 0.017 m/s under a 0.30 m/s cue. The pilot did not pass P2. [P2 warm-start pilot](physical_actors/actors/humanoid/README.md#p2-warm-start-pilot)
- [x] Check whether the current motor bounds allow a forward step and stop from P1a. One timed motor sequence passed 107 of 128 fresh starts, including 107 of 115 with a quiet pre-cue stance. All 128 trials survived. [P2 one-step feasibility](physical_actors/actors/humanoid/README.md#p2-one-step-feasibility)
- [x] Run the initial autonomous step-and-stop pilot in section 7.3. After 14.84M control steps, the final policy completed 0 of 128 cued steps and lost quiet stance in all 128 zero-cue trials. It produced qualifying forward landings in seven cued trials and eight zero-cue trials. [P2 autonomous step-and-stop pilot](physical_actors/actors/humanoid/README.md#p2-autonomous-step-and-stop-pilot)
- [x] Run a cue-gated residual pilot over frozen P1a. After 14.84M control steps, all 128 paired zero-cue trials stayed quiet and all cued trials survived and settled. The policy produced no supported swing during the cue and completed 0 of 128 cued steps. [P2 cue-gated residual pilot](physical_actors/actors/humanoid/README.md#p2-cue-gated-residual-pilot)
- [x] Fit the cue-gated residual to successful motor-search rollouts on fresh nominal training starts. The learned actor initiated a supported swing in all 128 validation trials, completed 99 cued steps, and preserved quiet stance in all 128 zero-cue trials. [P2 cue-residual imitation](physical_actors/actors/humanoid/README.md#p2-cue-residual-imitation)
- [x] Fine-tune the imitation checkpoint with PPO on nominal starts. Update 101 passed the paired pilot gate with 120 of 128 complete validation trials. On paired test trials, it completed 113 of 128 versus 107 of 128 for imitation. Both stayed quiet in all 128 zero-cue test trials. [P2 PPO fine-tuning from imitation](physical_actors/actors/humanoid/README.md#p2-ppo-fine-tuning-from-imitation)
- [x] Check the selected one-step actor on mild pose and velocity variation with the same cue duration. PPO update 101 completed 14/128 pose-only and 9/128 pose-and-velocity trials, compared with imitation's 17/128 and 15/128. Both actors reached the cue quietly on only 58/128 and 55/128 trials respectively. Among those, supported swing was the largest remaining loss. Keep the step-and-stop training starts nominal while addressing initial stabilization. [P2 one-step replay from mild off-balance starts](physical_actors/actors/humanoid/README.md#p2-one-step-replay-from-mild-off-balance-starts)
- [x] Pair the existing one-step correction with two P1b standing checkpoints. Both improved pre-cue quiet on varied starts. The larger-offset checkpoint with handoff at cue onset raised combined-start completions from 9/128 to 21/128 while nominal completions fell from 120/128 to 43/128. Keeping either P1b base through the cue produced no completions. [P2 one-step replay with P1b standing policies](physical_actors/actors/humanoid/README.md#p2-one-step-replay-with-p1b-standing-policies)
- [x] Search for a feasible step from the cue-onset states reached by the P1b standing policy. The same timed motor sequence completed 125/128 nominal, 69/128 mild pose-only and 59/128 mild pose-and-velocity trials on fresh paired starts. In the pose-and-velocity panel, 74/128 reached the cue quietly and 59 of those completed the step. [P2 motor search from P1b cue-onset states](physical_actors/actors/humanoid/README.md#p2-motor-search-from-p1b-cue-onset-states)
- [x] Fit an observation-based cue residual over the frozen larger-offset P1b checkpoint using fresh nominal demonstrations. On paired validation starts, the fit completed 119/128 nominal, 49/128 mild pose-only and 47/128 mild pose-and-velocity trials, versus 120/128, 14/128 and 9/128 for P2 PPO update 101. The fit passed the nominal gate. Initial stabilization remained the largest loss on varied starts, and the curriculum was unchanged. [P2 cue-residual imitation over P1b](physical_actors/actors/humanoid/README.md#p2-cue-residual-imitation-over-p1b)
- [x] Warm-start the P1b standing base on mild combined resets and replay with the learned cue residual held fixed. At 21 updates, quiet approaches rose from 72/128 to 76/128 on combined starts, but completions fell from 47/128 to 13/128. Neither the 21- nor 50-update checkpoint kept the nominal gate. Retain the original imitation actor. [P1b stabilization continuation for step-and-stop](physical_actors/actors/humanoid/README.md#p1b-stabilization-continuation-for-step-and-stop)
- [x] Confirm the selected one-step actor on the nominal test split. It completed 127 of 128 cued steps and all 128 paired zero-cue trials stayed quiet. Extending its cue to 2.4 s on validation yielded a first landing in all 128 trials and no qualifying second steps. [P2 nominal two-step pilot](physical_actors/actors/humanoid/README.md#p2-nominal-two-step-pilot)
- [x] Implement the nominal two-step objective and replay. A 2.51M-step PPO warm start kept all 128 zero-cue controls quiet and produced 121 first landings, with no qualifying alternating second step. The first landing of the longer-cue baseline put the lead foot 30.4 cm ahead at the median. [P2 nominal two-step pilot](physical_actors/actors/humanoid/README.md#p2-nominal-two-step-pilot)
- [x] Search both steps jointly for a shorter first placement and better load transfer. On 128 fresh nominal starts, the transfer variant sustained load after 127 first landings with a median lead of 15.1 cm. The trailing foot lifted at most 13.5 mm against a 20 mm requirement, and there were no qualifying alternating second steps. [Joint two-step feasibility search](physical_actors/actors/humanoid/README.md#joint-two-step-feasibility-search)
- [x] Diagnose trailing-foot clearance. The trailing motors had torque available and the sole was nearly level at peak lift. The best correction within the current action mapping peaked at 13.4 mm on 128 fresh starts. An offline ablation with a larger knee target cleared 20 mm on 29 starts, but trailing-foot placement limited completion to 1/128. [Trailing-foot clearance diagnostic](physical_actors/actors/humanoid/README.md#trailing-foot-clearance-diagnostic)
- [x] Screen trailing-hip drive and knee release timing with the first step fixed. On 128 fresh paired nominal starts, the later hip drive met the diagnostic travel and relative advance criteria in 81 trials versus 7 for the previous correction. Thirteen also met clearance on the same swing, 10 sustained load on both steps, and 7 completed the full trial versus 0 for the previous correction. All paired zero-cue trials stayed quiet. [P2 trailing-foot placement pilot](physical_actors/actors/humanoid/README.md#p2-trailing-foot-placement-pilot)
- [x] Compare a contact-triggered second swing and post-touchdown ankle braking against the timed correction. On 128 fresh paired CUDA starts the timed correction completed 11 trials, the contact-triggered swing completed 6, and the same swing with braking completed 3. All 128 paired zero-cue starts stayed quiet in each variant. Keep the timed correction as the offline baseline. [P2 contact-triggered second-swing pilot](physical_actors/actors/humanoid/README.md#p2-contact-triggered-second-swing-pilot)
- [x] Test bounded directional knee actions during the cue and re-optimize both steps. On 128 fresh paired CUDA starts the optimized correction completed 81 trials, versus 3 for the timed baseline on the same starts. It loaded both landings in 106 trials, of which 25 missed the final quiet stop. All paired zero-cue trials stayed quiet. The bounded teacher remains below the 80% cued gate. [P2 directional knee feasibility](physical_actors/actors/humanoid/README.md#p2-directional-knee-feasibility)
- [x] Diagnose the stop after the second landing and screen cue-only corrections. Pelvis speed exceeded the limit in all 25 loaded misses. A late ankle pitch correction raised completion from 71 to 90 on 128 fresh paired starts, with all zero-cue controls quiet. Both landings loaded in only 97 trials, below the 103 needed for the cued gate even with perfect settling. [P2 settling after the second landing](physical_actors/actors/humanoid/README.md#p2-settling-after-the-second-landing)
- [x] Diagnose second-step misses and test side selection and first-step travel. In 22 of 31 misses, the early right swing failed only the travel requirement. A late side switch added no qualifying landings on fresh paired starts. An early right hip pulse raised both-loaded trials from 105 to 113 of 128 but lowered full completion from 98 to 91 because fewer trials settled. [P2 first-step travel and trailing-leg selection](physical_actors/actors/humanoid/README.md#p2-first-step-travel-and-trailing-leg-selection)
- [x] Test whether pre-pulse foot motion can select the starts that benefit from the early hip correction. On 128 fresh paired CUDA starts the speed trigger raised trials with both landings loaded from 105 to 115, but completions fell from 99 to 98 as more trials missed the quiet stop. All paired zero-cue trials stayed quiet. Keep the ankle-settling baseline. [P2 selective first-step hip pulse](physical_actors/actors/humanoid/README.md#p2-selective-first-step-hip-pulse)
- [ ] If commanded movement is needed, resume the nominal two-step pilot and evaluate support transfers before extending the cue.

### 4. Disturbance recovery and additional actors

- [x] Run an early, single-seed push-training pilot with a matched no-push continuation. Standard-kick recovery was 70.1% with training pushes and 66.6% without, versus 81.7% for the shared starting policy. [Early push-training pilot](physical_actors/actors/humanoid/README.md#early-push-training-pilot)
- [x] Measure the frozen P1a parent's backward-kick boundary on paired validation starts. At a fixed kick time of four seconds, recovery fell from 100% at 0.25 m/s to 71.2% at 0.275 m/s, 42.0% at 0.30 m/s, and 25.2% at 0.325 m/s. Use that transition to set strengths for any follow-up pilot. [Backward-kick recovery boundary](physical_actors/actors/humanoid/README.md#backward-kick-recovery-boundary)
- [x] Combine collision-screened P1b pose and velocity resets with optional mid-episode P3 standing pushes. Add clean varied-start and combined held-out evaluation with final-second supported recovery. [Training and replay commands](physical_actors/actors/humanoid/README.md#train-recovery-from-varied-starts-and-pushes)
- [x] Run matched single-seed pilots with and without pushes. A fixed PPO learning rate of 0.00001 preserved quiet standing after the default adaptive runs lost it. After 4.9M steps per branch, mild varied-start recovery was 179/256 without pushes and 177/256 with pushes, versus 190/256 for the parent. With the evaluation kick added to mild starts, recovery was 130/256 and 135/256 respectively, versus 159/256 for the parent.
- [x] Establish the paired P3 grid from frozen P1a and clean-start P1b baselines, with matched push-free controls. Across 6,560 CUDA rollouts on 20 paired seeds per cell, P1a was most vulnerable to backward pushes and P1b to forward pushes. The off-balance controls recovered on 11/20 and 12/20 respectively. [P3 paired grid](physical_actors/actors/humanoid/README.md#p3-paired-direction-and-strength-grid)
- [x] Use the paired grid to select an initial P3 band and compare with frozen P1a and matched push-free PPO on independent test trials. The 50-update rear-sector pilot lost 155 and gained zero late nominal recoveries against P1a, passing three of six moderate cells. Retain frozen P1a as the standing-controller baseline for P4a. [P3 rear-sector pilot](physical_actors/actors/humanoid/README.md#p3-rear-sector-training-pilot)
- [x] Implement the P4a handoff and validate per-step floor forces against drop-test momentum on CPU and CUDA. Across 352 matched falls, frozen P1a settled without non-foot contact nine times and reduced pelvis loads among paired landings. Head and chest peak load tails exceeded passive ragdoll. [P4a paired fall baseline](physical_actors/actors/humanoid/README.md#p4a-paired-fall-baseline)
- [x] Run a short P4a protection pilot with separate training, validation and test falls. The selected checkpoint passed five of eight test cells with 58/80 protected landings, tied with frozen P1a in total. Later checkpoints improved the validation head load tail while worsening the chest load tail. [P4a protection pilot](physical_actors/actors/humanoid/README.md#p4a-protection-pilot)
- [x] Diagnose the head-to-chest load shift and compare additive with worst-normalized peak penalties. The final pilot often had a faster-descending chest before hard contact on the validation falls where head peak fell and chest peak rose. In the matched reward experiment, both selected checkpoints protected the same 58/80 fixed test landings and passed four of eight cells, tied with frozen P1a. [P4a impact sequence and peak reward](physical_actors/actors/humanoid/README.md#p4a-impact-sequence-and-peak-reward)
- [x] Test a penalty for fast chest descent near the floor with the same additive pilot budget. On fresh kicks from the held-out test poses, the selected checkpoint protected 49/80 falls compared with 50/80 for additive and 52/80 for frozen P1a. All three passed three of eight cells. The descent and additive policies protected the same 11/20 forward falls. [P4a chest descent pilot](physical_actors/actors/humanoid/README.md#p4a-chest-descent-pilot)
- [x] Pilot bounded corrections to neutral PD after passive handoff. On fresh paired kicks, the selected residual retained 20/20 forward protections and raised the stronger rightward cell from 7/10 to 8/10. The weaker rightward cell stayed at 6/10. Pelvis peak p90 dropped from 13.78 to 10.26 kN on confirmation and was essentially unchanged on validation. [P4a neutral-PD residual pilot](physical_actors/actors/humanoid/README.md#p4a-neutral-pd-residual-pilot)
- [x] Diagnose the weaker rightward misses in paired replay. All four shared neutral-PD and residual misses on confirmation exceeded a head or chest peak limit. The chest was descending at a median of 4.34 and 4.17 m/s at its first hard contact, compared with 1.58 m/s under passive ragdoll on the same starts. Validation showed the same pattern on its four shared misses. [P4a rightward landing diagnosis](physical_actors/actors/humanoid/README.md#p4a-rightward-landing-diagnosis)
- [x] Screen reduced leg motor gains against full neutral PD, then confirm on fresh kicks. Fixed half gains and a controller that selects half gains on measured lateral motion protected 20/20 rightward falls on confirmation versus 11/20 for full neutral PD. Both passed all eight cells and preserved the forward protection counts. Fixed three-quarter gains passed all eight cells on validation and confirmation. This meets the P4a pilot gate for the screened Walking starts. [P4a leg motor gain screen](physical_actors/actors/humanoid/README.md#p4a-leg-motor-gain-screen)
- [x] Build the P4b settled-state buffer from paired P4a falls and relaxed-motor drops. The CUDA bank contains 10,200 reset-checked starts across disjoint training, validation and test sources, with balanced prone, supine and lateral counts within each split. [P4b settled-state reset bank](physical_actors/actors/humanoid/README.md#p4b-settled-state-reset-bank)
- [x] Implement the P4b get-up task and standing-hold evaluator. On 72 paired validation starts, passive and neutral PD achieved no standing holds. On replicated nominal upright starts, neutral PD passed all 72 holds and earned more reward. [P4b get-up pilot](physical_actors/actors/humanoid/README.md#p4b-get-up-pilot)
- [x] Run a seed-43 PPO pilot for 368,640 control transitions. All saved checkpoints produced zero validation holds. The checkpoint selected by validation return achieved zero holds across all 900 held-out starts, tied with passive and neutral PD. [P4b get-up pilot](physical_actors/actors/humanoid/README.md#p4b-get-up-pilot)
- [x] Pilot a reset curriculum from `Standing Up.fbx`. The collision and fit screen accepted 100/183 retargeted poses, with a gap between the seated and near-standing starts. After 983,040 CUDA training transitions, the final checkpoint held standing on 0/100 clip starts and 0/72 settled validation starts. [P4b animation reset curriculum](physical_actors/actors/humanoid/README.md#p4b-animation-reset-curriculum)
- [x] Screen `Standing Up 2.fbx`. The CPU screen accepted 17/51 poses, with none between 60% and 90% of nominal pelvis height. Refitting the ankles accepted the same frame IDs and left a gap from 59.6% to 89.0%. Each accepted pose in the original screen had 11 to 20 hinges outside the policy target range. [Second standing-up clip screen](physical_actors/actors/humanoid/README.md#second-standing-up-clip-screen)
- [x] Compare motor-only crouch depth under the current and wider hip and knee targets. The deepest successful rise began at 96.9% versus 86.8% of nominal pelvis height. Three middle-height poses replayed successfully from rest with wider targets and all three fell under the current targets. Add the three poses to a separate experimental training bank for the wider targets. [P4b motor-only crouch probe](physical_actors/actors/humanoid/README.md#p4b-motor-only-crouch-probe)
- [x] Add an opt-in wider action mapping for get-up and replay the three crouches with small pose and velocity perturbations. The scripted controller recovered on 8/24, 15/24 and 24/24 moving starts. Only the shallowest crouch met the imitation gate, so the imitation pilot was deferred. [P4b wider get-up targets](physical_actors/actors/humanoid/README.md#p4b-wider-get-up-targets)
- [x] Compare three fore-aft feedback gains on matched crouch starts and confirm the best on fresh perturbations. Gain 4.0 passed all screening groups. On confirmation, the deepest crouch held standing on 17/24 moving starts, one short of the imitation gate. [P4b crouch feedback gain comparison](physical_actors/actors/humanoid/README.md#p4b-crouch-feedback-gain-comparison)
- [x] Diagnose the deepest crouch's misses and test a wider positive ankle pitch target. The experimental mapping rescued all seven original moving misses and passed 147/147 fresh crouch starts. This meets the scripted demonstration gate for the three crouches. [P4b crouch ankle pitch range](physical_actors/actors/humanoid/README.md#p4b-crouch-ankle-pitch-range)
- [x] Checkpoint the wider ankle mapping and fit a policy to scripted crouch rises. On 144 fresh perturbations and three repeated nominal starts, the scripted controller held standing in every trial. The imitation policy and neutral PD achieved zero holds. [P4b crouch imitation pilot](physical_actors/actors/humanoid/README.md#p4b-crouch-imitation-pilot)
- [x] Diagnose the frozen crouch policy on paired replays. At 0.05 s median action RMSE was 0.0063 on scripted states and 0.269 on learned states. Masking feedback from 18 motors the demonstrations kept neutral reduced early error but produced 0/147 holds. Keeping those motors at neutral yielded 10/147 holds. [P4b crouch imitation replay diagnosis](physical_actors/actors/humanoid/README.md#p4b-crouch-imitation-replay-diagnosis)
- [x] Refit crouch imitation with more reset and early-step examples and scripted labels from learner-visited states. On fresh paired starts, the scripted controller held standing in 147/147 trials and the original actor with 18 motors kept neutral held in 6/147. Both refits reduced early action error but had zero qualifying standing steps. [P4b crouch imitation refit](physical_actors/actors/humanoid/README.md#p4b-crouch-imitation-refit)
- [x] Measure recovery with paired scripted handoffs. Both refits passed the gate with scripted control from 0.50 s, then failed it at 0.55 s. Restarting the scripted rise phase improved recovery at 0.60 s, but neither refit cleared the gate with that handoff. [P4b crouch handoff replay](physical_actors/actors/humanoid/README.md#p4b-crouch-handoff-replay)
- [x] Collect scripted labels on refit trajectories through step 30 (0.50 s). On fresh paired starts, the full and neutral-motor refits held standing on 41/147 and 116/147 trials. The neutral-motor refit missed the deepest nominal start and recovered 15/24 in its pose-only group, below the 18/24 gate. [P4b extended crouch imitation refit](physical_actors/actors/humanoid/README.md#p4b-extended-crouch-imitation-refit)
- [x] Replay the extended neutral-motor refit with early and late scripted handoffs. The deepest nominal start recovered at step 8 (0.133 s) and missed at step 12 (0.20 s). All nine deepest pose-only misses recovered at step 12, and five still recovered at step 30. [P4b extended refit handoffs](physical_actors/actors/humanoid/README.md#p4b-extended-refit-handoffs)
- [ ] Collect targeted scripted corrections on new training rollouts of the deepest crouch. Prioritize the first eight steps for the nominal start and the first twelve for pose-only starts. Retain the broader corpus and test the neutral-motor refit autonomously on fresh perturbations. Keep deeper starts and PPO paused until a learned actor passes the crouch gate.
- [ ] Reach the P4b standing-hold target on held-out prone, supine and lateral starts.
- [ ] Extract reusable actor and task interfaces and validate them on a second morphology (P5), without assuming an upright biped.

## 12. Risks and open questions

- **Rig mismatch:** joint count N, scale, mass and axes are unknown until the GLB is inspected. All tables here assume a human-scale rig with about 26 DoF.
- **Joint model:** hinge decomposition versus spherical joints depends on Genesis PD support.
- **PD stability:** gains, `dt` and distal inertias may need tuning or explicit PD with caution.
- **Contact measurements:** net contact force samples may miss impacts at 60 Hz control; validate before any protection claim.
- **Version drift:** Genesis and RSL-RL APIs and observation-group formats change between releases; pin versions per run.
- **Reward hacking:** the 7.7 tests catch the obvious cases; always watch rollouts as well as curves.
- **Budget realism:** env-step budgets are planning estimates; revise after measuring throughput and the first baseline.
