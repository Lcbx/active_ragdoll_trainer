# Active ragdoll training plan

Train a humanoid that takes over a moving pose, regains balance when it can,
and braces or lands with controlled loads when it falls. A recovery can use
zero, one, or several steps. A brief brace followed by a return to foot
support also counts. The first milestone is recovery from moving handoffs
and kicks on flat ground. Rising from a settled fall comes later.
Commanded walking, clip tracking, terrain, a second morphology, and
synchronized report playback are optional extensions.

The actor has a free root and moves through simulated joint motors.
State writes are for initialization and resets. During autonomous
rollouts, the policy responds to the current state without clip phase,
scripted steps, root assistance, or advance disturbance information.

## Results so far

Fresh standing training uses the MimicKit AMP humanoid in Genesis. It has
28 hinges with ankle yaw and separate hand contact bodies. Start a fresh
checkpoint lineage and generate handoff states on this rig. The experiments
below used the earlier provisional rig. See the [humanoid README](physical_actors/actors/humanoid/README.md#mimickit-amp-humanoid)
for the asset source, training commands, and migration details.

- **Rig and training.** The provisional 13-body, 26-hinge rig runs in
  Genesis with batched RSL-RL PPO and deterministic replay. Joint-response,
  subset-reset, and drop-test probes are available. Visual alignment,
  anatomical joint axes, and contacts across the full motion range still
  need validation. [Physical model](physical_actors/actors/humanoid/README.md#provisional-physical-model)
- **Standing and pushes.** Frozen P1a (`model_149`) survived 1,000/1,000
  nominal trials and recovered from 205/256 standard kicks on the paired
  panel. The clean-start P1b checkpoint improved mild pose-and-velocity
  recovery from 190 to 197/256 and recovered from 183/256 standard kicks.
  Keep both as baselines. P3 measured direction-dependent recovery
  boundaries, and push-training pilots fell short of P1a.
  [P1a results](physical_actors/actors/humanoid/README.md#p1a-learned-standing),
  [P1b results](physical_actors/actors/humanoid/README.md#p1b-ppo-from-scratch-with-varied-starts),
  [P3 paired grid](physical_actors/actors/humanoid/README.md#p3-paired-direction-and-strength-grid)
- <a id="73-command-following-p2"></a>**Cued stepping.** A brief forward
  cue with paired zero-cue trials produced a learned one-step controller
  that completed 127/128 nominal trials and stayed quiet on all 128
  controls. The best scripted two-step diagnostic completed 99/128.
  This establishes that the rig can transfer support.
  [One-step pilot](physical_actors/actors/humanoid/README.md#p2-nominal-two-step-pilot),
  [Two-step diagnostic](physical_actors/actors/humanoid/README.md#p2-selective-first-step-hip-pulse)
- **Fall protection.** The passive-to-active handoff and per-physics-step
  load measurements are implemented. P1a settled without non-foot
  contact on 9/352 original falls. Half leg gains protected 76/80 later
  confirmation landings and passed all eight test cells on screened
  Walking poses. Use that controller as the protection baseline.
  [Fall baseline](physical_actors/actors/humanoid/README.md#p4a-paired-fall-baseline),
  [Leg gain screen](physical_actors/actors/humanoid/README.md#p4a-leg-motor-gain-screen)
- **Get-up.** The evaluator and screened start banks are ready. The PPO
  pilot achieved 0/900 holds from settled fallen starts. With wider
  motor targets, a scripted teacher held standing on 147/147 crouch
  starts and the best crouch refit held on 116/147. Learn the deepest
  crouch reliably before progressing to floor starts.
  [Get-up pilot](physical_actors/actors/humanoid/README.md#p4b-get-up-pilot),
  [Crouch refit](physical_actors/actors/humanoid/README.md#p4b-extended-crouch-imitation-refit)

## Curriculum

### 1. Establish the moving-handoff benchmark

The CPU development panel ran 55 handoffs across all five baselines.
Each pair matched exactly in pose and velocity at takeover. P1a and P1b
recovered on 13 and 14 trials, respectively. P1a completed load-bearing
steps on three of its recoveries. Motor-only corrections with a
load-bearing step saved three of four selected P1a failures with the
original target range and all four with wider leg targets. Frozen
wider-range corrections saved three P1a misses with steps on 20
reserved variations. Loaded sliding calibration matched coefficients
of 0.6, 1.0, and 1.25. On both CPU and GPU the wider-range corrections
recovered on 13 of 24 starts at 1.0 and 9 at 1.25, with more slip per
loaded foot-second at 1.25. Keep the native 1.0 floor for the first
recovery pilot and retain 0.6 and 1.25 as robustness checks.
The frozen motor-action test panel adds 24 starts from turns, reaches,
and transitions through single support, generated independently of the
Walking reference. P1a and P1b recovered on 20 and 22 starts. The
difference came from two single-support transitions. Neither recorded a
load-bearing recovery step on this panel. Reserve it for final evaluation.
[Moving-handoff benchmark](physical_actors/actors/humanoid/README.md#moving-handoff-development-panel)
[Motor-driven stepping witness](physical_actors/actors/humanoid/README.md#motor-driven-stepping-witness)
[Moving-handoff friction sweep](physical_actors/actors/humanoid/README.md#moving-handoff-friction-sweep)
[Held-out motor-action handoffs](physical_actors/actors/humanoid/README.md#held-out-motor-action-handoffs)

Extend the existing kick grid and fall handoff. Include quiet controls,
low-speed off-balance starts, single support, moving action poses, and
air-to-ground starts at several takeover times. Screen joint limits and
collision clearances. Use retargeted clips for initialization or generate
starts through simulation. Record the full root and joint poses and
velocities, disturbance and passive duration. Preserve that state at
takeover and initialize PD targets to the current hinge angles.

- Replay identical handoffs for frozen P1a, clean-start P1b, passive,
  neutral PD, and half-leg-gain PD. Use a motor-only diagnostic to show
  that stepping saves some starts beyond P1a's measured boundary.
- Measure sole slip, target clipping, and torque saturation separately.
  If a target range limits support or bracing, test wider asymmetric
  ranges with the existing torque caps. P1a's knee and elbow targets
  extend only 0.045 and 0.05 rad from neutral, respectively.
- Calibrate friction with a loaded slip test. Compare effective
  coefficients near 0.6, 1.0, and 1.25, varying friction separately from
  leg gains. Genesis takes the larger coefficient of the two contacting
  geometries. Check both foot traction and torso or forearm landing loads.

**Advance when** paired handoffs reproduce the same starting state and the
benchmark includes moderately difficult starts that a motor-driven step can save.

### 2. Learn recovery from moderate disturbances

The first warm-start PPO pilot kept P1a's observations, motor targets,
and native floor. After 100 updates it recovered on 3 of 18 later
takeovers, compared with 2 for each standing baseline. It retained both
baseline recoveries and all 128 quiet-standing trials. None of its
validation recoveries included a load-bearing step.
[Original-observation pilot](physical_actors/actors/humanoid/README.md#moving-handoff-ppo-with-the-original-observations)

At the same budget, adding contact and ground-relative inputs recovered
on 2 of 18 later handoffs and held all 128 quiet starts. Both pilots
recovered on the same 5 of 19 earlier handoffs. Only the
original-observation pilot had a stepping recovery there.
[Contact and ground observation pilot](physical_actors/actors/humanoid/README.md#moving-handoff-ppo-with-contact-and-ground-observations)

With limb positions and velocities, the matched pilot recovered on 3 of
18 later handoffs and held all 128 quiet starts. It recovered from one
moving Walking pose and lost the original pilot's right-kick recovery.
Both pilots recovered with a load-bearing step on the same earlier
forward kick and had no stepping recovery on the later panel.
[Limb observation pilot](physical_actors/actors/humanoid/README.md#moving-handoff-ppo-with-limb-observations)

Widening the leg targets with the existing torque caps gave the frozen
P1a weights one stepping recovery on the later panel and 3 of 18 upright
recoveries. After PPO, the same kick still produced a stepping recovery,
and overall recovery dropped to 2 of 18. Both wide policies retained
all 128 quiet starts. The subsequent stepping experiments use this
wider mapping.
[Wider leg-target pilot](physical_actors/actors/humanoid/README.md#moving-handoff-ppo-with-wider-leg-targets)

The motor-verified bank adds 21 starts across four kick directions, both
support legs, and four Walking poses at the 2- and 8-tick takeovers. On
each start, the frozen parent failed and bounded motor corrections
produced a load-bearing step and a sustained upright hold. The optional
pool takes 25% of resets and quiet starts retain 25%.
[Motor-verified training handoffs](physical_actors/actors/humanoid/README.md#motor-verified-step-training-handoffs)

At the matched budget, the new reset mix improved later upright recovery
to 4 of 18, compared with 2 for wider-leg PPO and 3 for original PPO.
It retained all 128 quiet starts and made no qualifying step on the
later panel. Keep it as the upright-recovery reference. The Stage 2
stepping criterion remains open.
[Step-bank PPO pilot](physical_actors/actors/humanoid/README.md#moving-handoff-ppo-with-motor-verified-step-starts)

Imitation with one refit on learner states made qualifying steps in
4 of 18 later trials and held all 128 quiet starts. It achieved no final
upright hold on the later panel and no stepping recovery on the 21
training starts. Step-bank PPO remains the upright-recovery reference.
[Step imitation pilot](physical_actors/actors/humanoid/README.md#moving-handoff-imitation-of-verified-steps)

The post-step diagnostic found four eligible learner states on the
training bank. From the refit's Walking frame 12 state, frozen P1a and
step-bank PPO finished upright, while imitation timed out. The other
three states had no strict save in the paired trials or the bounded
motor search.
[Post-step stabilization](physical_actors/actors/humanoid/README.md#post-step-stabilization-on-learner-states)

On the MimicKit rig, the selected standing checkpoint survived all 1,000
nominal test trials and held quiet foot support through the last second
on 790. The motor search verified 19 step-to-hold saves on 24
forward and lateral training kicks where the standing checkpoint alone
recorded one recovery. Replaying the same corrections with the original
target bounds preserved six stepping saves. Contact measurements support
keeping the existing colliders, gains, and effective floor friction of 1.0
for the next pilot.
[AMP standing and step feasibility](physical_actors/actors/humanoid/README.md#amp-standing-and-step-feasibility)

The AMP phase pilot verified 26 reset states during swing, touchdown,
and early load transfer. In matched PPO runs, the phase curriculum
produced a load-bearing step on 13 of 24 validation kicks at the final
checkpoint, compared with 12 for full starts and 8 for the standing
baseline. Neither final checkpoint held quietly after a kick or on any
of 64 quiet-standing starts. Keep the standing checkpoint and reserve
the 24-start action panel for a candidate that passes validation.
[AMP phase pilot](physical_actors/actors/humanoid/README.md#amp-recovery-step-phase-pilot)

The touchdown imitation pilot replayed all 18 motor demonstrations.
Its best fit stepped and held on one of 24 validation kicks and kept
8 of 64 quiet holds, down from 51 for the expanded warm start.
[AMP settling pilot](physical_actors/actors/humanoid/README.md#amp-touchdown-settling-pilot)

The narrow-target AMP standing actor produced 12 qualifying touchdowns
on 48 training kicks. Bounded motor corrections restored quiet foot
support on five starts during CPU replay across two training headings.
The fitted residual reproduced none of these saves and recorded zero
step-and-hold validation kicks. It retained 4 of 64 nominal holds
against 49 for the frozen standing actor. Keep the standing checkpoint
and leave the action panel reserved. The gate enabled in the first
second on all nominal trials. A support-transition gate enabled on
zero of 64 training-only quiet starts and caught all 19 eligible
load-bearing touchdowns on the 48 training kicks. Four additional
triggers did not sustain load. A separate oblique sweep verified nine
more motor corrections. All 14 selected corrections recovered with a
step when replayed from the original kick starts, using the first
trigger and a bounded correction window.
[Live-touchdown residual](physical_actors/actors/humanoid/README.md#amp-residual-from-live-touchdowns)
[Support-transition gate](physical_actors/actors/humanoid/README.md#amp-support-transition-gate)

With equal motor limits and search budgets, the CPU replays held on
24 of 24 training handoffs with corrections from takeover, 11 of 24
when corrections waited for touchdown, and 3 of 24 with the frozen
standing policy. Eight takeover holds included a load-bearing step.
Of the 13 starts recovered only by takeover corrections, 11 never
reached the touchdown trigger and two took a loaded step without
settling. This supports training from full handoffs. The corrections
were searched for each start and measure motor feasibility on this panel.
[Paired correction timing](physical_actors/actors/humanoid/README.md#amp-correction-timing-from-complete-handoffs)

The full-handoff imitation pilot added contact, clearance, and limb motion
inputs while retaining the warm start's validation results. All 24 recorded
corrections replayed. The short fits improved foot-only holds on unseen kicks
from 2 to at most 6 of 24. Across all four fits, zero qualifying steps led to a
hold. The best fit for quiet standing retained 39 of 64 holds, down from 49.
Keep the frozen standing checkpoint and the reserved action panel.
[Full-handoff imitation](physical_actors/actors/humanoid/README.md#amp-full-handoff-imitation-pilot)

Relabeling learner states produced CPU-verified step-and-holds from 25 of
26 training branch points. A one-epoch refit stepped into a hold on
two validation kick headings, with 7 of 24 total foot-only holds. Quiet
standing dropped to 30 of 64, and the longer refits recovered at most
36 of 64 quiet starts. Keep the frozen standing actor as the default.
[Learner-state imitation](physical_actors/actors/humanoid/README.md#amp-imitation-on-learner-states)

The bounded correction kept the standing weights frozen and improved
training to 8 of 24 step-and-holds. The fitted checkpoints reached at
most one validation heading with a step-and-hold and at most 38 of 64
quiet holds. The frozen actor held 49 of 64 quiet starts. Keep it as
the default and leave the reserved action panel unopened.
[Bounded recovery correction](physical_actors/actors/humanoid/README.md#amp-bounded-recovery-correction)

A training-only support gate sweep found no setting that retained early
warning for all eight verified steps while keeping substantial activation
below 20% of early quiet-settling ticks. The quietest setting that warned
on all eight activated on 55% of those ticks. Keep the standing checkpoint.
[Support gate calibration](physical_actors/actors/humanoid/README.md#amp-support-gate-calibration)

Removing the first control tick of the saved corrections reduced strict
training holds from 24 to 16. Four of the eight original stepping cases
retained a step with the same foot and a hold. Outcomes varied across
later delays, so the sweep does not establish a single intervention
deadline. [Delayed corrections](physical_actors/actors/humanoid/README.md#amp-delayed-corrections)

Whole-body motion and momentum thresholds were compared on the same
training starts. A tuned two-signal gate triggered during all eight
stepping windows and on 20% of early quiet-hold ticks, but applying it
to the saved corrections produced only seven holds and no stepping holds.
The onset result alone is insufficient to justify a policy refit.
[Whole-body gate diagnostic](physical_actors/actors/humanoid/README.md#amp-whole-body-gate-diagnostic)

Keeping that trigger active for at least 18 control ticks improved the
saved-correction replay to 14 holds and nine stepping holds. However, the
same gate degraded the learned correction and triggered on every quiet
training start. These are training-only results, not a deployable policy.
[Correction continuity](physical_actors/actors/humanoid/README.md#amp-correction-continuity)

A training-only comparison varied the quiet share of imitation examples
between 25%, 50%, and 75%, while retaining all recovery pools. Each mix
produced some training stepping holds, but selected checkpoints held only
19–26 of 64 additional quiet headings, versus 47 for the standing actor.
Changing the example mix alone did not preserve quiet standing. This did
not test alternating PPO episodes.
[Scenario mix pilot](physical_actors/actors/humanoid/README.md#amp-scenario-mix-pilot)

Longer imitation fits produced some training stepping holds but did not
preserve quiet standing. A 300-update mixed-scenario PPO run also lost
quiet and recovery holds after its early checkpoints. Both gates reacted
to the initial quiet-settling transient. More training on these objectives
alone has not resolved the tradeoff.
[Longer training screen](physical_actors/actors/humanoid/README.md#amp-longer-training-screen)

A recovery-only curriculum excludes quiet resets and adds modest airborne
starts. Its selected PPO checkpoint held 15/48 separate validation drops,
versus 4/48 for the warm start, but produced no step-and-holds on 24
validation kicks. A separate imitation fit without quiet examples held
4/24 validation kicks (3 with steps) and 16/48 validation drops (7 with
steps). These are single-seed validation results, not evidence of hard-fall
protection or settled get-up. On 24 held-out action poses, both the selected
correction and its parent achieved 6 foot-only recoveries, while the
correction had 13 settled landings versus 6 for its parent. Longer PPO
training lost stable holds.
[Recovery-only curriculum](physical_actors/actors/humanoid/README.md#recovery-only-curriculum-seed-43)

A moving-pose-weighted imitation fit improved the selected checkpoint's
validation holds to 6/24 action poses, 9/24 kicks, and 17/48 upright
drops; the earlier correction held 3, 4, and 16 respectively. On a new
24-case action test, the selected and earlier checkpoints held 7 and 6,
each with one stepping hold. The cases differed, so this is not strong
evidence of a general action-pose improvement. Only five verified
moving-pose demonstrations contained steps, and the correction gate was
fully closed on 24% of moving-pose demonstration samples. The next priority
is more diverse verified moving-pose corrections and a gate that can express
them, while retaining kick and drop stepping behavior; avoid tuning on this
now-consumed action test.
[Moving-pose-weighted pilot](physical_actors/actors/humanoid/README.md#moving-pose-weighted-pilot-seed-44)

A gate-floor experiment and 24 additional motor-generated training actions
did not improve the overall validation tradeoff. The added cases yielded four
verified stepping demonstrations, but their imitation checkpoints still lost
holds with longer fitting. The best existing seed-44 checkpoint remains the
comparison candidate. Next, collect more diverse *step-producing* corrections,
including airborne starts, and address the instability of imitation before
using a new untouched test panel for confirmation.
[Expanded action and gate pilot](physical_actors/actors/humanoid/README.md#expanded-action-and-gate-pilot-seed-45)

Previously generated frozen starts contain only the last foot-load sample;
their replay observations do not reproduce the averaged, full-body contact
history used by live handoffs. Treat earlier imitation and frozen-start
comparisons as provisional. Newly generated panels save mean ground forces
and per-body contact flags over the final control interval. Rebuild training
and validation panels and revalidate the candidates before drawing conclusions.
On 24 regenerated validation kicks, the seed-43 and seed-44 correction
checkpoints achieved 2 and 3 strict holds respectively, neither with a
scored step. Earlier foot-only snapshot replays reported 4 and 9 holds;
the corrected results do not confirm those apparent gains. On 48 regenerated
upright drops they held 16 and 17 cases, with seven stepping holds each,
matching their earlier drop counts. These are validation panels, not a
held-out test or a complete scenario assessment.
The tilted-fall generator adds separate train and validation starts with a
rotated neutral pose, initial angular velocity, horizontal motion, and a
passive falling interval. Reset collisions and joint limits are checked,
and the full contact observation is recorded at takeover. These are still
synthetic starts, not examples of arbitrary action poses or complete falls.
On 24 harder validation starts both existing correction candidates failed
to hold; on 24 moderate validation starts they held one and zero cases.
Adding 13 verified moderate fall demonstrations improved validation kicks
at one checkpoint but reduced drop holds; later checkpoints recovered one
tilted case while losing action-pose holds. The pilot did not produce an
overall replacement. A moving-limb fall pilot used six CPU-verified takeover
demonstrations and a separate fall sampling pool. The strongest early fit
improved kick holds but reduced upright-drop stepping holds, and all fits held
at most one moderate tilted validation start. A separate moving-limb fall
validation panel gave both the existing and early fall-weighted candidate
two strict holds in 24 cases, with one and two stepping holds respectively;
21 cases were recovered by neither. An expanded, distinct training panel
yielded seven CPU-verified takeover holds, four with steps. Combining these
with the previous six verified moving-fall examples and training with 12.5%
or 25% fall sampling did not produce an overall replacement. One checkpoint
held three of 24 moving falls, all with steps, but only six of 24 action poses
and 11 of 48 upright drops, versus ten and 17 for the existing comparison
candidate. Another held eight of 24 kicks, three with steps, but seven action
poses and eight drops. Preserve the earlier candidates and investigate how to
retain action-pose and drop performance while improving fall recovery before
consuming a new test panel.
[Combined fall pilot](physical_actors/actors/humanoid/README.md#combined-moving-fall-demonstrations-seed-44)
The legacy get-up and animation-reference
pipelines still target the older rig and require an AMP retrofit for stages
3 and 4.

1. Train on kicked, moving-pose, stepping, and airborne starts, with no
   quiet-standing reset pool. Measure quiet behavior as a diagnostic only.
   The recovery training CLI defaults to this curriculum and requires a
   compatible fall-containing bank and verified step bank. Use
   `--include-quiet` only to reproduce the legacy mixed curriculum.
   Evaluate the actual learned controller on training starts before selecting
   checkpoints for separate validation kicks and falls.
2. Improve the strongest recovery candidate. Reward
   progress toward a sustained upright, slow, foot-supported hold.
   Allow crouch, arm swing, and support changes. Emphasize pose and
   stillness rewards near the hold and use small costs for slip, jitter,
   and high loads. Evaluate recovery with zero, one, or several steps.
   Use center of mass motion, foot support geometry, and centroidal
   angular momentum as critic features and diagnostics as needed.

**Advance when** the policy improves on paired held-out moderate starts
against the standing baselines and demonstrates load-bearing steps where
needed. Then widen directions, motion,
disturbance strengths, and takeover times while keeping earlier starts in
the training mix and regression suite.

### 3. Add protection on harder falls

Introduce later handoffs and higher-energy falls. Preserve the recovery
reward for returns to foot support. Allow bracing contacts and penalize
high head and chest loads during falls. Score foot-only recovery, recovery
after a brace, protected settlement, and failed landings separately.
Measure contact order and both head and chest load tails. Integrate force
over physics steps and validate with a drop test when reporting impulse.

**Advance when** the policy matches or improves on half-leg-gain protection
on paired harder falls and retains the earlier recovery gains.

### 4. Learn to rise from settled falls

Resume the deepest crouch refit with targeted early corrections and the
existing broader crouch data. Once the learned actor holds from all tested
crouch groups, progress to the screened prone, supine, and lateral starts.
Reward progress to upright foot support and the sustained quiet hold.
After validating get-up by posture, replay the full sequence from moving
takeover through fall, settlement, and rise.

**Advance when** the actor meets the standing-hold target on held-out
starts for each fallen posture and retains the earlier skills.

## Shared evaluation

- Use deterministic mean actions and paired conditions. Split by source
  clip or sequence where possible and reserve distinct trial seeds and
  perturbation directions, strengths, and timings. Select checkpoints on
  validation and reserve test trials for confirmation.
- `python -m physical_actors.eval.frozen_recovery --panel PANEL --split val
  --checkpoint MODEL --output REPORT` scores saved kick, action, or airborne
  starts with the same hold, step and failure criteria. Reports identify
  legacy foot-only starts. This frozen-state replay complements the live
  passive-prefix evaluator; the latter verifies the full handoff trajectory.
  Generate the separate mild-drop validation panel with `python -m
  physical_actors.eval.handoff_actions --validation-falls --backend cpu
  --output PANEL`. These upright drops are not a tumbling-fall benchmark.
- Start with a quiet hold of one second with foot support, pelvis speed
  under 0.1 m/s, and torso tilt under 5 degrees throughout. Set the trial
  horizon and target per scenario in advance. Use 80% as the initial
  success target for each declared moderate recovery, protection, and
  get-up group. Report failures, timeouts, invalid actions, and simulator
  faults separately.
- Report recovery time, zero/one/multiple load-bearing steps, slip,
  actuator limits, and peak and upper-tail contact loads by scenario.
  Compare training variants at matched budgets and verify findings over
  multiple seeds. Log per-term rewards and inspect typical and worst
  cases in the [live task viewer](physical_actors/actors/humanoid/README.md#live-task-viewer).
  Tie report replay to its saved reset data and controller settings.

## Implementation notes

- The starting contract uses 120 Hz physics and 60 Hz control. P1a
  observes 92 values including pelvis motion and gravity, hinge angles and
  velocities, previous actions, two foot-contact flags, and three zero
  command slots. Its ELU MLP uses widths 512, 256, and 128 with observation
  normalization. It outputs 26 clipped PD position offsets around
  neutral, with joint limits and torque caps. The critic also sees
  pelvis height, world velocity, foot forces, and all body contact flags.
  Current get-up contracts expose body contact flags to the actor.
- Keep rig definitions in `actors/`, simulation and reset logic in
  `envs/`, task settings in `tasks/`, and clip data in `refs/`.
  Keep training, evaluation, and playback in `train/`, `eval/`,
  and `view/`. Use ordered semantic names for links and joints.
- Save the rig identity, action and observation ordering, units, scales,
  timing, resolved config, seeds, versions, and budget with each run.
  Reset only selected environments and clear their buffers. Keep
  time-limit truncations distinct from failure terminations.
- Use short PPO pilots to check reward behavior and throughput before
  committing longer runs. Keep clean evaluation while introducing
  calibrated observation noise and physical randomization separately.
  The rig, solver settings, and training budget need validation as the
  curriculum progresses.

## Research references

- Link-space observations, PD targets, and reactive stepping.
  [DeepMimic](https://arxiv.org/abs/1804.02717),
  [Atalante reactive stepping](https://arxiv.org/abs/2203.01148),
  [Whole-body push recovery](https://arxiv.org/abs/2104.14534)
- Support geometry, critic features, and landing contact sequence.
  [Capture-point analysis](https://www.ambarish.com/paper/Pratt_Goswami_Humanoids2006.pdf),
  [Balance-informed recovery](https://arxiv.org/abs/2603.08619),
  [Falling and Landing Motion Control](https://faculty.cc.gatech.edu/~sha9/projects/ha2012flm/index.html)
