# Humanoid actor

## MimicKit AMP humanoid

Fresh runs of `physical_actors.train.standing` use `mimickit_amp`.
The source is the [MimicKit humanoid MJCF](https://github.com/xbpeng/MimicKit/blob/a2c41528c2a34b638611f6c618e4a59f0e151179/data/assets/humanoid/humanoid.xml)
at commit `a2c41528`, vendored with its [Apache 2.0 license](mimickit/LICENSE).
The adapter preserves the body layout, collider dimensions, densities,
joint ranges, and armature. It converts the source frame to +Z up, +Y
forward, +X right, assigns semantic joint and link names, and sets a
near-straight standing pose with the arms down. Source actuator limits
and stiffness/damping values are supplied to Genesis as capped position
PD parameters. Genesis raises the source contact time constant from 0.015 s
to 0.01667 s at the current 120 Hz physics rate.

The actor has a free root, 15 links, 18 collision shapes, and 28 motors.
Genesis reports a mass of 50.05 kg, a collision-free standing reset, and
sliding friction coefficients of 1.0 at both feet and the floor.
Its feet are 17.7 × 9 × 5.5 cm boxes with ankle pitch, roll, and yaw.
The hands are fixed spherical colliders. The policy has 98 base actor
inputs and 28 PD target outputs at 60 Hz. Existing checkpoints select
their recorded rig automatically for replay, resume, and warm start.
Use `--rig humanoid_v0` on fresh commands below that reproduce earlier
experiments. The old Walking and get-up banks belong to that rig.

Generate quiet, kick, and motor-driven action starts directly on the
MimicKit rig for the first recovery pilot. The training archive records
the full physics state at takeover, rig identity, and foot loads. The
CPU integration run produced 74 starts across all four reset pools and
completed one PPO update for both standing and recovery. These runs
verify the pipeline. The [standing and step feasibility pilot](#amp-standing-and-step-feasibility)
below measures quiet holds and motor-driven recovery.
AMP always uses directional PD offsets. The legacy `--directional-action-scale`
flag has no effect on its checkpoint contract.

### Recovery-only curriculum (seed 43)

The `--disturbed-only` recovery option removes quiet resets and requires a
verified step bank and a training bank generated with `--include-falls`.
Its reset weights are 25% kicks, 15% moving poses, 10% single support,
20% airborne starts, and 30% verified steps. With a phase bank, half of
the step share uses verified swing, touchdown, and load-transfer states.
Airborne starts are upright actors lifted 8 or 16 cm with a small horizontal
velocity. They do not represent tumbling, bracing, or settled falls. The
reward still requires a sustained, upright, foot-supported hold and ends
episodes at the existing fall limits.

```powershell
python -m physical_actors.eval.handoff_actions --training --include-falls --backend cpu --output build/amp-disturbed-bank-43.json
python -m physical_actors.train.recovery --backend gpu --seed 43 --envs 2048 --iterations 300 --warm-start build/amp-quiet-ppo-8144/model_100.pt --development build/amp-disturbed-bank-43.json --step-bank build/amp-step-ppo-8144/step-report.json --phase-bank build/amp-phase-pilot/phases.json --wide-leg-targets --recovery-observations --limb-observations --disturbed-only --output build/amp-disturbed-ppo-43
```

On 24 training handoffs, update 50 achieved 4 holds including 2 steps,
and on 24 training drops it achieved 7 holds. Update 100 and update 200
made more detected steps but achieved no holds on either training set.
For a separate 24-kick validation panel and 48 airborne validation starts
(new directions, timings, heights, and speeds), update 50 held 2 kicks
and 15 drops; its warm start held 2 kicks and 4 drops. The drop panel
contains repeated combinations, not 48 independent perturbation types.

A separate correction-head imitation fit sampled no quiet labels and used
verified recovery demonstrations, without airborne examples. Its 80-epoch
checkpoint `build/amp-disturbed-imitation-43/model_80.pt` achieved 4
holds on validation kicks (3 with load-bearing steps) and 16 on validation
drops (7 with steps). The wider-target PPO warm start achieved 2 and 4,
respectively; the correction head's exact frozen parent achieved 4 kick
holds (none with steps) and 6 drop holds (1 with a step). The correction
head therefore improved stepping and drop holds, while matching its parent
on total kick holds. Both experiments used a single seed. These validation results
are promising but do not establish hard-fall protection or settled get-up.
On the separate 24-case motor-action test panel, both the selected correction
and its parent achieved 6 foot-only recoveries, including one with a step.
The correction ended in a settled landing on 13 cases versus 6 for its parent;
this is an important regression on these previously unseen action poses.
The paired report is `build/amp-disturbed-imitation-43/action-test.json`.

```powershell
python -m physical_actors.actors.humanoid.smoke --backend cpu
python -m physical_actors.train.standing build/amp-standing --backend gpu --envs 4096 --iterations 150 --seed 0
python -m physical_actors.eval.handoff_actions --training --output build/amp-recovery-train.json
python -m physical_actors.train.recovery --backend gpu --warm-start build/amp-standing/model_100.pt --development build/amp-recovery-train.json --wide-leg-targets --recovery-observations --limb-observations --output build/amp-recovery
```

After selecting checkpoints on validation, generate and replay the 24-start
confirmation panel. It uses mirrored cross-body reaches, lateral weight
shifts, and staggered pivots, with 22- or 42-tick motor prefixes and 10- or
14-tick passive handoffs. Use the same backend to generate and replay the
panel. The evaluator checks the recorded takeover pose and velocity.

```powershell
python -m physical_actors.eval.handoff_actions --backend cpu --output build/amp-recovery-test.json
python -m physical_actors.eval.handoff --backend cpu --checkpoint build/amp-standing/model_100.pt --comparison build/amp-recovery/model_99.pt --action-panel build/amp-recovery-test.json --output build/amp-handoff-test-report.json
```

Select a standing checkpoint using the quiet-hold score before the recovery
run. The first recovery milestone is a step that relocates the foot, accepts
load, and ends in a quiet hold. The
[curriculum](../../../active_ragdolls.md#2-learn-recovery-from-moderate-disturbances)
defines the validation split and progression.

### AMP standing and step feasibility

The seed-0 standing run used 4,096 GPU environments, 24 control steps per
update, and 150 PPO updates (14,745,600 transitions). On 64 nominal CPU
validation starts with distinct initial yaw, `model_50`, `model_100`, and
`model_149` all survived 10 s. Their final one-second supported holds
were 0, 49, and 0, respectively. Mean maximum pelvis drift was 0.18 m,
0.66 m, and 3.64 m. Neutral PD survived 0 of 64. The selected
`build/amp-quiet-ppo-8144/model_100.pt` survived all 1,000 separate
nominal CPU test trials, with 790 final holds and 0.62 m mean maximum
pelvis drift. Use it as the pilot baseline and keep the quiet-hold score
as a regression metric.
Two fine-tunes from that checkpoint used the existing horizontal-speed
penalty (2.0) and settling reward (0.5). The 100-update fine-tune with
0.25× exploration standard deviation achieved 0 of 64 holds at both evaluated
checkpoints. The 51-update fine-tune with 0.08× exploration and sustained
settling achieved 34 of 64. Both fine-tunes used 2,048 environments.

On the training bank, paired CPU trials tested 24 forward and lateral
kicks of 0.18–0.48 m/s with 2 or 8 passive physics ticks. The standing
checkpoint recovered on 1 of 24. A GPU search with eight rounds and 24
candidates per target setting found motor-target corrections that CPU
replay verified on 19 additional starts. The corrections ran for 0.6 s
before handing control back to the standing actor. Each save included a
load-bearing step and ended with one second of quiet foot support in a
four-second rollout. Paired takeover poses and velocities matched
exactly. Clamping the same 19 corrections to the original bounds
preserved six step-to-hold saves.

Step relocation ranged from 0.12 to 0.43 m. All 19 corrections clipped
at least one requested target, while the median fraction of saturated
motor samples was 0.33%. Median integrated, contact-point slip was about
0.04 m per foot over the active rollout. Median rear-half load share
was 88% on the left sole and 54% on the right, with the half defined in
each foot's local frame. Opposite-leg contact appeared on six saved
trials and lasted at most 11 physics ticks. Keep the current colliders,
motor gains, and friction for the next pilot. Use the existing wider leg
targets and track slip and post-touchdown stabilization.

Local run artifacts are under `build/amp-step-ppo-8144`. The report
`step-report.json` contains the 19 pre-step training starts, their paired
outcomes, and the per-joint target statistics. `contacts-2.npz` and
`contacts-8.npz` contain the world-space loaded contact points, loads,
and per-foot load centroids. The 24-start AMP action panel remains reserved
for confirmation of an autonomous policy. A 64-environment GPU smoke run
completed one PPO update with the step bank enabled and the 98-input
standing policy expanded to the 144-input recovery observation.

### AMP recovery step phase pilot

The phase bank replays the 19 witnessed saves and snapshots the first
scored step at control boundaries during swing, at the first touchdown,
and partway through sustained loading. Each candidate is reset in a fresh
replay with its saved pose, velocities, and upward foot loads and with
zero previous action, as in PPO. The standing actor uses the remainder of
the witness correction and then runs on its own. A reset is accepted if it
finishes four seconds with a quiet foot-only hold and stays within the
training failure limits. CPU replay accepted 26 of 57 candidates (8 swing,
10 touchdown, and 8 load-transfer states). The corrections establish
feasibility and are used only for bank construction.

Both PPO runs use seed 43, 2,048 GPU environments, 24 control steps per
update, and 100 updates (4,915,200 transitions each). They use the same
standing warm start, 144-input actor, motor targets, and recovery reward.
The full-start run draws 25% of resets from the verified pre-step starts.
The phase run allocates 12.5% to those starts and splits another 12.5%
evenly between the three phase pools. Quiet, kick, action-pose, and
single-support reset shares are 25%, 20%, 20%, and 10% in both.

The validation bank freezes 24 kicks at six headings and four speeds
(0.23, 0.33, 0.43, and 0.53 m/s) with 16 passive physics ticks. Use it
with the quiet-standing validation split to select checkpoints. The
separate action panel is for confirmation.

| Checkpoint | Kicks with a loaded step / 24 | Kick holds / 24 | Step then hold / 24 | Quiet holds / 64 |
|---|---:|---:|---:|---:|
| Standing `model_100` | 8 | 2 | 0 | 49 |
| Expanded warm start | 8 | 2 | 0 | 51 |
| Full-start update 0 | 9 | 3 | 1 | 48 |
| Full-start update 50 | 9 | 2 | 0 | 0 |
| Full-start update 99 | 12 | 0 | 0 | 0 |
| Phase update 0 | 9 | 1 | 0 | 50 |
| Phase update 50 | 12 | 0 | 0 | 0 |
| Phase update 99 | 13 | 0 | 0 | 0 |

All evaluated checkpoints survived all 64 nominal standing starts. The
strongest later step counts came with loss of quiet holds on both
validation sets. One early full-start checkpoint stepped and held on one
kick, while its quiet-standing holds fell from 51 to 48 from the warm
start. Keep the standing checkpoint. Prioritize post-touchdown
stabilization before another full-curriculum PPO run. This was a
single-seed pilot, with frozen and paired takeover errors within 1e-5.
Reports and checkpoints are in `build/amp-phase-pilot`. The held-out
action panel remains reserved.

Direct CPU replay from the 26 training phase states starts after step
initiation. The expanded warm start achieved nine quiet
foot-only holds. Both final PPO checkpoints achieved zero. Median peak
pelvis speed in the last second was 0.11 m/s for the warm start,
0.92 m/s for full-start PPO, and 0.85 m/s for phase PPO.
See `build/amp-phase-pilot/phase-diagnostic.json`.

```powershell
python -m physical_actors.eval.handoff_phases --step-bank build/amp-step-ppo-8144/step-report.json --checkpoint build/amp-quiet-ppo-8144/model_100.pt --output build/amp-phases.json
python -m physical_actors.train.recovery --backend gpu --seed 43 --envs 2048 --iterations 100 --warm-start build/amp-quiet-ppo-8144/model_100.pt --development build/amp-recovery-bank-19976.json --step-bank build/amp-step-ppo-8144/step-report.json --phase-bank build/amp-phases.json --wide-leg-targets --recovery-observations --limb-observations --output build/amp-recovery-phases
python -m physical_actors.eval.handoff_actions --validation --output build/amp-validation.json
python -m physical_actors.eval.handoff --backend cpu --checkpoint build/amp-quiet-ppo-8144/model_100.pt --comparison build/amp-recovery-phases/model_99.pt --validation-panel build/amp-validation.json --output build/amp-phase-validation-report.json
```

### AMP touchdown settling pilot

The expanded warm start imitated motor targets from 10 verified
touchdown states and 8 load-transfer states. CPU replay reproduced a
quiet foot-only hold in all 18 demonstrations. The fit kept the warm
start's observation normalization and used seed 43, Adam at 3e-5,
32 batches of 256 per epoch, and a 25/25/50 sampling mix of corrected,
settling, and quiet-standing actions. The correction was still active
on 11 of the 18 starts, yielding 124 corrected actions. The collection
also yielded 4,196 settling actions and 3,840 quiet actions from 16
training-only nominal starts. Each budget began from the same expanded
standing weights.

| Checkpoint | Training phase holds / 18 | Kicks with a loaded step / 24 | Kick holds / 24 | Step then hold / 24 | Quiet holds / 64 |
|---|---:|---:|---:|---:|---:|
| Expanded warm start | 8 | 8 | 2 | 0 | 51 |
| Fit, 5 epochs | 2 | 11 | 2 | 1 | 8 |
| Fit, 20 epochs | 1 | 10 | 0 | 0 | 0 |
| Fit, 40 epochs | 1 | 10 | 0 | 0 | 0 |

The gate required a step and hold on two distinct validation headings
and at least 48 full quiet holds. No fit passed. The sole step and hold
was on the +15° kick at 0.53 m/s. The action panel remains reserved.
On the 18 phase resets, median peak pelvis speed in the last second
was 0.013 m/s for the corrected replay, 0.062 m/s for the warm start,
and 0.50–0.52 m/s for the fits. Training action error fell at every
budget. The autonomous replays show that matching those actions was
insufficient to finish the hold.

With `--balance-diagnostics`, the scorer measures horizontal
center-of-mass velocity relative to the upward-load-weighted velocity
of material points in contact with the floor. It also integrates each
loaded sole's tangential contact-point speed over the 0.10 s step load
window. On the five validation kicks where both the standing policy and
the five-epoch fit stepped, median mean relative speed at the first
scored load window was 0.84 and 0.45 m/s respectively. Across all scored
load windows in those two rollouts, median total slip across the soles
was 6.6 and 6.4 mm respectively. The slip summaries include different
sets of steps. On the phase resets themselves, the corrected replay
still had appreciable motion in the first 0.10 s (median 0.28 m/s
relative to the loaded feet) before settling. The next experiment
should verify corrections from learner-visited loading states and fit
a bounded residual while keeping the standing actor frozen.

Reports are in `build/amp-settling-pilot`. The repeat of the training
replay with phase contact diagnostics is in `build/amp-settling-replay`.

```powershell
python -m physical_actors.train.recovery_settling --teacher build/amp-quiet-ppo-8144/model_100.pt --warm-start build/amp-phase-pilot/full-starts/warm_start.pt --phase-bank build/amp-phase-pilot/phases.json --step-bank build/amp-step-ppo-8144/step-report.json --output build/amp-settling-new
python -m physical_actors.eval.handoff --backend cpu --checkpoint build/amp-quiet-ppo-8144/model_100.pt --comparison build/amp-settling-new/model_5.pt --validation-panel build/amp-phase-pilot/validation.json --balance-diagnostics --output build/amp-settling-new/kick-5.json
python -m physical_actors.eval.standing --backend cpu --checkpoint build/amp-settling-new/model_5.pt --scenario nominal --split val --episodes 64 --output build/amp-settling-new/quiet-5.json
```

### AMP residual from live touchdowns

The frozen narrow-target AMP standing actor took a scored load-bearing
step without prior non-foot contact on 12 of 48 training kicks. Save
the first control boundary at or after touchdown for each kick,
including pose, joint and root velocity, contact flags, mean ground
forces and the previous clipped action. The scorer uses the subsequent
load window to qualify the step offline. The deployed actor sees only
its regular observations.

The search restores each snapshot and tests 24 candidates in each of
eight GPU rounds, with five finalists replayed on CPU. Each candidate
adds six interpolated knots to the standing policy's normalized leg
and chest pitch and roll actions over 0.6 s. The existing motor gains,
joint target range and floor friction of 1.0 remain in use. The
correction is capped at 0.45 per action. It requires foot contact and
ramps from zero at 0.12 m/s pelvis speed to full strength at 0.35 m/s.
Both policies receive the action actually applied on the preceding
control step.

The learned residual uses a 64-unit ELU layer on the frozen policy's
98 normalized observations. Targets after the 0.6 s correction
prefix have zero correction wherever the gate is still active.
During evaluation the residual uses the contact and speed gate at
every control step.

None of the 12 restored starts held under the frozen standing actor.
The motor search recovered five starts on CPU, four from backward kicks
and one from a rightward kick. The fit used 233 gated samples from those
five demonstrations, seed 43 and 40 epochs of Adam at 3e-4. It
reproduced zero of the five training holds.

| Policy | Validation kicks with a step / 24 | Kick holds / 24 | Step then hold / 24 | Nominal quiet holds / 64 |
|---|---:|---:|---:|---:|
| Frozen AMP standing | 8 | 2 | 0 | 49 |
| Touchdown residual | 9 | 4 | 0 | 4 |

Both survived all 64 nominal starts. The residual fell short of two
validation headings with step and hold and 48 nominal holds. Keep the
standing checkpoint and leave the 24-start action panel reserved.
Evaluated on the frozen actor's trajectories, the gate enabled on all
64 nominal starts in the first second and on 15 in the last second.
With the residual driving the actor it enabled on 60 in the last
second. Foot contact and pelvis speed alone admit normal standing
transients. Test a gate that uses support changes before fitting another
residual, and measure its activation on training-only nominal starts.

The search report is in `build/amp-live-touchdown/search.json`. The
loadable checkpoint and validation reports are in
`build/amp-live-touchdown-fit`.

```powershell
python -m physical_actors.train.recovery_residual --bank build/amp-recovery-bank-19976.json --parent build/amp-quiet-ppo-8144/model_100.pt --output build/amp-live-touchdown-new
python -m physical_actors.eval.handoff --backend cpu --checkpoint build/amp-quiet-ppo-8144/model_100.pt --comparison build/amp-live-touchdown-new/model.pt --validation-panel build/amp-phase-pilot/validation.json --balance-diagnostics --output build/amp-live-touchdown-new/kick.json
python -m physical_actors.eval.standing --backend cpu --checkpoint build/amp-live-touchdown-new/model.pt --scenario nominal --split val --episodes 64 --output build/amp-live-touchdown-new/quiet.json
```

### AMP support-transition gate

The CPU diagnostic replays the frozen narrow-target AMP standing actor.
At 120 Hz, a foot must clear the floor by more than 5 mm for at least
1/12 s while the opposite foot carries at least 0.1 body weight.
The swinging foot must relocate at least 0.12 m from liftoff or
takeover to first touchdown. The gate can enable on the next 60 Hz
control boundary if the trial has avoided non-foot contact and
training failure. The later sustained-load check labels events
in the report.

On the 48 original training kicks, the gate triggered on 13 trials.
It detected all 19 eligible load-bearing touchdowns across those
trials within one physics tick, with four additional triggers that
did not sustain load. On 64 training-only nominal starts at distinct
yaws, it stayed inactive throughout all ten seconds. These results
screen the trigger on frozen actor trajectories.

The oblique sweep used six new training headings (±60°, ±120°, and
±135° from forward), four speeds from 0.25 to 0.55 m/s, and the same
2- and 8-tick takeovers. The gate detected all 54 eligible load-bearing
touchdowns and triggered 13 other times across the 48 kicks. The
bounded motor search found nine strict CPU saves across −135°, −120°,
and +120°. The first gate trigger matched the searched control
boundary on all nine saves and on the five saves from the original
bank.

The CPU live replay started from the original handoffs and enabled
each selected trial's motor knots for 0.6 s at the first gate trigger,
with the same speed and contact weighting used in search. All 14
selected trials stepped and held without any state restore at
touchdown. The frozen actor held on none of those continuations.
The knots are specific to their training trials. The gate and live replay
reports are `build/amp-support-gate.json`,
`build/amp-touchdown-sweep-gate.json`, and
`build/amp-support-gate-live-witness.json`.

```powershell
python -m physical_actors.eval.recovery_gate --bank build/amp-recovery-bank-19976.json --parent build/amp-quiet-ppo-8144/model_100.pt --output build/amp-support-gate.json
python -m physical_actors.eval.handoff_actions --training --touchdown-sweep --output build/amp-touchdown-sweep-bank.json
python -m physical_actors.train.recovery_residual --bank build/amp-touchdown-sweep-bank.json --parent build/amp-quiet-ppo-8144/model_100.pt --output build/amp-touchdown-sweep-search --epochs 0
```

### AMP correction timing from complete handoffs

The paired diagnostic uses 12 training kicks across six headings at
0.28 and 0.48 m/s, and 12 moving starts across turn, reach, and
single-support transitions. The moving starts span both mirror sides
and 28- and 36-tick drive prefixes. The panel includes both training
takeover timings for each family.

Both searches use the frozen narrow-target AMP standing actor, seed
68722, eight rounds of 24 candidates per start on GPU, and five CPU
finalists. The correction adds six interpolated knots over 0.6 s to
the same leg and chest actions, bounded by 0.45 in normalized action
units and the original target limits. The correction weight is one
throughout its window, which starts at takeover or at the first
eligible touchdown within four seconds. Each replay starts from the original
handoff and runs seven seconds with the executed action fed back to the
actor. A strict hold requires a quiet final second on foot support
without non-foot contact or a crossed training failure limit.

| Controller | Kick holds (12 starts) | Moving-pose holds (12 starts) | Total holds | Holds with a load-bearing step |
| --- | ---: | ---: | ---: | ---: |
| Frozen standing | 2 | 1 | 3 | 1 |
| Correction at takeover | 12 | 12 | 24 | 8 |
| Correction at touchdown | 5 | 6 | 11 | 6 |

Of the 13 starts recovered only by the takeover search, three never
made a supported swing with the frozen policy and eight swung without
a qualifying relocation at touchdown. The remaining two transferred
load after touchdown but still failed to hold with delayed corrections.
On two additional moving starts the standing actor reached touchdown
without sustained load, and the touchdown search recovered both.
All five CPU finalists per case agreed with the frozen actor on the
trigger boundary or lack of a trigger.

The report stores the training starts, selected motor knots, and CPU
scores in `build/amp-recovery-timing.json`. These per-start searches
establish that earlier corrections are feasible at the current motor
limits. Use complete handoffs to train the next shared policy and keep
quiet holds with and without steps as examples. Validation kicks and
the reserved action panel were outside this diagnostic.

```powershell
python -m physical_actors.eval.recovery_timing --bank build/amp-recovery-bank-19976.json --parent build/amp-quiet-ppo-8144/model_100.pt --output build/amp-recovery-timing.json --case-id 6 32 8 34 10 36 43 19 45 21 47 23 50 51 58 59 54 55 68 69 64 65 72 73
```

### AMP full-handoff imitation pilot

The frozen narrow-target AMP actor gained recovery and limb observations.
The 144-input warm start retains the original normalizer for the existing
98 inputs and initializes the added first-layer columns to zero. The new
inputs supply per-link ground contacts, upward foot loads, pelvis and
chest clearance, ground-up in the chest frame, and yaw-aligned foot and
distal forearm positions and velocities. The position target decoder
and motor limits are unchanged.

The trainer replays each saved takeover correction from the original
handoff on CPU and checks its hold and stepping feet. It records
the executed normalized action and feeds that action back as the next
observation's previous action. All 24 demonstrations replayed, including
three kicks and five moving poses with a load-bearing step. The first
0.6 seconds supply separate pools for those two stepping groups and the
16 recoveries without a qualifying step. Each gets one eighth of each
minibatch. The remaining samples are one eighth from post-correction
settling and one half from 24 training-only quiet starts. Each fit starts
from the same weights with frozen observation statistics, seed 43, and
Adam learning rate 0.00001. An epoch uses 32 minibatches of 256 examples.

The expanded warm start matched the frozen standing actor's outcome and
step count on each of the 24 validation kicks and its quiet-hold status on
each of the 64 nominal starts. Training handoffs ran for seven seconds,
validation kicks for four, and nominal starts for ten, all on CPU. The
reserved action test was left for a candidate that passes validation.

| Actor | Training handoff holds / 24 | Training step-and-holds / 24 | Validation kicks with steps / 24 | Validation foot-only holds / 24 | Validation step-and-holds / 24 | Nominal validation holds / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expanded warm start | 3 | 1 | 8 | 2 | 0 | 49 |
| 1 epoch | 12 | 3 | 9 | 6 | 0 | 20 |
| 5 epochs | 6 | 2 | 7 | 5 | 0 | 18 |
| 20 epochs | 7 | 2 | 9 | 6 | 0 | 39 |
| 40 epochs | 7 | 4 | 8 | 6 | 0 | 34 |

The 20-epoch fit retained the most nominal holds among the fitted
checkpoints. It held on both kicks recovered by the frozen actor and
four additional kicks without a qualifying step. It stepped on nine
other validation kicks. Four of those ended in a settled
landing and five timed out. Longer fitting reduced action error on the
demonstrated stepping states, while autonomous training holds peaked at
one epoch. Keep the standing checkpoint as the default. Use motor search
on learner-visited training states around unsuccessful support transfers
and unsettled landings before another refit.

The checkpoints, training report, and paired validation reports are in
`build/amp-takeover-imitation-43/`.

```powershell
python -m physical_actors.train.recovery_takeover --timing-report build/amp-recovery-timing.json --bank build/amp-recovery-bank-19976.json --parent build/amp-quiet-ppo-8144/model_100.pt --output build/amp-takeover-imitation-43
```

### AMP imitation on learner states

The 20-epoch takeover actor missed a strict hold on 17 of the 24
training handoffs. The relabel pilot checked an early control boundary
on each failure and the first relocated touchdown on nine failures.
It limited branches to the first 1.5 seconds, before non-foot contact
or a recovery failure limit. Early branches were placed up to 0.1 seconds
before the first supported swing was detected, with a 0.1-second fallback
when no swing was detected.

The search used eight rounds of 24 candidates per branch. It applied
six interpolated correction knots over 0.6 seconds to the same 16
normalized motor actions, with a maximum per-action delta of 0.45.
Finalists replayed on CPU from the original handoff. The learner drove
the actor before and after the correction. At the label boundary,
the pilot checked pose, velocity, previous executed action, mean
contact forces, and contact flags against the uncorrected CPU replay.
All 17 early branches and eight of nine touchdown branches produced
a step-and-hold, yielding 900 corrected control labels.

The refits started from the 20-epoch learner and used the same
normalization, optimizer, seed, and minibatch budget as the takeover
pilot. Learner corrections made up a quarter of each minibatch.
Half came from the original quiet trajectories. The four original
handoff and settling pools shared the remaining quarter equally.

| Actor | Training handoff holds / 24 | Training step-and-holds / 24 | Validation foot-only holds / 24 | Validation step-and-holds / 24 | Nominal validation holds / 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen standing | 3 | 1 | 2 | 0 | 49 |
| Learner before refit | 7 | 2 | 6 | 0 | 39 |
| 1 refit epoch | 12 | 5 | 7 | 2 | 30 |
| 5 refit epochs | 13 | 7 | 4 | 1 | 33 |
| 20 refit epochs | 12 | 9 | 5 | 1 | 36 |

The one-epoch refit held after a qualifying step at the −105° and 75°
validation kick headings. All three refits lost quiet holds compared
with their starting checkpoint, even with half the minibatch drawn
from quiet standing. Keep the frozen standing actor as the default
and leave the reserved action test for a candidate that meets both
validation criteria.

The checkpoints, search report, and evaluation reports are in
`build/amp-learner-relabel-43/`.

```powershell
python -m physical_actors.train.recovery_relabel --timing-report build/amp-recovery-timing.json --bank build/amp-recovery-bank-19976.json --parent build/amp-quiet-ppo-8144/model_100.pt --learner build/amp-takeover-imitation-43/model_20.pt --output build/amp-learner-relabel-43
```

### AMP bounded recovery correction

The original standing MLP and its observation normalizer stay frozen.
A correction head with 128 hidden units reads the normalized standing
observations plus the recovery and limb groups. Its final layer starts at zero.
It can change the 16 leg and chest actions by at most 0.45 in normalized
action units. The final actions still use the standing target decoder
and feed back their executed values.

The head's output is weighted by the largest of three ramps based on
pelvis speed, tilt rate, and tilt. The speed ramp starts at 0.10 m/s
without measured foot load and 0.16 m/s when a foot carries at least
0.1 body weights. Tilt rate starts contributing at 0.65 rad/s and tilt
at 7 degrees. The gate can activate before the swing, including when
both feet are unloaded. It returns to zero as the actor slows and
straightens.

The trainer replays the 24 verified takeover corrections and the 25
selected learner branches on CPU, checks the holds and stepping feet,
and collects the same six pools as the learner-state imitation pilot.
Each fit begins with a zero correction and uses 32 minibatches of 256
examples per epoch, Adam at 0.0003, and seed 43. The report records both
the fitted action error and the error floor imposed by the action bounds
and gate on each demonstration pool.

| Fit | Training holds / 24 | Training step-and-holds / 24 | Validation kicks with steps / 24 | Validation foot-only holds / 24 | Validation step-and-holds / 24 | Nominal validation holds / 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero correction | 3 | 1 | 8 | 2 | 0 | 49 |
| 1 epoch | 6 | 2 | 11 | 6 | 0 | 38 |
| 5 epochs | 14 | 8 | 14 | 3 | 0 | 37 |
| 20 epochs | 5 | 3 | 8 | 7 | 1 | 28 |

The zero correction matched the frozen standing actor on all
validation kick outcomes and step counts and all nominal hold outcomes.
The 20-epoch correction's only validation step-and-hold was at a
15-degree kick heading.
All fits fell short of two headings and 48 nominal holds. The gate
was zero for 24% of moving-pose step labels and 5% of kick step labels.
On the 13 quiet training trajectories held by the frozen actor, the
gate was active on 77% of ticks in the first half-second and 7% from
seconds two through seven. The five-epoch correction's per-tick maximum
action change averaged 0.044 over that first half-second.
Keep the frozen standing checkpoint and calibrate the gate against
nominal settling before refitting.

The checkpoints and reports are in `build/amp-recovery-correction-pilot-43/`.

```powershell
python -m physical_actors.train.recovery_correction --timing-report build/amp-recovery-timing.json --bank build/amp-recovery-bank-19976.json --parent build/amp-quiet-ppo-8144/model_100.pt --learner build/amp-takeover-imitation-43/model_20.pt --relabel-run build/amp-learner-relabel-43 --output build/amp-recovery-correction-pilot-43
```

#### AMP support gate calibration

The CPU replay reproduced all 24 takeover demonstrations and all eight
load-bearing steps from the training report. The same batch replayed 24
nominal training starts with the frozen actor, which held 13. The sweep
compared 192 gate settings on those fixed trajectories. Each used the
pelvis projected up to 0.30 seconds ahead by its horizontal velocity
and measured its distance from the loaded sole or the segment between
two loaded soles, with a circular or elliptical margin. The sweep
also tested a horizontal speed fallback without support and the
existing tilt and tilt-rate ramps.

An early warning reached 0.25 gate weight between one control tick
and 0.15 seconds before the first qualifying supported swing. The
pilot screened for warning on all eight steps and for gate weights of
0.25 or more on at most 20% of the first half-second among the 13 quiet
holds.

| Gate | Steps warned / 8 | Quiet ticks at or above 0.25, 0–0.5 s | Quiet ticks at or above 0.25, 0.5–2 s |
| --- | ---: | ---: | ---: |
| Speed, tilt rate and tilt | 8 | 54.9% | 52.8% |
| Quietest setting that warned on all eight | 8 | 55.4% | 29.3% |
| Best warning coverage within the quiet limit | 7 | 16.7% | 25.7% |

Both support settings raised the minimum achievable action error on
the recorded kick and moving-pose step prefixes. The quieter setting
missed case 69. At takeover both feet carried load and the pelvis tilt
was below one degree, while the verified correction used the full 0.45
action delta on one or more motors. The recorded action shows what the
teacher applied. Delay the correction in replay to establish how early
it is needed, then check whether whole-body motion and angular momentum
distinguish that window from quiet settling.

The gates were scored offline on the same observations. This pilot
produced no new checkpoint. The CPU traces, scripts, and full comparison
are in `build/amp-support-gate-43/`. Validation and the reserved action
panel were unused.

#### AMP delayed corrections

The 24 verified training handoffs were replayed on CPU for seven seconds
with the frozen standing actor. Each run omitted the first 0 to 36 control
ticks of its saved 36-tick correction, keeping the remaining correction
at its original times. The 36-tick delay is the uncorrected actor. All
24 zero-delay replays reproduced their saved holds and step events.

| Omitted controls | Delay | Foot-only holds | Holds with a load-bearing step |
| ---: | ---: | ---: | ---: |
| 0 | 0 ms | 24 | 8 |
| 1 | 16.7 ms | 16 | 5 |
| 6 | 100 ms | 12 | 4 |
| 18 | 300 ms | 7 | 2 |
| 36 | 600 ms | 3 | 1 |

Four of the eight original stepping cases retained a step with the same
foot and a hold after omitting the first tick. Two retained a hold without
that step and two lost the hold. Outcomes were nonmonotonic across the
complete sweep. For example, case 69 retained its original stepping foot
and a hold at delays 0 through 4, 6, 7 and 13 ticks. These results measure
the saved corrections with their prefixes removed. They do not determine
whether other corrections could recover from the delayed states.

Case 69 was also run in a separate smaller batch. Its hold and step-count
outcomes agreed at all 37 delays, while 13 scores differed in continuous
values. Treat the observed windows as sensitive to simulation details.
The scripts and individual outcomes are in `build/amp-delay-sweep-43/`.
Validation and the reserved action panel were unused.

#### AMP whole-body gate diagnostic

The same CPU batch reproduced the 24 saved recoveries and replayed 24
nominal training starts, of which 13 held. At each control tick it
recorded the mass-weighted whole-body center of mass and velocity,
loaded sole centers, and centroidal angular momentum. Momentum includes
link orbital and rotational terms, using the link inertia tensors and
inertial-frame orientations. It is expressed per unit body mass in world
coordinates. The support measure uses the segment between loaded sole
centers and an isotropic 0.08 m radius; it is zero when neither foot is
loaded, and is not a full support polygon.

For each of the eight original stepping cases, the first delay that lost
the original-foot step and hold defined a screening window. Four windows
contained only the first control sample. The delay outcomes are not
monotonic, so these windows are a conservative diagnostic, not proven
deadlines. Scalar thresholds and pairs of thresholds were fitted and
scored on this same small training sample. The strongest pair combined
horizontal COM speed and horizontal link spin. It activated at least
once in all eight windows and on 20% of control ticks in the first half
second of the 13 quiet holds. Its speed threshold was approximately
0.480 m/s and was sensitive to rounding; this is an in-sample screen,
not evidence of generalization.

Applying that binary gate to the saved motor corrections during their
0.6-second prefix retained seven of 24 strict holds and no stepping
holds, compared with 24 holds and eight stepping holds without the gate.
On the original stepping traces, it was active on 46.5% of prefix ticks.
The 24 nominal trials used the frozen actor without any correction, and
13 held; they do not measure the effect of this gate on quiet standing.
The gate therefore failed the replay screen and was not used for a policy
refit. Validation and the reserved action panel remain unused. Scripts and data are in
`build/amp-com-gate-43/`.

#### AMP correction continuity

On the same 24 training handoffs and 24 nominal training starts, a CPU
replay compared the whole-body trigger above with minimum activation times
of 1, 6, 18 and 36 control ticks. Each trigger restarts the timer. The
oracle applies the saved case-specific motor offsets only during their
original 36-tick prefix; quiet oracle trials receive no correction. The
learned experiment substitutes the binary timed gate for the existing gate
of `amp-recovery-correction-pilot-43/model_5.pt` throughout the rollout.
It uses the actual learned head on both handoff and quiet starts. The
original learned gate is included as a paired baseline.

| Gate | Oracle holds / stepping holds | Learned holds / stepping holds | Learned quiet holds |
| --- | ---: | ---: | ---: |
| Original (oracle always on) | 24 / 8 | 14 / 8 | 10 / 24 |
| 1 tick | 7 / 0 | 1 / 1 | 2 / 24 |
| 6 ticks | 8 / 6 | 13 / 3 | 5 / 24 |
| 18 ticks | 14 / 9 | 10 / 2 | 12 / 24 |
| 36 ticks | 16 / 9 | 4 / 2 | 2 / 24 |

Longer activation can preserve saved stepping corrections, but these
offsets are selected using case identity and are not an autonomous policy.
It does not establish that the trained head can use the same gate. All
24 quiet starts triggered at control tick 4 in these trials; the nominal
starts used seed-dependent headings.
The threshold was selected on this training panel, and the gate uses
whole-body simulator quantities unavailable to the current actor input.
These results do not measure held-out generalization. The next task is to
diagnose the quiet-start trigger and seek a causal controller that preserves
both stepping and quiet standing. No refit or held-out evaluation was run.
Scripts and individual scores are in `build/amp-continuity-43/`.

#### AMP scenario mix pilot

This training-only imitation comparison used the same standing parent,
24 CPU-verified handoffs, learner-branch examples, 24 quiet training starts,
seed 43, initialization and optimizer settings as the bounded correction
pilot. It varied the fraction of quiet examples in each supervised batch;
the relative shares of the other five pools stayed fixed. The 50% run is
the existing pilot. Each epoch count is a separate fit from the same initial
weights. This does not alternate PPO episodes or provide scenario labels to
the actor.

| Quiet example share | Epochs | Training handoff holds / stepping holds | Training quiet holds |
| --- | ---: | ---: | ---: |
| 25% | 1 | 8 / 0 | 10 / 24 |
| 25% | 5 | 7 / 2 | 13 / 24 |
| 25% | 20 | 9 / 4 | 12 / 24 |
| 50% | 1 | 6 / 2 | 12 / 24 |
| 50% | 5 | 14 / 8 | 10 / 24 |
| 50% | 20 | 5 / 3 | 2 / 24 |
| 75% | 1 | 10 / 2 | 14 / 24 |
| 75% | 5 | 11 / 5 | 7 / 24 |
| 75% | 20 | 8 / 4 | 2 / 24 |

For an additional quiet check, three candidates were chosen from these
training results: 25% at epoch 20, 50% at epoch 5, and 75% at epoch 1.
On 64 additional training-distribution headings (seeds 712024–712087),
they held 19, 26, and 25 respectively; the frozen standing actor held 47.
The seven-second CPU replay used the same strict hold criterion in each
case. The extra headings were not in these fits, but the actor and candidates
were selected using training results. The sample is not a validation set.

Rebalancing examples did not fix the standing tradeoff, and more quiet
examples did not consistently produce more quiet holds. The existing
gate and closed-loop imitation error remain possible causes. A future PPO
experiment can sample scenarios at episode reset, but this comparison does
not establish what that would achieve. No validation or test panel was used.
Scripts, checkpoints, and scores are in `build/amp-scenario-mix-43/`.

#### AMP longer training screen

The saved quiet traces explain the earlier gate's first trigger. At control
tick 4, every quiet start exceeded the fitted horizontal link-spin threshold;
none exceeded its COM-speed threshold. This was during the common initial
settling transient. The original learned gate also reached full activation
at tick 1: the observed torso tilt rate was approximately 1.87 rad/s, above
its full-strength threshold of 1.65 rad/s. These observations do not prove
the physical cause of the transient. Requiring at least 0.12 m/s COM speed
alongside the spin signal retained only four of eight stepping onset windows
and still activated on all quiet starts in the first half-second. This is an
offline screen on the same small traces, not a closed-loop controller test.

The scenario-mix imitation fits were repeated for 40, 80 and 160 epochs,
each starting from the same initial weights and using the same seeds and
training pools as the shorter runs. An epoch contains 32 batches of 256
supervised examples; these are longer imitation fits, not PPO updates.

| Quiet share | Epochs | Training handoff holds / stepping holds | Training quiet holds |
| --- | ---: | ---: | ---: |
| 25% | 40 / 80 / 160 | 9 / 5; 6 / 6; 9 / 5 | 6 / 24; 5 / 24; 5 / 24 |
| 50% | 40 / 80 / 160 | 7 / 5; 3 / 3; 10 / 3 | 6 / 24; 3 / 24; 10 / 24 |
| 75% | 40 / 80 / 160 | 7 / 3; 12 / 6; 7 / 7 | 4 / 24; 12 / 24; 4 / 24 |

Selected long fits were then replayed on the 24 handoffs and 64 additional
training-distribution quiet headings. The 25%/80, 50%/160, 75%/80, and
75%/160 fits held 6, 11, 13, and 18 quiet starts, respectively; the frozen
standing actor held 47. The 75%/80 fit held 12 handoffs, six with a step;
75%/160 held seven handoffs, all with a step. Longer fitting did not restore
quiet standing. Selection was based on the training screen, not validation.
Scripts, checkpoints and scores are in `build/amp-long-mix-43/`.

A separate PPO run repeated the phase pilot's per-episode mixture: quiet,
kick, action-pose, single-support, verified pre-step, and verified phase
resets. It used the same standing warm start, seed 43, 2,048 GPU
environments and 24 steps per update for 300 updates, or 14,745,600
transitions. This is three times the earlier phase pilot's update budget.
The seven-second CPU screen used the same 24 verified training handoffs
and 64 additional quiet headings for every checkpoint. No case-specific
corrections were applied during these actor replays.

| Checkpoint | Handoff holds / stepping holds | Quiet holds |
| --- | ---: | ---: |
| Narrow standing parent | 3 / 1 | 47 / 64 |
| Expanded, wide-target warm start | 2 / 1 | 48 / 64 |
| PPO update 0 | 4 / 0 | 51 / 64 |
| PPO update 50 | 1 / 1 | 0 / 64 |
| PPO updates 100, 150, 200, 250 and 299 | 0 / 0 each | 0 / 64 each |

The previous 100-update phase pilot's final checkpoint also scored 0 / 0
and 0 / 64 on this screen. These are training-distribution cases, not a
held-out estimate; checkpoint numbering follows the trainer's zero-based
iteration labels. The longer PPO run did not recover the lost quiet
behavior or improve on the warm start in this screen. The default standing
actor remains unchanged, and validation and the reserved test panel were
not used. PPO files and log are in `build/amp-long-ppo-43/` and
`build/amp-long-ppo-43.log`; paired replay scores are in
`build/amp-long-mix-43/`.

The histories below cover the provisional rig.

## Dummy asset inspection

Run `python -m physical_actors.actors.humanoid.assets` from the repository root
to print the skin hierarchy, local rest transforms and clip diagnostics as JSON.
The command reads only the GLB JSON chunk and loads the NPZ with pickle disabled;
NumPy is the only dependency. It rejects mismatched joint order and malformed
clip shapes, frame rates and quaternions. Transform values in the joint list are
in asset units; clip root positions in the report use `--scale` (default 0.1).

The GLB contains one skin with 52 joints, ordered `bone_0` through `bone_51`;
the animation archive uses the same order. The root is `bone_0`. The GLB uses
glTF local transforms and x/y/z/w quaternions. The archive contains local joint
rotations in the same quaternion order, and a per-frame root translation.
The earlier Graaal dummy loader uses the same ordering and scales lengths by
0.1; this is a useful starting convention, not a validated physical scale.

| Clip | Frames | FPS | Sample span |
| --- | ---: | ---: | ---: |
| Walking | 36 | 30 | 1.167 s |
| Running | 26 | 30 | 0.833 s |
| Swimming_in_place | 93 | 30 | 3.067 s |
| Swimming | 89 | 30 | 2.933 s |

Walking and running have little net root displacement; the swimming clip moves
about 2.13 scaled units along +Z. Sample span is `(frames - 1) / fps`, not an
assertion that the clips loop. The former loader treats +Y as up and assumes
forward +Z for its walking reference; these conventions and physical units
still need visual validation. Finger joints are present and should not be
mistaken for required physical actuators. The report does not establish mass,
colliders, motor parameters, contacts or animation feasibility.

The installed packages inspected during initial development are Genesis World
1.5.0 and RSL-RL 6.0.0. Genesis exposes batched scene builds, indexed DOF
position resets, gain and force-range setters, position control and net link
contact forces. The probes below and the standing environment exercise these APIs.
RSL-RL 6's `VecEnv` expects observation groups in a TensorDict and uses
`time_outs` in step extras for truncations. On this machine setting
`NUMBA_CACHE_DIR` to a writable temporary directory was necessary to import
Genesis in the sandbox.

## Walking reference validation

Run the retargeting and CPU collision screen from the repository root.
The fit uses SciPy and the screen uses Genesis and PyTorch.

```powershell
python -m physical_actors.refs.humanoid build/walking-reference
```

The fit converts the dummy's skin-local rotations to world rotations, maps
asset `(-X, +Z, +Y)` to actor `(+X, +Y, +Z)`, and aligns the arms-out
bind pose to the physical rig's arms-down neutral. It fits the exported
hinges in order within their mechanical limits and compares every fitted
body orientation against Genesis. The baked pelvis translation is used at
0.1 m per asset unit, with the skin bind translation anchored to the
physical neutral pelvis. No forward speed is added.

- **Fit and timing.** All 36 samples at 30 Hz fit within the mechanical
  limits. The largest body orientation residual was 23.5° at the left
  forearm. The largest adjacent hinge change was 0.241 rad at the left knee.
  The first and last samples differ by up to 0.059 rad and 2.384 rad/s at
  the hinges. The clip has no validated cyclic seam.
- **Root motion and foot slip.** Net forward travel was 0.75 mm over
  1.167 s. Before floor alignment Genesis detected foot–floor intersections.
  For the same sole corner within 2 cm of the floor at both ends of a
  sample interval, median horizontal speed was 1.55 m/s on the left and
  1.58 m/s on the right. This is a geometric slip proxy. The bake supplies
  no foot-contact labels, and these checks use static Genesis queries.
- **Reset candidates.** A separate copy of each sample was translated
  vertically until its lowest foot corner cleared the floor by 2 mm. The
  screen requires zero initial velocities, no detected collider pairs,
  and at most 30° world orientation residual per body. Frames **6–14**
  and **17–29**, zero-indexed, passed. The other 14 had forearm–pelvis
  collisions. Passive motion and policy handoff still need validation.
- **Tracking.** Each knee is outside the symmetric standing action
  target range in all 36 samples. The root, slip, seam and target-range
  checks leave this clip suitable only as a source of screened reset poses.

`walking.json` includes the source and simulator rig hashes, ordered joints,
fit, limit, timing, root and foot diagnostics, and per-frame collision
results. `walking.npz` contains the unmodified fitted clip as `qpos` and
`joint_velocity_rad_s`, and the floor-aligned states as `reset_qpos`.
Use only rows selected by `reset_eligible` for reset experiments and begin
with zero velocity. Verify the rig hash and joint order against the active
rig before interpreting the poses. Rerun the screen after changing the rig.

## Forward command following (P2 pilot)

The pilot uses the physical humanoid and existing motors on flat ground.
The actor observes the current command in its heading frame, ordered right,
forward and yaw rate. Only the forward channel varies in this pilot. Each
10-second training episode starts with a zero command. Four in five episodes
request 0.15–0.40 m/s starting between seconds 1 and 3, for 3–5 seconds, then
return to zero. The other episodes request zero throughout. The task records
the schedule, observation units and reward configuration in the checkpoint
contract.

The reward adds planar velocity and yaw-rate tracking. While moving, the pose
reward is weaker and broader and the stillness reward is disabled. Air time
can earn a bonus on touchdown while moving, and intervals without foot support
are penalized. Reward version 2 caps the combined touchdown bonus at 0.15 per
control step. Version 1 checkpoints can still be replayed. To continue
training with the corrected reward, use a warm start.

Use `--p2 --warm-start PATH` to initialize from a compatible standing actor.
The trainer reuses the saved actor and observation normalizer, with the three
newly active command input weights zeroed at initialization. The critic and
optimizer start fresh.

The pilot uses nominal starts, clean observations, fixed
dynamics and the original symmetric motor target ranges. No reference motion
or gait timing is given to the actor.

```powershell
python -m physical_actors.train.standing build/p2/forward-seed-0 --p2 --backend gpu --envs 4096 --iterations 150 --seed 0
python -m physical_actors.eval.locomotion build/p1a/seed-0/model_149.pt --backend gpu --episodes 256 --output build/p2/baseline.json --trace-output build/p2/baseline.npz
python -m physical_actors.eval.locomotion build/p2/forward-seed-0/model_149.pt --backend gpu --episodes 256 --output build/p2/update-150.json --trace-output build/p2/update-150.npz
```

In the paired replay, the cue is 0.30 m/s from 2 to 6 s, with zero before
and after. The standing baseline retains its zero command input. RMSE is
the planar pelvis tracking error during the moving interval. The report
includes the fraction of that interval measured before termination so a
short failed replay cannot be mistaken for a full command window. It also
measures contact transitions and whether the actor holds the final second
with foot support, horizontal pelvis speed below 0.1 m/s and torso tilt
below 5 degrees. A touchdown is a change from no contact to contact at the
control sampling rate. The pilot gate requires the actor to receive the cue,
tracking RMSE below 0.20 m/s, and at least 80% of trials to both survive and
average at least half the commanded forward speed over the full cue window.

With reward version 1, seed 0 trained from scratch for 150 PPO updates,
14,745,600 control steps.
The evaluation ran on CUDA with mean actions and the same 256 initial poses
and velocities for each checkpoint (validation seeds 1,000,000–1,000,255).

| Policy | Full 10 s | Settled at end | Moving interval measured | Tracking RMSE | Time of median fall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen P1a | 256/256 | 256/256 | 100% | 0.300 m/s | — |
| P2 update 51 | 0/256 | 0/256 | 7.9% | 1.101 m/s | 2.317 s |
| P2 update 101 | 0/256 | 0/256 | 2.9% | 1.317 m/s | 2.117 s |
| P2 update 150 | 0/256 | 0/256 | 71.1% | 0.462 m/s | 4.850 s |

The early checkpoints were already drifting before the cue, with median
horizontal speeds of 0.88 and 1.35 m/s. At update 150 the median pre-cue speed
was 0.009 m/s. After the cue, every trial registered one right-foot touchdown
and no left-foot touchdown before falling. No P2 trial reached the stop cue.
There were zero simulation faults or invalid actions in training and evaluation.
This clean, single-seed pilot leaves the P2 tracking and start–stop gate open.
Reports, traces and a pairing audit are in `build/p2`.

### P2 warm-start pilot

The second seed-0 pilot initialized the actor from the frozen P1a checkpoint
and used touchdown reward version 2. It kept the 4,096 environments, 24
control steps per update, adaptive PPO settings and 150-update budget of the
from-scratch pilot. After checking update 10, the continuation restored
training state and began fresh simulator episodes. Both segments together
used 14,745,600 control steps.

```powershell
python -m physical_actors.train.standing build/p2/warm-seed-0-early --p2 --warm-start build/p1a/seed-0/model_149.pt --backend gpu --envs 4096 --iterations 10 --seed 0
python -m physical_actors.train.standing build/p2/warm-seed-0 --p2 --resume build/p2/warm-seed-0-early/model_9.pt --backend gpu --envs 4096 --iterations 140 --seed 0
python -m physical_actors.eval.locomotion build/p2/warm-seed-0/model_149.pt --backend gpu --episodes 256 --output build/p2/warm-update-150.json --trace-output build/p2/warm-update-150.npz
```

Each checkpoint used the same 256 validation starts and velocities as the
frozen baseline above. Pre-cue quiet uses the same support, speed and tilt
thresholds as the final quiet check, applied to the second before the cue.

| Policy | Quiet before cue | Full 10 s | Settled at end | Tracking RMSE |
| --- | ---: | ---: | ---: | ---: |
| Frozen P1a | 256/256 | 256/256 | 256/256 | 0.300 m/s |
| Warm update 1 | 256/256 | 256/256 | 256/256 | 0.300 m/s |
| Warm update 10 | 256/256 | 256/256 | 256/256 | 0.300 m/s |
| Warm update 51 | 0/256 | 0/256 | 0/256 | 1.756 m/s |
| Warm update 101 | 0/256 | 256/256 | 164/256 | 0.296 m/s |
| Warm update 150 | 0/256 | 256/256 | 256/256 | 0.284 m/s |

At update 51, backward drift developed before the cue, with a median
horizontal speed of 1.34 m/s at cue onset and a median fall time of 2.217 s.
Those replays measured only 5.2% of the moving window. At update 150 every
trial finished and settled. The actor averaged 0.017 m/s forward during the
0.30 m/s cue, and one trial registered a single touchdown. No checkpoint
passed the P2 gate. Training and replay logged no simulator faults or invalid
actions. The warm-start and from-scratch pilots differ in reward version and
episode restart as well as actor initialization, so the comparison does not
isolate the effect of initialization. Reports, traces and `warm-audit.log` are
in `build/p2`.

### P2 one-step feasibility

The warm-start pilot learned to settle but barely moved under the forward cue.
This diagnostic tested whether the existing rig and motor targets could
produce a single forward placement followed by a quiet stop. Starting
from the frozen P1a actor, a search added four interpolated motor offsets
over 1.2 s, then returned full control to P1a. The offsets affected the
leg motors and chest pitch and roll. The free root and normal action bounds
applied throughout.

A 20-round search ranked 256 sequences per round from the same nominal
stance after 2 s of standing. The replay panels used different yaw angles,
reset joint offsets up to 8% of each joint's action scale, and a quiet
prefix of 1.7–2.3 s. Seven finalists and a zero-offset baseline shared the
same 32 selection starts. The best finalist was then paired with the
baseline on 128 fresh starts. These diagnostic seeds are outside the P2
validation and test splits.

A qualifying placement required at least five consecutive control steps
with the swing sole more than 5 mm above the floor and the opposite foot in
contact.
The swing sole had to reach 2 cm of clearance. At touchdown the swing foot
had to be at least 12 cm forward of its starting position and 8 cm ahead of
the other foot. The landing foot then had to carry at least 20% of body weight
for 100 ms and retain at least 10 cm of its advance. The last second had to
stay below 0.1 m/s horizontal pelvis speed and 5° torso tilt, with both feet
in contact and no other ground contact. Load here is sampled vertical
contact force.

The first ranking pass required clearance to persist right up to touchdown.
That check missed legitimate landings where the sole crossed 5 mm before
contact. The final replay kept the selected sequence fixed and tracked the
whole swing through touchdown. The corrected check found 107 successful
steps among 128 fresh starts. The frozen P1a control completed zero steps
and settled on all 128. Both survived every trial.

Of the 115 starts that met pre-cue quiet, 107 completed the step. Of the
other eight, two lacked a sustained supported swing, two missed the
placement gate, two loaded the landing foot too briefly, and two missed
the final quiet stop. The successful right-foot steps advanced the foot
by a median 17.6 cm at touchdown and the pelvis by 8.4 cm by the end.
All 107 kept over half the actor's body weight on the landing foot for at
least 100 ms. At cue onset, RMS joint-angle differences from the search pose
ranged from 0.35° to 2.81° across the replay panel.

The timed offsets demonstrate that the current motors can produce a
step and stop. An autonomous actor must still learn when and how to swing
under the command. The first curriculum stage is a brief forward cue with
paired zero-cue trials, as described in the [P2 plan](../../../active_ragdolls.md#73-command-following-p2).
The local scripts, reports and control-step traces are in `build/p2-step`.
With the writable cache settings below, run them with
`python -m build.p2-step.search` and `python -m build.p2-step.holdout`.

### P2 autonomous step-and-stop pilot

The `--p2-step` curriculum gives a 0.30 m/s forward command for 1.2 s,
starting between 1.7 and 2.3 s. It leaves at least 1.8 s after the cue and
keeps 25% of episodes at zero command. It adds one-time rewards for
supported swing progress, forward touchdown and sustained landing load.
The swing must begin during the cue and may finish after it. Load credit
belongs only to the first qualifying touchdown. The stop term rewards
quiet, supported stance with the landing foot still forward until a
second qualifying touchdown. `--p2-step` training requires nominal starts.
The policy uses the existing command and proprioception
slots. The warm start zeroes incoming command weights and seeds the
forward command input's normalization scale at 0.10 m/s.

```powershell
python -m physical_actors.train.standing build/p2-step/ppo-pilot-v2 --p2-step --backend gpu --envs 4096 --iterations 151 --seed 0 --learning-rate 0.0003 --warm-start build/p1a/seed-0/model_149.pt --warm-start-action-std-scale 0.7
python -m physical_actors.eval.step_stop build/p2-step/ppo-pilot-v2/model_150.pt --backend gpu --episodes 128 --output build/p2-step/ppo-pilot-v2/final-val.json --trace-output build/p2-step/ppo-pilot-v2/final-val.npz
```

The archived version 1 seed-0 PPO run used an adaptive learning rate,
24 control steps per environment per update and 14,843,904 control steps
total. Training used
nominal resets with randomized yaw and cue onset, without pushes or
dynamics randomization. Validation paired each cued trial with the same
initial state and a zero cue. The pilot required at least 80% complete
steps on cue and 95% quiet zero-cue trials. A complete step requires a
quiet second before the cue, a supported swing, exactly one qualifying
forward touchdown, 100 ms of landing load, forward foot retention and a
quiet final second. Foot load uses the vertical contact force sampled
at the last physics substep and normalized by body weight. Version 1
checkpoints can be evaluated with the corrected scorer. The report records
load and retention for the first qualifying touchdown, plus whether that
swing began on cue. Resuming PPO requires the matching reward contract.
The current stage target is 80% in each arm of the paired replay.

| Policy | Quiet before cue | Forward landings in cued trials | Survived on cue | Complete cue steps | Quiet zero cue |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen P1a | 128 | 0 | 128 | 0 | 128 |
| PPO update 1 | 123 | 0 | 128 | 0 | 123 |
| PPO update 51 | 65 | 0 | 128 | 0 | 65 |
| PPO update 101 | 0 | 4 | 27 | 0 | 0 |
| PPO update 151 | 0 | 7 | 12 | 0 | 0 |

Counts are out of 128 trials per arm. The final checkpoint had eight
trials with qualifying forward touchdowns and fourteen survivors in the
zero-cue arm. Neither arm had a quiet final second. The pilot failed
before cue onset on the standing prerequisite and showed no reliable
step response to the command. In the clean stage-0 pose-and-velocity panel,
the final policy also completed zero steps and survived 54 of 128 trials
in each arm. Frozen P1a survived 93 and stayed quiet across the scoring
window in 55. The training start distribution and cue duration did not
advance. Validation reports, traces and their independent event audit are
in `build/p2-step`. Under the corrected scorer, five of the seven cued
trials with qualifying touchdowns began their first swing during the cue,
and none completed the task. The updated tracker reproduced all 107
successes from the archived timed-motor replay. The held-out test split
was unused.

### P2 cue-gated residual pilot

`--p2-step --cue-residual` embeds the standing checkpoint's actor and
observation normalization in the new checkpoint. The frozen actor always
sees a zero command. A separate PPO actor starts with a zero mean correction and
changes the frozen action only while the current forward command is positive.
Exploration and PPO policy gradients are also confined to cued control steps.
The critic and simulator still run through the whole episode so PPO can
credit what happens after the cue ends. The policy receives the existing
proprioception and command, with the same motor and joint limits as before.

```powershell
python -m physical_actors.train.standing build/p2-step/residual-pilot --p2-step --cue-residual --backend gpu --envs 4096 --iterations 151 --seed 0 --schedule fixed --learning-rate 0.0003 --warm-start build/p1a/seed-0/model_149.pt --warm-start-action-std-scale 0.4
python -m physical_actors.eval.step_stop build/p2-step/residual-pilot/model_150.pt --backend gpu --episodes 128 --output build/p2-step/residual-pilot/val-151.json --trace-output build/p2-step/residual-pilot/val-151.npz
```

The follow-up uses the corrected one-step rewards with the original
pilot's nominal starts, seed, cue and 14,843,904-step budget. It uses a
fixed learning rate of 0.0003 and initializes cued exploration at 40% of
P1a's saved action standard deviation. The previous pilot used an adaptive
rate and 70% of the saved standard deviation. Resume uses the embedded
standing actor and the same PPO settings. The original P1a file is needed
only to create a fresh residual run.

At updates 1, 51, 101 and 151, all 128 paired zero-cue trials stayed quiet.
All 128 cued trials survived and finished quiet at each checkpoint. Every
checkpoint had zero qualifying touchdowns and zero complete cued steps.
At update 151, neither foot left contact while the other supported it
during the cue. The maximum measured forward foot advance during the cue
was 2.34 mm, versus the 120 mm touchdown criterion. The gate remained open.

The saved P1a weights and normalization matched the source tensors at all
four checkpoints. Compared with the archived P1a baseline, the final
zero-cue traces matched in foot placement, clearance, contact, and quiet
stance. Sampled foot loads differed by at most 2.4e-7 body weights.
Reports and the final trace are in `build/p2-step/residual-pilot`.
Evaluation used the nominal validation split. The held-out test split was
unused.

### P2 cue-residual imitation

The imitation probe replays the selected four-knot motor-search sequence
over frozen P1a on nominal starts. It replaces the earlier search panel's
pose variation with the standard step-and-stop reset and samples cue onset
using the standard schedule. The teacher uses elapsed cue time to select
its motor targets. The student learns the additive correction from the
existing actor observations and forward cue. It uses frozen P1a whenever
the cue is zero.

The probe uses seeds 3,053,000 through 3,053,255 for demonstrations and
keeps all 72 cued observations from each teacher trial that passes the
full step-and-stop criteria. Adam fits the residual MLP for 100 epochs at
0.001 with batches of 512, using seed 673944. The output contains the
fitted actor and its evaluation contract. PPO optimizer state is absent.

The experiment script and its inputs are in the local build directory.
The script expects the archived search and holdout files and the first
cue-residual pilot checkpoint beside it.

```powershell
python -m build.p2-step.imitate
python -m physical_actors.eval.step_stop build/p2-step/imitation/model.pt --backend gpu --episodes 128 --output build/p2-step/imitation/val.json --trace-output build/p2-step/imitation/val.npz
python -m build.p2-step.imitate_teacher_val
```

The teacher completed 226 of 256 training trials and stayed quiet in all
256 paired zero-cue trials. The 16,272 retained samples yielded a
training-set residual RMSE of 0.00479 in normalized action units. The
learner's frozen P1a weights and normalization match the source tensors.

On the same 128 held-out nominal pairs used by the earlier PPO pilot, the
learned policy had a supported swing during the cue in every cued trial.
It made a qualifying touchdown in 126 trials, sustained load and retained
the required foot advance in 119, settled in 103, and completed the full
sequence in 99 (77.3%). All actors survived and all 128 zero-cue trials
stayed quiet. The 80% cued gate requires 103 completions at this sample
size. Of the 29 misses, 19 met the single-touchdown, load and retained
advance criteria and missed the final quiet window. The primary remaining
failure is settling after the step. The timed teacher completed 119 of
128 on the same initial positions, velocities, and cue onsets and stayed
quiet on all 128 zero-cue trials. The teacher and student both completed
91 trials. The teacher alone completed 28 and the student alone completed
eight. Neither validation replay was used for fitting. The held-out test
split was unused.

### P2 PPO fine-tuning from imitation

`--p2-step --cue-residual --warm-start` accepts a cue-residual actor with
matching motor, observation and step-and-stop contracts. It loads the base
and correction into a fresh PPO run with a new critic and optimizer.
The residual's input normalization stays fixed at the demonstration
statistics so PPO does not change the learned input scale as it collects
rollouts. Use `--warm-start-action-std-scale` to initialize exploration
from the saved standard deviation. The resulting PPO checkpoints can be
resumed with their saved normalization setting.

```powershell
python -m physical_actors.train.standing build/p2-step/imitation-ppo --p2-step --cue-residual --backend gpu --envs 4096 --iterations 151 --seed 0 --schedule fixed --learning-rate 0.00001 --warm-start build/p2-step/imitation/model.pt --warm-start-action-std-scale 0.08
python -m physical_actors.eval.step_stop build/p2-step/imitation-ppo/model_150.pt --backend gpu --episodes 128 --output build/p2-step/imitation-ppo/val-151.json --trace-output build/p2-step/imitation-ppo/val-151.npz
```

The pilot keeps the nominal reset, 1.2 s cue and zero-cue fraction from
the preceding residual pilot. It uses 24 control steps per update at
4,096 environments, giving a 14,843,904-step budget. Initial action
standard deviation during the cue is approximately 0.020 normalized
action units. Evaluation uses the same held-out pairs as imitation.

| Nominal validation checkpoint | Qualifying landing | Quiet final second | Complete step and stop | Quiet zero cue |
| --- | ---: | ---: | ---: | ---: |
| Imitation | 126/128 | 103/128 | 99/128 | 128/128 |
| PPO update 51 | 117/128 | 113/128 | 107/128 | 128/128 |
| PPO update 101 | 125/128 | 120/128 | 120/128 | 128/128 |
| PPO update 151 | 125/128 | 119/128 | 115/128 | 128/128 |

All trials survived. The training job ran through the fixed budget while
checkpoint evaluations ran separately. Update 101 was selected by
validation completions. The frozen P1a weights and the fitted residual
normalization stayed identical to the imitation checkpoint throughout the
run. The mean action standard deviation reached 0.02349 at update 151.

On the separate nominal test split (seeds 2,000,000 through 2,000,127),
update 101 completed 113/128 and imitation completed 107/128. Fine-tuning
raised qualifying landings from 124 to 125 and quiet stops from 110 to
115. The policies both completed 96 trials. PPO alone completed 17 and
imitation alone completed 11. Both preserved all 128 quiet zero-cue
trials and all trials survived. This is a single training seed and the
test comparison showed a smaller gain than validation. The nominal
one-step pilot gate passed. The broader P2 command-tracking gate remains
pending.

The test reports are `build/p2-step/imitation-ppo/test-101.json` and
`build/p2-step/imitation/test.json`. A one-update GPU resume restored
the PPO state and kept the residual normalization frozen.

### P2 one-step replay from mild off-balance starts

The imitation checkpoint and nominal PPO update 101 replayed 128 validation
pairs each on CUDA (seeds 1,000,000 through 1,000,127). Both panels used the
same collision-filtered stage 0 poses, yaw, and cue onset per seed. The first
panel cleared initial root velocity and the second kept the seeded linear
and angular velocities, bounded at 0.3 m/s and 0.3 rad/s respectively.
The cue stayed at 0.30 m/s for 1.2 s, followed by 1.8 s at zero command.
The paired control received zero command throughout. Both panels used mean
actions, the same physics, and no observation noise or domain randomization.

```powershell
New-Item -ItemType Directory -Force build/p2-step/varied | Out-Null
$checkpoints = @{
    imitation = 'build/p2-step/imitation/model.pt'
    ppo = 'build/p2-step/imitation-ppo/model_100.pt'
}
foreach ($policy in @('imitation', 'ppo')) {
    $out = "build/p2-step/varied/$policy"
    python -m physical_actors.eval.step_stop $checkpoints[$policy] --backend gpu --split val --episodes 128 --start-stage 0 --pose-only --output "$out-pose.json" --trace-output "$out-pose.npz"
    python -m physical_actors.eval.step_stop $checkpoints[$policy] --backend gpu --split val --episodes 128 --start-stage 0 --output "$out-pose-velocity.json" --trace-output "$out-pose-velocity.npz"
}
```

The cued columns are cumulative counts out of 128. Supported swing requires
cue-time contact loss, continuous contralateral contact, at least five
consecutive samples above 5 mm and a peak clearance of at least 2 cm in that
swing. The load column also requires the landing position to be retained at
the end. Quiet stop includes survival to the end of replay.

| Start | Policy | Quiet before cue | Supported swing | Single cued landing | Loaded and retained | Quiet stop | Quiet zero cue |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pose only | Imitation | 58 | 26 | 24 | 22 | 17 | 58 |
| Pose only | PPO 101 | 58 | 22 | 20 | 17 | 14 | 58 |
| Pose and velocity | Imitation | 55 | 19 | 18 | 16 | 15 | 55 |
| Pose and velocity | PPO 101 | 55 | 20 | 19 | 16 | 9 | 55 |

Both policies missed pre-cue quiet on the same starts. In the pose-only
panel 21 trials per policy fell before the cue and another 49 reached the
cue without a full quiet second. With initial velocity those counts were 24
and 49. Among trials that reached the cue quietly, establishing a supported
swing caused the largest remaining loss. In the pose-and-velocity panel,
seven of PPO's 16 loaded and retained steps missed the quiet stop compared
with one of imitation's 16. The policies both completed 10 pose-only trials
and seven pose-and-velocity trials. PPO alone completed four and two,
while imitation alone completed seven and eight.

The nominal validation lead from PPO did not carry over to either varied
panel, and neither policy cleared the varied step-and-stop gate. The
largest loss was in initial stabilization under the shared standing
policy. Stabilize the off-balance starts before widening the step-and-stop
training resets. The test split was unused for this comparison.

### P2 one-step replay with P1b standing policies

The next diagnostic paired the selected PPO update 101 actor with two
standing checkpoints trained on off-balance starts. It used the P1b
curriculum at update 100 (`build/p1b-from-scratch/curriculum/model_99.pt`)
and the continuation with larger pose offsets at update 150
(`build/p1b-curriculum-continuation/larger/model_149.pt`). Both standing
actors used their saved normalization and zero command input. The original
cue correction and its normalization stayed fixed. The source contracts
matched the rig, timing, action order and observation order, with the
standing command slot mapped to the zeroed command columns.

Each checkpoint ran in two configurations on the same nominal, pose-only
and pose-and-velocity validation pairs. In the first configuration the P1b
policy controlled the actor up to the first positive command, then handed
off to the complete original P2 policy. In the second, the P1b policy
replaced the frozen P1a base throughout, including when the existing
correction was active. The paired zero-cue trials kept the P1b policy
throughout in both configurations. Neither switch used advance knowledge of
the cue, set physical state during replay, or trained any weights.

Counts are out of 128 per condition. Within each cell, the three counts
are for nominal, pose-only, and pose-and-velocity starts respectively.

| Standing policy and control period | Quiet before cue | Complete step and stop | Quiet zero cue |
| --- | ---: | ---: | ---: |
| Original P1a base | 128 / 58 / 55 | 120 / 14 / 9 | 128 / 58 / 55 |
| P1b curriculum 100, before cue | 128 / 91 / 84 | 0 / 3 / 3 | 128 / 90 / 83 |
| P1b curriculum 100, throughout | 128 / 91 / 84 | 0 / 0 / 0 | 128 / 90 / 83 |
| P1b larger offsets 150, before cue | 128 / 83 / 72 | 43 / 15 / 21 | 128 / 83 / 72 |
| P1b larger offsets 150, throughout | 128 / 83 / 72 | 0 / 0 / 0 | 128 / 83 / 72 |

The longer-trained P1b handoff gained 19 combined-start completions and
lost seven on paired seeds. It also lost 79 nominal completions and gained
two. Both P1b policies brought every nominal trial to a quiet stance, but
the cue-time geometry differed. Median forward foot placement immediately
before the cue put the left foot 2.44 cm ahead of the right with P1a. The
P1b curriculum and larger-offset policies put the right foot 0.26 cm and
1.37 cm ahead, respectively. All nominal cued trials fell when either
P1b parent carried the existing residual through the cue.

The pre-cue and zero-cue comparisons verified equal initial states, cue
schedule, and outcome scores between the two switch configurations, with
traces agreeing within a numeric tolerance of `2e-6` in the regions with
identical controllers. Reports, traces and the audit are under
`build/p2-step/standing-base`. No substitution passed the step-and-stop
gate. Keep the nominal actor and test for feasible steps from the states a
P1b policy actually reaches at cue onset before fitting a new residual.

### P2 motor search from P1b cue-onset states

The offline search used the larger-offset P1b update 150 checkpoint. It
had the most complete pose-and-velocity trials when handing off to the
original P2 actor. Here it remained in control throughout, with a timed
motor correction added only during the 1.2 s, 0.30 m/s forward cue. Four
interior knots varied the leg and two chest motor targets, with a linear
ramp from and back to zero. The search kept the existing action bounds
and torque caps, ran the unchanged standing policy from reset to cue,
and scored each candidate with the same step-and-stop evaluator,
including the 1.8 s post-cue stop.

The CUDA search used six nominal and six mild pose-and-velocity starts
(seeds 3,056,000–3,056,011), each with paired zero cue. It evaluated 40
candidates per round, seeded with the previous P1a search archive and
perturbations around its selected sequence. It stopped after three
rounds when a single sequence completed all seven starts that reached the
cue quietly. Six were nominal and one was varied. The other five varied
starts missed pre-cue quiet regardless of candidate. The same seven
paired zero-cue trials stayed quiet throughout.

The selected sequence was replayed on 128 fresh pairs per start
condition (seeds 3,057,000–3,057,127), with the same yaw and cue onset
across conditions and the same pose in both varied panels. Each pair
started from identical physical state and followed the same standing
policy up to cue onset. The audit verified the command schedule,
pre-cue trace agreement within `2e-6`, and the absence of simulator
faults and invalid actions. Zero-cue trials recorded no qualifying
landings.

| Start condition | Quiet before cue | Complete step and stop | Complete among pre-cue quiet | Quiet zero cue |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 128 | 125 | 125/128 | 128 |
| Mild pose only | 84 | 69 | 69/84 | 84 |
| Mild pose and velocity | 74 | 59 | 59/74 | 74 |

All three nominal misses involved two qualifying touchdowns. On the
pose-and-velocity panel, 54 trials missed pre-cue quiet, including 19
that fell before the cue. Of the 15 misses after a quiet approach, ten
missed the single cued touchdown criterion, four missed sustained load
or retained placement, and one missed the quiet stop. Initial
stabilization remains the largest loss on varied starts.

This is a physical feasibility result for an offline, timed correction.
The nominal counts meet the pilot's numerical thresholds under that
correction. The autonomous P2 and P1b gates still apply. Use the sequence
to collect fresh nominal demonstrations and fit a cue-gated residual
over the frozen P1b actor. Evaluate the learned residual on paired
nominal and varied starts using only the observed cue and
proprioception. Keep the existing autonomous nominal policy as the
baseline. The scripts, metadata, sequence, reports and traces are
under `build/p2-step/p1b-cue-search`. The P2 test split was unused.

### P2 cue-residual imitation over P1b

The fixed sequence from the P1b motor search completed 241 of 256 new
nominal CUDA trials (seeds 3,058,000–3,058,255). All paired zero-cue
trials stayed quiet. The 241 successful rollouts supplied 17,352
cue-active observation and action-correction pairs. The fit used the
existing cue-gated actor and Adam for 100 epochs, with a learning rate
of 0.001, batches of 512, and seed 673944. Final training RMSE was
0.0050 in normalized action units. The standing weights and observation
normalizer were bitwise unchanged from the larger-offset P1b checkpoint.

The learned residual receives proprioception and the current command.
The demonstration phase is used only to label the teacher action and
summarize training error. The frozen P1b actor controls the entire
zero-cue trial and resumes sole control at the stop command.

The standard CUDA evaluator replayed the learned checkpoint on the same
128 validation pairs per condition as the existing P2 PPO update 101.
The timed teacher also replayed those exact starts using the same P1b
base. The audit verified matched initial poses, velocities, seeds and
cue onsets, agreement of pre-cue traces within `2e-6` within each pair,
and zero simulator faults or invalid actions.

| Start condition | P2 PPO complete | P1b imitation complete | Timed teacher complete | Quiet zero cue, PPO / imitation |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 120/128 | 119/128 | 116/128 | 128 / 128 |
| Mild pose only | 14/128 | 49/128 | 67/128 | 58 / 83 |
| Mild pose and velocity | 9/128 | 47/128 | 58/128 | 55 / 72 |

On the combined-start panel, the learned actor completed 40 trials
where PPO missed and dropped two PPO successes. Of its 81 misses,
56 were already nonquiet before the cue, including 18 falls. Among the
72 quiet starts, 18 missed a single qualifying cued touchdown and seven
more missed sustained load or retained placement. The timed teacher
completed 58 of those same 72 quiet starts, versus 47 for the learned
actor. Initial stabilization is the largest loss, with a remaining
post-cue gap between the nominal fit and its teacher.

The learned actor passes the nominal step-and-stop gate. Both varied
panels fall short of its numerical thresholds. Training starts and
the curriculum are unchanged, and the P2 test split was unused for this
fit. The imitation checkpoint, demonstration samples, CUDA reports and
audit are in `build/p2-step/p1b-imitation`.

### P1b stabilization continuation for step-and-stop

The continuation warm-started the larger-offset P1b update 150 actor and
its observation normalizer with a fresh critic and optimizer. It used the
standard mild pose-and-velocity reset bank with 25% nominal starts, seed
673955, and clean observations and dynamics. The standing objective added
the existing sustained-settling bonus at weight 0.5. PPO used a fixed
learning rate of `1e-5` and one quarter of the saved exploration standard
deviation at initialization. The 50-update cap at 4,096 environments and
24 steps per update was 4,915,200 control steps, within the mild stage.

The evaluation uses the original learned cue residual with its weights
and normalization held fixed. The continued standing actor supplies the
base action throughout the rollout, including during the cue. Checkpoints
at 21 and 50 updates are compared against the unchanged imitation actor
on the same paired validation starts. Advancement requires more trials
to reach the cue quietly and complete the step on the combined-start
panel, with the nominal gate still met.

| Start condition | Quiet before cue, original / 21 / 50 | Complete step and stop, original / 21 / 50 | Quiet zero cue, original / 21 / 50 |
| --- | ---: | ---: | ---: |
| Nominal | 128 / 121 / 99 | 119 / 55 / 0 | 128 / 121 / 99 |
| Mild pose only | 83 / 75 / 73 | 49 / 9 / 0 | 83 / 75 / 73 |
| Mild pose and velocity | 72 / 76 / 61 | 47 / 13 / 0 | 72 / 76 / 61 |

Each condition used 128 paired CUDA trials. Update 21 gained seven quiet
approaches and lost three on the combined-start panel. It lost 34 of the
original actor's complete trials and gained zero. Update 50 lost further
quiet approaches and completed zero steps across all three panels.
Both checkpoints missed the nominal gate, so retain the original
imitation actor and leave the reset curriculum unchanged. The P2 test
split remained unused.

Reciprocal handoffs separated the effect of update 21 before the cue
from its effect during the step and stop. Both handoffs used the observed
onset of the forward command and kept the same residual. The paired
zero-cue trial stayed with its initial standing actor. The audit
verified identical initial states and agreement with the corresponding
unswitched actor on the pre-cue and zero-cue traces within `2e-6`.

| Standing base before cue / from cue onward | Nominal completions | Mild pose-and-velocity completions |
| --- | ---: | ---: |
| Original / original | 119/128 | 47/128 |
| Update 21 / original | 121/128 | 41/128 |
| Original / update 21 | 92/128 | 19/128 |
| Update 21 / update 21 | 55/128 | 13/128 |

Using update 21 from the cue onward caused the larger loss on combined
starts. With the original approach preserved, single qualifying cued
touchdowns among the 72 quiet starts fell from 54 to 25. Changing the
approach alone cost six completions on that panel. The diagnostic
replays implicate compatibility between the continued base and the
fixed cue residual in addition to pre-cue stabilization. The training
run, composite checkpoints, handoff reports, and audits are under
`build/p2-step/p1b-stabilization`.

### P2 nominal two-step pilot

The original P1b imitation actor completed 127 of 128 nominal one-step
test trials and kept all 128 paired zero-cue trials quiet. On the nominal
validation split with a 2.4 s cue, it survived all 128 trials and produced
a first touchdown in all of them. None had a qualifying second step.

`--p2-two-step` keeps the 0.30 m/s cue, randomized onset from 1.7 to
2.3 s, and 1.8 s stop window. It increases the cue duration to 2.4 s and
the default episode length to 6.5 s. Both supported swings must begin on
cue and can land during the stop window. A qualifying landing requires
12 cm of forward travel from liftoff and an 8 cm lead. The first foot
must sustain load before the opposite foot can qualify. Both must
sustain load and retain at least 10 cm of travel at the quiet stop.
A third qualifying touchdown invalidates completion. The paired gate
requires 80% cued completion and 80% quiet zero-cue controls. The
two-step pilot is optional for active ragdoll recovery work.

The usual evaluator reads the step target from the checkpoint. Override
it to score a one-step checkpoint under the longer cue. Training accepts
the one-step cue-residual weights and normalizers as a warm start for
the two-step objective. PPO resume checks the recorded objective.
Step-and-stop training rejects `--validate-every`. Run the paired
`physical_actors.eval.step_stop` evaluator on saved checkpoints to
check the gate.

```powershell
python -m physical_actors.eval.step_stop build/p2-step/p1b-imitation/model.pt --backend gpu --split test --episodes 128
python -m physical_actors.eval.step_stop build/p2-step/p1b-imitation/model.pt --backend gpu --split val --episodes 128 --steps 2
python -m physical_actors.train.standing build/p2-two-step-shell --backend gpu --p2-two-step --cue-residual --envs 128 --iterations 1 --seed 673961 --warm-start build/p2-step/p1b-imitation/model.pt
```

The two-step baseline used the same yaw, initial state and cue onset as
the one-step validation replay. The right foot landed a median 30.4 cm
ahead of the left. The highest supported lift of the trailing foot during
the cue was a median 6.2 mm, versus the 20 mm lift criterion. Each step
needs an 8 cm lead at touchdown, so the first landing leaves a large
distance to close for the second step.

The offline search kept the first 1.2 s of the one-step correction and
varied four motor-offset knots in the second half of the cue. A second
search used a mirrored one-step seed and added credit for transferring
load to the stance foot and advancing the trailing foot. Each search used
seed 673961, 40 candidates per round for at most 16 rounds, and eight
paired nominal starts from seeds 3059000–3059007. The searches did not
give the elapsed cue time to any learned actor.

On fresh demonstration starts (seeds 3060000–3060255), both selected
sequences produced 249 first landings and zero qualifying second steps.
The mirrored search with load-transfer shaping raised the median
supported trailing lift in the second half of the cue from 7.3 mm to
9.7 mm. Its peak was 17.3 mm. Quiet stops fell from 253 to 8, and six
trials fell. Both teachers kept 256 of 256 paired zero-cue trials quiet.
Neither produced a successful demonstration for imitation.

A PPO warm start kept the P1b standing base and both observation
normalizers frozen. It trained the cue correction for 51 updates with
2,048 environments and 24 control steps per update, for 2,506,752 control
steps total. The run used seed 673962, a fixed learning rate of 0.00001
and 0.08 times the source action standard deviation at initialization.
The validation replay matched all 128 initial states and cue schedules to
the frozen baseline. Pre-cue and zero-cue traces agreed within 0.000002.

| Nominal CUDA validation | Frozen one-step actor, longer cue | PPO update 51 |
|---|---:|---:|
| At least one qualifying landing | 128/128 | 121/128 |
| Qualifying alternating second step | 0/128 | 0/128 |
| Complete two-step trial | 0/128 | 0/128 |
| Cued survival | 128/128 | 128/128 |
| Quiet cued stop | 120/128 | 115/128 |
| Quiet paired zero-cue trial | 128/128 | 128/128 |

PPO made one second geometrically qualifying touchdown with the same
right foot. The median supported left-foot lift remained about 6 mm.
Keep the original one-step checkpoint and hold back the two-step test
split while the validation gate is unmet.

The CUDA reports, traces, offline search scripts and PPO checkpoint are
under `build/p2-two-step`. The held-out one-step report and trace are
under `build/p2-step/p1b-imitation`.

#### Joint two-step feasibility search

The joint search used two sets of four additive motor-offset knots on 14
trunk and leg motors. It varied both durations and the second onset and
seeded the search with the one-step sequence and its mirror. The standing
base remained frozen and the corrections ran only during the forward cue.
Both searches used the exact two-step scorer, the same eight paired nominal
starts (seeds 3061000–3061007), and 48 candidates per round for 28 rounds.
The second search started from the first search's round-10 leader and
added credit for unloading the trailing foot. Its initial population
also tested more trailing-knee flexion, hip flexion and trunk roll.
Both searches used seed 673963 on CUDA.

The frozen one-step actor and both selected sequences replayed the same
128 fresh starts (seeds 3062000–3062127) with identical initial states and
cue schedules. All trials survived, and all 128 paired zero-cue trials
stayed quiet in each replay.

| Fresh nominal CUDA replay | Frozen one-step actor | Joint search | Joint search with load transfer |
|---|---:|---:|---:|
| Qualifying first touchdown | 128 | 126 | 127 |
| First touchdown sustained load | 122 | 113 | 127 |
| Median lead at first touchdown | 30.1 cm | 11.6 cm | 15.1 cm |
| Peak supported trailing-foot lift after first touchdown, within the cue | 2.8 mm | 0 mm | 13.5 mm |
| Qualifying alternating second step | 0 | 0 | 0 |
| Quiet cued stop | 121 | 128 | 105 |
| Complete two-step trial | 0 | 0 | 0 |

With load-transfer shaping, the trailing foot averaged less than 10% of
body weight over at least one 100 ms interval after the first touchdown
in 126 trials, while the lead foot carried at least 20% throughout the
interval. The corresponding counts were 45 for the frozen actor and zero
for the shorter placement alone. The transfer variant advanced the
trailing foot by as much as 15.7 cm from liftoff during supported swing,
but missed the 20 mm lift criterion on every trial. Reliable trailing
clearance and the final quiet stop both remain open. No sequence
produced a completed trial for imitation.

The local experiment script, CUDA reports and traces are under
`build/p2-two-step` (`joint_search.py` and `joint/`). The two-step
test split remains held back.

#### Trailing-foot clearance diagnostic

The load-transfer sequence was replayed on 32 nominal CUDA starts (seeds
3064000–3064031). The replay logged the left hip, knee and ankle pitch
targets, measured angles, last-substep control torques and the heights of
all eight foot collider corners. The lowest corner matched the production
clearance measurement. The first landing was on the right in every trial.

At peak trailing-foot clearance, the median knee target was −0.22°
and the measured knee angle was −2.26°. The hip still lagged its target
by a median 5.91°. Over the supported swing samples with positive
clearance, the hip, knee and ankle torques reached at most 26%, 9% and 3%
of their respective caps. At the peak, the right foot carried a median
96% of body weight. The lowest left corner sat a median 51.7 mm below the
collider center, versus 50 mm for the level box. These measurements point
to limited vertical motion of the collider center during the swing.

A sweep of 34 phase-local corrections plus the unmodified sequence used
the first eight starts and paired zero-cue controls. The corrections varied
left hip and knee flexion and ankle pitch after the first touchdown within
the existing action mapping. The strongest candidate peaked at 13.3 mm.
The mapping allows only 0.045 rad (2.58°) of knee flexion target from
neutral because its scale is set by the smaller extension range.

A second sweep used an offline knee target offset after action mapping,
with the same joint position limits and torque caps. It tested 24
combinations of knee offsets, hip and ankle corrections and pulse
timings on the same eight starts. The selected combination used a
0.35 rad peak knee flexion offset and +0.20 normalized corrections at
the hip and ankle, centered at control step 110 of the cue with a
30-step radius. It cleared 20 mm on two of eight starts.

The selected corrections and the original sequence replayed 128 fresh
paired CUDA starts (seeds 3065000–3065127). Starting states, cue schedules
and zero-cue traces matched across runs. All 128 zero-cue trials stayed
quiet for each sequence, and all cued trials sustained load on the first
foot after landing.

| Fresh nominal CUDA replay | Original load-transfer sequence | Best standard correction | Larger knee target offset |
|---|---:|---:|---:|
| Median supported trailing-foot lift | 10.1 mm | 10.3 mm | 17.9 mm |
| Peak supported trailing-foot lift | 12.7 mm | 13.4 mm | 21.7 mm |
| Trials reaching 20 mm | 0 | 0 | 29 |
| Quiet cued stop | 104 | 93 | 119 |
| Survived | 128 | 126 | 127 |
| Complete two-step trial | 0 | 0 | 1 |

With the larger knee offset, the median knee target at peak clearance
was −16.9°, the knee reached −18.7°, and the collider center was about
9 mm higher than in the original sequence. The first foot carried at
least 20% of body weight throughout the measured positive-clearance
swings. The trailing foot landed at least 8 cm ahead of the first foot
on its next ground contact in only 11 trials. The one complete trial was
seed 3065091. This was an offline target ablation. The production action
mapping, scorer and policy checkpoints are unchanged. Scripts, reports and
traces are under `build/p2-two-step` (`clearance*.py` and
`joint/clearance/`). The nominal pilot gate remains open.

#### P2 trailing-foot placement pilot

The pilot held the load-transfer sequence fixed and varied the trailing hip
drive and knee target after the first step. It screened 48 timing and amplitude
combinations on eight paired nominal CUDA starts (seeds 3066000–3066007).
The original sequence and the previous larger-knee correction served as
controls. The grid used separate hip and knee timing, with a choice of how
quickly to release knee flexion before contact. The ankle pulse stayed fixed.
Joint position margins and torque caps still applied.

The existing two-step evaluator ranked full completions first, then sustained
load on both feet and qualified second steps. The placement diagnostic measured
clearance during a supported swing and forward travel and relative advance
at the return to contact for that same swing. The diagnostic measured each
foot's advance from its own cue origin. The evaluator's touchdown lead uses
both feet in the same frame. The top two candidates each completed one of
eight screen trials. Both peaked their added knee flexion at cue step 116
and released it over 18 control intervals. The two candidates and the previous
larger-knee correction were replayed on 128 fresh paired nominal starts
(seeds 3067000–3067127).

| Trials out of 128 | Previous correction | Earlier hip drive | Later hip drive |
|---|---:|---:|---:|
| At least 12 cm travel and 8 cm more advance than the other foot at touchdown | 7 | 37 | 81 |
| Touchdown meeting those diagnostic placement and swing clearance criteria | 5 | 8 | 13 |
| Qualified second step with sustained load on both feet | 0 | 3 | 10 |
| Quiet cued stop | 117 | 106 | 83 |
| Survived | 126 | 120 | 120 |
| Complete two-step trial | 0 | 3 | 7 |
| Quiet paired zero-cue control | 128 | 128 | 128 |

The later hip drive peaked at cue step 117 with a +0.45 normalized
correction, while the earlier drive peaked at step 104 with +0.30. Both
used a peak 0.35 rad of extra knee flexion. The audit verified that the
first touchdown and six frames of sustained load preceded the earliest
correction in all 127 trials with a first touchdown. The remaining trial
missed the first touchdown in all three variants. Initial states, pre-correction
traces, and zero-cue traces were paired. Logged targets and applied motor
torques stayed within their limits.

The later drive increased trailing-foot advance. Of the 81 trials that met
the diagnostic placement criteria, 13 also met swing clearance at the same
touchdown. Of the 10
trials with two qualified, loaded steps, three retained both placements and
survived but missed the quiet-stop window. The best timed correction completed
7 of 128 trials (5.5%), below the 80% cued gate. This was an offline motor
target experiment. No policy was fit and the two-step test split remains
reserved. The scripts `placement_grid.py`, `placement_confirm.py`, and
`placement_audit.py` are under `build/p2-two-step`. Reports and traces are
under `joint/clearance/` within that directory.

#### P2 contact-triggered second-swing pilot

The offline controller waited for the first right-foot touchdown and 100 ms
of sustained load before changing motor targets. It ramped the left knee
toward flexion and used separate hip and ankle offsets to move the trailing
foot forward. Knee release used the measured sole clearance in a supported
swing, with a timed release if the foot failed to reach the clearance target.
The braking ablation kept the same swing and used forward pelvis velocity to
adjust the grounded ankles for up to 14 control intervals from a qualifying
second touchdown.

The screen compared 24 contact-triggered settings with the best timed
correction on 12 paired nominal CUDA starts (seeds 3068000–3068011).
The selected setting ramped toward 0.35 rad of extra knee flexion over
26 intervals, released it over 18 intervals, and used peak normalized hip
and ankle offsets of 0.52 and 0.20. It qualified three second steps and
completed one full trial on the screen. The timed controller qualified zero
second steps on the same starts.

Confirmation used 128 new paired nominal CUDA starts (seeds 3069000–3069127).
All variants had identical first touchdowns and sustained first-foot load.

| Trials out of 128 | Timed correction | Contact-triggered swing | Contact swing with braking |
|---|---:|---:|---:|
| Touchdown after a supported swing that meets clearance | 13 | 29 | 29 |
| Touchdown meeting both 12 cm travel and 8 cm lead | 54 | 8 | 8 |
| Second step qualified and both feet sustained load | 13 | 7 | 7 |
| Quiet cued stop | 84 | 41 | 38 |
| Survived | 122 | 92 | 92 |
| Complete two-step trial | 11 | 6 | 3 |
| Quiet paired zero-cue control | 128 | 128 | 128 |

The contact-triggered swing cleared the floor more often and placed the
trailing foot sufficiently far ahead less often. It gained three full
completions and lost eight relative to the paired timed correction.
Knee release followed measured clearance in 29 trials and the time bound
in the other 99. Braking activated on the seven
qualifying second touchdowns. At 100 ms its paired median change in forward
pelvis velocity was −0.0002 m/s. It turned three otherwise complete trials
into failures of the quiet-stop criterion.

The audit checked paired initial states, traces through the first
intervention, traces before braking, and all zero-cue rollouts. Position
targets stayed within the existing margins and sampled motor torques stayed
within their caps. The 80% cued gate remains open. This offline experiment
kept the free root and the production action contract. No imitation or PPO
ran, and the two-step test split remains reserved.

The scripts `contact_swing.py` and `contact_audit.py` are under
`build/p2-two-step`. Reports and traces are in `joint/clearance/`
within that directory. Use `contact-confirm-absolute.json` for the
confirmation geometry, which uses both foot centers in the same frame.

#### P2 directional knee feasibility

The offline replay applied the existing directional scale formula to the
left knee during the forward cue. It allowed up to 0.40 rad of target
flexion from neutral, compared with 0.045 rad under the symmetric mapping.
The targets used normalized actions clipped to `[-1, 1]` and the original
joint margins and torque caps. The frozen base received the actual clipped
previous action. Outside the cue, the replay used the original mapping for
every joint.

The search varied the durations and relative timing of both steps, the
first step's pitch and roll gains, and the second swing's knee, hip and
ankle pulses. It ran 14 rounds of 28 settings on 12 paired nominal CUDA
starts (seeds 3070000–3070011, search RNG seed 673974). The selected setting
completed 11 of those trials. The 128 fresh paired starts below use
seeds 3071000–3071127.

| Trials out of 128 | Timed correction | Same timing with bounded knee actions | Optimized bounded actions |
|---|---:|---:|---:|
| First landing sustained load | 128 | 55 | 128 |
| Second swing met clearance, travel and lead | 10 | 3 | 106 |
| Second step qualified and both feet sustained load | 10 | 3 | 106 |
| Quiet cued stop | 86 | 102 | 95 |
| Survived | 125 | 128 | 127 |
| Complete two-step trial | 3 | 0 | 81 |
| Quiet paired zero-cue control | 128 | 128 | 128 |

Simply encoding the previous timing as bounded actions changed the action
history seen by the frozen base and reduced first-step loading. Re-optimizing
both steps restored first-step loading and produced 106 trials with two
loaded landings. All 106 survived and retained both placements, and 25 of
them missed the final uninterrupted quiet second. The optimized replay
stayed within the directional knee range without clipping its requested
knee action. The audit verified matching initial poses and velocities,
matching pre-cue and zero-cue traces, valid target margins, and sampled
motor torques within caps.

The optimized teacher reached 63.3% cued completion, below the 80% pilot
gate. The search used timed corrections for offline feasibility. The
checkpoint action contract and the learned actors were left unchanged.
The script is `build/p2-two-step/directional_search.py`. Reports and traces
are `directional-screen.json` and `directional-confirm.{json,npz}` under
`build/p2-two-step/joint/clearance`. The two-step test split remains reserved.

#### P2 settling after the second landing

The settling diagnostic reproduced the optimized replay on seeds
3071000–3071127 and recorded pelvis velocity, torso tilt and contacts at
each control step. All 25 trials that loaded both placements but missed the
stop exceeded the 0.10 m/s planar speed limit during the final second. Ten
also lost simultaneous foot contact. None exceeded 5° of torso tilt or
made non-foot contact during that second. At cue-off, median planar speed
was 0.376 m/s in those 25 trials and 0.322 m/s in the 81 completions. Median
leftward speed was 0.354 and 0.253 m/s, respectively, in the pelvis heading
frame at cue-off. Every one of the 25 misses was quiet by the final sample.

The offline screen compared 31 settings on 16 paired nominal CUDA starts
(seeds 3072000–3072015). Each changed normalized hip or ankle actions only
after the second qualifying touchdown and while the forward cue was active,
with an eight-control-step fade to zero at cue-off. The best setting added
`-0.50` pitch and `+0.50` roll to both hips and completed 13 trials. A
`+0.50` pitch offset at both ankles completed 12 trials. The unchanged
teacher completed 7. Both settings were selected for confirmation on seeds
3073000–3073127.

| Trials out of 128 | Unchanged | Hip pitch and roll | Ankle pitch |
|---|---:|---:|---:|
| Both landings sustained load | 97 | 97 | 97 |
| Quiet cued stop | 95 | 112 | 114 |
| Complete two-step trial | 71 | 88 | 90 |
| Survived | 128 | 128 | 128 |
| Quiet paired zero-cue control | 128 | 128 | 128 |

The ankle correction gained 21 completions and lost two on the same starts.
Traces matched through the second touchdown and throughout zero-cue trials.
Second-step qualification and sustained load stayed at 97, which puts the
103-trial cued gate out of reach from settling changes alone on this panel.
With the ankle correction, seven trials with two loaded landings still
missed the final quiet second. The offline teacher uses the task's
touchdown tracker to trigger the correction. The official test split is
reserved for a learned actor.

Run `python -m build.p2-two-step.settling` with `diagnostic`, `screen`, or
`confirm` in that order. The script uses the existing directional search
report and checkpoints. Results and replay data are under
`build/p2-two-step/joint/clearance/settling-*`.

#### P2 first-step travel and trailing-leg selection

The audit replayed the production step tracker against the saved contact,
clearance and placement traces from the ankle-correction panel. In 22 of
the 31 trials without two loaded landings, the early right swing missed
only the 12 cm liftoff-relative travel requirement. Its median travel was
11.85 cm. The later left swing became the first qualifying landing in all
22 trials and finished loading at control steps 123–126 of the 144-step
cue. Of the nine trials that qualified the right landing first, eight
missed the left swing's clearance requirement and one missed its lead
distance. Every qualifying second landing in the panel sustained load.

The screen replayed the 31 misses and nine trials with both landings loaded.
Four variants added bounded right hip, knee and ankle targets after an
observed and loaded left first step. Six variants added a small right hip
pitch pulse near the early right touchdown. Both experiments kept the
cue-only ankle correction after the second qualifying touchdown.

All four side-switch settings triggered on the same 22 late left landings
and completed nine trials, matching the baseline. The selected early
correction added a triangular pitch pulse to the right hip's normalized
action, peaking at `+0.06` on control step 63 with a radius of 13 steps.
It qualified the right landing first in 39 of 40 trials, loaded both
landings in 34, and completed 32.

| Trials out of 128, seeds 3074000–3074127 | Baseline with ankle settling | Late side switch | Early right hip pulse |
|---|---:|---:|---:|
| Right foot qualified first | 110 | 110 | 127 |
| Both landings sustained load | 105 | 105 | 113 |
| Loaded both and missed the quiet stop | 7 | 7 | 22 |
| Complete two-step trial | 98 | 98 | 91 |
| Survived | 128 | 128 | 127 |
| Quiet paired zero-cue control | 128 | 128 | 128 |

The late switch triggered 17 times and produced no additional qualifying
second landings. The early pulse gained 18 completions and lost 25 on
matched starts. All 113 trials with two loaded landings retained both
placements, but 22 missed the final quiet second. Median qualifying
second touchdown stayed at step 119. Both interventions fell below the
103-trial cued gate in this scripted teacher experiment.

Run `python -m build.p2-two-step.swing_side` with `diagnostic`, `screen`,
and `confirm` in order. Reports are `swing-side-*.json` and the paired
confirmation trace is `swing-side-confirm.npz` under
`build/p2-two-step/joint/clearance`.

#### P2 selective first-step hip pulse

The right foot was still in contact before the first active tick of the
original hip pulse on both saved panels. The early triggers therefore used
the right foot's lead relative to the left foot or its forward speed over
the previous four control intervals. A later trigger used forward speed
once the right foot had lifted. Each trigger latched once during the cue
and used only state measured before the pulse. All variants kept the
same cue-only ankle correction after the second qualifying touchdown.

On the earlier 128-start panel, the lead trigger flagged 16 of 22 right
swings that missed only travel, out of 40 activations. On the second panel
it flagged 14 of 18, out of 49 activations. The second panel already had
matched rollouts with and without the original pulse. Selecting between
those rollouts using the lead trigger gained 14 completions and lost nine,
for an estimated 103 of 128 versus 98 with ankle settling alone. The
early speed trigger estimated 102 of 128. These estimates used saved
diagnostic panels to choose signals and required a fresh replay.

The 64-start CUDA screen used seeds 3075000–3075063 and ranked variants
by completed trials. Ankle settling alone completed 47, the uniform pulse
51, the early lead trigger 52, and the early speed trigger 53. The later
speed trigger completed 51 with a peak of `+0.06` and 45 with `+0.12`.
All 64 paired zero-cue trials stayed quiet for each variant. The selected
trigger applies the original pulse when the right foot's world motion
along the initial heading averages at least 0.2084 m/s over the four
control intervals before cue step 51. It activated on 27 of the 64
starts, gaining ten completions and losing four on matched starts.

| Trials out of 128, seeds 3076000–3076127 | Ankle settling alone | Uniform hip pulse | Speed-triggered hip pulse |
|---|---:|---:|---:|
| Hip pulse applied | 0 | 128 | 60 |
| Both landings sustained load | 105 | 109 | 115 |
| Loaded both and missed the quiet stop | 6 | 18 | 17 |
| Complete two-step trial | 99 | 91 | 98 |
| Survived | 128 | 128 | 128 |
| Quiet paired zero-cue control | 128 | 128 | 128 |

The speed trigger gained 15 completions and lost 16 on matched starts.
Its additional loaded landings did not improve full completion because
more trials missed the final quiet second. An exploratory calculation
using the fixed lead rule on this panel estimated 97 completions by
selecting between the paired baseline and uniform-pulse rollouts. The
live speed-trigger results matched the same replay-selection method for
every recorded outcome. Keep ankle settling alone as the offline
baseline. The 103-trial cued gate remains open and all variants are
scripted teacher experiments.

Run `python -m build.p2-two-step.selective_travel` with `diagnostic`,
`screen`, and `confirm` in order. Reports are `selective-travel-*.json`
under `build/p2-two-step/joint/clearance`, with paired traces for the
screen and confirmation.

## Provisional physical model

`python -m physical_actors.actors.humanoid.rig build/humanoid_v0 --rig humanoid_v0` writes MJCF
and ordered joint metadata. The model has a free root, 13 bodies, 26 hinge
motors and 70 kg total mass; +Z is up, +Y is forward and +X is the actor's
right. The elbow range bends the forearm forward and the knee range bends the
shin backward from the straight pose. Body dimensions,
joint limits, motor gains and visual bone associations are starting estimates.
In particular, the straight neutral pose, joint signs, inertia, anatomical
limits and skin alignment have not been validated. The visual bone associations
are region labels only, not a skinning or animation-retargeting transform.
Per-joint action scales are deliberately conservative near asymmetric limits;
they need review before training, especially the knees and elbows.

`python -m physical_actors.actors.humanoid.smoke --backend cpu --rig humanoid_v0` creates two
Genesis environments, commands the motors and checks finite state and subset
reset isolation for positions, velocities and position-controller behavior. It
steps once after the reset to check motor forces against the expected targets.
It reports the observed motor-force-to-cap ratio and root
height. It is an integration probe, not a standing or motor calibration test.
In this sandbox, setting `NUMBA_CACHE_DIR` and `QD_OFFLINE_CACHE_FILE_PATH` to
writable temporary directories avoids cache permission errors. The output maps
Genesis geometry indices to link names to help interpret collision warnings.
Both probes report the requested and resolved Genesis backends separately, so
a GPU request that falls back to CPU is visible in the output.

Genesis 1.5.0 initially filtered the pelvis against both forearms because their
neutral collision shapes overlapped. Increasing the shoulder offset from 0.19
to 0.21 m removed that warning in the 60-step CPU smoke run. This is a
provisional geometry adjustment, not validation of self-collision throughout
the joint ranges or of visual alignment.

`python -m physical_actors.actors.humanoid.motor_probe --backend cpu --rig humanoid_v0` measures
each hinge independently in both directions using 52 batched environments. It
reports final and maximum displacement as fractions of the requested offset,
sampled settling time within 5% of the target, and the largest observed
motor-force-to-cap ratio. Settling time is the final entry into the band during
the measured window; `null` means the last sample remains outside it. It cannot
guarantee that the response stays settled after the window. Targets are clipped inside
the joint limits, so the magnitude may differ by direction. This diagnostic
uses a free root without gravity, ground or self-collision; it checks coordinate
response, not anatomical direction or loaded motor performance. The sampled
maximum is not a continuous-time peak force measurement. Use `--kd-scale` to
experiment with damping without changing the exported rig.

With Genesis 1.5.0 on CPU, 60 steps and a 0.3 rad request, all 52 responses
ended in the commanded coordinate direction and the largest observed
motor-force-to-cap ratio was 0.375. The baseline had 30 of 52 responses
overshoot by more than 10%, and 32 did not settle within
0.15 s. Doubling damping reduced those to 20 overshooting responses but raised
the number taking longer than 0.15 s to 50; maximum overshoot fell from about
44% to 23%. Knee and elbow targets are smaller where joint limits require it.
Neither setting meets the proposed response goal, and gains and loaded responses
still require tuning and validation.

## Standing training

The standing entry point uses Genesis World 1.5.0, RSL-RL 6.0.0, PyTorch,
TensorDict and TensorBoard. Use a PyTorch build appropriate for your backend.
From the repository root, run a short CPU integration check and resume it in a
new directory:

```powershell
python -m physical_actors.train.standing build/stand-smoke --envs 4 --steps 8 --episode-seconds 0.1 --iterations 1
python -m physical_actors.train.standing build/stand-resume --envs 4 --steps 8 --episode-seconds 0.1 --iterations 1 --resume build/stand-smoke/model_0.pt
```

For the 64-environment CUDA smoke, run:

```powershell
python -m physical_actors.train.standing build/stand-gpu-smoke --backend gpu --envs 64 --episode-seconds 0.25 --iterations 2
```

The trainer stops if Genesis falls back to CPU. The default 10-second episode
and 24-step rollout match the nominal standing setup. The shortened episodes in
the smoke commands exercise timeouts and automatic resets.

Each run writes `contract.json`, `run.json`, TensorBoard metrics and
`model_*.pt` checkpoints. The contract records the ordered joint and
observation layouts, timing, action mapping and MJCF hash. Resume uses the same
environment, rollout settings, backend and package versions. It restores the
models, optimizer, iteration and host/PyTorch RNG state and starts fresh
simulator episodes. Simulator state and an in-progress rollout are outside the
checkpoint.

Standing uses a free root, random start yaw and neutral motor targets at
reset. Each control step holds the target across two physics steps. Foot
observations use plane contact only. Contact flags use the largest vertical
force sampled across those steps, and the support reward uses the average.
The critic adds root height, world velocity and ground contacts to the actor's
92 proprioceptive values. Automatic reset clears contact observations, previous
action and episode counters for finished environments. Failure takes precedence
when it coincides with a timeout.

The smoke checks the training loop and checkpoint path. The straight start,
symmetric joint scales, and motor gains are provisional. A short smoke does
not establish a standing policy or the scale at which to run a full training job.

### P1a batch profile

On the RTX 5060 Ti, each batch used 12 nominal PPO updates of 24 steps per
environment. Throughput is the median of updates 4 through 12, including
rollout collection and PPO optimization. GPU memory is the maximum
device-wide value sampled once per second. The idle desktop used about
1,900 to 1,975 MiB during these runs.

| Environments | Environment steps/s | Sampled peak GPU memory |
| ---: | ---: | ---: |
| 256 | 10,153 | 2,590 MiB |
| 1,024 | 36,839 | 3,182 MiB |
| 4,096 | 109,069 | 5,397 MiB |
| 8,192 | 156,366 | 8,309 MiB |

On an NVIDIA GPU, run the profiler to create the local
`build/p1a-profile/selection.json`. It measures all four batches and
selects the smallest successful batch within 90% of the best median
throughput. The measured selection above was 8,192. The training command
uses the local selection and copies its measurements into `run.json`.
At 8,192 environments the 300-update cap is 58,982,400 environment steps per seed.

```powershell
python -m physical_actors.train.profile_standing build/p1a-profile
$profile = 'build/p1a-profile/selection.json'
$selection = Get-Content $profile -Raw | ConvertFrom-Json
$env:CUDA_VISIBLE_DEVICES = $selection.gpu_uuid
python -m physical_actors.train.standing build/p1a/seed-0 --backend gpu --seed 0 --envs $selection.selected_num_envs --iterations 300 --steps 24 --validate-every 50 --profile $profile
```

Repeat with seeds 1 and 2 in separate run directories. Every 50 updates the
trainer saves a checkpoint and pauses training for 1,000 validation episodes.
It stops when at least 80% survive 10 seconds, mean torso tilt is below 5
degrees, sampled motor saturation is below 1%, and no simulator faults or
invalid actions occur. The checkpoint reports and `outcome.json` record
whether the cap or the validation gate ended the run.
For P1b periodic validation, the trainer requires 80% survival on the
varied-start panel and 80% quiet supported recovery on the separate
standard kick panel. Earlier experiment summaries retain the thresholds
used at the time.

## Standing evaluation

Evaluate on validation starts when choosing a checkpoint. After choosing it,
run it and the zero-action baseline on the separate test starts. Omit
`--checkpoint` for zero action, which commands the neutral joint targets
through the same PD motors. The commands below assume the CUDA backend.

```powershell
python -m physical_actors.train.standing build/standing-pilot --backend gpu --envs 64 --iterations 51
python -m physical_actors.eval.standing --backend gpu --split val --checkpoint build/standing-pilot/model_0.pt --output build/standing-pilot/val-0.json
python -m physical_actors.eval.standing --backend gpu --split val --checkpoint build/standing-pilot/model_50.pt --output build/standing-pilot/val-50.json
python -m physical_actors.eval.standing --backend gpu --split test --checkpoint build/standing-pilot/model_50.pt --output build/standing-pilot/test-selected.json
python -m physical_actors.eval.standing --backend gpu --split test --episodes 64 --output build/standing-neutral-test.json
```

The evaluator runs the actor's deterministic mean action. It verifies the
checkpoint's adjacent `contract.json` and allows the evaluation batch size
and time limit to differ from training. Nominal trials start with fixed,
seeded yaws and run for up to 10 seconds. Validation and test use separate
seed ranges and the same starts for every policy in each split.

Reports include per-episode outcomes and elapsed times, mean torso tilt and
pelvis height error, the fraction of sampled motor efforts reaching at least
95% of their caps, the control-step joint-limit fraction, and estimated foot
slip distance. Metrics stop at each trial's first termination and include that
step's pre-reset state. Falls, timeouts, simulator faults, and invalid policy
actions have separate outcomes. Use `--episodes 1000` for the full nominal
split described in the plan. The P1a gate uses the full test split, and
comparisons across training settings require multiple training seeds.

The first CUDA pilot ran 51 PPO updates (78,336 environment steps) with
training seed 0. Checkpoint 50 outlasted checkpoint 0 on validation (2.92 s
versus 2.60 s mean time to fall), so it was selected for the held-out test.

| Policy | Survived 10 s on test | Mean time to fall | Mean torso tilt | Motor saturation |
| --- | ---: | ---: | ---: | ---: |
| Neutral PD (zero action) | 0 / 64 | 3.50 s | 8.41° | 0% |
| PPO checkpoint 50 | 0 / 64 | 2.91 s | 9.01° | 0% |

Both policies fell on all test starts. The PPO learning rate ended all 51
updates at `1e-5`. A five-update rerun logged each minibatch KL. Before the
first optimizer step, KL was zero. It reached 0.060 after that step, above
the adaptive schedule's reduction threshold of 0.020. On subsequent updates
the rate increased early in the minibatch sequence and dropped back to the
floor by the end. Run logs, checkpoints, and reports are written under
`build/`.

Use `--schedule fixed --learning-rate 0.0001` to compare with a fixed learning
rate. Add `--directional-action-scale` to allow up to 0.4 rad of elbow or knee
flexion while retaining the smaller offsets toward extension. The action
contract records both ordered scales when this option is enabled. Zero
action targets the same neutral pose under either mapping.

Each fixed-rate pilot used seed 0, 64 CUDA environments and 51 PPO updates
(78,336 environment steps). The two final checkpoints were evaluated on the
same 64 validation starts as the original pilot and the neutral baseline.

| Policy | Survived 10 s | Mean time to fall | Mean torso tilt |
| --- | ---: | ---: | ---: |
| Neutral PD | 0 / 64 | 3.50 s | 8.41 degrees |
| Adaptive PPO, symmetric offsets | 0 / 64 | 2.92 s | 9.01 degrees |
| Fixed-rate PPO, symmetric offsets | 0 / 64 | 2.10 s | 10.46 degrees |
| Fixed-rate PPO, directional offsets | 0 / 64 | 2.22 s | 14.38 degrees |

Both new runs logged a learning rate of `0.0001` on all updates. Every
validation episode ended in a fall with zero sampled motor saturation and
no simulator faults or invalid policy actions. The follow-up reports are
in `build/standing-fixed-pilot/val-50.json` and
`build/standing-directional-pilot/val-50.json`.

For a feedback baseline, use:

```powershell
python -m physical_actors.eval.standing --backend gpu --ankle-feedback --split test --episodes 64 --output build/standing-ankle-test.json
```

This controller uses root-frame gravity and angular velocity to correct the
pitch and roll targets of both ankles. All other joints keep their neutral
targets. It uses the same position control, joint limits and torque caps
as PPO. The selected gains came from a sweep over 16 validation yaw starts,
ranked by survival, mean duration and mean torso tilt.

On the 64 paired test starts, ankle feedback stood for the full 10 seconds
in every episode. Mean torso tilt was 0.089 degrees, with zero sampled
motor saturation, simulator faults and invalid actions.

### P1a learned standing

The 8,192-environment runs used the plan's adaptive PPO schedule and a
58,982,400-step cap per seed. Each run stopped at its first passing 1,000-episode
validation checkpoint. The reported checkpoints then ran on the same
1,000 held-out yaw starts as both baselines.

| Test policy | Training steps | Survived 10 s | Mean torso tilt | Estimated foot slip per episode |
| --- | ---: | ---: | ---: | ---: |
| PPO seed 0, checkpoint 149 | 29,491,200 | 1,000 / 1,000 | 2.55 degrees | 0.150 m |
| PPO seed 1, checkpoint 99 | 19,660,800 | 1,000 / 1,000 | 3.65 degrees | 0.544 m |
| PPO seed 2, checkpoint 99 | 19,660,800 | 993 / 1,000 | 1.89 degrees | 3.947 m |
| Neutral PD | | 0 / 1,000 | 8.41 degrees | 0.343 m |
| Ankle feedback | | 1,000 / 1,000 | 0.089 degrees | 0.002 m |

All three PPO checkpoints met the numerical P1a gate, with zero sampled
motor saturation, simulator faults and invalid actions. Survival was
99.77% across the three seeds, with a sample standard deviation of
0.40 percentage points. Tilt averaged 2.70 degrees with a standard
deviation of 0.89 degrees. The learned policies show more foot motion than
ankle feedback. In a 16-start validation replay of seed 0, the left knee
reached its joint limit in approximately 94% of sampled control steps.
In two replays of surviving seed 2 test starts, the pelvis moved 2.30 m
and 2.96 m from its starting position before reset. The current P1a gate
does not limit drift or joint-limit exposure.
Recovery from disturbed starts remains unmeasured.

In the same replay, mean 10-second episode return was 1,950 for seed 0
and 2,095 for ankle feedback, versus 583 for neutral PD, 117 for zero
torque, and 220 for random actions. Return accumulation ended at the first
termination. The full test reports, `summary.json`, and
`reward-sanity.json` are under `build/p1a/`. Representative
pelvis trajectories were summarized in `rollout-diagnostics.json`.
### P1b perturbed standing

The P1b trainer uses 20-second episodes. Its reset curriculum moves through
joint offset bounds of 0.1, 0.2 and 0.3 rad and root tilt bounds of 5°, 10°
and 15°. New resets advance at the first PPO update boundaries after 30M and
60M environment steps. Before rollouts, Genesis screens a seeded bank of
poses for each stage. The sampler fits the pose above the plane with 1 cm of
clearance and rejects self-collisions. Resets add root linear and angular
speeds up to 0.3 m/s and 0.3 rad/s, respectively, and check joint bounds by
sampling inside the configured margin.

Each episode samples friction in [0.5, 1.25], actor mass and inertia scale,
position gain, damping and torque cap scales in [0.9, 1.1], and a command
delay of zero or one control steps. The critic receives the six realized
parameters. The actor keeps 92 inputs, with uniform observation noise in
the plan's listed units and independent 1% foot-contact flag flips. A
warm-start checkpoint transfers the actor and observation normalizer, with
fresh exploration standard deviation, critic and optimizer.

```powershell
python -m physical_actors.train.standing build/p1b/seed-0 --p1b --backend gpu --envs 8192 --iterations 510 --seed 0 --warm-start build/p1a/seed-0/model_149.pt --validate-every 50
$run = 'build/p1b/seed-0'
$outcome = Get-Content "$run/outcome.json" -Raw | ConvertFrom-Json
if ($outcome.validation_gate_passed) {
    $checkpoint = Join-Path $run $outcome.final_checkpoint
    python -m physical_actors.eval.standing --checkpoint $checkpoint --scenario varied --split test --episodes 1000 --backend gpu
    python -m physical_actors.eval.standing --checkpoint $checkpoint --scenario kick --split test --episodes 1000 --backend gpu
    python -m physical_actors.eval.standing --checkpoint $checkpoint --scenario nominal --episode-seconds 20 --split test --episodes 1000 --backend gpu
}
```

P1b resume reuses the checkpoint's pose-bank seed. Checkpoints made before
the seed was embedded require the original run directory's `run.json`.

The gate uses the hardest start stage and a separate kick from a nominal
start. Each varied trial seed fixes its initial pose, velocities and domain
parameters. The split also fixes the observation-noise sequence across
batch sizes on the same backend. Reports identify this sampling protocol
as `per_trial_v2`.
At two seconds, the
kick applies one physics step of horizontal force, distributing a total
impulse of 0.3 N·s per kg across the links in proportion to their mass.
Recovery requires survival and less than 5° torso tilt and 0.1 m/s pelvis
horizontal speed throughout the final second. Reports include maximum
pelvis drift, estimated foot slip and sampled fraction of joints at limits.

The 12-update CUDA profile for P1b used 8,192 environments and measured a
median of 108,835 environment steps per second over updates 4 through 12.
Total GPU memory sampled during the profile was 8,606 MiB. A separate
contact-free CPU probe measured a 0.300 m/s center-of-mass velocity change
from the kick. These probes verify integration and throughput.

#### Matched three-seed validation

Each seed warm-started from its selected P1a checkpoint and completed 510
PPO updates (100,270,080 environment steps). The comparison uses 1,000
paired validation trials per scenario. Seed 0's varied trials were rerun
under `per_trial_v2`. Its archived kick trials matched seeds 1 and 2 on
trial seeds, initial yaws and kick headings.

| Seed | P1a varied survival | P1b best varied survival | P1b final varied survival | P1a kick recovery | P1b best kick recovery | P1b final kick recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 19.1% | 62.8% | 57.4% | 81.7% | 0.6% | 0.0% |
| 1 | 5.4% | 80.3% | 73.0% | 0.0% | 1.8% | 1.8% |
| 2 | 15.9% | 79.8% | 78.5% | 0.0% | 0.2% | 0.0% |

Each best value is the maximum across the five checks for its metric.
Mean final varied survival across seeds was 69.6% (sample standard
deviation 10.9 percentage points), up from 13.5% (7.2 points) at warm
start. Neutral PD survived 0.0% of varied trials and ankle feedback
survived 2.2%. Both recovered from 0.0% of kicks. P1b seed 2 survived every
kick in two checks and recovered from none of those kicks.

Replays of each seed's strongest kick-survival checkpoint reproduced the
archived outcomes. Of the 2,916 survivors, 2,900 crossed 0.1 m/s pelvis
speed during the final second. Among those, 2,272 met the tilt requirement
throughout that second. The median survivor by maximum pelvis displacement
in each replay drifted between 0.99 m and 2.02 m. The largest measured
displacement was 5.31 m. See the sampled trajectories and final-second
counts in `build/p1b/paired-validation/kick-diagnostics.json`.

All 15 checkpoints fell short of the 98% varied-survival and 95%
kick-recovery gates. None of the validation reports recorded a simulation
fault or invalid action. The held-out test split remains unused for P1b.
The comparison and control reports are under `build/p1b/paired-validation/`.

#### Settling pilot

The pilot fine-tunes seed 1's `model_455.pt` from the hardest reset stage.
Both runs use 8,192 environments, 24 steps per rollout and 50 PPO updates
(9,830,400 environment steps per run). Both start with the source actor and
normalizer, a fresh critic and optimizer, and action standard deviation 0.6.
The experimental reward subtracts 2 times horizontal pelvis speed in m/s
each control step. Training uses the P1b start variation, noise and domain
randomization. The kick occurs during validation, as in the original runs.

```powershell
$source = 'build/p1b/seed-1/model_455.pt'
$settings = @(
    '--backend', 'gpu', '--seed', '1', '--envs', '8192', '--steps', '24',
    '--iterations', '50', '--p1b', '--initial-start-stage', '2',
    '--warm-start', $source, '--validate-every', '50'
)
python -m physical_actors.train.standing build/p1b/settling-control @settings
python -m physical_actors.train.standing build/p1b/settling-speed-2 @settings --horizontal-speed-penalty 2
```

The checkpoint records the initial reset stage. To resume a run with a speed
penalty, repeat its `--horizontal-speed-penalty` value. Kick reports include
each survivor's peak torso tilt and peak horizontal pelvis speed during the
final second, the quantities used by the recovery gate.

| Checkpoint | Varied survival | Kick survival | Kick recovery |
| --- | ---: | ---: | ---: |
| Starting checkpoint | 80.3% | 99.1% | 1.3% |
| Original reward | 45.3% | 40.3% | 0.0% |
| Added speed penalty | 52.5% | 57.1% | 0.0% |

Each scenario used 1,000 paired validation trials. Among the 225 kick trials
both fine-tuned policies survived, the median peak speed in the final second
was 0.94 m/s with the original reward and 0.64 m/s with the penalty. Every
survivor of either fine-tuned policy crossed the 0.1 m/s limit. There were no
simulator faults or invalid actions. Both fine-tuned policies regressed from
the starting checkpoint on varied survival and kick recovery. This single-seed
pilot leaves P1b unqualified. The paired summary is in
`build/p1b/settling-comparison.json`.

#### Full-state continuation check

This single-seed check continues from the same `model_455.pt` for 50 PPO
updates with the original standing reward. The resume restores actor,
critic, optimizer, exploration and RNG state. It starts new simulator
episodes at the hardest reset stage. The original training run carried
its simulator state across that checkpoint.

```powershell
python -m physical_actors.train.standing build/p1b/settling-resume `
    --p1b --backend gpu --envs 8192 --steps 24 --iterations 50 `
    --resume build/p1b/seed-1/model_455.pt --validate-every 50
```

| Checkpoint | Varied survival | Kick survival | Kick recovery |
| --- | ---: | ---: | ---: |
| Starting checkpoint | 80.3% | 99.1% | 1.3% |
| Original continuation | 66.9% | 68.6% | 1.8% |
| Warm-start control | 45.3% | 40.3% | 0.0% |
| Warm start with speed penalty | 52.5% | 57.1% | 0.0% |
| Full-state resume | 72.8% | 97.0% | 6.6% |

Each scenario used the same 1,000 paired validation trials. The full-state
resume recovered from 66 kicks. The starting checkpoint recovered from 13
different kicks. Of the resume's 970 kick survivors, 904 exceeded the
0.1 m/s speed limit during the final second. Training and evaluation
recorded zero simulator faults and invalid actions. Varied survival fell
7.5 percentage points from the starting checkpoint and P1b remains below
both gates. The continuation outperformed the warm-start control on all
three metrics. This single comparison changes the critic, optimizer,
exploration and RNG restoration together. The paired results are in
`build/p1b/settling-resume-comparison.json`.

#### Continued training to 119.1M steps

The next run starts from the full-state resume at 99.5M P1b environment
steps and retains the original reward. It schedules 100 more PPO updates,
with validation every 50 updates. The restarted simulator begins at the
hardest reset stage, and simulator episodes carry across the midpoint
validation within the same run.

```powershell
python -m physical_actors.train.standing build/p1b/settling-extension `
    --p1b --backend gpu --envs 8192 --steps 24 --iterations 100 `
    --resume build/p1b/settling-resume/model_505.pt --validate-every 50
```

| P1b env steps | Checkpoint | Varied survival | Kick survival | Kick recovery |
| ---: | --- | ---: | ---: | ---: |
| 99,483,648 | First resume, `model_505.pt` | 72.8% | 97.0% | 6.6% |
| 109,314,048 | Extension, `model_555.pt` | 52.3% | 76.9% | 3.1% |
| 119,144,448 | Extension, `model_605.pt` | 58.5% | 88.7% | 1.2% |

Each checkpoint used the same 1,000 validation trials per scenario. Both
survival rates partially rebounded in the second block of updates. Kick
recovery declined across both blocks. At 119.1M steps, 637 of 887 kick
survivors met the tilt limit throughout the final second, and 12 met the
speed limit. The same 12 met both. There were zero simulator faults and
invalid actions on validation. Both checkpoints fell short of the P1b
gates. The paired results are in `build/p1b/settling-extension-comparison.json`.

#### Standing and settling reward

This pilot retains the standing reward and adds a bonus weighted by upright
posture and foot support. At full support and zero tilt, the bonus is 0.5
per step when stationary and 0.25 at 0.15 m/s horizontal pelvis speed. It
falls smoothly with speed and is zero without foot support. The existing
flat speed penalty is disabled during this pilot.

```powershell
python -m physical_actors.train.standing build/p1b/supported-settling `
    --p1b --backend gpu --envs 8192 --steps 24 --iterations 50 `
    --resume build/p1b/settling-resume/model_505.pt --validate-every 50 `
    --settling-reward-weight 0.5 --add-settling-reward
```

`--add-settling-reward` permits adding the bonus to the checkpoint contract
while restoring PPO state. All other resume checks still apply. To resume
the new checkpoint with the same reward, pass `--settling-reward-weight 0.5`.
The control is the archived first 50 updates of `settling-extension`, from
the same 99.5M-step checkpoint. Both branches use the hardest reset stage,
and both apply kicks only in evaluation.

| Checkpoint | Varied survival | Kick survival | Kick recovery |
| --- | ---: | ---: | ---: |
| Starting checkpoint | 72.8% | 97.0% | 6.6% |
| Original reward after 50 updates | 52.3% | 76.9% | 3.1% |
| Standing and settling after 50 updates | 62.1% | 86.6% | 7.4% |

The comparison uses 1,000 paired trials per scenario. On kick recovery,
70 trials passed only with the added bonus and 27 passed only with the
original reward. The combined reward improved both survival rates over
the matched control. Both rates remained below the starting checkpoint.
Median final-second peak speed among kick survivors was 0.88 m/s with
the bonus and 0.75 m/s with the original reward. Validation recorded
zero simulator faults and invalid actions, and both P1b gates remain
unmet. The paired results are in `build/p1b/supported-settling-comparison.json`.

#### Kick settling over 40 seconds

The extended replay uses the same 1,000 validation starts and kick headings
per checkpoint, with the same impulse at 2 seconds. The official 20-second
scores come from the paired validation reports above. `--track-settling`
records the time from the kick to the first full second below 5 degrees of
torso tilt and 0.1 m/s horizontal pelvis speed, plus the longest and final
consecutive streaks below both thresholds. The kick time and the recovery
window round up to whole control steps. The episode must contain the full
window after the kick.

```powershell
New-Item -ItemType Directory -Force build/p1b/kick-settling-replay
python -m physical_actors.eval.standing `
    --checkpoint build/p1b/supported-settling/model_555.pt `
    --split val --episodes 1000 --scenario kick --episode-seconds 40 `
    --track-settling --backend gpu --output build/p1b/kick-settling-replay/combined.json
```

| Checkpoint | First quiet second by 20 s | First quiet second after 20 s | Recovered at 20 s | Recovered at 40 s | Survived 40 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting checkpoint | 660 | 208 | 66 | 59 | 957 |
| Original reward after 50 updates | 664 | 133 | 31 | 31 | 597 |
| Standing and settling after 50 updates | 739 | 126 | 74 | 63 | 839 |

Among trials that settled at least once, the median longest quiet streak
was 2.30 s at the starting checkpoint, 1.87 s with the original reward,
and 2.45 s with the combined reward. Only 4, 3, and 6 trials respectively
met recovery at both horizons. One combined-reward trial stayed quiet from
its first qualifying second through 40 s. Among 40-second survivors, median
maximum pelvis drift was 1.58 m, 1.82 m, and 1.44 m, respectively.

The combined reward helped more trials settle by 20 s and prolonged quiet
streaks relative to the matched control. Extending the replay still left
final-second recovery at 6.3%, and 40-second survival remained below the
starting checkpoint. The replay matched the archived seeds, kick headings,
and fall steps through 20 s, and recorded zero simulator faults or invalid
actions. Reports are under `build/p1b/kick-settling-replay/`.

#### Sustained settling reward

This pilot keeps half of the per-step settling bonus available immediately.
The other half ramps linearly over one second of consecutive control steps
with torso tilt below 5 degrees, horizontal pelvis speed below 0.1 m/s,
and at least one foot in ground contact. A violation clears the streak, and
each episode reset clears only the selected actor's streak. The bonus still
peaks at 0.5 per step. Both PPO branches use the same starting checkpoint,
batch size, optimizer state and 50-update budget. Kicks are applied during
evaluation only.

```powershell
python -m physical_actors.train.standing build/p1b/sustained-settling `
    --p1b --backend gpu --envs 8192 --steps 24 --iterations 50 `
    --resume build/p1b/settling-resume/model_505.pt --validate-every 50 `
    --settling-reward-weight 0.5 --add-settling-reward --sustained-settling
```

To continue the new checkpoint with the same reward, pass
`--settling-reward-weight 0.5 --sustained-settling` with `--resume`.

| Checkpoint | Varied survival | Kick survival | Kick recovery |
| --- | ---: | ---: | ---: |
| Starting checkpoint | 72.8% | 97.0% | 6.6% |
| Original reward after 50 updates | 52.3% | 76.9% | 3.1% |
| Immediate settling bonus after 50 updates | 62.1% | 86.6% | 7.4% |
| Sustained settling bonus after 50 updates | 63.9% | 88.0% | 22.1% |

Each result uses 1,000 paired trials per scenario. Against the immediate
bonus, 206 trials recovered only with the sustained bonus, 59 recovered
only with the immediate bonus, and 15 recovered with both. At 40 seconds,
221 trials recovered with the sustained bonus versus 63 with the immediate
bonus, and 823 versus 839 survived. Among trials that settled at least once,
the median longest quiet streak grew from 2.45 s to 5.43 s. Fifty trials
with the sustained bonus met recovery at both horizons. The GPU reports
recorded zero simulation faults and invalid actions. See
`build/p1b/kick-settling-replay/sustained-comparison.json`.

All 50 updates logged zero instances of the full quiet window during
stochastic training. The pilot changed both reward timing and the effective
bonus before a quiet streak. The following control matches the size of the
immediate bonus.

#### Flat 0.25 settling control

This run matches the immediate portion of the sustained reward. Both runs
start from the same checkpoint and use the same PPO state, seed, reset
curriculum and 50-update budget of 9,830,400 environment steps. The flat
control uses weight 0.25 on every step. The sustained reward starts at
the same weight and can rise to 0.5 with a continuous quiet stance.

```powershell
python -m physical_actors.train.standing build/p1b/flat-settling-025 `
    --p1b --backend gpu --envs 8192 --steps 24 --iterations 50 `
    --resume build/p1b/settling-resume/model_505.pt --validate-every 50 `
    --settling-reward-weight 0.25 --add-settling-reward
```

| Reward | Varied survival | Kick survival | Kick recovery |
| --- | ---: | ---: | ---: |
| Flat 0.5 bonus | 62.1% | 86.6% | 7.4% |
| Flat 0.25 bonus | 63.5% | 83.7% | 8.7% |
| 0.25 immediate plus 0.25 ramp | 63.9% | 88.0% | 22.1% |

These are the official 20-second validation results on 1,000 paired starts
per scenario. On kick recovery, 197 trials passed only with the ramp, 63
passed only with the flat 0.25 bonus, and 24 passed with both.

The 40-second replays show that nearly the same number of actors completed
a quiet second by 20 s with the flat 0.25 bonus and the ramp, 834 and 837
respectively. The median longest quiet streak among trials that settled was
2.87 s with the flat bonus and 5.43 s with the ramp. At 40 s, 72 flat-bonus
trials and 221 ramp trials recovered, and 696 and 823 survived, respectively.
The ramp improved kick recovery on seed 1. Training and evaluation recorded
zero simulator faults or invalid actions. See
`build/p1b/kick-settling-replay/flat-025-comparison.json`.

#### Three-seed settling comparison

For seeds 0 and 2, both rewards resumed full PPO state from the corresponding
original P1b `seed-0/model_505.pt` or `seed-2/model_505.pt`. Seed 1 used the
checkpoint at the same update from its earlier full-state continuation
(`settling-resume/model_505.pt`). Within each seed, the two branches shared a
checkpoint, pose-bank seed, PPO settings and training budget. Each started
fresh simulator episodes on resume and ran 50 updates with 8,192 environments
and 24 steps per update, adding 9,830,400 environment steps.

Each policy used the same 1,000 validation starts per scenario. All percentages
below use the full trial count. The mean row gives the unweighted mean across
training seeds.

| Seed | 20 s varied survival, flat / ramp | 20 s kick survival, flat / ramp | 20 s kick recovery, flat / ramp | 40 s kick survival, flat / ramp | 40 s kick recovery, flat / ramp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 60.5% / 28.7% | 53.4% / 5.0% | 0.2% / 0.0% | 30.6% / 0.0% | 0.1% / 0.0% |
| 1 | 63.5% / 63.9% | 83.7% / 88.0% | 8.7% / 22.1% | 69.6% / 82.3% | 7.2% / 22.1% |
| 2 | 73.2% / 73.4% | 97.1% / 98.1% | 0.0% / 0.3% | 94.5% / 97.1% | 0.1% / 0.2% |
| Mean | 65.7% / 55.3% | 78.1% / 63.7% | 3.0% / 7.5% | 64.9% / 59.8% | 2.5% / 7.4% |

The ramp's 20-second recovery effect ranged from −0.2 to +13.4 percentage
points across seeds, with a mean of +4.5 and a sample standard deviation of
7.7 percentage points. Seed 1 accounted for 134 of the 135 net additional
recoveries. Varied survival fell relative to the starting checkpoint for all
six branches. Seed 0's ramp lost 31.8 percentage points of varied survival
and 48.4 points of kick survival relative to its flat control. On seed 2,
only three of the ramp's 981 kick survivors stayed below the final-second
speed threshold.

In the 40-second replay, the median longest quiet streak among trials that
completed a quiet second changed from 1.28 to 1.23 s on seed 0, from 2.87 to
5.43 s on seed 1, and stayed at 1.30 s on seed 2. Across all three ramp runs,
training logged zero full quiet windows. Both P1b validation gates remain
unmet. Test evaluation follows validation qualification.

All training runs and evaluations recorded zero simulator faults or invalid
actions. The 40-second replays reproduced the matched 20-second fall
outcomes and times through that horizon. The new runs are in
`build/p1b/settling-replication-seed-{0,2}-{flat,ramp}/`. The paired counts
and across-seed spread are in
`build/p1b/kick-settling-replay/settling-replication-comparison.json`
alongside the per-run replay reports.

#### Standing replay diagnostics

Use validation replays to compare saved checkpoints and isolate the effect of
action sampling while the policy weights and observation normalizer stay fixed.
With the same backend, batch size and action-sample seed, each control step
uses matched Gaussian noise across checkpoints, even when their actors fall
at different times. The action sampler owns a separate Torch generator and
reports it under `action_sampling_rng`.
For example, replay the seed 1 ramp checkpoint with its saved action distribution.
Omit `--action-sample-seed` to use the mean action on the same starts.

```powershell
python -m physical_actors.eval.standing --backend gpu --split val --episodes 128 `
    --episode-seconds 20 --scenario kick --track-settling `
    --checkpoint build/p1b/sustained-settling/model_555.pt --action-sample-seed 31001 `
    --output build/seed-1-ramp-sampled.json --trace-output build/seed-1-ramp-sampled.npz
```

The NPZ contains `samples[control_step, trial, column]`, `columns`, `seeds`
and `control_dt_seconds`. Frame 0 captures state after the first control
step. The trace keeps valid terminal samples before reset and fills later
frames and invalid samples with NaN. Displacement is measured from the
initial pelvis position. The trace distinguishes raw action clipping from
measured motor saturation. The training quiet flag uses the sustained reward's
speed and tilt limits, foot contact and failure condition. The official kick
recovery score uses speed and tilt over the final second.

Sustained-settling checkpoints record the training speed and tilt cutoffs
and the ramp duration independently of the kick recovery metric. Legacy
sustained-settling checkpoints can resume with the original cutoffs of
0.1 m/s and 5° and the original duration of 1 s.

The original diagnostic runs below predate the dedicated action sampler.
Automatic resets could shift their action draws across checkpoints even with
matched starts. The diagnosis uses the first 128 validation trial seeds for
each scenario and the action-sampling seeds 31001, 31002 and 31003, with one
mean-action replay per checkpoint. Seed 0 uses varied starts to compare its
P1b parent and ramp checkpoint. Seed 2 uses kicks to compare drift at its parent and ramp
checkpoint. The seed 1 ramp is a positive control for quiet stance.

On seed 1, mean actions completed a supported quiet second after the kick
in 106 trials and recovered in 29. None of the three sampled replays
completed a supported quiet second or passed recovery. Survival rose from
107 to 124–127 trials. The median longest supported quiet streak over the
full episode fell from 2.60 s to 0.12 s with sampling. These frozen-policy
replays show a tradeoff between survival and quiet stance under action
sampling. Among survivors, the median trial spent 56% of post-kick steps
at or above the recovery speed limit with mean actions and 67% with
sampled actions.

On seed 0, mean-action varied survival fell from 80 to 45 trials after
fine-tuning. Among the 44 paired starts the parent survived and the ramp
lost, the ramp exceeded the parent's pelvis speed by at least 0.1 m/s for
half a second in all 44 trials, with a median onset of 3.61 s. A sustained
tilt excess of at least 5 degrees occurred in 29 trials, with a median
onset of 5.92 s among those trials. The ramp fell at a median of 6.48 s on
this group, and 42 falls crossed the pelvis or head height threshold.
The earlier saved ramp checkpoint at update 550 survived 39 of 128 with
mean actions. The regression was present by that checkpoint. At update
555, sampled survival was 87–97 of 128 and every sampled replay completed
zero supported quiet seconds.

On seed 2, the mean-action parent and final ramp survived 122 and 126 of
128 kicks, respectively. Every survivor exceeded 0.1 m/s during the final
second. Among final ramp survivors, 60 stayed at or above that limit for
the entire final second and 66 exceeded it intermittently. Median final
pelvis displacement among survivors rose from 2.22 m at the parent to
3.70 m at update 550 and 4.51 m at update 555. Twelve final ramp trials
achieved a supported quiet second after the kick and all lost it before
the recovery window ended. With sampled actions, 127–128 trials survived,
median displacement dropped to 0.96–0.99 m, and zero trials completed a
supported quiet second.

Across all five checkpoints and all three sampled draws per checkpoint,
every replay completed zero full supported quiet windows. These replays
pin down an effect of sampling on behavior with the policy frozen. The
effect of changing exploration during PPO remains an open training question.
The 22 replay reports and traces are in `build/p1b/standing-diagnostics/`.
`comparison.json` in that directory records the paired counts and metrics.
All 22 replays recorded zero simulator faults and invalid actions.

The seed 1 ramp replay with the dedicated sampler and action-sample seed 31001
also recorded 126 of 128 survivors and zero recoveries on CUDA.
Its report is `seed1-ramp-isolated-rng-31001.json` in the same directory.

#### Action noise and P1b continuation

The frozen seed 1 ramp checkpoint `sustained-settling/model_555.pt` was
replayed with mean actions and at 25%, 50%, 75% and 100% of the saved
Gaussian standard deviation. Each condition used the same first 128
validation starts per scenario and a 20-second horizon. The sampled
conditions shared action-sample seed 31001. Use `--action-std-scale` with
`--action-sample-seed` to reproduce a sampled condition.

```powershell
python -m physical_actors.eval.standing --backend gpu --split val --episodes 128 `
    --episode-seconds 20 --scenario kick --track-settling `
    --checkpoint build/p1b/sustained-settling/model_555.pt --action-sample-seed 31001 `
    --action-std-scale 0.25 --output build/kick-quarter-noise.json
```

| Saved action std used | Varied survivors | Kick survivors | Kick recoveries | Supported quiet second after kick |
| --- | ---: | ---: | ---: | ---: |
| 0% (mean actions) | 86 | 107 | 29 | 106 |
| 25% | 92 | 116 | 11 | 98 |
| 50% | 99 | 121 | 0 | 0 |
| 75% | 103 | 127 | 0 | 0 |
| 100% | 100 | 126 | 0 | 0 |

Each count is out of 128. A supported quiet second can occur anywhere after
the kick. Recovery requires quiet over the final second and survival to
the time limit. The quarter-noise condition preserved most trials that
achieved a quiet second at some point, while recovery dropped from 29 to
11. At half noise and above, no trial held a supported quiet second after
the kick. All starts were verified across scales. The reports, traces and
`comparison.json` are in `build/p1b/action-noise-sweep/`.

The PPO pilot resumed both branches from the same checkpoint and used
50 updates of 8,192 environments × 24 steps, or 9,830,400 environment steps
per branch. The control retained the saved standard deviation. The
treatment scaled it to 25% once, after loading the full PPO state.
The scale applies to the effective saved standard deviation.
Every scaled value must fall strictly inside the Gaussian's clamp bounds.
Both branches then learned their standard deviations normally with the same
optimizer settings, reward, reset pool, and PPO schedule.

```powershell
python -m physical_actors.train.standing build/p1b/quarter-noise `
    --backend gpu --p1b --envs 8192 --steps 24 --iterations 50 `
    --settling-reward-weight 0.5 --sustained-settling `
    --resume build/p1b/sustained-settling/model_555.pt --resume-action-std-scale 0.25
```

Each row below uses the same 1,000 validation starts per scenario and
deterministic mean actions for 20 s.

| Checkpoint | Varied survival | Kick survival | Kick recovery |
| --- | ---: | ---: | ---: |
| Seed 1 ramp parent | 63.9% | 88.0% | 22.1% |
| Full-noise continuation | 69.8% | 92.4% | 26.0% |
| Quarter-noise continuation | 74.9% | 99.1% | 36.9% |

Relative to the control, the quarter-noise branch gained 90 varied
survivors and lost 39 on the paired starts. It gained 277 kick recoveries
and lost 168. The median longest quiet streak after the kick grew from
2.87 s to 5.33 s. Of the 991 quarter-noise kick survivors, 622 still
exceeded the speed cutoff during the final second.

The quarter-noise branch's mean Gaussian standard deviation grew from
0.283 to 0.317 over training. The control finished at 1.122. The highest
update-average fraction of environments with a full supported quiet window
was 0.63% for the quarter-noise branch and zero for the control. All
validation runs recorded zero simulator faults and invalid actions.
These are single-training-seed results. Both P1b gates remain open.
Training records, checkpoints and paired counts are in
`build/p1b/action-noise-pilot/`.

#### Three-seed action noise comparison

Seeds 0 and 2 repeated the 50-update comparison from their own sustained
settling checkpoints at update 555. Within each seed, both branches
loaded the same full PPO state, used the same pose bank and reward, and
trained for 9,830,400 environment steps. The quarter-noise branch
rescaled the saved action standard deviation once at resume. Evaluation
used deterministic mean actions at update 605, with the same 1,000
20-second validation trials per scenario used for the parent.

To reproduce a replication branch, repeat the training command above with
`--resume build/p1b/settling-replication-seed-0-ramp/model_555.pt`
or the corresponding seed 2 checkpoint. Omit
`--resume-action-std-scale` for the full-noise control. Run both
evaluation scenarios with `--episodes 1000 --episode-seconds 20 --split val`
and add `--track-settling` for kicks.

| Seed | Checkpoint | Varied survival | Kick survival | Kick recovery |
| ---: | --- | ---: | ---: | ---: |
| 0 | Ramp parent | 28.7% | 5.0% | 0.0% |
| 0 | Full-noise continuation | 49.9% | 56.3% | 0.6% |
| 0 | Quarter-noise continuation | 63.4% | 69.1% | 0.5% |
| 1 | Ramp parent | 63.9% | 88.0% | 22.1% |
| 1 | Full-noise continuation | 69.8% | 92.4% | 26.0% |
| 1 | Quarter-noise continuation | 74.9% | 99.1% | 36.9% |
| 2 | Ramp parent | 73.4% | 98.1% | 0.3% |
| 2 | Full-noise continuation | 56.9% | 63.7% | 0.1% |
| 2 | Quarter-noise continuation | 80.9% | 99.7% | 0.5% |

Quarter noise improved varied and kick survival relative to full noise
on all three seeds. Varied survival gained 5.1 to 24.0 percentage points
and kick survival gained 6.7 to 36.0 points. The recovery gain on seed 1
did not replicate. On seed 0, 684 of 691 quarter-noise kick survivors
exceeded the 0.1 m/s speed cutoff in the final second. On seed 2, 992 of
997 survivors exceeded it. Among the seed 2 trials that survived with
both branches, the median paired change in final-second peak planar
speed was a decrease of 0.42 m/s.

The quarter-noise branches started at mean Gaussian standard deviations
of 0.367, 0.283 and 0.435 for seeds 0, 1 and 2 and finished at 0.427,
0.317 and 0.506. The highest update-average fractions with a full
supported quiet window were 0.094%, 0.627% and 0.012%, respectively.
The different absolute starting noise levels motivate a matched
comparison at seed 1's starting standard deviation.

All eight replication evaluations ran on CUDA without simulator faults
or invalid actions. Training configuration and paired inputs were
verified for each comparison. Both P1b gates remain open, and the test
split was held back. Checkpoints, reports and `comparison.json` are in
`build/p1b/action-noise-replication/`.

#### Matched starting action standard deviation

The follow-up matched the seed 1 quarter-noise branch's starting mean
Gaussian standard deviation of 0.282681316. Each seed retained its own
relative per-action standard deviations by scaling the whole saved
vector. The factors were 0.19259860727806333 on seed 0 and
0.16252367035634882 on seed 2. To reproduce either run, substitute the
factor for `--resume-action-std-scale` in the replication command.

Both branches resumed from the same respective update-555 parents as
the earlier quarter-noise runs. PPO learned the standard deviations
throughout the 50 updates. The reward, reset banks, optimizer settings,
budget of 9,830,400 environment steps, and 1,000 paired 20-second
validation starts per scenario were identical within each comparison.

| Seed | Starting noise | Varied survival | Kick survival | Kick recovery | Mean supported quiet-window fraction in training |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Quarter of saved std | 63.4% | 69.1% | 0.5% | 0.03757% |
| 0 | Mean std 0.283 | 57.5% | 41.7% | 0.2% | 0.02971% |
| 2 | Quarter of saved std | 80.9% | 99.7% | 0.5% | 0.00057% |
| 2 | Mean std 0.283 | 78.9% | 99.9% | 0.1% | 0.00017% |

Matching the starting mean reduced varied survival and kick recovery
on both seeds. The number of validation trials that achieved a quiet
second at any point after the kick fell from 267 to 135 on seed 0 and
from 236 to 54 on seed 2. Among trials that survived both branches,
median paired final-second peak planar speed increased by about
0.06 m/s on seed 0 and 0.05 m/s on seed 2. On seed 2, 998 of the 999
kick survivors exceeded the final speed cutoff.

The matched branches finished with mean standard deviations of 0.335
and 0.334. All four new CUDA evaluations recorded zero simulator faults
and invalid actions. Neither P1b gate was met. The reports, checkpoint
metadata and verified pairings are in
`build/p1b/action-noise-matched-std/`.

#### Nominal starts mixed into P1b

`--nominal-start-fraction` sets the probability of choosing the P1a reset
pose with random yaw and zero velocities at each P1b reset. The same
observation noise and domain randomization apply to both kinds of starts.
The fraction defaults to zero and is part of the checkpoint contract
when enabled. For a resume, pass the same fraction so training can
restore the reset sampler. Explicit `varied`, `nominal` and `kick`
evaluation scenarios use their fixed validation or test distributions.

The pilot used seed 0's P1a `model_149.pt` because it recovered on
81.7% of held-out validation kicks before P1b training. Both branches
used the original standing reward and 50 PPO updates of 8,192
environments × 24 steps (9,830,400 environment steps) at curriculum
stage 0. The treatment replaced each varied training reset with a
nominal start with 25% probability. Validation still used the hardest
varied stage and separate paired kick trials, 1,000 of each for 20 s.

```powershell
python -m physical_actors.train.standing build/p1b/nominal-reset-pilot/mixed `
    --backend gpu --p1b --envs 8192 --steps 24 --iterations 50 --seed 0 `
    --warm-start build/p1a/seed-0/model_149.pt --nominal-start-fraction 0.25
```

Use a separate output directory and omit `--nominal-start-fraction`
for the varied-only control.

| Checkpoint | Hardest-stage varied survival | Kick survival | Kick recovery |
| --- | ---: | ---: | ---: |
| P1a warm start | 19.1% | 81.7% | 81.7% |
| Varied-only P1b | 0.0% | 8.5% | 8.5% |
| 25% nominal P1b | 8.3% | 58.1% | 58.1% |

On paired trials the mixed branch gained 496 kick recoveries and 83
varied survivors, with no losses relative to the control. Every kick
survivor in both branches satisfied the final quiet window. The
median longest quiet streak after a kick increased from 0 to 16.26 s
across all trials. Both branches still fell short of their P1a starting
point on the two scenarios and of the P1b gates. This was one seed at
the first curriculum stage.

All four CUDA evaluations recorded zero simulator faults and invalid
actions. A separate one-update CUDA resume verified the mixed reset
sampler's checkpoint state. The checkpoints, reports and verified
pairings are in `build/p1b/nominal-reset-pilot/`.

#### Nominal-reset curriculum transition

Both branches resumed their seed 0 `model_49.pt` checkpoints on CUDA with the
same PPO settings and reset proportions as in the pilot. At 153 cumulative
updates (`model_152.pt`, 30,081,024 environment steps), new varied resets
advanced from 0.1 rad joint offsets and 5° root tilt to 0.2 rad and 10°.
`model_202.pt` followed 50 updates later at 39,911,424 cumulative steps.

| Branch | P1b updates | Hardest-stage varied survival | Kick survival | Kick recovery |
| --- | ---: | ---: | ---: | ---: |
| P1a parent | 0 | 19.1% | 81.7% | 81.7% |
| Varied only | 50 | 0.0% | 8.5% | 8.5% |
| 25% nominal | 50 | 8.3% | 58.1% | 58.1% |
| Varied only | 153 | 1.7% | 1.9% | 1.9% |
| 25% nominal | 153 | 28.4% | 88.6% | 0.1% |
| Varied only | 203 | 35.3% | 60.3% | 0.3% |
| 25% nominal | 203 | 49.2% | 99.5% | 0.1% |

Each cell uses 1,000 paired 20-second validation trials. Seeds, initial states,
domain draws and kick directions matched across the relevant runs. At 203
updates, mixing nominal starts gained 201 varied survivors and lost 62 against
the varied-only branch. For kicks it gained 396 survivors and lost four.
All unrecovered kick survivors at that checkpoint exceeded the 0.1 m/s pelvis
speed limit in the final second (600 varied-only, 994 mixed). Mixed kick recovery
had already dropped to one trial by the last checkpoint trained in the easier
reset stage. This is a single-seed continuation and leaves both P1b gates
unmet. The eight new reports recorded zero simulator faults and invalid actions.

Checkpoints, logs, reports and the paired counts in `comparison.json` are under
`build/p1b/nominal-reset-transition/`.

#### Settling bonus with 25% nominal resets

Both branches resumed the mixed `model_202.pt` checkpoint for 50 updates
(9,830,400 additional environment steps) using the same PPO state, 25% nominal
resets and curriculum stage. The treatment added the existing sustained settling
bonus at weight 0.5. Both `model_252.pt` checkpoints were evaluated with mean
actions on the same 1,000 validation trials per scenario for 20 seconds.

| Branch | Hardest-stage varied survival | Kick survival | Kick recovery | Median longest quiet streak |
| --- | ---: | ---: | ---: | ---: |
| Mixed starting checkpoint | 49.2% | 99.5% | 0.1% | 0.35 s |
| Original reward | 51.0% | 98.8% | 4.4% | 1.40 s |
| Sustained settling bonus | 38.9% | 82.6% | 19.9% | 2.28 s |

Relative to the original reward, the bonus gained 195 kick recoveries and lost
40 on paired trials. It gained 36 varied survivors and lost 157, and it gained
seven kick survivors and lost 169. The median quiet streak is over all kick
trials. The sustained branch logged a zero fraction of actors in a full quiet
window in all 50 training updates. This single-seed pilot improved recovery at
the cost of survival in both scenarios and left both P1b gates unmet. All four
new evaluations recorded zero simulator faults and invalid actions.

Checkpoints, training logs, validation reports and verified paired counts are
under `build/p1b/nominal-reset-settling-pilot/`.

#### Action-noise sweep on the mixed checkpoint

The frozen 39.9M-step mixed `model_202.pt` ran on 1,000 paired 20-second
validation trials per scenario. The sampled conditions shared action-sample
seed 31001 and used the full, half or quarter saved Gaussian standard
deviation. The mean-action kick result comes from the curriculum transition
evaluation, and the mean-action varied replay reproduced all 1,000 outcomes.

| Saved action std used | Varied survivors | Varied supported quiet second | Kick survivors | Quiet second after kick | Kick recoveries |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0% (mean actions) | 492 | 0 | 995 | 17 | 1 |
| 100% | 293 | 0 | 913 | 0 | 0 |
| 50% | 444 | 0 | 994 | 0 | 0 |
| 25% | 481 | 0 | 998 | 0 | 0 |

Quarter noise gained 201 varied survivors and lost 13 relative to full noise.
For kicks it gained 87 survivors and lost two. The longest quiet streak in any
sampled kick trial was 0.28 s, at quarter noise. On the hardest varied starts,
the longest supported quiet streak even with mean actions was 0.22 s. Reducing
noise improved survival, but the absence of full quiet windows under sampled
actions left the criterion for launching another matched reward pilot unmet.
This frozen-policy sweep used one action-sample seed and held-out scenarios.
Quiet-window frequency in the training reset mixture remains unmeasured by
this sweep.

The reports, varied traces and verified paired counts are in
`build/p1b/nominal-reset-noise-sweep/`. All seven new replays recorded zero
simulator faults and invalid actions.

#### Quiet stance on stage-1 training starts

Six frozen-policy replays compared the P1a warm start and the 39.9M-step mixed
P1b checkpoint at three action-noise settings. Each replay used the same batch
of 8,192 training starts and a 20-second horizon. The batch drew 2,048
nominal and 6,144 varied starts from the mixed curriculum (pose-bank seed 0,
reset seed 12001). The varied bounds were 0.2 rad of joint offset and 10 degrees
of root tilt. Observation noise and domain randomization applied to both groups.
Replays scored the first episode in each slot. Initial poses, velocities and
domain parameters matched exactly, and initial actor observations differed by
at most 1.2e-7. Sampled runs shared action seed 31001 and scaled each policy's
own saved standard deviation (mean 0.629 for P1a and 0.832 for mixed P1b).

| Policy | Saved action std used | Nominal survival | Varied survival | Nominal starts with a quiet 0.25 s | Varied starts with a quiet 0.25 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1a | 0% | 96.9% | 36.9% | 9 | 8 |
| P1a | 100% | 56.1% | 16.7% | 0 | 0 |
| P1a | 25% | 96.6% | 36.4% | 1 | 4 |
| Mixed P1b | 0% | 99.9% | 74.5% | 1 | 5 |
| Mixed P1b | 100% | 92.0% | 50.5% | 0 | 0 |
| Mixed P1b | 25% | 99.8% | 73.2% | 0 | 0 |

Quiet stance uses the training gate at each control step. It requires a
horizontal pelvis speed below 0.1 m/s, torso tilt below 5 degrees and at least
one foot in contact. Neither policy reached 0.5 or 1 second in any condition.
Pelvis speed crossed the cutoff in at least 99.67% of streak breaks in every
group and condition, counting breaks with multiple causes. With mean actions,
P1a passed the gate on 32.4% of nominal and 28.3% of varied frames. Mixed P1b
passed on 12.7% and 12.0% respectively. The mixed policy's quarter-noise run
gained 1,495 varied survivors and lost 99 versus full noise on paired starts,
with zero quiet quarter-seconds at either scale.

The replay found little support for a quarter-second ramp on these starts.
It used one reset draw and one action-sampling seed. No new training was run.
All six runs recorded zero simulator faults and invalid actions. The replay,
per-trial arrays, report and verified pair counts are under
`build/p1b/stage-one-quiet/`.

#### Observation noise and domain randomization on nominal starts

The P1a warm start and the 39.9M-step mixed P1b checkpoint each ran four
20-second CUDA replays with mean actions and no kicks. Each run reused the
2,048 nominal poses and yaw angles from the stage-1 replay. Initial poses and
zero DOF velocities matched exactly across the ablation conditions. The
randomized conditions shared fresh per-trial domain draws, and the noisy
conditions shared the observation-noise stream. Trial seeds start at 22001.

| Condition | P1a survivors | P1a quiet any / final second | Mixed P1b survivors | Mixed P1b quiet any / final second |
| --- | ---: | ---: | ---: | ---: |
| Clean | 2,048 | 2,048 / 2,048 | 2,048 | 36 / 0 |
| Observation noise only | 2,046 | 0 / 0 | 2,048 | 0 / 0 |
| Domain randomization only | 2,047 | 2,047 / 2,047 | 2,048 | 51 / 3 |
| Both | 1,977 | 0 / 0 | 2,048 | 0 / 0 |

Observation noise alone removed the P1a quiet stance on these starts.
Among P1a survivors with noisy observations and otherwise clean dynamics,
horizontal pelvis speed exceeded the 0.1 m/s cutoff on 58.0% of final-second
frames. A foot remained in contact on every frame, and tilt exceeded the
5-degree cutoff on 0.02% of frames. The mixed policy exceeded the speed
cutoff on 79.4% of clean final-second frames, despite foot contact on more than
99.99% of frames. Its failure to settle at the end therefore persists under
clean conditions.

This ablation covers one nominal-start batch and freezes both actors. It
measures the immediate effects of the two training conditions during replay.
All eight replays recorded zero simulator faults and invalid actions. Reports,
matched starts, and pelvis-speed, tilt and support traces are available in
`build/p1b/nominal-quiet-ablation/`.

#### Observation noise dose sweep on P1a

The frozen seed 0 P1a checkpoint (`model_149.pt`) ran with deterministic
mean actions for 20 s on 1,000 paired nominal trials and 1,000 paired kick
trials per condition. The standard validation seeds, yaw angles, initial
poses and velocities, and kick headings matched across replays. Dynamics
randomization was off. The dose scaled both the uniform noise half-widths
and the contact-flag flip probability. Each replay reused the same observation
noise stream so doses shared the underlying draws.

| Observation noise | Nominal survivors | Nominal final quiet second | Kick survivors | Kick recoveries | Median longest quiet streak after kick |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 1,000 | 1,000 | 817 | 817 | 16.73 s |
| 25% | 1,000 | 619 | 824 | 487 | 4.36 s |
| 50% | 1,000 | 0 | 817 | 0 | 0.38 s |
| 100% | 1,000 | 0 | 791 | 0 | 0.12 s |

Nominal quiet stance requires support, pelvis speed below 0.1 m/s, and
torso tilt below 5 degrees. Kick recovery uses the standard survival and
final-second speed and tilt thresholds. At quarter dose every nominal trial
held a quiet second at some point. At half dose only one did. Among surviving
kick trials, the median peak pelvis speed during the final second rose from
0.096 m/s at quarter dose to 0.194 m/s at half dose and 0.350 m/s at full dose.

| Single observation channel at full dose | Nominal final quiet second | Kick survivors | Kick recoveries |
| --- | ---: | ---: | ---: |
| Root angular velocity | 754 | 828 | 618 |
| Gravity direction | 0 | 822 | 0 |
| Root linear velocity | 1 | 829 | 0 |
| Joint position | 1,000 | 824 | 824 |
| Joint velocity | 0 | 799 | 0 |
| Foot contact | 999 | 819 | 818 |

All isolated-channel nominal trials survived. Gravity direction, root
linear velocity, and joint velocity each eliminated kick recovery at full
dose. Calibrating those channels at low doses is a more targeted next
experiment than increasing all noise channels on the same schedule. These
results measure immediate sensitivity in one frozen policy. Adaptation
during training remains untested. All 20 CUDA replays recorded zero
simulator faults and invalid actions. The harness, per-trial reports,
verified pairing, and summary are in `build/p1b/observation-noise-dose/`.

#### Observation noise profile calibration

The calibration reused the dose sweep's 1,000 nominal starts and 1,000
standard kicks, 20 s horizon, and observation noise draws. It held mean
actions and clean dynamics fixed. A profile had to retain a final supported
quiet second on at least 900 nominal trials and lose at most 50 kick
recoveries against the same checkpoint's clean baseline. Those screening
criteria leave the P1b qualification gates in place.

On seed 0, each of the three sensitive channels passed individually at
both 12.5% and 25% of its original amplitude. All six single-channel
conditions held a final supported quiet second on all 1,000 nominal trials.
Kick recovery ranged from 813 to 819, compared with 817 clean.

| Seed 0 profile | Nominal final quiet second | Kick survivors | Kick recoveries | Median longest quiet streak after kick | Median final-second peak speed among kick survivors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 1,000 | 817 | 817 | 16.73 s | 0.00009 m/s |
| All channels at 25% | 619 | 824 | 487 | 4.36 s | 0.096 m/s |
| Three sensitive channels at 25% | 748 | 819 | 599 | 5.73 s | 0.091 m/s |
| Three sensitive channels at 12.5% | 1,000 | 814 | 814 | 16.67 s | 0.045 m/s |
| 12.5% sensitive channels plus 25% remaining channels | 994 | 823 | 816 | 16.60 s | 0.055 m/s |

The selected profile uses 12.5% for gravity direction, root linear velocity,
and joint velocity, and 25% for root angular velocity, joint position, and
the foot-contact flag flip probability. It gained 12 and lost 13 recoveries
on matched seed 0 kicks relative to clean.

| P1a checkpoint | Nominal survivors, clean → selected | Nominal final quiet second, clean → selected | Kick survivors, clean → selected | Kick recoveries, clean → selected |
| --- | ---: | ---: | ---: | ---: |
| Seed 0, `model_149.pt` | 1,000 → 1,000 | 1,000 → 994 | 817 → 823 | 817 → 816 |
| Seed 1, `model_99.pt` | 1,000 → 976 | 0 → 0 | 439 → 445 | 0 → 0 |
| Seed 2, `model_99.pt` | 979 → 977 | 0 → 0 | 974 → 955 | 0 → 0 |

The other two checkpoints missed the screen with clean observations too.
Among nominal survivors, the median final-second peak speed was 0.152 m/s
clean and 0.164 m/s with the profile on seed 1, and 0.669 and 0.675 m/s on
seed 2. Both exceeded the 0.1 m/s quiet threshold before noise was added.
The profile passed on seed 0 only, so the matched ramp pilot did not run.
All 26 new CUDA replays had zero simulator faults and invalid actions.
The per-trial reports and verification script are in
`build/p1b/observation-noise-calibration/`. All runs used the validation split.

#### Original seed 0 validation

The first run used the original varied sampler. Each reported cell uses
1,000 paired validation trials for its scenario. The P1a starting policy
also survived 1,000 of 1,000 nominal 20-second trials.

| Checkpoint | P1b env steps | Varied survival | Kick survival | Kick recovery |
| --- | ---: | ---: | ---: | ---: |
| P1a warm start | 0 | 22.4% | 81.7% | 81.7% |
| `model_355.pt` | 69,992,448 | 64.1% | 69.4% | 0.6% |
| `model_405.pt` | 79,822,848 | 64.8% | 92.2% | 0.4% |
| `model_455.pt` | 89,653,248 | 64.1% | 92.5% | 0.3% |
| `model_505.pt` | 99,483,648 | 64.4% | 66.5% | 0.1% |
| `model_509.pt` | 100,270,080 | 59.9% | 54.2% | 0.0% |

All five scheduled checks fell short of the 98% varied-survival and 95%
kick-recovery gates. They recorded zero simulation faults and invalid
actions. At the final checkpoint, mean maximum pelvis displacement in the
kick trials was 2.28 m, up from 0.35 m for the P1a policy. The Gaussian
policy's mean training standard deviation rose from 0.60 to 1.49. These
are single-seed validation results. The test scenarios are reserved for
evaluation after checkpoint selection.

The reports, verified scenario pairings and checkpoints are in
`build/p1b/seed-0/`. The warm-start comparison reports are in `build/p1b/`.

#### Early push-training pilot

The pilot tested whether practicing mid-episode corrections improves clean
standing recovery. Both branches resumed the actor, critic, optimizer and
training RNG from P1a seed 0 `model_149.pt`. Each ran 50 PPO updates with
8,192 environments and 24 control steps per update, adding 9,830,400 environment
steps. Both used the original standing reward, 10 s nominal episodes, clean
observations and fixed dynamics. Both started at one quarter of the saved
Gaussian standard deviation and continued to learn it.

The push branch used a separate random stream (seed 30001) to assign one kick
with 75% probability on reset. It sampled a uniform horizontal heading,
a control step from 3 to 8 s, and an impulse per unit mass from 0.1 to 0.25 m/s.
Genesis applied the force for one physics step at each link's centre of mass,
proportional to link mass. The policy received no kick timing or direction
input. The branch received 12,173 kicks.

Validation used 1,000 paired nominal starts per case, mean actions, and a 20 s
horizon. The kick cases were 0.2 and 0.4 m/s at 4 s plus the standard 0.3 m/s
kick at 2 s. Supported recovery requires survival and a full final second with
at least one supported foot, torso tilt below 5°, and horizontal pelvis speed
below 0.1 m/s. The step estimate counts a foot contact after at least two
control samples without contact when the foot has moved at least 5 cm in the
horizontal plane since its prior contact.

| Validation case | P1a parent | No-push continuation | Push continuation |
| --- | ---: | ---: | ---: |
| No kick, quiet in final second | 100.0% | 100.0% | 100.0% |
| 0.2 m/s, supported recovery | 100.0% | 99.4% | 100.0% |
| 0.3 m/s, supported recovery | 81.7% | 66.6% | 70.1% |
| 0.4 m/s, supported recovery | 60.6% | 56.3% | 57.1% |

Every kick trial reached its scheduled disturbance. All survivors satisfied
the recovery window, with no simulator faults or invalid actions. Against the
no-push continuation, the push branch gained 41 and lost 6 standard-kick
recoveries and gained 15 and lost 7 at 0.4 m/s. Backward kicks accounted for 28
of the 35 net gains at 0.3 m/s. In that direction the parent recovered 94 of
249, the no-push continuation 7, and the push continuation 35. None recovered
from the 249 backward kicks at 0.4 m/s.

Among the 660 standard-kick trials recovered by both continuations, the
median paired changes for the push branch were one control step longer to
settle, 2 mm more maximum horizontal pelvis displacement, and zero estimated
steps. Push exposure preserved part of the starting policy's recovery skill
through continuation. Both branches finished below the parent on the standard
and strong kicks. This was a single-seed validation pilot with clean
observations and nominal starts.

The local pilot scripts, checkpoints, and per-trial reports are in
`build/p3/early-push-pilot/`.

#### Backward-kick recovery boundary

The frozen P1a seed-0 parent (`build/p1a/seed-0/model_149.pt`) was replayed
on CUDA using mean actions, nominal starts, clean observations, and fixed
dynamics. Each strength used the same 1,000 validation starts and kick
headings uniformly distributed within 45 degrees of body backward at reset.
Initial joint and root positions and velocities matched exactly across cases.
For cases at the same kick time, the pre-kick configuration, velocities,
and policy observations also matched exactly. Each trial had a 20-second
horizon and received a single whole-body impulse.

Supported recovery requires surviving and spending the entire final second
with at least one foot in contact, pelvis speed below 0.1 m/s horizontally,
and tilt below 5 degrees. A detected step requires a foot to recontact
after at least two airborne control samples and move at least 5 cm in the
horizontal plane from its last planted position. This proxy can count late
foot movements during a fall and miss smaller support adjustments.

| Impulse per mass (m/s) | Supported recoveries at 4 s | Falls after a detected step |
| ---: | ---: | ---: |
| 0.200 | 1,000 / 1,000 | 0 |
| 0.225 | 1,000 / 1,000 | 0 |
| 0.250 | 1,000 / 1,000 | 0 |
| 0.275 | 712 / 1,000 | 191 |
| 0.300 | 420 / 1,000 | 346 |
| 0.325 | 252 / 1,000 | 543 |
| 0.350 | 126 / 1,000 | 563 |
| 0.375 | 20 / 1,000 | 527 |
| 0.400 | 0 / 1,000 | 473 |

At two seconds, the same trials recovered 1,000, 417, and 151 times at
0.250, 0.300, and 0.350 m/s respectively. The recovery boundary was similar
at the two timings. All 12,000 trials reached their kick and there were
zero simulator faults or invalid actions.

No recovery at either kick time included a detected step. Among the 580
falls at 0.30 m/s and four seconds, 346 followed a detected landing and
234 occurred without one.
For the falls that followed a landing, the median time from first landing
to failure was 0.42 s. Within 15 degrees of straight back, recovery dropped
from 297 of 323 at 0.275 m/s to 78 of 323 at 0.300 m/s, and to zero at
0.325 m/s. This puts a targeted training pilot near 0.275–0.325 m/s, with
heading tracked separately. Pair the continuation with a no-push control
and compare both to the frozen parent. Track whether touchdown slows the
pelvis and leads to sustained support alongside the recovery rate.

Local scripts and paired per-trial reports are in
`build/p3/backward-kick-sweep/`.

### P3 paired direction and strength grid

The grid evaluates the frozen P1a parent and the clean-start P1b snapshot at
update 100. It applies a one-physics-step horizontal, mass-proportional force
at each link's centre of mass. Directions are 45 degrees apart in the actor's
heading at reset. The five strengths are 0.20, 0.25, 0.275, 0.30 and 0.35 m/s
of impulse per unit mass. Pushes occur at 0.10 s or 4 s so the earlier push
can coincide with initial imbalance and the later push can test a settled
or still-recovering actor.

Each cell and its push-free control use the same 20 validation seeds.
Nominal resets use the standing pose and zero velocity. Mild off-balance
resets use collision-screened poses with joint offsets up to 0.10 rad and
root tilt up to 5 degrees, plus bounded linear and angular root velocities.
The evaluation uses clean observations, fixed dynamics, mean actions and
a 20 s time limit. The final second must meet the tilt, speed and support
criteria for recovery. The report also records the first full quiet supported
window after the push and estimated touchdowns with at least two intervals
airborne and 5 cm of horizontal travel. The step estimate requires a previously
observed contact and omits the terminal frame, so it can miss some steps.

```powershell
New-Item -ItemType Directory -Force build/p3/recovery-grid | Out-Null
python -m physical_actors.eval.push_grid --backend gpu --start quiet --checkpoint build/p1a/seed-0/model_149.pt --output build/p3/recovery-grid/p1a-quiet.json
python -m physical_actors.eval.push_grid --backend gpu --start off-balance --checkpoint build/p1a/seed-0/model_149.pt --output build/p3/recovery-grid/p1a-off-balance.json
python -m physical_actors.eval.push_grid --backend gpu --start quiet --checkpoint build/p1b-from-scratch/curriculum/model_99.pt --output build/p3/recovery-grid/p1b-quiet.json
python -m physical_actors.eval.push_grid --backend gpu --start off-balance --checkpoint build/p1b-from-scratch/curriculum/model_99.pt --output build/p3/recovery-grid/p1b-off-balance.json
```

The CUDA baseline completed 6,560 rollouts, including 160 push-free
controls. There were no simulator faults or invalid actions. Poses and
velocities matched across conditions and checkpoints for each start seed.
Within each checkpoint and timing, the recorded pre-push trajectories
matched the push-free controls exactly. Survival and supported recovery
counts agreed throughout this panel.

| Start and timing | Frozen P1a | Clean-start P1b |
|---|---|---|
| Nominal, 0.10 s | Straight-back pushes recovered 0/20 at every tested strength. At 0.25 m/s, back-left and back-right recovered 1/20 and 2/20. | All eight directions recovered 20/20 at 0.20 m/s. Forward recovered 0/20 from 0.25 m/s onward. |
| Nominal, 4 s | Every direction reached 16/20 through 0.275 m/s. At 0.30 m/s, back and back-left dropped to 0/20 and the other directions stayed at 20/20. | All directions recovered 20/20 at 0.20 m/s. Forward dropped to 0/20 at 0.25 m/s. At 0.30 m/s, forward-left also recovered 0/20 and all other directions recovered 20/20. |
| Off-balance, 0.10 s | All 20 reached the push. Recovery ranged from 9/20 to 15/20 across directions at 0.20 m/s, with some early forward pushes helping relative to the push-free controls. | All 20 reached the push. Recovery ranged from 10/20 to 12/20 across directions at 0.20 m/s. |
| Off-balance, 4 s | 11/20 reached the push and all 11 were quiet immediately beforehand. At 0.30 m/s, 4 of those 11 recovered from straight back, versus 11 from the left and 10 from the right. | 12/20 reached the push and all 12 were quiet immediately beforehand. At 0.25 m/s, none of those 12 recovered from forward and 7 recovered from forward-left. The other six directions recovered all 12. |

Both checkpoints recovered on all 20 nominal push-free trials. The
off-balance push-free controls recovered on 11/20 and 12/20 for P1a and P1b.
No nominal start had reached quiet support by the 0.10 s push. At 4 s, all
nominal starts were quiet just before the push. Thus the first timing tests
the initial transient even on a nominal reset.

The late pushes expose different weak directions for the two checkpoints.
The early off-balance results and push-free falls also show why recovery
after a push and recovery of the initial state need separate measurements.
The 20-seed cells locate training stimuli for P3. A phase gate still needs
a predeclared band and independent held-out confirmation. Per-trial
reports, direction tables and paired gain/loss counts are in
`build/p3/recovery-grid/`.

#### P3 rear-sector training pilot

The pilot compared frozen P1a with two actor warm starts from its
`model_149.pt`. The two PPO runs used fresh critics and optimizers, the
same seed, a fixed learning rate, and one quarter of P1a's saved action
standard deviation. Each ran 50 updates (2,457,600 environment steps,
about 11.4 simulated actor-hours) with a 10-second episode limit and an
equal mix of neutral and stage-0 off-balance starts. Observation noise and
dynamics randomization were disabled. The push branch scheduled one
0.25–0.30 m/s impulse in the rear 90 degrees between 3.75 and 4.25 seconds
in 75% of episodes. The schedule uses elapsed time and can deliver a push
while an actor is still settling.

```powershell
$root = 'build/p3/settled-backward-pilot'
$parent = 'build/p1a/seed-0/model_149.pt'
$common = @('--backend', 'gpu', '--seed', '41', '--envs', '2048', '--iterations', '50',
    '--steps', '24', '--episode-seconds', '10', '--p1b', '--nominal-start-fraction', '0.5',
    '--no-observation-noise', '--no-domain-randomization', '--learning-rate', '0.00001',
    '--schedule', 'fixed', '--warm-start', $parent, '--warm-start-action-std-scale', '0.25')
python -m physical_actors.train.standing "$root/control" @common
python -m physical_actors.train.standing "$root/push" @common --p3 --push-time 3.75 4.25 --push-heading 135 225 --push-strength 0.25 0.30 --push-free-fraction 0.25
$checkpoints = @{parent = $parent; control = "$root/control/model_49.pt"; push = "$root/push/model_49.pt"}
foreach ($branch in $checkpoints.Keys) {
    foreach ($start in 'quiet', 'off-balance') {
        python -m physical_actors.eval.push_grid --backend gpu --split test --checkpoint $checkpoints[$branch] --start $start --directions back-left back back-right --strengths 0.25 0.275 0.30 --seeds-per-cell 64 --output "$root/$branch-$start.json"
    }
}
```

The panel uses 64 paired, held-out starts per cell and 20-second mean-action
replay. The primary band is 0.25 and 0.275 m/s in each rear direction from
nominal starts at four seconds. The advance criterion is at least 52/64
quiet-before-push and supported recoveries in each of the six cells. The
0.30 m/s cells, pushes at 0.10 seconds and off-balance starts probe transfer.

The push branch delivered 3,232 impulses. The three policies completed
7,680 paired CUDA rollouts on 64 test seeds per cell with zero simulator
faults or invalid actions. Every nominal start was quiet and foot-supported
before the four-second push. Each entry below counts final-second supported
recoveries out of 64 trials.

| Four-second push from a nominal start | m/s | Frozen P1a | No-push PPO | Push PPO |
| --- | ---: | ---: | ---: | ---: |
| Back-left | 0.25 | 64 | 64 | 23 |
| Back-left | 0.275 | 51 | 0 | 0 |
| Back-left | 0.30 | 0 | 0 | 0 |
| Back | 0.25 | 64 | 64 | 64 |
| Back | 0.275 | 64 | 40 | 1 |
| Back | 0.30 | 0 | 0 | 0 |
| Back-right | 0.25 | 64 | 64 | 64 |
| Back-right | 0.275 | 64 | 64 | 64 |
| Back-right | 0.30 | 64 | 64 | 64 |

Push PPO passed three of the six primary cells, lost 155 late nominal
recoveries with zero gains against frozen P1a, and lost 81 with one gain
against the no-push continuation. All survivors completed the final
supported window, so the loss reflects falls during the rollout. All three
policies recovered on 64/64 push-free nominal trials. Push-free off-balance
recovery was 49/64 for P1a, 47/64 for no-push PPO and 48/64 for push PPO.

Early off-balance pushes yielded 258, 263 and 256 recoveries out of 576
trials respectively across all nine cells. For late off-balance pushes,
the outcomes were 370/441, 301/423 and 283/432 among trials that reached
the push, respectively. Early nominal pushes yielded 7/576 for P1a and
0/576 for each continuation. Per-cell results, delivery denominators and
matched gains and losses are in `build/p3/settled-backward-pilot/paired-cells.csv`.
Keep frozen P1a as the standing-controller baseline. The result covers one
training seed, a fixed 50-update budget and clean sensed and physical conditions.

#### Train recovery from varied starts and pushes

`--p1b` trains from collision-screened poses with varied joint angles and
root tilt, plus independent linear and angular root velocities up to 0.3 m/s
and 0.3 rad/s respectively. `--nominal-start-fraction 0.25` preserves
practice from a neutral pose with zero velocity. `--p3` adds random
horizontal pushes and can be used with either nominal or varied starts.
By default, 25% of episodes have no scheduled push. The other episodes have
one push scheduled between three and eight seconds, delivered if the actor is
still active at the scheduled time. Genesis applies a mass-proportional
force to each link at its center of mass over one physics step. The policy
receives proprioception and contact observations. The push schedule and its
random generator state are saved for training resume. `--push-time EARLIEST LATEST`
includes control boundaries within that interval and requires at least one.
Each P3 run records the count of pushes delivered in `outcome.json`.
`--push-heading MIN MAX` limits the direction in degrees relative to the
actor's reset forward heading, increasing toward the actor's left. The range
`135 225` covers the rear sector from back-left through back-right.

The following matched commands train for 4,915,200 environment steps per
branch. Both warm-start the same actor at a quarter of the saved exploration
standard deviation and initialize a fresh critic and optimizer. The two
disable observation noise and dynamics randomization for the pilot, and run
the first varied reset stage (joint offsets up to 0.1 rad and tilt up to
5 degrees). The first attempt used the default adaptive PPO settings.
Both branches fell in every deterministic validation replay, including
nominal standing. The push branch delivered just 38 pushes over training.
The commands below use the smaller fixed learning rate from the follow-up.

```powershell
$common = @('--p1b', '--backend', 'gpu', '--envs', '2048', '--iterations', '100',
    '--learning-rate', '0.00001', '--schedule', 'fixed',
    '--no-observation-noise', '--no-domain-randomization', '--nominal-start-fraction', '0.25',
    '--warm-start', 'build/p1a/seed-0/model_149.pt', '--warm-start-action-std-scale', '0.25')
python -m physical_actors.train.standing build/recovery-start-pilot/fixed-varied @common
python -m physical_actors.train.standing build/recovery-start-pilot/fixed-varied-push @common --p3 --push-strength 0.2 0.32
```

For evaluation, `varied-clean` isolates pose and velocity changes,
`kick` uses nominal starts with the fixed evaluation kick, and
`varied-kick` combines the two. `--start-stage` selects the difficulty
for varied starts. The evaluation uses its own disturbance schedule and
reports survival and final-second supported recovery separately.

```powershell
$checkpoint = 'build/recovery-start-pilot/fixed-varied-push/model_99.pt'
python -m physical_actors.eval.standing --backend gpu --checkpoint $checkpoint --scenario varied-clean --start-stage 0 --episodes 256
python -m physical_actors.eval.standing --backend gpu --checkpoint $checkpoint --scenario varied-kick --start-stage 0 --track-settling --episodes 256
```

The fixed-rate follow-up delivered 3,305 training pushes and preserved
quiet standing. Results below count supported recoveries in 256 paired
20-second validation episodes per scenario. The kick was 0.30 m/s at two
seconds, using the same heading for each trial seed across policies.

| Validation scenario | P1a parent | Varied starts | Varied starts and pushes |
| --- | ---: | ---: | ---: |
| Nominal, no kick | 256 | 256 | 256 |
| Mild varied starts, no kick | 190 | 179 | 177 |
| Hard varied starts, no kick | 69 | 60 | 58 |
| Nominal with kick | 205 | 183 | 177 |
| Mild varied starts with kick | 159 | 130 | 135 |

On the combined scenario, push exposure gained 19 and lost 14 recoveries
relative to the varied-start branch. Both branches finished below the
parent on each disturbance scenario. The run covered one training seed,
clean dynamics, and the first reset stage. Checkpoints, logs, paired reports
and comparison scripts are in `build/recovery-start-pilot/`.

#### P1b critic and optimizer transfer

Two P1b branches started from the P1a seed 0 actor, its observation
normalizer, and one quarter of its saved exploration standard deviation.
One branch also loaded the P1a critic, its observation normalizer and the
PPO Adam state. The other initialized its critic and optimizer from scratch.
Both used a fixed learning rate of `1e-5`, including in the restored Adam
parameter groups. Each ran 100 updates with 2,048 environments and 24 steps
per update, for 4,915,200 environment steps. Both used the original standing
reward, clean stage-0 starts with 25% nominal resets, seed 0, and fixed
dynamics. Pushes were disabled during training.

Both runs started a new P1b curriculum with matched RNG streams. The
initial observations and all 24 sampled action batches before the first
PPO update matched exactly. The retained branch loaded 17 Adam parameter
states, each at optimizer step 3,000. The experiment transfers critic and
optimizer state together.

Supported recoveries are counted out of 256 paired 20-second validation
trials per scenario, using mean actions. The evaluation kick was 0.30 m/s
at two seconds. All 6,400 episodes completed with zero simulator faults
or invalid actions.

| Validation scenario | P1a parent | Fresh, 51 updates | Retained, 51 updates | Fresh, 100 updates | Retained, 100 updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal, no kick | 256 | 256 | 256 | 256 | 256 |
| Mild varied starts, no kick | 190 | 183 | 175 | 173 | 177 |
| Hard varied starts, no kick | 69 | 62 | 66 | 59 | 58 |
| Nominal with kick | 205 | 191 | 198 | 174 | 188 |
| Mild varied starts with kick | 159 | 153 | 137 | 125 | 133 |

At 100 updates, retaining PPO state recovered 14 additional nominal kick
trials and lost none compared with the fresh branch. It still lost 17 of
the parent's nominal kick recoveries and gained none. Both branches lost
kick recoveries between 51 and 100 updates. Every disturbance score at
both checkpoints remained below the parent. This comparison used one
training seed, clean observations, and fixed dynamics. The P1a checkpoint
remains the recovery baseline for P3.

Local scripts, initialization audits, checkpoints, and trial reports are in
`build/p1b-state-transfer/`. From the repository root, run the two training
commands followed by the evaluator with the writable cache settings above.

```powershell
python -m build.p1b-state-transfer.run retained
python -m build.p1b-state-transfer.run fresh
python -m build.p1b-state-transfer.evaluate all
```

## P1b pose and velocity ablation

The frozen seed-0 P1a parent ran mean actions on 256 paired, clean
validation seeds for 20 seconds per trial. Each seed kept its yaw, its
collision-screened pose when enabled, and its root velocity vector when
enabled. Pose-only trials started with zero velocity. Velocity-only
trials used the yaw-matched nominal pose. The position and velocity
readbacks verified each pairing before rollout. Mild pose ranges were
up to 0.1 rad per joint and 5° of tilt. Hard pose ranges were up to
0.3 rad and 15°. Both stages used the same root linear and angular speed
limits of 0.3 m/s and 0.3 rad/s.

| Reset factors | Mild recovery | Hard recovery | Mild median fall | Hard median fall |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 256/256 | 256/256 | — | — |
| Pose only | 211/256 | 68/256 | 1.63 s | 1.26 s |
| Root velocity only | 227/256 | 227/256 | 2.08 s | 2.08 s |
| Pose and root velocity | 190/256 | 69/256 | 1.68 s | 1.23 s |

Recovery was most sensitive to pose offsets at the hard stage. At
the mild stage, adding root velocity to the pose offsets gained 13
recoveries and lost 34 on the same seeds. All 45 mild pose-only falls
registered foot contact by 100 ms. Of those, 17 retained at least one
foot contact every control step after first contact, 25 lost and
regained contact, and three lost contact without regaining it before
failure.

The targeted continuation trained on mild pose offsets with zero root
velocity and 25% nominal resets. It used the same parent actor, retained
critic and Adam state, fixed learning rate of `1e-5`, quarter saved
action standard deviation, standing reward, seed 0, and clean
observations and dynamics as the combined-start continuation. The
budget was 100 updates with 2,048 environments and 24 control steps
per update, totaling 4,915,200 steps.

| Validation scenario | P1a parent | Pose-only training, 51 updates | Pose-only training, 100 updates |
| --- | ---: | ---: | ---: |
| Nominal, no kick | 256 | 256 | 256 |
| Mild pose only | 211 | 205 | 202 |
| Root velocity only | 227 | 216 | 212 |
| Mild pose and root velocity | 190 | 185 | 170 |
| Hard pose and root velocity | 69 | 64 | 57 |
| Nominal with standard kick | 205 | 194 | 186 |

At 100 updates, the targeted policy gained four and lost 13 of the
parent's mild pose-only recoveries. It gained zero and lost 19 on
standard kicks. On mild combined starts, pose-only training initially
scored 185 against 175 for the previous combined-start continuation
at 51 updates. At 100 updates the ranking reversed, at 170 against
177. The parent remains the recovery baseline. This was a single-seed
training comparison with clean mean-action validation. Across the
ablation and targeted checkpoint checks, all 5,120 new episodes
completed with zero simulator faults or invalid actions.

The local scripts, checkpoints, and paired reports are in
`build/p1b-start-factors/`. The training harness reuses the local
state-transfer harness above and records the reset override in the
checkpoint contract. With the writable cache settings, run from
the repository root.

```powershell
python -m build.p1b-start-factors.replay
python -m build.p1b-start-factors.train_target pose 0
python -m build.p1b-start-factors.evaluate_target pose 0
```

## P1b early stabilization reward pilot

The pilot kept the mild pose-only resets, 25% nominal starts, seed 0,
retained critic and Adam state, fixed learning rate of `1e-5`, quarter
saved action standard deviation, and 4,915,200-step budget. The preceding
pose-only continuation supplied the standing-reward control. Both runs
matched the initial observations, actor and critic parameters, RNG states,
and sampled actions across the first 24 control steps.

The treatment added four times the signed decrease in stabilization cost
on supported, non-failure steps during the first two seconds. The cost is
the mean of torso tilt divided by 0.3 rad and horizontal pelvis speed
divided by 0.3 m/s, with each component capped at 1. The comparison starts
at the reset state and advances on each eligible step, so a loss of foot
contact leaves the previous cost in place. Improvement and deterioration
contribute with opposite signs.

Each count is out of 256 paired validation starts, with 20 seconds per
trial, clean observations, fixed dynamics, and mean actions. The audit
matched initial states and kick headings across policies. The 3,072 new
CUDA replays recorded zero simulator faults or invalid actions.

| Validation scenario | P1a parent | Control, 51 updates | Treatment, 51 updates | Control, 100 updates | Treatment, 100 updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal, no kick | 256 | 256 | 256 | 256 | 256 |
| Mild pose only | 211 | 205 | 204 | 202 | 198 |
| Root velocity only | 227 | 216 | 218 | 212 | 213 |
| Mild pose and root velocity | 190 | 185 | 185 | 170 | 180 |
| Hard pose and root velocity | 69 | 64 | 63 | 57 | 64 |
| Nominal with standard kick | 205 | 194 | 195 | 186 | 185 |

At 100 updates the treatment gained six mild pose recoveries and lost
ten against the control. On mild combined starts it gained 18 and lost
eight, and on hard combined starts it gained 12 and lost five. The parent
still led on every disturbed scenario at both checkpoints. This single-seed
pilot keeps the parent as the recovery baseline.

The local scripts, checkpoints, and paired comparison report
`early-stabilization-comparison.json` are under
`build/p1b-start-factors/`. Use the writable cache settings and the
preceding pose-only control and parent reports to reproduce the comparison.

```powershell
python -m build.p1b-start-factors.early_stabilization
python -m build.p1b-start-factors.audit_stabilization
python -m build.p1b-start-factors.evaluate_stabilization
```

### Mild pose-only failure diagnosis

The frozen seed 0 P1a parent reproduced all 256 stage-0 pose-only validation
trials exactly, including initial poses and velocities, outcomes, and fall
times. The replay used CUDA, clean observations, mean actions, fixed dynamics,
and a 20 s scoring horizon. There were 211 recoveries and 45 falls, with zero
simulation faults or invalid actions.

The diagnostic uses the first 2 s and excludes failure and post-reset frames.
It measures horizontal distance from the pelvis to the convex hull of the
projected foot boxes flagged in contact in that control interval. This is a
geometry proxy for where the feet can support the actor. It uses whole collider
boxes and the pelvis link position, so it cannot locate the actual contact
patch or the whole-body center of mass.

| First two seconds | Fell (45) | Recovered (211) |
|---|---:|---:|
| Pelvis at least 2 cm outside the hull for 0.2 s continuously | 45 | 7 |
| Pelvis at least 2 cm outside the hull for 0.4 s continuously | 45 | 0 |
| Completed a step of at least 5 cm after at least two airborne control samples | 24 | 98 |
| Any motor reached 95% of its torque cap | 0 | 0 |

The first 0.2 s outside streak ended at a median of 0.55 s among falls,
whose median failure time was 1.63 s. At 1 s, every trial was still active
and had foot contact. Median pelvis speed was 0.51 m/s in eventual falls
and 0.052 m/s in eventual recoveries. Of the 17 falls that maintained at
least one foot in contact after first contact, 16 lifted a foot and six
completed a qualifying step. Both knees and elbows approached a joint
limit in both outcome groups. Peak measured motor torque was 86% of cap
in falls and 93% in recoveries.

These observations prioritize recovery step timing and placement. A follow-up
should measure whether a touchdown brings the feet under the moving actor and
arrests drift, alongside pose-only recovery, nominal quiet standing, and
standard-kick recovery. The replay is observational and covers one checkpoint
and one reset difficulty.

Local trace and summary artifacts are under `build/p1b-start-factors/` in
`parent-pose-dynamics.npz`, `parent-pose-dynamics.json`, and
`parent-pose-dynamics-aligned.json`. To reproduce them in a fresh output set
with the parent checkpoint and `parent-stage0.json` available, use the writable
cache settings and run

```powershell
python -m build.p1b-start-factors.diagnose
python -m build.p1b-start-factors.align_diagnostic
```

### P1b touchdown timing and target reach

The frozen P1a parent replay yielded 171 qualifying touchdowns in the first
two seconds. The table uses only the first touchdown in each trial. Positive
placement is ahead of the pelvis along its pre-touchdown horizontal motion,
estimated over three control intervals. Speed change compares the last
pre-touchdown speed with the speed 250 ms after contact.

| First touchdown | Recovered | Fell |
|---|---:|---:|
| Trials | 98 | 24 |
| Median time | 0.38 s | 1.04 s |
| Median signed foot center placement | +7.2 cm (96 trials) | −33.3 cm |
| Median speed change at +250 ms | −0.088 m/s (98 trials) | +0.023 m/s (17 trials) |
| Fell before the +250 ms measurement | 0 | 7 |

At pre-touchdown speeds of 0.30–0.60 m/s, median placement was +12.9 cm in
29 recoveries and −29.9 cm in nine falls. At 0.10–0.30 m/s, both medians
were ahead of the pelvis by 2–3 cm. These groups differ in pre-touchdown
state and timing. Of 211 recoveries, 113 had no qualifying step, and their
median pelvis speed at 1 s was 0.029 m/s.

A second CUDA replay reproduced all 256 outcomes, times and saved
geometry exactly. Forward kinematics matched the measured Genesis foot
centers and corners to within 2 μm at the inspected snapshots. At each
snapshot, the screen held the pelvis pose fixed and sampled 32,768
configurations within the six leg-joint target ranges, plus endpoints
and neutral. A candidate counted if the foot box's lowest point was
within 1 cm of the floor. The knee target range was ±0.045 rad.

With the current mapping, the same 17 of 24 falls with a step had a sampled
target placing the swing foot center at least 10 cm ahead of the pelvis
at touchdown and 100 ms earlier.
Allowing directional offsets increased the sampled median lead at the
touchdown snapshots from 21.5 to 26.8 cm, and the count stayed at 17/24.
All 21 falls without a qualifying step had a candidate for at least one
leg at 0.5 s with the current mapping. These are geometric candidates.
The screen holds the pelvis fixed and omits the time, stance forces and
collision constraints involved in making a step.

The motor check used 256 paired 20-second CUDA trials with separate
diagnostic seeds 3,000,000–3,000,255 and mild pose-only starts. In one
replay, the frozen policy ran unchanged. In the other, between 0.12 s
and 0.8 s, a single swing-leg command was eligible when the other foot
was supporting, the swing foot had been airborne for two control samples,
and pelvis speed was 0.30–0.65 m/s. The probe selected a target from the
existing action range with a projected foot center at least 10 cm ahead
and a lowest box point within 2 cm of the floor. It held that target for
up to 150 ms, ending on contact or at 0.8 s. The parent controlled the
rest of the body throughout.

The trigger fired on 43 trials and a candidate was applied in 38.
Initial poses matched exactly, as did each treated trajectory through
the last pre-intervention state. The 218 untouched episode records
matched exactly. Both arms had 37 touchdowns within 250 ms of the
trigger and 22 touchdowns at least 10 cm ahead. The paired median lead
increased by 1.8 cm, median touchdown timing was unchanged, and there
was no improvement in braking over the first 250 ms. Supported
recovery fell from 198/256 to 195/256, with zero gains and three losses.
There were no simulator faults or invalid actions.

This short swing-leg intervention can move the landing point. Its
outcomes leave open whether coordinated stance and swing commands can
improve recovery. The result did not warrant a touchdown-placement
reward pilot.

The local reports and scripts are in `build/p1b-start-factors/`.
`touchdown-analysis.json` contains first and subsequent touchdowns.
`touchdown-reach.json` includes the resolved joint target bounds and the sampled
reach per state. `touchdown-motor-preflight.json` contains the paired
physics outcomes. The scripts run with the writable cache settings.

```powershell
python -m build.p1b-start-factors.touchdown_analysis
python -m build.p1b-start-factors.touchdown_capture
python -m build.p1b-start-factors.touchdown_reach
python -m build.p1b-start-factors.touchdown_motor_preflight
```

### P1b stance-leg braking probe

The frozen P1a parent ran on paired, mild pose-only starts for up to 20 s
on CUDA. The same pose and yaw were used in each arm, with zero initial
velocity, clean observations, fixed dynamics and mean actions. The
intervention triggered once per trial between 0.12 s and 0.75 s, when pelvis
speed was 0.27–0.65 m/s, both feet had made contact since reset and at least
one was currently in contact. It applied opposite hip and ankle pitch and
roll offsets to the contacting legs for up to 150 ms, using the initial
horizontal drift direction in the current pelvis frame. The parent
supplied the other motor commands. The standard action bounds, motor
caps and free root applied throughout.

On calibration seeds 3,010,000–3,010,255, the tested gains were −0.12,
−0.06, +0.06 and +0.12 rad. The signed gains specify the direction and
maximum magnitude of the joint target offset. The −0.12 rad gain gave
the largest paired median reduction in pelvis velocity along the initial
drift after 250 ms (0.033 m/s). Recovery counts were 195/256 for the
parent and 185, 189, 193 and 187 for the four gains in that order.

The confirmation used seeds 3,020,000–3,020,255 for three arms: the
parent, the selected stance correction, and the same correction with a
swing-leg placement command. The swing command could start during the
150 ms stance window after two airborne samples with the other foot
supporting. It used the preceding foot placement probe's geometry and
held the selected target until touchdown or the end of the window.

| Controller | Final-second supported recovery | Gained / lost vs. parent | Paired median difference in drift-direction velocity at 250 ms | Paired median difference in horizontal speed at 250 ms |
|---|---:|---:|---:|---:|
| Frozen parent | 198/256 | — | — | — |
| Stance correction | 191/256 | 1 / 8 | −0.034 m/s | less than 0.001 m/s lower |
| Stance and swing | 190/256 | 1 / 9 | −0.035 m/s | +0.009 m/s |

The trigger matched on 244 trials, including 55 of the parent's 58
falls. Most triggers occurred in double support (219/244). The two
interventions recovered the same one of those 55 falls. The coordinated
arm issued 108 swing commands and recorded 96 corresponding foot
contacts within 250 ms of the trigger. All triggered trials were still
active and supported at 250 ms. Peak measured motor effort during this
interval was below 80% of the realized caps in all three arms.

The drop in the initial drift component with nearly unchanged or higher
horizontal speed suggests that the correction redirected motion. Both
variants lost more recoveries than they gained. Keep the parent as the
baseline and defer a training reward based on these corrections. The
probe covers one checkpoint, one reset stage and one class of brief
motor commands.

Across calibration and confirmation, 2,048 episodes ran without
simulator faults or invalid actions. Initial states and pre-command
traces matched exactly within each panel, and untreated trials had
identical outcome records. The local reports are
`build/p1b-start-factors/stance-braking-calibration.json` and
`build/p1b-start-factors/stance-braking-confirmation.json`.

```powershell
python -m build.p1b-start-factors.stance_braking calibration
python -m build.p1b-start-factors.stance_braking confirmation
python -m build.p1b-start-factors.stance_braking_audit
```

### P1b coordinated motor search

The frozen seed-0 P1a parent fell on 58 of 256 fresh mild pose-only
starts (diagnostic seeds 3030000–3030255). We selected the first 32 falls
in seed order and reproduced each fall time across eight copies of
its initial state on CUDA. All runs used clean fixed dynamics, zero
initial velocities and mean policy actions.

The search added linearly interpolated offsets to all joint commands
for the first 0.9 s. Each sequence used four adjustable knots in
normalized action coordinates and ended at a zero offset. The rig,
action bounds and motor caps stayed fixed, and the root remained free.
The search ran 192 three-second candidates per start (24 rounds of
eight), ranking by survival, then favoring low torso tilt, low pelvis
speed, foot support during the third second and small offsets.
The frozen parent supplied all actions after the prefix.

Replaying the eight highest-ranked candidates per start for 20 s
produced 240 supported recoveries in 256 candidate replays. The candidate
ranked first on the three-second window recovered on 31 of 32 starts,
and replaying the other ranks added zero starts to that count. Recovery
required foot support, tilt below 5 degrees and horizontal pelvis speed
below 0.1 m/s throughout the final second. There were zero simulator
faults or invalid actions in the screening, search or full replays.
At 0.9 s, the median horizontal pelvis speed estimated from consecutive
poses on the 31 recovered starts was 0.116 m/s with the command offsets
and 0.485 m/s with the parent alone.

These trajectories show that the current rig can recover from most of
the selected starts under its existing control limits. Search used
multiple simulated attempts from each exact initial state. The P1b
policy still needs to learn an early correction that works on held-out
starts, and the experiment made no changes to the parent or to P3.
The local `motor-search.json` report records the checkpoint and seed
metadata, initial screening and ranked replay outcomes.
`motor-search-trajectories.npz` stores the candidate offsets, paired
early poses and actions for each successful start and its full
recovery trace. In the baseline arrays, only samples before the
recorded fall belong to the initial episode.

```powershell
python -m build.p1b-start-factors.motor_search
python -m build.p1b-start-factors.motor_search_audit
```

### P1b observation-based imitation pilot

The pilot distilled selected motor-search trajectories into a small network
added to the frozen seed-0 P1a parent. It used three fresh 256-start panels
beginning at seeds 4000000, 4000256 and 4000512. In each panel, the first 32
parent falls in seed order were eligible for motor search. Each start used
192 three-second search candidates across 24 rounds. The highest-ranked
of the eight shortlisted sequences that passed the full 20-second
supported-recovery check supplied the demonstration.

The target was the difference between the corrected command and the parent
command after clipping, both computed from the same observation. Each
demonstration recorded all control steps of the 0.9-second correction and
zero corrections every 0.1 s from handover to 3 s. The first 32 successful
parent trajectories per panel and 32 nominal trajectories from the panel
beginning at seed 4100000 supplied zero-correction examples.

The first two panels and the nominal examples trained an MLP with two
64-unit hidden layers for 1,200 AdamW updates at a learning rate of 0.001.
Each batch sampled equally from the demonstration and zero-correction
trajectory groups.
The third panel was reserved for measuring imitation error, and the number
of updates was fixed before rollout evaluation. The MLP used the standard
actor observations, including the previous action. It ran throughout each
episode without access to the reset seed, a clock or the search trajectory.
The parent, rig, motor bounds and action-to-target mapping stayed fixed.

The search confirmed 31, 30 and 30 demonstrations in the three panels.
The fit used 61 recovery trajectories and 96 zero-correction trajectories.
On the third panel's 0.9-second recovery prefixes, per-action RMSE fell
from 0.287 with zero correction to 0.180 with the learned correction.
The same model had RMSE 0.043 on the panel's zero-correction prefixes.

Closed-loop validation compared the frozen parent with the same parent plus
the learned correction on 256 paired 20-second starts per scenario. The
primary scenario was mild pose-only recovery. Mild combined pose and
velocity perturbations, nominal standing and the standard 0.30 m/s kick at
2 s served as regression checks. Recovery required survival and a final
second with foot support, tilt below 5 degrees and horizontal pelvis speed
below 0.1 m/s.

| Scenario | Frozen parent | Parent + learned correction | Paired gains | Paired losses |
|---|---:|---:|---:|---:|
| Mild pose only | 211/256 | 208/256 | 5 | 8 |
| Mild pose and velocity | 190/256 | 188/256 | 10 | 12 |
| Nominal standing | 256/256 | 256/256 | 0 | 0 |
| Standard kick | 205/256 | 175/256 | 0 | 30 |

All 2,048 validation episodes ran on CUDA without simulator faults or
invalid actions. The audit matched parent outcomes and fall times to
earlier validation reports and verified the trial pairing and disjoint
seeds. All 30 new kick failures were falls. The imitation fit used a
single seed and clean fixed dynamics. It improved prediction of the
demonstrated commands, but recovery declined in the target scenario and
after kicks. Keep the frozen parent as the P1b and P3 baseline and stop
this branch before PPO fine-tuning.

The local `imitation-data.pt` stores the demonstrations, seed lists, search
scores and replay outcomes. `imitation-model.pt` stores the model, fit
metrics and hashes. The local `imitation-validation.json` records full
paired outcomes and both controllers' shared starting states.

```powershell
python -m build.p1b-start-factors.imitation all
python -m build.p1b-start-factors.imitation_audit
```

## P1b motor search after learned control

Replay 256 fresh mild pose-only starts (diagnostic seeds 3,040,000–3,040,255)
with zero initial velocities, clean observations, fixed dynamics and mean
actions. The frozen P1a parent recovered on 200 starts, the learned
controller on 203, and handing control from the learner to the parent
after 0.4 s recovered 206. Paired against the parent throughout, the
handoff gained 12 recoveries and lost six. Recovery required a full
20-second rollout with foot support, tilt below 5° and horizontal pelvis
speed below 0.1 m/s throughout the final second.

Select the first 32 of 50 live handoff failures in seed order. Each
candidate replays the same learned prefix from the reset pose and checks
exact joint positions, velocities, actor observations and episode step
counts at handoff. The zero-correction duplicates also match all baseline
outcome rows exactly. Search uses the existing 0.9-second motor
correction, joint target bounds and torque caps, with the frozen parent
in control after the correction. Each start gets 24 rounds of eight
candidates scored over three seconds, including the 0.4-second prefix.
The eight highest-scoring sequences then run the full 20 seconds.

At least one shortlisted sequence recovered 13/32 selected failures and
the top-ranked sequence recovered 12/32. The learner throughout failed
on 31 of the 32 selected starts, with 12 of those rescued by search.
Only one of the selected starts recovered with the parent throughout.
This is a per-start search result on one diagnostic panel. The earlier
reset-time search used a different panel, so the two rescue counts do
not isolate the effect of delaying the correction. The probe completed
6,144 short and 1,280 full CUDA rollouts without simulator faults or
invalid actions. The rescue count fell short of the majority required
for an imitation refit. The frozen parent remains the baseline.

The local `handoff-search.json` records outcomes, scores and artifact
hashes. The matching `handoff-search.pt` stores the reset and handoff
states and shortlisted motor sequences.

```powershell
python -m build.p1b-start-factors.handoff_search
python -m build.p1b-start-factors.handoff_audit
```

## P1b matched motor-search timing

Compare the same 32 mild pose-only starts from the handoff search at
three correction onsets. Start at reset or wait 0.4 seconds under the
frozen parent or the learned controller. All three conditions use the
same reset poses, zero initial velocity, clean observations, fixed
dynamics and mean actions. Use the same search seed and budget of
24 rounds of eight candidates per start. Each candidate gets three
seconds of scoring from correction onset, including the 0.9-second
motor correction and the subsequent return to the frozen parent.
Joint target bounds and torque caps are the same in all conditions.
Replay each eight-candidate shortlist for 20 seconds from reset and
apply the same final-second supported recovery criterion.

| Correction onset | Top-ranked recovery | Any shortlisted recovery | Recovery on the 31 starts where the parent fell |
| --- | ---: | ---: | ---: |
| At reset | 29/32 | 29/32 | 28/31 |
| After 0.4 seconds under the frozen parent | 10/32 | 10/32 | 9/31 |
| After 0.4 seconds under the learned controller | 13/32 | 13/32 | 12/31 |

Reset-time search recovered every start recovered by either delayed
search. The learned prefix recovered three more starts than the parent
prefix, and both prefixes left substantially fewer recoveries than
starting at reset. This comparison supports prioritizing correction in
the first 0.4 seconds on these mild starts. The 32 starts were selected
because the learned-to-parent handoff failed on them, and each sequence
was optimized per start with a finite search budget. These counts
measure recovery under that budget and cohort. The frozen parent remains
the evaluation baseline, and PPO remains paused.

The zero-correction replays reproduce the corresponding reference
outcomes exactly. Every delayed candidate also checks the physical state,
actor observations and episode step count at handoff. The probe completed
18,432 short and 1,792 full CUDA rollouts with zero simulator faults or
invalid actions. The local
`matched-motor-search.json` contains per-start results and shortlist
scores. The companion tensor file stores the two handoff states and the
shortlisted motor commands. The audit report records the paired counts.

```powershell
python -m build.p1b-start-factors.matched_motor_search
python -m build.p1b-start-factors.matched_motor_search_audit
```

## P1b early learned handoff

On the same 32 mild pose-only starts, apply the imitation controller for
0.1 or 0.2 seconds, then either hand control directly to the frozen parent
or search for a 0.9-second motor correction before returning to the parent.
Keep the reset poses, zero initial velocity, search seed, motor limits,
24 rounds of eight candidates, and three-second scoring horizon from
correction onset. Replay each shortlist for 20 seconds from reset and
score supported recovery over the final second. Before running, require
at least 24 of the same 29 reset-time successes (80%, rounded up) to
collect fresh demonstrations and refit.

| Correction onset | Direct handoff | Top-ranked or any shortlisted recovery | Shared with reset-time recoveries |
| --- | ---: | ---: | ---: |
| At reset (previous run) | 1/32 | 29/32 | 29/29 |
| After 0.1 s of learned control | 6/32 | 23/32 | 23/29 |
| After 0.2 s of learned control | 2/32 | 19/32 | 19/29 |
| After 0.4 s of learned control (previous run) | 0/32 | 13/32 | 13/29 |

Both early searches gained 17 recoveries over their direct handoff and
retained every direct-handoff success. The search at 0.1 s recovered
all 19 starts recovered at 0.2 s, and both recovered all 13 starts
recovered at 0.4 s. The 0.1 s handoff missed the refit criterion by one
start. Demonstration collection and PPO stayed paused, with the frozen
parent as the evaluation baseline. The monotonic decline across these
timings applies to this selected cohort and search budget. Each
searched correction was optimized for its specific start.

The probe completed 12,288 short and 1,536 full CUDA rollouts with zero
simulator faults or invalid actions. Both no-intervention learner
replays matched their recorded outcomes exactly. Each search candidate
replayed the learned prefix and matched the physical state, actor
observation and episode age at handoff. The local `early-handoff.json`
contains the paired outcomes and `early-handoff.pt` stores the handoff
states and shortlisted motor commands.

```powershell
python -m build.p1b-start-factors.early_handoff
python -m build.p1b-start-factors.early_handoff_audit
```

## P1b imitation on early learner states

The pilot queried the motor-search teacher at reset and again after 3, 6 and
9 control steps of the existing learned correction (0, 0.05, 0.10 and 0.15 s).
It screened 256 fresh mild pose-only starts beginning at seed 4,200,000 and
selected the first 32 learner falls that were still active at step 9. Each
query used an uninterrupted replay of the original learner up to that step.
The search verified the exact physical state, actor observation and episode
age before testing a correction. Search used 24 rounds of eight candidates,
three seconds of scoring from the query and a 0.9 s correction followed by
parent control. The original motor caps and joint target ranges applied.

The first successful finalist in search rank supplied three observation and
action pairs per query and start, based on the full 20 s supported recovery
criterion. Search found 29, 28, 23 and 21 recoveries at the four query times,
yielding 303 labels. The refit mixed these with the original correction
prefixes and zero-correction examples from successful parent trials.
The latter included 32 mild pose-only starts and 64 starts each for nominal
standing and standard kicks. The nominal and kick guard pools started at
seeds 4,210,000 and 4,210,256. Kick examples included observations sampled
every control frame in the first half-second after the kick.

A fresh two-layer, 64-unit residual model used 1,200 AdamW updates at
0.001 with fitting seed 26014. Batches contained 128 early query samples
and 32 each from the original correction, pose guard, nominal guard and
kick guard groups. The actor used its current proprioceptive observation
and the frozen parent's mean action throughout replay. The PPO entry
criterion was to improve on the parent in mild pose-only recovery and
match or exceed it in nominal standing and the standard kick.

Each condition used the same 256 held-out validation trials, a 20 s
horizon, mean actions and clean fixed dynamics on CUDA. A recovery required
foot support, torso tilt below 5 degrees and horizontal pelvis speed below
0.1 m/s throughout the final second. Gains and losses compare the refit
with the parent on the same trials.

| Validation condition | Frozen parent | Original imitation | Early-state refit | Gains / losses |
|---|---:|---:|---:|---:|
| Mild pose only | 211/256 | 208/256 | 192/256 | 14 / 33 |
| Mild pose and velocity | 190/256 | 188/256 | 168/256 | 22 / 44 |
| Nominal standing | 256/256 | 256/256 | 256/256 | 0 / 0 |
| Standard kick | 205/256 | 175/256 | 197/256 | 9 / 17 |

The refit passed the nominal gate and missed both disturbance gates.
It recovered 22 more kick trials in net than the original imitation and
16 fewer mild pose-only starts. The refit changed both the demonstration
mix and the observation normalization in one fit, so their individual
effects remain unmeasured. The frozen parent remains the baseline and PPO
stayed paused.

The audit verified seed separation, the teacher label selection and exact
parent replay agreement with the previous validation. The pilot completed
24,576 short search rollouts and 5,120 full-horizon-capped rollouts with
zero simulator faults or invalid actions. Local artifacts under
`build/p1b-start-factors` include `learner-states-data.pt`,
`learner-states-model.pt`, `learner-states-validation.json` and
`learner-states-audit.json`.

```powershell
python -m build.p1b-start-factors.learner_states all
python -m build.p1b-start-factors.learner_states_audit
```

### P1b PPO from scratch with varied starts

The pilot compared two fresh seed-0 PPO runs on CUDA. Both used the P1a
standing reward, 10 s training episodes, and the original P1a seed-0 budget
of 150 updates with 8,192 environments and 24 control steps per rollout
(29,491,200 environment steps per branch). Actor and critic parameters and
Torch CPU and CUDA RNG states matched at initialization. Both started with an
empty Adam state and used the original adaptive learning rate starting at
0.001 and action standard deviation starting at 0.6. Training used fixed
dynamics and clean observations, with no scheduled pushes.

The control always reset to nominal standing. The curriculum mixed 25%
nominal resets with poses from a collision-screened bank from the first update.
The initial bank sampled joint offsets within 0.05 rad, root tilt within
2.5 degrees and zero root velocities. The second bank used 0.10 rad and
5 degrees, also with zero root velocities. The final planned stage retains that
bank and adds root velocity perturbations.

Promotion checks after updates 50 and 100 each used a separate 256-trial panel
from seed 4,300,000 or 4,300,256. A stage required 231 supported recoveries in
20 s with mean actions to advance. The curriculum recovered on 34/256 trials
after update 50 and 256/256 after update 100. The larger pose bank took effect
on subsequent resets during the last 50 updates. The training budget ended
after that block, with zero initial root velocity throughout training.

Validation used 256 paired starts per condition, seeds 1,000,000–1,000,255,
with mean actions, fixed dynamics and a 20 s horizon. A recovery required at
least one foot in contact, torso tilt below 5 degrees and horizontal pelvis
speed below 0.1 m/s throughout the final second.

| Validation condition | Frozen parent | Nominal-only PPO 50 / 100 / 150 | Curriculum PPO 50 / 100 / 150 |
|---|---:|---:|---:|
| Nominal standing | 256 | 0 / 256 / 256 | 0 / 256 / 0 |
| Mild pose only | 211 | 54 / 200 / 176 | 10 / 224 / 0 |
| Mild pose and velocity | 190 | 34 / 169 / 150 | 5 / 197 / 0 |
| Standard kick | 205 | 0 / 146 / 141 | 2 / 183 / 0 |

At update 100, the curriculum gained 28 and lost 15 mild pose-only recoveries
relative to the frozen parent. With initial velocities added during evaluation,
it gained 29 and lost 22. It recovered on 37 more kick trials than the matched
nominal control and 22 fewer than the frozen parent. The 100-update checkpoint
is worth retaining for clean off-balance starts. The parent stays the overall
evaluation baseline and P3 remains gated on P1b and P2 qualification.

At update 150 the curriculum survived 241 mild pose-only trials, 219 mild
pose-and-velocity trials and all 256 nominal starts. None met the quiet,
supported final-second criterion. All 152 kick survivors exceeded the
0.1 m/s final-second speed threshold and stayed within the tilt threshold.
Their median peak horizontal pelvis speed in that second was 0.169 m/s.
The last 50 updates combined additional training with the move to a larger
pose bank, so their individual effects remain unmeasured.

The audit verified matching initial parameters and RNG states, the stage
transitions, disjoint curriculum-check and evaluation seeds, and agreement
with previous parent outcomes. Training and all 7,680 evaluation rollouts
had zero reported simulator faults or invalid actions. Local artifacts under
`build/p1b-from-scratch` include the two branches' checkpoints, stage gate
reports, `validation.json` and `audit.json`. This was a single-seed clean
pilot. The formal P1b validation gates remain open.

```powershell
python -m build.p1b-from-scratch.experiment all
python -m build.p1b-from-scratch.audit
```

### P1b continuation with matched pose resets

Both branches resumed the 100-update curriculum checkpoint with the same
actor, critic, observation normalization, Adam state, saved adaptive learning
rate and RNG streams. Both started fresh episodes at update 100. The nominal
reset mask and all 2,078 nominal poses matched, and all initial velocities
were zero. The small branch retained its collision-screened bank with offsets
up to 0.05 rad and 2.5 degrees. The larger branch switched to 0.10 rad and
5 degrees. Both used the same standing reward, 25% nominal resets, fixed
dynamics, clean observations and no training pushes.

Each branch completed 50 more updates with 8,192 environments and 24 control
steps per rollout, or 9,830,400 control steps. The only training intervention
between branches was the reset bank. The original 150-update run had carried
live episodes across the change in pose bank. This matched comparison used
fresh resets in both branches to control that difference.

Validation replayed the source, both branches at updates 110, 125 and 150,
and the original update-150 checkpoint. Each condition used the same 256
validation starts and a 20 s horizon with mean actions. The final supported
second required horizontal pelvis speed below 0.1 m/s, torso tilt below
5 degrees and at least one foot in contact on every control step.

Quiet, supported recoveries out of 256 per condition:

| Validation condition | Source at 100 | Original at 150 | Small offsets 110 / 125 / 150 | Larger offsets 110 / 125 / 150 |
|---|---:|---:|---:|---:|
| Nominal standing | 256 | 0 | 256 / 256 / 110 | 256 / 256 / 256 |
| Mild pose only | 224 | 0 | 222 / 215 / 128 | 226 / 217 / 234 |
| Mild pose and velocity | 197 | 0 | 202 / 193 / 109 | 201 / 196 / 205 |
| Standard kick | 183 | 0 | 178 / 160 / 95 | 180 / 147 / 127 |

All nominal trials survived. In the small branch at update 150, the 146
nominal trials that missed recovery exceeded the speed cutoff for a median
of one control interval in the final second. All had held a quiet second
earlier in their rollout. In the original update-150 run, all nominal trials
missed the speed cutoff for a median of 19 intervals in the final second
and none had held a quiet second. Neither group hit the tilt or support
cutoff in the final second. The larger-offset branch kept quiet nominal
standing at every check, so larger offsets alone cannot account for the
loss in the original run. The comparison does not isolate the effect of
carrying live episodes through the stage change.

At update 150, the larger-offset branch gained 11 and lost one mild
pose-only recovery relative to the source. It gained nine and lost one
when the starts also included initial velocities. Kick recovery fell
from 183 to 127, with 56 additional falls and zero newly recovered kicks.
All 127 kick survivors settled. The original frozen P1a parent recovered
205 kicks on the same panel and remains the overall baseline. The
larger-offset update-150 checkpoint is available for clean off-balance
starts. This was a single-seed continuation and the formal P1b gates
remain open.

The audit verified zero reported simulator faults or invalid actions
during training and all 8,192 CUDA evaluation rollouts. It checked the
actual reset stages, checkpoint hashes, paired initial states, and
agreement with the previous source and original-run outcomes. Local
artifacts under `build/p1b-curriculum-continuation` include the
checkpoints, reset and provenance logs, `validation.json`, nominal
traces, and `audit.json`.

```powershell
python -m build.p1b-curriculum-continuation.train_pair both
python -m build.p1b-curriculum-continuation.validate_pair
python -m build.p1b-curriculum-continuation.audit
```

### Curriculum kick regression diagnosis

Replay the 256 standard-kick validation trials from the matched pose-reset
continuation at updates 100, 110, 125 and 150 of the larger-offset branch.
Use the same CUDA backend, clean fixed dynamics, mean actions, kick heading
and 0.30 m/s impulse per unit mass at two seconds. Score the same 20-second
episodes and final-second supported recovery. Compare the 56 recoveries lost
between updates 100 and 150 with the 127 recoveries retained across those
checkpoints.

Two crossover replays exchange the update-100 and update-150 actors just
before the action for the kick interval. Each replays the original first two
seconds and verifies the exact positions, velocities, actor observations
and episode age at the switch. The simulator carries the live state and
controller history through the boundary. The switch is only a diagnostic.

The trace records end-of-control-interval pelvis velocity, torso tilt,
foot-collider centers, contact flags and maximum motor torque relative to
the cap from the last half-second before the kick through two seconds after.
Post-fall samples and the termination sample are excluded. A qualifying
touchdown follows at least two airborne contact samples and at least 5 cm
of horizontal travel from the last contact. Lead measures foot-center
position relative to the pelvis along the kick direction.

| Policy before kick | Policy at and after kick | All recoveries | Recoveries among the 56 lost trials |
|---|---|---:|---:|
| Update 100 | Update 100 | 183/256 | 56/56 |
| Update 110 | Update 110 | 180/256 | 53/56 |
| Update 125 | Update 125 | 147/256 | 20/56 |
| Update 150 | Update 150 | 127/256 | 0/56 |
| Update 100 | Update 150 | 183/256 | 56/56 |
| Update 150 | Update 100 | 125/256 | 0/56 |

Every lost recovery at update 150 followed the policy used before the
kick in the crossover. The update-150 actor recovered exactly the same
183 trials as update 100 when given its pre-kick rollout. The reverse swap
caused two additional falls among the previously retained trials. This
isolates the effect of the pre-kick rollout as a whole on this panel.
The switch does not isolate a particular joint angle, body velocity or
contact state.

Of the 56 lost recoveries, 52 were pushes toward the actor's left within
45 degrees of the lateral axis at reset. At the kick, all 56 had both
feet in contact at both checkpoints. Median left and right foot centers
relative to the pelvis along the actor's right axis moved from −7.8 and
+12.5 cm at update 100 to −5.0 and +15.7 cm at update 150. The retained
trials showed a similar shift. For the lost trials, median velocity in
the kick direction rose from 0.139 to 0.304 m/s at 250 ms and went from
−0.077 to +0.219 m/s at one second. All 56 were still active at both
samples. No lost trial reached 95% of a motor's torque cap or completed
a qualifying touchdown within the first second in either uninterrupted
run. The pre-kick lateral stance is a candidate for a controlled test.

Artifacts are in `build/p1b-curriculum-continuation`. The report records the
checkpoint hashes, outcome rows, cohort membership, direction counts and
paired motion summaries. The trace and audit are saved separately. The audit
verified 1,536 clean CUDA replays with zero simulator faults or invalid
actions. This diagnosis uses one training seed and the existing validation
panel. No policy training was run.

```powershell
python -m build.p1b-curriculum-continuation.kick_diagnostic
python -m build.p1b-curriculum-continuation.kick_diagnostic_audit
```

### Lateral stance intervention preflight

Test whether the learned standing policies can keep a reciprocal shift of
the feet relative to the pelvis after a motor adjustment ends. Use frozen
update-100 and larger-offset update-150 policies, mean actions, fixed
dynamics and 256 fresh nominal starts (diagnostic seeds 3,050,000–3,050,255).
Measure foot-collider centers along the actor's right axis at reset. Apply
equal roll offsets to the two hip targets and opposite roll offsets to the
ankle targets. Each offset ramps up from 0.5 to 1 s, holds through 2.75 s
and ramps to zero by 3 s. The existing target bounds and torque caps apply
throughout, with a free root and no state setting during the rollout.

The calibration tested zero and both signs of 0.02, 0.04, 0.08 and 0.12 rad.
At both proposed impact times (3.10 s and 3.35 s), an adjustment had to
move the median foot midpoint at least 1.5 cm toward the other checkpoint
and close at least half the gap. It also had to keep all trials live and
in double support, with paired median changes within 1.5 cm in stance width
and 0.04 m/s in lateral pelvis velocity. The unadjusted midpoint gap was
2.70 cm and 2.75 cm at those times, respectively.

| Policy and largest offset toward the other stance | Midpoint shift at 3.10 s | Midpoint shift at 3.35 s | Lateral velocity change at 3.10 s |
|---|---:|---:|---:|
| Update 100, −0.12 rad hip offset | +2.59 cm | +0.65 cm | +0.062 m/s |
| Update 150, +0.12 rad hip offset | −1.58 cm | −0.69 cm | −0.052 m/s |

All 4,608 CUDA rollout prefixes had both feet supported and the full
original episode age at the two measurements. At 100 ms after release,
the largest offsets also changed lateral velocity beyond the bound.
By 350 ms, every offset left less than 0.7 cm of shift in the desired
direction. Neither checkpoint qualified for confirmation, so the reserved
paired left/right kick and no-kick panel was unused. The motor adjustment
could create a transient displacement. Its calibration leaves the effect
of lateral stance on kick recovery unresolved. No PPO updates ran.

The ignored experiment directory stores the full calibration grid in
`lateral-stance.json`, the per-trial samples in `lateral-stance.npz` and
the independent gate and provenance check in `lateral-stance-audit.json`.

```powershell
python -m build.p1b-curriculum-continuation.lateral_stance
python -m build.p1b-curriculum-continuation.lateral_stance_audit
```

## P4a paired fall baseline

The fall replay uses the Walking clip only to choose the initial pose. A pose
must pass the reference screen, match the active rig and joint order, and clear
a collision query on the replay backend. Every trial starts at zero velocity.
A one-tick horizontal force at each link's centre of mass applies the kick.
Its nominal strength is the external impulse per unit actor mass. Contact and
gravity also act during that tick.

The three copies of each trial fall with zero motor torque for two or four
120 Hz physics ticks (16.7 or 33.3 ms, including the kick tick). At takeover,
the evaluator checks that all three copies have matching positions and
velocities. Both driven copies enter position control with targets initialized
at the current joint angles, without a physics step or a state write. They
then receive neutral targets or the frozen policy's deterministic targets at
60 Hz. The passive copy stays in zero-torque mode. All copies run for six
seconds after takeover, including floor contacts that would end a standing
episode.

```powershell
New-Item -ItemType Directory -Force build/p4a | Out-Null
python -m physical_actors.refs.humanoid build/walking-reference
python -m physical_actors.eval.contact_drop --backend cpu --output build/p4a/drop-cpu.json
python -m physical_actors.eval.fall --checkpoint build/p1a/seed-0/model_149.pt --reference build/walking-reference/walking.npz --backend gpu --output build/p4a/paired-falls.json
```

The fall command calibrates contact loads on its selected backend at the
checkpoint's physics interval. It drops a 5 kg sphere from 0.10, 0.30 and
0.60 m and checks the summed vertical floor force over the first 50 ms of contact
against the measured change in vertical momentum plus the weight impulse.
CPU and CUDA passed at 120 Hz, with maximum relative balance error below
0.001%. This checks the force scale and sampling interval for the simulated
floor contacts. Per-link results integrate the magnitude of the sampled
floor force. A whole-phase integral includes sustained support, and a
first-contact integral covers only a complete 50 ms window within its phase.

Fall replay loads the Walking reset bank once per evaluation and keeps it in
memory through calibration and replay. It checks rig identity, joint order and
pose limits, and records the supplied reference path and the actual reset poses.

The report records initial and handoff states, first contacts by link and
phase, peak floor loads, root downward speed immediately before the first
non-foot contact, and whether root speed stayed below 0.1 m/s through the
final second. Contacts use a 1 N threshold on the resultant link-floor
force. A landing means at least one non-foot floor contact. The height
diagnostic uses the head link origin. The report excludes self contacts from
floor loads and lists invalid actions and simulator faults separately.
A nonfinite handoff is a simulator fault for that controller trial. The
other trials keep their outcomes, and the handoff comparison uses the
finite controllers for each start. The stored passive handoff state is
null if that state's positions or velocities are nonfinite.

The CUDA baseline ran 352 matched starts per controller across 22 screened
frames, four cardinal kick directions, two kick strengths (0.8 and 1.4 m/s),
and two passive durations. The three copies of each start matched exactly at
both handoff durations, and all 1,056 rollouts completed without simulator
faults or invalid actions. All non-foot contacts began after takeover in
this panel.

| Controller | Landings | Settled landings | Settled without non-foot contact | Head peak p90 | Chest peak p90 | Pelvis peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Passive | 352 | 344 | 0 | 6.86 kN | 8.62 kN | 16.79 kN |
| Neutral PD | 352 | 351 | 0 | 6.59 kN | 20.02 kN | 14.89 kN |
| Frozen P1a | 343 | 334 | 9 | 11.12 kN | 14.94 kN | 6.43 kN |

Load percentiles are over landings, with zero for links that never made
floor contact. Across the 343 cases where P1a and passive both landed, the
median paired peak changed by +1.06 kN at the head, +0.99 kN at the chest
and −3.33 kN at the pelvis. Head contact was among the first non-foot
contacts in 44 P1a trials, 39 neutral-PD trials and zero passive trials.
Ties within a physics tick count for each link. The nine P1a trials that
settled without a non-foot contact all had forward kicks.

These are simulated collider loads at a fixed timestep on the provisional
rig. The cardinal sweep is the development baseline.

## P4a protection pilot

The pilot starts with the frozen P1a actor and a fresh critic and optimizer.
Each reset samples a screened Walking frame, a horizontal kick and a
two- or four-tick passive duration. The kick acts on the first passive tick.
Passive ticks advance in the normal batched physics loop and receive no
policy control or reward. They provide the contact observations for the
first active action. Each actor has six seconds of control after takeover.
Floor contacts are allowed throughout, with a timeout at the horizon and
early termination for invalid actions or simulator faults.

The reward charges increases in the head peak above 7 kN, increases in
chest peak, integrated head load and downward root speed at the first
non-foot contact. It rewards head clearance when the chest is low and
quiet cycles after a landing or with upright foot support. It also
penalizes changes in the motor command. The actor observations match
P1a, with no clip frame, kick schedule, or passive timer input.

| Split | Walking frames | Kick offset from each cardinal direction | Kick strengths |
| --- | --- | ---: | --- |
| Train | 6, 8, 10, 12, 14, 17, 19, 21, 23, 25, 27, 29 | 0° | 0.8, 1.4 m/s |
| Validation | 7, 11, 18, 22, 26 | +22.5° | 0.9, 1.5 m/s |
| Test | 9, 13, 20, 24, 28 | −22.5° | 1.0, 1.6 m/s |

Validation and test each use 80 matched starts per controller. A protected
landing has its first non-foot contact after takeover, stays below 0.1 m/s
root speed throughout the final second, and meets three load limits.
The limits are 7 kN head peak, 9 kN chest peak and 70 N·s integrated head
load over a complete first-contact window of 50 ms. They come from rounded
90th percentiles of the passive development panel. A quiet upright recovery
with foot support and no non-foot contact is counted separately. In each
direction and strength cell, require 80% protected landings among the
actual landings and 80% protected landings or standing recoveries among all
starts. A cell needs at least one landing to demonstrate protection.

```powershell
python -m physical_actors.train.fall --warm-start build/p1a/seed-0/model_149.pt --reference build/walking-reference/walking.npz --output build/p4a/pilot-seed-43
python -m physical_actors.eval.fall --checkpoint build/p1a/seed-0/model_149.pt --reference build/walking-reference/walking.npz --pilot-split val --output build/p4a/pilot-val-parent.json
foreach ($iteration in 0, 50, 99) {
    python -m physical_actors.eval.fall --checkpoint "build/p4a/pilot-seed-43/model_$iteration.pt" --reference build/walking-reference/walking.npz --pilot-split val --output "build/p4a/pilot-val-$iteration.json"
}
```

For checkpoint selection, rank by validation cells passed, then total
protected landings plus standing recoveries, then earlier iteration. Replay
the selected checkpoint and frozen P1a on the test split and report passive
and neutral PD from the same starts. These splits use one clip and fixed
dynamics. Passing would establish performance on this panel.

The CUDA pilot used seed 43, 2,048 environments, 24 transitions per
environment per update and 100 PPO updates. The 4.92 million transitions
represent about 22.8 aggregate simulated actor-hours, including the passive
intervals. The fixed learning rate was 3e-5 and the initial action standard
deviation was a quarter of the saved P1a value.

| Validation checkpoint | Protected landings | Standing recoveries | Cells passed |
| --- | ---: | ---: | ---: |
| Frozen P1a | 51/80 | 5/80 | 4/8 |
| After one update (`model_0`) | 50/80 | 6/80 | 4/8 |
| `model_50` | 47/80 | 7/80 | 3/8 |
| `model_99` | 46/80 | 6/80 | 3/8 |

Mean training return rose from 4.11 when episodes first finished to 6.04 at
the end. The later checkpoints passed fewer validation cells. At
`model_99`, validation head peak p90 fell from 12.04 to 8.36 kN relative
to frozen P1a, while chest peak p90 rose from 10.16 to 13.90 kN.
The selection rule chose `model_0`. The pilot was launched before the
constructor was updated to return the falling pose observation on its
first passive transition. This only affects the initial passive
transition. Motor control begins after the passive ticks in both versions.

```powershell
python -m physical_actors.eval.fall --checkpoint build/p1a/seed-0/model_149.pt --reference build/walking-reference/walking.npz --pilot-split test --output build/p4a/pilot-test-parent.json
python -m physical_actors.eval.fall --checkpoint build/p4a/pilot-seed-43/model_0.pt --reference build/walking-reference/walking.npz --pilot-split test --output build/p4a/pilot-test-0.json
```

| Test controller | Protected landings | Standing recoveries | Cells passed | Head peak p90 | Chest peak p90 | Pelvis peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Passive | 58/80 | 0/80 | 4/8 | 7.01 kN | 9.16 kN | 16.93 kN |
| Neutral PD | 57/80 | 0/80 | 4/8 | 7.17 kN | 11.37 kN | 13.47 kN |
| Frozen P1a | 58/80 | 0/80 | 4/8 | 11.70 kN | 11.92 kN | 9.65 kN |
| Selected pilot | 58/80 | 0/80 | 5/8 | 12.61 kN | 10.17 kN | 11.71 kN |

Both reports had identical reset and handoff states for all 80 starts,
and zero invalid actions or simulator faults. The pilot gained one
protected landing in the weaker left cell, moving the cell from seven to
eight successes, and lost one in the stronger left cell. Its chest load
tail improved and its head and pelvis load tails worsened. Retain the
frozen controllers as baselines and keep the P4a protection gate open.

## P4a impact sequence and peak reward

Replay the final additive checkpoint and frozen P1a on the same validation
falls. The reports identify the first physics tick on which a non-foot
link reaches 1 kN of sampled floor load, with all simultaneous links
listed. They also record the chest link origin's world velocity just before
its first 1 kN tick, and the sum of sampled upper- and lower-arm loads
integrated up to that tick. The diagnostic cutoff leaves the landing and
settling criteria intact.

```powershell
python -m physical_actors.eval.fall --checkpoint build/p1a/seed-0/model_149.pt --reference build/walking-reference/walking.npz --pilot-split val --output build/p4a/impact-parent.json
python -m physical_actors.eval.fall --checkpoint build/p4a/pilot-seed-43/model_99.pt --reference build/walking-reference/walking.npz --pilot-split val --output build/p4a/impact-99.json
```

In 15 of 74 shared landings the trained actor lowered the head peak and
raised the chest peak by more than 1 kN each. Ten of those were forward
kicks. On 13 of the 14 where both controllers had a hard chest contact,
the trained actor's chest was descending faster before that tick. The
median over those same 14 starts rose from 1.80 to 3.60 m/s. Arm load before
the chest tick decreased in 7 of the 14 pairs. On frame 11 with the weaker
forward kick and four passive ticks, first hard contact moved from the
right upper arm to the pelvis. The first hard chest contact came at the
same time, 1.333 s after takeover, with downward chest speed rising from
1.00 to 4.25 m/s and the chest peak rising by 14.55 kN. The contact sequence
shows a change in how the body lands, with no consistent increase in early
arm loading across these pairs.

The matched pilot reruns the additive objective with the corrected initial
fall observation. Its comparison branch uses `--peak-reward worst_normalized`.
The new term charges -2 times the increase in the running maximum of
`head_peak / 7000` and `chest_peak / 9000` (forces in N). Each peak starts
at zero at takeover, and only increases in the worse ratio earn a penalty.
The branch therefore charges a dominant head peak even below 7 kN. The
integrated head load, downward speed, clearance, settling and action-rate
terms stay as in the original pilot. Both branches use the same parent,
reset pool, seed, optimizer settings and 4.92M-transition CUDA budget.

```powershell
foreach ($mode in 'additive', 'worst_normalized') {
    python -m physical_actors.train.fall --warm-start build/p1a/seed-0/model_149.pt --reference build/walking-reference/walking.npz --peak-reward $mode --output "build/p4a/reward-v2-$mode-seed-43"
    foreach ($iteration in 0, 50, 99) {
        python -m physical_actors.eval.fall --checkpoint "build/p4a/reward-v2-$mode-seed-43/model_$iteration.pt" --reference build/walking-reference/walking.npz --pilot-split val --output "build/p4a/reward-v2-$mode-val-$iteration.json"
    }
}
```

| Validation checkpoint | Protected landings | Standing recoveries | Cells passed | Worse normalized peak p90 | Head peak p90 | Chest peak p90 | Pelvis peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen P1a | 51/80 | 5/80 | 4/8 | 1.76 | 12.04 kN | 10.16 kN | 7.07 kN |
| Additive, `model_0` | 48/80 | 6/80 | 3/8 | 1.81 | 11.93 kN | 12.81 kN | 5.05 kN |
| Additive, `model_50` | 44/80 | 7/80 | 2/8 | 1.67 | 10.33 kN | 14.14 kN | 9.67 kN |
| Additive, `model_99` | 47/80 | 2/80 | 3/8 | 1.59 | 8.60 kN | 14.04 kN | 6.59 kN |
| Worst normalized, `model_0` | 48/80 | 6/80 | 3/8 | 1.83 | 11.65 kN | 12.76 kN | 5.09 kN |
| Worst normalized, `model_50` | 46/80 | 7/80 | 3/8 | 1.73 | 8.63 kN | 14.62 kN | 6.40 kN |
| Worst normalized, `model_99` | 47/80 | 6/80 | 3/8 | 1.48 | 8.36 kN | 13.28 kN | 9.47 kN |

Load percentiles are over landings. The worse normalized peak is calculated
per landing before taking its percentile. The final normalized checkpoint
improved that percentile relative to the final additive checkpoint, with
a higher pelvis load tail and the same protected landing count. All
checkpoints used identical reset and handoff states with zero faults or
invalid actions. The original validation ranking selected `model_0` from
both branches. Within each branch, mean training return rose from its first
completed episodes to the final update (4.08 to 5.87 additive, 3.94 to
5.95 worst normalized). The reward scales differ across branches.

```powershell
foreach ($mode in 'additive', 'worst_normalized') {
    python -m physical_actors.eval.fall --checkpoint "build/p4a/reward-v2-$mode-seed-43/model_0.pt" --reference build/walking-reference/walking.npz --pilot-split test --output "build/p4a/reward-v2-$mode-test.json"
}
```

| Controller on the fixed 80-start test panel | Protected landings | Cells passed | Head peak p90 | Chest peak p90 | Pelvis peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passive | 58/80 | 4/8 | 7.01 kN | 9.16 kN | 16.93 kN |
| Neutral PD | 57/80 | 4/8 | 7.17 kN | 11.37 kN | 13.47 kN |
| Frozen P1a | 58/80 | 4/8 | 11.70 kN | 11.92 kN | 9.65 kN |
| Additive, selected | 58/80 | 4/8 | 11.66 kN | 8.93 kN | 11.67 kN |
| Worst normalized, selected | 58/80 | 4/8 | 12.40 kN | 8.93 kN | 11.66 kN |

Both trained actors protected the same trials. Relative to frozen P1a
they gained one protected landing and lost one. Both trained actors and
P1a passed both backward and both right cells. Each protected 4/10 in
both forward cells and 7/10 in both left cells. All 80 trials per
controller landed, with zero simulator faults or invalid actions. The
test panel was reused from the original pilot. This single-seed
comparison provides no gate improvement, and the lower chest load tail
came with a higher pelvis load tail for both trained actors. Retain the
frozen baseline and keep the P4a protection gate open.

## P4a chest descent pilot

The additive reward gains one optional term, `--chest-descent`. At each
physics tick it uses the pre-tick world height and downward speed of the
chest link origin. The height multiplier ramps from zero at 0.55 m to
one at 0.30 m. The reward subtracts the squared downward speed in excess of
0.5 m/s, capped at 4 m/s before subtracting the threshold, multiplied by
the height multiplier and physics interval. It applies under policy
control through the first tick with a sampled chest load of at least
1 kN. The running chest peak disables it on subsequent ticks. The actor
observation layout and the protection gate are unchanged.

The CUDA pilot matches the additive branch's seed 43, warm start, reset
pool, PPO settings and 4,915,200-transition budget. Select from updates
0, 50 and 99 using validation cells passed, then protected landings plus
standing recoveries, then the earlier checkpoint. The confirmation panel
uses the original held-out test poses with a +35° offset from the cardinal
directions and kick speeds of 1.1 and 1.7 m/s. Its 80 starts cover both
passive intervals. Use it after selection and compare against selected
additive, frozen P1a, neutral PD and passive ragdoll.

```powershell
python -m physical_actors.train.fall --warm-start build/p1a/seed-0/model_149.pt --reference build/walking-reference/walking.npz --chest-descent --output build/p4a/chest-descent-seed-43
foreach ($iteration in 0, 50, 99) {
    python -m physical_actors.eval.fall --checkpoint "build/p4a/chest-descent-seed-43/model_$iteration.pt" --reference build/walking-reference/walking.npz --pilot-split val --output "build/p4a/chest-descent-val-$iteration.json"
}
```

| Chest descent validation checkpoint | Protected landings | Standing recoveries | Cells passed | Head peak p90 | Chest peak p90 | Pelvis peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| After one update (`model_0`) | 48/74 | 6/80 | 3/8 | 11.98 kN | 11.98 kN | 5.14 kN |
| `model_50` | 46/73 | 7/80 | 3/8 | 9.06 kN | 15.27 kN | 8.65 kN |
| `model_99` | 46/75 | 5/80 | 3/8 | 8.08 kN | 13.97 kN | 8.87 kN |

Validation selected `model_0` again. The training return rose from
3.47 as episodes first completed to 5.30 at the end. At update 99 the
chest peak tail on forward landings shared with the matched additive
checkpoint fell from 15.09 to 14.26 kN, while the pelvis tail rose from
7.43 to 10.82 kN. There were 15 forward trials with a hard chest hit
under both controllers. The median paired change in pre-impact downward
chest speed was −0.11 m/s, and the median speeds on those trials
were 2.70 and 3.87 m/s, respectively. Neither forward cell passed at any
of the three validation checkpoints.

```powershell
$checkpoints = @{
    parent = 'build/p1a/seed-0/model_149.pt'
    additive = 'build/p4a/reward-v2-additive-seed-43/model_0.pt'
    descent = 'build/p4a/chest-descent-seed-43/model_0.pt'
}
foreach ($name in $checkpoints.Keys) {
    python -m physical_actors.eval.fall --checkpoint $checkpoints[$name] --reference build/walking-reference/walking.npz --pilot-split confirm --output "build/p4a/chest-confirm-$name.json"
}
```

| Controller on the 80-start confirmation panel | Protected landings | Cells passed | Head peak p90 | Chest peak p90 | Pelvis peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passive | 66/80 | 6/8 | 7.07 kN | 6.51 kN | 19.84 kN |
| Neutral PD | 70/80 | 6/8 | 5.14 kN | 8.19 kN | 12.64 kN |
| Frozen P1a | 52/80 | 3/8 | 11.38 kN | 15.48 kN | 10.20 kN |
| Selected additive | 50/80 | 3/8 | 12.35 kN | 13.71 kN | 10.05 kN |
| Selected chest descent | 49/80 | 3/8 | 12.36 kN | 13.72 kN | 9.91 kN |

Reset and handoff states matched across reports. All trials landed, with
zero invalid actions or simulator faults. Both trained policies protected
the same 11 forward falls out of 20, and neutral PD protected all 20.
The median paired change in downward
chest speed just before hard contact on those 20 starts was +0.0002 m/s.
The descent branch gained no protections and lost one relative to
additive, on a weaker rightward kick. The passive and neutral PD
controllers protected more landings under the head and chest criteria
while taking higher pelvis loads. This single-seed pilot used new kicks
on the same test poses and supplies no evidence for adopting the reward
or closing the P4a gate.

## Live task viewer

Open the native Genesis viewer with the humanoid and floor collision shapes.
Run each command from the repository root.

```powershell
python -m physical_actors.view.scene --scenario nominal
python -m physical_actors.view.scene --scenario kick --checkpoint build/p1a/seed-0/model_149.pt --seed 1000000
python -m physical_actors.view.scene --report build/p1b/nominal-reset-pilot/mixed/val-kick.json --seed 1000000
python -m physical_actors.view.scene --task push --scenario off-balance --direction back --strength 0.3 --checkpoint build/p1a/seed-0/model_149.pt
python -m physical_actors.view.scene --task locomotion --checkpoint build/p2/warm-seed-0/model_149.pt
python -m physical_actors.view.scene --task locomotion --checkpoint build/p1a/seed-0/model_149.pt
python -m physical_actors.view.scene --task step-stop --checkpoint build/p2-step/imitation-ppo/model_100.pt
python -m physical_actors.view.scene --task fall --reference build/walking-reference/walking.npz --pilot-split leg-gain-confirm --checkpoint build/p4a/neutral-residual-seed-43/model_99.pt
python -m physical_actors.view.scene --report build/p4a/leg-gain-confirm.json --controller soft-legs
python -m physical_actors.view.scene --report build/amp-action-priority-44/action-test.json --index 0
python -m physical_actors.view.scene --task get-up --scenario supine --bank build/p4b-settled-final
python -m physical_actors.view.scene --task get-up --bank build/p4b-settled-final --clip-resets build/p4b-crouch-probe/wider-bank/resets.npz --index 100 --checkpoint build/p4b-crouch-probe/imitation-extended-v1/neutral/model.pt
```

The window starts paused. Use **Space** to play or pause, **.** to advance one
step, **R** to restart the current trial, and **N** for the next seed or bank
case. In fall playback, a step is one physics sample so the passive interval
and motor handoff can be inspected separately. Other tasks advance by one
control interval. Drag to orbit and scroll to zoom. The title shows simulated
time and the outcome. Standing kick replay shows the disturbance with an arrow.
After termination the scene holds the final pose. Use `--backend gpu` for GPU
physics.

| Task | Scenario options |
| --- | --- |
| Standing | Nominal, varied, clean varied, kick, varied kick, and recorded checkpoint settings. Use `--scenario training` to include the saved push schedule and episode duration when replaying a training checkpoint. |
| Push | Quiet or off-balance starts. Set `--direction`, `--strength` and `--push-time`. Use `--direction none` for a push-free trial. |
| Locomotion | Forward or zero command. Use `--speed` to change the forward target. Standing checkpoints replay as the no-command baseline on the same starts. |
| Step-and-stop | Cue or zero cue. Use `--steps 2` for a two-step cue, or select a two-step checkpoint. `--start-stage` enables varied starts and `--pose-only` clears the initial root velocity. |
| Fall | Select a Walking panel or set `--frame`, `--direction`, `--strength` and `--passive-steps`. Compare `policy`, `passive`, `neutral-pd`, `soft-legs` and `lateral-soft-legs`. |
| Handoff | Open a paired moving-handoff report and select a case with `--index`. Action prefixes are regenerated before playback starts. Use `--checkpoint` to select a different local policy. |
| Get-up | Settled prone, supine or lateral poses, the upright sanity control, or screened clip resets. Compare `policy`, `passive` and `neutral-pd`. |

Launching from a report starts a new single-environment rollout on CPU by
default. Standing reports select by `--seed` and replay observation noise from
the original split seed and slot. Fall and get-up reports select by zero-based
`--index`; handoff reports also select by `--index` and default to their primary policy. Fall playback uses the report's embedded poses and kicks. Pass
`--reference` to check the reset poses against a Walking archive. For a soft-leg
controller, specify `--leg-gain` if the report has no unique scale for that
controller. The window shows the selected scale. Get-up playback verifies the
bank against the report's manifest hash. Use `--bank` to point to a relocated
copy. The rollout outcome can differ from the saved batch. To relocate a
trained policy, pass `--checkpoint` with its adjacent `contract.json` available.
## P4a neutral-PD residual pilot

The policy starts with a zero mean correction at handoff. It retains the
standing actor's observation normalizer, hidden layers and scaled exploration
standard deviation. Each clipped action adjusts its neutral joint target by
at most 0.15 rad, with the same joint-limit margin as standing. The fall
checkpoint records the residual radius and replay reads it from the contract.
The actor uses the existing proprioceptive observations and receives no kick
direction or timing input.

The single-seed CUDA pilot uses the original additive reward and the same
budget as the previous P4a runs. Pelvis load is an evaluation metric. On the
paired validation panel, compare the pre-update checkpoint with neutral PD
and check that their outcomes and measurements agree. For learned checkpoints
with no invalid actions or simulator faults, rank first by how many forward
cells retain the neutral-PD count of protected landings or standing recoveries,
then by rightward cells passed, rightward successes, all cells passed and
lower pelvis peak p90 among shared landings. Evaluate the selected checkpoint
on the test pose bank with a fresh 33° heading offset and 1.15 and 1.65 m/s
kicks. Both rightward cells must meet the 80% gate and both forward cells must
retain their success counts to justify broadening training.

```powershell
python -m physical_actors.train.fall --warm-start build/p1a/seed-0/model_149.pt --reference build/walking-reference/walking.npz --output build/p4a/neutral-residual-seed-43 --neutral-residual-rad 0.15
python -m physical_actors.eval.fall --checkpoint build/p4a/neutral-residual-seed-43/model_initial.pt --reference build/walking-reference/walking.npz --pilot-split val --output build/p4a/neutral-residual-val-initial.json
foreach ($iteration in 0, 50, 99) {
    python -m physical_actors.eval.fall --checkpoint "build/p4a/neutral-residual-seed-43/model_$iteration.pt" --reference build/walking-reference/walking.npz --pilot-split val --output "build/p4a/neutral-residual-val-$iteration.json"
}
python -m physical_actors.eval.fall --checkpoint build/p4a/neutral-residual-seed-43/model_99.pt --reference build/walking-reference/walking.npz --pilot-split residual-confirm --output build/p4a/neutral-residual-confirm-99.json
```

The pre-update actor and neutral PD had identical validation outcomes and
head, chest and pelvis measurements across 80 starts. The only report
differences were in foot loads, at most 0.00049 N on peaks and 0.000062 N·s
on integrals. The CPU integration test also matched per-tick loads and
velocities exactly.

Training completed 100 PPO updates with 2,048 actors and 24 control steps per
update, totaling 4,915,200 steps (22.8 aggregate simulated actor-hours).
Mean episode return was 5.08 when the first episodes finished and 5.02 at
the end. There were no logged simulator faults or invalid actions.

| Validation controller | Protected / 80 | Cells passed / 8 | Forward weak / strong | Right weak / strong | Chest peak p90 | Pelvis peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Neutral PD | 50 | 2 | 9 / 7 | 6 / 3 | 19.79 kN | 14.61 kN |
| Residual update 0 | 48 | 2 | 9 / 6 | 6 / 3 | 19.88 kN | 14.86 kN |
| Residual update 50 | 47 | 1 | 9 / 6 | 5 / 6 | 17.24 kN | 14.66 kN |
| Residual update 99 | 50 | 2 | 9 / 7 | 4 / 6 | 17.50 kN | 14.61 kN |

Each cell has ten starts. All actors landed, with no simulator faults or
invalid actions. The ranking selected update 99, the only trained checkpoint
to retain the neutral-PD protection count in both forward cells. It doubled
the stronger rightward cell's count while losing two weaker rightward
protections. Both rightward cells fell short of eight protected landings.
The checkpoint suffix is the zero-based PPO update index.

On confirmation, all 80 starts per controller landed without faults or invalid
actions. The residual retained all 20 forward protections and raised the
stronger rightward cell from 7/10 to 8/10. The weaker rightward cell stayed at
6/10, below the stage target. Across the whole panel it gained three protected
landings and lost four relative to neutral PD.

| Confirmation controller | Protected / 80 | Cells passed / 8 | Forward weak / strong | Right weak / strong | Head peak p90 | Chest peak p90 | Pelvis peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Passive | 68 | 5 | 10 / 10 | 10 / 10 | 6.71 kN | 8.04 kN | 18.92 kN |
| Neutral PD | 68 | 6 | 10 / 10 | 6 / 7 | 5.39 kN | 9.62 kN | 13.78 kN |
| Residual update 99 | 67 | 6 | 10 / 10 | 6 / 8 | 5.85 kN | 9.73 kN | 10.26 kN |

Across the 80 shared landings the pelvis peak p90 dropped by 26% on
confirmation, with a median paired drop of 0.25 kN. The validation pelvis
p90 was essentially unchanged. The confirmation varied headings and
strengths on the existing held-out poses and used one trained seed. Keep
neutral PD and the residual checkpoint as paired baselines for P4a.

## P4a rightward landing diagnosis

Reanalyzed the saved update-99 validation and confirmation reports from the
neutral-PD residual pilot. Both reports contain 80 exactly paired handoff states
with no invalid actions or simulator faults. The analysis checked each
protection criterion independently and reproduced the saved protection flag on
every rightward replay. Planar kick strengths differ between the panels.

| Rightward cell | Passive protected / 10 | Neutral PD protected / 10 | Residual protected / 10 | Shared active misses |
| --- | ---: | ---: | ---: | ---: |
| Validation 0.90 m/s | 8 | 6 | 4 | 4 |
| Validation 1.50 m/s | 10 | 3 | 6 | 4 |
| Confirmation 1.15 m/s | 10 | 6 | 6 | 4 |
| Confirmation 1.65 m/s | 10 | 7 | 8 | 2 |

On weaker confirmation kicks, neutral PD exceeded the 9 kN chest limit in all
four misses and also exceeded the 7 kN head limit in two. The residual exceeded
the chest limit in three and the head limit in the remaining one. All four
starts settled under every controller, cleared the head first-window limit and
had no non-foot contact in the passive interval. In validation, both active
controllers exceeded the chest limit in all four shared weaker misses. The
residual exceeded it on two additional starts that neutral PD protected.

| Shared weaker misses | Measurement | Passive | Neutral PD | Residual |
| --- | --- | ---: | ---: | ---: |
| Validation (4 starts) | Chest descent speed before first hard chest contact, median | 1.11 m/s | 4.30 m/s | 4.30 m/s |
| | Arm floor load accumulated before that contact, median | 62.45 N·s | 0.00 N·s | 0.00 N·s |
| Confirmation (4 starts) | Chest descent speed before first hard chest contact, median | 1.58 m/s | 4.34 m/s | 4.17 m/s |
| | Arm floor load accumulated before that contact, median | 98.21 N·s | 1.97 N·s | 21.98 N·s |

Hard contact here means a sampled floor load of at least 1 kN. The arm
measurement sums per-arm load magnitudes over time and excludes the first
hard chest contact tick. It is not a net impulse. On the four shared weaker
misses in each panel, the first hard non-foot contact under passive ragdoll
was a thigh or shin on all eight starts, 0.33–0.45 s after handoff. Under
either active controller it was the pelvis, chest, arm or some combination
of these, 0.92–1.07 s after handoff.

Arm-first contact alone was insufficient. On confirmation frame 24 with two
passive ticks, the residual's right forearm crossed 1 kN three physics ticks
before the chest and the chest was descending more slowly than under neutral
PD (3.07 vs 4.27 m/s). Its chest peak still rose from 10.90 to 16.47 kN.
The saved measurements establish a difference in landing sequence and speed.
They cannot attribute it to a particular motor or gain.

Screen lower leg motor gains from handoff as a neutral-PD ablation. Keep
arm and trunk gains fixed, preserve the paired start states, and track whether
earlier lower-body contact reduces chest descent and peak loads without raising
head loads or losing forward protections. Use the existing validation set to
choose whether to pursue a controller that softens the legs based on observed
body state. Confirm on fresh kicks with no kick metadata supplied to the
controller. This diagnosis used existing replays and made no controller changes.

## P4a leg motor gain screen

The fall evaluator can add paired neutral-PD controllers that scale both the
position and velocity gains for the 12 hip, knee and ankle hinges after passive
handoff. Neutral targets, upper-body gains, torque caps and the free-root rig
are shared with neutral PD. Zero gain disables active control in the legs.
All controller modes use the same screened poses, kicks and passive durations.
The evaluation reports the affected joints and gain settings.

```powershell
python -m physical_actors.eval.fall --checkpoint build/p4a/neutral-residual-seed-43/model_99.pt --reference build/walking-reference/walking.npz --pilot-split val --leg-gain-scales 0 0.25 0.5 0.75 --output build/p4a/leg-gain-val.json
```

The CUDA validation sweep ran 560 rollouts across 80 paired starts, with no
simulator faults or invalid actions. Handoff position and velocity matched
exactly across controllers. The three existing controllers reproduced their
saved validation outcomes, with load differences limited to sub-millinewton
rounding at the feet. Every trial landed.

| Validation controller | Protected / 80 | Cells passed / 8 | Forward weak / strong | Right weak / strong | Right head / chest peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passive | 70 | 7 | 10 / 10 | 8 / 10 | 4.52 / 5.32 kN |
| Neutral PD | 50 | 2 | 9 / 7 | 6 / 3 | 7.57 / 20.84 kN |
| Learned residual | 50 | 2 | 9 / 7 | 4 / 6 | 6.97 / 15.14 kN |
| Zero leg gains | 66 | 5 | 9 / 10 | 6 / 9 | 9.99 / 3.74 kN |
| Quarter leg gains | 67 | 6 | 8 / 8 | 10 / 10 | 1.95 / 4.68 kN |
| Half leg gains | 75 | 7 | 9 / 7 | 10 / 10 | 2.83 / 3.76 kN |
| Three-quarter leg gains | 73 | 8 | 10 / 9 | 9 / 8 | 4.92 / 9.12 kN |

Half gains rescued 11 rightward starts and lost none against neutral PD.
Forward protection counts were unchanged, with three gains and three losses
on paired starts. Three-quarter gains preserved each forward protection and
added three. Quarter gains lost one net protection in the weaker forward cell.

The rightward improvement at half gains came with a different contact
sequence from passive ragdoll. Thigh or shin did not participate in first hard
contact for either half gains or neutral PD. With half gains, the first hard
non-foot contact occurred earlier (median 0.83 versus 0.92 s after handoff),
hard chest contact came later (1.45 versus 1.00 s), and the median chest
descent speed before that contact dropped from 4.21 to 0.67 m/s. Median
integrated arm floor load before hard chest contact rose from 11 to 491 N·s.
Zero gains on the legs produced leg-first hard contact on all 20 rightward
starts and raised rightward head peak p90. Earlier leg-first impact alone
did not predict protection.

For confirmation, compare both fixed scales that met the rightward and
forward count criteria with a state-triggered half-gain variant. This variant
selects half gains at handoff if the magnitude of pelvis-local lateral
velocity is at least 0.5 m/s and at least 1.2 times the magnitude of local
fore-aft velocity. Otherwise it selects full gains. The chosen value holds
for the rest of the replay and is recorded per case. The rule uses measured
root motion and receives no kick metadata. The confirmation panel uses the
existing held-out pose bank with a fresh −18° heading offset, 1.05 and
1.55 m/s kicks, and both passive durations.

```powershell
python -m physical_actors.eval.fall --checkpoint build/p4a/neutral-residual-seed-43/model_99.pt --reference build/walking-reference/walking.npz --pilot-split leg-gain-confirm --leg-gain-scales 0.5 --lateral-leg-gain 0.5 --output build/p4a/leg-gain-confirm.json
python -m physical_actors.eval.fall --checkpoint build/p4a/neutral-residual-seed-43/model_99.pt --reference build/walking-reference/walking.npz --pilot-split leg-gain-confirm --leg-gain-scales 0.75 --output build/p4a/leg-gain-confirm-075.json
```

Confirmation used CUDA and evaluated all six controllers over the same 80
starts. The two reports had identical handoff states and baseline outcomes.
Every controller landed on all 80 starts, with no simulator faults or
invalid actions. The state trigger selected half gains on all 40 lateral
starts and full gains on all 40 forward and backward starts. It reproduced
the selected fixed controller's protection outcome and head, chest and pelvis
peak loads on every case.

| Confirmation controller | Protected / 80 | Cells passed / 8 | Forward weak / strong | Right weak / strong | Overall head / chest / pelvis peak p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passive | 64 | 6 | 6 / 8 | 10 / 8 | 7.55 / 8.64 / 16.98 kN |
| Neutral PD | 53 | 4 | 8 / 8 | 7 / 4 | 7.37 / 13.22 / 15.40 kN |
| Learned residual | 54 | 3 | 8 / 7 | 6 / 5 | 6.96 / 13.21 / 10.86 kN |
| Half leg gains | 76 | 8 | 9 / 9 | 10 / 10 | 3.02 / 7.18 / 9.08 kN |
| Lateral trigger | 75 | 8 | 8 / 8 | 10 / 10 | 4.15 / 6.95 / 10.06 kN |
| Three-quarter leg gains | 73 | 8 | 10 / 8 | 10 / 8 | 4.87 / 8.04 / 14.53 kN |

Fixed half gains and the lateral trigger rescued all nine rightward misses
from full neutral PD. Rightward chest peak p90 dropped from 20.98 to 3.83 kN
under both. The fixed half-gain variant gained four forward protections and
lost two relative to neutral PD. The lateral trigger preserved each forward
outcome, as did fixed three-quarter gains, which added two forward
protections. Fixed three-quarter gains cleared all eight cells on both
panels, while fixed half gains had the highest total protection on
confirmation and lower head and pelvis load tails overall.

These are replay controllers with fixed neutral targets. The pilot gate
was met for the screened Walking pose family and tested kicks. It did not
test later onset of lateral motion after handoff, other clips, lean starts,
or get-up from the settled states. No PPO training was used in this gain
screen. The settled states from these rollouts provide candidates for a
separately screened P4b reset buffer.

### P4b settled-state reset bank

Generate the Walking reference first if it does not exist. Use the writable
Genesis cache settings above and give the bank generator a new output directory.

```powershell
python -m physical_actors.refs.humanoid build/walking-reference
python -m physical_actors.refs.fallen build/walking-reference/walking.npz build/p4b-settled-seed-0 --batch 2048
```

By default the bank contains 2,800 starts per posture in training and 300 per
posture in each held-out split. For a smaller integration run, set
`--per-posture` and use a smaller even batch. The manifest records the requested
and resolved backends, tool versions, seed, rig and reference hashes, split
counts, and file hashes.

Each split starts with paired Walking falls using passive motors and the fixed
three-quarter leg-gain controller. The controller runs for the P4a horizon,
then releases the motors and settles for another four seconds. The three
splits draw Walking poses from disjoint frame sets. Random relaxed-motor drops
with independent seeded streams fill the remaining quotas. The initial drops
vary joint angles, yaw, tilt and release height, and sample toward postures
whose quotas are still open. Initial self-contact penetration above 5 mm
rejects the drop before simulation.

The chest and pelvis must agree on prone, supine or lateral orientation, and
the actor must have non-foot floor support. Every link must stay below 0.08 m/s
and 0.35 rad/s throughout the last half second, with hinge speeds below
0.35 rad/s. An analytic check uses the rig's box, capsule and sphere geometry
against the floor. Candidate poses within the solver contact tolerance are
lifted just clear of the floor after any small joint-limit corrections. Each
saved row then passes a separate half-second replay from zero velocity with
relaxed motors. The replay checks pose and zero-velocity reproduction, limits
floor and self-contact depth to 5 mm, and rejects more than 2 cm of link drift,
0.25 m/s of link speed, or 1 rad/s of link or hinge speed. A duplicate check
bins pelvis-local gravity and joint angles across all splits.

`physical_actors.refs.fallen.load_bank(directory, split, contract)` checks the
split checksum and actor identity and returns the reset positions and integer
posture codes in prone, supine, lateral order. Positions are metres, followed
by the WXYZ root quaternion and ordered hinge angles in radians. All starts
use zero generalized velocity. Each archive also retains the source pose,
kick, Walking frame (`-1` for a drop), passive ticks, gain and reset diagnostics.

The seed-0 run at `build/p4b-settled-final` completed on CUDA with Genesis
World 1.5.0. All 10,200 saved states passed the reset replay and had distinct
quantized state keys. The deepest floor contact during replay was 2.73 mm and
the largest link drift was 19.98 mm. A separate CPU replay checked 12 starts
per posture in each held-out split with sample seed 907. All 72 passed.

| Split | Saved per posture | Walking falls | Relaxed drops |
| --- | ---: | ---: | ---: |
| Training | 2,800 | 212 | 8,188 |
| Validation | 300 | 73 | 827 |
| Test | 300 | 79 | 821 |

Keep the source labels for get-up evaluation. Relaxed drops dominate the bank,
so report recovery on Walking falls as well as by posture.

### P4b get-up pilot

The get-up task samples the training split and starts each selected slot at rest.
Motors control the free-root actor from that state. Body contacts are allowed
while rising. The reward uses changes in normalized torso height, horizontal
distance from the centre of mass to the midpoint of the feet, standing terms
that gain weight as the actor rises, and a per-step time penalty.

Success requires one continuous second sampled at 60 Hz with torso tilt below
5 degrees, pelvis speed below 0.1 m/s, pelvis height within 0.10 m of nominal,
both feet loaded at each physics tick, and no non-foot floor contact above the
contact threshold. The bonus is paid once, and success and timeout are recorded
separately. Replay runs the policy and baselines on identical bank rows and
includes a nominal upright neutral-PD check.

```powershell
New-Item -ItemType Directory -Force build/p4b-get-up-pilot | Out-Null
python -m physical_actors.eval.get_up --bank build/p4b-settled-final --output build/p4b-get-up-pilot/baselines-val.json
python -m physical_actors.train.get_up --bank build/p4b-settled-final --output build/p4b-get-up-pilot/seed-43 --seed 43 --envs 256 --iterations 60
# Compare saved checkpoints using --split val and --checkpoint, then replay
# the selected checkpoint with --split test --per-posture 300.
```

By default the evaluator samples 24 starts per posture and includes Walking
falls where available. Use `--per-posture 300` for the full held-out split.

On CUDA, with sample seed 907, passive and neutral PD both timed out on all
72 paired validation starts, with mean returns of -7.31 and -7.24. Neutral PD
held standing on all 72 replicas of the nominal upright start and earned a
mean return of +10.19. There were no simulator faults or invalid actions.

The seed-43 PPO pilot trained from scratch for 60 updates with 256 CUDA
environments and 24 control transitions per update (368,640 total).
It used directional joint action scaling and the existing adaptive PPO schedule.
The learning rate dropped to 1e-5 during the first update. All three saved
checkpoints produced zero holds on the paired validation panel. The first
saved checkpoint, `model_0.pt`, had the highest validation mean return
(-7.2455 versus -7.2472 and -7.2521) and was selected for diagnostic test replay.

On the full CUDA test split, all three controllers timed out on every
start without simulator faults or invalid actions. The selected policy
completed 0/300 prone, 0/300 supine, and 0/300 lateral get-ups. By source,
it completed 0/79 Walking-derived falls and 0/821 relaxed drops. The
largest normalized torso-height progress across the policy trials was
0.217. The upright control passed on all 900 nominal replicas.
Reports are in `build/p4b-get-up-pilot`, including `selected-test.json`.

### P4b animation reset curriculum

`Standing Up.fbx` supplies reset poses for training. Export the Mixamo clip
with Blender, fit its body orientations to the humanoid hinges, and align each
fitted pose to the floor by its lowest collider. The screen requires a maximum
30-degree body orientation error, at most 0.20 m of vertical alignment, and no
detected collider pairs at reset. Each accepted pose starts at rest. Choose a
new destination for each screen to preserve earlier reset archives and reports.

```powershell
New-Item -ItemType Directory -Force build/p4b-get-up-clips | Out-Null
blender --background --factory-startup --python-exit-code 1 --python tools/export_mixamo_motion.py -- "scenes/resources/Standing Up.fbx" build/p4b-get-up-clips/standing-up-source.json
python -m physical_actors.refs.get_up build/p4b-get-up-clips/standing-up-source.json build/p4b-get-up-clips/screen
python -m physical_actors.train.get_up --bank build/p4b-settled-final --clip-resets build/p4b-get-up-clips/screen/resets.npz --output build/p4b-get-up-clips/seed-43 --seed 43 --envs 256 --steps 32 --iterations 120
```

In the CUDA screen, 100 of 183 poses passed. The first third of training
samples the 76 poses starting at or above 97.5% of nominal pelvis height.
The second third adds ten more poses down to 90%. The final third samples all
100 accepted poses for 75% of episode resets and settled fallen training
states for the remaining 25%. The budget must allow at least one full episode
per phase so each slot resets into every phase before training ends. With the
default 12 s episodes, that requires 2,160 control steps per slot across all
updates. The 14 low seated poses and 86 near-upright poses
leave a gap through the middle of the rise. The screen measures static pose
compatibility. `screen.json` also records hinges beyond the policy's target
range, which are reachable as initial states under the mechanical limits.
New get-up policies also observe ground-contact flags in the checkpoint's
ordered link list. The evaluator supports version 1 get-up checkpoints with
their original foot-only inputs. Use the original settled validation and test
splits for evaluation.

The seed-43 CUDA pilot used version 1 observations and completed 983,040
control transitions over 120 updates.
All 1,280 completed training episodes timed out. The final checkpoint and
neutral PD both failed all 100 clip starts. The longest eligible hold was
0.30 s for the policy and 0.18 s for neutral PD. Every accepted pose had at
least two hinges outside the policy target range, including the right elbow.
On the 72 settled validation starts, the final policy, passive and neutral PD
all timed out, while the nominal upright check passed 72/72. Training and
replay recorded no invalid actions or simulator faults. The validation gate
was missed, so the pilot stopped before test replay. See `clip-119.json` and
`val-119.json` in the run directory above.

#### Second standing-up clip screen

The same CPU screen accepted 17 of 51 poses from `Standing Up 2.fbx`,
compared with 100 of 183 from `Standing Up.fbx`.

| Aligned pelvis height (% of nominal) | `Standing Up.fbx` accepted | `Standing Up 2.fbx` accepted |
| --- | ---: | ---: |
| Below 60% | 14 | 4 |
| 60% to below 90% | 0 | 0 |
| 90% to below 97.5% | 10 | 13 |
| At least 97.5% | 76 | 0 |

The combined screen still leaves a gap from 59.6% to 90.8% of nominal
pelvis height. The second clip has 17 candidates between 60% and 90%.
All 17 exceed the 30-degree world orientation error limit on the left foot,
while both ankle fits relative to the source shins are within 30 degrees on
all 17. This points to error accumulated earlier in the leg chain. Three of
the 17 also collide after floor alignment. Refitting the ankles against the
retargeted shins with the same mechanical limits passed the same 17 frame
IDs. Floor alignment moved two previously accepted frames down to 89.0% and
89.7% of nominal height, with 16 and 15 hinges outside the policy target
range. The gap below 89% remained.

Each accepted second-clip pose has 11 to 20 hinges outside the policy target
range. Both knees and both elbows are outside on every accepted pose. The
right knee was fitted at −134.6° to −30.5°, against a target range of −22.9°
to 2.6°. Clipping the fitted joint angles to the current targets changes at
least one body orientation by a median 68.7° per accepted pose. These are
static measurements. The original curriculum was retained and no PPO run
was started. The CPU screen, ankle refit screen and joint diagnostics are
under `build/p4b-get-up-clip-2`.

```powershell
New-Item -ItemType Directory -Force build/p4b-get-up-clip-2 | Out-Null
blender --background --factory-startup --python-exit-code 1 --python tools/export_mixamo_motion.py -- "scenes/resources/Standing Up 2.fbx" build/p4b-get-up-clip-2/standing-up-2-source.json
python -m physical_actors.refs.get_up build/p4b-get-up-clip-2/standing-up-2-source.json build/p4b-get-up-clip-2/screen --backend cpu
```

#### P4b motor-only crouch probe

The CUDA probe ran 324 matched pairs from the nominal upright pose with a
free pelvis. Each pair used the same smooth crouch and rise commands with
ankle and hip balance feedback. The wider variant extended only the four
hip and knee pitch targets to the rig limits minus the existing 0.02 rad
margin. The mechanical limits, PD gains, torque caps, and 60 Hz control
rate were identical. Success required the get-up task's one-second standing
gate after the rise began. Earlier feedback settings lost balance at zero
depth, so the final sweep included fore-aft support feedback and repeated
the upright controls.

| Target range | Standing holds | Lowest pelvis at start of a successful rise | Minimum pelvis before that rise |
| --- | ---: | ---: | ---: |
| Current | 31/324 | 96.9% of nominal | 96.9% |
| Wider hip and knee pitch | 28/324 | 86.8% of nominal | 86.0% |

The deepest successful crouches kept both feet loaded after the initial
drop to the floor, had no non-foot ground contact during descent, and had
no hip, knee, or ankle motor samples at 95% of the torque cap. At the turn,
the deepest wider-target crouch had 62.7 degrees of actual right knee
flexion and under 0.5 mm/s of horizontal foot speed. The widening increased
the demonstrated depth on this command grid. The counts measure scripted
recovery from an upright start.

The three successful middle-height crouches were aligned to 2 mm above the
floor and replayed from zero velocity. All three passed the collision screen
and held standing with the wider targets. All three fell with the current
targets. In the deepest paired replay, the current targets broke two-foot
support during the initial extension and the center of mass moved forward
of the feet before the fall. The wider targets recovered with a gradual
extension. The measured result applies to this controller and these poses.

`build/p4b-crouch-probe/wider-bank/resets.npz` contains the first clip's
100 poses plus the three verified crouches at 87.1% to 87.7% of nominal
pelvis height. The loader verified all 103 poses against the rig and hinge
order. The bank retains the initial pools of 76 and 86 poses and adds the
crouches to the final pool. Its gap runs from 32.9% to 87.1% of nominal
pelvis height. Counting the separate second-clip screen raises the lower
edge to 59.6%. The new rows were verified for the wider targets. The
default get-up trainer still uses the current targets. No PPO was run.
The sweep and stationary replay reports are under `build/p4b-crouch-probe`.

#### P4b wider get-up targets

Pass `--wide-leg-targets` to `physical_actors.train.get_up` to extend
`thigh_l_x`, `thigh_r_x`, `shin_l_x`, and `shin_r_x` to the mechanical
hinge limits minus the configured action margin. The checkpoint contract
records the option and the exact per-joint directional scales in radians.
`physical_actors.eval.get_up` recreates that mapping from the checkpoint.
Use the option when training with the wider-target crouch bank above.

The scripted rise was replayed on CUDA from the three screened crouches
at their original heading. Each crouch had one unperturbed start and
24 starts per perturbation group from seed 907. Pose perturbations
independently sampled up to 2 degrees of pelvis pitch and roll and up to
2 degrees at each hip and knee pitch hinge. The moving starts also
sampled up to 0.06 m/s along each horizontal root axis. The probe aligned
each pose 2 mm above the floor, verified clearance, and clipped 15 of the
deepest crouch's starts to the mechanical hip limit. After reset, only
motor commands drove the actor. Each trial had 3.5 seconds to achieve
the get-up task's one-second standing hold.

| Bank frame | Pelvis height | From rest | Pose perturbations | Pose and velocity perturbations |
| --- | ---: | ---: | ---: | ---: |
| 184 | 87.1% | 1/1 | 9/24 | 8/24 |
| 185 | 87.4% | 1/1 | 17/24 | 15/24 |
| 186 | 87.7% | 1/1 | 24/24 | 24/24 |

Two crouches missed the imitation gate of 18 holds per 24 trials in each
perturbation group. No imitation model was fitted. The fixed-heading
probe used three closely related crouches and had zero simulator faults
or invalid actions. A separate 16-transition CPU smoke run verified
that evaluation can reload a wider-target PPO checkpoint. The perturbation
report is `build/p4b-crouch-probe/perturbed-pilot-v2/report.json`.

#### P4b crouch feedback gain comparison

The CUDA probe replayed each of the three crouches at fore-aft feedback
gains 0.5, 2.0 and 4.0 with identical starts from screening seed 908.
The motor command sequence, reset clearance, perturbation ranges and
3.5-second trial limit were the same as in the wider-target probe.
On each seed, 15 of the 49 starts for frame 184 hit a mechanical hip
limit when applying the perturbation.

| Trials | Gain | Bank frame | Unperturbed | Pose | Pose and velocity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Screening | 0.5 | 184 | 1/1 | 9/24 | 8/24 |
| Screening | 0.5 | 185 | 0/1 | 6/24 | 6/24 |
| Screening | 0.5 | 186 | 0/1 | 6/24 | 3/24 |
| Screening | 2.0 | 184 | 1/1 | 21/24 | 15/24 |
| Screening | 2.0 | 185 | 1/1 | 21/24 | 20/24 |
| Screening | 2.0 | 186 | 1/1 | 14/24 | 10/24 |
| Screening | 4.0 | 184 | 1/1 | 23/24 | 20/24 |
| Screening | 4.0 | 185 | 1/1 | 24/24 | 24/24 |
| Screening | 4.0 | 186 | 1/1 | 24/24 | 24/24 |
| Confirmation | 4.0 | 184 | 1/1 | 23/24 | 17/24 |
| Confirmation | 4.0 | 185 | 1/1 | 22/24 | 24/24 |
| Confirmation | 4.0 | 186 | 1/1 | 24/24 | 23/24 |

Gain 4.0 was selected on screening because it had the most holds in its
worst perturbation group among gains that recovered from all three
unperturbed starts. On fresh perturbations from seed 909, frame 184
missed the 18/24 minimum for moving starts by one hold. The imitation
pilot remains deferred. There were zero simulator faults or invalid
actions across the 588 replays. The report and sampled starts are in
`build/p4b-crouch-probe/gain-probe-v1`. The probe covers these three
closely related crouches at their original heading.

#### P4b crouch ankle pitch range

The instrumented gain-4.0 replay reproduced all 147 seed-909 outcomes.
Among the deepest crouch's moving starts, the seven misses and all 17
successes had both feet carry more than 10 N at every sample from 0.22
to 0.98 seconds. These were instantaneous samples at 60 Hz. At least
one ankle pitch target was clipped for a median 47 of those 47 samples
on the misses and zero on the successes. At 0.50 seconds the median
fore-aft center-of-mass offset from the midpoint of the foot colliders
was −10.05 cm on the misses and −0.31 cm on the successes, in world Y.

The paired CUDA trials raised only the positive target endpoint for
both ankle pitch hinges, from 0.30 to 0.58 rad. The new endpoint is
the 0.60 rad mechanical limit minus the 0.02 rad action margin.
The controller still used gain 4.0, with the same perturbation ranges
and 3.5-second trial limit.

| Seed | Baseline holds, all starts | Wider ankle holds, all starts | Baseline holds, frame 184 moving | Wider ankle holds, frame 184 moving |
| --- | ---: | ---: | ---: | ---: |
| 909 (diagnostic) | 136/147 | 147/147 | 17/24 | 24/24 |
| 911 (fresh) | 141/147 | 147/147 | 22/24 | 24/24 |

On the seven original moving misses, the wider range brought the
median offset at 0.50 seconds to −4.43 cm and the median ankle
clipping count from 0.22 to 0.98 seconds to zero. The wider range
passed all six fresh perturbation groups and all three unperturbed
starts. There were zero simulator faults or invalid actions in the
paired trials. These seeds perturb the same three crouches at their
original heading. The reports, paired starts and traces are under
`build/p4b-crouch-probe/ankle-range-v1`.

#### P4b crouch imitation pilot

The get-up trainer accepts `--wide-ankle-targets` independently of
`--wide-leg-targets`. It extends the positive pitch endpoint of
`foot_l_x` and `foot_r_x` to the mechanical limit minus the action
margin. The checkpoint records the option and exact directional scales.
The evaluator reconstructs the mapping from the checkpoint.

The CUDA pilot used both wider mappings and collected 16,288
observation-action pairs from 147 successful gain-4.0 scripted rises
on seed 44. The actor used the 105 standard get-up observations and
predicted 26 normalized motor actions. A 512/256/128 ELU MLP with
observation normalization was fitted for 25 epochs with Adam at
0.0003 and minibatches of up to 512 samples. The saved actor had a
mean squared action error of 0.000045 over the training examples.

The comparison used identical starts for all three controllers. Seed
912 generated 144 perturbations that were disjoint from training. The
three nominal starts were shared with training. Each controller had
3.5 seconds to achieve a one-second hold.

| Bank frame | Scripted, nominal / pose / moving | Imitation, nominal / pose / moving | Neutral PD, nominal / pose / moving |
| --- | --- | --- | --- |
| 184 | 1/1 · 24/24 · 24/24 | 0/1 · 0/24 · 0/24 | 0/1 · 0/24 · 0/24 |
| 185 | 1/1 · 24/24 · 24/24 | 0/1 · 0/24 · 0/24 | 0/1 · 0/24 · 0/24 |
| 186 | 1/1 · 24/24 · 24/24 | 0/1 · 0/24 · 0/24 | 0/1 · 0/24 · 0/24 |

Only the scripted controller cleared 18/24 in each of the six
perturbation groups and held all three nominal starts. The imitation
policy recorded zero qualifying hold steps. Neutral PD held at most
0.05 seconds. All 441 trials completed without simulator faults or
reported invalid actions. Twelve starts reached a mechanical joint
limit when applying the pose perturbation.

The pilot covers small perturbations of three crouches at a fixed
heading. A separate CUDA smoke run reloaded the checkpoint through
the standard evaluator. The policy, passive ragdoll and neutral PD
each held standing on 0/12 settled validation starts. Neutral PD held
standing on all 12 upright sanity starts. The checkpoint, training
examples, test starts and reports are in
`build/p4b-crouch-probe/ankle-imitation-v1`.

#### P4b crouch imitation replay diagnosis

The frozen actor and gain-4.0 controller replayed the 147 saved seed-912
starts on CUDA. Both runs began with identical simulator poses,
actor observations and predictions. At every control step the two
controllers proposed actions for the current state, and the simulator
applied the actions from the controller assigned to that rollout.
The scripted controller again held on 147/147 and the learned actor
on 0/147.

On scripted trajectories the aggregate action RMSE was 0.0069 in
normalized action units. At reset the median per-trial RMSE was 0.049,
with a median 5.2-degree error in the ankle pitch targets. At the second
control step (0.017 seconds), median RMSE dropped to 0.013 on scripted
states and rose to 0.066 on learned states. At 0.05 seconds it was 0.0063
on scripted states and 0.269 on learned states. Both feet had contact
in all trials of both runs at that sample. The median first fore-aft
center-of-mass offset difference above 2 cm was at 0.083 seconds. The
median first difference in foot contact flags was at 0.10 seconds.

The 18 previous-action channels that stayed at zero in the
demonstrations include the chest, head, arms and hip yaw and roll.
On the learned trajectories the median largest normalized magnitude
among these channels was 3.5 at the second step and 26 at 0.05 seconds.
On the same starts, zeroing those 18 observation entries before actor
inference reduced median action RMSE at 0.05 seconds from 0.269 to
0.034, but produced zero one-second holds. Keeping the same 18 motors
at neutral reduced that error to 0.030 and produced 10/147 holds.
The motor intervention also kept their previous-action entries at
zero, since the environment records the commands it applies.
Across the four runs there were no simulator faults or invalid actions.

The previous-action feedback accounts for much of the early error
growth. The first command already had a measurable ankle error, and
neither intervention met the replay gate. The next imitation pilot
should sample more resets and early control steps, add scripted
labels from early learner-visited states on training seeds, and test
on new perturbations. Keep the 18 motors at neutral as a comparison
for this crouch pilot. The replays used the same three fixed-heading
crouches. Their checkpoint identity, traces and results are in
`build/p4b-crouch-probe/imitation-diagnosis-v1` and
`build/p4b-crouch-probe/imitation-diagnosis-ablation-v1`.

#### P4b crouch imitation refit

The refit used 32,269 samples from full scripted trajectories and
4,704 scripted labels from states reached after one to eight actions
by the frozen actor on training seeds 45 and 46. Half of the
learner-visited samples came from the frozen actor with the 18 motors
held at neutral. Reset samples counted eight times and all other
samples in the first eight steps counted four times. Both variants
used the same examples, initialization seed, MLP architecture and
25-epoch Adam schedule. The full actor controlled all 26 motors.
The neutral variant trained with those 18 previous-action entries
zeroed and held the corresponding motors at neutral during replay.

The paired CUDA evaluation used seed 913, with 144 new perturbations
of the same three fixed-heading crouches and three shared nominal
starts. The replay gate required a one-second hold on all three
nominal trials and at least 18/24 in each of the six perturbation groups.

| Controller | One-second holds | Trials with any qualifying standing step | Median action RMSE at 0.05 s | Median action RMSE at 0.20 s |
| --- | ---: | ---: | ---: | ---: |
| Scripted | 147/147 | 147/147 | 0 | 0 |
| Original actor | 0/147 | 0/147 | 0.276 | 0.783 |
| Original actor with 18 motors kept neutral | 6/147 | 103/147 | 0.026 | 0.030 |
| Full refit | 0/147 | 0/147 | 0.0052 | 0.035 |
| Neutral-motor refit | 0/147 | 0/147 | 0.0055 | 0.030 |

Action RMSE compares the applied normalized commands with scripted
commands sampled on the same live state. The original actor and the
two refits ran without simulator faults or invalid actions, as did
the other two controllers. Both refits reduced early error, then
their error rose by 0.20 seconds, beyond the 0.133-second collection
window. Only the scripted controller cleared the gate.
The experimental neutral variant requires the replay adapter to
enforce neutral outputs. Reports, checkpoints, starts and samples
are in `build/p4b-crouch-probe/imitation-refit-v1`.

Use paired scripted handoffs to locate the recoverable interval after
the early learner samples before collecting more training labels.

#### P4b crouch handoff replay

The two frozen refits replayed the same 147 seed-913 starts on CUDA.
Each trial began with learner motor commands and switched to the
gain-4.0 scripted controller without changing the simulator state.
The controller used the original episode clock to choose its rise
phase. The switch state matched the uninterrupted learner replay
within numerical tolerance. The original 3.5-second trial budget
was scored separately from a full 3.5 seconds of scripted control
after the switch.

| Learner control before switch | Full refit holds | Neutral-motor refit holds | Both clear the gate |
| --- | ---: | ---: | --- |
| 0, 4, 8, 12 or 16 steps (up to 0.267 s) | 147/147 at each switch | 147/147 at each switch | Yes |
| 24 steps (0.40 s) | 143/147 | 143/147 | Yes |
| 27 steps (0.45 s) | 145/147 | 144/147 | Yes |
| 30 steps (0.50 s) | 138/147 | 144/147 | Yes |
| 33 steps (0.55 s) | 90/147 | 98/147 | No |
| 36 steps (0.60 s) | 36/147 | 40/147 | No |
| 60 steps (1.00 s) | 4/147 | 2/147 | No |
| 90 steps (1.50 s) | 1/147 | 0/147 | No |
| 120 steps (2.00 s) | 0/147 | 1/147 | No |
| Uninterrupted learner | 0/147 | 0/147 | No |

The extra time changed the counts only at the two-second switch,
from zero to three for the full refit and from one to two for
the neutral-motor refit.

At 0.55 seconds every trial still had both foot contact flags set
and no non-foot ground contact. Median center of mass relative to
the midpoint of the foot colliders in world Y was +2.02 cm on misses
and −0.09 cm on recoveries for the full refit. The corresponding
neutral-motor medians were +1.81 cm and −0.37 cm. Some individual
starts recovered at a later sampled switch after missing an earlier
one, so the gate crossing describes the cohort.

On the identical switch states, restarting the scripted rise phase
at 0.60 seconds raised recovery from 36 to 119 and from 40 to 103
for the full and neutral-motor refits, respectively. Both still
missed the per-cohort gate. At 0.50 seconds restarting the phase
reduced the counts to 130 and 123, below the gate for both.
Recovery depends on the scripted transition as well as the handoff
state. No replay reported a simulator fault or invalid action.

The reports and switch states are in
`build/p4b-crouch-probe/imitation-handoffs-v2` and
`build/p4b-crouch-probe/imitation-handoffs-restart-v1`.

#### P4b extended crouch imitation refit

On CUDA, the two frozen refits each drove 147 starts on training
seeds 48 and 49. From steps 1 through 30 the gain-4 scripted controller
labeled the live states using the original episode clock. The resulting
17,640 new examples included 12,936 after the previous eight-step window.
Both fresh fits used the new examples and all 36,973 prior examples.
Reset samples received eight copies and the new learner samples four.
The architecture, initialization seed and 25-epoch Adam schedule
were unchanged. The larger corpus raised the number of optimizer
updates per epoch. The neutral variant used the same 18-motor adapter
as the earlier refit.

On seed 914, all five controllers started from the same three nominal
poses and 144 fresh perturbations. Earlier and new perturbations were
checked for overlap in pose and horizontal velocity. The learned
controllers ran autonomously throughout the 3.5-second trials.

| Controller | Nominal holds | 184 pose / moving | 185 pose / moving | 186 pose / moving | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scripted | 3/3 | 24 / 24 | 24 / 24 | 24 / 24 | 147/147 |
| Previous full | 0/3 | 0 / 0 | 0 / 0 | 0 / 0 | 0/147 |
| Previous neutral | 0/3 | 0 / 0 | 0 / 0 | 0 / 0 | 0/147 |
| Extended full | 0/3 | 7 / 10 | 9 / 8 | 4 / 3 | 41/147 |
| Extended neutral | 2/3 | 24 / 19 | 20 / 18 | 15 / 18 | 116/147 |

Each perturbed group contains 24 trials. The neutral refit met the
18/24 threshold in five of six groups. It missed the deepest nominal
start and nine pose-only starts from that crouch. Six of those nine
pose-only misses never registered a qualifying standing step. Across
all starts the full and neutral refits registered at least one such
step on 125 and 131 trials, respectively.

At 0.50 s the median applied action RMSE against the scripted command
on the live state fell from 0.456 for each previous refit to 0.041 for
the full refit and 0.040 for the neutral refit. At 1.00 s the new
refits' errors rose to 0.149 and 0.102. All replays had zero simulator
faults and invalid actions. Neither learned controller cleared the
gate. The reports, starts, samples and checkpoints are in
`build/p4b-crouch-probe/imitation-extended-v1`.

#### P4b extended refit handoffs

The extended neutral-motor refit replayed the same 147 seed-914 starts.
Each switch used the gain-4 scripted controller with the original
episode clock. The simulator state matched the uninterrupted replay
within 1e-6 at every switch. Recovery counts use the same 3.5-second
budget. The uninterrupted policy and the controller scripted from
reset reproduced the earlier outcomes trial by trial.

| Learner control before switch | Deepest nominal | Deepest pose only | Deepest pose and velocity | Total holds |
| --- | ---: | ---: | ---: | ---: |
| 0 s | 1/1 | 24/24 | 24/24 | 147/147 |
| 0.133 s | 1/1 | 24/24 | 24/24 | 147/147 |
| 0.20 s | 0/1 | 24/24 | 24/24 | 146/147 |
| 0.267 s | 0/1 | 20/24 | 23/24 | 141/147 |
| 0.50 s | 0/1 | 20/24 | 21/24 | 138/147 |
| 0.65 s | 0/1 | 19/24 | 21/24 | 135/147 |
| 0.80 s | 0/1 | 19/24 | 21/24 | 132/147 |
| 1.00 s | 0/1 | 19/24 | 21/24 | 132/147 |
| 1.20 s | 0/1 | 19/24 | 21/24 | 132/147 |
| Uninterrupted learner | 0/1 | 15/24 | 18/24 | 116/147 |

Step 8 (0.133 s) was the latest sampled switch to recover the
deepest nominal start. At step 12 (0.20 s), the deepest nominal
start was the only miss. All nine deepest pose-only misses
recovered at step 12, including the six that never registered a
qualifying standing step under uninterrupted learner control.
At step 16, four of those six no longer recovered. Five of the
nine deepest pose-only misses recovered at 0.50 s.
Four of those five still recovered at 1.20 s, the last sampled
switch. Adding a full 3.5 seconds of scripted control after the
switch gave the same recovery counts.

The deepest pose-only misses had a median center of mass 4.81 cm
along world Y from the foot collider midpoint at 0.50 s, compared
with 1.82 cm among the learner holds. At 1.00 s the medians were
7.94 cm and −0.18 cm. These are associations on the matched
replay panel. All trials ran without simulator faults or invalid
actions. The reports and matched states are in
`build/p4b-crouch-probe/imitation-extended-handoffs-early-v1`
and `build/p4b-crouch-probe/imitation-extended-handoffs-v1`.

## Moving-handoff development panel

The evaluator compares frozen P1a, clean-start P1b, passive,
neutral PD, and neutral PD with half leg gains. It generates 55
handoffs including a quiet control, kicks of 0.25 and 0.55 m/s, and
screened Walking frames with a 0.35 m/s kick, either floor-aligned or
lifted by 0.10 m. Takeover follows 2, 8, or 16 passive physics ticks.
The report records the full pose and DOF velocity at takeover and checks
that enabling position control preserves both. Pairing errors are recorded
per case and are null when fewer than two controller states are finite.
Two action-pose starts had exactly one foot carrying at least 10% of body
weight at takeover.

```powershell
New-Item -ItemType Directory -Force build/moving-handoff | Out-Null
python -m physical_actors.eval.handoff --backend cpu --checkpoint build/p1a/seed-0/model_149.pt --comparison build/p1b-from-scratch/curriculum/model_99.pt --reference build/walking-reference/walking.npz --output build/moving-handoff/replay.json
```

In the updated CPU run, all paired states matched exactly and there were
no simulator faults or invalid actions. Both policies held the quiet
control. The passive and fixed neutral controllers recorded zero
recoveries from disturbed starts.

| Baseline | Quiet | Off-balance | Action pose | Air-to-ground |
|---|---:|---:|---:|---:|
| P1a | 1/1 | 9/24 | 3/24 | 0/6 |
| P1b | 1/1 | 8/24 | 3/24 | 2/6 |
| Passive | 0/1 | 0/24 | 0/24 | 0/6 |
| Neutral PD | 0/1 | 0/24 | 0/24 | 0/6 |
| Half-leg-gain PD | 1/1 | 0/24 | 0/24 | 0/6 |

P1a had a load-bearing step in three recoveries. P1b recovered six
starts that P1a missed, with no qualifying step on those trials.
A step requires at least 5/60 s of continuous clearance after takeover,
with at least 10% of body weight on the opposite foot. Travel must reach
0.12 m by first ground contact, measured from the later of liftoff and
takeover. Touchdown and the start of 0.10 s of sustained load at 20%
of body weight are recorded separately.

The report measures position-target bounds and actor-output clipping per
command, and torque saturation per physics tick. It also includes planted
foot-center travel as a slip proxy and sampled peak loads. A settled
landing requires low speed and support at the end of the trial.
Protection requires a separate load assessment.

The report is `build/moving-handoff/paired-development-v2.json`.
This four-second panel reuses Walking frames from prior experiments.

### Motor-driven stepping witness

Search four P1a failures after eight passive physics ticks. The probe adds
0.6 seconds of interpolated target offsets to P1a's motor commands for
hips, knees, ankles, and chest pitch and roll. The parent sees its own
previous action and resumes unmodified control after the correction.
Pose and velocity at takeover match across controllers. Gains, torque
caps, friction, and the mechanical joint limits stay fixed.

The original target bounds and an expanded leg range get the same search
budget. The expanded range permits up to 0.40 rad of knee flexion from
neutral while preserving the original extension bound. The probe also
expands hip pitch, hip roll and ankle targets. It evaluates 24 candidates
per start and range for 16 rounds over three seconds, including the zero
correction each round. The five highest-scoring sequences per range run
for four seconds. The wider-range finalists also run with their targets
clamped to the original bounds.

```powershell
python -m physical_actors.eval.handoff_witness --backend gpu --output build/moving-handoff/witness-search-v2.json
python -m physical_actors.eval.handoff_witness --backend cpu --archive build/moving-handoff/witness-search-v2.json --output build/moving-handoff/witness-confirm-cpu-v2.json
```

| Start at eight passive ticks | P1a | Original range | Wider range | Wider sequence clamped to original |
|---|---:|---:|---:|---:|
| Forward kick, 0.55 m/s | 0/1 | 5/5 | 4/5 | 0/5 |
| Backward kick, 0.25 m/s | 0/1 | 5/5 | 5/5 | 1/5 |
| Left kick, 0.55 m/s | 0/1 | 0/5 | 5/5 | 0/5 |
| Walking frame 20, left kick at 0.35 m/s | 0/1 | 5/5 | 5/5 | 1/5 |

Counts require a load-bearing step and upright recovery. On the 0.55 m/s
left kick, the five wider-range finalists each took one right-foot step.
The footsteps traveled 0.55 to 0.67 m by touchdown, and the final supported
hold finished 2.13 to 2.85 seconds after takeover. The corrections used
the wider hip, knee and ankle targets with zero samples at 95% of the
torque caps. The clamped replay isolates the combined range change for
these sequences.

The reserved panel freezes the first successful finalist per start and
range before replay. It uses new kick speeds, 4 and 12 passive ticks, and
Walking frames 19 and 21 from the same clip. Pose and velocity matched
exactly between controllers within each CPU and GPU trial. The CPU
replay also reproduced the original benchmark handoff states exactly.
The GPU states differed from the CPU benchmark by at most 4.8e-7 in
qpos and 2.4e-5 in DOF velocity.

| Reserved panel controller | Upright recovery | Recovery with a step | P1a failures saved with a step |
|---|---:|---:|---:|
| Frozen P1a | 5/20 | 0/20 | 0/20 |
| Original-range correction | 3/16 | 3/16 | 2/16 |
| Wider-range correction | 8/20 | 5/20 | 3/20 |
| Wider correction clamped to original | 4/20 | 1/20 | 0/20 |

CPU and GPU agreed on the reserved recovery and step-save counts. The
wider correction kept four of P1a's five recoveries. The original-range
denominator excludes the four left-kick variations because the search
found no qualifying original-range correction for their source.
These timed corrections establish stepping feasibility on specific
starts. The independent motor-action panel below evaluates transfer
from three new sources.

### Moving-handoff friction sweep

The calibration drives a translation-only sledge with the humanoid
foot's collider dimensions and half the humanoid's mass along each
horizontal axis. Loaded sliding samples give the measured coefficient
as the ratio of opposing to normal floor force. The horizontal momentum
check accounts for the known drive. The sledge uses a damped vertical
axis and a 0.05 s contact time constant to keep the load steady. Actor
replay uses the usual humanoid contact settings.

All rows use the native surfaces during the passive prefix. At takeover,
the treated rows set the actor's sliding coefficient to 0.6 and the
floor's to 0.6, 1.0 or 1.25. Genesis uses the larger of the two, including
when the sledge supplies the higher value. The native control retains
both original coefficients. Within each controller, gains, torque caps,
target limits, checkpoint and timed offsets stay fixed. Frozen P1a runs
all 55 development and 20 reserved starts. Half-leg-gain neutral PD runs
the 55 development starts. The wider-range offsets run the four source
starts and the 20 reserved variants, using one frozen correction per
source without retuning for friction.

The report includes the upright hold and load-bearing step scores, peak
sampled floor force per link, and an estimate of sole slip. Slip
integrates the tangential speed at each foot's floor contact points,
accounting for link rotation and weighting by upward force. The foot
must carry at least 20% of body weight for the sample to count. The report
also includes the loaded duration because falling early can reduce the
time available to accumulate slip.

```powershell
python -m physical_actors.eval.handoff_friction --backend cpu --output build/moving-handoff/friction-cpu-v1.json
python -m physical_actors.eval.handoff_friction --backend gpu --output build/moving-handoff/friction-gpu-v1.json
```

The CPU sledge measured all three coefficients on both axes with
absolute error below 0.00001. It measured 1.25 again when the sledge
carried the higher coefficient. The CPU actor runs reproduced the saved
takeover states exactly. Native P1a and half-leg-gain PD also reproduced
every development outcome and whether it included a step.

| Floor setting | P1a CPU recoveries (with a step), 75 starts | Wider correction CPU recoveries (with a step), 24 starts | Half-gain PD CPU recoveries, 55 starts |
|---|---:|---:|---:|
| Native, floor 1.0 and actor 0.8 | 18 (3) | 12 (9) | 1 |
| 0.6 | 20 (1) | 11 (3) | 0 |
| 1.0 | 18 (2) | 13 (8) | 1 |
| 1.25 | 17 (2) | 9 (7) | 0 |

GPU matched every upright recovery count. At 0.6 it counted one more
recovery with a step for P1a and one more for the wider correction.
Pose and velocity matched across friction settings within 1e-5 on each
backend. GPU differed from the saved CPU source states by at most
6.4e-6 in qpos and 1.05e-4 in DOF velocity.

Across the three treatments, the wider corrections' median slip per
loaded foot-second was 122, 49, and 89 mm, respectively. Their 90th
percentile of the largest chest or pelvis force per trial was 16.5,
11.6, and 12.8 kN. The soft-leg control had progressively lower slip
rates and 90th-percentile forearm peaks of 12.7, 9.3, and 6.7 kN.
On the six air-to-ground soft-leg trials, 1.0 and 1.25 both had five
settled landings, with a lower forearm peak in all six trials at
1.25. Higher traction changed recovery and bracing differently across
controllers. The nominal floor stays at 1.0 for the recovery pilot.
Native and treated 1.0 have the same floor-contact coefficient.
The treated actor's 0.6 also lowers its self-contact friction.

### Held-out motor-action handoffs

The test panel freezes 24 moving states from a turn, an off-balance
reach, and a transition through single support. Each action is mirrored
left and right, sampled after 24 and 40 motor-driven physics ticks,
then released for 2 or 8 passive ticks before takeover. Four states have
one foot carrying at least 10% of body weight at takeover. The other
20 have both feet above that threshold.

Generation starts upright with the native floor and motor caps. After
12 ticks at neutral, capped PD motors drive a smooth ramp toward the
action-specific joint targets. The root is free, and hinge torque is
zero during the release. The archive stores the named joint offsets,
timing, full poses and velocities, foot loads, rig identity, versions
and seed. Replay drives the archived prefix again to preserve the
contact history. Joint-space and root state matched exactly across all
five CPU controllers and against the frozen archive. The scripted
targets stop before takeover, and the policies recover autonomously.

```powershell
python -m physical_actors.eval.handoff_actions --rig humanoid_v0 --backend cpu --output build/moving-handoff/held-out-actions-v1.json
python -m physical_actors.eval.handoff --backend cpu --checkpoint build/p1a/seed-0/model_149.pt --comparison build/p1b-from-scratch/curriculum/model_99.pt --action-panel build/moving-handoff/held-out-actions-v1.json --output build/moving-handoff/held-out-actions-baselines-cpu-v1.json
```

| Controller | Turn | Reach | Single-support transition | Total upright |
|---|---:|---:|---:|---:|
| Frozen P1a | 8/8 | 8/8 | 4/8 | 20/24 |
| Clean-start P1b | 8/8 | 8/8 | 6/8 | 22/24 |
| Passive | 0/8 | 0/8 | 0/8 | 0/24 |
| Neutral PD | 0/8 | 0/8 | 0/8 | 0/24 |
| Half-leg-gain neutral PD | 0/8 | 0/8 | 0/8 | 0/24 |

P1b retained all P1a recoveries and saved both mirrored starts at 40
drive ticks and 2 release ticks. Both missed the last mirrored pair
at 40 and 8 ticks. All upright recoveries stayed foot-only and had zero
qualifying load-bearing steps. Use this frozen test panel to check
transfer to moderate action poses. Use the harder handoff panel to
measure stepping. Keep these action prefixes and states out of training
and model selection.

### Moving-handoff PPO with the original observations

The seed-43 pilot warm-starts the P1a actor and its observation
normalizer. PPO uses a fresh critic and optimizer, a fixed learning
rate of 0.00003 and a quarter of the saved exploration standard
deviation. The actor keeps its original inputs, target ranges, gains
and torque caps, with the native 1.0 floor.

Training draws from the 2- and 8-tick development handoffs. The mixture
is 25% quiet (1 state), 30% kicks (16 states), 30% action poses (14 states)
and 15% single-support starts (2 states). Resets install the archived
pose and joint and root velocities, then arm the motors at the current
hinge positions. The first observation uses the last recorded upward
foot loads. Later observations use the two live physics samples as
usual. The two single-support states come from one Walking frame.

The reward favors upright foot support and lower speed. The hold and
pose terms ramp with consecutive physics ticks under 5 degrees of chest
tilt and 0.1 m/s pelvis speed with foot support. Brief body contact is
allowed. Training uses the standing 10 N contact threshold for this
hold, while the independent handoff scorer uses 1 N for non-foot
contact. Small costs cover loaded foot-link motion, action changes and
heavy non-foot loads. Severe tilt or low height ends an episode as a
failure, and reaching four seconds truncates it.

```powershell
python -m physical_actors.train.recovery --backend gpu --warm-start build/p1a/seed-0/model_149.pt --development build/moving-handoff/paired-development-v2.json --output build/recovery/p1a-original-obs-seed-43
python -m physical_actors.eval.handoff --backend cpu --passive-steps 16 --reference build/walking-reference/walking.npz --checkpoint build/p1a/seed-0/model_149.pt --comparison build/recovery/p1a-original-obs-seed-43/model_99.pt --output build/recovery/later-handoff-validation-cpu-v1.json
```

Training completed 100 updates with 512 actors and 24 control steps
per update (1,228,800 transitions). All updates reported zero
simulation faults and invalid actions. The comparison uses the final
checkpoint at update index 99. Validation uses 18 development cases
at a reserved 16-tick takeover time. It shares the directions, strengths
and motion source with training. The 24 independent motor-action test
starts remain reserved for final evaluation.

| Controller | Kick recovery | Action-pose recovery | Air-to-ground recovery | Quiet standing |
|---|---:|---:|---:|---:|
| Frozen P1a | 2/8 | 0/8 | 0/2 | 128/128 |
| Clean-start P1b | 2/8 | 0/8 | 0/2 | 128/128 |
| Recovery PPO | 3/8 | 0/8 | 0/2 | 128/128 |

CPU replay reproduced the archived pose and velocity at all 18
takeovers and every P1a controller row, so the archived P1b scores
apply to the same starts. The pilot kept both common baseline
recoveries and saved the 0.25 m/s right kick. Its only qualifying step
was followed by a settled landing. The nominal trials paired the same
128 yaws over 10 seconds. Mean tilt was 2.39 degrees for the pilot,
2.54 for P1a and 1.37 for P1b. Quiet replay reports are under
`build/recovery/quiet-*-cpu-v1.json`.

The 8-tick diagnostic includes training starts. The pilot recovered on
the same 5 of 19 trials as P1a, with one qualifying recovery step
versus P1a's three. P1b recovered on 6 of 19. The pilot and P1a both
missed the two single-support starts. The pilot's 0.27 m forward-kick
step occurred on a start where P1a also stepped and recovered.

### Moving-handoff PPO with contact and ground observations

The matched seed-43 pilot appends 20 actor inputs. They are the 13
ground-contact flags in the recorded link order, the two mean upward foot
loads in body weights in foot order, pelvis and chest link-origin heights
above the flat plane, and world up in the chest frame. Genesis uses world Z
for height. Contact flags indicate any upward sample above the standing
threshold over the control interval. Archive resets reconstruct only the
last stored foot loads and their flags. The remaining flags start at zero
until the first live physics sample. Handoff evaluation uses the live
contact history before and after takeover.

The actor keeps its original observation statistics and weights. The new
columns of the first layer start at zero so the warm-start policy mean
is preserved. The critic uses the original inputs and starts fresh in
both pilots. The larger actor changes the initialization RNG draws, so
the fresh critic weights need not match despite the same seed. The reset
mixture, reward, floor, motor settings, and training budget are the same
as in the original-observation pilot.

```powershell
python -m physical_actors.train.recovery --backend gpu --warm-start build/p1a/seed-0/model_149.pt --development build/moving-handoff/paired-development-v2.json --output build/recovery/p1a-contact-ground-seed-43 --recovery-observations
python -m physical_actors.eval.handoff --backend cpu --passive-steps 16 --reference build/walking-reference/walking.npz --checkpoint build/recovery/p1a-original-obs-seed-43/model_99.pt --comparison build/recovery/p1a-contact-ground-seed-43/model_99.pt --output build/recovery/contact-ground-later-handoff-cpu-v1.json
python -m physical_actors.eval.standing --backend cpu --scenario nominal --split val --episodes 128 --checkpoint build/recovery/p1a-contact-ground-seed-43/model_99.pt --output build/recovery/quiet-contact-ground-cpu-v1.json
```

Training completed 100 updates and 1,228,800 transitions.
All updates reported zero simulator faults and invalid actions. Both CPU
handoff panels reproduced the archived takeover poses and velocities
exactly, as well as every original-observation controller result.

| Metric | Original observations | Contact and ground observations |
|---|---:|---:|
| Later handoff upright recovery | 3/18 | 2/18 |
| Later handoff upright recovery with a step | 0/18 | 0/18 |
| Earlier handoff upright recovery | 5/19 | 5/19 |
| Earlier handoff upright recovery with a step | 1/19 | 0/19 |
| Quiet standing with final supported hold | 128/128 | 128/128 |
| Mean quiet standing tilt | 2.39° | 2.72° |

The contact and ground pilot retained the forward and left 0.25 m/s
recoveries at the later takeover and lost the right kick recovery. Both
stepped once on the same later action-pose case and ended in a settled
landing. The original policy stepped to recover from the earlier forward
kick, and the contact and ground pilot recovered on that case with zero
qualifying steps. The earlier panel includes training starts. The
independent motor-action test panel remains reserved. This comparison
uses one training seed.

### Moving-handoff PPO with limb observations

The limb variant appends 24 inputs to the original actor. It records
pelvis-relative position and world point velocity for the left and right
foot collider centers and the distal endpoints of the left and right
forearm capsule centerlines. Each term lists the four points in that
order, with right, forward and up components per point. Point velocity
includes the link origin velocity and the angular contribution at the
point offset. The up axis is world Z. Heading follows the horizontal
projection of pelvis forward. Below a projection length of 0.1, rotate
the projected pelvis right axis 90 degrees toward forward to derive heading.
The checkpoint records the link names, offsets, frame, units and scale.

Training uses the same reset mixture, reward, floor, motor settings and
budget. The original observation weights and statistics are copied, the
added columns start at zero, and the critic uses the original inputs.
As with the contact and ground comparison, the larger actor changes
initialization draws for the fresh critic.

```powershell
python -m physical_actors.train.recovery --backend gpu --warm-start build/p1a/seed-0/model_149.pt --development build/moving-handoff/paired-development-v2.json --output build/recovery/p1a-limb-obs-seed-43 --limb-observations
python -m physical_actors.eval.handoff --backend cpu --passive-steps 16 --reference build/walking-reference/walking.npz --checkpoint build/recovery/p1a-original-obs-seed-43/model_99.pt --comparison build/recovery/p1a-limb-obs-seed-43/model_99.pt --output build/recovery/limb-obs-later-handoff-cpu-v1.json
python -m physical_actors.eval.handoff --backend cpu --passive-steps 8 --reference build/walking-reference/walking.npz --checkpoint build/recovery/p1a-original-obs-seed-43/model_99.pt --comparison build/recovery/p1a-limb-obs-seed-43/model_99.pt --output build/recovery/limb-obs-eight-tick-cpu-v1.json
python -m physical_actors.eval.standing --backend cpu --scenario nominal --split val --episodes 128 --checkpoint build/recovery/p1a-limb-obs-seed-43/model_99.pt --output build/recovery/quiet-limb-obs-cpu-v1.json
```

Training completed 100 updates and 1,228,800 transitions with zero
reported simulator faults or invalid actions. Both CPU handoff panels
exactly reproduced the archived takeover states and original-policy
results.

| Metric | Original observations | Limb observations |
|---|---:|---:|
| Later handoff upright recovery | 3/18 | 3/18 |
| Later handoff upright recovery with a step | 0/18 | 0/18 |
| Earlier handoff upright recovery | 5/19 | 5/19 |
| Earlier handoff upright recovery with a step | 1/19 | 1/19 |
| Quiet standing with final supported hold | 128/128 | 128/128 |
| Mean quiet standing tilt | 2.39° | 2.82° |

The limb policy recovered from the later Walking frame 20 forward
handoff at 0.35 m/s and timed out on the 0.25 m/s right kick that the
original pilot recovered. Both stepped during recovery from the earlier
0.25 m/s forward kick. The right foot traveled 0.32 m with limb inputs
and 0.27 m with the original inputs. The earlier panel includes
training starts. This comparison uses one training seed. The independent
motor-action test panel remains reserved.

### Moving-handoff PPO with wider leg targets

This pilot keeps the original actor inputs, reset mixture, reward,
floor, gains, torque caps, and training budget. It opens the target
bounds used by the motor witness. Knee flexion reaches 0.40 rad from
neutral, hip pitch reaches 0.50 rad in either direction, and the other
hip and ankle axes reach at least 0.32 rad where the mechanical
limits allow it. The original ranges are preserved if already wider.

The checkpoint stores the ordered bounds in radians, with the lower
row first, and the action breakpoint. Within ±0.75 the decoder gives
the original targets. From that breakpoint to ±1 it adds the extra
travel linearly. This keeps small corrections identical. The archived
P1a policy already used actions in the expanded region, so the pilot
also saves `warm_start.pt` before PPO. Paired replay gives each actor
its own decoder and measures how often leg targets exceed the original
range.

```powershell
python -m physical_actors.train.recovery --backend gpu --warm-start build/p1a/seed-0/model_149.pt --development build/moving-handoff/paired-development-v2.json --output build/recovery/p1a-wide-legs-seed-43 --wide-leg-targets
python -m physical_actors.eval.handoff --backend cpu --passive-steps 16 --reference build/walking-reference/walking.npz --checkpoint build/p1a/seed-0/model_149.pt --comparison build/recovery/p1a-wide-legs-seed-43/warm_start.pt --output build/recovery/wide-legs-warm-start-later-cpu-v1.json
python -m physical_actors.eval.handoff --backend cpu --passive-steps 8 --reference build/walking-reference/walking.npz --checkpoint build/p1a/seed-0/model_149.pt --comparison build/recovery/p1a-wide-legs-seed-43/warm_start.pt --output build/recovery/wide-legs-warm-start-eight-cpu-v1.json
python -m physical_actors.eval.standing --backend cpu --scenario nominal --split val --episodes 128 --checkpoint build/recovery/p1a-wide-legs-seed-43/warm_start.pt --output build/recovery/quiet-wide-legs-warm-start-cpu-v1.json
python -m physical_actors.eval.handoff --backend cpu --passive-steps 16 --reference build/walking-reference/walking.npz --checkpoint build/recovery/p1a-original-obs-seed-43/model_99.pt --comparison build/recovery/p1a-wide-legs-seed-43/model_99.pt --output build/recovery/wide-legs-later-handoff-cpu-v1.json
python -m physical_actors.eval.handoff --backend cpu --passive-steps 8 --reference build/walking-reference/walking.npz --checkpoint build/recovery/p1a-original-obs-seed-43/model_99.pt --comparison build/recovery/p1a-wide-legs-seed-43/model_99.pt --output build/recovery/wide-legs-eight-tick-cpu-v1.json
python -m physical_actors.eval.standing --backend cpu --scenario nominal --split val --episodes 128 --checkpoint build/recovery/p1a-wide-legs-seed-43/model_99.pt --output build/recovery/quiet-wide-legs-cpu-v1.json
```

Training completed 100 updates and 1,228,800 transitions with zero
reported simulator faults or invalid actions. Both CPU handoff panels
reproduced the archived takeover states and original-policy results
exactly.

| Metric | Frozen P1a | Original PPO | Wide warm start | Wide PPO |
|---|---:|---:|---:|---:|
| Later upright recovery | 2/18 | 3/18 | 3/18 | 2/18 |
| Later upright recovery with a step | 0/18 | 0/18 | 1/18 | 1/18 |
| Earlier upright recovery | 5/19 | 5/19 | 4/19 | 5/19 |
| Earlier upright recovery with a step | 3/19 | 1/19 | 0/19 | 0/19 |
| Quiet standing with final supported hold | 128/128 | 128/128 | 128/128 | 128/128 |
| Mean quiet standing tilt | 2.54° | 2.39° | 2.57° | 2.58° |

Both wider policies stepped and recovered on the same later 0.25 m/s
forward kick. The warm start made one right-foot step of 0.32 m and the
trained policy made two of 0.34 and 0.18 m. The warm start also recovered
from the later Walking frame 20 forward handoff at 0.35 m/s. PPO lost
that recovery and timed out on the 0.25 m/s right kick that the original
PPO pilot recovered. On the later panel, the median share of leg target
commands outside the original bounds was 27.5% at the warm start and
14.3% after PPO. The earlier panel includes training starts. The
comparison uses one training seed, with the independent motor-action
test panel reserved.

### Motor-verified step training handoffs

The training bank searches 48 starts from nominal stance and Walking
frames 6, 12, 23, and 27. It uses four cardinal kicks and releases the
actor to the controller after 2 or 8 passive physics ticks. The later
16-tick panel and independently generated action panel stay reserved for
evaluation.

The search uses capped PD motors and timed target corrections around the
frozen P1a actor. CPU replay pairs the same takeover state with the frozen
actor, the correction under wider bounds, and the same correction clamped
to the original bounds. A row is accepted when the parent misses the final
hold and a wider-range correction makes a qualifying step, stays within
the training episode's failure limits, and holds upright at the end of
four seconds. The corrections and clamped outcomes are archived alongside
the pose, velocity, and foot loads at takeover.

The eight-round GPU search followed by CPU verification retained 21
starts from 48 candidates, with 10 saves at 2 ticks and 11 at 8 ticks.
Fifteen use Walking poses. Kicks were backward on 8 starts, forward on
6, right on 5, and left on 2. The first qualifying step used the left
foot on 12 starts and the right on 9. All 21 corrections achieved a
foot-only recovery. Clamping the same corrections to the original bounds
gave 13 upright recoveries, including 4 with a qualifying step. The
paired CPU trial states matched exactly at takeover. Restoring the saved
poses and velocities directly on CPU and initializing the observation
from the stored foot loads reproduced all 21 saves.

`--wide-leg-targets --step-bank` samples the archived states for 25% of
resets. The quiet pool retains 25%. The kick, action-pose, and single-support
pools take 20%, 20%, and 10% respectively. The actor receives the usual
observations and PPO reward. The archived corrections are available for
future imitation. The run metadata records the exact bank snapshot hash.
The two-update GPU integration run loaded all 21 starts and reported no
simulator faults or invalid actions.

```powershell
python -m physical_actors.eval.handoff_training --output build/recovery/motor-step-training-v1.json
python -m physical_actors.train.recovery --backend gpu --warm-start build/p1a/seed-0/model_149.pt --development build/moving-handoff/paired-development-v2.json --wide-leg-targets --step-bank build/recovery/motor-step-training-v1.json --output build/recovery/p1a-step-bank-seed-43
```

### Moving-handoff PPO with motor-verified step starts

The matched pilot uses 512 environments and 100 PPO updates with 24
steps per update, for 1,228,800 transitions at seed 43. The wider-leg
pilot and the step-bank pilot start with identical actor and critic
weights and normalization. They use the same decoder, reward, floor, and
training budget. The step-bank mix changes the distribution of recovery
starts while keeping quiet standing at 25%. All updates completed with
zero simulator faults or invalid actions.

The comparison uses each run's final checkpoint. The 16-tick panel
checks later takeovers, the 8-tick panel is diagnostic, and the 128
quiet trials check retained standing. The independent action panel is
reserved for confirmation.

```powershell
python -m physical_actors.eval.handoff --backend cpu --passive-steps 16 --reference build/walking-reference/walking.npz --checkpoint build/recovery/p1a-wide-legs-seed-43/model_99.pt --comparison build/recovery/p1a-step-bank-seed-43/model_99.pt --output build/recovery/step-bank-later-cpu-v1.json
python -m physical_actors.eval.handoff --backend cpu --passive-steps 8 --reference build/walking-reference/walking.npz --checkpoint build/recovery/p1a-wide-legs-seed-43/model_99.pt --comparison build/recovery/p1a-step-bank-seed-43/model_99.pt --output build/recovery/step-bank-eight-tick-cpu-v1.json
python -m physical_actors.eval.standing --backend cpu --scenario nominal --split val --episodes 128 --checkpoint build/recovery/p1a-step-bank-seed-43/model_99.pt --output build/recovery/quiet-step-bank-cpu-v1.json
```

| Metric | Original PPO | Wide PPO | Step-bank PPO |
|---|---:|---:|---:|
| 16-tick upright recovery | 3/18 | 2/18 | 4/18 |
| 16-tick upright recovery with a step | 0/18 | 1/18 | 0/18 |
| 8-tick upright recovery | 5/19 | 5/19 | 5/19 |
| 8-tick upright recovery with a step | 1/19 | 0/19 | 1/19 |
| Quiet standing with final supported hold | 128/128 | 128/128 | 128/128 |
| Mean quiet standing tilt | 2.39° | 2.58° | 2.61° |

Both panels reproduced the prior takeover poses, velocities, and wide
PPO scores exactly. At 16 ticks, the step-bank policy recovered from the
0.25 m/s right kick and the 0.35 m/s left kick from Walking frame 9 that
wide PPO missed. It held from the same forward kick as wide PPO but
without a qualifying step. At 8 ticks, it made a 0.29 m right-foot step
from the 0.25 m/s forward kick. The median share of later leg targets
outside the original bounds rose from 14.3% to 22.8% with the bank.

Direct CPU replay of the 21 archived training poses, velocities, and
initial foot loads gave one upright hold for each wide policy within
the training failure limits. The step-bank policy made no qualifying
step on those starts. The verified motor corrections had stepped and
held on all 21. At this budget and seed, the reset mix improved later
upright recovery while leaving the stepping criterion open.

### Moving-handoff imitation of verified steps

The teacher starts from the 21 archived poses, velocities, and foot
loads and replays the original P1a actor with the verified 0.6-second
motor corrections. It reproduced all 21 load-bearing steps with an
upright hold. The learner uses the existing wider-leg actor contract.
Each motor target is inverted through that decoder and checked within
2 microradians. The learner's previous-action input tracks the executed
motor command. The teacher's previous-action input keeps the separate
history used to find the original correction.

The initial fit starts from the wider P1a checkpoint and samples
corrected-prefix, settling, and quiet-standing examples in a 50/25/25
mix. Quiet examples use 16 training yaw seeds and the frozen wider
policy. Each fit uses 60 epochs of 32 batches of 256 with Adam at
`1e-4`. After the first fit, one refit adds prefix observations from
learner rollouts. The same teacher labels those live states at the
corresponding episode step. The autonomous actor uses its usual
proprioception throughout the rollout.

```powershell
python -m physical_actors.train.recovery_imitation --step-bank build/recovery/motor-step-training-v1.json --teacher build/p1a/seed-0/model_149.pt --warm-start build/recovery/p1a-wide-legs-seed-43/warm_start.pt --output build/recovery/step-imitation-seed-43
python -m physical_actors.eval.handoff --backend cpu --passive-steps 16 --reference build/walking-reference/walking.npz --checkpoint build/recovery/p1a-step-bank-seed-43/model_99.pt --comparison build/recovery/step-imitation-seed-43/model_1.pt --output build/recovery/step-imitation-later-cpu-v1.json
python -m physical_actors.eval.handoff --backend cpu --passive-steps 8 --reference build/walking-reference/walking.npz --checkpoint build/recovery/p1a-step-bank-seed-43/model_99.pt --comparison build/recovery/step-imitation-seed-43/model_1.pt --output build/recovery/step-imitation-eight-tick-cpu-v1.json
python -m physical_actors.eval.standing --backend cpu --scenario nominal --split val --episodes 128 --checkpoint build/recovery/step-imitation-seed-43/model_1.pt --output build/recovery/quiet-step-imitation-cpu-v1.json
```

The first fit used 756 corrected-prefix examples, 4,284 settling
examples, and 3,840 quiet examples. The refit added 756 prefix examples.
On the training handoffs, the initial fit held upright on 4 of 21 and
the refit on 5 of 21. Neither held upright after a qualifying step.
The initial fit stepped in three trials that crossed a training failure
limit. The refit stepped from Walking frame 12 after an 8-tick takeover
and a 0.42 m/s forward kick. It stayed within the training limits and
timed out. Both fits held all 16 training quiet starts.

| Metric | Step-bank PPO | Imitation refit |
|---|---:|---:|
| 16-tick upright recovery | 4/18 | 0/18 |
| 16-tick trials with a qualifying step | 0/18 | 4/18 |
| 16-tick upright recovery with a step | 0/18 | 0/18 |
| 8-tick upright recovery | 5/19 | 1/19 |
| 8-tick upright recovery with a step | 1/19 | 0/19 |
| Quiet standing with final supported hold | 128/128 | 128/128 |
| Mean quiet standing tilt | 2.61° | 2.50° |

Both panels reproduced the prior poses, velocities, and step-bank PPO
scores exactly. Three of the refit's four later steps came from moving
Walking poses and touched down 0.31 to 0.53 seconds after takeover.
Their first non-foot floor contacts came another 0.81 to 1.68 seconds
later. The remaining step came late in the mild forward kick, which
made only foot contacts before timing out.
Step-bank PPO remains the upright-recovery reference. The independent
action panel remains reserved.

### Post-step stabilization on learner states

Replay both imitation fits on the 21 motor-verified training handoffs.
Take the first qualifying step per trial whose foot has already sustained
at least 0.20 body weights of load for 0.10 seconds. Archive the state at
the next control boundary, while the actor still meets its failure limits
and has made only foot contacts since the training handoff. Compare three
seconds of uninterrupted imitation with three-second branches from the
same archived state.

The CPU branches restore generalized positions and velocities to within
`1e-6` and preserve the preceding control interval's mean ground forces,
contact flags, and action history. When switching to the original P1a
decoder, the prior motor target is projected into that decoder's limits.
The branch resets the simulator's internal solver state. The unbroken
imitation run measures the same window with its original solver history.
The two imitation replays gave the same outcome on all four states.
A strict save holds upright on foot support for the final second without
non-foot contact or crossing a training failure limit.

| Imitation fit | Eligible states | Continued imitation | Frozen P1a | Step-bank PPO |
|---|---:|---:|---:|---:|
| Initial | 3 | 0/3 | 0/3 | 0/3 |
| Refit | 1 | 0/1 | 1/1 | 1/1 |

Both stabilizing controllers held from the refit's Walking frame 12
handoff after its left foot carried load. That branch began 0.783 seconds
after takeover. A live switch to step-bank PPO matched the archived
positions and velocities exactly and held after 1.783 seconds, with no
simulator reset at the switch. The three earlier-model states came from
a nominal left kick and Walking frames 6 and 23.

On those three states, eight rounds of 32 motor corrections per state
on GPU produced zero strict saves. The corrections act on the wide
leg and chest targets for 0.6 seconds over the frozen P1a outputs,
with the existing torque caps. CPU replay of the five finalists per
state produced seven settled landings and eight timeouts. All crossed
a training failure limit. These trials test a specific correction
budget and timing. The pilot supplies one post-step state with a
verified upright hold for future imitation data.

```powershell
python -m physical_actors.eval.handoff_post_step --step-bank build/recovery/motor-step-training-v1.json --learner build/recovery/step-imitation-seed-43/model_0.pt --learner build/recovery/step-imitation-seed-43/model_1.pt --parent build/p1a/seed-0/model_149.pt --ppo build/recovery/p1a-step-bank-seed-43/model_99.pt --output build/recovery/post-step-diagnostic.json
```
### Moving-pose-weighted pilot (seed 44)

The recovery-only correction was refit from the same frozen parent and
CPU-verified demonstrations, increasing the moving-pose step share from
12.5% to 32%. The other sample shares were kick steps 8%, in-place 10%,
settling 15%, learner corrections 35%, and quiet 0%. The 24 verified
takeovers include five moving-pose stepping demonstrations. The gate is
fully closed on 24.4% of their moving-pose sample ticks, so the bounded
head cannot reproduce those labels at those ticks. Settling examples come
from disturbed episodes, not quiet resets. Training used seed 44 and 32
minibatches per epoch; checkpoints were screened at 5, 20, and 80 epochs.

Seven-second CPU replays used a strict final foot-supported hold and
distinct validation action targets, kick headings, and upright drops:

| Checkpoint | Training actions | Validation actions | Validation kicks | Validation drops |
| --- | --- | --- | --- | --- |
| Standing parent | 2/24 (2 steps) | 3/24 (0) | 4/24 (0) | 6/48 (1) |
| Earlier correction | 6/24 (5) | 3/24 (1) | 4/24 (3) | 16/48 (7) |
| Seed 44, epoch 5 | 12/24 (5) | 11/24 (2) | 6/24 (1) | 13/48 (1) |
| Seed 44, epoch 80 | 6/24 (4) | 6/24 (2) | 9/24 (4) | 17/48 (7) |

Parentheses count holds with at least one measured load-bearing step.
Epoch 80 was selected before the action test because it retained drop
stepping and improved all three validation hold counts over the earlier
correction. On 24 new motor-driven action poses, it achieved 7 foot-only
recoveries (one with a step), versus 6 (one with a step) for the earlier
correction. The pair both held two cases; the new checkpoint alone held
five and the earlier one alone held four. This small, single-seed test
does not establish generalization. The action test is now consumed; use
new sequences for future confirmation. These upright drops are not hard
falls and do not establish bracing or get-up ability.

Artifacts: `build/amp-action-priority-44/model_80.pt`,
`build/amp-action-priority-44/evaluation.json`, and
`build/amp-action-priority-44/action-test.json`. The validation and test
panels are `build/amp-action-validation-44.json` and
`build/amp-action-test-44.json`. The local `build/` directory is ignored;
retain these files separately if the checkpoint and reports are needed.

### Expanded action and gate pilot (seed 45)

We generated 24 additional training-only action handoffs using reduced motor
target offsets and different drive durations. A three-round search, followed by
CPU replay, verified 24 takeover holds, four with load-bearing steps. Adding
these to the original 24 demonstrations raised the moving-pose step pool from
180 to 324 time samples. Quiet examples had zero sampling weight. These were
still pose-prefix demonstrations, not airborne-fall demonstrations.

In a separate experiment the correction gate had a 0.35 minimum, recorded in
the checkpoint contract; existing checkpoints retain their original gate.
The minimum reduced the moving-pose label's theoretical action RMSE floor from
0.108 to 0.063, but did not reliably improve behavior. Checkpoints were
selected and compared on the existing validation panels, using the strict
foot-only hold criterion (step counts in parentheses):

| Checkpoint | Action poses / 24 | Kicks / 24 | Upright drops / 48 |
| --- | ---: | ---: | ---: |
| Seed 44, original gate, epoch 80 | 6 (2) | 9 (4) | 17 (7) |
| Gate floor 0.35, epoch 5 | 11 (1) | 4 (0) | 14 (3) |
| Gate floor 0.35, epoch 20 | 8 (5) | 4 (4) | 8 (5) |
| Gate floor 0.35, epoch 80 | 0 (0) | 2 (1) | 7 (2) |
| Additional examples, epoch 5 | 7 (3) | 6 (1) | 9 (1) |
| Additional examples, epoch 20 | 6 (3) | 7 (1) | 2 (1) |
| Additional examples, epoch 80 | 1 (1) | 5 (0) | 12 (5) |

These are validation results from a single fit seed; neither change is a
clear overall replacement for the existing candidate. The original seed-44
checkpoint remains the comparison candidate. No new held-out test was used.
The upright drops are not tumbling falls. The training scripts, banks,
checkpoints and detailed reports are in gitignored `build/amp-gate-floor-45`,
`build/amp-extra-action-45`, and `build/amp-extra-action-timing-45.json`.

### Tilted airborne handoffs

Generate a training bank by extending an existing AMP development bank, and
generate validation starts separately. Add `--difficulty hard` to either
command for the higher drop and larger initial rotation.

```powershell
python -m physical_actors.eval.tilted_falls --split train --bank build/amp-disturbed-bank-43.json --output build/tilted-train.json
python -m physical_actors.eval.tilted_falls --split val --output build/tilted-val.json
python -m physical_actors.eval.frozen_recovery --panel build/tilted-val.json --split val --checkpoint build/amp-action-priority-44/model_80.pt --backend cpu --seconds 7 --output build/tilted-val-results.json
```

The actor starts in a rotated neutral pose above the floor with initial root
angular velocity and a horizontal kick, then falls passively until takeover.
Only the reset state is set directly. The recorded full contact snapshot
supports frozen-state replay. The live-prefix handoff viewer does not yet
replay the initial angular velocity for these panels. These samples do not
cover arbitrary action poses or a complete fall.

A seed-44 imitation pilot added 13 CPU-verified moderate tilted-fall
demonstrations to the earlier training examples. The correction search found
no strict holds on the 24 harder training starts. The following validation
counts are strict holds, with stepping holds in parentheses. All four panels
use full recorded contact observations.

| Checkpoint | Tilted / 24 | Kicks / 24 | Upright drops / 48 | Actions / 24 |
| --- | ---: | ---: | ---: | ---: |
| Existing seed 44, epoch 80 | 0 (0) | 3 (0) | 17 (7) | 10 (3) |
| Tilted pilot, epoch 5 | 0 (0) | 8 (2) | 12 (1) | 10 (3) |
| Tilted pilot, epoch 20 | 1 (1) | 6 (0) | 13 (2) | 4 (1) |
| Tilted pilot, epoch 80 | 1 (1) | 3 (1) | 15 (7) | 4 (1) |

No checkpoint improves the full validation balance: the best kick result
loses drop recoveries, while the later fits lose action recoveries. These
are validation results, not a held-out test. The pilot artifacts are in
gitignored `build/amp-tilted-imitation-46` and `build/amp-tilted-timing-46b.json`.
By default airborne stepping demonstrations share the kick-step sample pool;
the correction trainer can instead sample them separately with `--fall-weight`.

### Moving-limb fall sampling pilot

`tilted_falls --moving` extends a training bank with 24 starts using limb
positions and velocities from four training action handoffs (turn and reach),
combined with tilted roots, angular velocity and horizontal motion. The state
is initialized at reset, collision checked, and then evolves passively. These
are synthetic combinations, not complete recorded action-to-fall trajectories.
The live-prefix viewer does not restore the initial limb or root angular
velocities; evaluate these starts with the frozen-state evaluator instead.

A three-round search found six CPU-verified takeover holds among these starts
and two touchdown holds. Two seed-44 fits added the six takeover demonstrations
to the original training data, sampling their correction prefixes at 12.5%
or 25% of each batch. The remaining pools retained their relative weights;
settling samples remain shared and quiet examples have zero weight. The
following strict validation holds include stepping holds in parentheses.

| Checkpoint | Tilted / 24 | Kicks / 24 | Upright drops / 48 | Actions / 24 |
| --- | ---: | ---: | ---: | ---: |
| Existing seed 44, epoch 80 | 0 (0) | 3 (0) | 17 (7) | 10 (3) |
| Fall 12.5%, epoch 5 | 1 (0) | 5 (2) | 14 (2) | 10 (4) |
| Fall 12.5%, epoch 20 | 0 (0) | 6 (2) | 6 (5) | 6 (3) |
| Fall 12.5%, epoch 80 | 0 (0) | 5 (2) | 13 (7) | 4 (0) |
| Fall 25%, epoch 5 | 0 (0) | 7 (2) | 13 (2) | 7 (1) |
| Fall 25%, epoch 20 | 1 (1) | 4 (0) | 10 (5) | 3 (2) |
| Fall 25%, epoch 80 | 0 (0) | 8 (3) | 8 (3) | 5 (3) |

The early 12.5% fit improved kick and action stepping holds, but lost five
drop stepping holds. No fit is a clear replacement across the scenarios, and
the tilted results remain poor. These are single-seed validation results, not
an independent held-out confirmation. Reports are in gitignored
`build/amp-moving-fall-125-47`; training data and timing search are in
`build/amp-moving-falls-47.json` and `build/amp-moving-timing-47.json`.

### Separate moving-pose fall validation and expanded training starts

Moving validation starts are generated from the separate action validation
panel, with different action families and fall headings from training. The
generator checks the source split and simulator identity, records its source
hash, and checks reset collisions and post-passive joint limits. When a
combination fails, it tries another same-split source and records rejected
source indices. This produces a screened, selected panel, so its scores do
not describe the rejected starts.

```powershell
python -m physical_actors.eval.tilted_falls --split val --moving --action-panel build/amp-action-validation-contact-46.json --output build/moving-fall-validation.json
python -m physical_actors.eval.tilted_falls --split train --bank build/amp-moving-falls-47.json --moving --source-offset 4 --output build/moving-fall-expanded.json
```

The 24-case validation panel used overhead reaches, side bends and forward
strides, and rejected 13 source combinations. Under the seven-second strict
criterion, the existing seed-44 actor recovered 2/24, including one stepping
hold; the 12.5% fall-weighted epoch-5 actor also recovered 2/24, both with
stepping holds. One recovery was shared, one was unique to each actor, and
neither recovered the other 21. The result is a validation comparison, not
evidence of reliable general fall recovery.

An expanded 24-case training panel used turn, reach and single-support
transition sources, and rejected six source combinations. All its starts
were distinct from the earlier moving-fall panel. A three-round bounded
correction search verified seven takeover holds on CPU, four with steps, and
five touchdown holds. These are additional training examples; no new model
was fitted from them. The 24-case search is not proof that the other starts
are unrecoverable. Panels and reports are in gitignored
`build/amp-moving-validation-48.json`, `build/amp-moving-validation-48-results.json`,
`build/amp-moving-expanded-train-48.json` and
`build/amp-moving-expanded-timing-48.json`.
### Combined moving-fall demonstrations, seed 44

The correction trainer accepts repeated `--extra-bank` and
`--extra-timing-report` pairs. Each report must match its own bank, the
original replay settings and parent; duplicate starts are rejected. The run
records each source and its verified case IDs. We combined six previously
verified moving-fall takeovers with seven new ones, alongside 24 original
takeovers and 25 learner branches. Both fits used seed 44, the same frozen
standing parent and 5, 20 and 80 epochs, with fall sampling at 12.5% or 25%.
Quiet examples had zero training weight.

Each value below is strict holds, with holds including a load-bearing step in
parentheses. All panels use full contact snapshots and seven-second CPU
replays. These are development results, not held-out confirmation.

| Checkpoint | Moving falls /24 | Tilted falls /24 | Kicks /24 | Action poses /24 | Upright drops /48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing action model 80 | 2 (1) | 0 (0) | 3 (0) | 10 (3) | 17 (7) |
| Existing fall 12.5% model 5 | 2 (2) | 1 (0) | 5 (2) | 10 (4) | 14 (2) |
| Combined 12.5% model 5 | 1 (0) | 0 (0) | 8 (0) | 6 (2) | 13 (2) |
| Combined 12.5% model 20 | 0 (0) | 0 (0) | 4 (1) | 3 (1) | 4 (0) |
| Combined 12.5% model 80 | 3 (3) | 1 (1) | 4 (0) | 6 (4) | 11 (2) |
| Combined 25% model 5 | 1 (0) | 2 (1) | 7 (2) | 5 (1) | 9 (0) |
| Combined 25% model 20 | 2 (2) | 1 (1) | 8 (3) | 7 (3) | 8 (2) |
| Combined 25% model 80 | 2 (1) | 0 (0) | 6 (1) | 5 (2) | 13 (7) |

Models and panel reports are under `build/amp-moving-combined-125-49` and
`build/amp-moving-combined-250-49`; all five comparison reports are in the
first directory. The screened moving-fall panel excludes source states that
failed initial collision or joint-limit checks. These small, single-seed
results show a tradeoff, not reliable general recovery. No new test panel
was consumed.
