# Dummy asset inspection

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

## Provisional physical model

`python -m physical_actors.actors.humanoid.rig build/humanoid_v0` writes MJCF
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

`python -m physical_actors.actors.humanoid.smoke --backend cpu` creates two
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

`python -m physical_actors.actors.humanoid.motor_probe --backend cpu` measures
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
It stops when at least 99% survive 10 seconds, mean torso tilt is below 5
degrees, sampled motor saturation is below 1%, and no simulator faults or
invalid actions occur. The checkpoint reports and `outcome.json` record
whether the cap or the validation gate ended the run.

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

## Live standing scene

Open the native Genesis viewer with the humanoid and floor collision shapes.
The first command plays the zero-action baseline. The others load a checkpoint
or the controller and selected trial from a standing evaluation report.

```powershell
python -m physical_actors.view.scene --scenario nominal
python -m physical_actors.view.scene --scenario kick --checkpoint build/p1a/seed-0/model_149.pt --seed 1000000
python -m physical_actors.view.scene --report build/p1b/nominal-reset-pilot/mixed/val-kick.json --seed 1000000
```

The window starts paused. Use **Space** to play or pause, **.** to advance one
control interval, **R** to restart the current seed, and **N** for the next
seed. Drag to orbit and scroll to zoom. The title shows simulated time and the
outcome. A kick arrow marks where the disturbance was applied and points in
its direction. After termination the scene holds the final pose. Use
`--ankle-feedback` for the ankle baseline or `--backend gpu` for GPU physics.

Launching from a report starts a new single-environment rollout on CPU by
default. Observation noise uses the report row's original split seed and slot,
including on restart. The outcome can differ from the saved batch, especially
when using a different backend or when the policy samples actions. To use the
trained policy, make its checkpoint and adjacent `contract.json` available.
