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
as `per_trial_v2`. The seed 0 results below predate that protocol.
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

#### Seed 0 validation

The first run warm-started from P1a seed 0 and completed 510 PPO updates
(100,270,080 environment steps). Each reported cell uses 1,000 paired
validation trials for its scenario. The P1a starting policy also survived
1,000 of 1,000 nominal 20-second trials.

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
