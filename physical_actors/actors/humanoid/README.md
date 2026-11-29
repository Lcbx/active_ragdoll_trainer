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
