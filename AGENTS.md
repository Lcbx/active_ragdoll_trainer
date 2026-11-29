# AGENTS.md

## Project

Build a Python training module for physical actors using Genesis World,
RSL-RL and PyTorch. The first actor is a humanoid. Read
[active_ragdolls.md](active_ragdolls.md) for the design, implementation order,
evaluation protocol and current status. Its numerical settings are starting
points, not validated results.

The supplied visual rig and clips are in [scenes/resources](scenes/resources).
The current humanoid asset inspection, provisional rig and simulation probe are
documented in [physical_actors/actors/humanoid/README.md](physical_actors/actors/humanoid/README.md).
Do not assume that a visual skeleton is a validated physical model.

## Navigation

- Use [tools/module_inspection.py](tools/module_inspection.py) to discover
  Python APIs; its [guide](tools/module_inspection.md) describes its options.
  It imports target modules and runs their top-level code.
- The neighboring `../graaal` repository contains earlier experiments that may
  inform this work. Treat them as references, not dependencies or evidence that
  the current rig and policies are validated.
- Keep optional simulator and training imports out of package initialization so
  asset and rig utilities can run without those backends.

## Architecture and ground rules

- Follow the module boundaries in the plan: actor definitions, environments,
  tasks, training, evaluation and optional animation references. Introduce
  abstractions when needed; keep low-level utilities usable independently.
- Use actor semantic names and an explicit ordered contract rather than hard-coded
  simulator indices. Record coordinate frames, units, action and observation
  ordering, scales, rig identity and relevant configuration with checkpoints.
- The root is free and motors physically drive the joints during rollouts. State
  setting is appropriate for resets and initialization, not for moving an actor
  through a rollout. Autonomous evaluation has no reference phase, scripted
  steps, root assistance or advance knowledge of disturbances.
- Reset only selected environments and clear their associated control and
  episode state. Distinguish failure termination from time-limit truncation.
- Keep training and validation/test scenarios separate. Record seeds, versions,
  budgets and meaningful per-term metrics; assess behavior and held-out outcomes,
  not reward alone. A smoke run is an integration check, not evidence of a skill.
- Validate joint signs, motor caps, contacts, geometry and reset behavior before
  relying on them. Do not call sampled contact force an impact impulse without
  validating the measurement and integration.
- Preserve existing user work and assets. Update the plan or local documentation
  when implementation status or a material limitation changes.

## Code style

- Follow the style of the file being changed; keep code clear and focused.
- Prefer composition and simple functions over unnecessary class hierarchies.
  Use vectorized NumPy or PyTorch operations for batched data.
- Retain existing names and comments unless a change requires otherwise. Add
  concise comments where they explain behavior or a non-obvious constraint.

## Validation

- Run focused tests for changed behavior, then relevant broader checks. The
  current suite can be run with `python -m pytest tests -q -p no:cacheprovider`.
- Inspect the supplied assets with
  `python -m physical_actors.actors.humanoid.assets` and exercise the provisional
  simulator integration with `python -m physical_actors.actors.humanoid.smoke`.
  The humanoid README describes writable cache settings needed in this sandbox.
- Verify the installed Genesis and RSL-RL APIs when integrating them; do not
  assume a different release has the same interfaces. Report unavailable or
  skipped tests and simulator limitations accurately.
