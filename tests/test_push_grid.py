from math import pi
from types import SimpleNamespace

import pytest

from physical_actors.eval import standing
from physical_actors.eval.push_grid import GRID_COLUMNS, conditions, trace_diagnostics


def test_push_conditions_use_the_actor_frame():
    from math import cos, sin

    grid = conditions()
    assert len(grid) == 41
    for name, expected in (("forward", (0, 1)), ("back", (0, -1)), ("right", (1, 0)), ("left", (-1, 0))):
        cases = [(strength, angle) for direction, strength, angle in grid if direction == name]
        assert [strength for strength, _ in cases] == [0.20, 0.25, 0.275, 0.30, 0.35]
        assert all((cos(angle), sin(angle)) == pytest.approx(expected) for _, angle in cases)


def test_push_diagnostics_require_contiguous_support_and_referenced_travel():
    np = pytest.importorskip("numpy")
    trace = np.zeros((8, 2, len(GRID_COLUMNS)))
    left_contact = GRID_COLUMNS.index("left_foot_contact")
    left_x = GRID_COLUMNS.index("left_foot_x_m")
    trace[:, :, left_contact] = [[1, 0], [1, 1], [1, 0], [0, 1], [0, 0], [1, 1], [1, 0], [1, 1]]
    trace[5:, 0, left_x] = 0.10
    trace[3:, 1, left_x] = 0.20

    result = trace_diagnostics(trace, kick_step=3, recovery_steps=2, dt=0.25)
    assert result["pre_push_quiet_supported"].tolist() == [True, False]
    assert result["estimated_post_push_steps"].tolist() == [1, 0]
    assert result["peak_post_push_touchdown_travel_m"].tolist() == pytest.approx([0.10, 0.0])
    assert result["first_supported_window_seconds"][0] == 1.0
    assert np.isnan(result["first_supported_window_seconds"][1])


def test_paired_pushes_apply_once_per_link_and_leave_the_control_unpushed(monkeypatch):
    torch = pytest.importorskip("torch")
    trials = standing.scenarios("val", 3)
    sample = {key: torch.zeros(3) for key in standing.METRICS}
    sample.update(simulation_fault=torch.zeros(3, dtype=torch.bool),
                  invalid_action=torch.zeros(3, dtype=torch.bool), pelvis_xy_m=torch.zeros(3, 2),
                  pelvis_horizontal_speed_mps=torch.zeros(3))

    class Env:
        device = "cpu"
        num_envs = 3
        n_links = 2
        max_episode_length = 5
        dt = 0.5
        cfg = SimpleNamespace(physics_dt=0.1)
        robot = SimpleNamespace(get_links_mass=lambda: torch.tensor([2., 3.]))
        previous_action = torch.zeros(3, 1)
        steps = 0

        def get_observations(self):
            return None

        def step(self, actions, *, collect_metrics):
            self.steps += 1
            done = torch.full((3,), self.steps == 5)
            return None, None, done, {"time_outs": done, "standing_metrics": sample}

    env = Env()
    applied = []

    def capture(robot, forces, ids):
        applied.append((env.steps, ids.tolist(), forces))

    monkeypatch.setattr(standing, "apply_link_forces", capture)
    standing._rollout(env, None, trials, kick=True, kick_time_seconds=0.75,
                      kick_conditions=[(0.0, 0.0), (0.0, 0.20), (pi / 2, 0.30)])
    assert len(applied) == 1
    step, ids, forces = applied[0]
    assert step == 2
    assert ids == [1, 2]
    torch.testing.assert_close(forces, torch.tensor([[[4., 0., 0.], [6., 0., 0.]],
                                                     [[0., 6., 0.], [0., 9., 0.]]]))
