import pytest

from physical_actors.actors.humanoid.motor_probe import probe_targets, settling_times


def test_probe_targets_respect_asymmetric_limits_and_neutral():
    joints = [{"name": "knee", "limits": (-0.09, 2.35), "neutral": 0.0},
              {"name": "offset", "limits": (-1.0, 1.0), "neutral": 0.9}]
    targets = probe_targets(joints, 0.2)
    assert targets[0] == pytest.approx((-0.07, 0.2))
    assert targets[1] == pytest.approx((-0.2, 0.08))


def test_probe_targets_reject_invalid_requests():
    joint = {"name": "restricted", "limits": (0.0, 1.0), "neutral": 0.0}
    with pytest.raises(ValueError, match="both sides"):
        probe_targets([joint], 0.2)
    with pytest.raises(ValueError, match="magnitude"):
        probe_targets([joint], 0)


def test_settling_time_requires_remaining_inside_band():
    samples = [[0.6, 0.7, 1.0], [0.99, 1.1, 1.0], [1.1, 1.0, 1.0], [1.0, 1.1, 1.0]]
    assert settling_times(samples, 0.1) == [0.4, None, 0.1]
