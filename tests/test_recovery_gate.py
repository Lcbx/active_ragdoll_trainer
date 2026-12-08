import numpy as np

from physical_actors.eval.recovery_gate import TouchdownGate


def test_touchdown_gate_requires_travel_and_consecutive_supported_clearance():
    positions = np.zeros((4, 2, 2))
    gate = TouchdownGate(positions, physics_dt=1 / 120)
    clearance = np.tile([0.03, 0.0], (4, 1))
    loads = np.tile([0.0, 0.5], (4, 1))
    contact = loads > 0
    for tick in range(gate.clear_ticks):
        loads[1, 1] = 0.5 if tick % 2 == 0 else 0
        assert not gate.sample(positions, clearance, loads, contact).any()

    positions[[0, 1, 3], 0, 0] = 0.15
    contact[:3, 0] = True
    np.testing.assert_array_equal(gate.sample(positions, clearance, loads, contact)[:, 0],
                                  [True, False, False, False])

    # Continued travel after contact cannot turn a landing in place into a step.
    positions[2, 0, 0] = 0.15
    contact[3, 0] = True
    np.testing.assert_array_equal(gate.sample(positions, clearance, loads, contact)[:, 0],
                                  [False, False, False, True])
