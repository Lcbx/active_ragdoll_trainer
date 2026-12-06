from types import SimpleNamespace

import torch

from physical_actors.eval.handoff_friction import loaded_sole_speed


def test_loaded_sole_speed_uses_contact_point_velocity_and_masks_unloaded_contacts():
    # The first contact is a stationary pivot. The second slides at 1 m/s and
    # bears one quarter of the vertical load. A padded slot must not contribute.
    contacts = dict(
        link_a=torch.tensor([[10, 0, 10, 11]]),
        link_b=torch.tensor([[0, 10, 0, 0]]),
        valid_mask=torch.tensor([[True, True, False, True]]),
        position=torch.tensor([[[0., 0., -1.], [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]]]),
        force_a=torch.tensor([[[0., 0., 60.], [0., 0., -20.], [0., 0., 1000.], [0., 0., 10.]]]),
    )
    contacts["force_b"] = -contacts["force_a"]
    robot = SimpleNamespace(
        link_start=10, get_contacts=lambda **_: contacts,
        get_links_pos=lambda _: torch.zeros((1, 2, 3)),
        get_links_vel=lambda _: torch.tensor([[[1., 0., 0.], [1., 0., 0.]]]),
        get_links_ang=lambda _: torch.tensor([[[0., 1., 0.], [0., 0., 0.]]]),
    )
    env = SimpleNamespace(robot=robot, feet=[0, 1], device="cpu", ground=None, weight_n=100)
    speed, loaded = loaded_sole_speed(env, torch.tensor([[[0., 0., 80.], [0., 0., 10.]]]))
    torch.testing.assert_close(speed, torch.tensor([[0.25, 0.]]))
    assert loaded.tolist() == [[True, False]]
