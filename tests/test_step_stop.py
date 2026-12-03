import pytest

from physical_actors.eval.standing import check_contract
from physical_actors.tasks.step_stop import StepTracker, command_contract
from physical_actors.tasks.standing import StandingConfig
from physical_actors.train.standing import train


def test_step_schedule_leaves_full_stop_window():
    schedule = command_contract(1 / 60, 318)
    assert schedule["start_steps"] == (102, 138)
    assert schedule["move_duration_steps"] == (72, 72)
    assert schedule["after_cue_steps"] == 108
    with pytest.raises(ValueError, match="full cue and stop window"):
        command_contract(1 / 60, 317)


def test_legacy_step_checkpoint_can_be_replayed():
    schedule = command_contract(1 / 60, 318)
    current = {"task": {"num_envs": 2, "episode_seconds": 5.3, "step_and_stop": True}, "locomotion": schedule}
    legacy = {**current, "locomotion": {**schedule, "version": 1}}
    check_contract(current, legacy)
    legacy["locomotion"]["travel_m"] = 0.13
    with pytest.raises(ValueError, match="standing contract"):
        check_contract(current, legacy)


def test_step_training_rejects_perturbed_starts(tmp_path):
    config = StandingConfig(forward_commands=True, step_and_stop=True, perturbed_starts=True)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="step-and-stop training requires nominal starts"):
        train(output, env_cfg=config, backend="cpu", iterations=1, steps=24)
    assert not output.exists()


def test_step_requires_supported_swing_and_continuous_landing_load():
    torch = pytest.importorskip("torch")
    tracker = StepTracker(torch.zeros(1), 2, 1 / 60)

    def update(clearance, left_contact, right_contact, *, advance=0.16, onset=False, cue=True, load=0.6):
        return tracker.update(
            onset=torch.tensor([onset, onset]), window=torch.tensor([True, True]), cue=torch.tensor([cue, cue]),
            forward=torch.tensor([[advance, 0.0], [advance, 0.0]]),
            lowest=torch.tensor([[clearance, 0.0], [clearance, 0.0]]),
            contact=torch.tensor([[left_contact, right_contact], [left_contact, False]]),
            load=torch.full((2, 2), load), quiet=torch.tensor([True, False]),
        )

    update(0.0, True, True, advance=0, onset=True)
    progress = 0.0
    for _ in range(5):
        progress += float(update(0.024, False, True)["step_progress"][0])
    assert progress == pytest.approx(1.0)
    # The sole descends below the clearance threshold before contacting the floor.
    update(0.001, False, True)
    assert update(0.0, True, True)["step_touchdown"].tolist() == [True, False]
    for _ in range(4):
        assert not update(0.0, True, True)["step_loaded"].any()
    update(0.0, True, True, load=0.19)
    for _ in range(5):
        assert not update(0.0, True, True)["step_loaded"].any()
    result = update(0.0, True, True, cue=False)
    assert result["step_loaded"].tolist() == [True, False]
    assert result["step_stop"].tolist() == [True, False]
    assert not update(0.0, True, True, cue=False)["step_loaded"].any()
    tracker.reset(torch.tensor([1]))
    assert tracker.landings.tolist() == [[1, 0], [0, 0]]
    assert tracker.loaded.tolist() == [[True, False], [False, False]]
    tracker.reset(torch.tensor([0]))
    assert not tracker.loaded.any()
    assert not tracker.landings.any()
    assert not tracker.best_progress.any()


@pytest.mark.parametrize("lift_when", ["before", "during", "after"])
def test_step_must_lift_on_cue_but_can_land_after(lift_when):
    torch = pytest.importorskip("torch")
    tracker = StepTracker(torch.zeros(1), 1, 1 / 60)

    def update(*, window, cue=False, onset=False, lifted=False, advance=0.0):
        return tracker.update(
            onset=torch.tensor([onset]), window=torch.tensor([window]), cue=torch.tensor([cue]),
            forward=torch.tensor([[advance, 0.0]]), lowest=torch.tensor([[0.024 if lifted else 0.0, 0.0]]),
            contact=torch.tensor([[not lifted, True]]), load=torch.full((1, 2), 0.6),
            quiet=torch.tensor([not lifted]),
        )

    update(window=False)
    if lift_when == "before":
        update(window=False, lifted=True)
    update(window=True, cue=True, onset=True, lifted=lift_when == "before")
    for _ in range(5):
        update(window=True, cue=lift_when != "after", lifted=True, advance=0.16)
    expected = lift_when == "during"
    assert update(window=True, advance=0.16)["step_touchdown"].item() == expected
    for _ in range(5):
        result = update(window=True, advance=0.16)
    assert tracker.landings.tolist() == [[1, 0]]
    assert tracker.loaded.tolist() == [[True, False]]
    assert tracker.first_started_on_cue.item() == expected
    assert result["step_loaded"].item() == expected
    assert result["step_stop"].item() == expected
    tracker.reset(torch.tensor([0]))
    assert not tracker.first_started_on_cue.any()
    assert not tracker.swing_on_cue.any()
    assert not tracker.previous_contact.any()


@pytest.mark.parametrize("first_loaded", [False, True])
def test_second_landing_cannot_complete_or_keep_stop_reward(first_loaded):
    torch = pytest.importorskip("torch")
    tracker = StepTracker(torch.zeros(1), 1, 1 / 60)

    def update(advance, *, lifted=False, cue=True, onset=False):
        return tracker.update(
            onset=torch.tensor([onset]), window=torch.tensor([True]), cue=torch.tensor([cue]),
            forward=torch.tensor([[advance, 0.0]]), lowest=torch.tensor([[0.024 if lifted else 0.0, 0.0]]),
            contact=torch.tensor([[not lifted, True]]), load=torch.full((1, 2), 0.6),
            quiet=torch.tensor([not lifted]),
        )

    update(0.0, onset=True)
    for _ in range(5):
        update(0.16, lifted=True)
    assert update(0.16)["step_touchdown"].item()
    if first_loaded:
        for _ in range(5):
            result = update(0.16, cue=False)
        assert result["step_stop"].item()
    for _ in range(5):
        update(0.28, lifted=True, cue=not first_loaded)
    assert not update(0.28, cue=False)["step_touchdown"].item()
    for _ in range(6):
        result = update(0.28, cue=False)
        assert not result["step_loaded"].item()
        assert not result["step_stop"].item()
    assert tracker.landings.tolist() == [[2, 0]]
    assert tracker.loaded.tolist() == [[first_loaded, False]]
