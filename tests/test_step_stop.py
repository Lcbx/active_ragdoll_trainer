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
    two = command_contract(1 / 60, 390, steps=2)
    assert two["start_steps"] == schedule["start_steps"]
    assert two["move_duration_steps"] == (144, 144)
    assert two["required_steps"] == 2
    with pytest.raises(ValueError, match="full cue and stop window"):
        command_contract(1 / 60, 389, steps=2)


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


def test_two_step_training_rejects_standing_validation(tmp_path):
    config = StandingConfig(forward_commands=True, step_and_stop=True, two_step=True, episode_seconds=6.5)
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="paired step-and-stop evaluator"):
        train(output, env_cfg=config, backend="cpu", iterations=1, steps=24, validate_every=1)
    assert not output.exists()


@pytest.mark.parametrize("freeze_normalization", [False, True])
def test_cue_residual_preserves_frozen_standing_actions_and_masks_ppo(tmp_path, freeze_normalization):
    torch = pytest.importorskip("torch")
    pytest.importorskip("rsl_rl")
    from tensordict import TensorDict

    from physical_actors.actors.cue_residual import CueResidualActor
    from physical_actors.eval.standing import _sampled_policy

    commands = torch.tensor([[0.7, 0, -0.5], [0, 0.3, 0], [0, 0, 0]])
    inputs = torch.cat((torch.randn(3, 2), commands, torch.randn(3, 1)), dim=-1)
    obs = TensorDict({"actor": inputs}, batch_size=[3])
    base_inputs = inputs.clone()
    base_inputs[:, 2:5] = 0
    base_obs = TensorDict({"actor": base_inputs}, batch_size=[3])
    args = (obs, {"actor": ["actor"]}, "actor", 2)
    cfg = dict(command_start=2, hidden_dims=[8], obs_normalization=True,
               freeze_residual_normalization=freeze_normalization,
               distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3})
    actor = CueResidualActor(*args, **cfg)
    base = actor.base(base_obs)
    assert torch.equal(actor(obs), base)
    assert torch.equal(obs["actor"][:, 2:5], commands)
    before = {key: value.clone() for key, value in actor.base.state_dict().items()}
    count = actor.obs_normalizer.count.clone()
    actor.update_normalization(obs)
    assert torch.equal(actor.obs_normalizer.count, count) == freeze_normalization
    with torch.no_grad():
        actor.mlp[-1].bias.fill_(0.25)
    active = torch.tensor([False, True, False])
    off = ~active
    assert torch.equal(actor(obs)[off], base[off])
    torch.testing.assert_close(actor(obs)[active], base[active] + 0.25)
    actions = actor(obs, stochastic_output=True)
    assert torch.equal(actions[off], base[off])
    log_prob = actor.get_output_log_prob(actions)
    assert (log_prob[off] == 0).all()
    assert (actor.output_entropy[off] == 0).all()
    old_params = tuple(value.detach() for value in actor.output_distribution_params)
    (-log_prob.mean() - actor.output_entropy.mean()).backward()
    assert all(parameter.grad is None for parameter in actor.base.parameters())
    assert all(torch.equal(value, before[key]) for key, value in actor.base.state_dict().items())
    assert actor.distribution.std_param.grad is not None
    with torch.no_grad():
        actor.mlp[-1].bias.add_(0.1)
        actor(obs, stochastic_output=True)
        kl = actor.get_kl_divergence(old_params, actor.output_distribution_params)
        assert (kl[off] == 0).all()
        assert (kl[active] > 0).all()
    path = tmp_path / "actor.pt"
    torch.save(actor.state_dict(), path)
    restored = CueResidualActor(*args, **cfg)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert torch.equal(restored(obs), actor(obs))
    sampled = _sampled_policy(restored, "cpu", seed=7)(obs)
    assert torch.equal(sampled[off], base[off])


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


@pytest.mark.parametrize("second", ["alternating", "same_foot", "after_cue", "no_first_load", "short_travel"])
def test_two_step_completion_requires_two_cued_alternating_loaded_steps(second):
    torch = pytest.importorskip("torch")
    tracker = StepTracker(torch.zeros(1), 2, 1 / 60, steps=2)
    position = [0.0, 0.0]

    def update(*, lift=None, cue=True, onset=False, load=0.6):
        return tracker.update(
            onset=torch.tensor([onset] * 2), window=torch.ones(2, dtype=torch.bool),
            cue=torch.tensor([cue] * 2), forward=torch.tensor([position] * 2),
            lowest=torch.tensor([[0.024 if lift in (i, "both") else 0.0 for i in range(2)]] * 2),
            contact=torch.tensor([[lift not in (i, "both") for i in range(2)]] * 2),
            load=torch.full((2, 2), load), quiet=torch.tensor([lift is None] * 2),
        )

    update(onset=True)
    for _ in range(5):
        update(lift=0)
    position[0] = 0.16
    assert update()["step_touchdown"].all()
    first_load = 0.0 if second == "no_first_load" else 0.6
    for _ in range(5):
        result = update(load=first_load)
    assert result["step_loaded"][0].item() == bool(first_load)
    foot = 0 if second == "same_foot" else 1
    if second == "short_travel":
        position[1] = 0.20
        update()
    for _ in range(5):
        result = update(lift=foot, cue=second != "after_cue", load=first_load)
        if second == "same_foot":
            assert not result["step_progress"].any()
    position[foot] = 0.30
    expected = second == "alternating"
    assert update(cue=False)["step_touchdown"][0].item() == expected
    for _ in range(5):
        result = update(cue=False)
    assert result["step_loaded"][0].item() == expected
    assert result["step_stop"][0].item() == expected
    assert tracker.landings[0].sum().item() == (1 if second == "short_travel" else 2)

    tracker.reset(torch.tensor([0]))
    assert tracker.second_started_on_cue.tolist() == [False, expected]
    assert not tracker.landing_origin[0].any()
    if expected:
        # Both feet lose contact, then the trailing foot supports a vertical lift of the leader.
        update(lift="both", cue=False)
        for _ in range(5):
            update(lift=1, cue=False)
        assert update(cue=False)["step_stop"].tolist() == [False, True]
        assert tracker.landings[1].tolist() == [1, 1]

        for _ in range(5):
            update(lift=0, cue=False)
        position[0] = 0.42
        assert not update(cue=False)["step_stop"].any()
        assert tracker.landings[1].tolist() == [2, 1]
