from copy import deepcopy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
TensorDict = pytest.importorskip("tensordict").TensorDict

from physical_actors.actors.humanoid.amp import AMP_RIG
from physical_actors.actors.recovery_correction import RECOVERY_CORRECTION_ACTOR, RecoveryCorrectionActor, correction_contract
from physical_actors.checkpoints import Checkpoint
from physical_actors.eval.standing import standing_actor
from physical_actors.train.recovery_correction import SAMPLE_MIX, extra_sources, sampling, saved_branches
from physical_actors.train.recovery_takeover import demonstration_group
from physical_actors.train.standing import ppo_config


def fixture_inputs():
    contract = dict(
        actor=AMP_RIG, action={"mode": "directional_offset_from_neutral"}, contract_version=1,
        task=dict(num_envs=3, episode_seconds=7.),
        joints=[dict(name=name, body=name) for name in ("chest_x", "chest_y", "upper_arm")],
        obs_actor=[["gravity_direction", 3, "root", "unit vector", 1.],
                   ["root_angular_velocity", 3, "root", "rad/s", .25],
                   ["root_linear_velocity", 3, "root", "m/s", 2.]],
        obs_recovery=[["mean_upward_foot_load", 2, "world", "body weights", 1.]],
        obs_limbs=dict(terms=[["point_velocity", 3, "pelvis yaw", "m/s", 1.]]),
    )
    obs = TensorDict(dict(
        actor=torch.tensor([[0., 0., -1., 0., 0., 1., 0., 0., 0.],
                            [0., 0., -1., 0., 0., 0., .7, 0., 0.],
                            [0., 0., -1., 0., 0., 0., .3, 0., 0.]]),
        recovery=torch.tensor([[.4, .6], [.0, .0], [.1, 0.]]), limbs=torch.zeros(3, 3)), batch_size=[3])
    return contract, obs


def test_recovery_correction_loads_with_frozen_base_and_observation_gate():
    MLPModel = pytest.importorskip("rsl_rl.models").MLPModel
    contract, obs = fixture_inputs()
    ppo = ppo_config(24)
    config = ppo["actor"].copy()
    config.pop("class_name")
    base = MLPModel(obs, ppo["obs_groups"], "actor", 3, **config).eval()
    base.update_normalization(obs)
    correction = RecoveryCorrectionActor(base, contract)
    torch.testing.assert_close(correction.gate(obs), torch.tensor([0., 1., 0.]), rtol=0, atol=0)
    torch.testing.assert_close(correction(obs), base(obs).clamp(-1, 1), rtol=0, atol=0)
    assert all(not parameter.requires_grad for parameter in base.parameters())
    with torch.no_grad():
        correction.head[-2].bias.fill_(2.)

    ppo = deepcopy(ppo)
    ppo["actor"]["class_name"] = RECOVERY_CORRECTION_ACTOR
    ppo["obs_groups"]["actor"].extend(("recovery", "limbs"))
    versions = {"genesis-world": "test", "rsl-rl-lib": "test"}
    state = dict(identity=dict(versions=versions, ppo=ppo), actor_state_dict=correction.state_dict())
    env = SimpleNamespace(contract=contract, cfg=SimpleNamespace(forward_commands=False),
                          get_observations=lambda: obs, num_actions=3, device="cpu")
    recorded = contract | dict(recovery_correction=correction_contract(contract))
    restored = standing_actor(env, Checkpoint(None, state, recorded), versions, scenario_override=False)
    expected = base(obs).clamp(-1, 1)
    expected[1, :2] = (expected[1, :2] + .45 * torch.tanh(torch.tensor(2.))).clamp(-1, 1)
    torch.testing.assert_close(restored(obs), expected)
    recorded["recovery_correction"] = correction_contract(recorded | {"recovery_correction": {"gate_floor": .35}})
    restored_floor = standing_actor(env, Checkpoint(None, state, recorded), versions, scenario_override=False)
    assert restored_floor.gate.floor == .35
    recorded = deepcopy(recorded)
    recorded["recovery_correction"]["head_hidden"] = 512
    with pytest.raises(ValueError, match="recovery correction does not match"):
        standing_actor(env, Checkpoint(None, state, recorded), versions, scenario_override=False)


def test_saved_learner_branches_must_match_the_training_panel():
    start = dict(passive_steps=8)
    score = dict(outcome="foot_only_recovery", crossed_training_failure_limit=False, load_bearing_steps=[])
    row = dict(id=19, branch_control=6, selected=0, finalists=[score], knots=[], phase="before_transfer")
    report = dict(split="train", cases=[19], branches=[row])
    cases = [dict(id=19, start=start)]
    rows, _, _ = saved_branches(report, cases, dt=1 / 60, seconds=7.)
    assert rows == [dict(id=19, branch_control=6, passive_steps=8, phase="before_transfer")]
    row["id"] = 20
    with pytest.raises(ValueError, match="distinct CPU-verified learner branches"):
        saved_branches(report, cases, dt=1 / 60, seconds=7.)


def test_fall_sampling_preserves_legacy_and_zero_quiet():
    names, weights = sampling(0.)
    assert weights == SAMPLE_MIX
    names, weights = sampling(.2)
    assert dict(zip(names, weights, strict=True))["falls"] == .2
    assert dict(zip(names, weights, strict=True))["quiet"] == 0.
    assert sum(weights) == pytest.approx(1.)
    with pytest.raises(ValueError, match="fall weight"):
        sampling(1.)
    with pytest.raises(ValueError, match="at least one"):
        sampling(.001)
    assert demonstration_group("air_to_ground", True, split_falls=True) == 3
    assert demonstration_group("air_to_ground", False, split_falls=True) == 3
    assert demonstration_group("off_balance", True, split_falls=True) == 0
    assert demonstration_group("action_pose", True, split_falls=True) == 1
    assert demonstration_group("air_to_ground", True) == 0


def test_extra_sources_validate_each_bank_and_reject_duplicate_starts(monkeypatch):
    import physical_actors.train.recovery_correction as module

    timing = dict(versions={}, joints=[], seconds=7, search={"seed": 1})
    banks = {"bank1": {"start": dict(family="air_to_ground", value=1)},
             "bank2": {"start": dict(family="air_to_ground", value=2)}}
    reports = {"report1": timing | {"bank_hash": "bank1"}, "report2": timing | {"bank_hash": "bank2"}}
    monkeypatch.setattr(module, "snapshot", lambda path: ((banks | reports)[path], {"sha256": path}))

    def verified(report, bank, bank_hash, parent_hash):
        if report["bank_hash"] != bank_hash or parent_hash != "parent":
            raise ValueError("wrong bank")
        return [dict(id=0, start=bank["start"])]

    monkeypatch.setattr(module, "training_examples", verified)
    sources = extra_sources(["bank1", "bank2"], ["report1", "report2"], timing, "parent", [])
    assert [source[1]["sha256"] for source in sources] == ["bank1", "bank2"]
    with pytest.raises(ValueError, match="supplied together"):
        extra_sources(["bank1", "bank2"], ["report1"], timing, "parent", [])
    with pytest.raises(ValueError, match="wrong bank"):
        extra_sources(["bank1", "bank2"], ["report1", "report1"], timing, "parent", [])
    with pytest.raises(ValueError, match="duplicate"):
        extra_sources(["bank1", "bank1"], ["report1", "report1"], timing, "parent", [])
    reports["report2"] = reports["report2"] | {"seconds": 8}
    with pytest.raises(ValueError, match="replay configuration"):
        extra_sources(["bank1", "bank2"], ["report1", "report2"], timing, "parent", [])


def test_gate_floor_is_recorded_and_restored():
    contract, obs = fixture_inputs()
    contract["recovery_correction"] = correction_contract(contract | {"recovery_correction": {"gate_floor": .35}})
    assert contract["recovery_correction"]["version"] == 2
    assert contract["recovery_correction"]["gate_floor"] == .35
    from physical_actors.actors.recovery_correction import RecoveryGate
    torch.testing.assert_close(RecoveryGate(contract)(obs), torch.tensor([.35, 1., .35]))
    with pytest.raises(ValueError, match="gate floor"):
        correction_contract(contract | {"recovery_correction": {"gate_floor": 1.}})
