"""A bounded contact-gated correction to a frozen standing policy."""

import torch
from torch import nn

from physical_actors.tasks.fall import leg_joint_indices


SETTLING_RESIDUAL_ACTOR = "physical_actors.actors.settling_residual:SettlingResidualActor"
MAX_ACTION_DELTA = 0.45
MIN_SPEED_MPS = 0.12
FULL_SPEED_MPS = 0.35


def motor_indices(contract):
    joints = contract["joints"]
    names = [joint["name"] for joint in joints]
    return leg_joint_indices(joints) + [names.index(name) for name in ("chest_x", "chest_y")]


def residual_contract(contract):
    return dict(version=1, joints=[contract["joints"][i]["name"] for i in motor_indices(contract)],
                max_clipped_action_delta=MAX_ACTION_DELTA, min_speed_mps=MIN_SPEED_MPS,
                full_speed_mps=FULL_SPEED_MPS, requires_foot_contact=True,
                previous_action="executed_clipped_action")


def observation_slice(contract, name):
    offset = 0
    for term, width, *_ in contract["obs_actor"]:
        if term == name:
            return slice(offset, offset + width)
        offset += width
    raise ValueError(f"missing actor observation: {name}")


class SettlingGate:
    def __init__(self, contract):
        self.speed = observation_slice(contract, "root_linear_velocity")
        self.feet = observation_slice(contract, "foot_contact")
        self.speed_scale = next(term[4] for term in contract["obs_actor"]
                                if term[0] == "root_linear_velocity")

    def __call__(self, obs):
        actor_obs = obs["actor"]
        speed = actor_obs[..., self.speed].norm(dim=-1) / self.speed_scale
        supported = (actor_obs[..., self.feet] > 0.5).any(dim=-1)
        return supported * ((speed - MIN_SPEED_MPS) / (FULL_SPEED_MPS - MIN_SPEED_MPS)).clamp(0, 1)


def corrected_actions(base, delta, motors, gate):
    actions = base.clone()
    actions[..., motors] += gate[..., None] * delta.clamp(-MAX_ACTION_DELTA, MAX_ACTION_DELTA)
    return actions.clamp(-1, 1)


class SettlingResidualActor(nn.Module):
    def __init__(self, base, contract):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.gate = SettlingGate(contract)
        self.motors = motor_indices(contract)
        self.head = nn.Sequential(nn.Linear(sum(term[1] for term in contract["obs_actor"]), 64),
                                  nn.ELU(), nn.Linear(64, len(self.motors)), nn.Tanh())
        with torch.no_grad():
            self.head[-2].weight.zero_()
            self.head[-2].bias.zero_()

    def delta(self, obs):
        return MAX_ACTION_DELTA * self.head(self.base.get_latent(obs))

    def forward(self, obs):
        base = self.base(obs).clamp(-1, 1)
        return corrected_actions(base, self.delta(obs), self.motors, self.gate(obs))

    def sample_with_generator(self, obs, rng, std_scale):
        mean = self.base(obs)
        self.base.distribution.update(mean)
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=rng)
        base = (mean + noise * self.base.distribution.std * std_scale).clamp(-1, 1)
        return corrected_actions(base, self.delta(obs), self.motors, self.gate(obs))
