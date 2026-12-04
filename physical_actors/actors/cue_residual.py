"""An RSL-RL actor that learns a correction only during a forward cue."""

import torch
from rsl_rl.models import MLPModel
from rsl_rl.utils import unpad_trajectories

from physical_actors.tasks.locomotion import VELOCITY_COMMAND_OBSERVATION


CUE_RESIDUAL_ACTOR = "physical_actors.actors.cue_residual:CueResidualActor"


def cue_command_start(contract):
    terms = contract["obs_actor"]
    index = terms.index(VELOCITY_COMMAND_OBSERVATION)
    return sum(term[1] for term in terms[:index])


class CueResidualActor(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, *, command_start, distribution_cfg,
                 freeze_residual_normalization=False, **model_cfg):
        super().__init__(obs, obs_groups, obs_set, output_dim, distribution_cfg=distribution_cfg, **model_cfg)
        self.command_start = command_start
        self.freeze_residual_normalization = freeze_residual_normalization
        self.base = MLPModel(obs, obs_groups, obs_set, output_dim, **model_cfg).requires_grad_(False)
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()

    def update_normalization(self, obs):
        if not self.freeze_residual_normalization:
            super().update_normalization(obs)

    def _mean_and_cue(self, obs):
        actor_obs = obs["actor"]
        command = actor_obs[..., self.command_start:self.command_start + 3]
        cue = command[..., 1] > 0
        base_obs = obs.copy()
        base_obs["actor"] = actor_obs.clone()
        base_obs["actor"][..., self.command_start:self.command_start + 3] = 0
        with torch.no_grad():
            base = self.base(base_obs)
        delta = self.mlp(self.get_latent(obs))
        return torch.where(cue[..., None], base + delta, base), cue

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        if masks is not None:
            obs = unpad_trajectories(obs, masks)
        mean, cue = self._mean_and_cue(obs)
        if stochastic_output:
            self._cue = cue
            self.distribution.update(mean)
            return torch.where(cue[..., None], self.distribution.sample(), mean)
        return mean

    def sample_with_generator(self, obs, rng, std_scale):
        mean, cue = self._mean_and_cue(obs)
        self.distribution.update(mean)
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=rng)
        return torch.where(cue[..., None], mean + noise * (self.distribution.std * std_scale), mean)

    def get_output_log_prob(self, outputs):
        return torch.where(self._cue, super().get_output_log_prob(outputs), 0)

    @property
    def output_entropy(self):
        return torch.where(self._cue, super().output_entropy, 0)

    @property
    def output_distribution_params(self):
        mean, std = super().output_distribution_params
        # Fixed parameters give deterministic rows zero PPO KL between updates.
        return torch.where(self._cue[..., None], mean, 0), torch.where(self._cue[..., None], std, 1)

    def as_jit(self):
        raise NotImplementedError("use the complete cue-residual checkpoint for inference")

    def as_onnx(self):
        raise NotImplementedError("use the complete cue-residual checkpoint for inference")
