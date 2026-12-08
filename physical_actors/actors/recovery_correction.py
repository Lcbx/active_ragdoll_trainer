"""A proprioceptive recovery correction over the frozen AMP standing actor."""

from math import radians, sin

import torch

from physical_actors.actors.settling_residual import SettlingResidualActor, observation_slice, residual_contract
from physical_actors.tasks.recovery import ACTOR_OBSERVATION_GROUPS, SUPPORT_BW


RECOVERY_CORRECTION_ACTOR = "physical_actors.actors.recovery_correction:RecoveryCorrectionActor"
HIDDEN = 128
SUPPORTED_SPEED = (0.16, 0.31)
UNLOADED_SPEED = (0.10, 0.25)
TILT_RATE = (0.65, 1.65)
TILT_DEGREES = (7., 20.)


def correction_contract(contract):
    residual = residual_contract(contract)
    floor = contract.get("recovery_correction", {}).get("gate_floor", 0.)
    if not isinstance(floor, (int, float)) or not 0 <= floor < 1:
        raise ValueError("recovery correction gate floor must be in [0, 1)")
    result = dict(version=1, joints=residual["joints"], max_clipped_action_delta=residual["max_clipped_action_delta"],
                previous_action=residual["previous_action"], base_groups=["actor"], head_hidden=HIDDEN,
                head_activation="ELU", extra_groups=list(ACTOR_OBSERVATION_GROUPS),
                supported_speed_mps=list(SUPPORTED_SPEED), unloaded_speed_mps=list(UNLOADED_SPEED),
                loaded_foot_threshold_bw=SUPPORT_BW, root_tilt_rate_rad_s=list(TILT_RATE),
                root_tilt_deg=list(TILT_DEGREES), gate="max of speed, tilt rate and tilt ramps")
    if floor:
        result.update(version=2, gate_floor=float(floor))
    return result


def ramp(value, bounds):
    lower, upper = bounds
    return ((value - lower) / (upper - lower)).clamp(0, 1)


class RecoveryGate:
    def __init__(self, contract):
        self.linear = observation_slice(contract, "root_linear_velocity")
        self.angular = observation_slice(contract, "root_angular_velocity")
        self.gravity = observation_slice(contract, "gravity_direction")
        self.loads = observation_slice(contract, "mean_upward_foot_load", "obs_recovery")
        scales = {term[0]: term[4] for term in contract["obs_actor"]}
        self.linear_scale = scales["root_linear_velocity"]
        self.angular_scale = scales["root_angular_velocity"]
        self.tilt_chord = tuple(2 * sin(radians(angle) / 2) for angle in TILT_DEGREES)
        self.floor = correction_contract(contract).get("gate_floor", 0.)

    def __call__(self, obs):
        features = obs["actor"]
        gravity = features[..., self.gravity]
        speed = features[..., self.linear].norm(dim=-1) / self.linear_scale
        tilt_rate = torch.linalg.cross(features[..., self.angular], gravity).norm(dim=-1) / self.angular_scale
        tilt = (2 * (1 + gravity[..., 2])).clamp_min(0).sqrt()
        # Fade between the speed ramps as the stronger foot takes load.
        support = (obs["recovery"][..., self.loads].amax(dim=-1) / SUPPORT_BW).clamp(0, 1)
        motion = ramp(speed, UNLOADED_SPEED).lerp(ramp(speed, SUPPORTED_SPEED), support)
        gate = torch.maximum(motion, torch.maximum(ramp(tilt_rate, TILT_RATE), ramp(tilt, self.tilt_chord)))
        return gate.clamp_min(self.floor)


class RecoveryCorrectionActor(SettlingResidualActor):
    def __init__(self, base, contract):
        extra_width = sum(term[1] for term in (*contract["obs_recovery"], *contract["obs_limbs"]["terms"]))
        super().__init__(base, contract, gate=RecoveryGate(contract), extra_groups=tuple(ACTOR_OBSERVATION_GROUPS),
                         extra_width=extra_width, hidden=HIDDEN)
