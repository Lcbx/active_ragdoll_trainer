"""Short forward cue with a supported step and stop on flat ground."""

from math import ceil, floor


START_S = (1.7, 2.3)
CUE_S = 1.2
AFTER_CUE_S = 1.8
SPEED_MPS = 0.30
QUIET_FRACTION = 0.25
CLEARANCE_M = 0.005
LIFT_M = 0.02
CLEAR_S = 5 / 60
TRAVEL_M = 0.12
LEAD_M = 0.08
RETAIN_M = 0.10
LOAD_BW = 0.20
LOAD_S = 0.10
QUIET_S = 1.0
QUIET_SPEED_MPS = 0.10
QUIET_TILT_DEG = 5.0
COMMAND_INITIAL_STD = 0.10
REWARD_WEIGHTS = {
    "step_progress": 8.0, "step_touchdown": 20.0, "step_loaded": 12.0, "step_stop": 1.0,
}


def command_contract(dt, horizon):
    start = ceil(START_S[0] / dt), floor(START_S[1] / dt)
    cue, after = ceil(CUE_S / dt), ceil(AFTER_CUE_S / dt)
    if start[0] > start[1] or start[1] + cue + after > horizon:
        raise ValueError("step-and-stop horizon must allow the full cue and stop window")
    return {
        "version": 2, "start_steps": start, "move_duration_steps": (cue, cue),
        "after_cue_steps": after, "forward_speed_mps": (SPEED_MPS, SPEED_MPS),
        "quiet_episode_fraction": QUIET_FRACTION,
        "clearance_m": CLEARANCE_M, "lift_m": LIFT_M, "clear_steps": ceil(CLEAR_S / dt),
        "travel_m": TRAVEL_M, "lead_m": LEAD_M, "retain_m": RETAIN_M,
        "load_bw": LOAD_BW, "load_steps": ceil(LOAD_S / dt), "quiet_steps": ceil(QUIET_S / dt),
        "quiet_speed_mps": QUIET_SPEED_MPS, "quiet_tilt_deg": QUIET_TILT_DEG,
    }


class StepTracker:
    """Track a continuous supported swing through touchdown and loading."""

    def __init__(self, like, count, dt):
        self.clear_steps = ceil(CLEAR_S / dt)
        self.load_steps = ceil(LOAD_S / dt)
        self.quiet_steps = ceil(QUIET_S / dt)
        self.previous = like.new_zeros((count, 2))
        self.origin = self.previous.clone()
        self.previous_contact = self.previous.bool()
        self.swing_on_cue = self.previous_contact.clone()
        self.first_started_on_cue = like.new_zeros(count).bool()
        self.clear_run = self.previous.long()
        self.clear_peak = self.clear_run.clone()
        self.lift_peak = self.previous.clone()
        self.landings = self.clear_run.clone()
        self.loading = self.previous.bool()
        self.load_run = self.clear_run.clone()
        self.loaded = self.loading.clone()
        self.best_progress = like.new_zeros(count)
        self.quiet_run = self.best_progress.long()

    def reset(self, ids):
        for value in (self.previous, self.origin, self.previous_contact, self.swing_on_cue, self.first_started_on_cue,
                      self.clear_run, self.clear_peak, self.lift_peak, self.landings,
                      self.loading, self.load_run, self.loaded, self.best_progress, self.quiet_run):
            value[ids] = 0

    def update(self, *, onset, window, cue, forward, lowest, contact, load, quiet):
        import torch

        self.origin = torch.where(onset[:, None], self.previous, self.origin)
        self.previous = forward
        travel = forward - self.origin
        lead = forward - forward.flip((1,))
        usable = window[:, None]
        swing = usable & ~contact & contact.flip((1,))
        clear = swing & (lowest > CLEARANCE_M)
        touchdown = (usable & contact & (self.clear_peak >= self.clear_steps) & (self.lift_peak >= LIFT_M)
                     & (travel >= TRAVEL_M) & (lead >= LEAD_M))
        first = self.landings.sum(dim=1) == 0
        self.landings += touchdown
        single = self.landings.sum(dim=1) == 1
        first_touchdown = touchdown & (first & single)[:, None]
        cued_touchdown = first_touchdown & self.swing_on_cue
        self.first_started_on_cue |= cued_touchdown.any(dim=1)
        # Latch the cue at contact loss and keep it through the supported swing.
        self.swing_on_cue = swing & (self.swing_on_cue | (self.previous_contact & cue[:, None]))
        self.previous_contact = contact
        self.clear_run = torch.where(clear, self.clear_run + 1, 0)
        self.clear_peak = torch.where(swing, torch.maximum(self.clear_peak, self.clear_run), 0)
        self.lift_peak = torch.where(swing, torch.maximum(self.lift_peak, lowest), 0)
        self.loading = (self.loading | first_touchdown) & usable & contact & single[:, None]
        self.load_run = torch.where(self.loading & (load >= LOAD_BW), self.load_run + 1, 0)
        first_load = ~self.loaded.any(dim=1) & (self.load_run >= self.load_steps).any(dim=1)
        self.loaded |= self.load_run >= self.load_steps
        self.quiet_run = torch.where(quiet, self.quiet_run + 1, 0)
        # Credit partial swing progress once, so repeated lifts cannot accumulate it.
        height_fraction = (lowest / LIFT_M).clamp(0, 1)
        travel_fraction = (travel / TRAVEL_M).clamp(0, 1)
        potential = ((0.4 * height_fraction + 0.6 * travel_fraction * height_fraction) * self.swing_on_cue).amax(dim=1)
        progress = torch.where(cue & first, (potential - self.best_progress).clamp_min(0), 0)
        self.best_progress += progress
        retained = (self.loaded & (travel >= RETAIN_M)).any(dim=1)
        return {
            "step_progress": progress,
            "step_touchdown": cued_touchdown.any(dim=1),
            "step_loaded": first_load & self.first_started_on_cue,
            "step_stop": self.first_started_on_cue & single & retained & quiet & window & ~cue,
        }
