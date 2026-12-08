"""Outcome codes and completion for task replay."""

PENDING, SURVIVED, FELL, SIMULATION_FAULT, INVALID_ACTION = range(5)
OUTCOME_NAMES = ("active", "survived", "fell", "simulation_fault", "invalid_action")


def usable(score):
    """Whether a recovery held on its feet without crossing a training failure limit."""
    return score["outcome"] == "foot_only_recovery" and not score["crossed_training_failure_limit"]


def outcome_codes(fault, invalid, survived):
    import torch

    return torch.where(fault, SIMULATION_FAULT, torch.where(
        invalid, INVALID_ACTION, torch.where(survived, SURVIVED, FELL)
    ))


def finish_replay(replay):
    """Run a stepwise replay to completion and return its outcome."""
    while True:
        try:
            next(replay)
        except StopIteration as finished:
            return finished.value
