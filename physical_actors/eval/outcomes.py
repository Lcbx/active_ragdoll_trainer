"""Outcome codes shared by batched standing and step-and-stop replay."""

PENDING, SURVIVED, FELL, SIMULATION_FAULT, INVALID_ACTION = range(5)
OUTCOME_NAMES = ("active", "survived", "fell", "simulation_fault", "invalid_action")


def outcome_codes(fault, invalid, survived):
    import torch

    return torch.where(fault, SIMULATION_FAULT, torch.where(
        invalid, INVALID_ACTION, torch.where(survived, SURVIVED, FELL)
    ))
