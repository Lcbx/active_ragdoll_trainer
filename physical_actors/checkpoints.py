"""Checkpoint and contract file I/O shared by training and evaluation."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    state: dict
    contract: dict


def encode_contract(contract):
    return (json.dumps(contract, indent=2, sort_keys=True) + "\n").encode()


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_state(path):
    import torch

    return torch.load(path, weights_only=True, map_location="cpu")


def load_checkpoint(path, *, mismatch="checkpoint and contract.json do not match"):
    path = Path(path)
    state = load_state(path)
    encoded = path.with_name("contract.json").read_bytes()
    if sha256(encoded).hexdigest() != state["identity"]["contract_sha256"]:
        raise ValueError(mismatch)
    return Checkpoint(path, state, json.loads(encoded))


def save_state(path, state):
    import torch

    path = Path(path)
    # Close the file before reopening or replacing it on Windows.
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
