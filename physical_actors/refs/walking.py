"""Read screened Walking reset poses without importing a simulator."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WalkingResetBank:
    rig_sha256: str
    joint_names: list[str]
    frames: list[int]
    poses: np.ndarray

    def check_rig(self, contract):
        names = [joint["name"] for joint in contract["joints"]]
        if self.rig_sha256 != contract["mjcf_sha256"] or self.joint_names != names:
            raise ValueError("Walking reference does not match the active rig and joint order")


def load_walking_reset_bank(path):
    with np.load(path, allow_pickle=False) as archive:
        rig_hash = archive["rig_sha256"].item()
        names = archive["joint_names"].tolist()
        poses, mask = archive["reset_qpos"], archive["reset_eligible"]
    if (not isinstance(names, list) or poses.ndim != 2 or poses.shape[1] != len(names) + 7
            or mask.shape != (len(poses),) or mask.dtype != bool or poses.dtype.kind not in "fiu"):
        raise ValueError("invalid Walking reset bank")
    frames = np.flatnonzero(mask)
    if not len(frames):
        raise ValueError("Walking reset bank contains no eligible poses")
    poses = poses[frames]
    if (not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1)):
        raise ValueError("screened poses contain invalid states or exceed mechanical joint limits")
    return WalkingResetBank(rig_hash, names, frames.tolist(), poses)
