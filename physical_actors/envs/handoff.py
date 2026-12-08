"""Restore the contact observation recorded at a physical handoff."""

import torch


def handoff_contacts(env, rows, *, size=None):
    """Restore averaged forces and transient flags, or use legacy foot loads."""
    size = env.num_envs if size is None else size
    if len(rows) > size:
        raise ValueError("handoff rows exceed the requested contact buffer")
    forces = env.neutral.new_zeros((size, env.n_links, 3))
    contact = torch.zeros((size, env.n_links), dtype=torch.bool, device=env.device)
    for index, row in enumerate(rows):
        has_forces = "handoff_mean_ground_forces_n" in row
        has_contact = "handoff_body_contacts" in row
        if has_forces != has_contact:
            raise ValueError("handoff requires both mean ground forces and body contacts")
        if has_forces:
            force = torch.as_tensor(row["handoff_mean_ground_forces_n"], device=env.device, dtype=forces.dtype)
            flags = torch.as_tensor(row["handoff_body_contacts"], device=env.device)
            if (force.shape != (env.n_links, 3) or flags.shape != (env.n_links,)
                    or flags.dtype != torch.bool or not force.isfinite().all()):
                raise ValueError("invalid handoff ground forces or body contacts")
            forces[index], contact[index] = force, flags
        else:
            # Older banks retained only the final foot sample.
            forces[index, env.feet, 2] = forces.new_tensor(row["handoff_foot_load_bw"]) * env.weight_n
            contact[index] = forces[index, :, 2] > env.cfg.contact_threshold_n
    return forces, contact
