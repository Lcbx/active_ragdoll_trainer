"""Physical impulses shared by training and evaluation."""


def apply_link_forces(robot, forces, ids):
    from genesis.constants import link_ref_frame

    for link in robot.links:
        link.apply_external_force(forces[:, link.idx_local], envs_idx=ids, ref=link_ref_frame.link_COM)
