"""Build and bind the humanoid rig in Genesis scenes."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from physical_actors.checkpoints import file_sha256

from .rig import write_rig


@contextmanager
def genesis_session(backend, *, seed=None):
    import genesis as gs

    gs.init(backend={"cpu": gs.cpu, "gpu": gs.gpu}[backend], seed=seed, logging_level="warning")
    try:
        yield gs
    finally:
        gs.destroy()


@contextmanager
def humanoid_mjcf(rig="humanoid_v0"):
    with TemporaryDirectory(prefix="physical-actor-rig-") as directory:
        metadata = write_rig(directory, rig)
        yield Path(directory) / "humanoid.xml", metadata


def build_grounded_humanoid(num_envs, sim_options, rigid_options, *, viewer_options=None, rig="humanoid_v0"):
    import genesis as gs

    scene = gs.Scene(
        sim_options=sim_options, rigid_options=rigid_options,
        show_viewer=viewer_options is not None, viewer_options=viewer_options,
        vis_options=gs.options.VisOptions(debug=True) if viewer_options is not None else None,
    )
    ground = scene.add_entity(gs.morphs.Plane())
    with humanoid_mjcf(rig) as (mjcf, metadata):
        rig_hash = file_sha256(mjcf)
        robot = scene.add_entity(gs.morphs.MJCF(file=str(mjcf)))
        scene.build(n_envs=num_envs)
    return scene, ground, robot, metadata, rig_hash


def motor_dofs(robot, joints):
    return [robot.get_joint(joint["name"]).dof_start - robot.dof_start for joint in joints]


def joint_qpos_indices(robot, joints):
    return [robot.get_joint(joint["name"]).q_start - robot.q_start for joint in joints]


def set_motor_parameters(robot, dofs, kp, kd, caps, **selection):
    robot.set_dofs_kp(kp, dofs, **selection)
    robot.set_dofs_kv(kd, dofs, **selection)
    robot.set_dofs_force_range(-caps, caps, dofs, **selection)


class HumanoidLinks:
    """Resolve the rig's semantic links and ground loads for each actor."""

    def __init__(self, robot, semantics):
        self.robot = robot
        self.root = robot.get_link(semantics["root"])
        self.torso = robot.get_link(semantics["torso"]).idx_local
        self.head = robot.get_link(semantics["head"]).idx_local
        self.feet = [robot.get_link(name).idx_local for name in semantics["feet"]]
        self.names = [link.name for link in robot.links]
        self.nonfeet = [link.idx_local for link in robot.links if link.idx_local not in self.feet]
        self.start = robot.links[0].idx

    def ground_forces(self, ground):
        import torch

        contacts = self.robot.get_contacts(with_entity=ground, is_padded=True)
        link_count = len(self.names)
        a = contacts["link_a"] - self.start
        b = contacts["link_b"] - self.start
        actor_is_a = (a >= 0) & (a < link_count)
        links = torch.where(actor_is_a, a, b)
        valid = contacts["valid_mask"]
        force = torch.where(actor_is_a[..., None], contacts["force_a"], contacts["force_b"])
        force = torch.where(valid[..., None], force, 0)
        links = torch.where(valid, links, 0).long()
        return force.new_zeros((force.shape[0], link_count, 3)).scatter_add_(
            1, links[..., None].expand_as(force), force
        )
