"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Genesis rendering backend, used by the ``mujoco_genesis`` simulation mode.

In this mode Genesis is a **rendering backend only**::

    MuJoCo  = physics authority   (contacts, controllers, robot and object dynamics)
    Genesis = rendering authority (scene representation, cameras, lighting, RGB)

The invariant enforced here is::

    x_genesis(t) := transform_of(x_mujoco(t))

and *never*::

    x_genesis(t+1) = f_genesis(x_genesis(t), action)

``genesis.Scene.step()`` is therefore never called: :meth:`GenesisSimulator.step`
only copies the MuJoCo state into the Genesis scene (which re-runs Genesis'
forward kinematics for links/geoms) and renders. ``scene.t`` stays at 0 for the
whole episode, which :meth:`assert_no_physics_advanced` checks.

That is enforced structurally rather than by convention: every entity is created
with ``gs.materials.Kinematic()``, Genesis' visualization-only material
("rendered but do not participate in physics simulation, collision detection, or
constraint solving"). Those entities are owned by Genesis' ``kinematic_solver``,
so the rigid solver holds nothing at all and there is no dynamics state that
*could* be integrated -- while ``KinematicEntity`` still provides the forward
kinematics, links, joints and ``set_pos``/``set_quat``/``set_qpos`` this backend
drives.

Conventions
-----------
quaternions
    MuJoCo (``xquat``, free-joint ``qpos``) and Genesis both use ``(w, x, y, z)``,
    so orientations are copied verbatim -- no reordering.
poses
    Everything (robot base, objects, tables, ground, cameras) is read from MuJoCo
    in the **world frame** and written with ``relative=False`` so that the Genesis
    morph offsets never enter the picture.
cameras
    MuJoCo and Genesis (pyrender/OpenGL) cameras share the same frame convention:
    the camera looks down **-Z**, **+X** is right and **+Y** is up. So
    ``mjData.cam_xmat`` / ``cam_xpos`` are written straight into the Genesis
    camera transform with no axis remapping, and ``mjModel.cam_fovy`` (vertical
    FoV, degrees) is exactly Genesis' ``fov``. Note this differs from Isaac Sim,
    whose ``Camera.set_local_pose`` uses the "world" camera axes (+X forward,
    +Z up) -- that is why :meth:`MujocoSimulator._build_camera` rotates the
    SIMPLE camera pose by ``q_isaac_mujoco`` while this backend does not.
joints
    Joint <-> qpos mapping is built **by name** from the Genesis entity
    (``entity.joints`` -> ``joint.qs_idx_local``). No hard-coded indices, and a
    name that cannot be mapped raises instead of being skipped.

Known simplifications (see docs/known limitations):
* the HSSD room is not loaded (Genesis has no USD scene import without
  ``usd-core``); the visual twin contains ground + table(s) + objects + robot,
  matching the MuJoCo world.
* object visuals come from the mesh files SIMPLE already ships for MuJoCo.
"""

from __future__ import annotations

import math
import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from simple.core.actor import CameraEntity, Light
    from simple.core.task import Task
    from simple.engines.mujoco import MujocoSimulator

from simple.core.simulator import Simulator


@contextmanager
def _filter_native_build_warnings(enabled: bool):
    """Hide one noisy Nyx native warning while forwarding every other output line.

    Nyx writes directly to the process file descriptors, bypassing Python and Genesis
    logging. The filter is therefore scoped tightly around ``Scene.build()`` and matches
    the complete known warning text; errors and unrelated warnings remain visible.
    """
    if not enabled:
        yield
        return

    suppressed = b"[WARNING][Transform Component] Multiple references at pointing to the same instance."
    streams = []

    def forward(read_fd: int, saved_fd: int) -> None:
        pending = b""
        with os.fdopen(read_fd, "rb", buffering=0) as source:
            while True:
                chunk = source.read(4096)
                if not chunk:
                    break
                pending += chunk
                lines = pending.splitlines(keepends=True)
                if lines and not lines[-1].endswith((b"\n", b"\r")):
                    pending = lines.pop()
                else:
                    pending = b""
                for line in lines:
                    if suppressed not in line:
                        os.write(saved_fd, line)
            if pending and suppressed not in pending:
                os.write(saved_fd, pending)

    try:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd in (1, 2):
            saved_fd = os.dup(fd)
            read_fd, write_fd = os.pipe()
            os.dup2(write_fd, fd)
            os.close(write_fd)
            thread = threading.Thread(
                target=forward, args=(read_fd, saved_fd), daemon=True
            )
            thread.start()
            streams.append((fd, saved_fd, thread))
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, saved_fd, _ in streams:
            os.dup2(saved_fd, fd)
        for _, saved_fd, thread in streams:
            thread.join()
            os.close(saved_fd)

# Objects that are preloaded but not part of the current layout are parked far
# below the ground instead of being deleted: Genesis scenes are immutable once
# built. Isaac Sim does the same thing (it parks them at z=-1).
PARKING_POSITION = (0.0, 0.0, -100.0)

# SIMPLE light intensities are authored for Isaac Sim / USD (~1e4 - 2e4). Genesis'
# rasterizer feeds intensities straight to pyrender point lights, which live in a very
# different (candela-like) range, so they are rescaled by this factor. The default was
# picked empirically so that a SIMPLE tabletop scene has roughly the same exposure as the
# MuJoCo render (mean pixel ~45 vs ~40, no blown highlights); photometric parity with
# Isaac Sim is out of scope for this first pass. Override per simulator with
# ``GenesisSimulator(light_intensity_scale=...)``.
LIGHT_INTENSITY_SCALE = 1e-4

# Nyx takes its own light list (it does not read `VisOptions.lights`). One directional
# light is enough to see the robot; SIMPLE's layout lights are not mapped in this first
# pass -- see the mujoco_genesis user guide.
NYX_DEFAULT_LIGHTS = (
    {"type": "directional", "dir": (-0.6, -0.4, -1.0), "color": (1.0, 1.0, 1.0), "intensity": 3.0},
    # Weak fill from the opposite side so shadowed faces keep some shape.
    {"type": "directional", "dir": (0.7, 0.5, -0.6), "color": (1.0, 1.0, 1.0), "intensity": 1.0},
)

#: Visual ground material: a clean, untextured industrial floor. Neutral medium grey,
#: dielectric, and rough enough not to mirror the scene back at the camera. Deliberately
#: plain -- dirt, wear and tiling belong to a later environment milestone.
GROUND_COLOR = (0.42, 0.42, 0.44)
GROUND_ROUGHNESS = 0.7
GROUND_METALLIC = 0.0

_GENESIS_INITIALIZED = False


def _init_genesis(backend: str | None = None, logging_level: str | None = None) -> None:
    """Initialize the Genesis runtime once per process (``gs.init`` is a singleton)."""
    global _GENESIS_INITIALIZED
    if _GENESIS_INITIALIZED:
        return

    import genesis as gs

    if backend is None:
        backend_enum = gs.gpu if _cuda_available() else gs.cpu
    else:
        backend_enum = getattr(gs, backend)

    gs.init(backend=backend_enum, logging_level=logging_level or "warning")
    _GENESIS_INITIALIZED = True


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - torch is a hard dep of genesis
        return False


def _as_numpy(value) -> np.ndarray:
    """Genesis returns torch tensors (GPU) for most getters and numpy for images."""
    if isinstance(value, np.ndarray):
        return value
    detach = getattr(value, "detach", None)
    if detach is not None:
        value = detach().cpu().numpy()
        return np.asarray(value)
    return np.asarray(value)


def _quat_angle_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """Absolute rotation angle (degrees) between two ``(w, x, y, z)`` quaternions."""
    q_a = np.asarray(q_a, dtype=np.float64)
    q_b = np.asarray(q_b, dtype=np.float64)
    q_a = q_a / max(np.linalg.norm(q_a), 1e-12)
    q_b = q_b / max(np.linalg.norm(q_b), 1e-12)
    # q and -q are the same rotation
    dot = float(np.clip(abs(np.dot(q_a, q_b)), -1.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


def color_temperature_to_rgb(kelvin: float) -> Tuple[float, float, float]:
    """Approximate a black-body color temperature as a normalized linear RGB triple.

    Tanner Helland's piecewise approximation; good enough for the 1500-15000K
    range SIMPLE's lighting randomizer samples from.
    """
    temp = float(np.clip(kelvin, 1000.0, 40000.0)) / 100.0

    if temp <= 66.0:
        red = 255.0
        green = 99.4708025861 * math.log(temp) - 161.1195681661
    else:
        red = 329.698727446 * ((temp - 60.0) ** -0.1332047592)
        green = 288.1221695283 * ((temp - 60.0) ** -0.0755148492)

    if temp >= 66.0:
        blue = 255.0
    elif temp <= 19.0:
        blue = 0.0
    else:
        blue = 138.5177312231 * math.log(temp - 10.0) - 305.0447927307

    return tuple(float(np.clip(c, 0.0, 255.0) / 255.0) for c in (red, green, blue))  # type: ignore[return-value]


# --------------------------------------------------------------------------------------
# MuJoCo -> Genesis state snapshot
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BodyState:
    """World-frame pose of a rigid body: position (m) + quaternion (w, x, y, z)."""

    pos: np.ndarray
    quat: np.ndarray


@dataclass(frozen=True)
class CameraState:
    """World-frame camera pose (OpenGL/MuJoCo convention) + vertical FoV in degrees."""

    transform: np.ndarray  # 4x4, camera-to-world
    fovy: float


@dataclass
class MujocoStateSnapshot:
    """Everything the Genesis visual twin needs for one frame of MuJoCo state."""

    step_id: int
    robot_base: BodyState | None
    robot_joints: Dict[str, float]
    objects: Dict[str, BodyState] = field(default_factory=dict)
    primitives: Dict[str, BodyState] = field(default_factory=dict)
    cameras: Dict[str, CameraState] = field(default_factory=dict)
    ground: BodyState | None = None
    articulated_base: BodyState | None = None
    articulated_joints: Dict[str, float] = field(default_factory=dict)
    #: World pose of every MuJoCo body that drives a :class:`~simple.core.asset.VisualOverride`.
    visual_overrides: Dict[str, BodyState] = field(default_factory=dict)


class MujocoRenderState:
    """Scratch ``MjData`` used to derive render transforms without touching the live state.

    ``mj_step`` integrates ``qpos``/``qvel`` but leaves the derived Cartesian quantities
    (``xpos``, ``xquat``, ``cam_xpos``, ...) at the values computed at the *start* of the
    step. Refreshing them on the live ``MjData`` would give the visual backend a
    consistent snapshot at the cost of handing task code a mixed-time state: freshly
    recomputed frames next to contacts, sensors and dynamics from the previous forward
    pass. Enabling ``mujoco_genesis`` must not change anything MuJoCo-visible, so the
    integration state is copied into a scratch ``MjData`` instead and the kinematics are
    recomputed *there*.

    Only the state the Cartesian pipeline actually consumes is copied: ``qpos`` and, when
    the model has mocap bodies, ``mocap_pos`` / ``mocap_quat``. The scratch data is
    allocated once per compiled model and reused.

    The pipeline is the smallest sufficient one:

    * ``mj_kinematics`` -- body, geom and site frames;
    * ``mj_comPos`` -- only when a camera mode needs ``subtree_com`` (tracking / target-com);
    * ``mj_camlight`` -- camera and light frames. This is **required**: ``mj_kinematics``
      alone leaves ``cam_xpos`` / ``cam_xmat`` untouched.

    ``mj_forward`` is deliberately not used: it would additionally run collision detection,
    constraint assembly and sensor evaluation that no render transform depends on.
    """

    # Camera modes whose world pose depends on subtree centers of mass.
    _COM_CAMERA_MODES = ("mjCAMLIGHT_TRACKCOM", "mjCAMLIGHT_TARGETBODYCOM")

    def __init__(self, mj_model) -> None:
        import mujoco

        self._model = mj_model
        self._data = mujoco.MjData(mj_model)
        com_modes = {
            int(getattr(mujoco.mjtCamLight, name)) for name in self._COM_CAMERA_MODES
        }
        self._needs_com = bool(set(np.asarray(mj_model.cam_mode).tolist()) & com_modes)

    @property
    def model(self):
        return self._model

    def refresh(self, live_data):
        """Return the scratch ``MjData`` holding the kinematics of ``live_data``'s state."""
        import mujoco

        data = self._data
        data.qpos[:] = live_data.qpos
        if self._model.nmocap:
            data.mocap_pos[:] = live_data.mocap_pos
            data.mocap_quat[:] = live_data.mocap_quat

        mujoco.mj_kinematics(self._model, data)
        if self._needs_com:
            mujoco.mj_comPos(self._model, data)
        mujoco.mj_camlight(self._model, data)
        return data


def _mj_body_state(mj_data, body_name: str) -> BodyState:
    body = mj_data.body(body_name)  # raises KeyError if the name does not exist
    return BodyState(
        pos=np.array(body.xpos, dtype=np.float64).copy(),
        quat=np.array(body.xquat, dtype=np.float64).copy(),
    )


def snapshot_from_mujoco(
    mujoco_sim: "MujocoSimulator",
    render_state: MujocoRenderState,
    *,
    robot_base_body: str | None,
    robot_joint_names: Sequence[str] = (),
    object_bodies: "Mapping[str, str]" = (),
    primitive_bodies: Sequence[str] = (),
    camera_names: Sequence[str] = (),
    articulated_base_body: str | None = None,
    visual_override_bodies: Sequence[str] = (),
    ground_geom: str | None = "ground",
) -> MujocoStateSnapshot:
    """Extract the MuJoCo state that drives the Genesis visual twin.

    Every value is read from ``render_state``'s scratch ``MjData`` (see
    :class:`MujocoRenderState`), so the snapshot is a single consistent function of the
    live ``qpos``: joint angles, body frames and camera frames all describe the same
    instant, and **the live ``MjData`` is never written to**.

    Bodies, joints and cameras are looked up by name; ``object_bodies`` maps the canonical
    actor-instance id onto the MuJoCo body that instance owns.
    """
    import mujoco

    mj_model = render_state.model
    render_data = render_state.refresh(mujoco_sim.mjData)

    # Every 1-DoF joint the Genesis twin owns, not just the actuated ones: constraint-driven
    # joints (e.g. the Inspire mimic fingers) exist in MuJoCo but not in Genesis, so their
    # values have to be copied across explicitly or those links would render at zero.
    joint_names = tuple(robot_joint_names) or tuple(mujoco_sim.get_robot_qpos())
    robot_joints = {name: float(render_data.joint(name).qpos[0]) for name in joint_names}

    objects = {
        actor_id: _mj_body_state(render_data, body_name)
        for actor_id, body_name in dict(object_bodies).items()
    }

    primitives = {name: _mj_body_state(render_data, name) for name in primitive_bodies}

    ground = None
    if ground_geom is not None:
        geom_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, ground_geom)
        if geom_id >= 0:
            ground = BodyState(
                pos=np.array(render_data.geom_xpos[geom_id], dtype=np.float64).copy(),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
            )

    cameras: Dict[str, CameraState] = {}
    for cam_name in camera_names:
        cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            # MujocoSimulator builds one MuJoCo camera per layout camera, so a missing one
            # means the two backends disagree about the sensor set: fail instead of
            # rendering that camera from a stale/default pose.
            known = [
                mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, i)
                for i in range(mj_model.ncam)
            ]
            raise KeyError(
                f"[genesis] camera '{cam_name}' has no MuJoCo counterpart to be synced "
                f"from (MuJoCo cameras: {known})"
            )
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = np.asarray(render_data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
        transform[:3, 3] = np.asarray(render_data.cam_xpos[cam_id], dtype=np.float64)
        cameras[cam_name] = CameraState(transform=transform, fovy=float(mj_model.cam_fovy[cam_id]))

    visual_overrides: Dict[str, BodyState] = {}
    for body_name in visual_override_bodies:
        try:
            visual_overrides[body_name] = _mj_body_state(render_data, body_name)
        except KeyError:
            known = [
                mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, i)
                for i in range(mj_model.nbody)
            ]
            raise KeyError(
                f"[genesis] visual override targets MuJoCo body '{body_name}', which does "
                f"not exist in the compiled model (bodies: {sorted(n for n in known if n)})"
            ) from None

    articulated_base = None
    articulated_joints: Dict[str, float] = {}
    if articulated_base_body is not None:
        articulated_base = _mj_body_state(render_data, articulated_base_body)
        for joint_name in mujoco_sim.articulated_object_joints or ():
            raw = float(render_data.joint(joint_name).qpos[0])
            # Same wrapping the Isaac backend applies, but only where it means anything:
            # hinge angles are compared modulo 2*pi, while a slide joint's value is a
            # distance and wrapping it would silently teleport the part.
            if mj_model.joint(joint_name).type == mujoco.mjtJoint.mjJNT_HINGE:
                raw = (raw + np.pi) % (2 * np.pi) - np.pi
            articulated_joints[joint_name] = raw

    return MujocoStateSnapshot(
        step_id=int(mujoco_sim.render_step),
        # None for fixed-base robots: their root is welded to the attach frame, so the
        # Genesis entity is placed from the layout instead (see EntityAnchor).
        robot_base=_mj_body_state(render_data, robot_base_body) if robot_base_body else None,
        robot_joints=robot_joints,
        objects=objects,
        primitives=primitives,
        cameras=cameras,
        ground=ground,
        articulated_base=articulated_base,
        articulated_joints=articulated_joints,
        visual_overrides=visual_overrides,
    )


@dataclass
class _OverrideWriteGroup:
    """Override entities placed with a single multi-link write to their solver.

    ``rows`` indexes the staged pose buffers and ``links`` names the solver links they
    belong to, in the same order; both are fixed for the life of the scene. ``last``
    remembers what was written, so a group whose bodies did not move -- which is the
    permanent state of the structurally static ones -- costs one array comparison
    instead of a solver write.
    """

    rows: np.ndarray
    links: List[int]
    last: Tuple[np.ndarray, np.ndarray] | None = None

    def write(self, solver, pos: np.ndarray, quat: np.ndarray) -> None:
        # Fancy indexing copies, so the staged buffers can be reused next frame and the
        # cached arrays still describe what was actually written.
        group_pos, group_quat = pos[self.rows], quat[self.rows]
        if self.last is not None:
            if np.array_equal(self.last[0], group_pos) and np.array_equal(
                self.last[1], group_quat
            ):
                return
        # Only the last write runs forward kinematics: the renderer needs the link and
        # geom transforms up to date once per frame, not once per entity.
        solver.set_base_links_pos(
            group_pos, links_idx=self.links, relative=False, skip_forward=True
        )
        solver.set_base_links_quat(
            group_quat, links_idx=self.links, relative=False, skip_forward=False
        )
        self.last = (group_pos, group_quat)


#: Where an actor may declare render replacements, in the order they are consulted. An
#: actor can *be* the declaring object -- which is how a placement-dependent override is
#: expressed, since only the actor knows where it was placed -- or wrap one. ``asset``
#: covers articulated and rigid objects, ``robot`` covers embodiments. The first carrier
#: holding any overrides wins, so an actor-level declaration deliberately replaces the
#: wrapped object's default set rather than adding to it.
_OVERRIDE_CARRIERS = (None, "asset", "robot")


def _visual_override_carrier(actor):
    """The object this actor declares its visual overrides through, or ``None``.

    A free function rather than a method: it depends on nothing but the actor, and the
    collector it serves is exercised with a stand-in ``self``.
    """
    for attribute in _OVERRIDE_CARRIERS:
        carrier = actor if attribute is None else getattr(actor, attribute, None)
        if getattr(carrier, "visual_overrides", ()):
            return carrier
    return None


def _pose_to_matrix(pos, quat) -> np.ndarray:
    import transforms3d as t3d

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = t3d.quaternions.quat2mat(np.asarray(quat, dtype=np.float64))
    matrix[:3, 3] = np.asarray(pos, dtype=np.float64)
    return matrix


def _matrix_to_pose(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    import transforms3d as t3d

    return matrix[:3, 3].copy(), t3d.quaternions.mat2quat(matrix[:3, :3])


class EntityAnchor:
    """Places a Genesis entity from the pose of a MuJoCo body rigidly attached to it.

    Usually the entity's base link *is* the body to sync from (e.g. the G1 ``pelvis``).
    But Genesis' MJCF parser keeps the MJCF ``world`` body as the entity's root for some
    fixed-base assets (the SIMPLE articulated objects do this), and ``world`` sits at the
    origin in MuJoCo, so syncing it directly would leave the asset at the origin. This
    picks the first link that also exists as a MuJoCo body, measures the constant
    ``base -> anchor`` transform once (right after ``Scene.build()``, before anything is
    moved) and converts anchor poses back to base poses on every sync.
    """

    def __init__(self, entity, mujoco_body_names: "set[str]", label: str) -> None:
        self.label = label
        links_by_idx = {link.idx: link for link in entity.links}
        base_link = entity.base_link

        anchor = None
        for link in entity.links:
            if link.name not in mujoco_body_names:
                continue
            # The offset is only constant if nothing articulates between base and anchor.
            node, rigid = link, True
            while node is not None and node.idx != base_link.idx:
                if node.n_dofs:
                    rigid = False
                    break
                node = links_by_idx.get(node.parent_idx)
            if rigid and node is not None:
                anchor = link
                break

        if anchor is None:
            if base_link.is_fixed:
                # Fixed-base asset whose root is Genesis' synthetic `world` link (the H2
                # MJCF merges its `pelvis` into the world body, so every child hangs off a
                # revolute joint and no rigid counterpart exists in MuJoCo). Such a base
                # cannot move in MuJoCo either: it is welded to the frame SIMPLE attached
                # the robot at, so the entity is placed once from the layout pose instead of
                # being synchronized per frame.
                self.link_name = None
                self.is_static = True
                self._base_from_anchor = np.eye(4)
                return
            raise KeyError(
                f"[genesis] {label}: no Genesis link is both rigidly attached to the base "
                f"link '{base_link.name}' and present in the MuJoCo model "
                f"(links: {[l.name for l in entity.links][:10]}...)"
            )

        self.link_name = anchor.name
        self.is_static = False
        base_T = _pose_to_matrix(
            _as_numpy(base_link.get_pos(relative=False)), _as_numpy(base_link.get_quat(relative=False))
        )
        anchor_T = _pose_to_matrix(
            _as_numpy(anchor.get_pos(relative=False)), _as_numpy(anchor.get_quat(relative=False))
        )
        self._base_from_anchor = np.linalg.inv(base_T) @ anchor_T

    def base_pose(self, anchor_pos, anchor_quat) -> Tuple[np.ndarray, np.ndarray]:
        """World pose the entity's base link must take for the anchor to match MuJoCo."""
        anchor_T = _pose_to_matrix(anchor_pos, anchor_quat)
        return _matrix_to_pose(anchor_T @ np.linalg.inv(self._base_from_anchor))


class JointQPosMap:
    """Name -> local ``qpos`` index map for a single Genesis entity.

    Built from ``entity.joints`` so that MuJoCo and Genesis joint *orderings* never
    have to agree; only the names do. Unmappable names raise instead of being
    silently dropped.
    """

    def __init__(self, entity, label: str) -> None:
        self.label = label
        self._indices: Dict[str, List[int]] = {j.name: list(j.qs_idx_local) for j in entity.joints}

    def __contains__(self, name: str) -> bool:
        return name in self._indices

    @property
    def names(self) -> List[str]:
        return list(self._indices)

    @property
    def single_dof_names(self) -> List[str]:
        """Joints with exactly one qpos entry -- the ones a scalar MuJoCo value can drive.

        Excludes free/ball joints (a floating base is synchronized through the entity pose
        instead), and includes constraint-driven joints such as the Inspire mimic fingers:
        Genesis has no equality constraints, so those must be written explicitly.
        """
        return [name for name, indices in self._indices.items() if len(indices) == 1]

    def resolve(self, joint_values: Dict[str, float]) -> Tuple[List[int], List[float]]:
        """Map ``{joint_name: qpos}`` onto ``(local_qpos_indices, values)``."""
        missing = [name for name in joint_values if name not in self._indices]
        if missing:
            raise KeyError(
                f"[genesis] {self.label}: joints {sorted(missing)} exist in MuJoCo but not in the "
                f"Genesis asset. Known joints: {sorted(self._indices)}"
            )
        indices: List[int] = []
        values: List[float] = []
        for name, value in joint_values.items():
            idx = self._indices[name]
            if len(idx) != 1:
                raise ValueError(
                    f"[genesis] {self.label}: joint '{name}' has {len(idx)} qpos entries; only "
                    "1-DoF joints can be synchronized from a scalar MuJoCo joint value."
                )
            indices.append(idx[0])
            values.append(float(value))
        return indices, values


# --------------------------------------------------------------------------------------
# Asset resolution (SIMPLE asset -> Genesis morph)
# --------------------------------------------------------------------------------------


def resolve_object_mesh_files(asset) -> List[str]:
    """Pick the mesh file(s) used to render a SIMPLE object asset in Genesis.

    Ordered candidates (first hit wins), so that new asset families only need to
    provide files rather than Genesis-specific code:

    1. ``asset.genesis_visual_meshes`` / ``asset.visual_mesh_path`` if an asset
       class ever exposes one (extension point, e.g. for textured GLB/USD);
    2. the watertight ``manifold.obj`` that ships next to SIMPLE's convex
       decomposition -- the full-resolution shape, closest to the Isaac USD;
    3. the convex pieces MuJoCo itself renders (``collision_meshes_mujoco``);
    4. the single curobo collision mesh.
    """
    explicit = getattr(asset, "genesis_visual_meshes", None) or getattr(asset, "visual_mesh_path", None)
    if explicit:
        return [explicit] if isinstance(explicit, str) else list(explicit)

    collision_meshes = [str(p) for p in (getattr(asset, "collision_meshes_mujoco", None) or [])]
    for mesh in collision_meshes:
        manifold = os.path.join(os.path.dirname(mesh), "manifold.obj")
        if os.path.exists(manifold):
            return [manifold]
    if collision_meshes:
        return sorted(collision_meshes)

    curobo_mesh = getattr(asset, "collision_mesh_curobo", None)
    if curobo_mesh and os.path.exists(curobo_mesh):
        return [str(curobo_mesh)]

    raise FileNotFoundError(
        f"[genesis] no renderable mesh found for asset '{getattr(asset, 'uid', asset)}'. "
        "Expected 'collision_meshes_mujoco', 'collision_mesh_curobo' or an explicit "
        "'genesis_visual_meshes' attribute."
    )


# --------------------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------------------


@dataclass
class _ObjectSlot:
    """One preallocated Genesis entity able to render a given asset.

    A slot is bound to a canonical *actor instance* (``actor_id``, i.e. the key of the
    actor in ``layout.actors``) while that instance is part of the layout, and released
    back to the pool otherwise. Several slots can exist for the same asset, which is what
    lets two instances of e.g. the same bottle be rendered independently.
    """

    asset_key: str
    slot_index: int
    entity: Any
    actor_id: str | None = None

    @property
    def active(self) -> bool:
        return self.actor_id is not None

    @property
    def name(self) -> str:
        return f"{self.asset_key}#{self.slot_index}"


def _asset_key(asset) -> str:
    """Stable per-asset (not per-instance) key: what a Genesis entity is built from."""
    return f"{type(asset).__name__}:{getattr(asset, 'uid', id(asset))}"


class GenesisSimulator(Simulator):
    """Genesis as a *visual twin* of the MuJoCo world (``sim_mode=mujoco_genesis``).

    The public surface mirrors :class:`~simple.engines.isaacsim.IsaacSimSimulator`
    so that environments can drive either backend the same way::

        genesis.update_layout()      # (re)build the scene for the current layout
        genesis.step(mujoco_sim)     # copy MuJoCo state -> Genesis, no physics
        rgb = genesis.render()       # {camera_name: uint8 (H, W, 3)}

    Parameters
    ----------
    task:
        The SIMPLE task; its ``layout`` describes what has to exist in the scene.
    render_hz:
        Kept for interface parity with the other engines (Genesis renders on demand).
    headless:
        When False an interactive Genesis viewer window is opened as well.
    renderer:
        ``"raster"`` (default, fast OpenGL rasterizer), ``"raytracer"`` (LuisaRender
        path tracer), ``"batch"`` (Madrona batch renderer) or ``"nyx"`` (the Nyx path
        tracer from the optional ``gs-nyx`` / ``gs-nyx-plugin`` packages, wired up as a
        Genesis *sensor* rather than a scene renderer). Task code never has to change
        when the renderer does.

        .. note::
           ``"nyx"`` builds the scene entities with ``gs.materials.Rigid()`` instead of
           ``gs.materials.Kinematic()``. The Nyx plugin reads its per-frame transforms
           from ``scene.rigid_solver.dyn_state.vgeoms``, which holds a single dummy row
           when the entities live in the kinematic solver -- rendering a kinematic scene
           segfaults in the native renderer. MuJoCo remains the only physics authority
           regardless: ``Scene.step()` is still never called, ``scene.t`` and
           ``sim.cur_step_global`` stay at 0, gravity is zeroed and every pose is
           overwritten from MuJoCo before each render.
    backend:
        Genesis compute backend name (``"gpu"``, ``"cpu"``, ...). Defaults to GPU when
        CUDA is available.
    preload_all_objects:
        Pre-create every asset returned by ``task.preload_objects()`` so that swapping
        the target/distractors between episodes does not require rebuilding the scene
        (Isaac Sim uses the same trick). Falls back to the current layout when the task
        does not implement ``preload_objects``.

    Notes
    -----
    **Per-body visual overrides.** An asset may declare
    :class:`~simple.core.asset.VisualOverride` entries to have a standalone mesh rendered
    for one of its MuJoCo bodies instead of that body's MJCF geoms. The override is
    render-only -- it has no collision, no joints and never feeds back into MuJoCo -- and
    is placed at ``T_world_body @ T_body_visual`` inside the same single state-sync pass
    every other entity uses, so it tracks the physics exactly without any extra
    MuJoCo->Genesis traffic. When an asset declares overrides, its MJCF entity is still
    built (links and joints keep working) but with ``visualization=False``, so the same
    geometry is never drawn twice. Assets that declare nothing are untouched.
    """

    RENDERERS = ("raster", "raytracer", "batch", "nyx")

    #: Genesis holds no state of its own between frames: it only needs the MuJoCo state of
    #: the frames that are actually rendered. Environments with several control substeps per
    #: rendered frame use this to synchronize once per consumed frame instead of per substep.
    #: (Isaac Sim leaves this at the default True: its step() also drives its world and
    #: replicator, so it must be stepped in lock-step with MuJoCo.)
    requires_step_sync = False

    def __init__(
        self,
        task: "Task",
        render_hz: int = 30,
        headless: bool = True,
        renderer: str = "raster",
        backend: str | None = None,
        logging_level: str = "warning",
        preload_all_objects: bool = True,
        use_layout_lights: bool = True,
        light_intensity_scale: float = LIGHT_INTENSITY_SCALE,
        nyx_spp: int = 16,
        nyx_lights: Sequence[Dict[str, Any]] | None = None,
    ) -> None:
        if renderer not in self.RENDERERS:
            raise ValueError(
                f"[genesis] unknown renderer '{renderer}'. Available in this Genesis build: "
                f"{list(self.RENDERERS)}. (A photorealistic 'nyx' renderer is not part of the "
                "installed genesis version; add it here once the installed build exposes it.)"
            )

        self.task = task
        self.render_hz = task.metadata.get("render_hz", render_hz)
        self.headless = headless
        self.renderer_name = renderer
        # Nyx is a sensor-based renderer with a different lifecycle (see _build_scene,
        # _apply_camera_pose and render).
        self._is_nyx = renderer == "nyx"
        self._quiet_native_warnings = str(logging_level).lower() in ("error", "critical")
        self.use_layout_lights = use_layout_lights
        self.preload_all_objects = preload_all_objects
        self.light_intensity_scale = light_intensity_scale
        self.nyx_spp = nyx_spp
        # None means "derive from the layout, falling back to NYX_DEFAULT_LIGHTS"; an
        # explicit list always wins. See `_resolved_nyx_lights`.
        self._explicit_nyx_lights = None if nyx_lights is None else list(nyx_lights)

        _init_genesis(backend=backend, logging_level=logging_level)

        self.step_id = 0
        self.scene = None
        self.robot = None
        self.articulated = None
        self.ground = None
        # active instances: canonical actor id -> slot; the pool holds every entity built
        self.objects: Dict[str, _ObjectSlot] = {}
        self._object_pool: Dict[str, List[_ObjectSlot]] = {}
        self.primitives: Dict[str, Any] = {}
        self.cameras: Dict[str, Any] = {}
        # MuJoCo body name -> render-only Genesis entity, and the constant T_body_visual
        # each one is placed with. Both empty unless an asset declares visual overrides.
        self.visual_overrides: Dict[str, Any] = {}
        self._visual_override_offsets: Dict[str, np.ndarray] = {}
        self._reset_visual_override_writes()
        self._robot_joint_map: JointQPosMap | None = None
        self._articulated_joint_map: JointQPosMap | None = None
        self._robot_anchor: EntityAnchor | None = None
        self._articulated_anchor: EntityAnchor | None = None
        self._render_state: MujocoRenderState | None = None
        self._signature: tuple | None = None
        self._manual_cameras: set[str] = set()
        self._material_overrides: Dict[str, Any] = {}
        self._warned_intrinsics: set[str] = set()
        self._warned_light_limit = False

    # -- lifecycle ---------------------------------------------------------------------

    def reset(self) -> None:
        """Mirror of :meth:`IsaacSimSimulator.reset`; the scene itself is kept alive."""
        self.step_id = 0

    def close(self) -> None:
        if self.scene is not None:
            self.scene.destroy()
            self.scene = None
        self.robot = None
        self.articulated = None
        self.objects = {}
        self._object_pool = {}
        self.primitives = {}
        self.cameras = {}
        self.visual_overrides = {}
        self._visual_override_offsets = {}
        self._reset_visual_override_writes()
        self._signature = None
        self._render_state = None

    # -- layout ------------------------------------------------------------------------

    def update_layout(self) -> None:
        """(Re)build the Genesis scene so it mirrors the current task layout.

        Genesis scenes are immutable once ``build()`` has been called, so the scene is
        rebuilt only when its *structure* changes (different assets, table size, camera
        resolution, ...). Poses are not part of the structure: they are overwritten from
        MuJoCo on every :meth:`step`.
        """
        signature = self._structural_signature()
        if self.scene is None or signature != self._signature:
            self._build_scene()
            self._signature = signature
        else:
            self._apply_lights()

        self._activate_layout_objects()
        self.step_id = 0

    def _layout_objects(self) -> Dict[str, Any]:
        """``{canonical actor id: ObjectActor}`` for the objects in the current layout.

        The canonical identity is the key of the actor in ``layout.actors`` (``"target"``,
        ``"distractor_0"``, ...): it is unique per *instance* by construction, is what
        ``MujocoSimulator.mj_objects`` and the task ``info`` dict already use, and unlike
        ``asset.label`` it does not collapse two instances of the same asset.
        """
        from simple.core.actor import ObjectActor

        return {
            actor_id: actor
            for actor_id, actor in self.task.layout.actors.items()
            if isinstance(actor, ObjectActor)
        }

    def _object_pool_spec(self) -> Dict[str, Tuple[Any, int]]:
        """``{asset key: (representative actor, number of entities to preallocate)}``.

        Enough slots are allocated for the instances the current layout holds (so duplicate
        assets each get their own entity) and for the task's preload pool, which lets the
        target/distractors change between episodes without rebuilding the scene.
        """
        spec: Dict[str, Tuple[Any, int]] = {}

        counts: Dict[str, int] = {}
        for actor in self._layout_objects().values():
            key = _asset_key(actor.asset)
            counts[key] = counts.get(key, 0) + 1
            spec.setdefault(key, (actor, 0))

        if self.preload_all_objects:
            try:
                preloaded = self.task.preload_objects()
            except NotImplementedError:
                preloaded = []
            for actor in preloaded:
                key = _asset_key(actor.asset)
                counts.setdefault(key, 1)
                spec.setdefault(key, (actor, 0))

        return {key: (actor, counts.get(key, 1)) for key, (actor, _) in spec.items()}

    def _primitive_actors(self) -> Dict[str, Any]:
        from simple.assets.primitive import Box

        return {
            name: actor
            for name, actor in self.task.layout.actors.items()
            if isinstance(actor, Box)
        }

    def _articulated_actor(self):
        from simple.core.actor import ArticulatedObjectActor

        for actor in self.task.layout.actors.values():
            if isinstance(actor, ArticulatedObjectActor):
                return actor
        return None

    def _visual_override_specs(self) -> "Dict[str, Any]":
        """``{MuJoCo body: VisualOverride}`` declared by the layout's actors.

        Embodiment-agnostic on purpose: anything exposing a ``visual_overrides`` attribute
        contributes, so a second articulated asset, a rigid one or a robot opts in by
        declaring the metadata and changes nothing here. Two declarations claiming the same
        MuJoCo body is a scene-authoring error, not something to silently resolve.
        """
        specs: Dict[str, Any] = {}
        owners: Dict[str, str] = {}
        for actor_name, actor in self.task.layout.actors.items():
            carrier = _visual_override_carrier(actor)
            for override in getattr(carrier, "visual_overrides", ()) or ():
                if override.body in specs:
                    raise ValueError(
                        f"[genesis] MuJoCo body '{override.body}' is claimed by visual "
                        f"overrides from both '{owners[override.body]}' and '{actor_name}'"
                    )
                specs[override.body] = override
                owners[override.body] = actor_name
        return specs

    @staticmethod
    def _resolve_visual_override_path(body: str, spec) -> str:
        """Locate an override's mesh, saying which body wanted it when it is missing."""
        from simple.utils import resolve_data_path

        try:
            return str(resolve_data_path(spec.path))
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"[genesis] visual override for MuJoCo body '{body}' points at "
                f"'{spec.path}', which does not exist under the data directory ({exc})"
            ) from None

    def _actor_declares_visual_overrides(self, actor) -> bool:
        """Whether this actor renders through overrides instead of its own MJCF geoms."""
        return _visual_override_carrier(actor) is not None

    def _reset_visual_override_writes(self) -> None:
        """Forget everything cached for the batched override write."""
        self._visual_override_order: Tuple[str, ...] = ()
        self._visual_override_solver: Any = None
        self._visual_override_pos: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._visual_override_quat: np.ndarray = np.zeros((0, 4), dtype=np.float64)
        self._visual_override_groups: Tuple[_OverrideWriteGroup, ...] = ()

    def _prepare_visual_override_writes(self) -> None:
        """Resolve what the per-frame override write needs, once per built scene.

        ``set_pos``/``set_quat`` on an entity default to ``skip_forward=False``, so each
        call ends with a forward-kinematics pass over the *whole* solver. Driving N
        override entities one at a time therefore costs 2N full passes per frame, and the
        price is per call rather than per triangle: the same 120-link pass runs whether
        the entity carries 1.5k vertices or 17k. The solver's multi-link entry points take
        every link in one call, so the identical state is reached with two writes and a
        single forward pass -- measured bit-identical and ~170x cheaper for the 58
        overrides of an H2 + MC70 scene.

        Link indices and staging buffers are constant while the scene lives, so they are
        resolved here instead of being rebuilt every frame.
        """
        self._reset_visual_override_writes()
        if not self.visual_overrides:
            return

        self._visual_override_order = tuple(sorted(self.visual_overrides))
        entities = [self.visual_overrides[name] for name in self._visual_override_order]
        # Every entity here is built with a Kinematic material, so they all belong to the
        # scene's ``kinematic_solver``; reading the solver off the entities keeps that an
        # observation about how they were created rather than an assumption about which
        # solver a render-only scene happens to use.
        solvers = {id(entity._solver): entity._solver for entity in entities}
        if len(solvers) != 1:
            raise RuntimeError(
                f"[genesis] the {len(entities)} visual-override entities are spread over "
                f"{len(solvers)} solvers, so they cannot be written in one multi-link call"
            )
        self._visual_override_solver = next(iter(solvers.values()))
        self._visual_override_pos = np.zeros((len(entities), 3), dtype=np.float64)
        self._visual_override_quat = np.zeros((len(entities), 4), dtype=np.float64)
        # Until a compiled MuJoCo model is available to say otherwise, assume every body
        # moves: that is the conservative grouping, never a stale pose.
        self._visual_override_groups = (
            _OverrideWriteGroup(
                rows=np.arange(len(entities), dtype=np.intp),
                links=[int(entity.base_link_idx) for entity in entities],
            ),
        )

    def _classify_visual_overrides(self, mj_model) -> None:
        """Split the override bodies by whether MuJoCo can move them at all.

        A body with no joint anywhere between itself and the world root cannot change
        pose whatever the episode does -- a machine frame whose only moving part is its
        door, or the welded base of a fixed-base robot. That is a property of the compiled
        model rather than a guess about this rollout, so those bodies are lifted out of
        the group that is rewritten as the scene moves. They are still written whenever
        their pose does change, which is what domain randomisation relocating an asset
        between episodes looks like from here.
        """
        if not self._visual_override_order:
            return

        import mujoco

        def is_movable(body_name: str) -> bool:
            body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            while body_id > 0:
                if mj_model.body_jntnum[body_id] > 0:
                    return True
                body_id = mj_model.body_parentid[body_id]
            return False

        links = [
            int(self.visual_overrides[name].base_link_idx)
            for name in self._visual_override_order
        ]
        moving: List[int] = []
        static: List[int] = []
        for row, body_name in enumerate(self._visual_override_order):
            (moving if is_movable(body_name) else static).append(row)

        self._visual_override_groups = tuple(
            _OverrideWriteGroup(
                rows=np.array(rows, dtype=np.intp),
                links=[links[row] for row in rows],
            )
            for rows in (moving, static)
            if rows
        )

    def _write_visual_overrides(self, states: "MujocoStateSnapshot") -> None:
        """Place every override entity at ``T_world_body @ T_body_visual``.

        The body pose is whatever MuJoCo computed, so the visual tracks the physics
        exactly; no joint value is read and no forward kinematics is redone here.
        """
        if not self._visual_override_order:
            return

        missing = [
            body_name
            for body_name in self._visual_override_order
            if body_name not in states.visual_overrides
        ]
        if missing:
            raise KeyError(
                f"[genesis] no MuJoCo body state for visual override(s) {sorted(missing)}; "
                f"they would render from a stale pose (have: "
                f"{sorted(states.visual_overrides)})"
            )

        pos, quat = self._visual_override_pos, self._visual_override_quat
        for row, body_name in enumerate(self._visual_override_order):
            body_state = states.visual_overrides[body_name]
            world = _pose_to_matrix(body_state.pos, body_state.quat) @ (
                self._visual_override_offsets[body_name]
            )
            pos[row], quat[row] = _matrix_to_pose(world)

        for group in self._visual_override_groups:
            group.write(self._visual_override_solver, pos, quat)

    def _structural_signature(self) -> tuple:
        """Everything that cannot be changed after ``Scene.build()``."""
        from simple.utils import resolve_data_path

        layout = self.task.layout
        articulated = self._articulated_actor()

        objects = tuple(
            (asset_key, count, tuple(resolve_object_mesh_files(actor.asset)))
            for asset_key, (actor, count) in sorted(self._object_pool_spec().items())
        )
        primitives = tuple(
            (name, tuple(float(s) for s in actor.size))
            for name, actor in sorted(self._primitive_actors().items())
        )
        cameras = tuple(
            (
                name,
                tuple(int(v) for v in cam.resolution),
                float(cam.cam_cfg.near),
                float(cam.cam_cfg.far),
                round(self._camera_fov_deg(cam), 6),
            )
            for name, cam in sorted(layout.cameras.items())
        )
        return (
            str(resolve_data_path(self.task.robot.mjcf_path, auto_download=True)),
            objects,
            primitives,
            cameras,
            str(resolve_data_path(articulated.asset.mjcf_path, auto_download=True)) if articulated else None,
            tuple(
                (
                    body,
                    self._resolve_visual_override_path(body, spec),
                    spec.pos,
                    spec.quat,
                    float(spec.scale),
                )
                for body, spec in sorted(self._visual_override_specs().items())
            ),
            # Nyx bakes its lights into the scene description at `Scene.build()` and the
            # installed renderer exposes no way to change them afterwards, so a different
            # light set is a *structural* change there and must force a rebuild. The
            # rasterizer can swap lights in place (`_apply_lights`), so making it rebuild
            # would cost ~20 s per change and buy nothing -- hence the renderer condition.
            self._nyx_light_signature() if self._is_nyx else None,
            self.renderer_name,
        )

    def _nyx_light_signature(self) -> tuple:
        """Hashable form of the light set Nyx would be built with."""
        return tuple(
            tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in light.items()))
            for light in self._resolved_nyx_lights()
        )

    # -- scene construction ------------------------------------------------------------

    def _build_scene(self) -> None:
        import genesis as gs
        from simple.utils import resolve_data_path

        if self.scene is not None:
            # Rebuilding: release the GPU/GL resources of the previous scene first.
            self.scene.destroy()

        layout = self.task.layout

        self.scene = gs.Scene(
            show_viewer=not self.headless,
            # Genesis physics is never advanced in this mode; zero gravity makes that
            # explicit for anyone inspecting the scene interactively.
            sim_options=gs.options.SimOptions(gravity=(0.0, 0.0, 0.0)),
            vis_options=gs.options.VisOptions(lights=self._genesis_lights()),
            renderer=self._make_renderer(),
        )

        # Visualization-only material for every entity: Genesis owns no dynamics here.
        #
        # TEMPORARY NYX COMPATIBILITY WORKAROUND: the Nyx plugin (checked through
        # gs-nyx-plugin 0.1.6) uploads its per-frame transforms from
        # `scene.rigid_solver.dyn_state.vgeoms` and treats only `RigidEntity` instances as
        # exportable, so a kinematic scene hands it a one-row transform buffer for N visual
        # geoms and the native renderer segfaults.
        # Until the plugin reads the kinematic solver, Nyx mode builds Rigid entities and
        # relies on the counter-based invariant (never stepped, checked every step in
        # `step()`), while the raster path keeps the stronger structural guarantee.
        kinematic = gs.materials.Rigid() if self._is_nyx else gs.materials.Kinematic()

        # 1. ground plane (pose synced from the MuJoCo 'ground' geom).
        #    Visual only: MuJoCo owns the physics ground geom and never reads this. The
        #    surface is authored explicitly rather than left at Genesis' default checker,
        #    because an explicit Genesis surface is the one path that carries roughness and
        #    metallic all the way into Nyx -- the GLB loader drops both (see
        #    data/assets/mc70/visual/SOURCE.md).
        self.ground = self.scene.add_entity(
            gs.morphs.Plane(),
            material=kinematic,
            surface=gs.surfaces.Default(
                color=GROUND_COLOR, roughness=GROUND_ROUGHNESS, metallic=GROUND_METALLIC
            ),
        )

        # 2. robot -- the MJCF SIMPLE already feeds to MuJoCo, so link/joint names match
        robot_mjcf = resolve_data_path(self.task.robot.mjcf_path, auto_download=True)
        # A robot that declares visual overrides renders through them *instead of* its MJCF
        # geoms, never both -- the same rule the articulated asset follows below, and for
        # the same reason: two copies of the same limb would z-fight. The entity is still
        # built, with `visualization=False`, so its links and joints stay available to the
        # state bridge and to `compare_link_transforms`, and it contributes zero visual
        # geoms.
        robot_actor = layout.actors.get("robot")
        robot_renders_own_mjcf = not (
            robot_actor is not None and self._actor_declares_visual_overrides(robot_actor)
        )
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(
                file=str(robot_mjcf),
                collision=False,  # renderer-only: skip collision meshes / convex decomposition
                visualization=robot_renders_own_mjcf,
                requires_jac_and_IK=False,
            ),
            material=kinematic,
        )

        # 3. tables and other box primitives
        self.primitives = {}
        for name, actor in self._primitive_actors().items():
            self.primitives[name] = self.scene.add_entity(
                gs.morphs.Box(size=tuple(float(s) for s in actor.size), collision=False, fixed=True),
                material=kinematic,
            )

        # 4. objects: a pool of entities per asset (one per concurrently visible instance);
        #    slots not bound to a layout actor get parked below the ground.
        self.objects = {}
        self._object_pool = {}
        for asset_key, (actor, count) in self._object_pool_spec().items():
            mesh_files = resolve_object_mesh_files(actor.asset)
            slots = []
            for slot_index in range(count):
                morphs = [
                    gs.morphs.Mesh(file=mesh_file, collision=False, decimate=False)
                    for mesh_file in mesh_files
                ]
                entity = self.scene.add_entity(
                    morphs if len(morphs) > 1 else morphs[0], material=kinematic
                )
                slots.append(_ObjectSlot(asset_key=asset_key, slot_index=slot_index, entity=entity))
            self._object_pool[asset_key] = slots

        # 5. articulated object (door / oven / faucet / ...), same MJCF as MuJoCo
        self.articulated = None
        articulated_actor = self._articulated_actor()
        if articulated_actor is not None:
            articulated_mjcf = resolve_data_path(articulated_actor.asset.mjcf_path, auto_download=True)
            # An asset that declares visual overrides renders through them *instead of* its
            # MJCF geoms, never both (that would z-fight two copies of the same machine).
            # The entity is still built, with `visualization=False`: it keeps its links and
            # joints, so the state bridge, `get_states()` and `compare_link_transforms()`
            # are unchanged, and contributes zero visual geoms.
            renders_own_mjcf = not self._actor_declares_visual_overrides(articulated_actor)
            self.articulated = self.scene.add_entity(
                gs.morphs.MJCF(
                    file=str(articulated_mjcf),
                    collision=False,
                    visualization=renders_own_mjcf,
                    requires_jac_and_IK=False,
                ),
                material=kinematic,
            )

        # 5b. per-body visual overrides: render-only meshes pinned to a MuJoCo body.
        #     They carry no collision and no joints -- `set_states` writes their world pose
        #     from the body MuJoCo reports, so they cannot influence physics even in
        #     principle.
        self.visual_overrides = {}
        self._visual_override_offsets = {}
        self._reset_visual_override_writes()
        for body_name, spec in sorted(self._visual_override_specs().items()):
            visual_path = self._resolve_visual_override_path(body_name, spec)
            self.visual_overrides[body_name] = self.scene.add_entity(
                gs.morphs.Mesh(
                    file=visual_path,
                    collision=False,
                    fixed=True,
                    decimate=False,
                    convexify=False,
                    group_by_material=True,  # keep one Genesis surface per glTF material
                    scale=float(spec.scale),
                ),
                material=kinematic,
            )
            self._visual_override_offsets[body_name] = _pose_to_matrix(spec.pos, spec.quat)

        # 6. cameras (poses are overwritten from MuJoCo on every step)
        self.cameras = {}
        nyx_lights = self._resolved_nyx_lights() if self._is_nyx else ()
        for cam_name, cam in layout.cameras.items():
            if self._is_nyx:
                # Attach the scene's lights to the first sensor only; the rest get none.
                self.cameras[cam_name] = self._add_nyx_camera(cam_name, cam, nyx_lights)
                nyx_lights = ()
            else:
                self.cameras[cam_name] = self.scene.add_camera(
                    res=(int(cam.resolution[0]), int(cam.resolution[1])),
                    fov=self._camera_fov_deg(cam),
                    near=float(cam.cam_cfg.near),
                    far=float(cam.cam_cfg.far),
                    GUI=False,
                )

        with _filter_native_build_warnings(
            self._is_nyx and self._quiet_native_warnings
        ):
            self.scene.build()

        self._prepare_visual_override_writes()
        self._robot_joint_map = JointQPosMap(self.robot, "robot")
        self._articulated_joint_map = (
            JointQPosMap(self.articulated, "articulated") if self.articulated is not None else None
        )
        # Anchors need the MuJoCo body names, so they are resolved on the first snapshot.
        self._robot_anchor = None
        self._articulated_anchor = None
        self._render_state = None

    def _add_nyx_camera(self, cam_name: str, cam: "CameraEntity", lights: Sequence[Dict[str, Any]] = ()):
        """Create one Nyx camera *sensor* for a SIMPLE layout camera.

        Nyx does not plug in as a ``Scene`` renderer: it is a Genesis sensor whose
        ``read()`` renders lazily. The initial pose is irrelevant -- it is overwritten from
        the MuJoCo camera state on the first :meth:`set_states`.
        """
        import genesis as gs
        from gs_nyx import nyx_py_renderer as npr
        from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions

        return self.scene.add_sensor(
            NyxCameraOptions(
                res=(int(cam.resolution[0]), int(cam.resolution[1])),
                fov=self._camera_fov_deg(cam),
                near=float(cam.cam_cfg.near),
                far=float(cam.cam_cfg.far),
                spp=self.nyx_spp,
                render_mode=npr.ERenderMode.FastPathTracer,
                denoise=True,
                # The plugin *unions* the light lists of every Nyx sensor into one scene,
                # so handing the same list to each camera would multiply the scene's
                # lighting by the number of cameras. They are scene-global: exactly one
                # sensor carries them (see `_build_scene`).
                lights=list(lights),
            )
        )

    def _apply_camera_pose(self, camera, transform: np.ndarray) -> None:
        """Point a camera at the pose MuJoCo computed for it.

        Both backends take the same OpenGL-convention transform (-Z forward, +Y up); the
        rasterizer consumes the matrix directly, while the Nyx sensor takes
        position/look-at/up. ``NyxCameraSensor.update_camera_pose`` is also the supported
        way to invalidate that sensor's image cache: with ``scene.t`` frozen at 0 the
        sensor's time-based staleness check never fires, so without it ``read()`` would
        return the previous frame (verified: the image is bit-identical otherwise).
        """
        if not self._is_nyx:
            camera.set_pose(transform=transform)
            return

        position = transform[:3, 3]
        camera.update_camera_pose(
            pos=tuple(float(v) for v in position),
            lookat=tuple(float(v) for v in (position - transform[:3, 2])),
            up=tuple(float(v) for v in transform[:3, 1]),
        )

    def _make_renderer(self):
        import genesis as gs

        if self.renderer_name == "raster":
            return gs.renderers.Rasterizer()
        if self.renderer_name == "raytracer":
            return gs.renderers.RayTracer()
        if self.renderer_name == "batch":
            return gs.renderers.BatchRenderer()
        if self.renderer_name == "nyx":
            # Nyx renders through a sensor, so the scene keeps the default rasterizer for
            # its visualizer bookkeeping; no rasterizer camera is created in this mode.
            return gs.renderers.Rasterizer()
        raise ValueError(f"[genesis] unknown renderer '{self.renderer_name}'")

    def _camera_fov_deg(self, cam: "CameraEntity") -> float:
        """Vertical FoV in degrees matching the SIMPLE camera intrinsics.

        Genesis (like MuJoCo) parameterizes a pinhole camera by its vertical FoV and
        always puts the principal point at the image center, so ``fov`` is derived from
        ``fy``; anisotropic focal lengths or off-center principal points cannot be
        represented and are reported instead of being silently dropped.
        """
        width, height = int(cam.resolution[0]), int(cam.resolution[1])
        fx, fy, cx, cy = float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy)

        if cam.cam_id not in self._warned_intrinsics:
            issues = []
            if not math.isclose(fx, fy, rel_tol=1e-3):
                issues.append(f"fx={fx:.2f} != fy={fy:.2f}")
            if not math.isclose(cx, 0.5 * width, abs_tol=0.5) or not math.isclose(cy, 0.5 * height, abs_tol=0.5):
                issues.append(f"principal point ({cx:.1f}, {cy:.1f}) != image center "
                              f"({0.5 * width:.1f}, {0.5 * height:.1f})")
            if issues:
                print(
                    f"[genesis] camera '{cam.cam_id}': {', '.join(issues)}. Genesis' pinhole "
                    "camera only supports a centered, isotropic pinhole model; rendering uses "
                    "fy and a centered principal point."
                )
            self._warned_intrinsics.add(cam.cam_id)

        return float(np.degrees(2.0 * np.arctan(0.5 * height / fy)))

    def _genesis_lights(self):
        """Map SIMPLE's layout lights onto Genesis lights (Phase-8 hook).

        SIMPLE authors lights for Isaac Sim: positions are expressed in the frame of a
        "light center" transform and intensities are in USD units, so both are converted
        here. A default directional light is kept when the layout has no lights so that
        the scene is never rendered black.
        """
        import genesis as gs

        lights = getattr(self.task.layout, "lights", []) if self.use_layout_lights else []
        if not lights:
            return [gs.options.vis.DirectionalLight(dir=(-1.0, -1.0, -1.0), color=(1.0, 1.0, 1.0), intensity=5.0)]

        max_lights = self._max_lights()
        if max_lights is not None and len(lights) > max_lights:
            if not self._warned_light_limit:
                print(
                    f"[genesis] the layout has {len(lights)} lights but the '{self.renderer_name}' "
                    f"renderer supports at most {max_lights}; using the first {max_lights} "
                    "(lighting parity with Isaac Sim is a known limitation)."
                )
                self._warned_light_limit = True
            lights = list(lights)[:max_lights]

        genesis_lights = []
        for light in lights:
            color = self._light_color(light)
            intensity = self._light_intensity(light)
            kind = str(getattr(light, "type", "") or "").lower()
            if kind == "directional":
                genesis_lights.append(
                    gs.options.vis.DirectionalLight(
                        dir=tuple(float(v) for v in light.light_direction),
                        color=color,
                        intensity=intensity,
                    )
                )
                continue
            # Point lights, and everything the rasterizer has no shape for: Genesis'
            # rasterizer has no spot light and no USD area light, so a spot or a
            # CylinderLight rig renders as a point light at the same place. Nyx does
            # support spots -- see `_nyx_lights` -- so this is a rasterizer limitation
            # rather than a property of the layout.
            genesis_lights.append(
                gs.options.vis.PointLight(
                    pos=tuple(float(v) for v in self._light_world_position(light)),
                    color=color,
                    intensity=intensity,
                )
            )
        return genesis_lights

    # -- layout lights -> backend lights ------------------------------------------------
    #
    # Both backends read the *same* `layout.lights`. `_genesis_lights` feeds the
    # rasterizer's `VisOptions`, `_nyx_lights` feeds the Nyx sensor. Neither knows anything
    # about a particular asset or task.

    @staticmethod
    def _is_renderer_native(light) -> bool:
        """Whether this light describes itself in terms a visual backend already has."""
        from simple.core.actor import RENDERER_LIGHT_TYPES

        return str(getattr(light, "type", "") or "").lower() in RENDERER_LIGHT_TYPES

    @staticmethod
    def _light_world_position(light) -> np.ndarray:
        """World position of a layout light.

        USD-authored rigs place the light inside a ``center_light_*`` frame; a
        renderer-native light is already in world coordinates, and composing it with an
        unset (identity) centre frame is a no-op, so one expression covers both.
        """
        import transforms3d as t3d

        # `or` must not be used to default these: a randomizer may hand us numpy arrays
        # (LightingDR stores a transforms3d quaternion), and `array or default` raises.
        def _vec(value, default):
            return np.asarray(default if value is None else value, dtype=np.float64)

        center_pos = _vec(getattr(light, "center_light_postion", None), [0.0, 0.0, 0.0])
        center_quat = _vec(getattr(light, "center_light_orientation", None), [1.0, 0.0, 0.0, 0.0])
        local_pos = _vec(getattr(getattr(light, "pose", None), "position", None), [0.0, 0.0, 0.0])
        return center_pos + t3d.quaternions.quat2mat(center_quat) @ local_pos

    @staticmethod
    def _light_color(light) -> Tuple[float, float, float]:
        """Explicit RGB when the light carries one, otherwise its colour temperature."""
        explicit = getattr(light, "light_color", None)
        if explicit is not None:
            return tuple(float(c) for c in explicit)
        temperature = getattr(light, "light_color_temperature", None)
        return color_temperature_to_rgb(6500.0 if temperature is None else float(temperature))

    def _light_intensity(self, light) -> float:
        """Intensity in the units the backend expects.

        ``light_intensity_scale`` exists to convert *USD* intensities, which is what the
        Isaac-authored rigs carry. A renderer-native light states its intensity in the
        backend's own units already, so scaling it would be wrong.
        """
        intensity = getattr(light, "light_intensity", None)
        raw = 0.0 if intensity is None else float(intensity)
        return raw if self._is_renderer_native(light) else raw * self.light_intensity_scale

    def _nyx_lights(self) -> List[Dict[str, Any]]:
        """Layout lights as Nyx light dicts, in the schema the installed plugin accepts.

        The bridge (`gs-nyx-plugin`) converts dicts of type ``directional`` / ``point`` /
        ``spot`` and raises on anything else, so only those three are emitted and only the
        properties that actually survive the conversion are filled in. Notably absent, and
        deliberately so: area lights, light radius/length, softness and ambient -- the
        installed plugin cannot express any of them, and emitting them would silently
        mislead. USD-authored rigs have no direct counterpart either; they degrade to
        ``point``, which is what the rasterizer already does with them.

        Returns an empty list when the layout declares no lights, which is what selects the
        :data:`NYX_DEFAULT_LIGHTS` fallback in :meth:`_resolved_nyx_lights`.
        """
        lights = getattr(self.task.layout, "lights", []) if self.use_layout_lights else []
        out: List[Dict[str, Any]] = []
        for light in lights or []:
            kind = str(getattr(light, "type", "") or "").lower()
            if not self._is_renderer_native(light):
                kind = "point"  # USD rigs (CylinderLight, ...) have no bridge counterpart
            entry: Dict[str, Any] = {
                "type": kind,
                "color": self._light_color(light),
                "intensity": self._light_intensity(light),
            }
            if kind in ("directional", "spot"):
                direction = getattr(light, "light_direction", None)
                if direction is None:
                    raise ValueError(
                        f"[genesis] light '{getattr(light, 'uid', '?')}' is a '{kind}' light "
                        "but declares no `light_direction`; direction is required for "
                        "directional and spot lights."
                    )
                entry["dir"] = tuple(float(v) for v in direction)
            if kind in ("point", "spot"):
                entry["pos"] = tuple(float(v) for v in self._light_world_position(light))
                light_range = getattr(light, "light_range", None)
                if light_range is not None:
                    entry["range"] = float(light_range)
            if kind == "spot":
                inner = getattr(light, "spot_inner_angle", None)
                outer = getattr(light, "spot_outer_angle", None)
                if inner is not None:
                    entry["inner_angle"] = float(inner)
                if outer is not None:
                    entry["outer_angle"] = float(outer)
            out.append(entry)
        return out

    def _resolved_nyx_lights(self) -> List[Dict[str, Any]]:
        """The light list the Nyx sensor is actually built with.

        Precedence, chosen so that no existing scene is silently darkened:

        1. an explicit ``nyx_lights=`` passed to the constructor wins;
        2. otherwise the layout's lights, when it declares any;
        3. otherwise :data:`NYX_DEFAULT_LIGHTS`, the pre-existing fallback.
        """
        if self._explicit_nyx_lights is not None:
            return list(self._explicit_nyx_lights)
        from_layout = self._nyx_lights()
        return from_layout if from_layout else list(NYX_DEFAULT_LIGHTS)

    def _max_lights(self) -> int | None:
        """Light budget of the active renderer (Genesis' rasterizer shader has a fixed one)."""
        if self.renderer_name != "raster":
            return None
        try:
            from genesis.ext.pyrender.constants import MAX_N_LIGHTS

            return int(MAX_N_LIGHTS)
        except ImportError:  # pragma: no cover - depends on Genesis internals
            return 4

    def _apply_lights(self) -> None:
        """Refresh lights between episodes without rebuilding the whole scene."""
        if not self.use_layout_lights or self.scene is None:
            return
        context = getattr(getattr(self.scene, "visualizer", None), "_context", None)
        if context is None or not hasattr(context, "add_light"):
            return
        try:
            # Replace *every* light: the ones created from VisOptions at build time are
            # owned by the pyrender scene, and the rasterizer has a hard light budget.
            pyrender_scene = context._scene
            for node in list(pyrender_scene.light_nodes):
                context.remove_node(node)
            for light in self._genesis_lights():
                context.add_light(light)
        except Exception as exc:  # pragma: no cover - depends on Genesis internals
            # Lighting is cosmetic (unlike state sync, which must never be swallowed):
            # report loudly and keep the lights the scene was built with.
            print(f"[genesis] could not refresh lights in-place ({exc}); keeping build-time lights.")

    def _place_fixed_base_robot(self) -> None:
        """Put a fixed-base robot where the layout says, since MuJoCo will never move it.

        ``MujocoSimulator._build_robot`` attaches the robot MJCF into a frame at the robot
        actor's pose, so that pose *is* the base transform for the whole episode.
        """
        if self.robot is None or self._robot_anchor is None or not self._robot_anchor.is_static:
            return
        actor = self.task.layout.actors["robot"]
        self.robot.set_pos(np.asarray(actor.pose.position, dtype=np.float64), relative=False)
        self.robot.set_quat(np.asarray(actor.pose.quaternion, dtype=np.float64), relative=False)

    def _activate_layout_objects(self) -> None:
        """Bind each layout actor instance to a pool slot; park every slot left over.

        The binding is rebuilt from scratch on every layout update, so an actor id can never
        inherit the slot -- or the state -- of the actor that used it in a previous episode.
        """
        for slots in self._object_pool.values():
            for slot in slots:
                slot.actor_id = None

        self.objects = {}
        for actor_id, actor in self._layout_objects().items():
            asset_key = _asset_key(actor.asset)
            slots = self._object_pool.get(asset_key, [])
            free = next((slot for slot in slots if slot.actor_id is None), None)
            if free is None:
                raise KeyError(
                    f"[genesis] no free Genesis entity for actor '{actor_id}' (asset "
                    f"{asset_key}, pool size {len(slots)}); the scene signature should have "
                    "triggered a rebuild."
                )
            free.actor_id = actor_id
            self.objects[actor_id] = free

        for slots in self._object_pool.values():
            for slot in slots:
                if slot.actor_id is None:
                    slot.entity.set_pos(PARKING_POSITION, relative=False)

        for actor_id, actor in self._layout_objects().items():
            slot = self.objects[actor_id]
            slot.entity.set_pos(np.asarray(actor.pose.position, dtype=np.float64), relative=False)
            slot.entity.set_quat(np.asarray(actor.pose.quaternion, dtype=np.float64), relative=False)

    # -- state synchronization ---------------------------------------------------------

    def step(self, mujoco_env: "MujocoSimulator | None" = None) -> None:
        """Copy the MuJoCo state into Genesis. **No Genesis physics is advanced.**

        This intentionally has the same signature as :meth:`IsaacSimSimulator.step`.
        Unlike a physics engine, nothing is integrated here: ``genesis.Scene.step()``
        is never called, so ``scene.t`` stays at 0 and the Genesis state is a pure
        function of the MuJoCo state (setting poses re-runs Genesis' forward
        kinematics for links and geoms, which is all the renderer needs).
        """
        if mujoco_env is not None:
            self.sync_states(mujoco_env)
        if self._is_nyx:
            # The Nyx mode cannot rely on the structural kinematic-entity guarantee (see the
            # class docstring), so the counter-based invariant is checked on every step
            # rather than only in tests. It is a handful of attribute reads.
            self.assert_no_physics_advanced()
        self.step_id += 1

    def sync_states(self, mujoco_env: "MujocoSimulator") -> int:
        """Pull a state snapshot out of MuJoCo and push it into Genesis."""
        snapshot = self.snapshot(mujoco_env)
        self.set_states(snapshot)
        return snapshot.step_id

    def _resolve_anchors(self, mujoco_env: "MujocoSimulator") -> None:
        """Bind the robot / articulated entities to the MuJoCo bodies they are synced from."""
        if self._robot_anchor is not None:
            return

        import mujoco

        model = mujoco_env.mjModel
        # Body 0 is MuJoCo's world body: it is pinned at the origin and shares its name
        # with the synthetic root Genesis creates for fixed-base MJCFs, so it must never
        # be used as an anchor.
        body_names = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)
        }
        self._robot_anchor = EntityAnchor(self.robot, body_names, "robot")
        self._place_fixed_base_robot()
        if self.articulated is not None:
            self._articulated_anchor = EntityAnchor(self.articulated, body_names, "articulated")
        self._classify_visual_overrides(model)

    def _get_render_state(self, mujoco_env: "MujocoSimulator") -> MujocoRenderState:
        """Scratch MuJoCo state for this model, allocated once and reused across frames.

        ``MujocoSimulator`` recompiles its model on every ``update_layout()``, so the
        scratch data is rebuilt whenever a different model object shows up.
        """
        if self._render_state is None or self._render_state.model is not mujoco_env.mjModel:
            self._render_state = MujocoRenderState(mujoco_env.mjModel)
        return self._render_state

    def snapshot(self, mujoco_env: "MujocoSimulator") -> MujocoStateSnapshot:
        """MuJoCo state needed by the visual twin, keyed by the Genesis asset names."""
        if self.robot is None:
            raise RuntimeError("[genesis] call update_layout() before synchronizing states")

        self._resolve_anchors(mujoco_env)
        assert self._robot_anchor is not None

        return snapshot_from_mujoco(
            mujoco_env,
            self._get_render_state(mujoco_env),
            robot_base_body=self._robot_anchor.link_name,  # None for a fixed base
            robot_joint_names=(
                self._robot_joint_map.single_dof_names if self._robot_joint_map else ()
            ),
            object_bodies=self.object_body_names(mujoco_env),
            primitive_bodies=tuple(self.primitives),
            camera_names=tuple(self.cameras),
            articulated_base_body=(
                self._articulated_anchor.link_name if self._articulated_anchor is not None else None
            ),
            visual_override_bodies=tuple(self.visual_overrides),
        )

    def object_body_names(self, mujoco_env: "MujocoSimulator") -> Dict[str, str]:
        """``{canonical actor id: MuJoCo body name}`` for the objects currently active.

        MuJoCo owns the body naming (it must disambiguate duplicate asset labels itself),
        so the mapping is taken from :attr:`MujocoSimulator.mj_object_body_names` rather
        than re-derived here.
        """
        mapping = getattr(mujoco_env, "mj_object_body_names", {})
        missing = [actor_id for actor_id in self.objects if actor_id not in mapping]
        if missing:
            raise KeyError(
                f"[genesis] MuJoCo has no body for actor instance(s) {sorted(missing)} "
                f"(known: {sorted(mapping)})"
            )
        return {actor_id: mapping[actor_id] for actor_id in self.objects}

    def set_states(self, states: MujocoStateSnapshot | Dict[str, Any]) -> None:
        """Overwrite the Genesis scene state with a MuJoCo state snapshot."""
        if isinstance(states, dict):
            states = MujocoStateSnapshot(**states)
        if self.scene is None or self.robot is None:
            raise RuntimeError("[genesis] call update_layout() before setting states")

        # 1. robot: floating base pose + joint angles (name-mapped, order-independent).
        # `robot_base` is the world pose of the anchor body (`robot_anchor_link`), which is
        # the base link itself unless Genesis kept a synthetic 'world' root for the asset.
        if states.robot_base is not None:
            base_pos, base_quat = states.robot_base.pos, states.robot_base.quat
            if self._robot_anchor is not None:
                base_pos, base_quat = self._robot_anchor.base_pose(base_pos, base_quat)
            self.robot.set_pos(base_pos, relative=False)
            self.robot.set_quat(base_quat, relative=False)
        if states.robot_joints:
            assert self._robot_joint_map is not None
            indices, values = self._robot_joint_map.resolve(states.robot_joints)
            self.robot.set_qpos(np.asarray(values, dtype=np.float64), qs_idx_local=indices)

        # 2. free rigid objects, keyed by canonical actor-instance id
        for actor_id, body in states.objects.items():
            slot = self.objects.get(actor_id)
            if slot is None:
                raise KeyError(
                    f"[genesis] MuJoCo reports object instance '{actor_id}' which has no "
                    f"Genesis entity (active: {sorted(self.objects)})"
                )
            slot.entity.set_pos(body.pos, relative=False)
            slot.entity.set_quat(body.quat, relative=False)

        # 3. static primitives (tables) and ground plane: MuJoCo owns their final pose
        for name, body in states.primitives.items():
            entity = self.primitives.get(name)
            if entity is None:
                raise KeyError(f"[genesis] no Genesis entity for primitive '{name}'")
            entity.set_pos(body.pos, relative=False)
            entity.set_quat(body.quat, relative=False)

        if states.ground is not None and self.ground is not None:
            self.ground.set_pos(states.ground.pos, relative=False)

        # 4. articulated object: root transform + articulated joint positions
        if self.articulated is not None:
            if states.articulated_base is not None:
                base_pos, base_quat = states.articulated_base.pos, states.articulated_base.quat
                if self._articulated_anchor is not None:
                    base_pos, base_quat = self._articulated_anchor.base_pose(base_pos, base_quat)
                self.articulated.set_pos(base_pos, relative=False)
                self.articulated.set_quat(base_quat, relative=False)
            if states.articulated_joints:
                assert self._articulated_joint_map is not None
                indices, values = self._articulated_joint_map.resolve(states.articulated_joints)
                self.articulated.set_qpos(np.asarray(values, dtype=np.float64), qs_idx_local=indices)

        # 4b. visual overrides
        self._write_visual_overrides(states)

        # 5. cameras follow the MuJoCo camera state (mounted cameras included)
        missing = [
            name
            for name in self.cameras
            if name not in states.cameras and name not in self._manual_cameras
        ]
        if missing:
            raise KeyError(
                f"[genesis] no MuJoCo camera state for {sorted(missing)}; those cameras "
                "would render from a stale pose"
            )
        for cam_name, cam_state in states.cameras.items():
            if cam_name in self._manual_cameras:
                continue
            camera = self.cameras.get(cam_name)
            if camera is None:
                raise KeyError(f"[genesis] unknown camera '{cam_name}' in the state snapshot")
            self._apply_camera_pose(camera, cam_state.transform)

    def get_states(self) -> Dict[str, Any]:
        """Read the current *Genesis* state back, in the same layout as the snapshot.

        Used by the synchronization tests / debug tooling to assert
        ``genesis_state == mujoco_state`` after a sync.
        """
        if self.robot is None:
            raise RuntimeError("[genesis] call update_layout() before reading states")

        robot_qpos = _as_numpy(self.robot.get_qpos())
        joint_indices = {
            joint.name: list(joint.qs_idx_local)[0]
            for joint in self.robot.joints
            if len(list(joint.qs_idx_local)) == 1
        }

        anchor_name = self.robot_anchor_link
        robot_anchor_link = self.robot.get_link(anchor_name) if anchor_name else self.robot.base_link
        states: Dict[str, Any] = {
            "step_id": self.step_id,
            # Reported for the anchor link so that it can be compared against, and fed back
            # as, a MuJoCo snapshot. Fixed-base robots have no anchor; their base link pose
            # is reported instead and is not synchronized per frame.
            "robot_base": BodyState(
                pos=_as_numpy(robot_anchor_link.get_pos(relative=False)),
                quat=_as_numpy(robot_anchor_link.get_quat(relative=False)),
            ),
            "robot_joints": {name: float(robot_qpos[idx]) for name, idx in joint_indices.items()},
            "objects": {
                actor_id: BodyState(
                    pos=_as_numpy(slot.entity.get_pos(relative=False)),
                    quat=_as_numpy(slot.entity.get_quat(relative=False)),
                )
                for actor_id, slot in self.objects.items()
            },
            "primitives": {
                name: BodyState(
                    pos=_as_numpy(entity.get_pos(relative=False)),
                    quat=_as_numpy(entity.get_quat(relative=False)),
                )
                for name, entity in self.primitives.items()
            },
            "cameras": {
                name: CameraState(transform=np.asarray(camera.transform, dtype=np.float64), fovy=float(camera.fov))
                for name, camera in self.cameras.items()
            },
        }

        if self.articulated is not None:
            articulated_qpos = _as_numpy(self.articulated.get_qpos())
            articulated_anchor = self.articulated.get_link(
                self._articulated_anchor.link_name
                if self._articulated_anchor is not None
                else self.articulated.base_link.name
            )
            states["articulated_base"] = BodyState(
                pos=_as_numpy(articulated_anchor.get_pos(relative=False)),
                quat=_as_numpy(articulated_anchor.get_quat(relative=False)),
            )
            states["articulated_joints"] = {
                joint.name: float(articulated_qpos[list(joint.qs_idx_local)[0]])
                for joint in self.articulated.joints
                if len(list(joint.qs_idx_local)) == 1
            }
        return states

    @property
    def robot_anchor_link(self) -> str | None:
        """Body the robot pose is synchronized through; None for a fixed-base robot."""
        if self._robot_anchor is not None:
            return self._robot_anchor.link_name
        if self.robot is None:
            raise RuntimeError("[genesis] call update_layout() first")
        return self.robot.base_link.name

    @property
    def articulated_anchor_link(self) -> str | None:
        """Name of the link/body the articulated object's root is synchronized through."""
        if self._articulated_anchor is not None:
            return self._articulated_anchor.link_name
        return None if self.articulated is None else self.articulated.base_link.name

    def assert_no_physics_advanced(self) -> None:
        """Fail loudly if anything ever advanced the Genesis simulation.

        ``mujoco_genesis`` requires a single physics authority; if Genesis had been
        stepped, the two engines would silently diverge. Checks every counter Genesis
        advances on a step -- the scene clock, the simulator's global step index and its
        simulated time -- plus the structural guarantee that the rigid (dynamics) solver
        owns no entity at all, since every entity is created kinematic.
        """
        if self.scene is None:
            return

        counters = {"scene.t": getattr(self.scene, "t", 0)}
        sim = getattr(self.scene, "sim", None)
        if sim is not None:
            counters["sim.cur_step_global"] = getattr(sim, "cur_step_global", 0)
            counters["sim.cur_t"] = getattr(sim, "cur_t", 0.0)
        advanced = {name: value for name, value in counters.items() if value}
        if advanced:
            raise RuntimeError(
                f"[genesis] Genesis physics advanced ({advanced}). In mujoco_genesis mode "
                "MuJoCo is the only physics authority; Genesis must never be stepped."
            )

        if self._is_nyx:
            # The Nyx plugin can only render rigid-solver geometry, so this mode cannot use
            # the kinematic material (see the class docstring). The counters above are then
            # the guarantee that nothing was integrated: Scene.step() is never called.
            return

        rigid_solver = getattr(self.scene, "rigid_solver", None)
        if rigid_solver is not None and getattr(rigid_solver, "is_active", False):
            raise RuntimeError(
                "[genesis] the Genesis rigid (dynamics) solver is active; renderer entities "
                "must be created with gs.materials.Kinematic() so no dynamics state exists."
            )

    # -- rendering ---------------------------------------------------------------------

    def render(self, *args, **kwargs) -> Dict[str, np.ndarray]:
        """Render every camera. Returns ``{camera_name: uint8 (H, W, 3)}`` like Isaac Sim."""
        if self.scene is None:
            raise RuntimeError("[genesis] call update_layout() before rendering")

        if self._is_nyx:
            return self._render_nyx()

        render_products: Dict[str, np.ndarray] = {}
        for index, (cam_name, camera) in enumerate(self.cameras.items()):
            # Rendering a camera first refreshes Genesis' render transforms for the whole
            # scene. That refresh is keyed on the scene clock, which never advances here (no
            # physics), so it has to be forced -- but only once per frame: the remaining
            # cameras of the same frame observe the very same state, and their own
            # `update_scene(force_render=False)` early-returns instead of redoing the work.
            # Camera poses are applied eagerly by `set_pose`, independently of this refresh.
            rgb, _, _, _ = camera.render(rgb=True, force_render=(index == 0))
            frame = _as_numpy(rgb)
            if frame.ndim == 4:  # batch renderer returns (n_envs, H, W, C)
                frame = frame[0]
            if frame.shape[-1] != 3:
                frame = frame[..., :3]
            if frame.dtype != np.uint8:
                frame = np.clip(frame * 255.0 if frame.max() <= 1.0 else frame, 0, 255).astype(np.uint8)
            # The rasterizer already hands back a contiguous uint8 HxWx3 array, so this is a
            # no-op there rather than a second copy of every image.
            render_products[cam_name] = np.ascontiguousarray(frame)
        return render_products

    def _render_nyx(self) -> Dict[str, np.ndarray]:
        """Render every Nyx sensor for the state MuJoCo was last synchronized from.

        Two refreshes are needed, and neither is ``Scene.step()``:

        1. ``visualizer.update_visual_states(force_render=True)`` pushes the entity poses
           written by :meth:`set_states` into the solver's *visual* geometry transforms
           (``dyn_state.vgeoms``), which is what the Nyx bridge uploads. The plugin calls
           the same method internally but without forcing it, and that call early-returns
           while ``scene.t`` is frozen -- measured: without this the re-render stays within
           the path tracer's own sampling noise (0.12 vs 1.41 mean abs difference).
        2. The sensors were marked stale by :meth:`_apply_camera_pose` during
           :meth:`set_states`; otherwise ``read()`` would return its cached image.
        """
        self.scene.visualizer.update_visual_states(force_render=True)

        render_products: Dict[str, np.ndarray] = {}
        for cam_name, sensor in self.cameras.items():
            rgb = sensor.read().rgb
            if rgb.ndim == 4:  # (B, H, W, 3) -- this backend is single-env
                rgb = rgb[0]
            render_products[cam_name] = np.ascontiguousarray(rgb.cpu().numpy())
        return render_products

    # -- debug / validation ------------------------------------------------------------

    def compare_link_transforms(
        self,
        mujoco_env: "MujocoSimulator",
        link_names: Iterable[str] | None = None,
        *,
        entity: str = "robot",
    ) -> List[Dict[str, Any]]:
        """Compare ``T_mujoco(link)`` with ``T_genesis(link)`` for one entity's links.

        ``entity`` selects which Genesis entity to compare: ``"robot"`` (the default) or
        ``"articulated"`` for the scene's articulated object.

        Returns one record per link with the translational error (metres) and the
        rotational error (degrees). Link names are matched by name between the MuJoCo
        body and the Genesis link (both come from the same MJCF). The MuJoCo side is read
        from the scratch render state, so the comparison is against the kinematics of the
        *current* ``qpos`` rather than the live ``xpos`` left over from the previous step.
        """
        target = {"robot": self.robot, "articulated": self.articulated}.get(entity)
        if entity not in ("robot", "articulated"):
            raise ValueError(f"[genesis] unknown entity '{entity}'")
        if target is None:
            raise RuntimeError(
                f"[genesis] no '{entity}' entity: call update_layout() first, and check the "
                f"layout actually contains one"
            )

        render_data = self._get_render_state(mujoco_env).refresh(mujoco_env.mjData)

        genesis_links = {link.name: link for link in target.links}
        if link_names is None:
            link_names = list(genesis_links)

        report: List[Dict[str, Any]] = []
        for name in link_names:
            link = genesis_links.get(name)
            if link is None:
                raise KeyError(
                    f"[genesis] link '{name}' not found in the Genesis {entity} entity "
                    f"(known: {sorted(genesis_links)[:10]}...)"
                )
            mj_body = render_data.body(name)
            mj_pos = np.asarray(mj_body.xpos, dtype=np.float64)
            mj_quat = np.asarray(mj_body.xquat, dtype=np.float64)
            gs_pos = _as_numpy(link.get_pos(relative=False)).astype(np.float64)
            gs_quat = _as_numpy(link.get_quat(relative=False)).astype(np.float64)
            report.append(
                {
                    "link": name,
                    "pos_error": float(np.linalg.norm(mj_pos - gs_pos)),
                    "rot_error_deg": _quat_angle_deg(mj_quat, gs_quat),
                    "mujoco_pos": mj_pos,
                    "genesis_pos": gs_pos,
                }
            )
        return report

    # -- domain randomization hooks (Phase 8) -------------------------------------------

    def set_camera_parameters(
        self,
        cam_name: str,
        *,
        transform: np.ndarray | None = None,
        pos: Sequence[float] | None = None,
        lookat: Sequence[float] | None = None,
        up: Sequence[float] | None = None,
        follow_mujoco: bool | None = None,
    ) -> None:
        """Visual camera DR hook.

        Setting an explicit pose detaches the camera from the MuJoCo camera state
        (otherwise the next :meth:`step` would immediately overwrite it); pass
        ``follow_mujoco=True`` to re-attach it. Intrinsics (resolution/FoV) are fixed at
        scene build time in Genesis and are therefore taken from the layout, which
        triggers a rebuild through the structural signature when they change.
        """
        camera = self.cameras.get(cam_name)
        if camera is None:
            raise KeyError(f"[genesis] unknown camera '{cam_name}' (known: {sorted(self.cameras)})")

        if transform is not None or pos is not None or lookat is not None or up is not None:
            camera.set_pose(transform=transform, pos=pos, lookat=lookat, up=up)
            self._manual_cameras.add(cam_name)
        if follow_mujoco:
            self._manual_cameras.discard(cam_name)

    def set_light_parameters(self, lights: Sequence["Light"] | None = None) -> None:
        """Visual lighting DR hook: re-apply the layout lights (or an explicit list).

        Physics DR stays on the MuJoCo side; this only touches Genesis' visuals.
        """
        if lights is not None:
            self.task.layout.lights = list(lights)
        self._apply_lights()

    def set_material_parameters(self, overrides: Dict[str, Any]) -> None:
        """Visual material DR hook -- **not implemented yet**.

        The overrides are recorded (so a caller can inspect what was requested) and then
        this raises: Genesis surfaces are fixed once ``Scene.build()`` has run, so material
        randomization needs a scene rebuild path that this first pass deliberately leaves
        out. It raises rather than silently ignoring the request.
        """
        self._material_overrides.update(overrides)
        raise NotImplementedError(
            "[genesis] material domain randomization is not implemented yet; the overrides "
            "were recorded but Genesis surfaces cannot be changed after Scene.build()."
        )
