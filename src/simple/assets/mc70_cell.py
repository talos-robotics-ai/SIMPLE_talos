"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

The MC70 work cell: the machine with its table jogged out, plus the parts around it.

The cell is the Blender scene in ``completeScene/scene_complete.blend`` -- an MC70, its
internal work table and vise, a Brembo brake caliper, an external workbench and a pad --
turned into SIMPLE assets. That scene is the source of truth for every pose, mesh and
material here; ``data/assets/mc70_cell/SOURCE.md`` records how the files were generated
and what was checked against what.

Two assets, split the way the physics splits them:

* :class:`MC70CellAsset` -- everything welded down. The machine, the relocated work table
  and vise, and the workbench and pad are all bodies of one generated MJCF, because none
  of them ever moves. It is an articulated asset for exactly one reason: the door.
* :class:`BremboBrakeAsset` -- the cell's one free rigid body.

**Nothing here touches ``data/assets/mc70``.** The generated MJCF reaches the vendored
meshes through ``meshdir``, so the existing MC70 asset and the task built on it are
unaffected by anything in this module.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Tuple

from simple.assets.asset_manager import AssetManager
from simple.assets.mc70 import DOOR_RANGE, MC70Asset, VISUAL_QUAT
from simple.core.asset import Asset, VisualOverride
from simple.utils import resolve_data_path

#: Everything generated from the Blender scene lives under here.
CELL_DIR = "assets/mc70_cell"

#: What the exporter wrote out of the .blend: reference frames, collision boxes, the
#: machine placement. The scene reads its poses from this rather than hard-coding them,
#: so re-running the build scripts is all it takes to follow the Blender file.
GEOMETRY_FILE = f"{CELL_DIR}/cell_geometry.json"

#: MuJoCo bodies the generated model adds beyond the vendored MC70's own. All jointless,
#: so MuJoCo welds them; they exist to give each part its own frame and render mesh.
TABLE_BODY = "cnc_table"
BENCH_BODY = "workbench"
PAD_BODY = "workbench_pad"

#: The free body, named for the MuJoCo body the engine derives from the asset's label.
BRAKE_BODY = "brembo_brake"

#: One render mesh per MuJoCo body. The machine GLB carries the 735 parts that stayed put
#: and the table GLB the 21 that moved, so between them they are the Blender scene's 756
#: static meshes exactly once each -- nothing drawn twice, nothing missing.
MACHINE_VISUAL = f"{CELL_DIR}/visual/mc70_machine.glb"
DOOR_VISUAL = f"{CELL_DIR}/visual/mc70_door.glb"
TABLE_VISUAL = f"{CELL_DIR}/visual/cnc_table.glb"
BENCH_VISUAL = f"{CELL_DIR}/visual/workbench.glb"
PAD_VISUAL = f"{CELL_DIR}/visual/workbench_pad.glb"
BRAKE_VISUAL = f"{CELL_DIR}/visual/brembo_brake.glb"

BRAKE_COLLISION_DIR = f"{CELL_DIR}/brembo"

#: Measured extent of the brake caliper, metres. ``BRAKE_frame`` is its bottom-face
#: centre, and that is what the GLB and the convex pieces are written about, so placing
#: the body at that frame needs no offset.
BRAKE_SIZE: Tuple[float, float, float] = (0.150002, 0.320000, 0.090001)

_GEOMETRY: Dict[str, Any] | None = None


def cell_geometry() -> Dict[str, Any]:
    """The exported Blender geometry, read once and cached.

    Cached because a scene rebuild per episode would otherwise re-read it every time, and
    the file is generated output that cannot change while the process runs.
    """
    global _GEOMETRY
    if _GEOMETRY is None:
        with open(resolve_data_path(GEOMETRY_FILE)) as handle:
            _GEOMETRY = json.load(handle)
    return _GEOMETRY


def door_open_qpos(fraction: float = 1.0) -> float:
    """``door_slide`` for a door that starts open. ``1.0`` is the full 0.8 m travel."""
    low, high = DOOR_RANGE
    return low + float(fraction) * (high - low)


class MC70CellAsset(MC70Asset):
    """The MC70 with the work table where the Blender scene puts it, plus the furniture.

    Everything the door needs -- ``door_slide``, its 0-0.8 m range, the ``door_position``
    actuator, ``door_handle_site``, the two handle collision meshes -- is inherited
    unchanged from :class:`~simple.assets.mc70.MC70Asset`, because the generated MJCF
    carries the vendored model's door verbatim. Only the model path and the render meshes
    differ.
    """

    #: Five bodies rather than two. The machine and door GLBs are written in the same CAD
    #: frame as the vendored asset's -- checked against them vertex for vertex -- so they
    #: take the same ``VISUAL_QUAT``, and ``cnc_table`` sits at the machine body's origin
    #: so it takes it too. The workbench and pad stand at their own Blender reference
    #: frames with world-aligned axes, so their meshes need no correction at all.
    visual_overrides: Tuple[VisualOverride, ...] = (
        VisualOverride(body=MC70Asset.static_body, path=MACHINE_VISUAL, quat=VISUAL_QUAT),
        VisualOverride(body=MC70Asset.door_body, path=DOOR_VISUAL, quat=VISUAL_QUAT),
        VisualOverride(body=TABLE_BODY, path=TABLE_VISUAL, quat=VISUAL_QUAT),
        VisualOverride(body=BENCH_BODY, path=BENCH_VISUAL),
        VisualOverride(body=PAD_BODY, path=PAD_VISUAL),
    )

    table_body: str = TABLE_BODY
    bench_body: str = BENCH_BODY
    pad_body: str = PAD_BODY

    def __repr__(self) -> str:
        return f"MC70CellAsset(uid={self.uid}, door={self.door_joint})"

    def to_dict(self) -> Dict[str, Any]:
        return dict(super().to_dict(), res_id="mc70_cell")


class BremboBrakeAsset(Asset):
    """The Brembo caliper: the cell's one free rigid body.

    Convex-decomposed rather than hulled whole -- the caliper is a C over the disc slot,
    and its convex hull would fill that slot and foul the vise it sits in.

    ``label`` is what :meth:`simple.engines.mujoco.MujocoEngine._build_object` names the
    MuJoCo body, and the visual override keys off that same name, so both come from
    :data:`BRAKE_BODY` rather than being written out twice.
    """

    label: str = BRAKE_BODY
    name: str = "Brembo brake caliper"
    description: str = "A Brembo brake caliper, resting in the CNC's vise."
    size: Tuple[float, float, float] = BRAKE_SIZE

    #: ``T_body_visual`` is the identity: the GLB was exported about ``BRAKE_frame``, and
    #: the layout puts the body at that same frame.
    visual_overrides: Tuple[VisualOverride, ...] = (
        VisualOverride(body=BRAKE_BODY, path=BRAKE_VISUAL),
    )

    def __init__(self, uid: str = BRAKE_BODY) -> None:
        super().__init__(
            uid=uid,
            usd_path=None,  # no USD exists for this asset: mujoco / mujoco_genesis only
            collision_mesh_curobo=None,
            collision_meshes_mujoco=_convex_pieces(BRAKE_COLLISION_DIR),
        )
        # SpatialAnnotated's shape, so anything that probes an object asset for spatial
        # annotations finds the fields rather than an AttributeError. Nothing is annotated
        # yet: the cell has no canonical grasps.
        self.keypoints: Dict[str, Any] = {}
        self.axes: Dict[str, Any] = {}
        self.stable_poses: list = []

    def __repr__(self) -> str:
        return f"BremboBrakeAsset(uid={self.uid}, pieces={len(self.collision_meshes_mujoco)})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "res_id": "cell_object",
            "uid": self.uid,
            "label": self.label,
            "name": self.name,
            "usd_path": self.usd_path,
            "description": self.description,
        }


def _convex_pieces(directory: str) -> list:
    """The convex pieces for a mesh object, in a stable order.

    Sorted rather than left in directory order: MuJoCo geom names are derived from the
    index, so a shuffled listing would silently rename geoms between runs.
    """
    root = resolve_data_path(directory)
    pieces = sorted(name for name in os.listdir(root)
                    if name.startswith("convex_piece") and name.endswith(".obj"))
    if not pieces:
        raise FileNotFoundError(f"no convex pieces under {root}")
    return [os.path.join(root, name) for name in pieces]


class MC70CellAssetManager(AssetManager):
    """Loads the generated cell model. One asset, so ``asset_id`` is only a name check."""

    src_dir: str = CELL_DIR
    asset_ids: Tuple[str, ...] = ("mc70_cell",)

    def __init__(self, src_dir: str | None = None) -> None:
        if src_dir is not None:
            self.src_dir = src_dir

    def load(
        self,
        asset_id: str = "mc70_cell",
        articulate_init_joint_qpos: Dict[str, float] | None = None,
    ) -> MC70CellAsset:
        if asset_id not in self.asset_ids:
            raise ValueError(
                f"unknown MC70 cell asset '{asset_id}', available: {self.asset_ids}")
        mjcf_path = os.path.join(self.src_dir, f"{asset_id}.xml")
        resolve_data_path(mjcf_path)  # generated into this repository: a miss is a real error
        return MC70CellAsset(
            uid=asset_id,
            mjcf_path=mjcf_path,
            articulate_init_joint_qpos=articulate_init_joint_qpos,
        )

    def sample(self, exclude: list | None = None) -> MC70CellAsset:
        return self.load()

    def __len__(self) -> int:
        return len(self.asset_ids)


class CellObjectAssetManager(AssetManager):
    """The cell's loose objects. Only the Brembo so far -- everything else is welded."""

    asset_ids: Tuple[str, ...] = (BRAKE_BODY,)

    def load(self, asset_id: str = BRAKE_BODY) -> BremboBrakeAsset:
        if asset_id not in self.asset_ids:
            raise ValueError(
                f"unknown cell object '{asset_id}', available: {self.asset_ids}")
        return BremboBrakeAsset()

    def sample(self, exclude: list | None = None) -> BremboBrakeAsset:
        return self.load()

    def __len__(self) -> int:
        return len(self.asset_ids)


# Registered after the class statements rather than with ``@AssetManager.register``: that
# decorator returns None, so decorating would leave the module-level names unbound.
AssetManager.register("mc70_cell")(MC70CellAssetManager)
AssetManager.register("cell_object")(CellObjectAssetManager)
