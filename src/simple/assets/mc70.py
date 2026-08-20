"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

MC70 CNC machining centre, as a SIMPLE articulated scene asset.

The model is vendored in ``data/assets/mc70`` (see its ``SOURCE.md``); everything declared
here was read back from that MJCF rather than assumed, and ``scripts/tests/test_mc70.py``
pins all of it.

The machine is a *scene asset*, not a robot: it has a fixed base and one movable part.
SIMPLE's generic articulated-object path carries it end to end -- MuJoCo owns the physics,
the state snapshot carries the root pose plus the movable joints, and the Genesis twin is
driven from that. The metadata below is what lets the generic path work without any
MC70-specific branch in the engines.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

from simple.assets.asset_manager import AssetManager
from simple.assets.articulate import ArticulatedObjectAsset
from simple.core.asset import VisualOverride
from simple.utils import resolve_data_path

#: The only movable joint in the model. Prismatic: the door *slides*, it does not swing.
DOOR_JOINT = "door_slide"

#: Travel of ``door_slide`` in metres, straight from the MJCF. Growing values retract the
#: door along the model's -X axis.
DOOR_RANGE: Tuple[float, float] = (0.0, 0.8)

#: Position actuator on the door, so a scene can drive it without touching qpos.
DOOR_ACTUATOR = "door_position"

#: Body carrying the whole machine. It is the root of the asset subtree and, unlike the
#: MJCF ``world`` body, it exists in both MuJoCo and Genesis, so it is what the state
#: bridge synchronizes the asset's root pose through.
BASE_BODY = "mc70_rotated"

#: The static machine body and the movable door.
STATIC_BODY = "mc70"
DOOR_BODY = "door"

#: Canonical handle frame. Rigidly attached to the door; see the asset's SOURCE.md for how
#: its position and orientation were derived from the handle collision meshes.
HANDLE_SITE = "door_handle_site"

#: The two door collision meshes that make up the graspable handle bar.
HANDLE_COLLISION_MESHES: Tuple[str, ...] = (
    "mc70_door_collision_13",
    "mc70_door_collision_17",
)

#: Where the machine actually stands inside its own model. The meshes keep the CAD
#: coordinate system, so the machine sits ~29 m from the asset origin: this is the measured
#: footprint centre at floor level, for a scene that needs to compensate. Orientation is
#: identity -- the machine's axes are already model-axis-aligned, with the operating side
#: at -Y and the door retracting along -X.
MACHINE_OFFSET: Tuple[float, float, float] = (13.801, -24.8328, -0.0227)

#: Measured extent of the machine, metres.
MACHINE_SIZE: Tuple[float, float, float] = (2.2348, 2.3939, 3.2537)

#: Textured render meshes, one per MuJoCo body, replacing the MJCF's flat-colour visuals.
#: See ``visual/SOURCE.md`` for how they were produced and validated.
STATIC_VISUAL = "assets/mc70/visual/mc70_static.glb"
DOOR_VISUAL = "assets/mc70/visual/mc70_door.glb"

#: ``T_body_visual`` for both bodies: a 180 deg rotation about Z and no translation.
#:
#: The GLBs keep the CAD coordinate system they were authored in, which is the MJCF's mesh
#: frame turned by 180 deg about Z. The rotation was *derived*, not fitted: with the door
#: closed, the union of the two GLBs and the union of the MJCF's 56 visual meshes agree to
#: a bidirectional Hausdorff distance of 3.9e-6 m under exactly this transform (the
#: float32 vertex spacing at the machine's ~29 m from the asset origin is ~2e-6 m).
#: ``scripts/tests/test_visual_overrides.py`` re-derives and pins it.
VISUAL_QUAT: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)  # (w, x, y, z)


class MC70Asset(ArticulatedObjectAsset):
    """The MC70 as an articulated asset with a fixed base and a sliding door."""

    #: Joints the simulators should track. Declared rather than discovered, so the model
    #: keeps readable joint names instead of SIMPLE's ``articulate_joint*`` convention.
    movable_joints: Tuple[str, ...] = (DOOR_JOINT,)

    #: Body whose world pose represents the asset root, for the state snapshot.
    base_body: str = BASE_BODY

    door_joint: str = DOOR_JOINT
    door_actuator: str = DOOR_ACTUATOR
    door_range: Tuple[float, float] = DOOR_RANGE
    door_body: str = DOOR_BODY
    static_body: str = STATIC_BODY
    handle_site: str = HANDLE_SITE
    handle_collision_meshes: Tuple[str, ...] = HANDLE_COLLISION_MESHES
    machine_offset: Tuple[float, float, float] = MACHINE_OFFSET
    machine_size: Tuple[float, float, float] = MACHINE_SIZE

    #: One textured render mesh per MuJoCo body. Declaring these makes the visual backend
    #: render the GLBs instead of the MJCF's own visual geoms -- never both -- while
    #: MuJoCo keeps every geom it needs for physics. Purely a rendering statement: nothing
    #: here reaches the physics model.
    visual_overrides: Tuple[VisualOverride, ...] = (
        VisualOverride(body=STATIC_BODY, path=STATIC_VISUAL, quat=VISUAL_QUAT),
        VisualOverride(body=DOOR_BODY, path=DOOR_VISUAL, quat=VISUAL_QUAT),
    )

    def __init__(
        self,
        uid: str,
        mjcf_path: str,
        articulate_init_joint_qpos: Dict[str, float] | None = None,
    ) -> None:
        super().__init__(
            uid=uid,
            label="mc70",
            name="MC70 CNC machining centre",
            usd_path=None,  # no USD exists for this asset: mujoco / mujoco_genesis only
            mjcf_path=mjcf_path,
            description=(
                "A CNC machining centre with a sliding front door. Fixed base; the door is "
                "the only movable part."
            ),
            articulate_init_joint_qpos=articulate_init_joint_qpos,
        )

    def __repr__(self) -> str:
        return f"MC70Asset(uid={self.uid}, door={self.door_joint})"

    @classmethod
    def door_qpos(cls, fraction: float) -> float:
        """Door position for ``fraction`` of the full travel, 0 closed to 1 fully open."""
        low, high = cls.door_range
        return low + float(fraction) * (high - low)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "res_id": "mc70",
            "uid": self.uid,
            "label": self.label,
            "name": self.name,
            "usd_path": self.usd_path,
            "mjcf_path": self.mjcf_path,
            "description": self.description,
            "articulate_init_joint_qpos": self.articulate_init_joint_qpos,
        }


class MC70AssetManager(AssetManager):
    """Loads the vendored MC70. Single asset, so ``asset_id`` is only a name check."""

    src_dir: str = "assets/mc70"
    asset_ids: Tuple[str, ...] = ("mc70",)

    def __init__(self, src_dir: str | None = None) -> None:
        if src_dir is not None:
            self.src_dir = src_dir

    def load(
        self,
        asset_id: str = "mc70",
        articulate_init_joint_qpos: Dict[str, float] | None = None,
    ) -> MC70Asset:
        if asset_id not in self.asset_ids:
            raise ValueError(f"unknown MC70 asset '{asset_id}', available: {self.asset_ids}")
        mjcf_path = os.path.join(self.src_dir, f"{asset_id}.xml")
        resolve_data_path(mjcf_path)  # vendored in this repository: a miss is a real error
        return MC70Asset(
            uid=asset_id,
            mjcf_path=mjcf_path,
            articulate_init_joint_qpos=articulate_init_joint_qpos,
        )

    def sample(self, exclude: list[str] | None = None) -> MC70Asset:
        return self.load()

    def __len__(self) -> int:
        return len(self.asset_ids)


# Registered after the class statement rather than with `@AssetManager.register`: that
# decorator returns None, so decorating would leave the module-level name unbound.
AssetManager.register("mc70")(MC70AssetManager)
