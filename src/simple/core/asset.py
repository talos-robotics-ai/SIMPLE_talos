"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.
"""

from dataclasses import dataclass
from typing import Any, Tuple


@dataclass(frozen=True)
class VisualOverride:
    """Render a standalone visual asset in place of one MuJoCo body's own visuals.

    An asset declares these when its MJCF carries geometry good enough for physics but not
    for rendering: a photogrammetric or CAD-exported mesh can then be attached to a MuJoCo
    body without touching the model the physics runs on. MuJoCo stays authoritative -- the
    override contributes no bodies, joints, geoms or collision, only pixels -- and the
    visual backend places it at ``T_world_body @ T_body_visual`` every frame, so it follows
    whatever the physics does to that body.

    The mechanism is asset-agnostic: any asset exposing ``visual_overrides`` is picked up,
    and nothing in the engines names a particular asset or body.

    Attributes:
        body: MuJoCo body whose world pose drives this visual. Must exist in the compiled
            model; the visual backend raises if it does not.
        path: Data-relative path to the visual mesh (``.glb``, ``.obj``, ...), resolved
            through :func:`simple.utils.resolve_data_path`.
        pos: Translation of ``T_body_visual``, in the body frame, metres.
        quat: Rotation of ``T_body_visual`` as ``(w, x, y, z)``. Identity by default.
        scale: Uniform scale applied to the visual mesh.
    """

    body: str
    path: str
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    scale: float = 1.0


class Asset:

    uid: str
    # name: str
    usd_path: str # TODO move to sub asset classes
    collision_mesh_curobo: str 
    collision_meshes_mujoco: list[str] 

    def __init__(
        self, 
        uid: str, # name: str, 
        usd_path: str,
        collision_mesh_curobo: str,
        collision_meshes_mujoco: list[str]
    ) -> None:
        self.uid = uid
        # self.name = name
        self.usd_path = usd_path
        self.collision_mesh_curobo = collision_mesh_curobo
        self.collision_meshes_mujoco = collision_meshes_mujoco
    
    # def to_dict(self) -> dict[str, Any]:
    #     pass

class ArticulatedAsset:
    uid: str
    # name: str
    usd_path: str   | None
    mjcf_path: str

    #: Optional per-body render replacements; see :class:`VisualOverride`. Empty means the
    #: asset renders from its MJCF, which is the path every existing asset takes.
    visual_overrides: Tuple[VisualOverride, ...] = ()

    def __init__(self, uid: str, usd_path: str | None, mjcf_path: str) -> None:
        self.uid = uid
        self.usd_path = usd_path
        self.mjcf_path = mjcf_path


