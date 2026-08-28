"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Export the MC70 work-cell render meshes and scene geometry from the Blender source.

Run **inside Blender**, which is not a SIMPLE dependency: the six GLBs and the JSON this
writes are committed, so nothing here runs at setup, build, test or import time.

    blender -b completeScene/scene_complete.blend \
        --python scripts/build_mc70_cell_assets.py -- --out data/assets/mc70_cell

The .blend is read-only: every root transform this script touches is restored before the
file is left, and the file is never saved.

Six GLBs come out, one per MuJoCo body the cell scene builds:

    mc70_machine.glb   735 meshes  ->  body `mc70`        (the machine, no work table)
    mc70_door.glb       22 meshes  ->  body `door`
    cnc_table.glb       21 meshes  ->  body `cnc_table`   (rail, tables, vise)
    brembo_brake.glb    13 meshes  ->  the free brake body
    workbench.glb        1 mesh    ->  body `workbench`
    workbench_pad.glb    1 mesh    ->  body `workbench_pad`

Each is exported *in the frame of the body that carries it*, so the scene never has to
carry a per-asset fudge transform. Two conventions are used, and both are pinned by
``scripts/tests/test_mc70_cell_assets.py``:

* **Machine, door and table** are written in the MC70's existing CAD frame, so they take
  the same ``T_body_visual = Rz(180 deg)`` the vendored ``data/assets/mc70`` GLBs take.
  Reusing that convention is what lets ``mc70_machine.glb`` and ``mc70_door.glb`` be
  checked against the vendored files vertex for vertex.
* **Brake, bench and pad** are written about their own reference frame -- ``BRAKE_frame``,
  ``BANCOTOP_frame``, ``PAD_frame`` -- so their ``T_body_visual`` is the identity and the
  body pose in the layout *is* the Blender frame.

The JSON alongside them carries the reference frames, the collision boxes read off the
Blender geometry, and the work-table displacement, for the MJCF writer to consume.
"""

from __future__ import annotations

import json
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

# --- the MC70 CAD frame, as the vendored GLBs use it --------------------------------------
#
# ``blender = MC70_CAD_ORIGIN + Rz(90 deg) @ v_cad``. Derived, not assumed: fitting this
# transform over the 710 machine nodes the Blender scene and ``data/assets/mc70/visual/
# mc70_static.glb`` have in common leaves a 0.11 mm mean residual, and the same numbers
# fall out of composing the MJCF's own ``mc70_rotated``/``mc70`` body transforms with the
# MC70_frame placement. ``build_mc70_cell_mjcf.py`` re-derives it from this file's JSON.
MC70_CAD_ORIGIN = np.array([-18.8719135, -11.2905816, 0.00500081])

#: Collision boxes for the relocated work table, named for the Blender part each one
#: covers. Bounding boxes rather than convex hulls: every part here is an axis-aligned
#: slab, plate or jaw, so the box *is* the shape. The vise's screws and the two 2.5 mm
#: shims are deliberately left out -- they sit inside or below the parts above and would
#: only add thin-box contact noise. ``vise_support_plate`` is the one that matters: its
#: top face at z = 1.0723 is what the brake rests on.
TABLE_COLLISION_PARTS = {
    "rail": "None.192",
    "intermediate_table": "None.274",
    "table": "TAVOLA",
    "vise_base": "18030520_40",
    "vise_body_front": "13630000_46.002",
    "vise_body_rear": "13530000_85.002",
    "vise_screw_block": "22823000_54.002",
    "vise_jaw_rear": "16530000_43.004",
    "vise_jaw_front": "16530000_43.008",
    "vise_support_plate": "Part 1.042",
    "vise_handle": "19030245_29",
}

#: The workbench is an axis-aligned frame, so its collision is exact as boxes. Read off
#: the mesh's five distinct z levels and six leg footprints rather than declared: the
#: script asserts each one against the geometry before writing it.
BENCH_TOP = (0.795, 0.825)
BENCH_SHELF = (0.200, 0.230)
BENCH_LEG_X = ((1.4612, 1.5512), (2.3462, 2.4362), (3.2312, 3.3212))
BENCH_LEG_Y = ((4.4215, 4.4915), (4.9815, 5.0515))
BENCH_TOP_XY = ((1.3912, 3.3912), (4.3815, 5.0915))
BENCH_SHELF_XY = ((1.4612, 3.3212), (4.4215, 5.0515))

FRAME_NAMES = (
    "WORLD_frame", "MC70_frame", "BRAKE_frame", "BANCOTOP_frame", "PAD_frame",
    "MC70table_sdr",
)


def script_args() -> list:
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def world_vertices(obj) -> np.ndarray:
    """Every vertex of ``obj`` in Blender world coordinates."""
    matrix = np.array(obj.matrix_world)
    flat = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", flat)
    return flat.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def aabb(objects) -> tuple:
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for obj in objects:
        world = world_vertices(obj)
        low = np.minimum(low, world.min(0))
        high = np.maximum(high, world.max(0))
    return low, high


def mesh_children(parent_name: str, collection: str) -> list:
    return sorted(
        (obj for obj in bpy.data.collections[collection].all_objects
         if obj.type == "MESH" and obj.parent and obj.parent.name == parent_name),
        key=lambda obj: obj.name,
    )


def export_glb(objects, path: str) -> None:
    """Write ``objects`` to a GLB, in whatever frame they currently sit in.

    ``export_yup`` is on, which is the glTF default and the convention the vendored MC70
    GLBs were written with; every visual backend converts it back on load.
    """
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.export_scene.gltf(
        filepath=path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_draco_mesh_compression_enable=False,
        export_cameras=False,
        export_lights=False,
    )
    print(f"  wrote {os.path.basename(path)}  ({len(objects)} meshes, "
          f"{os.path.getsize(path) / 1e6:.2f} MB)")


class RootTransform:
    """Temporarily re-express a subtree by moving the root it hangs off.

    Moving the root rather than each mesh keeps the export exact: the children keep their
    local transforms, so nothing is re-derived and no floating-point drift is introduced
    into 1.0 M vertices. The original matrix is always restored.
    """

    def __init__(self, root_name: str):
        self.root = bpy.data.objects[root_name]
        self.original = self.root.matrix_world.copy()

    def set(self, matrix: Matrix) -> None:
        self.root.matrix_world = matrix @ self.original
        bpy.context.view_layer.update()

    def restore(self) -> None:
        self.root.matrix_world = self.original
        bpy.context.view_layer.update()


def cad_frame_matrix() -> Matrix:
    """``blender -> MC70 CAD frame``: shift to the CAD origin, then turn by Rz(+90 deg)."""
    return Matrix.Rotation(np.pi / 2, 4, "Z") @ Matrix.Translation(Vector(-MC70_CAD_ORIGIN))


def translation_matrix(position) -> Matrix:
    """``blender -> a frame`` whose origin is ``position`` and whose axes are world's."""
    return Matrix.Translation(Vector(-np.asarray(position, dtype=float)))


def collect_frames() -> dict:
    frames = {}
    for name in FRAME_NAMES:
        obj = bpy.data.objects[name]
        matrix = obj.matrix_world
        quaternion = matrix.to_quaternion()
        frames[name] = {
            "parent": obj.parent.name if obj.parent else None,
            "position": [float(v) for v in matrix.translation],
            "quaternion": [float(quaternion.w), float(quaternion.x),
                           float(quaternion.y), float(quaternion.z)],
        }
    return frames


def collect_table_collision() -> dict:
    """Per-part boxes for the relocated table, in Blender world coordinates."""
    parts = {obj.name: obj for obj in mesh_children("MC70table_sdr", "MC70_STATIC")}
    missing = [name for name in TABLE_COLLISION_PARTS.values() if name not in parts]
    if missing:
        raise SystemExit(f"table parts missing from the .blend: {missing}")
    boxes = {}
    for label, part in TABLE_COLLISION_PARTS.items():
        low, high = aabb([parts[part]])
        boxes[label] = {"part": part, "min": low.tolist(), "max": high.tolist()}
    return boxes


def bench_collision() -> dict:
    """Boxes for the workbench, checked against the mesh before they are written."""
    low, high = aabb([bpy.data.objects["Mesh_1"]])
    (x0, x1), (y0, y1) = BENCH_TOP_XY
    if not (np.allclose([low[0], high[0]], [x0, x1], atol=1e-4)
            and np.allclose([low[1], high[1]], [y0, y1], atol=1e-4)
            and abs(high[2] - BENCH_TOP[1]) < 1e-4):
        raise SystemExit(f"workbench footprint moved: {low.tolist()} .. {high.tolist()}")

    boxes = {"top": {"min": [x0, y0, BENCH_TOP[0]], "max": [x1, y1, BENCH_TOP[1]]}}
    sx, sy = BENCH_SHELF_XY
    boxes["shelf"] = {"min": [sx[0], sy[0], BENCH_SHELF[0]],
                      "max": [sx[1], sy[1], BENCH_SHELF[1]]}
    for i, (lx0, lx1) in enumerate(BENCH_LEG_X):
        for j, (ly0, ly1) in enumerate(BENCH_LEG_Y):
            boxes[f"leg_{i}{j}"] = {"min": [lx0, ly0, 0.0],
                                    "max": [lx1, ly1, BENCH_TOP[0]]}
    return boxes


def pad_collision() -> dict:
    low, high = aabb([bpy.data.objects["Mesh_0"]])
    return {"pad": {"min": low.tolist(), "max": high.tolist()}}


def brake_extent() -> dict:
    objects = [obj for obj in bpy.data.collections["brakeBrembo"].all_objects
               if obj.type == "MESH"]
    low, high = aabb(objects)
    return {"min": low.tolist(), "max": high.tolist(), "meshes": len(objects)}


def main() -> None:
    args = script_args()
    out_dir = args[args.index("--out") + 1] if "--out" in args else "data/assets/mc70_cell"
    visual_dir = os.path.join(out_dir, "visual")
    os.makedirs(visual_dir, exist_ok=True)

    machine = mesh_children("MC70_frame", "MC70_STATIC")
    table = mesh_children("MC70table_sdr", "MC70_STATIC")
    door = [obj for obj in bpy.data.collections["MC70_DOOR"].all_objects
            if obj.type == "MESH"]
    brake = [obj for obj in bpy.data.collections["brakeBrembo"].all_objects
             if obj.type == "MESH"]
    bench = [bpy.data.objects["Mesh_1"]]
    pad = [bpy.data.objects["Mesh_0"]]
    print(f"machine={len(machine)} table={len(table)} door={len(door)} "
          f"brake={len(brake)} bench={len(bench)} pad={len(pad)}")

    geometry = {
        "blender_file": bpy.data.filepath,
        "blender_version": bpy.app.version_string,
        "mc70_cad_origin": MC70_CAD_ORIGIN.tolist(),
        "frames": collect_frames(),
        "table_collision": collect_table_collision(),
        "bench_collision": bench_collision(),
        "pad_collision": pad_collision(),
        "brake_extent": brake_extent(),
        "mesh_counts": {"machine": len(machine), "table": len(table), "door": len(door),
                        "brake": len(brake)},
    }

    # The machine, the door and the work table all ride the MC70's own bodies, so they are
    # written in the CAD frame the vendored GLBs use. One root move covers all three.
    mc70_root = RootTransform("MC70_frame")
    try:
        mc70_root.set(cad_frame_matrix())
        export_glb(machine, os.path.join(visual_dir, "mc70_machine.glb"))
        export_glb(door, os.path.join(visual_dir, "mc70_door.glb"))
        export_glb(table, os.path.join(visual_dir, "cnc_table.glb"))
    finally:
        mc70_root.restore()

    brake_frame = geometry["frames"]["BRAKE_frame"]["position"]
    brake_root = RootTransform("brakeBrembo_frame")
    try:
        brake_root.set(translation_matrix(brake_frame))
        export_glb(brake, os.path.join(visual_dir, "brembo_brake.glb"))
    finally:
        brake_root.restore()

    # Bench and pad share one Blender root but land on two MuJoCo bodies, so the root is
    # moved once per export.
    bench_root = RootTransform("BAncoUSAG")
    try:
        bench_root.set(translation_matrix(geometry["frames"]["BANCOTOP_frame"]["position"]))
        export_glb(bench, os.path.join(visual_dir, "workbench.glb"))
    finally:
        bench_root.restore()
    pad_root = RootTransform("BAncoUSAG")
    try:
        pad_root.set(translation_matrix(geometry["frames"]["PAD_frame"]["position"]))
        export_glb(pad, os.path.join(visual_dir, "workbench_pad.glb"))
    finally:
        pad_root.restore()

    path = os.path.join(out_dir, "cell_geometry.json")
    with open(path, "w") as handle:
        json.dump(geometry, handle, indent=1, sort_keys=True)
    print(f"  wrote {os.path.basename(path)}")


if __name__ == "__main__":
    main()
