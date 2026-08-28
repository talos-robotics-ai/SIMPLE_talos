"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Build the MC70 work-cell MJCF and the Brembo collision meshes.

    python scripts/build_mc70_cell_mjcf.py

Reads the vendored ``data/assets/mc70/mc70.xml`` and the JSON that
``scripts/build_mc70_cell_assets.py`` exported from the Blender scene, and writes
``data/assets/mc70_cell/mc70_cell.xml`` plus ``data/assets/mc70_cell/brembo/``. Both
outputs are committed; this runs only when the Blender source changes.

**The vendored MC70 is never touched.** The generated model shares its 276 meshes through
``meshdir="../mc70"`` rather than copying them, and the door -- body, ``door_slide``
joint, ``door_position`` actuator, all 20 collision geoms, ``door_handle_site`` and the
``door_static_exclusion`` contact pair -- is carried over exactly as it was imported.

What the generated model changes, and why
-----------------------------------------

The Blender scene has the CNC's work table jogged out toward the door, which the vendored
model does not know about: its table sits at the stowed position the CAD was exported in.
The three sub-assemblies moved by different amounts, which is what a machine table on its
own X and Y axes looks like. So the generated model lifts the table out of the static
``mc70`` body into a jointless child body, ``cnc_table``:

* ``mc70_static_16`` (the table, ``TAVOLA``) and ``mc70_static_17`` (the intermediate
  table) move with it. They are the only two table parts the MJCF holds as separate
  visual geoms -- their materials have exactly one user each -- so their displacement is
  read straight off the Blender scene rather than declared here.
* ``mc70_static_collision_125`` is **dropped**. It is the vendored model's one coarse
  collision hull over the table region, and it stands where the *stowed* table was; left
  in place it would hold the Brembo 19 mm above the surface it is meant to rest on.
* Explicit boxes replace it, one per Blender part, including the vise -- which the
  vendored model carries no collision for at all. ``vise_support_plate`` is the one that
  matters: its top face is what the brake sits on.

``cnc_table`` is jointless, so MuJoCo still treats the machine as one welded rigid body;
the split exists to give the relocated geometry its own frame and its own render mesh. A
``cnc_table``/``door`` contact exclusion is added to match the ``mc70``/``door`` one the
vendored model already had -- without it, splitting the body would silently *introduce*
contacts the original model excluded.

The vise's remaining parts (8 screws, 2 shims) are visual only. They sit inside or below
the parts above and would add nothing but thin-box contact noise.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_MJCF = os.path.join(REPO, "data", "assets", "mc70", "mc70.xml")
CELL_DIR = os.path.join(REPO, "data", "assets", "mc70_cell")

#: The two table parts the vendored MJCF holds as isolated visual geoms, and the Blender
#: part each one is. Everything else in the table sub-assembly is merged by material into
#: whole-machine meshes and cannot be separated without re-exporting the CAD.
TABLE_VISUAL_GEOMS = {
    "mc70_static_16": "table",
    "mc70_static_17": "intermediate_table",
}

#: The vendored model's coarse collision hull over the stowed table region. Replaced by
#: the per-part boxes; see the module docstring.
DROPPED_COLLISION = "mc70_static_collision_125"

#: Steel on steel, and stiff: the table is a machine tool, not a compliant surface. Matches
#: the contact parameters the vendored door collision geoms already use.
TABLE_FRICTION = (1.0, 0.02, 0.001)
TABLE_SOLREF = (0.005, 1.0)


def rz(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


class CellFrames:
    """The Blender <-> MC70-body transform, re-derived from the model and the export.

    Nothing here is a literal: the body pose comes out of the compiled MJCF and the CAD
    origin out of the exporter's JSON, so the two halves can only agree if the export and
    the model really are the same machine.
    """

    def __init__(self, model, data, cad_origin) -> None:
        import mujoco

        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "mc70")
        self.body_position = np.array(data.xpos[body], dtype=float)
        self.body_rotation = np.array(data.xmat[body], dtype=float).reshape(3, 3)
        self.cad_origin = np.asarray(cad_origin, dtype=float)
        # The CAD frame the GLBs are written in is the body frame turned by 180 deg about
        # Z -- the vendored asset's ``VISUAL_QUAT``. Blender therefore reaches the body
        # frame through Rz(90) = Rz(180) composed with the CAD frame's own Rz(-90).
        self.blender_from_body = rz(90.0)

    def body_from_world(self, points: np.ndarray) -> np.ndarray:
        """MuJoCo world coordinates -> the ``mc70`` body frame."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        return (points - self.body_position) @ self.body_rotation

    def blender_from_world(self, points: np.ndarray) -> np.ndarray:
        return self.body_from_world(points) @ self.blender_from_body.T + self.cad_origin

    def body_from_blender(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        return (points - self.cad_origin) @ self.blender_from_body

    def body_delta_from_blender(self, delta: np.ndarray) -> np.ndarray:
        """A pure translation in Blender, expressed in the body frame."""
        return np.asarray(delta, dtype=float) @ self.blender_from_body


def mesh_geom_world_bounds(model, data, mesh_name: str) -> tuple:
    """World-space AABB of the geom carrying ``mesh_name``, at ``data``'s current pose.

    Looked up through the mesh rather than through the geom: the vendored MJCF names none
    of its 276 geoms, so ``mj_name2id`` would quietly return -1 and index the wrong one.
    """
    import mujoco

    mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
    if mesh < 0:
        raise SystemExit(f"the vendored model has no mesh '{mesh_name}'")
    geoms = [g for g in range(model.ngeom)
             if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
             and int(model.geom_dataid[g]) == mesh]
    if len(geoms) != 1:
        raise SystemExit(f"mesh '{mesh_name}' is used by {len(geoms)} geoms, expected 1")
    geom = geoms[0]
    start = int(model.mesh_vertadr[mesh])
    count = int(model.mesh_vertnum[mesh])
    vertices = np.asarray(model.mesh_vert[start:start + count], dtype=float)
    rotation = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3)
    world = vertices @ rotation.T + np.asarray(data.geom_xpos[geom], dtype=float)
    return world.min(0), world.max(0)


def box_corners(low, high) -> np.ndarray:
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    return np.array([[x, y, z] for x in (low[0], high[0])
                     for y in (low[1], high[1])
                     for z in (low[2], high[2])])


def box_in_body(frames: CellFrames, low, high) -> tuple:
    """An axis-aligned Blender box as ``(pos, half_size)`` in the ``mc70`` body frame.

    Blender and the body frame differ by a quarter turn about Z, which maps axes onto
    axes, so an axis-aligned box stays axis-aligned and no orientation is needed.
    """
    body = frames.body_from_blender(box_corners(low, high))
    body_low, body_high = body.min(0), body.max(0)
    return 0.5 * (body_low + body_high), 0.5 * (body_high - body_low)


def build_mjcf(geometry: dict, out_path: str) -> dict:
    import mujoco

    model = mujoco.MjModel.from_xml_path(SOURCE_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)  # door_slide = 0: the door is shut, as Blender has it
    frames = CellFrames(model, data, geometry["mc70_cad_origin"])

    # How far each of the two isolated table geoms has to move, measured rather than
    # declared: where Blender puts the part, minus where the vendored model puts it.
    table_boxes = geometry["table_collision"]
    displacements = {}
    for geom_name, part in TABLE_VISUAL_GEOMS.items():
        stowed_low, stowed_high = mesh_geom_world_bounds(model, data, geom_name)
        # Blender and MuJoCo world differ by a quarter turn about Z, so the min corner does
        # not map to the min corner: take the AABB of all eight transformed corners.
        stowed_corners = frames.blender_from_world(box_corners(stowed_low, stowed_high))
        stowed = np.array([stowed_corners.min(0), stowed_corners.max(0)])
        authored = np.array([table_boxes[part]["min"], table_boxes[part]["max"]])
        delta = authored - stowed
        spread = float(np.abs(delta[0] - delta[1]).max())
        if spread > 2e-3:
            raise SystemExit(
                f"{geom_name} is not a pure translation of Blender's '{part}': its two "
                f"bbox corners disagree by {spread * 1e3:.2f} mm"
            )
        displacements[geom_name] = frames.body_delta_from_blender(delta.mean(0))
        print(f"  {geom_name:22s} <- {part:20s} blender delta "
              f"{np.round(delta.mean(0), 6).tolist()}")

    spec = mujoco.MjSpec.from_file(SOURCE_MJCF)
    spec.modelname = "mc70_cell"
    spec.meshdir = "../mc70"

    machine = spec.body("mc70")
    moved = {}
    for geom in list(machine.geoms):
        if geom.meshname in TABLE_VISUAL_GEOMS:
            moved[geom.meshname] = geom.material
            spec.delete(geom)
        elif geom.meshname == DROPPED_COLLISION:
            spec.delete(geom)
    if set(moved) != set(TABLE_VISUAL_GEOMS):
        raise SystemExit(f"table geoms not found in the vendored model: "
                         f"{set(TABLE_VISUAL_GEOMS) - set(moved)}")

    table = machine.add_body(name="cnc_table", pos=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0])
    # Every attribute the ``visual``/``collision`` classes would supply is written out
    # per geom instead of relying on ``classname``: a geom added through the spec API
    # carries the API's own defaults (a contactable sphere), and those beat the class.
    for mesh_name, material in moved.items():
        table.add_geom(
            name=f"cnc_table_{mesh_name}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh_name,
            material=material,
            pos=displacements[mesh_name].tolist(),
            group=2, contype=0, conaffinity=0,
        )

    for label in sorted(table_boxes):
        position, half = box_in_body(frames, table_boxes[label]["min"], table_boxes[label]["max"])
        table.add_geom(
            name=f"cnc_table_collision_{label}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=position.tolist(),
            size=half.tolist(),
            group=3, contype=1, conaffinity=1, condim=3,
            friction=list(TABLE_FRICTION),
            solref=list(TABLE_SOLREF),
            rgba=[0.35, 0.35, 0.38, 1.0],
        )

    # The vendored model excludes machine/door contact. `cnc_table` was part of that
    # machine body until a moment ago, so it inherits the exclusion; without this, the
    # split would add contacts the original model deliberately did not have.
    exclude = spec.add_exclude()
    exclude.name = "door_table_exclusion"
    exclude.bodyname1 = "cnc_table"
    exclude.bodyname2 = "door"

    placement = mc70_placement(frames)
    add_furniture(spec, geometry, placement)

    spec.compile()
    xml = spec.to_xml()
    # ``to_xml`` drops ``inertiagrouprange``, which the vendored model sets to "2 2" so
    # that only its visual geoms carry inertia. Both bodies it applies to here are welded
    # to the world, so nothing moves either way -- but leaving it out would silently make
    # the generated model report a different mass from the one it was derived from.
    stale = '<compiler angle="radian" meshdir="../mc70/"/>'
    if stale not in xml:
        raise SystemExit(f"the compiler tag is not the shape this script expects:\n"
                         f"{xml[:400]}")
    xml = xml.replace(
        stale, '<compiler angle="radian" meshdir="../mc70/" inertiagrouprange="2 2"/>')

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as handle:
        handle.write(xml)
    print(f"  wrote {os.path.relpath(out_path, REPO)}")
    return {name: displacements[name].tolist() for name in displacements}, placement


#: Static cell furniture: the MuJoCo body, the Blender frame it stands on, and the boxes
#: from ``cell_geometry.json`` that make it up. These go into the model rather than into
#: the layout because they are welded scene geometry, and the engine builds every layout
#: object actor as a *free* body -- right for the Brembo, wrong for a workbench.
FURNITURE = (
    ("workbench", "BANCOTOP_frame", "bench_collision"),
    ("workbench_pad", "PAD_frame", "pad_collision"),
)

#: Wood and painted steel: grippier than the machine table, and not something a part
#: should slide off if it is set down at a slight angle.
FURNITURE_FRICTION = (1.2, 0.03, 0.002)


def add_furniture(spec, geometry: dict, placement: dict) -> dict:
    """Add the workbench and its pad as welded world bodies.

    Each body is planted at its Blender reference frame and turned so that its axes are
    Blender's, which means its box geoms are the Blender boxes with the frame origin
    subtracted -- and it means the GLB exported about that same frame drops onto it with
    an identity ``T_body_visual``.
    """
    import mujoco
    import transforms3d as t3d

    rotation = t3d.quaternions.quat2mat(np.asarray(placement["quaternion"], dtype=float))
    origin = np.asarray(placement["position"], dtype=float)
    # The bodies live in the model's own world frame; the layout then places that whole
    # frame at `placement`. Undoing the placement is what turns a Blender pose into one.
    body_quaternion = t3d.quaternions.mat2quat(rotation.T)

    counts = {}
    for body_name, frame_name, boxes_key in FURNITURE:
        frame = np.asarray(geometry["frames"][frame_name]["position"], dtype=float)
        body = spec.worldbody.add_body(
            name=body_name,
            pos=(rotation.T @ (frame - origin)).tolist(),
            quat=body_quaternion.tolist(),
        )
        boxes = geometry[boxes_key]
        for label in sorted(boxes):
            low = np.asarray(boxes[label]["min"], dtype=float) - frame
            high = np.asarray(boxes[label]["max"], dtype=float) - frame
            body.add_geom(
                name=f"{body_name}_collision_{label}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=(0.5 * (low + high)).tolist(),
                size=(0.5 * (high - low)).tolist(),
                group=3, contype=1, conaffinity=1, condim=3,
                friction=list(FURNITURE_FRICTION),
                rgba=[0.25, 0.25, 0.27, 1.0],
            )
        counts[body_name] = len(boxes)
        print(f"  {body_name}: {len(boxes)} boxes at {frame_name} "
              f"({', '.join(sorted(boxes))})")
    return counts


def mc70_placement(frames: CellFrames) -> dict:
    """Where the layout has to stand the MC70 for the model to land on the Blender scene.

    The asset is attached at its own world frame, so this is the transform taking MuJoCo
    world to Blender world -- composed out of the model's ``mc70`` body pose and the CAD
    origin, never written down. Solving it here rather than in the task keeps the scene
    from having to compile a 276-mesh model just to find out where to put it.
    """
    import transforms3d as t3d

    rotation = frames.blender_from_body @ frames.body_rotation.T
    position = frames.cad_origin - rotation @ frames.body_position
    quaternion = t3d.quaternions.mat2quat(rotation)
    print(f"  MC70 placement: pos {np.round(position, 7).tolist()} "
          f"quat {np.round(quaternion, 8).tolist()}")
    return {"position": position.tolist(), "quaternion": quaternion.tolist()}


#: glTF stores +Y up; trimesh hands the file back in that frame rather than converting it.
#: Every visual backend does convert on load -- which is exactly why the vendored MC70
#: GLBs need ``T_body_visual = Rz(180 deg)`` and not the 90 deg one the raw file implies --
#: so a mesh pulled out through trimesh has to be turned the same way by hand.
GLTF_YUP_TO_ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def build_brake_collision(out_dir: str, threshold: float, expected_extent) -> list:
    """Convex-decompose the Brembo for MuJoCo.

    The GLB is already about ``BRAKE_frame``, so once it is turned Z-up the pieces need no
    further transform: the layout puts the body at ``BRAKE_frame`` and the collision lands
    exactly under the render mesh.
    """
    import coacd
    import trimesh

    glb = os.path.join(CELL_DIR, "visual", "brembo_brake.glb")
    scene = trimesh.load(glb, process=False, force="scene")
    meshes = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        meshes.append(scene.geometry[name].copy().apply_transform(transform))
    merged = trimesh.util.concatenate(meshes)
    merged.vertices = np.asarray(merged.vertices) @ GLTF_YUP_TO_ZUP.T

    low, high = merged.bounds
    if not np.allclose(high - low, expected_extent, atol=5e-4):
        raise SystemExit(
            f"the Brembo GLB is not in the frame the exporter promised: extent "
            f"{np.round(high - low, 5).tolist()} vs Blender's "
            f"{np.round(expected_extent, 5).tolist()}"
        )
    print(f"  brembo: {len(merged.vertices)} vertices, {len(merged.faces)} faces, "
          f"body-frame bounds {np.round(low, 5).tolist()} .. {np.round(high, 5).tolist()}")

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(merged.vertices, merged.faces), threshold=threshold)
    os.makedirs(out_dir, exist_ok=True)
    for stale in sorted(os.listdir(out_dir)):
        if stale.startswith("convex_piece"):
            os.remove(os.path.join(out_dir, stale))
    written = []
    for index, (vertices, faces) in enumerate(parts):
        piece = trimesh.Trimesh(np.asarray(vertices), np.asarray(faces), process=False)
        path = os.path.join(out_dir, f"convex_piece_{index:02d}.obj")
        piece.export(path)
        written.append(os.path.basename(path))
    print(f"  wrote {len(written)} convex pieces to {os.path.relpath(out_dir, REPO)}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coacd-threshold", type=float, default=0.06,
                        help="concavity threshold; lower splits the caliper more finely")
    parser.add_argument("--skip-brake", action="store_true")
    args = parser.parse_args()

    with open(os.path.join(CELL_DIR, "cell_geometry.json")) as handle:
        geometry = json.load(handle)

    print("building mc70_cell.xml")
    displacements, placement = build_mjcf(geometry, os.path.join(CELL_DIR, "mc70_cell.xml"))

    pieces = []
    if not args.skip_brake:
        print("decomposing the Brembo")
        extent = (np.asarray(geometry["brake_extent"]["max"], dtype=float)
                  - np.asarray(geometry["brake_extent"]["min"], dtype=float))
        pieces = build_brake_collision(os.path.join(CELL_DIR, "brembo"),
                                       args.coacd_threshold, extent)

    geometry["mc70_placement"] = placement
    geometry["generated"] = {
        "table_body_displacements": displacements,
        "brake_convex_pieces": pieces,
        "dropped_collision_geom": DROPPED_COLLISION,
    }
    with open(os.path.join(CELL_DIR, "cell_geometry.json"), "w") as handle:
        json.dump(geometry, handle, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
