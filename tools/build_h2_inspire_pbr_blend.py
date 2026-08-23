"""Build ``H2_inspire_pbr.blend``: a Blender authoring source for the H2 + Inspire visuals.

Run it with Blender, not with the project's Python::

    blender -b --python tools/build_h2_inspire_pbr_blend.py -- \
        --mjcf data/robots/h2_inspire/h2_inspire.xml \
        --out  h2_assets/H2_inspire_pbr.blend

What it does, and just as importantly what it does not:

* The hierarchy is read from the **MJCF SIMPLE actually loads**, not from a copy or a
  remembered layout. Body tree, body offsets, geom offsets, mesh paths and colours all come
  out of that one file, so the .blend cannot drift from the simulated robot without this
  script noticing.
* Only **visual** geometry is imported. In this model a visual geom is exactly one carrying
  ``group="1" contype="0" conaffinity="0"``; collision meshes, the primitive collision
  spheres and capsules, inertials, sites and the cuRobo spheres are all skipped. The
  selection is asserted, not assumed -- see ``VISUAL_GEOM_RULE``.
* Every link stays a **separate object**. Nothing is joined, no mesh data is edited, and no
  object is re-origined: each object's data holds the raw STL coordinates and its transform
  places it, so the origin sits where the model puts that part's frame.
* The pose is **q = 0**. The model's ``qpos0`` is all zeros, so composing the body tree's
  static offsets *is* the neutral configuration -- there is no joint angle to apply.

One structural detail worth knowing before editing the result: a *body* can carry meshes
from two different assemblies. ``*_wrist_yaw_link`` holds the H2 wrist shell **and** the
Inspire hand's base housing, because the hand's base link was merged into the wrist during
model generation. Objects are therefore grouped by **which mesh file they came from** rather
than by which body they hang on, which is what puts the wrist in ``*_ARM`` and the hand
housing in ``*_INSPIRE`` where a material author would expect to find them.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ElementTree

import bpy
from mathutils import Matrix, Quaternion, Vector

#: A geom is visual if and only if it matches all three. Stated once so the manifest and the
#: validator can quote the same rule the import used.
VISUAL_GEOM_RULE = {"group": "1", "contype": "0", "conaffinity": "0"}

#: Where each mesh belongs in the authoring hierarchy. Order matters: the first match wins.
#: Keyed on the mesh's own source path and the link name, never on geometry.
ROOT_COLLECTION = "H2_VISUAL"
INSPIRE_MESH_DIR = "inspire_ftp"
ARM_TOKENS = ("shoulder", "elbow", "wrist")
LEG_TOKENS = ("hip", "knee", "ankle")


def parse_args(argv):
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf", default="data/robots/h2_inspire/h2_inspire.xml")
    parser.add_argument("--out", default="h2_assets/H2_inspire_pbr.blend")
    parser.add_argument("--manifest", default="h2_assets/H2_inspire_pbr_manifest")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------------------
# Reading the model
# ---------------------------------------------------------------------------------------


def _floats(node, attribute, default):
    raw = node.get(attribute)
    if raw is None:
        return list(default)
    return [float(value) for value in raw.replace(",", " ").split()]


def _frame(node):
    """The (translation, rotation) an MJCF element declares, in its parent's frame.

    MJCF quaternions are ``w x y z`` and default to the identity; positions default to the
    origin. This model uses neither ``euler`` nor ``axisangle`` nor ``zaxis`` -- asserted,
    because silently ignoring one would misplace a link.
    """
    for unsupported in ("euler", "axisangle", "zaxis", "xyaxes"):
        if node.get(unsupported) is not None:
            raise SystemExit(
                f"{node.tag} declares {unsupported!r}, which this builder does not read. "
                f"Add it here rather than accepting a wrong transform."
            )
    position = Vector(_floats(node, "pos", (0.0, 0.0, 0.0)))
    w, x, y, z = _floats(node, "quat", (1.0, 0.0, 0.0, 0.0))
    return Matrix.LocRotScale(position, Quaternion((w, x, y, z)).normalized(), Vector((1, 1, 1)))


def read_visual_geoms(mjcf_path):
    """Walk the MJCF body tree and return every visual geom with its world transform at q=0.

    Returns a list of dicts and the map of link name -> world transform, so the validator
    can check the kinematics separately from the geometry.
    """
    root = ElementTree.parse(mjcf_path).getroot()

    compiler = root.find("compiler")
    if compiler is not None and compiler.get("angle", "radian") != "radian":
        raise SystemExit("this builder assumes angle='radian'")
    if compiler is not None and compiler.get("meshdir"):
        raise SystemExit("meshdir is set; mesh paths would need rewriting")

    model_dir = os.path.dirname(os.path.abspath(mjcf_path))
    meshes = {}
    for mesh in root.iterfind("./asset/mesh"):
        scale = _floats(mesh, "scale", (1.0, 1.0, 1.0))
        if scale != [1.0, 1.0, 1.0]:
            raise SystemExit(f"mesh {mesh.get('name')} is scaled; the builder assumes unit scale")
        meshes[mesh.get("name")] = os.path.join(model_dir, mesh.get("file"))

    records = []
    link_frames = {}

    def is_visual(geom):
        return all(geom.get(key) == value for key, value in VISUAL_GEOM_RULE.items())

    def walk(body, parent_to_world, link_name):
        to_world = parent_to_world @ _frame(body)
        link_frames[link_name] = to_world
        for geom in body.findall("geom"):
            if geom.get("type") != "mesh" or not is_visual(geom):
                continue
            mesh_name = geom.get("mesh")
            local = _frame(geom)
            records.append({
                "link": link_name,
                "mesh": mesh_name,
                "source_mesh": meshes[mesh_name],
                "geom_local": local,
                "world": to_world @ local,
                "rgba": _floats(geom, "rgba", (0.5, 0.5, 0.5, 1.0)),
            })
        for child in body.findall("body"):
            walk(child, to_world, child.get("name"))

    world = root.find("worldbody")
    # The pelvis is welded to the world: the model has a fixed base, so the builder that
    # produced this MJCF merged the pelvis body into <worldbody> and its geoms sit there.
    # Naming that link "pelvis" keeps the authoring file readable and matches the URDF.
    walk(world, Matrix.Identity(4), "pelvis")
    return records, link_frames


# ---------------------------------------------------------------------------------------
# Building the scene
# ---------------------------------------------------------------------------------------


def collection_for(record):
    link, source = record["link"], record["source_mesh"]
    side = "RIGHT" if link.startswith("right_") else "LEFT" if link.startswith("left_") else None
    if INSPIRE_MESH_DIR in source.replace(os.sep, "/").split("/"):
        if side is None:
            raise SystemExit(f"hand mesh on a body with no side: {link}")
        return f"{side}_INSPIRE"
    if side and any(token in link for token in ARM_TOKENS):
        return f"{side}_ARM"
    if side and any(token in link for token in LEG_TOKENS):
        return f"{side}_LEG"
    return "TORSO_HEAD"


def material_for(rgba, cache):
    """One Blender material per distinct MJCF colour, ready to be replaced by real PBR.

    The MJCF has no ``<material>`` assets -- colour lives on the geoms as ``rgba`` -- so the
    distinct colours are what there is to preserve, and they are preserved exactly.
    """
    key = tuple(round(value, 6) for value in rgba)
    if key in cache:
        return cache[key]
    red, green, blue = (int(round(value * 255)) for value in rgba[:3])
    material = bpy.data.materials.new(name=f"H2_{red:02X}{green:02X}{blue:02X}")
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
    material.diffuse_color = (rgba[0], rgba[1], rgba[2], rgba[3] if len(rgba) > 3 else 1.0)
    cache[key] = material
    return material


def import_stl(path):
    """Import one STL and return its object, whatever the Blender version calls the operator."""
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "stl_import"):
        try:
            bpy.ops.wm.stl_import(filepath=path)
        except (AttributeError, RuntimeError, TypeError):
            bpy.ops.import_mesh.stl(filepath=path)
    else:
        bpy.ops.import_mesh.stl(filepath=path)
    created = [obj for obj in bpy.data.objects if obj not in before]
    if len(created) != 1:
        raise SystemExit(f"{path} produced {len(created)} objects, expected 1")
    return created[0]


def build(records):
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scene_collection = bpy.context.scene.collection
    root = bpy.data.collections.new(ROOT_COLLECTION)
    scene_collection.children.link(root)
    groups = {}

    def group(name):
        if name not in groups:
            collection = bpy.data.collections.new(name)
            root.children.link(collection)
            groups[name] = collection
        return groups[name]

    materials = {}
    seen_names = {}
    manifest = []
    for record in records:
        obj = import_stl(record["source_mesh"])
        # The object's data keeps the raw STL coordinates; the transform does the placing.
        # Nothing here applies a transform, so no mesh is edited and no link is re-origined.
        obj.matrix_world = record["world"]

        base = record["link"] if record["mesh"] == record["link"] \
            else f"{record['link']}__{record['mesh']}"
        seen_names[base] = seen_names.get(base, 0) + 1
        obj.name = base if seen_names[base] == 1 else f"{base}.{seen_names[base] - 1:02d}"
        obj.data.name = f"{obj.name}_mesh"

        material = material_for(record["rgba"], materials)
        obj.data.materials.clear()
        obj.data.materials.append(material)

        collection_name = collection_for(record)
        for collection in list(obj.users_collection):
            collection.objects.unlink(obj)
        group(collection_name).objects.link(obj)

        location, rotation, _ = record["world"].decompose()
        local_loc, local_rot, _ = record["geom_local"].decompose()
        manifest.append({
            "link": record["link"],
            "mesh": record["mesh"],
            "source_mesh": os.path.relpath(record["source_mesh"], os.getcwd()),
            "blender_object": obj.name,
            "collection": collection_name,
            "material": material.name,
            "rgba": [round(v, 6) for v in record["rgba"]],
            "geom_local_pos": [round(v, 9) for v in local_loc],
            "geom_local_quat_wxyz": [round(v, 9) for v in local_rot],
            "world_pos": [round(v, 9) for v in location],
            "world_quat_wxyz": [round(v, 9) for v in rotation],
            "vertices": len(obj.data.vertices),
            "polygons": len(obj.data.polygons),
        })
    return manifest, groups


def write_manifest(manifest, stem):
    os.makedirs(os.path.dirname(os.path.abspath(stem)) or ".", exist_ok=True)
    with open(f"{stem}.json", "w") as handle:
        json.dump(manifest, handle, indent=1)
    columns = ["link", "mesh", "source_mesh", "blender_object", "collection", "material",
               "rgba", "geom_local_pos", "geom_local_quat_wxyz", "world_pos",
               "world_quat_wxyz", "vertices", "polygons"]
    with open(f"{stem}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in manifest:
            writer.writerow({key: (json.dumps(value) if isinstance(value, list) else value)
                             for key, value in row.items()})


def main():
    args = parse_args(list(sys.argv))
    records, link_frames = read_visual_geoms(args.mjcf)
    print(f"[build] {args.mjcf}: {len(records)} visual geoms over {len(link_frames)} links")
    manifest, groups = build(records)
    for name in sorted(groups):
        print(f"[build]   {name:16s} {len(groups[name].objects):3d} objects")
    write_manifest(manifest, args.manifest)

    # The link frames are written too: the validator checks the kinematic reconstruction
    # against MuJoCo separately from the geometry, and this is what it compares.
    with open(f"{args.manifest}_links.json", "w") as handle:
        json.dump({name: {"pos": [round(v, 9) for v in frame.to_translation()],
                          "quat_wxyz": [round(v, 9) for v in frame.to_quaternion()]}
                   for name, frame in link_frames.items()}, handle, indent=1)

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print(f"[build] wrote {out}")
    print(f"[build] manifest {args.manifest}.json / .csv / _links.json")


if __name__ == "__main__":
    main()
