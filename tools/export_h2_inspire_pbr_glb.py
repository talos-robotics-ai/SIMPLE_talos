"""Export ``H2_inspire_pbr.blend`` to one runtime GLB per MuJoCo body, body-local.

Run with Blender, against the authoring file, which is never written back::

    blender -b h2_assets/H2_inspire_pbr.blend \
        --python tools/export_h2_inspire_pbr_glb.py -- \
        --manifest h2_assets/H2_inspire_pbr_manifest \
        --out data/robots/h2_inspire/visual_pbr

**Body-local, not world.** The authoring file holds the robot posed at q = 0 in world
coordinates. Baking that into a runtime asset and then driving it from a body pose would
apply the neutral pose twice. Each body's objects are therefore re-expressed in that body's
own frame -- ``inv(T_world_body) @ T_world_object``, with ``T_world_body`` read from the
authoring manifest -- so the runtime override is exactly ``T_world_body @ identity`` and
follows whatever MuJoCo does to the body.

**One GLB per body, several primitives inside.** A body can carry more than one visual mesh
and a mesh can carry more than one material, so each GLB keeps its objects as separate
primitives with their own materials rather than being joined. Nothing here merges geometry:
joining would collapse per-face material assignments, which is precisely what the manual
PBR work put there.

The transforms this applies are undone before the script exits and the file is never saved,
so running the export leaves the authoring source byte-identical.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

#: MuJoCo merges a fixed-base robot's root into the world body when the MJCF is attached to
#: a frame, so the pelvis has no body of its own in the compiled scene. Its GLB is still
#: exported -- in the robot's base frame, which is what the authoring file's world frame is
#: -- and the runtime binds it to the body named here. See SOURCE.md.
ROOT_LINK = "pelvis"
ROOT_BODY = "world"


def parse_args(argv):
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="h2_assets/H2_inspire_pbr_manifest")
    parser.add_argument("--out", default="data/robots/h2_inspire/visual_pbr")
    parser.add_argument("--runtime-manifest", default=None,
                        help="defaults to <out>/manifest.json")
    return parser.parse_args(argv)


def frame_of(entry):
    return Matrix.LocRotScale(Vector(entry["pos"]),
                              Quaternion(entry["quat_wxyz"]).normalized(),
                              Vector((1.0, 1.0, 1.0)))


def main():
    args = parse_args(list(sys.argv))
    manifest = json.load(open(f"{args.manifest}.json"))
    links = json.load(open(f"{args.manifest}_links.json"))
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    by_body = {}
    for entry in manifest:
        by_body.setdefault(entry["link"], []).append(entry)

    original = {obj.name: obj.matrix_world.copy() for obj in bpy.data.objects}
    runtime = []
    try:
        for link in sorted(by_body):
            entries = by_body[link]
            world_body = frame_of(links[link])
            body_to_world = world_body.inverted()

            objects = []
            for entry in entries:
                obj = bpy.data.objects.get(entry["blender_object"])
                if obj is None:
                    raise SystemExit(f"{entry['blender_object']} is not in the .blend; "
                                     f"the manifest and the authoring file disagree")
                obj.matrix_world = body_to_world @ original[obj.name]
                objects.append(obj)

            bpy.ops.object.select_all(action="DESELECT")
            for obj in objects:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = objects[0]
            selected = {o.name for o in bpy.context.selected_objects}
            wanted = {o.name for o in objects}
            if selected != wanted:
                raise SystemExit(f"selection for {link} is {sorted(selected)}, "
                                 f"expected {sorted(wanted)}")

            path = os.path.join(out_dir, f"{link}.glb")
            bpy.ops.export_scene.gltf(
                filepath=path,
                export_format="GLB",
                use_selection=True,
                export_materials="EXPORT",
                export_normals=True,
                export_texcoords=True,
                export_tangents=False,        # no normal maps authored, so no tangents needed
                export_apply=False,           # never evaluate modifiers onto the mesh
                export_yup=True,              # glTF is Y-up; the loader converts back
                export_cameras=False,
                export_lights=False,
                export_animations=False,
                export_skins=False,
                export_morph=False,
                export_extras=False,
                export_draco_mesh_compression_enable=False,
                export_image_format="AUTO",
            )
            materials = sorted({slot.name for obj in objects for slot in obj.data.materials
                                if slot})
            runtime.append({
                "mujoco_body": ROOT_BODY if link == ROOT_LINK else link,
                "authoring_link": link,
                "glb": os.path.relpath(path, os.path.join(os.getcwd(), "data")),
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                "source_objects": [e["blender_object"] for e in entries],
                "source_meshes": [e["mesh"] for e in entries],
                "materials": materials,
                "primitives": len(objects),
                "vertices": sum(len(o.data.vertices) for o in objects),
                "polygons": sum(len(o.data.polygons) for o in objects),
                "world_pos_at_q0": links[link]["pos"],
                "world_quat_wxyz_at_q0": links[link]["quat_wxyz"],
                "bytes": os.path.getsize(path),
            })
            print(f"[export] {link:32s} {len(objects)} obj  {len(materials)} mat  "
                  f"{os.path.getsize(path)/1024:8.1f} KiB")
    finally:
        for obj in bpy.data.objects:
            if obj.name in original:
                obj.matrix_world = original[obj.name]

    target = args.runtime_manifest or os.path.join(out_dir, "manifest.json")
    with open(target, "w") as handle:
        json.dump({
            "source_blend": "h2_assets/H2_inspire_pbr.blend",
            "authoring_manifest": f"{args.manifest}.json",
            "frame": "each GLB is expressed in its MuJoCo body's local frame at q=0",
            "root_note": (f"'{ROOT_LINK}' has no MuJoCo body: attaching a fixed-base robot "
                          f"merges its root into '{ROOT_BODY}', so the runtime anchors that "
                          f"GLB to the robot's base placement instead"),
            "bodies": runtime,
        }, handle, indent=1)
    print(f"[export] {len(runtime)} GLBs -> {out_dir}")
    print(f"[export] runtime manifest -> {target}")
    print(f"[export] authoring file NOT saved; transforms restored")


if __name__ == "__main__":
    main()
