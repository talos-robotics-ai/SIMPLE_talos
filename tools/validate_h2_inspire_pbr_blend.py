"""Dump the built ``H2_inspire_pbr.blend`` for validation against the live robot model.

Run under Blender; it writes a JSON the project-side checker reads::

    blender -b h2_assets/H2_inspire_pbr.blend \
        --python tools/validate_h2_inspire_pbr_blend.py -- --out /tmp/h2_blend_dump.json

For every object it records the world transform and the *world-space* geometry -- vertex
count, centroid and axis-aligned bounds. Comparing geometry rather than only frames is what
makes the check meaningful: a frame can be right while the mesh sits somewhere else, and the
two conventions (Blender's raw STL coordinates, MuJoCo's re-centred mesh data) differ by an
offset that cancels only if the placement is actually correct.
"""

from __future__ import annotations

import argparse
import json
import sys

import bpy


def parse_args(argv):
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="/tmp/h2_blend_dump.json")
    parser.add_argument("--vertices", default=None,
                        help="optional .npz to write every object's world-space vertices to")
    return parser.parse_args(argv)


def collection_of(obj):
    return obj.users_collection[0].name if obj.users_collection else None


def main():
    args = parse_args(list(sys.argv))
    entries = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        matrix = obj.matrix_world
        world = [matrix @ vertex.co for vertex in obj.data.vertices]
        xs = [v.x for v in world]
        ys = [v.y for v in world]
        zs = [v.z for v in world]
        count = len(world)
        location, rotation, scale = matrix.decompose()
        entries.append({
            "object": obj.name,
            "collection": collection_of(obj),
            "materials": [slot.name for slot in obj.data.materials if slot],
            "vertices": count,
            "polygons": len(obj.data.polygons),
            "world_pos": list(location),
            "world_quat_wxyz": list(rotation),
            "world_scale": list(scale),
            "centroid": [sum(xs) / count, sum(ys) / count, sum(zs) / count],
            "aabb_min": [min(xs), min(ys), min(zs)],
            "aabb_max": [max(xs), max(ys), max(zs)],
        })
    payload = {
        "objects": entries,
        "collections": {c.name: [o.name for o in c.objects] for c in bpy.data.collections},
        "materials": {m.name: list(m.diffuse_color) for m in bpy.data.materials},
        "object_count": len(entries),
        "blender": bpy.app.version_string,
    }
    with open(args.out, "w") as handle:
        json.dump(payload, handle)
    print(f"[dump] {len(entries)} mesh objects -> {args.out}")

    if args.vertices:
        # Full world-space vertices, so the checker can measure a real point-set distance
        # rather than trusting bounds. numpy ships with Blender.
        import numpy

        arrays = {}
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            matrix = obj.matrix_world
            arrays[obj.name] = numpy.asarray(
                [tuple(matrix @ vertex.co) for vertex in obj.data.vertices], dtype=numpy.float64)
        numpy.savez_compressed(args.vertices, **arrays)
        print(f"[dump] world vertices -> {args.vertices}")


if __name__ == "__main__":
    main()
