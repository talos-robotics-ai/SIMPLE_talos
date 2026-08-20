# MC70 render meshes — provenance

Two self-contained GLBs, one per MuJoCo body, rendered instead of the MJCF's own visual
geoms (see `simple.assets.mc70.MC70Asset.visual_overrides`). **Rendering only** — nothing
here reaches the physics model, which keeps every geom it had.

| File | MuJoCo body | Nodes | Triangles | Size |
| --- | --- | --- | --- | --- |
| `mc70_static.glb` | `mc70` | 757 | 1,042,660 | 30.5 MB |
| `mc70_door.glb` | `door` | 22 | 28,026 | 1.03 MB |

## Where they came from

Exported from the manufacturer's Blender source for the same CAD model the MJCF was
generated from, with Blender 4.2 LTS (`export_scene.gltf`, GLB, `+Y` up, no Draco, no
decimation, no mesh joining, images embedded). That Blender file is **not** a dependency:
it is not read at setup, build, test or run time, and these two files are the source of
truth. Nothing under `mc70_assets/` is referenced by the runtime.

The exported closure was checked against the model the physics runs on: with the door
closed, the union of these two GLBs and the union of the MJCF's 56 visual meshes agree to a
**bidirectional Hausdorff distance of 3.9e-6 m** under `T_body_visual = Rz(180 deg)`. The
float32 vertex spacing at the machine's ~29 m from the asset origin is ~2e-6 m, so that is
the numerical floor, not a modelling error. `scripts/tests/test_visual_overrides.py` pins
it.

## What the door GLB contains

The MJCF renders the door as 3 visual geoms (panel, glass, handle) and leaves the rest of
the door assembly on the static body. `mc70_door.glb` carries the full 22-part assembly, so
the hardware that physically travels with the leaf also travels with it visually:

    panel · glass · handle · handle backing strip · 2 roller carriages (12 parts)
    2 bottom guide shoes · 3 corner fittings · latch

Membership was derived from the CAD assembly tree and confirmed by a swept-collision test:
across the joint's full 0–0.8 m travel the 22 parts clear every static neighbour, with the
only contact being the rollers on the fixed top rail. The three parts the MJCF already had
on the `door` body are a subset, so the split is a superset of the physical one and no part
is rendered twice.

Because the extra 19 parts are visual geoms of the **`mc70`** body in the MJCF, `mc70` and
`door` visuals are not a partition of the MJCF's per-body visuals — only their *union* is
preserved. Their collision geometry is untouched and stays where MuJoCo had it.

## Materials

52 materials, all Principled BSDF, 6 embedded textures (5 JPEG decals + 1 PNG), no external
references. 50 export `OPAQUE`; `Picture` and `FAMUP_VETRO` export `BLEND`.

`FAMUP_VETRO` (the door window and five other panes) is the one material changed from the
Blender source: `metallic 1.0 -> 0.0`, `roughness 0.0 -> 0.05`, keeping `alpha 0.2`. The
original was a mirror-metal-with-alpha combination that no glTF consumer renders as glass.
Two alternatives were tested and rejected: leaving it as-is (opaque-looking in a path
tracer) and `KHR_materials_transmission` (exports `alphaMode: OPAQUE`, so the pane goes
fully opaque in any renderer that ignores the extension, including Genesis').

**Known limitation:** the glass is transparent in the Genesis rasterizer and *opaque* in
Nyx. Genesis' GLB loader does not carry `baseColorFactor.a` into `surface.opacity`, and the
`gs-nyx-plugin` material bridge has no transmission or alpha-blend path, so no choice of
glTF material changes this. It is a renderer limitation, not an asset defect.
