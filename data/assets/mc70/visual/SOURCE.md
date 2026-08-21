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

53 materials in `mc70_static.glb`, 5 in `mc70_door.glb`; all Principled BSDF, 6 embedded
textures (5 JPEG decals + 1 PNG), no external references. Everything exports `OPAQUE`
except the three glass/overlay materials, which export `BLEND`: `Picture` and
`FAMUP_VETRO` in the static GLB, `FAMUP_VETRO.001` in the door GLB. Every
`metallicFactor` and `roughnessFactor` is inside the glTF-required `[0, 1]` range.

The current files carry a **PBR material pass** on top of the flat-colour values the CAD
import produced. Geometry was untouched by that pass: the meshes here are bit-identical to
the pre-PBR export (POSITION / NORMAL / TEXCOORD / indices / node transforms all compare at
exactly `0.0`), so `T_body_visual = Rz(180 deg)` with zero translation is unchanged.

### Exported values

| Material | Users | metallic | roughness | What it is |
| --- | --- | --- | --- | --- |
| `FAMUP_VIOLACEO` | 40 | 0.0 | **0.20** | painted violet/blue panels, incl. the door leaf |
| `FAMUP_COLONNAVIOLA` | 3 | 0.0 | **0.20** | painted violet column |
| `FAMUP_PANNA` | 43 | 0.0 | **0.30** | cream painted body |
| `FAMUP_CROMATO` | 29 | **1.0** | **0.20** | chrome — the door handle bar and trim |
| `FAMUO_ACCIAIOMEIO.001` | 40 | **1.0** | **0.25** | mid steel |
| `FAMUP_ACCIAIOCHIARO` | 36 | **1.0** | 0.50 | light steel (metallic only; roughness left at 0.5) |
| `FAMUP_ACCIAIOTAVOLA` | 1 | **1.0** | **0.20** | machine table steel |
| `FAMUP_TAVOLAINTERMEDIA` | 1 | **1.0** | **0.24** | intermediate table |
| `FAMUP_HMIGRIGIO` | 1 | 0.0 | **0.45** | HMI grey plastic |
| `FAMUP_NEROLUCIDO` | 21 | 0.0 | **0.40** | gloss black |
| `PANNELLO_FAMUP_NEROLUCIDO` | 1 | 0.0 | **0.08** | glossy black HMI panel front — see below |
| `FAMUP_VETRO` | 5 | 0.0 | **0.05** | glass, `alpha 0.20`, `alphaMode: BLEND` |
| `FAMUP_VETRO.001` | 1 | 0.0 | **0.10** | dark smoked glass, front door pane — see below |

Base colours, alpha, IOR and transmission were **not** touched by the PBR pass; only
metallic and roughness, plus the one slot reassignment below.

**`PANNELLO_FAMUP_NEROLUCIDO` is deliberate.** It is a separate, glossier black
(`roughness 0.08` vs `FAMUP_NEROLUCIDO`'s 0.40) assigned to slot 0 of exactly one object,
`6av78632mb100aa0_1.091`, the front face of the Siemens HMI panel. It is the only material
assignment that differs from the pre-PBR export, and it is intentional — do not "fix" it by
folding it back into `FAMUP_NEROLUCIDO`.

### Glass

The machine has six glazed panes, on two materials.

`FAMUP_VETRO` (5 panes, all in `mc70_static.glb`) departs from the original CAD material:
`metallic 1.0 -> 0.0`, `roughness 0.0 -> 0.05`, keeping `alpha 0.2`. The original was a
mirror-metal-with-alpha combination that no glTF consumer renders as glass. Two alternatives
were tested and rejected: leaving it as-is (opaque-looking in a path tracer) and
`KHR_materials_transmission` (exports `alphaMode: OPAQUE`, so the pane goes fully opaque in
any renderer that ignores the extension, including Genesis'). The five panes are the right
and left flanks (`None.007`, `None.091`), the roof (`None.096`), the upper left
(`None.121`), and the rear door `PortelloneFamup` — none of them faces the operator.

### The front operator-door pane — `FAMUP_VETRO.001`

The front operator-door pane, node `None.182` in `mc70_door.glb`, deliberately uses its own
material, **`FAMUP_VETRO.001`**. This is a **dark smoked-glass visual variant**, authored on
purpose and not a stray duplicate of `FAMUP_VETRO`; the name is intentional. It is the only
material assignment in the door GLB that differs from the light-glass build, and the only
pane that does not use `FAMUP_VETRO`.

| | value |
| --- | --- |
| `baseColorFactor` | `[0.0075, 0.010329, 0.012982, 0.20]` — near-black blue-grey |
| `metallicFactor` | **0** |
| `roughnessFactor` | **0.10** |
| `alphaMode` | **`BLEND`** |
| alpha | **0.20** |
| `doubleSided` | `true` |

**Why it is dark.** Nyx 0.1.5 does not render true alpha transparency or refraction (see
*Known renderer limitations* below), so a physically-authored pane reads as a flat, light
grey slab that hides the machine interior without looking like glass at all. Darkening the
base colour and dropping roughness to 0.10 makes the same opaque Nyx result read as *smoked
glazing over an unlit interior*: the pane is dark and picks up a clear specular reflection
of the robot standing in front of it, rather than looking like black paint.

**The asset is not being converted to an opaque material.** `alphaMode` stays `BLEND` and
alpha stays `0.20`, so the transparent semantics are preserved in the GLB itself. The two
renderers simply consume them differently:

* **Genesis rasterizer** — still alpha-blends the pane. The CNC interior (spindle, table,
  vise) remains visible through it at unchanged contrast, merely tinted darker; measured
  detail behind the pane is unchanged (window-region std `20.5 -> 20.6`).
* **Nyx** — renders it opaque, but now dark and specular, which is the intended appearance.

This is therefore a **visual compromise for one renderer, not a change of glass semantics**.
True transparency under Nyx remains an upstream renderer limitation; when it is fixed, or
when a glass-capable renderer replaces Nyx, this pane is a one-material revert.

Geometry is untouched by this change. Against the light-glass build the door GLB compares at
exactly `0.0` on POSITION / NORMAL / TEXCOORD_0 / indices / node names / hierarchy / local
and world transforms, and `mc70_static.glb` is byte-identical, so `T_body_visual =
Rz(180 deg)` with zero translation is unchanged.

One caveat for anyone editing the source: the Blender material carries `IOR 1.5`, but that
value **does not survive glTF export** — `KHR_materials_ior` is only emitted alongside
transmission, which is 0 here. Neither current renderer consumes IOR, so nothing is lost
today, but the IOR lives only in the `.blend`.

## Known renderer limitations

Both are Genesis-side, not asset defects. Neither is worked around here.

* **Glass is opaque under Nyx.** Transparent in the Genesis rasterizer, opaque in Nyx:
  Genesis' GLB loader does not carry `baseColorFactor.a` into `surface.opacity`, and the
  `gs-nyx-plugin` material bridge has no transmission or alpha-blend path. No choice of
  glTF material changes it. This is why the front door pane uses the dark
  `FAMUP_VETRO.001` variant above — a workaround for the renderer's appearance, not for the
  asset, which keeps `alphaMode: BLEND` and `alpha 0.20`.

* **The Genesis rasterizer does not visibly benefit from metallic/roughness.** The loader
  leaves `surface.metallic` and `surface.roughness` at `None` for every material and the
  rasterizer uses diffuse colour only, so raster output is *pixel-identical* before and
  after the PBR pass (measured: `max |dRGB| = 0`). Nyx does honour both — the metal
  materials pick up proper specular response there. Authoring further metallic/roughness
  detail only pays off in Nyx until that loader gap is closed.
