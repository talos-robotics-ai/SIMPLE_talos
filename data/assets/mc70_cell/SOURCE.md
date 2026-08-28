# MC70 work cell — asset provenance

Everything in this directory is **generated** from `completeScene/scene_complete.blend`,
which is the source of truth for the cell's geometry, materials and poses. Nothing here
was authored by hand.

The cell is an MC70 machining centre with its work table jogged out toward the door, a
Brembo brake caliper clamped in the vise, an external workbench and a pad. It is consumed
by `simple.assets.mc70_cell` and the `h2_cnc_cell_mp` task.

## This does not modify the vendored MC70

`data/assets/mc70` is untouched, and so is the task built on it (`h2_open_cnc_door_mp`).
`mc70_cell.xml` reaches the vendored model's 276 meshes through `<compiler
meshdir="../mc70/">` rather than copying them, so this directory adds 31 MB of render
meshes and no duplicated geometry.

## Contents

| Path | What it is |
| --- | --- |
| `mc70_cell.xml` | The MuJoCo model: machine, relocated work table, workbench, pad |
| `cell_geometry.json` | Reference frames, collision boxes and the machine placement, as read out of the .blend |
| `visual/mc70_machine.glb` | 735 meshes → body `mc70` |
| `visual/mc70_door.glb` | 22 meshes → body `door` |
| `visual/cnc_table.glb` | 21 meshes → body `cnc_table` |
| `visual/brembo_brake.glb` | 13 meshes → the free brake body |
| `visual/workbench.glb` | 1 mesh → body `workbench` |
| `visual/workbench_pad.glb` | 1 mesh → body `workbench_pad` |
| `brembo/convex_piece_*.obj` | CoACD decomposition of the caliper, for MuJoCo collision |

## How to regenerate

Two steps, in order. Blender is **not** a SIMPLE dependency — these outputs are committed,
and nothing here runs at setup, build, test or import time.

```
blender -b completeScene/scene_complete.blend \
    --python scripts/build_mc70_cell_assets.py -- --out data/assets/mc70_cell
python scripts/build_mc70_cell_mjcf.py
```

The .blend is opened read-only: the exporter restores every root transform it moves and
never saves the file.

**Use Blender 4.2 LTS or newer.** The .blend header is `BLENDER-v400` and the scene uses
EEVEE Next and the AgX view transform. Blender 3.6.13 *appears* to open it and then
corrupts the load — the file was produced with 4.x. These assets were built with 4.2.13
LTS; `cell_geometry.json` records the version each build ran under.

## Reference frames

`WORLD_frame` is the simulation origin: the task sets `keep_ground_at_world_origin`, and
the Blender scene stands everything on z = 0, so simulation world coordinates and Blender
world coordinates are the same numbers.

| Frame | Position | Orientation | What it marks |
| --- | --- | --- | --- |
| `WORLD_frame` | `0 0 0` | identity | the origin |
| `MC70_frame` | `4.999986 3.000038 0` | Rz(−90°) | the machine |
| `BRAKE_frame` | `5.147017 2.364658 1.071243` | identity | the caliper's **bottom-face centre** |
| `BANCOTOP_frame` | `1.391182 4.381491 0.824994` | identity | the bench top's min-X/min-Y **corner** |
| `PAD_frame` | `2.391182 4.586491 0.835002` | identity | the pad's **top-face centre** |

`PAD_frame` is parented to `BANCOTOP_frame` in the .blend, at exactly
`(1.0, 0.204999924, 0.010008037)`. That relationship — not the pad's absolute position — is
what the model is built from.

The MC70 itself is placed at `position (30.7440865, 16.3114184, 0.00500081)`,
`quaternion (0.70710678, 0, 0, −0.70710678)`. That is not `MC70_frame`: the MC70's meshes
keep their CAD coordinate system, so the machine stands ~29 m from its own model origin,
and the placement is the transform that lands that model on `MC70_frame`. It is solved in
`build_mc70_cell_mjcf.py` out of the compiled model's own `mc70` body pose and the CAD
origin, and stored in `cell_geometry.json`.

## What changed relative to the vendored MC70, and why

The Blender scene has the CNC's work table jogged out toward the door. The vendored model
does not know about it — its table sits where the CAD was exported. The three
sub-assemblies moved by **different** amounts, which is what a machine table on its own X
and Y axes looks like:

| Blender parts | Displacement (Blender) |
| --- | --- |
| rail `None.192` + intermediate table `None.274` | `(−0.218573, 0, 0)` |
| `TAVOLA` | `(−0.253375, 0, 0)` |
| vise + 8 screws (17 parts) | `(−0.352560, −0.040439, 0)` |

So `mc70_cell.xml` lifts the table out of the static `mc70` body into a **jointless** child
body, `cnc_table`:

* `mc70_static_16` (`TAVOLA`) and `mc70_static_17` (the intermediate table) move with it.
  They are the only two table parts the MJCF holds as separate visual geoms — their
  materials have exactly one user each — and their displacement is *measured* against the
  Blender scene at build time, not declared.
* `mc70_static_collision_125` is **dropped**. It is the vendored model's one coarse
  collision hull over the table region, standing where the stowed table was; left in place
  it would hold the Brembo 19 mm above the surface it is meant to rest on.
* Eleven explicit boxes replace it, one per Blender part, **including the vise** — which
  the vendored model carries no collision for at all. `vise_support_plate` is the one that
  matters: its top face at z = 1.0723 is what the caliper sits on.
* A `cnc_table`/`door` contact exclusion is added, matching the `mc70`/`door` one the
  vendored model already had. Without it, splitting the body would silently *introduce*
  contacts the original model excluded.

`cnc_table` being jointless means MuJoCo still treats the machine as one welded rigid body.
Mass is conserved exactly across the split: 125170.9 kg before, 120356.7 + 4814.2 after.

The workbench and pad are added as welded world bodies with box collision. Both are
axis-aligned box assemblies in the .blend — five distinct z levels and six leg footprints —
so the boxes *are* the geometry rather than an approximation of it.

**The door is carried over verbatim**: body, `door_slide` joint and its 0–0.8 m range,
`door_position` actuator, all 23 geoms, `door_handle_site`, and the `door_static_exclusion`
contact pair.

## What was checked

* **The GLB frames are the vendored asset's.** `mc70_machine.glb` and `mc70_door.glb` were
  diffed node-for-node against `data/assets/mc70/visual/*.glb`: **max |Δv| = 1.0e-6 m** over
  the 710 machine nodes and **3.0e-6 m** over all 22 door nodes — the float32 floor at this
  model's distance from its origin. That is why they take the same
  `T_body_visual = Rz(180°)`. `cnc_table.glb` differs from the vendored file by exactly the
  table displacement above, and by nothing else.
* **The relocated geometry lands on the Blender parts.** Every one of the 11 table and vise
  collision boxes is within **0.041 mm** of the Blender part it was cut from, and the two
  moved visual meshes within **0.001 mm**. The workbench and pad bodies land on their
  frames within **0.028 mm**.
* **The brake GLB is in its own frame.** Its body-frame bounds come out at exactly
  `[−0.075, −0.16, 0] .. [0.075, 0.16, 0.09]` — 150 × 320 × 90 mm about `BRAKE_frame` — which
  is the assertion that makes `T_body_visual` the identity.
* **The door survives the round trip.** Joint type, range, axis and damping, the 30 kg leaf
  mass, the actuator's kp and ctrlrange, and the handle site's orientation all compare
  exactly against the vendored model.

`scripts/validate_h2_cnc_cell.py` re-runs all of this against a live environment, in both
`mujoco` and `mujoco_genesis` modes.

## Known limitations

* **The vise has no separate visual geom in the MJCF.** The vendored model merges its
  visual meshes by material across the whole machine, so the vise's 17 parts live inside
  `mc70_static_49/50/52` and cannot be moved without re-exporting the CAD. This only
  affects MuJoCo's *own* renderer (`--sim-mode mujoco`), where the vise still draws at the
  stowed position; the photorealistic path (`mujoco_genesis`) renders `cnc_table.glb` and
  is correct. The vise's **collision** is correct in both.
* **MuJoCo's XML writer emits ~6 significant figures.** At the MC70's ~29 m from its CAD
  origin that is ~0.1 mm of resolution, which is where the 0.03–0.04 mm placement errors
  above come from, and which moves `door_handle_site` by 15 µm. Mesh data is unaffected —
  it lives in the OBJ files — and 15 µm is 200× below the door task's own 3 mm grasp
  tolerance.
* **The Brembo weighs 0.1 kg**, not the ~4 kg a real caliper does. That is the engine's
  convention for every mesh object (`_build_object` splits a fixed 0.1 kg across the convex
  pieces, and the `need_gravity: False` path applies a matching pseudo-gravity), not a
  choice made here.
