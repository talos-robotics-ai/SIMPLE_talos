# MC70 CNC — asset provenance

This directory is the **authoritative** MC70 machining-centre model for SIMPLE. It is
self-contained: nothing outside SIMPLE is needed to load, simulate, render or test it.

## Where the model came from

Derived from `talos-robotics-ai/h2_mc70` (commit `0c628e1`, 2026-08-13), where
`mc70_colored_complete.xml` was composed from two geometry-only MJCFs (`mc70_static.xml`
and `mc70_door.xml`) generated from the manufacturer's CAD model of the machine.

This is attribution, not a dependency. That repository is not read at setup, build, test or
run time, and the copies here are the source of truth.

## Contents

| Path | What it is |
| --- | --- |
| `mc70.xml` | The MuJoCo model: static machine body plus one sliding door |
| `mc70_static/` | 253 meshes of the machine frame, enclosure, spindle and table |
| `mc70_door/` | 23 meshes of the door (3 visual, 20 collision) |
| `*/material.mtl` | Referenced by `mtllib` directives in 56 of the OBJ files |
| `visual/` | Two textured GLBs rendered **instead of** the MJCF's visual geoms, one per MuJoCo body. Rendering only -- no physics reads them. See `visual/SOURCE.md`. |

The imported closure is exactly the 276 meshes `mc70.xml` references — the source
directory's `curobo/` exports (four OBJ files baked into a robot pelvis frame) are **not**
imported: they are a product of a specific planning setup rather than part of the model.

## Changes made to the imported model

**`mc70.xml` — added `door_handle_site`.** The imported XML defines no sites at all, so the
door handle had no addressable frame. The site is attached to the `door` body, so it moves
rigidly with the door.

* **Position** `13.294685 -23.624393 1.427533` (door body frame) is the bounding-box
  centre of the handle bar, computed from the 452 vertices of the two collision meshes that
  make it up, `mc70_door_collision_13` and `mc70_door_collision_17`. Deliberately derived
  from collision geometry, not from the visual meshes, and from the bounding box rather
  than the vertex mean, which is weighted by mesh tessellation and lands 15 mm away. The
  bar is 0.923 m long with a 47 x 76 mm cross-section.
* **Orientation** `quat 0.70710678 0 0 0.70710678` gives, with the door closed, world axes
  `+X = -Y_world` (the machine's operating side, i.e. the direction a robot approaches
  from), `+Y = +X_world` (opposite the door's opening travel) and `+Z = +Z_world` (along
  the bar). This is the *physical* handle frame; no robot-specific grasp offset is encoded.

Nothing else was changed: geometry, materials, inertias, the `door` body, the `door_slide`
joint and its range, the `door_position` actuator and the `door_static_exclusion` contact
exclusion are all as imported.

## Model facts worth knowing

* **The door slides, it does not swing.** `door_slide` is a prismatic joint, range 0 to
  0.8 m, travelling along world -X as the value grows.
* **There is no second articulated part.** The model has exactly one joint; the machine's
  table and spindle are baked into the static `mc70` body.
* **Coordinates are CAD coordinates.** The model's origin is the CAD origin, and the
  machine sits roughly 29 m away from it, spanning world X 11.0 to 17.0 and
  Y -28.5 to -21.3. Placing the asset in a SIMPLE layout therefore offsets it by that
  amount; `MC70Asset.machine_offset` records the transform if a scene needs to compensate.
* **`inertiagrouprange="2 2"`** means only group-2 geoms contribute inertia. The static
  body's inertia comes out at ~125 t and the door at the 30 kg its `<inertial>` declares.
* **What you see is not what MuJoCo simulates.** The group-2 OBJs in `mc70_static/` and
  `mc70_door/` are still the model's own visual geoms and still define its inertia, but the
  visual backends render `visual/*.glb` in their place (see `visual/SOURCE.md` for the
  material state and the two known renderer limitations). Geometry is unaffected either
  way: the GLBs and the MJCF's visual meshes agree to a bidirectional Hausdorff distance of
  3.9e-6 m, which is the float32 floor at this model's ~29 m from the origin.
