# `mujoco_genesis`: MuJoCo physics with Genesis rendering

`--sim-mode=mujoco_genesis` keeps MuJoCo as the **only** physics authority and uses
[Genesis](https://github.com/Genesis-Embodied-AI/Genesis) as the rendering backend, in
the same role Isaac Sim plays in `mujoco_isaac`:

```text
Policy / Agent -> SimpleEnv -> MuJoCo physics -> state synchronization -> Genesis -> RGB
```

The invariant is

```text
x_genesis(t) := transform_of(x_mujoco(t))
```

This is enforced structurally, not by convention: every entity is created with
`gs.materials.Kinematic()`, Genesis' visualization-only material, so the entities live in
Genesis' *kinematic* solver and its rigid (dynamics) solver holds nothing at all --
there is no dynamics state that could be integrated. `genesis.Scene.step()` is never
called either, so `scene.t`, `sim.cur_step_global` and `sim.cur_t` all stay at `0`;
`GenesisSimulator.assert_no_physics_advanced()` checks all of them plus the inactive rigid
solver, and the sync-check script calls it every step. Writing a pose or a joint angle
re-runs Genesis' forward kinematics for links and geoms, which is all the renderer needs.

## Renderers

```text
mujoco_genesis
   ├── raster  (default)  Kinematic entities, OpenGL rasterizer
   └── nyx                Nyx FastPathTracer via the gs-nyx sensor plugin
```

Select with `--genesis-renderer` on the CLI, the `genesis_renderer=` kwarg to `gym.make`,
or `SIMPLE_GENESIS_RENDERER` in the environment. Both renderers share the *same* MuJoCo
state bridge, the same observation keys and the same camera transforms; only the pixels
differ.

```bash
uv pip install gs-nyx gs-nyx-plugin      # optional, Nyx only
# Tested pair: gs-nyx==0.1.5 with gs-nyx-plugin==0.1.6. Pinning the plugin to 0.1.5
# against gs-nyx 0.1.5 fails at scene build: the plugin sets `CameraAsset.fovY`,
# which that gs-nyx build does not expose. Unpinned resolution picks 0.1.6 and works.

MUJOCO_GL=egl python -m simple.cli.datagen simple/G1WholebodyBendPickMP-v0 \
  --sim-mode=mujoco_genesis --genesis-renderer=nyx --headless --no-webrtc \
  --render-hz=50 --num-episodes=1 --dr-level=0 --save-dir=data/datagen_nyx
```

### The Nyx frame lifecycle

Nyx is a Genesis *sensor*, not a scene renderer, and it renders lazily on `read()`. With
`scene.t` frozen at 0 the sensor's time-based staleness check never fires, so each frame
does exactly:

1. `GenesisSimulator.set_states()` writes the MuJoCo state into the entities and calls
   `sensor.update_camera_pose(pos, lookat, up)` per camera — the public API that both
   applies the MuJoCo camera transform *and* marks the sensor stale;
2. `render()` calls `scene.visualizer.update_visual_states(force_render=True)` **once per
   frame** (not per camera), pushing those poses into `dyn_state.vgeoms`, which is what the
   Nyx bridge uploads;
3. each sensor's `read()` re-renders and returns `(B, H, W, 3)` uint8.

Both refreshes are required: with only the stale flag the re-render stays within the path
tracer's sampling noise (0.12 vs 1.41 mean abs difference), and with only the visual
refresh `read()` returns its cache.

### TEMPORARY NYX COMPATIBILITY WORKAROUND

`gs-nyx-plugin` (checked through 0.1.6) uploads per-frame transforms from `scene.rigid_solver.dyn_state.vgeoms`
and treats only `RigidEntity` instances as exportable. A kinematic scene therefore hands it
a one-row transform buffer for N visual geoms and the native renderer **segfaults**. Until
the plugin reads the kinematic solver, `renderer="nyx"` builds `gs.materials.Rigid()`
entities and the physics guarantee is the counter-based one, asserted on *every*
`GenesisSimulator.step()`: `Scene.step()` is never called, `scene.t`, `sim.cur_step_global`
and `sim.cur_t` all stay 0, gravity is zeroed and every pose is overwritten from MuJoCo.
The raster path is unchanged and keeps the stronger structural guarantee (kinematic
entities, rigid solver inactive). `test_nyx_uses_rigid_entities_as_documented_workaround`
pins this so that removing it is a deliberate change.

Nyx lighting comes from `Layout.lights`, the same list the rasterizer reads. Precedence:
an explicit `GenesisSimulator(nyx_lights=...)` wins; otherwise the layout's lights are mapped;
otherwise `NYX_DEFAULT_LIGHTS` keeps the scene lit. Only the three light types the installed
plugin accepts are emitted -- `directional`, `point`, `spot` -- and only the properties that
survive the bridge (direction, position, colour, intensity, range, spot cone angles). Area
lights, light radius/length, softness and ambient have no counterpart in `gs-nyx-plugin` and
are deliberately not mapped; a USD-authored rig degrades to a point light. `spp=16` by default
(`GenesisSimulator(nyx_spp=...)`), FastPathTracer with denoising. Materials and HDRI/environment
maps are still not mapped.

Two consequences of how the plugin works:

* Lights are **scene-global**, but the plugin unions the light list of *every* Nyx sensor,
  so SIMPLE attaches them to the first camera only -- handing the same list to each camera
  would multiply the scene's lighting by the number of cameras.
* Nyx **bakes** its lights into the scene description at `Scene.build()` and exposes no way to
  change them afterwards, so the light set is part of the Genesis structural signature in Nyx
  mode: changing it rebuilds the scene. The rasterizer swaps lights in place (`_apply_lights`)
  and is deliberately left out of that signature.

## Installation

Genesis is an *optional* dependency; `mujoco` and `mujoco_isaac` users never import it
(`simple.engines` exposes `GenesisSimulator` lazily).

```bash
uv pip install "genesis-world>=1.3.3,<2"    # or: uv sync --extra genesis
export MUJOCO_GL=egl                        # headless rendering for MuJoCo
```

`genesis-world` prints a warning with SIMPLE's pinned `torch==2.7.0`
(`'torch<2.8.0' is not supported`); rendering and kinematics work regardless -- this was
validated on the tasks below.

## Usage

```bash
# any existing task, unchanged, with the Genesis renderer
python scripts/genesis_sync_check.py simple/G1WholebodyBendPickMP-v0 \
  --sim-mode=mujoco_genesis --steps=50 --save-dir=data/output/genesis_sync

# the same episode with Isaac Sim
python scripts/genesis_sync_check.py simple/G1WholebodyBendPickMP-v0 \
  --sim-mode=mujoco_isaac --steps=50 --save-dir=data/output/isaac_sync
```

Programmatically:

```python
env = gym.make(
    "simple/G1WholebodyBendPickMP-v0",
    sim_mode="mujoco_genesis",
    genesis_renderer="raster",   # or "raytracer" / "batch"; also SIMPLE_GENESIS_RENDERER
)
```

## What is synchronized, and how

`GenesisSimulator.step(mujoco_sim)` takes a snapshot of MuJoCo and writes it into Genesis.
Every lookup is **by name**; an unmappable joint, object or link raises instead of being
skipped.

| MuJoCo source (scratch render state)        | Genesis target                        |
| ------------------------------------------- | ------------------------------------- |
| robot *anchor* body                          | robot entity base link pos/quat       |
| robot joints, by name                        | `entity.set_qpos(qs_idx_local=...)`   |
| object body of each *actor instance*         | that instance's object entity         |
| `articulate_base` body + `articulate_joint*` | articulated entity base + joint qpos  |
| `table` / `table2` bodies, `ground` geom     | box / plane entity poses              |
| `cam_xpos` / `cam_xmat`, `cam_fovy`          | `camera.set_pose(transform=...)`      |

### The scratch render state

The snapshot is **not** read from the live `MjData`. `mj_step` integrates `qpos`/`qvel` but
leaves the Cartesian quantities (`xpos`, `cam_xpos`, ...) at the values computed at the
start of the step, so a renderer needs them recomputed -- and doing that in place would
hand task code a mixed-time state (fresh frames next to last step's contacts and sensors).
`MujocoRenderState` therefore copies the integration state (`qpos`, and mocap poses when the
model has any) into a scratch `MjData` allocated once per compiled model, and runs the
smallest sufficient pipeline there:

* `mj_kinematics` -- body, geom and site frames;
* `mj_comPos` -- only when a camera mode needs `subtree_com` (tracking / target-com);
* `mj_camlight` -- camera and light frames. **Required**: `mj_kinematics` alone leaves
  `cam_xpos`/`cam_xmat` untouched.

Enabling `mujoco_genesis` therefore cannot change anything MuJoCo-visible; two tests pin
that down (byte-identical live `MjData`, and identical qpos/qvel/contacts/reward/success
for the same seed and actions with and without the visual backend).

### Object identity

Objects are keyed by **canonical actor-instance id** -- the key of the actor in
`layout.actors` (`"target"`, `"distractor_0"`, ...), which `MujocoSimulator.mj_objects` and
the task `info` dict already use. The semantic asset label (`"bottle"`) is *not* an
identity: two actors can hold the same asset. Genesis keeps a pool of entities per asset and
binds one to each instance on every layout update, and
`MujocoSimulator.mj_object_body_names` maps the instance id onto the MuJoCo body that backs
it (the label is kept as the body name while it is unique, so existing models and the Isaac
backend are unchanged; a second instance of the same asset gets a qualified name).

Notes on the conventions:

* **Quaternions** are `(w, x, y, z)` in both engines, so orientations are copied verbatim.
* **World frame**: all setters use `relative=False`, so Genesis morph offsets never apply.
* **Cameras**: MuJoCo and Genesis (pyrender/OpenGL) both look down `-Z` with `+X` right
  and `+Y` up, so `cam_xmat` is written straight into the Genesis camera transform with
  no axis remapping, and `cam_fovy` (vertical FoV, degrees) is Genesis' `fov` directly.
  This differs from Isaac Sim, whose `Camera.set_local_pose` uses the "world" camera axes
  (`+X` forward, `+Z` up) -- that is why `MujocoSimulator._build_camera` rotates the
  SIMPLE camera pose while this backend does not. Mounted cameras (`eye_in_head`,
  `eye_in_hand`) need no special handling: MuJoCo already computes their world pose.
* **Consistency**: `mj_step` integrates `qpos` but leaves `xpos`/`cam_xpos` at the values
  computed at the start of the step. The snapshot therefore calls `mujoco.mj_kinematics`
  first, so joint angles and body/camera frames describe the same instant. Without it the
  feet of a walking G1 lag by ~2 mm.
* **Camera mounting** is embodiment metadata: `Robot.camera_mounts` names the MuJoCo body a
  camera is bolted to (`CameraMount(parent_link, position, quaternion)`), and MuJoCo builds
  the camera as a child of that body so its world transform is `T_world_parent_link @
  T_parent_camera`. Genesis does not duplicate that kinematics: it reads the resulting
  `cam_xpos`/`cam_xmat`. Isaac-side link names (`fr3_hand`, `right_hand_camera_base_link`)
  are USD prim names and generally differ from the MJCF body names, which is why the mounts
  are declared explicitly.
* **Base pose** comes from a *body*, not `qpos[:7]`, so fixed-base robots (no free joint)
  work too. The body is chosen by `EntityAnchor`: normally it is the Genesis entity's base
  link (`pelvis` for the G1), but Genesis' MJCF parser keeps the MJCF `world` body as the
  root of some fixed-base assets -- the SIMPLE articulated objects do this -- and that root
  has no meaningful MuJoCo counterpart (MuJoCo's `world` body is pinned at the origin). The
  anchor is then the first link that is rigidly attached to that root *and* exists as a
  MuJoCo body (e.g. `articulate_base`); the constant base->anchor offset is measured once
  after `Scene.build()` and applied on every sync. `GenesisSimulator.robot_anchor_link` /
  `articulated_anchor_link` report which body is used.

## Scene construction

Genesis scenes are immutable after `Scene.build()`, so `update_layout()` rebuilds only
when the *structure* changes (assets, primitive sizes, camera resolution/FoV, renderer).
Poses are never part of that signature -- they come from MuJoCo every step. Objects
returned by `task.preload_objects()` are all created up front and parked at `z = -100`
while unused, the same trick Isaac Sim uses.

Assets are resolved from what SIMPLE already ships (`resolve_object_mesh_files`):
the watertight `manifold.obj` next to the convex decomposition when present, otherwise the
MuJoCo convex pieces. The robot and articulated objects are loaded from the **same MJCF**
MuJoCo uses, which is what makes the link/joint names line up.

Measured on an L40S with `simple/G1WholebodyBendPickMP-v0` (G1 + 75 preloaded GraspNet
objects + 4 cameras at 640x360): first reset ~31 s (scene build), later resets ~2.5 s
(no rebuild), ~150 ms per step for the four Genesis renders.

## Validation

```bash
# state-level + camera-level diagnostics on a real task
MUJOCO_GL=egl python scripts/genesis_sync_check.py simple/G1WholebodyBendPickMP-v0 \
  --sim-mode=mujoco_genesis --steps=20

# unit/integration tests (G1 assets + genesis required)
MUJOCO_GL=egl pytest scripts/tests/test_genesis_sync.py -v
```

Typical numbers for `simple/G1WholebodyBendPickMP-v0`:

```text
worst link position error : 2.9e-07 m
worst link rotation error : 6.1e-05 deg
worst object position err : 1.4e-08 m
depth 'front_stereo_left' : median 0.0028 m, row_shift 0, col_shift 0
```

(The residuals are Genesis' float32 kinematics; with `precision="64"` the two engines
agree to ~1e-16 m.)

## Cost

Per rendered frame, measured on an L40S with `simple/G1WholebodyBendPickMP-v0` (four
640x360 cameras) while the GPUs were shared with other jobs, so treat the absolute values as
an upper bound:

| stage                          | ms/step (median) |
| ------------------------------ | ---------------- |
| MuJoCo physics + control       | 8.4              |
| scratch state refresh          | 0.02             |
| snapshot creation              | 0.24             |
| Genesis state application      | 37.7             |
| first camera (incl. scene refresh) | 28.8         |
| other three cameras            | 86.9             |
| image conversion               | 0.32             |
| **total**                      | **163.9**        |

With `--genesis-renderer=nyx` on the same task (four 640x360 cameras, spp=16, GPUs shared):
first reset ~37 s (Genesis build + Nyx scene export), first render 30 ms, then ~32 ms
median for all four cameras together (~8 ms per camera), MuJoCo step ~6 ms, state
application ~22 ms, ~62 ms median per environment step.

`scripts/genesis_sync_check.py --profile-steps=N` reproduces this table. The dominant costs
are the per-camera OpenGL render/readback and the ~17 individual GPU state writes per frame;
neither is addressed yet.

MuJoCo does not render at all in this mode unless a debug comparison asks for it, and
environments with several control substeps per frame (Sonic) synchronize Genesis once per
*consumed* frame rather than per substep (`GenesisSimulator.requires_step_sync is False`).

## Domain randomization

Physics DR stays on the MuJoCo side. Visual DR hooks on the Genesis side:

* `set_camera_parameters(cam, transform=... | pos=..., lookat=...)` -- applies immediately
  and detaches that camera from the MuJoCo camera state until `follow_mujoco=True`.
* `set_light_parameters(lights=None)` -- re-applies the layout lights to the live scene.
* `set_material_parameters(...)` -- records overrides and raises `NotImplementedError`:
  Genesis surfaces cannot change after `Scene.build()`.

Camera intrinsics are fixed at build time, so a resolution/FoV change is picked up through
the structural signature (i.e. it rebuilds the scene).

## Known limitations

* **No HSSD room.** Genesis cannot import the USD scenes without `usd-core`; the visual
  twin contains ground + table(s) + objects + robot, matching the MuJoCo world.
* **Materials/textures.** Objects render with their geometry, not the Isaac USD materials;
  `MaterialDR` is not applied to Genesis.
* **Lighting is approximate.** SIMPLE's Isaac/USD light intensities are rescaled by
  `light_intensity_scale` (default `1e-4`, chosen so exposure roughly matches the MuJoCo
  render) and Genesis' rasterizer supports at most 4 lights, so extra layout lights are
  dropped with a printed notice.
* **Depth parity.** MuJoCo and Genesis depth buffers differ by ~2-3 mm (median) at 2-4 m.
  The difference is a positive bias proportional to distance squared -- the signature of
  depth-buffer quantization, explained by the clip ranges (MuJoCo derives znear=0.02/zfar=118
  from the model extent, Genesis uses the camera's 0.2/5.0) -- not a synchronization error.
* **Genesis state application** costs ~25-40 ms/frame because each entity pose is written
  with its own call. Batching or deferring Genesis' forward kinematics was measured and not
  adopted in this pass (the win was inconsistent and the machine's GPUs were contended).
* **Renderers.** `raster` (default), `raytracer` and `batch` map to the renderers Genesis
  1.3.3 exposes. There is no `nyx` renderer in this version; `GenesisSimulator` raises
  with the list of supported names rather than pretending.
* **Genesis physics, H2/X2 embodiments and Genesis-only mode are not implemented.**
