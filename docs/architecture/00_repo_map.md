# 00 — Repository Map

**Phase 1 architecture audit. Read-only.** Nothing in the repository was changed to produce
this document. Every claim below cites a path and a symbol.

Method: static AST analysis of all 306 modules under `src/` (`/tmp/simple_arch_audit/analyze.py`,
temporary, not added to the repo). Modules were **not imported** — several initialize CUDA,
Isaac Sim or Genesis at import time (see [02](02_dependency_graph.md#6-import-time-side-effects)).
Machine-readable output is in [`generated/`](generated/). A small number of claims were
additionally confirmed by importing two leaf packages in an isolated interpreter; those are
labelled *verified at runtime* where they appear.

**Documents in this set**

| Doc | Covers |
|---|---|
| `00_repo_map.md` (this file) | Repository tree, package map, data/scripts/tests layout, original-vs-fork boundaries, glossary |
| [`01_entrypoints_and_registries.md`](01_entrypoints_and_registries.md) | Entrypoints, Gym registration, `TaskRegistry` / `RobotRegistry` / `AssetManager`, robot & sim-mode & renderer & agent selection, configuration precedence, H2 and G1 navigation traces |
| [`02_dependency_graph.md`](02_dependency_graph.md) | Import graph, layering, SCCs, centrality, third-party deps, import-time side effects, mutable global state, legacy paths, [**OBSERVATIONS FOR LATER**](02_dependency_graph.md#12-observations-for-later) |
| [`04_g1_wholebody_task.md`](04_g1_wholebody_task.md) | Class diagrams for one G1 whole-body task, `gym.make` → `mjData.ctrl`: construction, DR/Layout, agent+planner, controller stack, AMO policy, per-step sequence |

Architectural concerns discovered during the audit are collected in
[§12 OBSERVATIONS FOR LATER](02_dependency_graph.md#12-observations-for-later). Per the brief,
**none of them were acted on** — no code, test, asset or behaviour was modified.

---

## 1. Annotated repository tree

| Item | Purpose | Runtime-critical | Dev-only | Generated | Tracked | Consumed by |
| --- | --- | --- | --- | --- | --- | --- |
| `src/simple/` | The Python package. All library code. | ✅ | | | ✅ | everything |
| `scripts/` | 28 standalone tools: diagnostics, converters, checkers. Not importable as `simple.*`. | | ✅ | | ✅ | humans, CI |
| `scripts/tests/` | 6 pytest modules + 1 helper + 5 `.sh` smoke checks. **The repo has no top-level `tests/`.** | | ✅ | | ✅ | pytest |
| `data/` | Assets *and* datagen output, mixed in one tree. `.gitignore` ignores `data/*` with targeted un-ignores. | ✅ (assets) | | ✅ (datagen) | partly | `resolve_data_path` |
| `data/robots/h2_inspire/`, `data/assets/mc70/` | Vendored models, explicitly un-ignored in `.gitignore`. | ✅ | | | ✅ | `H2Inspire`, `MC70Asset` |
| `data/datagen*/`, `data/output/` | LeRobot datasets and diagnostic frames. | | | ✅ | ❌ | inspection |
| `docs/source/user-guides/` | 6 hand-written guides (mujoco_genesis, h2_inspire, mc70, h2_open_cnc_door, h2_wholebody_open_cnc_door, index). | | ✅ | | ✅ | humans |
| `docs/architecture/` | **This audit.** New in this phase. | | ✅ | partly | ✅ | humans |
| `examples/`, `assets/`, `third_party/` | Upstream leftovers; `third_party/` is a submodule area (`.gitmodules`). | UNKNOWN | | | ✅ | UNKNOWN |
| `pyproject.toml` | Package metadata, deps, 10 console scripts. | ✅ | | | ✅ | pip/uv |
| `uv.lock`, `.python-version`, `flake.nix`, `robo.nix`, `nix/` | Environment pinning (uv + Nix). | | ✅ | partly | ✅ | uv, nix |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Containerization. | | ✅ | | ✅ | docker |
| `Makefile`, `make.bat`, `visualize.sh`, `video_gen.sh` | Convenience wrappers. | | ✅ | | ✅ | humans |
| `.pre-commit-config.yaml`, `pyrightconfig.json`, `.vscode/` | Lint/type/editor config. | | ✅ | | ✅ | dev tooling |
| `.venv/`, `__pycache__/`, `.pytest_cache/`, `__nyx_cache__/` | Local state. `__nyx_cache__` is Nyx's shader/BVH cache. | | | ✅ | ❌ | runtime |

**Note on the tree shape:** there is no `configs/` directory. Configuration lives in
`pyproject.toml`, in per-asset YAML under `data/robots/*/curobo/`, and — predominantly — as
Python class attributes on tasks and robots (see [13 in doc 01](01_entrypoints_and_registries.md#9-configuration-sources-and-precedence)).

---

## 2. `src/simple` package map

306 Python source files, of which 302 map to conventional importable module paths, and ~76 kLOC.
The table's **28 “packages” are graph buckets** (`simple` plus 27 immediate children, including the
leaf modules `args`, `constants`, `download`, and `utils`); they are not the same set as Python
package directories. There are also 28 valid package directories by coincidence (17 regular and 11
namespace-package directories, counting namespace ancestor `teleop`). The graph buckets omit four
nested packages and replace them with those four leaf modules. Four files under the dot-named backup directories `datagen/agents.bak/` and
`datagen/scripted.bak/` account for the difference between file and conventional-module counts.
Sizes measured, largest first:

| Package | Modules | LOC | Owns |
| --- | ---: | ---: | --- |
| `simple.tasks` | 91 | 39 797 | Task definitions + `TaskRegistry` |
| `simple.robots` | 25 | 6 122 | Embodiments + `RobotRegistry` + policies |
| `simple.cli` | 15 | 5 210 | Typer entrypoints |
| `simple.baselines` | 36 | 5 017 | Policy-serving clients (Pi05, Cosmos3, DreamZero, PsiX) |
| `simple.engines` | 5 | 3 594 | Simulator backends (MuJoCo / Isaac / Genesis) |
| `simple.agents` | 22 | 3 483 | Action producers |
| `simple.envs` | 14 | 2 644 | Gym envs + registration + LeRobot recorder |
| `simple.dr` | 16 | 1 769 | Domain randomization |
| `simple.core` | 15 | 1 376 | Base abstractions |
| `simple.mp` | 3 | 1 186 | cuRobo motion planning |
| `simple.assets` | 8 | 1 005 | Asset managers |
| `simple.planning` | 4 | 922 | **CasADi trajectory optimization (new in fork)** |
| `simple.evals` | 6 | 904 | Policy evaluation |
| `simple.datagen` | 7 | 693 | Subtask specs |
| `simple.grasps` | 2 | 547 | Grasp sources (BODex, GraspNet) |
| `simple.teleop` | 4 | 542 | Pico VR bridge |
| smaller | | | `action_primitives`, `scenes`, `sensors`, `objects`, `observation`, `datasets`, `constants`, `args`, `download`, `benchmarks`, `utils` |

### 2.1 `simple.core` — the abstraction layer

The most-imported package. Nothing here knows about a specific robot or task.

- **`core/task.py` → `Task`** (ABC). Owns `metadata` (a **class-level dict**), `dr`, abstract
  `layout`, `instruction`, `action_space`; concrete `reset()` that drives the DR randomizers,
  `observation_space` built from `sensor_cfgs`, `save_config()`. In-degree 105.
- **`core/robot.py` → `Robot`, `CameraMount`.** `CameraMount(parent_link, position, quaternion)`
  is how an embodiment declares where a camera is bolted; `Robot.camera_mount(cam_name, mount)`
  resolves by camera name → `mount:side` → `mount`. In-degree 105.
- **`core/actor.py` → `Entity`, `Actor`, `ObjectActor`, `ArticulatedObjectActor`, `RobotActor`,
  `CameraEntity`, `Light`, `VisualFrame`, `VisualGrasp`.** An *Actor* is a placed thing with a
  `pose`; it wraps an *Asset*. In-degree 98.
- **`core/layout.py` → `Layout`.** The scene graph: `actors` (dict), `cameras`, `lights`, `scene`.
  `add_robot`, `add_object`, `add_articulated_object`, `add_primitive`, `add_camera`. This is the
  single structure both simulators consume.
- **`core/registry.py` → `RegistryMixin`.** Generic `_registry` (uid→class) + `_instances`
  (uid→**singleton**). Backs `TaskRegistry` and `RobotRegistry`.
- **`core/asset.py` → `Asset`, `ArticulatedAsset`**; `core/object.py` → `Object`,
  `ArticulatedObject`, `SemanticAnnotated`, `SpatialAnnotated`; `core/simulator.py` → `Simulator`
  ABC; `core/action.py` → `ActionCmd`; `core/types.py` → `Pose`, `Vec3`, `GraspPose`;
  `core/controller.py`, `core/sensor.py`, `core/scene.py`, `core/randomizer.py`.

### 2.2 `simple.engines` — simulator backends

- **`engines/mujoco.py` → `MujocoSimulator`** (~1.5 kLOC). The physics authority in every mode.
  Builds the scene by `MjSpec.attach`-ing robot, articulated-object and primitive MJCFs onto a
  world; owns `mjModel`/`mjData`, the per-camera `mujoco.Renderer`s, `articulated_object_joints`,
  `mj_objects`. Also owns camera construction (`_resolve_camera_mount`, `_add_mujoco_camera`) —
  cameras become MJCF `<camera>` elements parented to the mount body, so MuJoCo FK is the single
  source of camera pose.
- **`engines/genesis.py` → `GenesisSimulator`** (~1.6 kLOC, **new in fork**). Rendering-only
  backend. `RENDERERS = ("raster", "raytracer", "batch", "nyx")`. Owns the visual twin, the
  `MujocoRenderState` scratch `MjData`, `EntityAnchor`, `JointQPosMap`, `snapshot_from_mujoco`,
  `assert_no_physics_advanced`.
- **`engines/isaacsim.py` → `IsaacSimSimulator`.** The original visual backend.
- **`engines/__init__.py`** eagerly imports MuJoCo, guards Isaac in `try/except ModuleNotFoundError`,
  and exposes Genesis through a module-level `__getattr__` so importing `simple.engines` does not
  start Genesis.

### 2.3 `simple.envs` — Gym layer

- **`envs/__init__.py`** — `SIM_MODE` enum **and 92 `register(...)` calls at import time**.
- **`envs/base_dual_env.py` → `BaseDualSim`.** Pairs MuJoCo physics with an optional visual
  backend; `visual_sim` property returns Isaac-or-Genesis. Where `sim_mode` is interpreted.
- **`envs/loco_manipulation.py` → `LocoManipulationEnv`** — 65 of the 92 IDs.
- **`envs/sonic_loco_manip.py` → `SonicLocoManipEnv`** — 19 IDs (teleop/WBC).
- **`envs/tabletop_grasp.py` → `TabletopGraspEnv`** — 7 IDs.
- **`envs/h2_manipulation.py` → `H2ManipulationEnv`** — 1 ID (**new in fork**). Adds the substep
  loop and the task-owned controller hook.
- **`envs/lerobot.py` → `LerobotRecorder`.** A `gym.Wrapper` that builds LeRobot features from
  `task.observation_space` and `task.action_space` and writes episodes.
- `envs/video_writer.py`, `envs/wrappers/`.

### 2.4 `simple.planning` — CasADi (entirely new in fork)

- **`planning/casadi_kinematics.py`** — symbolic FK for the H2 right chain from the vendored
  cuRobo URDF; `OPENING_CHAIN` (10 joints, load-bearing order), `build_h2_opening_kinematics`,
  `_KINEMATICS_CACHE`.
- **`planning/casadi_collision.py`** — sphere self-collision constraints; `_SPHERE_CACHE`.
- **`planning/h2_door_opening.py`** — the opening NLP: `plan_opening`,
  `_solve_cartesian_line`, and `OpeningPlan`.

This package is **H2-specific despite its generic name**; `simple.mp` is the generic (cuRobo) planner.

### 2.5 Other packages, one line each

`simple.agents` — 22 action producers, from `BaseAgent` through `MotionPlannerAgent`, teleop,
replay, policy clients. `simple.mp` — `CuRoboPlanner`, the free-space motion planner.
`simple.assets` — `AssetManager` + 6 managers. `simple.dr` — `DRManager` + randomizers.
`simple.scenes` — HSSD scene manager. `simple.sensors` — `CameraCfg`, `StereoCameraCfg`.
`simple.datagen` — subtask specs consumed by MP agents. `simple.evals` — policy evaluation and TUI.
`simple.baselines` — HTTP/gRPC clients for external policy servers. `simple.grasps` — BODex and
GraspNet grasp sources. `simple.teleop` — Pico VR TCP bridge. `simple.utils` — `resolve_data_path`,
`load_yaml`, download helpers. `simple.action_primitives` — `move_up/down/left/right` command
builders. `simple.objects`, `simple.observation`, `simple.datasets`, `simple.constants`,
`simple.args`, `simple.download`, `simple.benchmarks` — small leaf modules.

Per-module detail for **all 306 modules** (path, LOC, classes, functions, internal and external
imports, lazy imports, top-level calls) is in
[`generated/module_inventory.json`](generated/module_inventory.json). Writing 306 prose paragraphs
here would obscure rather than reveal the architecture; the significant modules are covered above
and in doc 01.

---

## 3. Data and asset organization

```
data/
├── robots/            model assets keyed by robot uid
│   ├── h2_inspire/    ← vendored, tracked (42 MB): MJCF, cuRobo URDF, 92 meshes, curobo/*.yml
│   ├── g1/            ← untracked, downloaded
│   └── franka_fr3/
├── assets/
│   └── mc70/          ← vendored, tracked (159 MB): mc70.xml, 276 meshes, SOURCE.md
├── scenes/            HSSD scenes
├── output/            diagnostic frames from checker scripts
└── datagen*/          LeRobot datasets (16 directories, all untracked)
```

`.gitignore` ignores `data/*` then re-admits exactly two subtrees:

```
!data/robots/   data/robots/*   !data/robots/h2_inspire/
!data/assets/   data/assets/*   !data/assets/mc70/
```

Everything else under `data/` is downloaded or generated. `simple.utils.resolve_data_path`
resolves relative paths against this tree and can auto-download.

---

## 4. Scripts organization

| Group | Files |
| --- | --- |
| **Sync/diagnostic checkers** (new in fork) | `genesis_sync_check.py`, `h2_genesis_check.py`, `mc70_genesis_check.py`, `h2_door_check.py`, `render_sync_check.py`, `nyx_poc.py` |
| Dataset tools | `check_lerobot_dataset.py`, `dataset_converter.py`, `compare` helpers, `postprocess_psi0*.py` |
| Asset conversion | `export_obj_usd.py`, `export_urdf_to_usd.py`, `process_articulated_mjcf.py`, `change_urdf_and_mesh_dir.py` |
| Install/setup | `install_curobo.py`, `download.py` |
| Ad-hoc/legacy | `test_env.py`, `test_task.py`, `test_regression.py`, `test _teleport.py` (note the space in the name), `collect_data.py`, `visualization.py`, `keyboard_ctrl.py`, `system_identification.py`, `list_env.py`, `run_eval.py`, `test_objaverse.py`, `test_streaming.py` |

The five top-level `scripts/test_*.py` files are ad-hoc scripts rather than the intended suite, but
the repository has no pytest `testpaths` setting: default pytest discovery still treats them as
test-module candidates and imports them during collection. The intended suite is the six
`scripts/tests/test_*.py` modules (11 discoverable filename candidates in total).

---

## 5. Tests organization

6 pytest modules, all under `scripts/tests/`, all added in this fork (the seventh file in the
directory, `replay_policy_server.py`, is a helper, not a test):

| Module | Kind | Primarily exercises |
| --- | --- | --- |
| `test_genesis_sync.py` | integration / simulator sync | `engines/genesis.py`, `engines/mujoco.py`, G1 tasks |
| `test_h2_inspire.py` | unit / metadata | `robots/h2_inspire.py`, the vendored MJCF, cuRobo config |
| `test_mc70.py` | unit / metadata | `assets/mc70.py`, the vendored MJCF, handle site |
| `test_h2_open_cnc_door.py` | integration | `tasks/h2_open_cnc_door.py`, `planning/*` |
| `test_h2_door_env.py` | integration / end-to-end | `envs/h2_manipulation.py`, Gym contract, LeRobot schema |
| `test_h2_head_camera.py` | unit + integration | camera mount, `core/robot.py:CameraMount`, two-camera schema |
| `replay_policy_server.py` | helper, not a test | — |

Plus 5 shell smoke checks (`check_datagen.sh`, `check_eval.sh`, `check_env_clean.sh`,
`check_curobo_build.sh`, `check_xrobotoolkit_build.sh`). There are 19 `.sh` files under `scripts/`
in total; the count of five is specifically the `scripts/tests/check_*.sh` checks.

---

## 6. Original SIMPLE vs local fork

Determined from local git history only. The first commit `a73ea6e` ("pre-release SIMPLE for Psi-0")
is the inherited baseline: **284 files under `src/simple`**. The reviewed working tree has **312**
non-cache files, so **29 files are new, 134 modified, and 1 deleted** relative to that baseline
(164 changed paths total; +12 610 / −1 126 lines at review time). The 306 figure elsewhere counts
only `.py` files.

| Component | Classification | Evidence |
| --- | --- | --- |
| `core/`, existing envs/engines, `mp/curobo.py`, `agents/`, `dr/`, existing assets/robots, and the G1 task catalogue | **inherited origin, many locally modified** | present in `a73ea6e`; presence proves origin, not unchanged ownership. Current diffs modify `core/actor.py`, `core/robot.py`, seven DR modules, MuJoCo/Isaac engines, all existing env families, several robots, and many G1 tasks. |
| `engines/mujoco.py`, `envs/lerobot.py`, `cli/datagen.py`, `envs/base_dual_env.py`, `robots/g1*.py` | **substantially modified** | in `a73ea6e`, large diffs since |
| `engines/genesis.py`, `envs/h2_manipulation.py`, `robots/h2_inspire.py`, `assets/mc70.py`, `tasks/h2_open_cnc_door.py`, `planning/*` (4 files), `cli/dr.py`, `envs/wrappers/stand_stabilization.py` | **new in fork** | absent from `a73ea6e` |
| `baselines/{cosmos3,dreamzero,psix}*.py`, `cli/_decoupled_wbc_recording.py`, 10 `g1_wholebody_*_teleop.py` tasks | **new in fork** (not H2-related) | absent from `a73ea6e` |
| `third_party/`, `examples/`, `assets/` | **uncertain** | submodules / not analyzed |

---

## 7. Glossary — defined from the code, not assumed

These are **not** interchangeable. Each definition cites where the concept is defined.

| Noun | Defined in | What it actually is |
| --- | --- | --- |
| **Task** | `core/task.py:Task` | Declares *what* the scene is and what success means: `layout`, `metadata`, `action_space`, `instruction`, `check_success`. Holds a current `task.robot` reference: G1 obtains a registry-cached robot, while H2 constructs and replaces a direct robot on each reset. Registered in `TaskRegistry` by uid. **Not** a Gym env. |
| **Env** | `envs/base_dual_env.py:BaseDualSim` (a `gym.Env`) | Owns the *simulators* and the Gym `reset`/`step` contract. Gets its Task from `TaskRegistry.make`. Does **not** own the robot — it reads `self.task.robot`. |
| **Agent** | `agents/base_agent.py:BaseAgent` | Produces an action given an observation. `synthesize()` plans; `get_action()` emits. Lives *outside* the env — datagen creates it and calls `env.step(agent.get_action(...))`. |
| **Controller** | `core/controller.py:Controller`, and `robots/controllers/qpos.py:PDJointPosController` | Maps a commanded target to actuator values. Robot controllers live on the robot. `H2DoorOpeningController` is different: the task factory creates it at reset, the env stores/drives it, and it is bound to that env's freshly compiled MuJoCo model/data; it is not a `Controller` subclass. |
| **Planner** | `mp/curobo.py:CuRoboPlanner`, `planning/h2_door_opening.py:plan_opening` | Produces a trajectory offline. cuRobo = free-space motion planning; CasADi = constrained Cartesian-line optimization. |
| **Robot** | `core/robot.py:Robot` | An embodiment: model paths, joint groups, camera mounts, controller, cuRobo config. Registered in `RobotRegistry`. |
| **Asset** | `core/asset.py:Asset` / `ArticulatedAsset` | A loadable model that is *not* the robot. Produced by an `AssetManager`. |
| **Layout** | `core/layout.py:Layout` | The scene graph of `Actor`s, cameras and lights. Owned by the Task. |
| **Actor** | `core/actor.py:Actor` | An Asset *placed* at a `Pose` in a Layout. |
| **Simulator** | `core/simulator.py:Simulator` | ABC with `update_layout / set_states / get_states / step / render`. MuJoCo, Isaac and Genesis implement it. |
| **Renderer** | `GenesisSimulator.RENDERERS` | A *mode of a simulator*, not a class: `"raster"`, `"raytracer"`, `"batch"`, `"nyx"`. Selected by the `renderer` ctor arg. |
| **Recorder** | `envs/lerobot.py:LerobotRecorder` | A `gym.Wrapper` that persists episodes to LeRobot format. Outermost layer. |
