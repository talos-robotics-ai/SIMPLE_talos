# 02 — Dependency Graphs

Phase 1 audit, read-only. Graphs were produced by static AST analysis of all 306 modules under
`src/` — **no module was imported**. Artifacts: [`generated/module_import_graph.json`](generated/module_import_graph.json),
[`generated/package_import_graph.json`](generated/package_import_graph.json),
[`generated/package_import_graph.dot`](generated/package_import_graph.dot),
[`generated/module_inventory.json`](generated/module_inventory.json).

**Totals under the artifact's static semantics:** 306 `.py` nodes · **2 106** unique internal
import edges · 28 top-level graph buckets · 81 distinct cross-bucket edge kinds · 45 third-party
roots. Four nodes come from dot-named `.bak` directories and are file-analysis nodes, not
conventional importable module paths. Every recorded edge endpoint is in the node set; two imports
to missing legacy modules are deliberately left as dangling source facts rather than collapsed to
the nearest package.

---

## 1. Package-level import graph

Edges labelled with the number of underlying module-level imports. Leaf/utility packages omitted
for readability; the complete edge list is in the JSON.

```mermaid
graph TD
  cli[simple.cli]
  envs[simple.envs]
  tasks[simple.tasks]
  agents[simple.agents]
  engines[simple.engines]
  robots[simple.robots]
  assets[simple.assets]
  core[simple.core]
  dr[simple.dr]
  planning[simple.planning]
  mp[simple.mp]
  datagen[simple.datagen]
  sensors[simple.sensors]
  scenes[simple.scenes]
  evals[simple.evals]

  cli --> envs
  cli --> agents
  cli --> mp
  cli --> tasks
  cli --> evals
  envs --> engines
  envs --> tasks
  envs --> core
  envs --> agents
  tasks --> core
  tasks --> robots
  tasks --> assets
  tasks --> dr
  tasks --> sensors
  tasks --> datagen
  tasks --> scenes
  tasks --> planning
  agents --> core
  agents --> mp
  agents --> datagen
  engines --> core
  engines --> robots
  engines --> assets
  robots --> core
  robots --> mp
  assets --> core
  assets --> scenes
  dr --> core
  dr --> assets
  planning --> robots
  mp --> core
  evals --> envs
```

**Layer diagram, corrected against the code** (the speculative version in the brief was close but
wrong in two places — `engines` reads `robots`/`assets` directly, and `evals` sits beside the CLI
rather than below the env):

```
console scripts / python -m / scripts/*.py
        ↓
   simple.cli ──────────────► simple.evals
        ↓ gym.make
   simple.envs  (Gym registration, LerobotRecorder)
        ↓                       ↘
   simple.tasks              simple.agents ──► simple.mp (cuRobo)
        ↓         ↘                ↓
   simple.robots   simple.assets   simple.datagen
   simple.planning simple.dr  simple.scenes  simple.sensors
        ↓
   simple.core   (Task/Robot/Actor/Layout/Registry/Simulator ABCs)
        ↑
   simple.engines (MuJoCo | Isaac | Genesis)  ── reads core, robots, assets
        ↓
   MuJoCo · Isaac Sim · Genesis/Nyx
```

`simple.engines` is *not* a bottom layer that only receives calls: it imports `simple.robots` and
`simple.assets` to read camera mounts and asset paths, so it sits beside the task layer in import
terms while sitting below it in runtime terms. Import direction and call direction disagree here.

---

## 2. Strongly connected components — proven, not assumed

Tarjan over the 2 106-edge **all-AST-import** module graph: **296 components, 2 non-trivial,
0 self-loops.** This graph includes function-local/lazy imports, `TYPE_CHECKING` imports, optional
guarded imports, and star imports resolved to their base module. It does not resolve computed
`importlib.import_module(...)` targets.

**SCC 1 (10 modules)** — the env/engine/eval knot:

```
simple, simple.engines, simple.engines.isaacsim, simple.envs,
simple.envs.base_dual_env, simple.envs.h2_manipulation,
simple.envs.loco_manipulation, simple.envs.tabletop_grasp,
simple.evals, simple.evals.env_runner
```

This is a genuine **static coupling cycle**: `simple/envs/__init__.py` imports the env classes, each env class imports
`simple.envs.base_dual_env`, `base_dual_env` imports `simple.engines`, `simple.engines.isaacsim`
imports back into `simple.evals`/`simple`, and `simple/__init__.py`'s lazy `__getattr__` closes it
through `simple.evals`. It is not an unconditional import-time cycle because several edges are **deferred**:
`simple/__init__.py` imports inside `__getattr__`, `simple/engines/__init__.py` exposes Genesis
through a module-level `__getattr__`, and `base_dual_env` imports `GenesisSimulator` inside
`__init__`. Filtering function-local and `TYPE_CHECKING` imports produces 1 941 unique eager edges
and **no non-trivial eager SCC**. The SCCs below must therefore not be described as modules that
necessarily execute cyclically at import time.

**SCC 2 (2 modules)** — `simple.cli.eval` ↔ `simple.evals.api`.

**Package-level SCCs: 2**

- `{simple.assets, simple.core, simple.dr, simple.robots, simple.scenes, simple.sensors}` — the
  abstraction layer is mutually recursive at package granularity.
- `{simple, simple.agents, simple.cli, simple.engines, simple.envs, simple.evals}` — the runtime layer.

---

## 3. Fan-in / fan-out

**Highest in-degree** (most depended upon — these are the true architectural interfaces):

| Module | In-degree |
| --- | ---: |
| `simple.robots.protocols` | 127 |
| `simple.core.robot` | 106 |
| `simple.core.task` | 105 |
| `simple.core.actor` | 99 |
| `simple.core.object` | 97 |
| `simple.core.randomizer` | 96 |
| `simple.robots.registry` | 95 |
| `simple.tasks.registry` | 93 |
| `simple.core.layout` | 93 |
| `simple.dr.types` | 92 |
| `simple.assets` | 91 |

`simple.robots.protocols` is a real interface (`envs/lerobot.py` uses it to choose recorded action
layout), but its raw 127 in-degree is also inflated by near-identical imports repeated throughout
the task catalogue. The same catalogue duplication inflates `core.task`/`core.robot`; these numbers
measure source coupling, not runtime traffic. `simple.tasks`' 88 out-degree is specifically
`__init__.py` aggregation. `TYPE_CHECKING` and lazy edges are included in all values above.

**Highest out-degree:** `simple.tasks` (88 — it imports every task module) then a long flat tail of
individual G1 task modules at 16 each. The task package is a hub, not a tree.

---

## 4. Architectural / runtime dependency graph

Import edges are not ownership. This graph uses runtime verbs and was derived by reading
`cli/datagen.py`, `envs/base_dual_env.py`, `envs/h2_manipulation.py`, `core/registry.py` and
`tasks/h2_open_cnc_door.py`.

```mermaid
graph TD
  CLI["datagen CLI<br/>cli/datagen.py:main"]
  GYM["gymnasium registry"]
  ENV["Env (BaseDualSim subclass)"]
  REC["LerobotRecorder"]
  TR["TaskRegistry"]
  TASK["Task"]
  RR["RobotRegistry"]
  ROBOT["Robot"]
  AM["AssetManager"]
  ASSET["Asset"]
  LAYOUT["Layout"]
  MJ["MujocoSimulator"]
  VIS["Visual sim (Isaac | Genesis)"]
  AGENT["Agent"]
  CTRL["task controller (H2 only)"]
  PLAN["planner (cuRobo | CasADi)"]

  CLI -->|"reads registry, creates"| GYM
  GYM -->|"instantiates"| ENV
  CLI -->|"wraps"| REC
  REC -->|"wraps"| ENV
  CLI -->|"creates from task.agent_cls or default"| AGENT
  AGENT -->|"reads state from"| ENV
  CLI -->|"calls env.step(agent.get_action())"| ENV

  ENV -->|"obtains via TaskRegistry.make"| TR
  TR -->|"caches singleton, returns"| TASK
  ENV -->|"owns"| MJ
  ENV -->|"owns"| VIS
  ENV -->|"writes dr.level to"| TASK
  ENV -->|"creates per reset via task.make_controller"| CTRL
  ENV -->|"calls substep() per physics step"| CTRL

  TASK -->|"owns"| LAYOUT
  TASK -->|"owns"| ROBOT
  TASK -->|"creates via RobotRegistry.make (G1) or directly (H2)"| RR
  RR -->|"caches singleton"| ROBOT
  TASK -->|"creates via AssetManager.create"| AM
  AM -->|"returns"| ASSET
  ASSET -->|"placed as Actor in"| LAYOUT

  MJ -->|"reads"| LAYOUT
  MJ -->|"reads camera_mounts from"| ROBOT
  MJ -->|"owns mjModel/mjData"| MJ
  VIS -->|"reads"| LAYOUT
  VIS -->|"synchronized from"| MJ
  CTRL -->|"calls"| PLAN
  CTRL -->|"writes ctrl/qfrc_applied to"| MJ
  REC -->|"reads observation_space/action_space from"| TASK
```

Three ownership facts that the import graph hides:

1. **The Env owns the simulators; the Task owns the robot and the layout.** `BaseDualSim` never
   constructs a `Robot` — it reads `self.task.robot`.
2. **The Agent is outside the env.** The CLI creates it and drives the loop; the env never calls it.
3. **The controller is created by the Task but owned and driven by the Env** (`env.controller`,
   invoked in the substep loop). It is the only H2-specific object the generic env holds.

---

## 5. Third-party dependencies by responsibility

Declared in `pyproject.toml`; usage counted by AST over `src/simple`.

| Responsibility | Package | Declared | Importers | Optional | Backend-specific |
| --- | --- | --- | ---: | --- | --- |
| Physics | `mujoco==3.3.6` | ✅ | 15 | no | — |
| Physics/model | `dm-control==1.0.21` | ✅ | 0 | no | **declared, unused in `src/`** |
| Visual backend | `genesis-world>=1.3.3,<2` | ✅ (extra `genesis`) | 1 | ✅ | `mujoco_genesis` |
| Path tracer | `gs-nyx`, `gs-nyx-plugin` | ❌ **undeclared** | 1 | ✅ | `--genesis-renderer=nyx` |
| Visual backend | `isaacsim[all,extscache]==4.5.0` | ✅ | 3 (+`omni`, `carb`, `pxr`) | no | `mujoco_isaac` |
| Motion planning | `curobo` | ❌ **undeclared** (commented `#"nvidia-curobo"`) | 16 | no | — |
| Trajectory opt | `casadi>=3.7,<3.8` | ✅ | 3 | no | H2 only |
| Gym API | `gymnasium>0.29.1` | ✅ | 114 | no | — |
| Dataset | `lerobot` | ✅ (extra `lerobot`) | 5 | ✅ | — |
| DL | `torch==2.7.0`, `torchvision==0.22.0` | ✅ | 28 / 0 | no | torchvision unused in `src/` |
| Math | `numpy==1.26.4`, `transforms3d>=0.4.2`, `scipy` | numpy/t3d ✅, scipy ❌ | 200 / 88 / 4 | no | — |
| Collision | `python-fcl>=0.7.0.8`, `trimesh>=4.7.1` | ✅ | 0 / 1 | no | fcl unused in `src/` |
| CLI | `typer-slim>=0.17.3`, `tyro`, `rich>=13.9.4` | typer/rich ✅, tyro ❌ | 14 / 7 / 4 | no | — |
| Imaging/video | `PIL`, `cv2`, `av`, `pyarrow` | ❌ all undeclared | 28 / 10 / 1 / 1 | no | — |
| Config | `python-dotenv>=0.9.9`, `yaml` | dotenv ✅, yaml ❌ | 1 / 3 | no | — |
| RLDS export | `rlds`, `tensorflow`, `envlogger`, `dm-env` | ✅ (extra `rlds`) | 0 / 2 / 2 / 2 | ✅ | `cli/control.py` |
| Policy serving | `openpi-client`, `requests`, `zmq` | openpi ✅ | 2 / 7 / 2 | partly | baselines |
| Robot SDK | `unitree_sdk2py`, `gear_sonic`, `decoupled_wbc`, `xrobotoolkit_sdk` | mostly ❌ | 2 / 11 / 7 / 0 | ✅ | sonic/teleop |
| Testing | `pytest` | ✅ | 0 in `src/` | ✅ | used by `scripts/tests` |
| Docs | `sphinx`, `furo`, `myst-parser`, … | ✅ | 0 | ✅ | — |
| Lint | `black`, `isort`, `ruff`, `pre-commit` | ✅ | 0 | ✅ | — |

**Imported but not obviously declared (23 roots):** `curobo`, `PIL`, `typing_extensions`, `tqdm`,
`cv2`, `tyro`, `requests`, `scipy`, `yaml`, `matplotlib`, `pandas`, `zmq`, `av`, `pyarrow`,
`platformdirs`, `glfw`, `OpenGL`, `gs_nyx`, `gs_nyx_plugin`, `tensorflow_datasets`, `omni`, `carb`,
`pxr`. Most arrive transitively (`omni`/`carb`/`pxr` via `isaacsim`; `PIL`/`cv2` via torch/lerobot),
but **cuRobo is required by the normal task-catalogue/datagen import path despite being undeclared**;
it is installed from the vendored tree by both `scripts/install_curobo.py` and
`scripts/install_curobo.sh`, and its pyproject source/group lines are commented out. `gs-nyx` is an
undeclared optional renderer plugin, not a requirement for raster Genesis. Both installation paths
are documented (README/tutorial for cuRobo; Genesis user guide for Nyx), so “undocumented” would be
incorrect.

**Declared but unimported in `src/simple`:** `dm-control`, `python-fcl`, `torchvision`, `rlds`,
`warp-lang`, `xrobotoolkit_sdk`, plus the docs/lint groups (expected).

---

## 6. Import-time side effects

Full table in [01 §8](01_entrypoints_and_registries.md#8-import-time-side-effects). Summary of the
modules whose *import alone* changes global state:

| Module | Effect | Cost |
| --- | --- | --- |
| `simple.envs` | 92 Gym `register()` | cheap, but pulls in `simple.tasks` |
| `simple.tasks` | imports its catalogue → 91 live task registrations | the dominant import cost |
| `simple.robots` | 8 live robot registrations; guarded Sonic is absent | pulls torch/curobo |
| `simple.assets` | 6 `AssetManager.register` | cheap |
| `simple.scenes.hssd` | `load_dotenv()` — **disk read** | cheap |
| `simple.args` | builds an argparse parser | cheap |
| `simple.cli.eval*` | sets `OMNI_KIT_ACCEPT_EULA` | env mutation |
| `simple.cli.render` | `tf.config.set_visible_devices([], "GPU")` | **disables TF GPU process-wide** |
| `simple.cli.plan` | `setup_curobo_logger("error")` | global logging |
| `simple.engines.isaacsim` | imports `isaacsim`/`omni`/`carb`/`pxr` | heavy; guarded at the `engines/__init__` level only |

Deliberate deferrals that keep this manageable: `simple/engines/__init__.py:__getattr__` for
Genesis, `simple/__init__.py:__getattr__` for evals, `try/except ModuleNotFoundError` for
`IsaacSimSimulator` and `G1Sonic`, and function-level `import mujoco` / `import torch` in hot modules.
`import simple.envs` did **not** initialize a CUDA context in the review probe; importing Torch or a
native extension is not itself proof of CUDA initialization. Genesis calls `gs.init` only when a
`GenesisSimulator` is constructed, while Isaac's `SimulationApp` is created by `_init_isaac`.

---

## 7. Mutable global and class-level state

| State | Owner | Lifetime | Mutated by | Why it exists |
| --- | --- | --- | --- | --- |
| `RegistryMixin._registry` / `._instances` | `core/registry.py` | process | `register` (import time), `make` (first use) | uid→class lookup and singleton reuse. **Verified at runtime: `TaskRegistry._registry is RobotRegistry._registry is RegistryMixin._registry` — one shared dict holding both tasks and robots (99 entries after importing both packages). Neither subclass shadows the `ClassVar`. No key collisions occur today because the uid namespaces happen to be disjoint.** |
| `AssetManager._registry` / `._instances` | `assets/asset_manager.py` | process | `register`, `get` | same pattern, separate class |
| `SceneManager._registry` / `._instances` | `scenes/scene_manager.py` | process | `register`, `get` | same pattern |
| `ActorReigstry._registry` *(sic)* | `core/actor.py` | process | `register` | actor factory; instance caching is commented out |
| concrete `Task.metadata` | `core/task.py` and subclasses | process/class | `Task.__init__` via `self.metadata.update(...)` | mutable class dict; every current concrete task shadows the base dict, so leakage is within that task class rather than across all task types |
| `_IK_SOLVER` | `tasks/h2_open_cnc_door.py` | process | `H2DoorOpeningController._ik_solver` | avoids ~20 s cuRobo `IKSolver` construction per episode; carries solver state across episodes |
| `_KINEMATICS_CACHE` | `planning/casadi_kinematics.py` | process | `build_h2_opening_kinematics` | symbolic FK is a pure function of the URDF |
| `_SPHERE_CACHE` | `planning/casadi_collision.py` | process | `load_collision_spheres` | immutable YAML, read once |
| `_ISAAC_LOADED`, `_SIMULATION_APP` | `envs/base_dual_env.py` | process | `_init_isaac` | Isaac's `SimulationApp` is process-wide; `close()` does not reset either global. Once true, closing a non-Isaac env asserts `self.isaac is not None`, and recreating after app close can reuse stale global lifecycle state. |
| Genesis scene | `GenesisSimulator.scene` | env lifetime | `_build_scene`; `reset()` deliberately keeps it | rebuild costs 30–40 s; guarded by `_structural_signature` |
| `MujocoSimulator.renderers` | per env | env lifetime | `_setup_scene`, `close` | EGL contexts |
| global RNG | numpy / random / torch | process | `H2OpenCNCDoorTask.seed_everything` | seeding |
| `simple.utils` download cache | `utils.py` | disk | `resolve_data_path(auto_download=True)` | asset fetch |

---

## 8. Legacy / parallel / diagnostic paths

Conservative labels.

| Path | Label | Basis |
| --- | --- | --- |
| `envs/loco_manipulation.py`, `envs/tabletop_grasp.py`, `envs/sonic_loco_manip.py` | **CONFIRMED USED** | 91 of 92 Gym ids |
| `engines/mujoco.py` | **CONFIRMED USED** | every sim mode |
| `engines/genesis.py` | **CONFIRMED USED** | `mujoco_genesis`, all recent datagen |
| `engines/isaacsim.py` | **PARALLEL BACKEND** | default `sim_mode` is still `mujoco_isaac`; not exercised by any pytest module |
| `mp/curobo.py` + `agents/mp.py` | **CONFIRMED USED** | default datagen agent for 91 ids |
| `planning/*` | **CONFIRMED USED** | H2 task only |
| `scripts/*_check.py`, `nyx_poc.py` | **DIAGNOSTIC** | bypass Gym; not imported by `src/` |
| `scripts/test_*.py` (top level) | **POSSIBLY LEGACY** | named like tests but not collected; `test _teleport.py` has a space in its filename |
| `simple/baselines/*` (36 modules) | **UNKNOWN** | policy-server clients; no test or CLI in this repo exercises them |
| `simple/teleop/`, `agents/pico_*`, `*_decoupled_wbc*` | **PARALLEL** (teleop/WBC) | 19 Gym ids + 4 console scripts, external SDKs |
| `simple/benchmarks/` (7 LOC), `simple/observation/` (49 LOC), `simple/objects/` (70 LOC) | **POSSIBLY LEGACY** | near-empty packages |
| `simple/args.py` | **POSSIBLY LEGACY** | builds an argparse parser at import; the CLIs use typer |
| `SIM_MODE` enum | **UNUSED** | dispatch is substring matching; enum never referenced in `base_dual_env` |
| `simple/datagen/agents.bak/`, `simple/datagen/scripted.bak/`, `*.bak.py` files | **LEGACY** | backup names retained in source; dot-named directories create four fictitious graph module names |
| `tasks/vega_tabletop_find_n_grasp_mp.py` | **UNREACHABLE** | decorated with `@TaskRegistry.register` but not imported by `tasks/__init__.py`; runtime registry holds 91 of 92 declared task uids |
| `simple.cli.control` console script | **BROKEN ENTRY** | `pyproject.toml` names `simple.cli.control:typer_main`; the module defines no such symbol |

---

## 9. Machine-readable artifacts

| File | Contents |
| --- | --- |
| `generated/module_import_graph.json` | 306 file nodes, 2 106 directed edges, both all-import SCCs, corrected sibling-relative resolution, top fan-in/fan-out |
| `generated/package_import_graph.json` | 28 top-level buckets, 81 weighted cross-bucket edges, 2 package SCCs |
| `generated/package_import_graph.dot` | Graphviz form of the above (`dot -Tsvg`) |
| `generated/module_inventory.json` | Per-module: path, LOC, classes, functions, internal/external/lazy imports, `__main__`, top-level calls |
| `generated/entrypoints.json` | Console scripts, `__main__` modules, standalone scripts, intended test modules, all 92 Gym registrations, and static registry declarations (not live runtime contents) |

The original temporary generator was not added to the repository. The independent review corrected
the JSON directly from a second AST pass; reproducibility of the original `/tmp` scripts is not a
repository guarantee.

---

## 12. OBSERVATIONS FOR LATER

Architectural concerns found during the Phase 1 read-only study. **Nothing here was changed.**
Each is stated with the evidence that supports it; severity is this audit's judgement, not a
mandate. Items marked INFERENCE are reasoned conclusions, not observed failures.

### 12.1 Correctness-affecting

| # | Observation | Evidence | Why it matters |
|---|---|---|---|
| O-1 | `TaskRegistry` and `RobotRegistry` share **one** `_registry` dict and **one** `_instances` dict. | `core/registry.py` declares `_registry`/`_instances` as `ClassVar`s; neither subclass reassigns them. Runtime: `TaskRegistry._registry is RobotRegistry._registry` → `True`; 99 entries after importing both packages. | Tasks and robots live in a single uid namespace. It works today only because the 91 task uids and 8 robot uids happen to be disjoint. A future task named `g1` would silently shadow the robot. |
| O-2 | `RegistryMixin.make` returns a **process-wide singleton**, not a fresh instance. | `core/registry.py`: `if uid not in cls._instances: cls._instances[uid] = cls._registry[uid](*args, **kwargs); return cls._instances[uid]`. Constructor args are ignored on every call after the first. | Two envs in one process share one task object. Already bit this fork: `dr_level` passed to the second `gym.make` never reached the task, worked around in `H2ManipulationEnv.__init__` by assigning `self.task.dr.level` after construction. |
| O-3 | `AssetManager.register` binds the decorated name to `None`. | `assets/asset_manager.py`: the inner `wrapper` records the subclass but has no `return subclass`. | Any module doing `@AssetManager.register(...)` followed by `class Foo` leaves `Foo is None` at module scope. Only unnoticed because call sites resolve assets through the manager rather than by name. |
| O-4 | `Task.metadata` is a **class-level dict that instances mutate**. | `core/task.py` defines the base dict; concrete tasks currently shadow it; `Task.__init__` writes in place through `self.metadata`. | Values leak between instances of the same concrete task class, not across every task type. The H2 stale-floor symptom is mitigated by immutable `MIN_EPISODE_STEPS`; the mutable-class-state architecture remains. |
| O-5 | Two independent, unrelated episode limits. | `gym.make(..., max_episode_steps=N)` installs a Gymnasium `TimeLimit` wrapper; `H2ManipulationEnv` separately owns `max_episode_steps`. | They can disagree silently; whichever fires first ends the episode. The prior generic CLI truncation is mitigated by default `0` (omit wrapper), but an explicit positive caller limit can still undercut H2's 2200-step internal floor. |

### 12.2 Reachability / packaging

| # | Observation | Evidence | Why it matters |
|---|---|---|---|
| O-6 | The `control` console script targets a symbol that does not exist. | `pyproject.toml`: `control = "simple.cli.control:typer_main"`. `cli/control.py` defines no `typer_main` (the other nine console-script modules all do). | The installed `control` command raises `AttributeError` at launch. `python -m simple.cli.control` still works, which is why it went unnoticed. |
| O-7 | One declared task is unreachable. | `tasks/vega_tabletop_find_n_grasp_mp.py` carries `@TaskRegistry.register("vega_tabletop_find_n_grasp_mp")`, but `tasks/__init__.py` does not import it. Runtime registry holds **91** of the **92** decorated uids; the difference is exactly this uid. `envs/__init__.py:51` registers a Gym id whose `kwargs={"task": "vega_tabletop_find_n_grasp_mp"}`. | That Gym id cannot be constructed — `TaskRegistry.make` would raise on the missing uid. |
| O-8 | `curobo` and `gs-nyx` are imported at runtime but not declared as dependencies. | `mp/` imports `curobo`; the Genesis Nyx branch imports the plugins. Neither root appears in active dependency metadata. | A clean base install fails on the normal cuRobo-bearing catalogue path; Nyx fails only when selected. Both have manual installation documentation, so the original “undocumented” qualifier was wrong. |
| O-9 | Backup-named Python sources remain under `simple/datagen`. | `agents.bak/`, `scripted.bak/`, and backup `.py` files are present; four `.py` files under dot-named directories do not have conventional import paths. | Dead weight that AST tooling and greps trip over; the original observation named only one of several backup paths. |

### 12.3 Design consistency

| # | Observation | Evidence | Why it matters |
|---|---|---|---|
| O-10 | Simulator and renderer are selected by **substring matching on free-form strings**, while a `SIM_MODE` enum exists and is unused. | `envs/base_dual_env.py`: `if "isaac" in sim_mode`, `if "genesis" in self.sim_mode`. | `"isaac_genesis"` constructs the Isaac side first and then fails the assertion before Genesis construction; both visual simulators do not coexist. Strings matching neither fall back to MuJoCo-only. |
| O-11 | H2 bypasses `RobotRegistry` for construction. | G1 tasks use `RobotRegistry.make`; H2 directly replaces `self.robot = H2Inspire()` each layout build. | H2 ignores `robot_cfg` and avoids the robot-instance cache, but the H2 class is still registered and visible to registry enumeration (8 live robots). |
| O-12 | `simple.planning` is H2-door-specific despite a generic name. | The package contains `casadi_kinematics.py`, `casadi_collision.py`, `h2_door_opening.py`; the first two are written against the H2 opening chain. | The name promises a general planning layer. A second robot needing CasADi planning would either fork the modules or generalize them under load. |
| O-13 | `simple.tasks` has the highest fan-out in the repo (88) because its `__init__` aggregates the task catalogue. | `fan_out_top` in `generated/module_import_graph.json`. | `import simple.tasks` directly pulls 88 internal modules, producing 91 live task uids (some modules declare multiple tasks) and omitting Vega-find. This intentional registration scheme makes import cost proportional to nearly the whole catalogue. |
| O-14 | A 10-module SCC spans `envs` / `engines` / `evals` in the all-AST graph. | Corrected graph still has SCC sizes 10 and 2. | This proves static coupling only. With function-local and `TYPE_CHECKING` edges filtered there are no non-trivial eager SCCs; claims that the modules cannot be tested or extracted independently need more evidence. |
| O-15 | `import simple` registers nothing. | `simple/__init__.py` defines `__version__` plus a lazy `__getattr__` for evals; it imports no env package. | `gym.make("simple/...")` fails unless the caller imports `simple.envs` (or another path that does). Many env-facing entrypoints do so, but it is not universal and remains implicit. |
