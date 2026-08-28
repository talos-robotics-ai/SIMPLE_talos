# 01 — Entrypoints and Registries

Phase 1 audit, read-only. Paths and symbol names are authoritative; line numbers are omitted
where they would drift. Machine-readable form: [`generated/entrypoints.json`](generated/entrypoints.json).

---

## 1. Every entrypoint

**4 classes of entry**: console scripts (10), `python -m` modules (15), standalone scripts (28),
and import-time Gym registration (92 ids).

### 1.1 Console scripts — `pyproject.toml [project.scripts]`

| Command | Module | Function | Purpose | First architectural handoff |
| --- | --- | --- | --- | --- |
| `datagen` | `simple/cli/datagen.py` | `typer_main` → `main` | Record demonstrations | `gym.make(env_id, **make_kwargs)` |
| `eval` | `simple/cli/eval.py` | `typer_main` | Evaluate a policy | `simple.evals.api` |
| `replay` | `simple/cli/replay.py` | `typer_main` | Replay a recorded dataset | `gym.make` |
| `plan` | `simple/cli/plan.py` | `typer_main` | Standalone cuRobo planning | `TaskRegistry.make(...)` **directly, no Gym** |
| `control` | `simple/cli/control.py` | `typer_main` — **absent** | Interactive control / RLDS capture | `TaskRegistry.make(...)` |
| `render` | `simple/cli/render.py` | `typer_main` | Offline re-render | Isaac path |
| `teleop-decoupled-wbc` | `simple/cli/teleop_decoupled_wbc.py` | `typer_main` | Pico VR teleop | `gym.make` |
| `render-decoupled-wbc` | `simple/cli/render_decoupled_wbc.py` | `typer_main` | WBC re-render | — |
| `replay-decoupled-wbc` | `simple/cli/replay_decoupled_wbc.py` | `typer_main` | WBC replay | — |
| `eval-decoupled-wbc` | `simple/cli/eval_decoupled_wbc.py` | `typer_main` | WBC eval | — |

`simple/cli/teleop.py`, `dr.py`, `compare_datasets.py`, `dr_decoupled_wbc.py` have `__main__`
blocks but **no console-script entry** — they are `python -m` only.

**Validated, and one entry does not resolve:** `control = "simple.cli.control:typer_main"` names a
symbol that `src/simple/cli/control.py` does not define (it has `main` and an `if __name__ ==
"__main__"` block only). The installed `control` command would raise `AttributeError`. The other
nine targets resolve. `python -m simple.cli.control` works, because that path uses the `__main__`
block rather than the entry point.

Static symbol resolution is not the same as clean-install launchability: the nine valid targets
enter optional stacks that the base dependency set does not fully declare.

| Console command | Review classification | Reason |
| --- | --- | --- |
| `control` | **BROKEN** | target symbol is absent (and its RLDS stack is optional) |
| `datagen` | **OPTIONAL-DEPENDENCY BLOCKED** | eagerly imports both cuRobo and LeRobot; neither is a base dependency |
| `eval`, `replay` | **OPTIONAL-DEPENDENCY BLOCKED** | importing `simple.envs` pulls the task catalogue and cuRobo; dataset branches add LeRobot/RLDS |
| `plan` | **OPTIONAL-DEPENDENCY BLOCKED** | direct top-level cuRobo imports |
| `render` | **OPTIONAL-DEPENDENCY BLOCKED** | direct RLDS/TensorFlow/envlogger and Isaac stack; no safe CPU-only launch probe |
| four `*-decoupled-wbc` commands | **OPTIONAL-DEPENDENCY BLOCKED** | Sonic/WBC SDK group and, via env registration, cuRobo |

These labels describe a clean environment satisfying the declared base dependencies. The other
nine target functions do exist and are callable objects statically; end-to-end GPU launch was not
used as an import test.

### 1.2 `python -m` modules (15)

There are **14** `simple.cli.*` modules with a `__main__` block, plus
`simple.baselines.client` (15 total). Every one has
`if __name__ == "__main__": typer.run(main)` or equivalent.

### 1.3 Standalone scripts (28 in `scripts/`)

Not importable as `simple.*`. The architecturally interesting ones are the **checkers**, all
new in this fork, all of which construct a Task and simulators *directly* without Gym:

| Script | Handoff |
| --- | --- |
| `genesis_sync_check.py` | `gym.make(env_id, sim_mode=...)` then compares MuJoCo↔Genesis |
| `h2_genesis_check.py` | builds `H2ValidationTask` + `MujocoSimulator` + `GenesisSimulator` directly |
| `mc70_genesis_check.py` | builds `MC70ValidationTask` directly |
| `h2_door_check.py` | `H2OpenCNCDoorTask()` + `MujocoSimulator` + `H2DoorOpeningController` directly |
| `nyx_poc.py` | raw Genesis scene, no SIMPLE abstractions |

**This is an architectural fact worth noting:** the checkers bypass the Gym/Env layer entirely and
drive `MujocoSimulator` + a controller by hand. They therefore validate the *simulator and task*
layers but not the *env* layer.

### 1.4 Datagen CLI arguments, grouped semantically

From `simple/cli/datagen.py:main`:

| Group | Arguments | Notes |
| --- | --- | --- |
| environment/task | `env_id` (positional), `scene_uid`, `target_object` | `env_id` is a **Gym id**, not a TaskRegistry uid |
| simulator backend | `sim_mode` | forwarded into `make_kwargs` |
| renderer | `genesis_renderer` | `"raster"` / `"nyx"`; popped by `BaseDualSim` |
| timing | `render_hz`, `max_episode_steps` | **`max_episode_steps` is intercepted by `gym.make`, not by the task** — see §4 |
| dataset | `save_dir`, `data_format`, `shard_size`, `debug` | `data_format` only accepts `"lerobot"` |
| DR | `dr_level` | reaches `TaskRegistry.make` as a task kwarg |
| seeding | `seed`, `max_attempts` | attempt *k* uses `seed + k` |
| planner | `plan_batch_size`, `ignore_target_collision`, `easy_motion_gen` | only used on the default cuRobo agent path |
| lifecycle | `num_episodes`, `headless`, `webrtc` | `num_episodes` counts **accepted** episodes |

---

## 2. Gym registration

**Where.** `src/simple/envs/__init__.py`, 92 top-level `register(...)` calls
(`gymnasium.envs.registration.register`), executed at module import.

**When.** On `import simple.envs`. **Not** on `import simple` — `src/simple/__init__.py` contains
only `__version__` and a lazy `__getattr__` for the evals API. It imports nothing from `simple.envs`.

> So `import simple; gym.make("simple/...")` **fails**. `simple/cli/datagen.py` works because its
> line `import simple.envs as _` is executed at module import.

**IDs.** 92 unique ids, no duplicates. A 93rd string `id="FrankaTabletopGrasp-v0"` appears in the
file but sits inside a **commented-out** `task_register` helper, so it is not registered — a text
grep for `id="` over-counts by one; the AST count of `register(...)` calls is 92.

| Entry point | IDs |
| --- | ---: |
| `simple.envs.loco_manipulation:LocoManipulationEnv` | 65 |
| `simple.envs.sonic_loco_manip:SonicLocoManipEnv` | 19 |
| `simple.envs.tabletop_grasp:TabletopGraspEnv` | 7 |
| `simple.envs.h2_manipulation:H2ManipulationEnv` | 1 |

**Stored kwargs.** Every registration stores exactly `kwargs={"task": "<task_uid>"}`.
**Zero registrations declare `max_episode_steps`** (verified by AST over all 92 calls).

**Wrappers Gym may add automatically.** `gymnasium.make` adds `PassiveEnvChecker` (unless
`disable_env_checker`), `OrderEnforcing`, and `TimeLimit`. The `TimeLimit` rule, read from
`gymnasium/envs/registration.py:make`:

```python
if max_episode_steps != -1:
    if max_episode_steps is not None:
        env = gym.wrappers.TimeLimit(env, max_episode_steps)      # caller's value wins
    elif env_spec.max_episode_steps is not None:
        env = gym.wrappers.TimeLimit(env, env_spec.max_episode_steps)
```

Because no registration sets it, `env_spec.max_episode_steps` is `None`, so **a `TimeLimit` exists
only when the caller passes `max_episode_steps` to `gym.make`**. `simple/cli/datagen.py` forwards it
only when `> 0`; the task's own `metadata["max_episode_steps"]` is enforced separately inside
`H2ManipulationEnv.step` (`truncated = ... or self.step_count >= self.max_episode_steps`).

**Two independent episode limits therefore exist** — the Gym `TimeLimit` wrapper and the env's own
budget — and they do not know about each other.

### Resolution chain — `gym.make("simple/H2OpenCNCDoorMP-v0")`

```
"simple/H2OpenCNCDoorMP-v0"
  → gymnasium registry lookup (populated by `import simple.envs`)
  → EnvSpec(entry_point="simple.envs.h2_manipulation:H2ManipulationEnv",
            kwargs={"task": "h2_open_cnc_door_mp"}, max_episode_steps=None)
  → import simple.envs.h2_manipulation; getattr(mod, "H2ManipulationEnv")
  → H2ManipulationEnv(task="h2_open_cnc_door_mp", **caller kwargs)
      → BaseDualSim.__init__
          → genesis_renderer = kwargs.pop("genesis_renderer", os.environ.get("SIMPLE_GENESIS_RENDERER", "raster"))
          → TaskRegistry.make("h2_open_cnc_door_mp", **remaining kwargs)   # ← Task built HERE
          → GenesisSimulator(task, headless, renderer=genesis_renderer)     if "genesis" in sim_mode
          → MujocoSimulator(task, headless=...)
          → self.action_space = task.action_space ; self.observation_space = task.observation_space
      → H2ManipulationEnv sets task.dr.level from kwargs["dr_level"]
  → wrappers, inner to outer: PassiveEnvChecker → OrderEnforcing →
    TimeLimit only if caller passed max_episode_steps
```

With no caller overrides this exact H2 call uses `H2ManipulationEnv`'s default
`sim_mode="mujoco_genesis"`, so it constructs Genesis and then MuJoCo. A read-only runtime probe
with `sim_mode="mujoco"` confirmed the wrapper chain
`OrderEnforcing(PassiveEnvChecker(H2ManipulationEnv))`; the default heavy Genesis path was verified
statically rather than launched.

### Comparison — `gym.make("simple/G1WholebodyBendPickMP-v0")`

Identical up to the entry point:

```
→ EnvSpec(entry_point="simple.envs.loco_manipulation:LocoManipulationEnv",
          kwargs={"task": "g1_wholebody_bend_pick_mp"})
→ LocoManipulationEnv(task="g1_wholebody_bend_pick_mp", ...) → BaseDualSim.__init__ (same)
```

`LocoManipulationEnv` has **no** substep loop and **no** controller hook; its `step()` calls
`self.mujoco.apply_action(action)` then `self.mujoco.step(render=False)` once.
Its default is `sim_mode="mujoco_isaac"`. Construction also initializes the G1Wholebody robot's
AMO policy eagerly; that CUDA/JIT path was not treated as a safe CPU importability probe.

---

## 3. TaskRegistry

- **Source:** `src/simple/tasks/registry.py:TaskRegistry`, which is `RegistryMixin[Task]` from
  `src/simple/core/registry.py`.
- **Data structure:** two `ClassVar` dicts on the mixin — `_registry: dict[str, Type[T]]` and
  `_instances: dict[str, T]`.
- **Registration API:** `@TaskRegistry.register("<uid>")` decorating a class. The wrapper **returns
  `subclass`**, so the decorated name stays bound.
- **Lookup/creation API:** `TaskRegistry.make(uid, *args, **kwargs)`.

**Creation vs reuse — the singleton is real, and here is the proof** (`core/registry.py`):

```python
@classmethod
def make(cls, uid: str, *args, **kwargs) -> T:
    if uid not in cls._registry:
        raise ValueError(...)
    if uid not in cls._instances:
        cls._instances[uid] = cls._registry[uid](*args, **kwargs)
    return cls._instances[uid]
```

The instance is constructed **once per process per uid**; every later `make` returns the cached
object and **silently discards the new `*args/**kwargs`**. Consequences, all observable:

- `BaseDualSim.__init__` calls `TaskRegistry.make(task, ...)` **twice** (once early, once after the
  simulators are built); the second call returns the same object.
- A second `gym.make` in one process for the same id reuses the first env's task, with the first
  env's constructor arguments. `H2ManipulationEnv.__init__` compensates for exactly one field:
  `self.task.dr.level = int(dr_level)`.
- `_registry` and `_instances` are `ClassVar`s on `RegistryMixin`, so **`TaskRegistry` and
  `RobotRegistry` share them** unless each subclass shadows them. `RobotRegistry` does not declare
  its own, so `RegistryMixin._registry` holds task *and* robot entries keyed by uid.
  Collisions have not occurred because the uid namespaces happen to be disjoint. INFERENCE:
  this is accidental, not designed.

There is no argument comparison and no public clear/reset API; cached instances live until process
exit unless a caller mutates the private dict or reloads modules. Registration stores a class and
silently overwrites an existing class at the same uid. A task/robot collision before construction
makes either registry instantiate the last registered class; after construction, the shared
`_instances` entry can keep returning the older cached object even after a class overwrite.

The singleton does **not** make whole envs singletons. Every `gym.make` constructs a distinct env,
MuJoCo simulator/model/data, visual simulator, and (for H2) per-reset controller. Shared state is
the cached Task and its mutable fields. H2 reset replaces the shared task's robot/layout/DR sample,
so another H2 env sees those new task references although its simulator/controller remain separate.
G1 coupling is stronger: registry-cached robots store controller/command state and MuJoCo
model/data references; each later simulator `setup_control` rebinds that same robot. Constructor
kwargs (including render rate and ordinary task kwargs) are first-call-wins; reset seeds still run
on every reset but mutate the shared task/DR/global RNG. Sequential tests and repeated datagen
campaigns in one process therefore inherit caches; attempts within one campaign intentionally
reuse the env/task and rebuild episode state.

**Contents: 92 decorated tasks, 91 actually reachable.** Registry stores **classes**, not
instances/factories/partials. `simple/tasks/__init__.py` imports task modules explicitly and does
**not** import `tasks/vega_tabletop_find_n_grasp_mp.py`, so its `@TaskRegistry.register(
"vega_tabletop_find_n_grasp_mp")` decorator never executes. Verified at runtime: after
`import simple.tasks` the registry holds 101 task uids (re-verified 2026-08-26, now including `h2_wholebody_open_cnc_door_mp`), and the declared-minus-live difference is
exactly `{"vega_tabletop_find_n_grasp_mp"}`. Contrary to the original sentence here,
`simple/VegaTabletopFindNGraspMP-v0` **does** reference it. Normal `import simple.envs` does not
import the task module, so `gym.make` reaches `TaskRegistry.make` and raises `ValueError` for the
missing uid. Manually importing the task module first makes its decorator execute, but that is not
a normal registration path.

| Embodiment | MP | Teleop |
| --- | ---: | ---: |
| `g1_wholebody` | 59 | 19 |
| `g1` | 3 | — |
| `g1_inspire` | 3 | — |
| `aloha` | 3 | — |
| `franka` | 2 | — |
| `h2` | 1 | — |
| other (`vega_*`) | 2 | — |

**Gym id ≠ TaskRegistry uid.** `"simple/H2OpenCNCDoorMP-v0"` is the Gym id;
`"h2_open_cnc_door_mp"` is the registry uid; the mapping lives only in the registration `kwargs`.

---

## 4. AssetManager

- **Source:** `src/simple/assets/asset_manager.py:AssetManager` (ABC, `register`, `get`, `create`).
- **Data structure:** `_registry: dict[str, type]`, `_instances: dict[str, AssetManager]`.
- **Naming convention:** `"<res_id>:<obj_id>"`. `AssetManager.create` splits on the first `:`,
  resolves the manager via `get(res_id)`, and calls `manager.load(obj_id, ...)`.

```
AssetManager.create("mc70:mc70")
  → res_id="mc70", obj_id="mc70"
  → AssetManager.get("mc70")           → MC70AssetManager (cached singleton in _instances)
  → MC70AssetManager.load("mc70")      → MC70Asset(uid, mjcf_path=..., ...)
  → Layout.add_articulated_object("articulated", asset)   → ArticulatedObjectActor
```

**Registered managers (6):**

| Key | Class | Module | Produces |
| --- | --- | --- | --- |
| `objects` | `ObjectsAssetManager` | `assets/objects.py` | free rigid objects |
| `graspnet1b` | `Graspnet1BAssetManager` | `assets/graspnet.py` | GraspNet-1B objects |
| `objaverse` | `ObjaverseAssetManager` | `assets/objaverse.py` | Objaverse objects |
| `primitive` | `PrimitiveAsseManager` *(sic)* | `assets/primitive.py` | `Box` etc. |
| `articulated` | `ArticulatedAssetManager` | `assets/articulate.py` | PartNet-style articulated objects, numeric ids |
| `mc70` | `MC70AssetManager` | `assets/mc70.py` | `MC70Asset` (new in fork) |

The registry holds **classes**; `get()` instantiates and caches a manager **instance**. Managers
contain path lookups and metadata, not the assets themselves. `ArticulatedAssetManager` uses a
convention-based fallback: `assets/articulated/{id:03d}/output_mjcf/{id:03d}.xml`.

**One asymmetry, stated as fact not defect:** `AssetManager.register`'s inner `wrapper` does **not**
`return subclass`, unlike `RegistryMixin.register`. So `@AssetManager.register("x")` binds the
module-level name to `None`. `assets/mc70.py` therefore registers *after* the class statement
(`AssetManager.register("mc70")(MC70AssetManager)`), while the five inherited managers use the
decorator and their module-level names are `None`. `simple/assets/__init__.py` re-exports those
names, so `from simple.assets import ArticulatedAssetManager` yields `None`.

---

## 5. Robot instantiation — two different mechanisms

- **Base class:** `src/simple/core/robot.py:Robot`. **Registry:** `src/simple/robots/registry.py:RobotRegistry`
  (also `RegistryMixin`, also singleton-caching).
- **9 decorator declarations, 8 live registrations in the reviewed environment:** `aloha`,
  `franka_fr3`, `g1`, `g1_inspire`, `g1_inspire_wholebody`, `g1_sonic`, `g1_wholebody`,
  `h2_inspire`, `vega_1`. `g1_sonic` is the non-live declaration: importing its module raises
  `ModuleNotFoundError: gear_sonic`, and `robots/__init__.py` guards it. This is an unavailable
  optional `sonic` dependency, not a bad registry decorator or configuration error.

| Robot | Class | Module | Model path attribute | Metadata categories |
| --- | --- | --- | --- | --- |
| `g1_wholebody` | `G1Wholebody` | `robots/g1_wholebody.py` | `mjcf_path`, `usd_path` | joint groups, `camera_mounts`, cuRobo cfg, AMO policy |
| `g1_inspire` | `G1Inspire` | `robots/g1_inspire.py` | `mjcf_path` | joint groups, hand yaml, cuRobo |
| `g1_sonic` | `G1Sonic` | `robots/g1_sonic.py` | — | WBC policy (optional import) |
| `h2_inspire` | `H2Inspire` | `robots/h2_inspire.py` | `mjcf_path`, `curobo_urdf_path`, `robot_cfg` | joint groups, mimic joints, `camera_mounts`, `head_camera_calibrated`, `RIGHT_HAND_CONTACT_LINKS` |
| `franka_fr3` | `FrankaResearch3` | `robots/franka_fr3.py` | `mjcf_path` | joint groups, cuRobo |
| `aloha`, `vega_1`, `g1`, `g1_inspire_wholebody` | … | `robots/*.py` | | |

**How a robot is selected — and the divergence:**

- **Inherited tasks** declare `robot_cfg: dict = dict(uid="g1_wholebody")` and build it in
  `_setup()` / `__init__` with `self._robot = RobotRegistry.make(**self.robot_cfg)` (e.g.
  `tasks/g1_wholebody_bend_pick_mp.py`). This goes through the registry, so the robot is a
  **process-wide singleton**.
- **`H2OpenCNCDoorTask` does not.** `tasks/h2_open_cnc_door.py:_build_layout` calls
  `self.robot = H2Inspire()` **directly**, constructing a fresh instance per episode, bypassing
  `RobotRegistry` entirely — even though `H2Inspire` *is* registered as `h2_inspire` and the task
  declares `robot_cfg = dict(uid="h2_inspire")` (which is consequently unused for construction).

---

## 6. Engine / sim-mode selection

`SIM_MODE` in `src/simple/envs/__init__.py` declares four values — `mujoco`, `isaac`,
`mujoco_isaac`, `mujoco_genesis` — but **the enum is never used for dispatch**. Selection in
`envs/base_dual_env.py:BaseDualSim.__init__` is **substring matching on the raw string**:

```python
if "isaac" in sim_mode:      self._init_isaac(headless, webrtc)          # module-level, once
...
if "isaac" in self.sim_mode: self.isaac = IsaacSimSimulator(self.task, headless=headless)
else:                        self.isaac = None
if "genesis" in self.sim_mode:
    assert self.isaac is None, "...would run two rendering backends at once..."
    from simple.engines.genesis import GenesisSimulator
    self.genesis = GenesisSimulator(self.task, headless=headless, renderer=genesis_renderer)
else:                        self.genesis = None
from simple.engines import MujocoSimulator
self.mujoco = MujocoSimulator(self.task, headless=self.visual_sim is not None or headless)
```

| CLI string | Physics | Visual | Notes |
| --- | --- | --- | --- |
| `mujoco` | `MujocoSimulator` | none (`visual_sim is None`; MuJoCo renders) | |
| `mujoco_isaac` | `MujocoSimulator` | `IsaacSimSimulator` | default in `cli/datagen.py` |
| `mujoco_genesis` | `MujocoSimulator` | `GenesisSimulator` | new in fork |
| `isaac` | `MujocoSimulator` **+** `IsaacSimSimulator` | | matches `"isaac"`, so behaves like `mujoco_isaac` |

**MuJoCo is constructed unconditionally in every mode** — it is always the physics authority. The
abstraction boundary is `BaseDualSim.visual_sim`, which returns Isaac-or-Genesis-or-`None`; both
expose `update_layout() / step(mujoco_sim) / render()`, so envs never branch on `sim_mode` again.

Those four enum spellings are the currently meaningful/documented values, but they are not an
accepted-values whitelist. Any string containing only `isaac` or only `genesis` selects that visual
backend; a typo containing neither silently becomes MuJoCo-only. For `"isaac_genesis"`, Isaac's
global app and an `IsaacSimSimulator` are constructed first, then the Genesis branch assertion
fails. Branch order therefore prevents simultaneous Isaac+Genesis instances, but only after the
expensive Isaac side has potentially been allocated.

### Renderer selection

```
--genesis-renderer=nyx
  → cli/datagen.py: make_kwargs["genesis_renderer"] = "nyx"
  → gym.make → H2ManipulationEnv(**kwargs) → BaseDualSim.__init__
  → genesis_renderer = kwargs.pop("genesis_renderer",
                                  os.environ.get("SIMPLE_GENESIS_RENDERER", "raster"))
  → GenesisSimulator(..., renderer="nyx")
  → validated against RENDERERS = ("raster","raytracer","batch","nyx"); self._is_nyx = renderer == "nyx"
```

`_is_nyx` then selects the camera type (`_add_nyx_camera` vs `scene.add_camera`), the entity
material (Kinematic vs Rigid) and the render path (`_render_nyx` vs the rasterizer loop). The kwarg
is **popped**, so it never reaches the Task constructor.

Precedence is explicit kwarg > `SIMPLE_GENESIS_RENDERER` > `"raster"`. (The environment lookup is
evaluated as the `dict.pop` default even when a kwarg is present, but its value cannot override the
kwarg.) The datagen CLI always supplies its own default `"raster"`, so the environment variable is
effective only for callers that omit `genesis_renderer`. Validation occurs in
`GenesisSimulator.__init__`, and only when a Genesis mode actually constructs it; an invalid value
raises `ValueError` there and is otherwise ignored after being popped.

All four strings are recognized, but current-path usability is narrower: `raster` is implemented
and covered; `nyx` is implemented as an optional `gs_nyx` sensor and covered by targeted tests;
`raytracer` maps to Genesis `RayTracer` but the reviewed environment has no `LuisaRenderPy`; and
`batch` maps to Madrona but is unverified and structurally suspect here because SIMPLE builds
Kinematic entities while Genesis' batch retriever reads `scene.rigid_solver` (it also requires CUDA
and equal camera resolutions). Recognition is not evidence that raytracer or batch works end to end.

---

## 7. Agent selection

Agents live in `simple/agents/` (22 modules) rooted at `agents/base_agent.py:BaseAgent`
(abstract `get_action`; concrete `reset`; `TaskState` enum).

`simple/cli/datagen.py` chooses the agent by asking the **task**:

```python
agent_cls = getattr(task, "agent_cls", None)
if agent_cls is not None:
    module_name, _, class_name = str(agent_cls).partition(":")
    mp_agent = getattr(import_module(module_name), class_name)(task, env=env.unwrapped, debug=debug)
else:
    planner = CuRoboPlanner(robot=task.robot, plan_dt=0.01, ...)
    mp_agent = MotionPlannerAgent(task, planner, debug=debug, plan_batch_size=plan_batch_size)
```

- **A normal SIMPLE MP task** (e.g. `g1_wholebody_bend_pick_mp`) declares no `agent_cls`, so the
  CLI builds a `CuRoboPlanner` and wraps it in `agents/mp.py:MotionPlannerAgent`.
- **`H2OpenCNCDoorTask`** declares
  `agent_cls = "simple.tasks.h2_open_cnc_door:H2DoorAgent"`, so the CLI imports and constructs that
  instead, and **no cuRobo planner is built at all**.

That delegation is genuine at construction time, but it does not remove the packaging dependency:
`cli/datagen.py` imports `CuRoboPlanner` and `MotionPlannerAgent` at module scope before it knows the
task. H2 datagen therefore still requires cuRobo merely to start the CLI.

`H2DoorAgent` is a duck-typed agent (`synthesize`, `get_action`, `reset`) that does **not** subclass
`BaseAgent`; it reads `env.controller` and reports the controller's current joint targets.

**Task vs Env vs Agent vs Controller vs Planner** — see the glossary in
[00 §7](00_repo_map.md#7-glossary--defined-from-the-code-not-assumed). The load-bearing distinction
for datagen: the **Agent** is created by the CLI and lives outside the env; the **Controller** in
this fork's H2 path is created by the **Task** (`task.make_controller`) and owned by the **Env**
(`env.controller`), and is not a `core.controller.Controller`.

---

## 8. Import-time side effects

| Module | Side effect |
| --- | --- |
| `simple/envs/__init__.py` | **92 Gym `register()` calls**; also imports `BaseDualSim`, `TabletopGraspEnv`, `LocoManipulationEnv`, `H2ManipulationEnv` |
| `simple/tasks/__init__.py` | imports the explicit task catalogue → **91 task registrations execute**; the omitted Vega-find module's one decorator does not; fan-out 88 |
| `simple/robots/__init__.py` | imports the robot catalogue → 8 registrations execute here; `G1Sonic` is guarded and fails when optional `gear_sonic` is absent |
| `simple/assets/__init__.py` | imports 6 managers → `AssetManager._registry` populated |
| `simple/assets/mc70.py` | `AssetManager.register("mc70")(MC70AssetManager)` as a **top-level call** |
| `simple/scenes/hssd.py` | `load_dotenv()` — reads `.env` from disk |
| `simple/args.py` | builds an `argparse` parser at import (10 `add_argument` calls) |
| `simple/cli/eval.py`, `cli/eval_decoupled_wbc.py` | `os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "Y")` |
| `simple/cli/plan.py` | `setup_curobo_logger("error")` |
| `simple/cli/render.py` | `sys.path.append(...)` and `tf.config.set_visible_devices([], "GPU")` |
| `simple/engines/__init__.py` | imports MuJoCo eagerly; Isaac in `try/except`; Genesis **only** via `__getattr__` |
| `simple/engines/isaacsim.py` | imports `isaacsim`, `omni`, `carb`, `pxr` at module level |

No reviewed SIMPLE import statement directly initializes CUDA or Genesis. A runtime probe found
`torch.cuda.is_initialized()` remained false across `import simple.envs`; the import does load
Torch/cuRobo Python/native modules. Genesis initialization (`gs.init`) occurs in
`GenesisSimulator.__init__`, and Isaac `SimulationApp` construction occurs in
`BaseDualSim._init_isaac`, not merely because the corresponding third-party name is imported.

**Why `import simple` does not give you the env ids:** `src/simple/__init__.py` defines only
`__version__` and a lazy `__getattr__` for the evals API. It imports no subpackage. Registration
requires `import simple.envs` (which in turn triggers `simple.tasks` and hence the whole task tree).

---

## 9. Configuration sources and precedence

Runtime configuration has no single global precedence order; each key is intercepted at a
different layer. The verified flows are:

| Key | Source and override precedence | Intermediate | Final consumer / cache behavior |
| --- | --- | --- | --- |
| `sim_mode` | caller/CLI > env-class default (H2 Genesis, G1 Isaac) | ordinary env kwarg | raw substring dispatch in `BaseDualSim`; not sent to Task |
| `genesis_renderer` | explicit caller/CLI > `SIMPLE_GENESIS_RENDERER` > `raster`; datagen always supplies its explicit default | popped by `BaseDualSim` | `GenesisSimulator`; ignored for non-Genesis modes |
| `render_hz` | caller/CLI > concrete Task metadata default | `Task.__init__` mutates metadata | MuJoCo/Genesis and recorder; first Task construction wins because of registry cache |
| `physics_dt` | programmatic task kwarg > Task metadata default (datagen exposes no option) | Task metadata | `MujocoSimulator` writes model timestep; first Task construction wins |
| `max_episode_steps` | positive caller value is consumed by `gym.make`; H2 separately has metadata floor `MIN_EPISODE_STEPS=2200` | Gym `TimeLimit` versus H2 property | whichever limit ends first; datagen default `0` omits the wrapper, but an explicit smaller positive value can still truncate before H2's floor |
| `dr_level` | caller/CLI > Task default | Task ctor/DRManager; H2 env also writes cached `task.dr.level` | reset randomizers; ordinary tasks are first-construction-wins, H2 has this one field workaround |
| `seed` | datagen attempt `base + attempt`, or caller `reset(seed=...)` | Gym reset → Task/DR reset | per-reset, not constructor-cached; H2 also seeds Python/NumPy/Torch and mutates shared task state |
| task key | Gym registration `kwargs.task`, overwritten by an explicit caller `task=` kwarg | env constructor | shared `TaskRegistry.make` |
| robot | concrete Task `robot_cfg` plus constructor changes | G1: `RobotRegistry.make`; H2: ignored `robot_cfg`, direct `H2Inspire()` | G1 cached robot; H2 replaces direct robot each reset |
| cameras | Task `sensor_cfgs` or H2 `_build_layout` constants/ctor width-height | `Layout.add_camera` / `CameraCfg` | MuJoCo and visual backend build; camera DR may alter a reset layout |

Other sources include YAML under `data/robots/*/curobo/`, `.env` read by `scenes.hssd`,
`MUJOCO_GL`, and the CLI modules' Isaac/TF environment mutations.

Two traps that this layering produces, stated as observations:

- **`metadata` is a class attribute** and `Task.__init__` does `self.metadata.update(...)`, which
  mutates the dict in place. Every currently registered concrete Task class shadows the base dict,
  so leakage is per concrete task class, not across all task types; it still affects repeated
  instances/cached use of that class.
- **`max_episode_steps` is ambiguous**: `gym.make` consumes it as a `TimeLimit`, while
  `H2ManipulationEnv.max_episode_steps` reads `task.metadata["max_episode_steps"]`. The two are
  unrelated code paths. The H2 immutable `MIN_EPISODE_STEPS` floor and datagen's `0`-means-omit
  default mitigate the reported stale-read/premature-wrapper bugs, but do not remove the two-layer
  design.

Worked example — Genesis camera resolution:
`CameraCfg(width, height)` in the Task → `Layout.add_camera` → `CameraEntity.resolution` →
`GenesisSimulator._structural_signature` (part of the rebuild key) → `scene.add_camera(res=...)`.
It is **task-declared**, not CLI-configurable, and there is no environment-variable fallback.

---

## 10. H2 static navigation

```mermaid
graph TD
  ID["Gym id<br/>simple/H2OpenCNCDoorMP-v0"] --> ENV["H2ManipulationEnv<br/>envs/h2_manipulation.py"]
  ENV -->|"TaskRegistry.make('h2_open_cnc_door_mp')"| TASK["H2OpenCNCDoorTask<br/>tasks/h2_open_cnc_door.py"]
  TASK -->|"H2Inspire() direct"| ROB["H2Inspire<br/>robots/h2_inspire.py"]
  TASK -->|"AssetManager.create('mc70:mc70')"| MC70["MC70Asset<br/>assets/mc70.py"]
  ROB --> LAY["Layout<br/>core/layout.py"]
  MC70 --> LAY
  TASK --> LAY
  ENV -->|"sim_mode contains 'genesis'"| GEN["GenesisSimulator<br/>engines/genesis.py"]
  ENV -->|always| MJ["MujocoSimulator<br/>engines/mujoco.py"]
  LAY --> MJ
  LAY --> GEN
  GEN -->|"renderer selection"| REND["Raster / Nyx; raytracer and batch recognized but unproved"]
  TASK -->|"make_controller()"| CTRL["H2DoorOpeningController"]
  CTRL --> PLAN["planning/h2_door_opening.py<br/>plan_opening"]
  CTRL -->|"IKSolver"| CUROBO["curobo (module-level _IK_SOLVER)"]
  TASK -->|"agent_cls string"| AG["H2DoorAgent"]
  AG --> ENV
  REC["LerobotRecorder<br/>envs/lerobot.py"] -->|"Gym wrapper around"| ENV
```

Ownership is precise here: the registry caches the Task; the Task holds the current layout, direct
H2 robot, and MC70 asset references; each Env owns its simulator objects and per-reset controller;
each simulator compiles/represents the Task layout but does not own the source Asset objects. The
CLI owns the Agent and replaces its env variable with a `LerobotRecorder` wrapper around the Env.

## 11. G1 comparison

```mermaid
graph TD
  ID["simple/G1WholebodyBendPickMP-v0"] --> ENV["LocoManipulationEnv"]
  ENV -->|"TaskRegistry.make"| TASK["G1WholebodyBendPickTask"]
  TASK -->|"RobotRegistry.make(**robot_cfg)"| ROB["G1Wholebody (registry singleton)"]
  TASK -->|"DR randomizers"| DR["DRManager → target/distractor/scene/spatial"]
  DR --> LAY["Layout"]
  ROB --> LAY
  ENV --> MJ["MujocoSimulator"]
  ENV --> VIS["IsaacSimSimulator or GenesisSimulator"]
  ROB --> AMO["AMO policy (robots/policy/)"]
  CLI["datagen CLI"] -->|"no agent_cls → default"| MPA["CuRoboPlanner + MotionPlannerAgent"]
  MPA --> ENV
  ENV --> REC["LerobotRecorder"]
```

**What the comparison reveals**

| Dimension | G1 MP task | H2 door task |
| --- | --- | --- |
| Env class | `LocoManipulationEnv` | `H2ManipulationEnv` |
| Robot construction | `RobotRegistry.make` (singleton) | `H2Inspire()` direct (fresh per episode) |
| Layout construction | `Task.reset` DR pipeline | task-owned `_build_layout`, DR pipeline bypassed |
| Agent | CLI-built `MotionPlannerAgent` + cuRobo | task-declared `H2DoorAgent` |
| Per-step control | `mujoco.apply_action` once per env step | `apply_action` + **substep loop** calling `controller.substep()` |
| Trajectory source | cuRobo motion plan | CasADi NLP (`simple.planning`) |
| Policy dependency | AMO/WBC policy inside the robot | none |
| Recorder | `LerobotRecorder` | `LerobotRecorder` (shared) |

These are real architecture differences, not merely configuration: the Env subclass and substep
contract, direct-vs-registry robot lifecycle, task-provided agent hook, and H2 task controller all
differ. Camera definitions, object/layout contents, DR parameters, and renderer choice are task or
run configuration. On G1, the AMO policy and locomotion command path live on the shared robot;
`LocoManipulationEnv` sends one env-rate action to MuJoCo, whereas H2's env drives its own
model-bound controller every physics substep.

Genuinely generic: `core/*`, `Layout`, `MujocoSimulator`, `GenesisSimulator`, `BaseDualSim`,
`LerobotRecorder`, `AssetManager`, both registries.
Currently specialized or duplicated: env subclass per task family, robot-construction path,
layout construction, agent selection, and the `simple.planning` package (H2-only despite its name).
