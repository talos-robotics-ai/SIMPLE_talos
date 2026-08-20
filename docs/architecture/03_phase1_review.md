# Phase 1 independent review

## Executive verdict

**RELIABLE WITH CORRECTIONS.** The audit found the important architecture boundaries and most
high-risk global-state issues, but it was not yet safe as canonical study material. Material errors
included the import-edge total and relative-import resolution, the meaning of “package” and pytest
counts, Vega's claimed lack of a Gym ID, live-vs-declared robot registration, renderer usability,
and several overstatements about SCCs, metadata sharing, simulator dispatch, and fork provenance.

This review resolved 38 major claim groups: **14 verified as stated, 21 corrected or materially
qualified, and 3 left explicitly unproven** (end-to-end raytracer, batch renderer, and GPU-heavy
console/runtime launchability). No Phase-2 timestep/runtime analysis was performed.

## Claim verification table

| Claim | Status | Evidence | Correction |
| --- | --- | --- | --- |
| 306 Python modules | PARTIALLY VERIFIED | `find src/simple -name '*.py'` = 306 | 306 source files; 302 conventional module paths because four live below dot-named `.bak` dirs |
| 28 packages | MISLEADING | graph bucketing takes `simple` plus each first child, including four leaf `.py` modules | 28 graph buckets and 28 valid package directories are different sets that happen to have equal size |
| 28 standalone Python scripts | VERIFIED | top-level `scripts/*.py` = 28 | none |
| 6 pytest modules | MISLEADING | 6 intended files under `scripts/tests`; no configured `testpaths`; 5 top-level `test_*.py` also match discovery | 6 intended suite modules, 11 discoverable filename candidates |
| 5 shell checks | PARTIALLY VERIFIED | `scripts/tests/check_*.sh` = 5; all `scripts/**/*.sh` = 19 | qualify the scope |
| 92 Gym registrations | VERIFIED | 92 executed top-level `register()` calls and 92 unique IDs | none |
| 92 task decorators | VERIFIED | AST finds 92 unique TaskRegistry UIDs | distinguish declaration from execution |
| 91 runtime-reachable tasks | VERIFIED | isolated `import simple.envs` gives 91 task keys | missing key is Vega-find |
| 9 robots registered | PARTIALLY VERIFIED | 9 decorators; guarded `g1_sonic` import fails without `gear_sonic` | 9 declared, 8 live in reviewed environment |
| 6 asset managers and 1 scene manager | VERIFIED | decorators/top-level registration; live dict sizes 6 and 1 | `ActorReigstry` has no active registrations |
| `import simple` registers nothing | VERIFIED | isolated Gym-registry delta = 0 | none |
| `import simple.envs` registers Gym/tasks/robots | PARTIALLY VERIFIED | delta 92; shared registry 99 = 91 tasks + 8 robots | original side-effect counts said 92 task and 9 robot decorators execute |
| H2 Gym registration/path | VERIFIED | exact EnvSpec points to `H2ManipulationEnv`, task UID, no spec time limit | default call also selects heavy `mujoco_genesis` |
| representative G1 path | PARTIALLY VERIFIED | exact EnvSpec and static constructor chain confirmed | default is `mujoco_isaac`; G1 robot eagerly initializes AMO/CUDA policy state |
| automatic Gym wrappers | PARTIALLY VERIFIED | runtime MuJoCo-only H2 chain is outer OrderEnforcing, inner PassiveEnvChecker | TimeLimit is absent unless caller supplies a positive limit or spec has one |
| Task/Robot registry dict identity | VERIFIED | only `RegistryMixin` declares the inherited class vars; both subclasses do not shadow; runtime identity is true | sharing applies to RegistryMixin families, not AssetManager/SceneManager |
| registry collision semantics | INCOMPLETE | `register` assigns by key; `make` checks shared instance cache | last class registration wins; a pre-existing cached instance can continue winning afterward |
| `make` is singleton caching | VERIFIED | class stored at registration; first call constructs; later calls return cached value | no kwarg comparison and no public clear/reset path |
| all env runtime state is shared | MISLEADING | envs/simulators/models/data and H2 controllers are separately constructed | shared Task fields remain hazardous; G1 additionally shares mutable Robot and simulator bindings |
| mutable `Task.metadata` | PARTIALLY VERIFIED | class dict updated in place | every current concrete task shadows it, so leakage is per concrete class; H2 stale-floor symptom is mitigated |
| free-form substring sim dispatch | VERIFIED | raw `"isaac" in sim_mode` and `"genesis" in sim_mode`; enum unused | four documented spellings are not a whitelist |
| `isaac_genesis` runs both visual backends | INCORRECT | Isaac side constructs first; assertion fires before Genesis construction | no simultaneous visual simulators, though partial expensive Isaac allocation can occur |
| renderer precedence | INCOMPLETE | kwarg popped with env/default expression | explicit > env > raster, but datagen always supplies explicit raster by default |
| all four Genesis renderers usable | UNPROVEN | four are recognized; raster/Nyx paths implemented; no Luisa package; batch expects rigid solver | raytracer and batch are not approved as working current paths |
| broken `control` console target | VERIFIED | pyproject target exists; module has no `typer_main` | installed entry fails before normal CLI execution |
| other nine console target symbols exist | VERIFIED | all nine modules define `typer_main` | actual clean launch is optional-dependency blocked; GPU end-to-end behavior unverified |
| Vega has no Gym ID | INCORRECT | `simple/VegaTabletopFindNGraspMP-v0` is registered | its module is omitted, so normal make fails at missing TaskRegistry UID |
| 2,074 internal edges | INCORRECT | independent AST resolution found 32 omitted sibling-relative edges | corrected unique total = 2,106 |
| two module SCCs / two package SCCs | PARTIALLY VERIFIED | memberships reproduce after edge correction | these are all-import SCCs; eager graph has no non-trivial SCC |
| reported central modules | PARTIALLY VERIFIED | identities largely reproduce; corrected in-degrees | catalogue repetition, aggregation, lazy and TYPE_CHECKING imports inflate raw centrality |
| import initializes CUDA | INCORRECT if inferred | `torch.cuda.is_initialized()` remained false across `import simple.envs` | importing Torch/native modules is distinct from creating a CUDA context |
| `g1_sonic` is unreachable code | INCORRECT | guarded module import fails exactly on `gear_sonic` | optional dependency unavailable |
| H2 `task.agent_cls` delegates agent creation | VERIFIED | datagen dynamically imports H2DoorAgent; normal G1 falls back to planner agent | datagen still imports cuRobo eagerly before making that choice |
| H2 ownership chain | PARTIALLY VERIFIED | static constructors/reset wiring traced | Task is cached; Task holds current robot/layout/assets; Env owns sims/controller; recorder wraps Env |
| G1/H2 differences are architectural | PARTIALLY VERIFIED | different Env, robot factory, agent and controller paths | cameras/layout parameters/render choice are configuration differences |
| inherited/new provenance | MISLEADING | git baseline confirms origins, but 134 source paths are modified | “inherited” must not mean unchanged/upstream-owned; core, DR, envs, engines, robots and tasks have fork changes |
| dependency inventory | INCORRECT | rich is declared; cuRobo/Nyx install paths are documented; active metadata still omits them | cuRobo is an undeclared normal import requirement; Nyx is undeclared optional; heavy backend deps have different scopes |
| configuration precedence | INCOMPLETE | each key is intercepted/cached at a different layer | no single seven-level precedence order; corrected per-key flows are in doc 01 and below |

## Count reconciliation

| Item | Original | Independently verified |
| --- | ---: | ---: |
| Python source files / conventional module paths | 306 modules | 306 / 302 |
| graph buckets / valid package directories | 28 packages | 28 / 28 (different membership) |
| top-level standalone `.py` scripts | 28 | 28 |
| intended pytest modules / discoverable `test_*.py` candidates | 6 | 6 / 11 |
| shell smoke checks / all shell scripts | 5 | 5 / 19 |
| Gym IDs | 92 | 92 unique, all registration calls execute |
| TaskRegistry UID declarations / live tasks | 92 / 91 | 92 / 91 |
| RobotRegistry declarations / live robots | 9 / 8 | 9 / 8 |
| shared task+robot live keys | 99 | 99 |
| AssetManager / SceneManager / active ActorReigstry keys | 6 / 1 / unstated | 6 / 1 / 0 |
| internal unique module edges | 2,074 | 2,106 |
| distinct cross-bucket edges | 81 | 81 |
| non-trivial all-import module/package SCCs | 2 / 2 | 2 / 2 |
| non-trivial eager module SCCs | unstated | 0 |

“Exists,” “decorated,” “imported,” “executed,” and “reachable” are separate columns in these
results. The generated entrypoint registry lists declarations; it is not a runtime registry dump.

## Registry review

`RegistryMixin` is the sole declaration site for `_registry` and `_instances`. Python inherited
mutable class attributes are used because neither `TaskRegistry` nor `RobotRegistry` assigns a
replacement attribute. This—not the runtime probe alone—proves both identities. AssetManager and
SceneManager implement separate dictionaries; ActorReigstry is separate and empty.

Registration stores the decorated class. `make` validates the UID, constructs the class only if the
shared UID is absent from `_instances`, then returns the cache. Later args are ignored and never
compared. There is no supported clear operation. A task/robot UID collision silently replaces the
class; if construction already happened, the shared instance cache may preserve an object from the
previous class, making the two dictionaries disagree.

Multiple `gym.make` calls still get distinct Env, MuJoCo/visual simulator, model/data and renderer
objects. They share the Task. H2 rebuilds a direct H2 robot/layout/MC70 and constructs a new
model-bound controller on reset; doing so replaces fields on the shared Task. G1 tasks also obtain a
shared Robot, whose controller/command and `mjmodel`/`mjdata` fields are rebound by later simulator
setup. DR level and constructor kwargs are first-call-wins except H2 explicitly rewrites
`task.dr.level`; reset seeds execute each time but mutate shared task/DR/global RNG state.

`Task.metadata` is declared on Task and mutated in place by `Task.__init__`. All currently
registered concrete classes declare their own dict, limiting cross-talk to a concrete task family.
H2's immutable 2,200-step module constant fixes the stale read-back/floor symptom, not the mutable
metadata architecture.

## Entrypoint review

The ten console targets classify as follows:

| Command(s) | Classification |
| --- | --- |
| `control` | **BROKEN** — target symbol absent |
| `datagen`, `eval`, `replay`, `plan` | **OPTIONAL-DEPENDENCY BLOCKED** in a clean declared-base install, principally because catalogue startup requires undeclared cuRobo; datagen also eagerly requires LeRobot |
| `render` | **OPTIONAL-DEPENDENCY BLOCKED** by RLDS/TensorFlow/envlogger plus heavy Isaac lifecycle |
| `teleop-decoupled-wbc`, `render-decoupled-wbc`, `replay-decoupled-wbc`, `eval-decoupled-wbc` | **OPTIONAL-DEPENDENCY BLOCKED** by the Sonic/WBC group (and catalogue dependencies) |

The nine non-control target symbols exist and are callable definitions. This is a packaging/startup
classification, not a claim that their GPU workflows were executed successfully. There are 15
`python -m` paths total (14 CLI modules plus `simple.baselines.client`), 28 top-level Python scripts,
six intended pytest modules, and five shell smoke checks.

The runtime roles are distinct: a Task declares layout, spaces, randomization and success; an Env
implements Gym reset/step and owns simulators; an Agent lives outside the Env and chooses actions; a
Robot Controller maps targets to actuators; and a Planner produces trajectories. H2's
`H2DoorOpeningController` is a task-created phase/control law held by the Env, not a subclass of the
generic Robot Controller. Datagen genuinely consults `task.agent_cls`: only H2 defines it; normal G1
therefore takes the CuRoboPlanner + MotionPlannerAgent fallback.

## Import graph review

The original relative-import resolver treated a sibling import from a non-`__init__.py` module as
the current module. Self edges were then discarded. Examples include:

- `simple.agents.mp` losing `.base_agent` and `.primitive_agent`;
- `simple.assets.articulate` losing `.asset_manager`;
- `simple.core.actor` losing `.asset`, `.robot`, and `.types`.

An independent AST pass added 32 valid unique sibling edges. Two legacy absolute imports name
missing modules (`simple.datagen.solver`, `simple.datagen.action_converter`) and are not edges to the
nearest existing ancestor. The corrected graph has 306 file nodes and 2,106 unique internal edges.
The four backup-directory nodes remain deliberately documented as file-analysis nodes.

Exact all-import SCC membership remains:

1. `simple`, `simple.engines`, `simple.engines.isaacsim`, `simple.envs`,
   `simple.envs.base_dual_env`, `simple.envs.h2_manipulation`,
   `simple.envs.loco_manipulation`, `simple.envs.tabletop_grasp`, `simple.evals`,
   `simple.evals.env_runner`.
2. `simple.cli.eval`, `simple.evals.api`.

Exact top-level-bucket SCC membership remains:

1. `simple`, `simple.agents`, `simple.cli`, `simple.engines`, `simple.envs`, `simple.evals`.
2. `simple.assets`, `simple.core`, `simple.dr`, `simple.robots`, `simple.scenes`,
   `simple.sensors`.

These graphs include lazy/function-local, `TYPE_CHECKING`, guarded, and star imports, while computed
dynamic policy/agent imports cannot be enumerated generally. Filtering function-local and
`TYPE_CHECKING` records gives 1,941 eager unique edges and no non-trivial eager SCC. Raw top fan-in
is `robots.protocols=127`, `core.robot=106`, `core.task=105`, `core.actor=99`; top fan-out remains
`simple.tasks=88`. These are source-coupling values inflated by catalogue duplication and package
aggregation, not runtime call frequencies.

## Configuration review

| Key | Verified flow |
| --- | --- |
| `sim_mode` | CLI/caller or Env default → raw Env string → substring branches → visual simulator; MuJoCo always constructs |
| `genesis_renderer` | explicit kwarg > environment > raster; BaseDualSim pops it → Genesis validation; datagen's explicit default masks the environment |
| `render_hz` | CLI/caller → Task metadata on first cached construction → simulators, H2 substeps, recorder |
| `physics_dt` | programmatic Task kwarg or class metadata → cached metadata → MuJoCo timestep; no datagen option |
| `max_episode_steps` | positive `gym.make` value → TimeLimit; separately H2 metadata → internal truncation; datagen zero omits wrapper |
| `dr_level` | CLI/caller → cached Task/DR; H2 Env rewrites this one field → reset randomization |
| `seed` | datagen base+attempt or caller reset → Task/DR reset; not constructor-cached, but state is shared |
| task key | registration kwargs, overwritten by caller kwargs → Env → TaskRegistry |
| robot | Task class/ctor config → registry for G1; H2 ignores it and constructs directly |
| cameras | Task sensor config or H2 constructor/constants → Layout/CameraCfg → simulators; reset DR may alter layout |

Gym registration stores only the Task UID and no episode limit. The default H2 wrapper chain is
OrderEnforcing(PassiveEnvChecker(H2ManipulationEnv)); TimeLimit is outermost only when requested.
The exact no-override H2 call selects Genesis, while representative G1 selects Isaac.

## Side-effect/global-state review

`import simple` is deliberately light and performs no Gym registration. `import simple.envs`
registers 92 Gym specs and, through package initialization, imports nearly the full tasks/robots/
assets catalogue. That makes undeclared cuRobo a startup dependency even for H2's task-specific
agent path. This import populated 91 tasks, 8 robots, 6 assets, and 1 scene in the review process,
and did not initialize CUDA.

Other import-time effects are `load_dotenv()` in HSSD, argparse construction, CLI environment
mutations, plan logger configuration, and render CLI's TensorFlow GPU masking. Importing engine
modules can load third-party/native libraries, but Genesis initialization is in simulator
construction and Isaac SimulationApp creation is in `_init_isaac`.

Highest-impact omitted lifecycle fact: `_ISAAC_LOADED` and `_SIMULATION_APP` are process globals,
but `BaseDualSim.close()` closes the app without clearing either. Once Isaac was loaded, closing a
non-Isaac env takes an assertion requiring `self.isaac`; later construction can also observe a true
flag paired with a closed app. Architecture tooling should avoid importing CLI render/plan modules,
`simple.envs` when only metadata is needed, and heavy engine modules.

Other mutable process state includes the shared registries, concrete Task metadata, the H2
`_IK_SOLVER` cache (whose solver state affects isolated-seed replay), CasADi caches, global RNGs,
and renderer contexts.

## Original-vs-fork review

Git baseline `a73ea6e` has 284 files (278 Python) under `src/simple`; the reviewed tree has 312 files
(306 Python). Relative to it: 29 added, 134 modified, 1 deleted source paths. Major provenance:

| Component | Finding |
| --- | --- |
| core | inherited origin, locally modified (`actor.py`, `robot.py`) |
| existing envs/engines | inherited origin, substantially modified; MuJoCo, Isaac, BaseDualSim and all existing Env families have diffs |
| Genesis and Nyx integration | new `engines/genesis.py` fork work; Nyx integration is part of that new file and optional external plugins |
| H2, MC70, planning, door task | new in fork |
| DR | inherited subsystem with seven locally modified files |
| datagen | inherited CLI, substantially modified including task agent selection and episode-limit forwarding |
| tests | six `scripts/tests/test_*.py` modules are new in fork |
| G1 catalogue/robots | inherited origin, but many task modules and G1 robot code are locally modified; “upstream owns G1/core” is too broad |

Third-party/submodule provenance remains uncertain and is not promoted to an ownership claim.

## Third-party dependency review

The generated importer counts describe `src/simple`, not test-only requirements. The reviewed
dependency boundary is:

| Dependency | Declaration vs use |
| --- | --- |
| MuJoCo, Gymnasium, Torch, NumPy, transforms3d | declared base dependencies and directly used |
| Isaac Sim | declared base despite being backend-specific; module imports are heavy, SimulationApp construction is deferred to Env construction |
| Genesis | correctly declared in optional `genesis` extra and lazily imported for `mujoco_genesis` |
| Nyx (`gs_nyx`, plugin) | optional function-local imports, not declared; documented manual install |
| cuRobo | 16 source importers, vendored/manual installer, active dependency/source entries commented out; effectively required by catalogue/datagen startup |
| CasADi | declared base and used only by the H2 planning package |
| LeRobot | declared in both optional extra and dependency group; datagen imports it at module scope, so the nominally optional choice blocks CLI startup when absent |
| Warp | only present in the `full` extra and not directly imported by `src/simple`; backend/transitive support |
| dm-control, python-fcl, torchvision | declared but no direct `src/simple` import in the static inventory |
| SciPy, tyro, Pillow, OpenCV, PyYAML, requests and related roots | directly imported but not directly declared; many are currently supplied transitively, which is not a stable direct-dependency contract |
| rich | directly imported **and declared**; the original table incorrectly marked it undeclared |

The Sonic SDKs are correctly grouped as optional local sources, and `gear_sonic` absence explains
the one non-live robot. RLDS/TensorFlow/envlogger are optional and used by CLI/data paths. No
test-only import was promoted to a base runtime requirement.

## Review of O-1...O-15

| Observation | Classification | Direct evidence / qualification |
| --- | --- | --- |
| O-1 shared Task/Robot dictionaries | **VALID — correctness issue** | inherited class vars in `core/registry.py`; 99 combined live keys; collision and stale-instance behaviors confirmed |
| O-2 singleton `make` | **VALID — correctness issue** | first construction cached, later args ignored, no clear API; Task sharing confirmed but env/model/controller sharing was overstated |
| O-3 AssetManager decorator returns None | **VALID — correctness issue** | wrapper in `assets/asset_manager.py` lacks `return subclass`; five decorated class names become None |
| O-4 mutable Task metadata | **VALID — architectural debt** | in-place class dict mutation; leakage is per concrete class; cited H2 floor bug is **ALREADY MITIGATED** by immutable constant |
| O-5 dual episode limits | **VALID — correctness issue** | Gym TimeLimit and H2 internal counter are independent; prior CLI-default symptom is **ALREADY MITIGATED**, explicit limits still conflict |
| O-6 control entrypoint | **VALID — packaging/reachability issue** | pyproject names absent `typer_main` |
| O-7 Vega-find | **VALID — packaging/reachability issue** | decorator exists and Gym ID exists, but normal catalogue import omits module; make raises missing UID |
| O-8 undeclared cuRobo/Nyx | **OVERSTATED** | undeclared status valid; cuRobo affects normal startup and Nyx is optional; both manual installs are documented |
| O-9 backup directory | **VALID — architectural debt** | issue is broader than one directory: two dot-named backup dirs and backup `.py` files |
| O-10 substring dispatch | **OVERSTATED** | raw matching valid; ambiguous string cannot instantiate both visual backends because assertion follows Isaac construction |
| O-11 H2 bypasses robot registry | **OVERSTATED** | direct construction/ignored robot_cfg valid; H2 class remains registered and enumerable, and fresh instance is per reset |
| O-12 generic planning name | **VALID — architectural debt** | all three modules are currently H2-door-oriented; future reuse concern remains an inference |
| O-13 tasks fan-out | **VALID — architectural debt** | raw 88 and catalogue import cost confirmed; wording corrected to 88 imported modules / 91 live UIDs |
| O-14 SCC coupling conclusion | **NEEDS MORE EVIDENCE** | exact all-import SCC confirmed, but eager graph has no non-trivial SCC; non-testability/non-extractability was not proved |
| O-15 import simple registers nothing | **VALID — packaging/reachability issue** | isolated registry delta zero; explicit env import requirement confirmed |

## Important omissions

1. **Isaac close/reopen cross-env global coupling** is the highest-impact omission: the global loaded
   flag and app are not reset, and close behavior depends on process history rather than this Env.
2. **Shared G1 Robot simulator bindings** are more dangerous than Task sharing alone: later Env
   setup rebinds one robot's model/data/controller state.
3. **Catalogue import makes optional dependencies effectively mandatory at startup**, including for
   an H2 task whose selected agent does not use a CuRoboPlanner.
4. **Registry class overwrite and instance-cache disagreement** is a second collision mode beyond a
   simple shared namespace.
5. **Gym wrapper nesting and two episode-limit representations** need to be visible in every static
   navigation path.
6. **The graph is a union of eager, lazy, type-only and optional edges**; calling its SCCs runtime
   cycles is misleading.
7. **H2 and G1 have different sharing boundaries**: H2's direct robot is refreshed but its Task is
   cached; G1 shares both Task and registry Robot.
8. **Dynamic agent/policy imports are absent from the static graph**, notably task `agent_cls` and
   evaluation policy module names.

## Required corrections to 00/01/02

The following proven corrections were applied:

- `00_repo_map.md`: defined file/module/package counts; separated intended vs discoverable pytest
  files and shell checks vs all scripts; corrected git delta and inherited-vs-modified wording;
  clarified Task/Controller ownership.
- `01_entrypoints_and_registries.md`: added console classifications; corrected python-module count
  wording, wrapper/default backend details, Vega Gym mapping, live robot/task registration,
  singleton sharing boundaries, sim ambiguity, renderer precedence/usability, import side effects,
  configuration flows, and H2/G1 ownership.
- `02_dependency_graph.md`: corrected edge count/fan-in and relative imports; distinguished all-import
  from eager SCCs; corrected dependency declarations/documentation, side effects, mutable metadata,
  provenance implications, machine artifacts, and overstatements in O-4/O-5/O-8/O-10/O-11/O-14.
- `generated/module_import_graph.json` and `generated/module_inventory.json`: corrected sibling
  relative imports and regenerated normalized internal edges/fan centrality. Package graph artifacts
  remain at 81 cross-bucket edges and require no data change.

No production-code correction was made.

## Final architecture facts approved for study

1. SIMPLE has 306 Python files but 302 conventional module paths; there are 28 graph buckets and 28
   valid package directories, but those sets differ (leaf modules replace nested packages in the graph buckets).
2. `import simple` registers no envs. `import simple.envs` executes all 92 Gym registrations and
   eagerly pulls almost the entire registration catalogue.
3. There are 92 Task declarations but 91 normally live Task UIDs; Vega-find is the missing live UID
   despite having a Gym ID.
4. There are 9 Robot declarations and 8 live robots when optional `gear_sonic` is unavailable.
5. TaskRegistry and RobotRegistry inherit the same two dicts from RegistryMixin. AssetManager and
   SceneManager are separate factories.
6. Registry `make` returns one process-cached instance per shared UID; later constructor args are
   ignored, with no public cache reset.
7. Env/simulator/model/controller objects are not made singletons by Task caching. H2 shares Task
   fields but rebuilds robot/layout/controller; G1 also shares a mutable registry Robot.
8. Concrete Task metadata is mutable class state. H2's 2,200-step constant fixes its floor read-back
   symptom, while dual Gym/H2 episode limits remain.
9. MuJoCo is always the physics simulator. Visual backend dispatch uses raw substring matching;
   `isaac_genesis` allocates Isaac then asserts before Genesis.
10. Genesis renderer precedence is explicit > environment > raster. Raster and Nyx are supported
    current paths; raytracer and batch are recognized but not approved as working.
11. H2's Gym path is H2ManipulationEnv → cached H2OpenCNCDoorTask → direct H2/MC70 layout → per-env
    simulators/controller → CLI-owned H2DoorAgent → LeRobot wrapper.
12. Representative G1 uses LocoManipulationEnv, registry-cached G1Wholebody with AMO, and the default
    CuRoboPlanner/MotionPlannerAgent path.
13. The corrected all-import graph has 306 file nodes, 2,106 edges, two module SCCs and two bucket
    SCCs; the eager-filtered graph has no non-trivial SCC.
14. The installed `control` command is broken because its target symbol is missing; the other nine
    symbols exist but their clean launch paths depend on optional/undeclared stacks.
15. The local fork newly owns Genesis/H2/MC70/planning/door work and substantially modifies inherited
    core, env, engine, DR, robot, datagen, and G1-task code.

With these corrections, Phase 1 is safe to use as architecture study material, subject to its
explicit static-analysis and unverified-heavy-backend boundaries.
