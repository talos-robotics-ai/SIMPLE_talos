# 04 — G1 whole-body task: class structure and control path

**Scope.** One concrete environment, traced end to end:

```
simple/G1WholebodyPickNPlaceMP-v0
    task  = g1_wholebody_pick_n_place_mp   (G1WholebodyPickNPlaceMP)
    robot = g1_wholebody                   (G1Wholebody, Dex3 hands)
    env   = LocoManipulationEnv
```

from `gym.make(...)` down to the value written into `mjData.ctrl`. Every class shown
exists in the repository; every claim cites `path:line`. Read
[`01_entrypoints_and_registries.md`](01_entrypoints_and_registries.md) first if you need the
registry mechanics.

**Documents in this set:** [00 repo map](00_repo_map.md) · [01 entrypoints](01_entrypoints_and_registries.md)
· [02 dependency graph](02_dependency_graph.md) · [03 phase-1 review](03_phase1_review.md) · **04 (this file)**

---

## 1. The five layers

Everything below is one of these five, and the layers only ever talk downward.

```mermaid
graph TD
  A["<b>Gym layer</b><br/>LerobotRecorder → LocoManipulationEnv → BaseDualSim<br/><i>owns: simulators, the step loop</i>"]
  B["<b>Task layer</b><br/>G1WholebodyPickNPlaceMP → Task<br/><i>owns: what the scene is, what success is, decompose()</i>"]
  C["<b>Scene layer</b><br/>DRManager + Randomizers → Layout + Actors<br/><i>owns: the sampled world for this episode</i>"]
  D["<b>Agent layer</b><br/>MotionPlannerAgent + CuRoboPlanner → ActionCmd queue<br/><i>owns: how the demo is produced</i>"]
  E["<b>Robot layer</b><br/>G1Wholebody + WholeBodyEEFController + AMO_Policy<br/><i>owns: joints → actuator values</i>"]
  F["<b>Physics</b><br/>MujocoSimulator → mjModel / mjData"]

  A --> B
  A --> D
  B --> C
  D --> B
  D --> E
  A --> F
  E --> F
```

The load-bearing asymmetry: **the agent produces `ActionCmd`s, the robot interprets them.**
Nothing between them knows what a joint is.

---

## 2. Construction — env, task, robot

`gym.make` resolves the `EnvSpec` registered in [`envs/__init__.py`](../../src/simple/envs/__init__.py)
and constructs `LocoManipulationEnv`, which forwards every kwarg to `BaseDualSim`.

```mermaid
classDiagram
  class GymEnv["gymnasium.Env"] {
    <<external>>
    +action_space
    +observation_space
    +reset()
    +step(action)
  }

  class BaseDualSim {
    +Task task
    +str sim_mode
    +MujocoSimulator mujoco
    +IsaacSimSimulator|None isaac
    +GenesisSimulator|None genesis
    +__init__(task, sim_mode, headless, webrtc)
    +visual_sim() Simulator|None
    +close()
  }

  class LocoManipulationEnv {
    -bool _success
    +reset(seed, options)
    +step(action) tuple
    +render()
    -_get_obs() dict
    -_get_info() dict
    -_render_frame() dict
  }

  class TaskRegistry {
    <<registry>>
    +register(uid)$
    +make(uid, **kw)$ Task
  }

  class RobotRegistry {
    <<registry>>
    +register(uid)$
    +make(uid, **kw)$ Robot
  }

  class Task {
    <<abstract>>
    +str uid
    +str label
    +dict metadata
    +dict robot_cfg
    +dict~SensorCfg~ sensor_cfgs
    +dict~RandomizerCfg~ dr_cfgs
    +DRManager dr
    +Robot robot
    +layout()* Layout
    +instruction()* str
    +action_space()* Space
    +observation_space() Space
    +reset(seed, options)
    +state_dict() dict
    +check_success(info) bool
    +compute_reward(info) float
    +decompose() list~SubtaskSpec~
    +preload_objects() list~Actor~
  }

  class G1WholebodyPickNPlaceMP {
    +uid = "g1_wholebody_pick_n_place_mp"
    +robot_cfg = dict(uid="g1_wholebody")
    +metadata: need_gravity=True, physics_dt=0.002, render_hz=30
    +sensor_cfgs: front_stereo, wrist, wrist_left, head_stereo, side_left
    +dr_cfgs: language, target, distractors, spatial, camera, scene, lighting, material
    +reset(seed, options)
    +check_success(info) bool
    +decompose() list~SubtaskSpec~
  }

  GymEnv <|-- BaseDualSim
  BaseDualSim <|-- LocoManipulationEnv
  Task <|-- G1WholebodyPickNPlaceMP
  BaseDualSim --> TaskRegistry : make(uid)
  TaskRegistry ..> G1WholebodyPickNPlaceMP : constructs
  G1WholebodyPickNPlaceMP --> RobotRegistry : make(uid="g1_wholebody")
  BaseDualSim *-- Task
```

Ordering that matters, in `BaseDualSim.__init__`
([`base_dual_env.py:60-117`](../../src/simple/envs/base_dual_env.py#L60-L117)):

1. `genesis_renderer` / `genesis_logging_level` are **popped** from kwargs so they never reach the task.
2. `TaskRegistry.make(task_uid, **kwargs)` — the task constructor runs here, and it is the task that
   calls `RobotRegistry.make(uid="g1_wholebody")` ([`g1_wholebody_pick_n_place_mp.py:221`](../../src/simple/tasks/g1_wholebody_pick_n_place_mp.py#L221)).
3. The visual backend (Isaac **or** Genesis, never both — asserted at [`base_dual_env.py:97`](../../src/simple/envs/base_dual_env.py#L97)).
4. `MujocoSimulator(task, headless=...)` — reads `render_hz` / `physics_dt` / `need_gravity` off `task.metadata`.
5. `action_space` / `observation_space` are copied off the task.

> **Both registries are singleton caches** ([`core/registry.py:29-34`](../../src/simple/core/registry.py#L29-L34)):
> `make()` constructs on first call and returns the cached instance forever after, *ignoring later
> kwargs*. A second `gym.make` in the same process gets the first call's task and robot. Note also
> that `BaseDualSim.__init__` calls `TaskRegistry.make` twice ([:84](../../src/simple/envs/base_dual_env.py#L84)
> and [:115](../../src/simple/envs/base_dual_env.py#L115)); the cache makes the second call a no-op.

Constructing `G1Wholebody` is **not** cheap — its `__init__` builds an `AMO_Policy`, which loads a
TorchScript checkpoint onto CUDA ([`g1_wholebody.py:120-123`](../../src/simple/robots/g1_wholebody.py#L120-L123)).

---

## 3. Scene description — DR and Layout

The task declares *configs*; `DRManager` turns them into *randomizers*; `Task.reset()` runs them in a
fixed order and the result is a `Layout`.

```mermaid
classDiagram
  class RandomizerCfg {
    <<protocol>>
    +Type~Randomizer~ randmizer_class
    +build() Randomizer
    +to_dict() dict
  }

  class Randomizer {
    +int|None seed
    +RandomizerCfg cfg
    -Any _inner_state
    +__call__(split, ...) Any
    +state_dict() dict
    +load_state_dict(d)
  }

  class DRManager {
    +dict~Randomizer~ randomizers
    -int _dr_level
    +level
    +set_level(dr_level)
    +get_randomizer(name) Randomizer|None
    +state_dict() dict
    +load_state_dict(d, dr_level)
    +reset(seed)
  }

  class TabletopGraspDRManager {
    +set_level(dr_level)
    +random_layout(robot, sensor_cfgs, split) Layout
    +replicate_env(robot, sensor_cfgs, cfg, split) Layout
    +random_place_objects(split)
  }

  class Layout {
    +dict~Actor~ actors
    +list~Light~ lights
    +dict~CameraEntity~ cameras
    +Scene scene
    +add_robot(robot)
    +add_object(name, asset)
    +add_articulated_object(name, asset)
    +add_primitive(name, actor)
    +add_light(light)
    +add_camera(cam_id, cam_cfg)
    +to_dict() dict
  }

  class Actor {
    +str uid
    +Pose pose
    +to_dict() dict
  }
  class RobotActor { +Robot robot }
  class ObjectActor { +Asset asset }
  class ArticulatedObjectActor { +ArticulatedAsset asset }
  class CameraEntity { +CameraCfg cfg\n+Pose pose }
  class Light { +str type\n+light_intensity\n+light_color_temperature }

  class SceneDR
  class TargetDR
  class DistractorDR
  class SpatialDR
  class LightingDR
  class CameraDR
  class MaterialDR
  class LanguageDR

  RandomizerCfg ..> Randomizer : build()
  Randomizer <|-- SceneDR
  Randomizer <|-- TargetDR
  Randomizer <|-- DistractorDR
  Randomizer <|-- SpatialDR
  Randomizer <|-- LightingDR
  Randomizer <|-- CameraDR
  Randomizer <|-- MaterialDR
  Randomizer <|-- LanguageDR
  DRManager <|-- TabletopGraspDRManager
  DRManager o-- Randomizer
  Actor <|-- RobotActor
  Actor <|-- ObjectActor
  Actor <|-- ArticulatedObjectActor
  Layout o-- Actor
  Layout o-- CameraEntity
  Layout o-- Light
  TabletopGraspDRManager ..> Layout : populates
```

`Task.reset()` ([`core/task.py:135-249`](../../src/simple/core/task.py#L135-L249)) is the fixed pipeline —
**scene → container → target → distractors → articulated → spatial → lighting → camera → material** —
and it is what makes a task reproducible: `options["state_dict"]` short-circuits sampling into
`dr.load_state_dict()`. Camera *configs* come from `task.sensor_cfgs`; where a camera *rides* comes
from `robot.camera_mounts` ([`core/robot.py:22-45`](../../src/simple/core/robot.py#L22-L45)).

---

## 4. Demonstration synthesis — agent and planner

The task says *what* the demonstration is (`decompose()`); the agent and planner work out *how*.

```mermaid
classDiagram
  class BaseAgent {
    <<abstract>>
    +Robot robot
    +get_action(observation, instruction)*
    +reset()
  }

  class PrimitiveAgent {
    -deque _action_queue
    +queue_action(cmd)
    +queue_loco_command(command, **kw)
    +queue_move_qpos(target_qpos, **kw)
    +queue_move_qpos_with_eef(target_qpos, eef_state, **kw)
    +queue_follow_path(path, **kw)
    +queue_open_gripper(**kw)
    +queue_close_gripper(**kw)
    +get_action(obs, instruction) ActionCmd
  }

  class MotionPlannerAgent {
    +Task task
    +MotionPlanner planner
    -int _subtask_index
    -_last_traj_qpos
    +synthesize() bool|"phase_break"
    +reset()
  }

  class MotionPlanner { <<abstract>> }

  class CuRoboPlanner {
    +batch_plan_for_approach(goal_poses)
    +batch_plan_for_approach_bodex(...)
    +batch_plan_for_move(goal_poses, ...)
    +batch_plan_for_move_bodex(...)
    +batch_plan_for_pregrasp(...)
    +batch_plan_for_lift(...)
    +batch_plan_for_retreat_bodex(...)
    +create_collision_world_cfg(layout)
    +reinit(robot)
  }

  class SubtaskSpec {
    +str name
    +dict meta
  }
  class StandSpec
  class WalkSpec
  class TurnSpec
  class HeightAdjustSpec
  class GraspObjectSpec
  class LiftSpec
  class LowerSpec
  class RetreatSpec
  class MoveEEFToPoseSpec
  class OpenGripperSpec
  class CloseGripperSpec
  class PhaseBreakSpec

  class ActionCmd {
    +str type
    +dict parameters
    +__getitem__(key)
  }

  BaseAgent <|-- PrimitiveAgent
  PrimitiveAgent <|-- MotionPlannerAgent
  MotionPlanner <|-- CuRoboPlanner
  MotionPlannerAgent --> CuRoboPlanner : plans with
  MotionPlannerAgent --> Task : decompose()
  SubtaskSpec <|-- StandSpec
  SubtaskSpec <|-- WalkSpec
  SubtaskSpec <|-- TurnSpec
  SubtaskSpec <|-- HeightAdjustSpec
  SubtaskSpec <|-- GraspObjectSpec
  SubtaskSpec <|-- LiftSpec
  SubtaskSpec <|-- LowerSpec
  SubtaskSpec <|-- RetreatSpec
  SubtaskSpec <|-- MoveEEFToPoseSpec
  SubtaskSpec <|-- OpenGripperSpec
  SubtaskSpec <|-- CloseGripperSpec
  SubtaskSpec <|-- PhaseBreakSpec
  MotionPlannerAgent ..> SubtaskSpec : consumes
  PrimitiveAgent *-- ActionCmd : queues
```

`synthesize()` ([`agents/mp.py:64-600`](../../src/simple/agents/mp.py#L64)) is one big dispatch over
spec type. Two families come out of it:

| Spec | Planner call | Queued as |
|---|---|---|
| `GraspObjectSpec`, `MoveEEFToPoseSpec`, `LiftSpec`, `LowerSpec`, `RetreatSpec` | cuRobo `batch_plan_for_*` | `move_qpos` / `move_qpos_with_eef`, one `ActionCmd` **per trajectory waypoint** |
| `OpenGripperSpec`, `CloseGripperSpec` | — | `open_eef` / `close_eef` ×10 |
| `StandSpec`, `WalkSpec`, `TurnSpec`, `HeightAdjustSpec` | — | `loco_command` with `[vx, yaw, vy, d_height, torso_yaw, torso_pitch, torso_roll, turning_flag]` |
| `PhaseBreakSpec` | — | returns `"phase_break"`; the CLI replans after executing the queue so far |

`hand_uid` on a spec re-targets the planner mid-episode: `robot.update_ee_link(hand_uid)` rewrites
`robot_cfg["kinematics"]["ee_link"]` and `planner.reinit(robot)` rebuilds the cuRobo stack
([`agents/mp.py:88-98`](../../src/simple/agents/mp.py#L88-L98)).

Note that **`decompose()` has exactly one live consumer**: `MotionPlannerAgent.synthesize`
([`agents/mp.py:71`](../../src/simple/agents/mp.py#L71)). The only other call site,
`DataGenAgent.synthesize` ([`agents/datagen_agent.py:37`](../../src/simple/agents/datagen_agent.py#L37)),
is dead — its module imports `simple.datagen.solver`, which does not exist, and nothing references it.
So the subtask vocabulary *is* the contract between a task and the shared planner: a task that does not
implement `decompose()` cannot use `MotionPlannerAgent` at all.

---

## 5. Low-level control — where torque comes from

This is the layer the other diagrams hide. Three joint groups, three different control paths.

```mermaid
classDiagram
  class Robot {
    +str uid
    +int dof
    +str mjcf_path
    +str usd_path
    +list joint_names
    +dict init_joint_states
    +dict~CameraMount~ camera_mounts
    +fk(qpos)
    +ik(p, q)
    +reset()
  }

  class Controllable {
    +ControllerCfg controller_cfg
    +dict actuators
    +dict joint_limits
    +controller() Controller
    +setup_control(mjData, mjModel)*
    +apply_action(action_cmd)*
    +get_actuators_action() dict
  }

  class CuRoboMixin {
    -_kin_model
    -_ik_solver
    +kin_model
    +fk(qpos)
    +ik(p, q, current_joint)
    +get_link_pose(link, qpos)
    +planning_init_joint_states(n)
  }

  class G1Wholebody {
    +uid = "g1_wholebody"
    +dof = 31
    +wholebody_dof = 43
    +AMO_Policy amo_policy
    +ndarray stiffness[43]
    +ndarray damping[43]
    +ndarray torque_limits[43]
    +list command
    +ndarray pd_target
    +dict target_hand_qpos
    +list target_waist_qpos
    +setup_control(mjData, mjModel)
    +apply_action(action_cmd)
    +step(command, replay, eval)
    +pd_control(tq, q, kp, dq, kd, lim)
    +hand_target_qpos() dict
    +get_robot_qpos() dict
  }

  class Controller {
    <<abstract>>
    +ControllerCfg cfg
    +action_space() Space
    +set_initial_qpos(actuators, joints)*
  }

  class WholeBodyEEFController {
    +PDJointPosController left_leg
    +PDJointPosController right_leg
    +PDJointPosController waist
    +PDJointPosController left_arm
    +PDJointPosController right_arm
    +DexHandEEFController left_eef
    +DexHandEEFController right_eef
    +action_space() Dict
    +set_initial_qpos(actuators, joints)
  }

  class PDJointPosController {
    +int dof
    +action_space() Box
    +set_initial_qpos(actuators, joints)
  }

  class DexHandEEFController {
    +action_space() Box
    +open_gripper(actuators)
    +close_gripper(actuators)
    +set_initial_qpos(actuators, joints)
  }

  class AMO_Policy {
    +list output_joint_names[15]
    +list arm_input_joint_names[8]
    +ndarray default_dof_pos
    +ndarray obs_prop
    +policy_jit
    +get_observation(joints, actuators, mjdata, cmd)
    +get_action(joints, actuators, mjdata, cmd) tuple
    +get_eval_action(...) tuple
  }

  class MujocoSimulator {
    +mjModel
    +mjData
    +bool need_gravity
    +update_layout(**kw)
    +apply_action(action_cmd)
    +step(render) dict|None
    +render() dict
  }

  Robot <|-- G1Wholebody
  Controllable <|-- G1Wholebody
  CuRoboMixin <|-- G1Wholebody
  Controller <|-- WholeBodyEEFController
  Controller <|-- PDJointPosController
  Controller <|-- DexHandEEFController
  WholeBodyEEFController *-- PDJointPosController : legs, waist, arms
  WholeBodyEEFController *-- DexHandEEFController : left_eef, right_eef
  G1Wholebody *-- WholeBodyEEFController
  G1Wholebody *-- AMO_Policy
  MujocoSimulator --> G1Wholebody : apply_action() / step()
  G1Wholebody --> MujocoSimulator : writes mjData.ctrl
```

### 5.1 The three paths

MJCF actuator types, from
[`g1_29dof_wholebody_dex3.xml:434-500`](../../data/robots/g1/g1_29dof_wholebody_dex3.xml#L434):

| Joint group | n | MJCF actuator | `ctrl` means | Who computes it | Rate |
|---|---:|---|---|---|---|
| legs (12) + waist (3) | 15 | `<motor>` | **torque** | `AMO_Policy` → `pd_control()` in `G1Wholebody.step` | every physics step (10× per env step) |
| arms | 14 | `<position>` kp=1000 kv=10 | **position target** | planner waypoint, written straight through in `apply_action` | once per env step |
| Dex3 hands | 14 | `<motor>` | **torque** | Python-side `pd_control()` in `apply_action` | once per env step |

So "whole-body control" is really *two* controllers running at different rates against the same
`mjData`: a learned balance/locomotion policy owning 15 torque joints in an inner loop, and an
open-loop planner trajectory owning 28 arm/hand joints at the outer rate.

### 5.2 What `WholeBodyEEFController` actually does

It is a **descriptor**, not a control loop. It contributes exactly three things:

- `set_initial_qpos()` at `setup_control` time ([`g1_wholebody.py:225`](../../src/simple/robots/g1_wholebody.py#L225))
- `action_space` — a `spaces.Dict` of seven sub-spaces, which is what `LerobotRecorder` sizes the
  dataset from ([`envs/lerobot.py:101`](../../src/simple/envs/lerobot.py#L101))
- `left_eef` / `right_eef`, whose `open_gripper()` / `close_gripper()` are the only sub-controller
  methods called at runtime ([`g1_wholebody.py:403-432`](../../src/simple/robots/g1_wholebody.py#L403-L432))

Its `left_leg` / `right_leg` / `waist` / `left_arm` / `right_arm` `PDJointPosController`s are **never
invoked during a step**. `Controller.apply_action` is a `NotImplementedError` stub
([`core/controller.py:46`](../../src/simple/core/controller.py#L46)); `G1Wholebody.apply_action`
writes `self.actuators[...].ctrl` directly instead.

Two consequences worth knowing before you trust the diagram:

- `DexHandEEFController.close_gripper` writes `cfg.close_qpos` — values authored as *joint angles* —
  into hand actuators that MuJoCo interprets as *torque* ([`eef.py:119-122`](../../src/simple/robots/controllers/eef.py#L119-L122)).
  `open_gripper` writes `0.0`, i.e. zero torque, not "open position".
- `PDJointPosController._get_joint_limits` returns a hard-coded `[-1, 1]` per DoF
  ([`qpos.py:64-77`](../../src/simple/robots/controllers/qpos.py#L64-L77)), so the recorded
  `action_space` bounds are placeholders, not the robot's real limits.

---

## 6. Runtime sequence

### 6.1 Construction and reset

```mermaid
sequenceDiagram
  autonumber
  participant CLI as cli/datagen.py
  participant Gym as gym.make
  participant Env as LocoManipulationEnv
  participant TR as TaskRegistry
  participant Task as G1WholebodyPickNPlaceMP
  participant RR as RobotRegistry
  participant Rob as G1Wholebody
  participant MJ as MujocoSimulator
  participant Ag as MotionPlannerAgent

  CLI->>Gym: make("simple/G1WholebodyPickNPlaceMP-v0", ...)
  Gym->>Env: __init__(task="g1_wholebody_pick_n_place_mp", sim_mode, ...)
  Env->>TR: make(uid, **kwargs)
  TR->>Task: __init__()
  Task->>RR: make(uid="g1_wholebody")
  RR->>Rob: __init__()  → AMO_Policy loads TorchScript on CUDA
  Task->>Task: TabletopGraspDRManager(level, **dr_cfgs)
  Env->>MJ: MujocoSimulator(task, headless)
  CLI->>Ag: MotionPlannerAgent(task, CuRoboPlanner(robot=task.robot))

  CLI->>Env: reset(seed, options)
  Env->>Task: reset(seed, options)
  Task->>Task: DR pipeline → Layout (scene, target, distractors, spatial, lights, cameras, materials)
  Task->>Rob: reset()  → new AMO_Policy
  Env->>MJ: update_layout()
  MJ->>MJ: _setup_scene builds robot/objects/cameras, sets timestep, compiles mjModel/mjData
  MJ->>Rob: setup_control(mjData, mjModel)
  Rob->>Rob: bind joints/actuators by name, then controller.set_initial_qpos()
  Env->>MJ: step(render=False)

  CLI->>Ag: synthesize()
  Ag->>Task: decompose() → [StandSpec, PhaseBreak, GraspObject, Lift, Turn, Walk, ...]
  Ag->>Ag: cuRobo plans, then queues ActionCmds into _action_queue
```

### 6.2 One environment step

```mermaid
sequenceDiagram
  autonumber
  participant Ag as MotionPlannerAgent
  participant Env as LocoManipulationEnv
  participant MJ as MujocoSimulator
  participant Rob as G1Wholebody
  participant AMO as AMO_Policy
  participant Phys as mjData

  Ag->>Env: get_action() → ActionCmd(type, parameters)
  Env->>MJ: apply_action(cmd)
  MJ->>Rob: apply_action(cmd)

  alt type == "loco_command"
    Rob->>Rob: self.command = [vx, yaw, vy, d_height, torso rpy, flag]
  else type contains "move_qpos" / "open_eef" / "close_eef"
    Rob->>Rob: target_waist_qpos ← waist entries (overrides the policy later)
    Rob->>Phys: arms: ctrl = target_qpos[j]          (position actuator)
    Rob->>Phys: hands: ctrl = pd_control(...)        (torque actuator)
  end

  Env->>MJ: step(render=False)
  Note over MJ: need_gravity == True for whole-body tasks
  MJ->>Rob: step(self.command, replay, eval)
  Rob->>AMO: get_action(joints, actuators, mjdata, command)
  AMO-->>Rob: pd_target[15], output_joint_names[15]
  Rob->>Rob: pd_target[12:15] ← target_waist_qpos (if set)
  loop 10 times
    Rob->>Phys: legs+waist ctrl = pd_control(pd_target, qpos, kp, qvel, kd, τ_lim)
    Rob->>Phys: mj_step(nstep=1)
  end
  MJ->>MJ: render_step += 1, sync layout actor poses from mjData
  Env->>Env: _get_obs() (qpos + rendered frames), _get_info()
  Env->>Env: reward = task.compute_reward(info), terminated = task.check_success(info)
```

### 6.3 The two stepping modes

`MujocoSimulator.step` branches on `task.metadata["need_gravity"]`
([`engines/mujoco.py:102-115`](../../src/simple/engines/mujoco.py#L102-L115)):

| | `need_gravity: False` (fixed-base / tabletop) | `need_gravity: True` (whole-body) |
|---|---|---|
| gravity | zeroed at compile ([`mujoco.py:256`](../../src/simple/engines/mujoco.py#L256)) | `(0, 0, -9.81)` |
| who steps physics | the simulator: `mj_step(nstep=n)` with `n` derived from `render_hz` | **the robot**: `G1Wholebody.step()` runs its own `mj_step` loop |
| physics advanced per env step | exactly `1/render_hz` seconds | `10 × physics_dt` = **0.02 s** ([`g1_wholebody.py:277-285`](../../src/simple/robots/g1_wholebody.py#L277-L285)) |

Worth flagging while reading the diagram: in the whole-body branch `render_hz` no longer governs how
much simulated time an env step covers. With `physics_dt = 0.002` and the hard-coded `range(10)`, one
env step is 0.02 s (50 Hz) while the recorder writes the dataset at `render_hz = 30`. The `10` matches
the AMO policy's own control dt, which is likewise hard-coded ([`AMO_Policy.py:341`](../../src/simple/robots/policy/AMO_Policy.py#L341)).

---

## 7. Recording

```mermaid
classDiagram
  class LerobotRecorder {
    +Task task
    +Robot robot
    +LeRobotDataset dataset
    +dict _recording_observation_indices
    +reset(seed, options)
    +step(action)
    +save_episode()
    +clear_episode_buffer()
  }
  class GymWrapper["gymnasium.Wrapper"] { <<external>> }

  GymWrapper <|-- LerobotRecorder
  LerobotRecorder --> LocoManipulationEnv : wraps
  LerobotRecorder --> WholeBodyEEFController : action_space → feature shape
  LerobotRecorder --> AMO_Policy : obs_prop, output_torque, command
```

The recorder branches on **robot protocols**, not on task identity
([`envs/lerobot.py:219-275`](../../src/simple/envs/lerobot.py#L219-L275)):

- `isinstance(robot, Humanoid)` → the action row is every actuator's live `ctrl`, in `robot.joint_names`
  order, rather than the `ActionCmd`'s `target_qpos`.
- `isinstance(robot, Wholebody)` (i.e. the robot declares `wholebody_dof`) → the first 15 entries are
  overwritten with `robot.pd_target` (the AMO targets) and the last 14 with `robot.hand_target_qpos()`,
  and three extra `observation.amo_policy_*` features are recorded.

So for a whole-body G1, **the recorded action is not the action the agent emitted** — it is the AMO
policy's leg/waist targets plus the hand targets, reconstructed after the step.

---

## 8. Symbol index

| Symbol | Location |
|---|---|
| `BaseDualSim` | [`envs/base_dual_env.py:33`](../../src/simple/envs/base_dual_env.py#L33) |
| `LocoManipulationEnv` | [`envs/loco_manipulation.py:25`](../../src/simple/envs/loco_manipulation.py#L25) |
| Gym registration | [`envs/__init__.py`](../../src/simple/envs/__init__.py) |
| `Task` | [`core/task.py:36`](../../src/simple/core/task.py#L36) |
| `Task.reset` (DR pipeline) | [`core/task.py:135`](../../src/simple/core/task.py#L135) |
| `G1WholebodyPickNPlaceMP` | [`tasks/g1_wholebody_pick_n_place_mp.py:39`](../../src/simple/tasks/g1_wholebody_pick_n_place_mp.py#L39) |
| `…decompose()` | [`tasks/g1_wholebody_pick_n_place_mp.py:372`](../../src/simple/tasks/g1_wholebody_pick_n_place_mp.py#L372) |
| `RegistryMixin` | [`core/registry.py:14`](../../src/simple/core/registry.py#L14) |
| `DRManager` / `TabletopGraspDRManager` | [`dr/manager.py:30`](../../src/simple/dr/manager.py#L30) / [`:127`](../../src/simple/dr/manager.py#L127) |
| `Randomizer` / `RandomizerCfg` | [`core/randomizer.py:15`](../../src/simple/core/randomizer.py#L15) |
| `Layout` | [`core/layout.py:32`](../../src/simple/core/layout.py#L32) |
| `Actor` / `RobotActor` / `ObjectActor` | [`core/actor.py:58`](../../src/simple/core/actor.py#L58) / [`:142`](../../src/simple/core/actor.py#L142) / [`:116`](../../src/simple/core/actor.py#L116) |
| `BaseAgent` | [`agents/base_agent.py:34`](../../src/simple/agents/base_agent.py#L34) |
| `PrimitiveAgent` | [`agents/primitive_agent.py:37`](../../src/simple/agents/primitive_agent.py#L37) |
| `MotionPlannerAgent` | [`agents/mp.py:45`](../../src/simple/agents/mp.py#L45) |
| `CuRoboPlanner` | [`mp/curobo.py:48`](../../src/simple/mp/curobo.py#L48) |
| `SubtaskSpec` family | [`datagen/subtask_spec.py`](../../src/simple/datagen/subtask_spec.py) |
| `ActionCmd` | [`core/action.py:13`](../../src/simple/core/action.py#L13) |
| `Robot` / `CameraMount` | [`core/robot.py:46`](../../src/simple/core/robot.py#L46) / [`:22`](../../src/simple/core/robot.py#L22) |
| `Controllable`, `Humanoid`, `Wholebody` | [`robots/protocols.py`](../../src/simple/robots/protocols.py) |
| `CuRoboMixin` | [`robots/mixin.py:32`](../../src/simple/robots/mixin.py#L32) |
| `G1Wholebody` | [`robots/g1_wholebody.py:41`](../../src/simple/robots/g1_wholebody.py#L41) |
| `…setup_control` / `apply_action` / `step` | [`:214`](../../src/simple/robots/g1_wholebody.py#L214) / [`:305`](../../src/simple/robots/g1_wholebody.py#L305) / [`:265`](../../src/simple/robots/g1_wholebody.py#L265) |
| `Controller` / `ControllerCfg` | [`core/controller.py:13`](../../src/simple/core/controller.py#L13) |
| `WholeBodyEEFController` | [`robots/controllers/combo.py:292`](../../src/simple/robots/controllers/combo.py#L292) |
| `PDJointPosController` | [`robots/controllers/qpos.py:17`](../../src/simple/robots/controllers/qpos.py#L17) |
| `DexHandEEFController` | [`robots/controllers/eef.py:84`](../../src/simple/robots/controllers/eef.py#L84) |
| `AMO_Policy` | [`robots/policy/AMO_Policy.py:37`](../../src/simple/robots/policy/AMO_Policy.py#L37) |
| `MujocoSimulator` | [`engines/mujoco.py:69`](../../src/simple/engines/mujoco.py#L69) |
| `LerobotRecorder` | [`envs/lerobot.py`](../../src/simple/envs/lerobot.py) |
