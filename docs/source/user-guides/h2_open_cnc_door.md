# H2 opens the MC70 door

The first task that uses both vendored embodiments together: the H2 grasps the MC70's
handle and slides the door open. The door is **passive** — it moves because the closed hand
drags it, not because anything commands it.

```text
H2OpenCNCDoorTask              scene: H2Inspire + MC70Asset, placement, camera
  └── H2DoorOpeningController  phases, control law, grasp, success
        └── plan_opening       CasADi / IPOPT trajectory optimization
              └── MuJoCo       the only physics authority
```

## Running it

Normal path — record a dataset through the standard SIMPLE pipeline:

```bash
MUJOCO_GL=egl python -m simple.cli.datagen simple/H2OpenCNCDoorMP-v0 \
  --sim-mode=mujoco_genesis --genesis-renderer=nyx \
  --headless --no-webrtc --render-hz=30 --num-episodes=1 --dr-level=0 \
  --save-dir=data/datagen_h2_cnc
```

`--genesis-renderer=raster` works identically. In code:

```python
import gymnasium as gym, simple.envs
from simple.tasks.h2_open_cnc_door import H2DoorAgent

env = gym.make("simple/H2OpenCNCDoorMP-v0", sim_mode="mujoco_genesis", headless=True)
obs, info = env.reset(seed=0)
agent = H2DoorAgent(env.unwrapped.task, env=env.unwrapped)
```

Diagnostics and tests:

```bash
MUJOCO_GL=egl python scripts/h2_door_check.py --no-genesis          # MuJoCo only
MUJOCO_GL=egl python scripts/h2_door_check.py --renderer=raster
MUJOCO_GL=egl pytest scripts/tests/test_h2_open_cnc_door.py scripts/tests/test_h2_door_env.py -v
```

## The environment

`simple/H2OpenCNCDoorMP-v0` → `H2ManipulationEnv`, a generic fixed-base H2 manipulation
environment. It owns MuJoCo, the visual backend, the cameras and the Gym contract; it
knows nothing about doors. What makes it different from `LocoManipulationEnv` is the
**substep loop**: one environment step is a batch of physics steps and the task's control
law is re-evaluated for every one of them, so commands that are a function of simulation
time do not depend on the batch size.

A task opts into that by exposing `make_controller(model, data)`; anything with a
`substep()` works. The datagen CLI likewise asks the task for its agent via `agent_cls`
instead of always building a cuRobo motion planner.

**Termination.** `terminated=True` when the physical door passes the threshold;
`truncated=True` on an unrecoverable task failure or on the step budget. The task's
declared `max_episode_steps` is a **floor**, so a generic caller default (the CLI's is
1000) cannot cut a valid ~971-step episode short.

**Seeding.** `reset(seed=N)` seeds Python, NumPy and torch. At `dr_level=0` there are no
randomizers, so the scene and Cartesian pregrasp target are nominal for every seed.
MotionGen uses a fixed planning seed; episode variation comes from task geometry rather
than unrelated solver randomness.

## Phases

> **Temporary visual-debug mode is enabled in the task source.**
> `DEBUG_FORCE_COMPLETE_EPISODE = True` bypasses failed probe/grasp gates, forces finger
> closure when palm acquisition fails, and marks a terminal rollout recordable so LeRobot
> retains its MP4. These rollouts are not valid demonstrations; restore the flag to
> `False` before producing training or evaluation data.

| Phase | What happens |
| --- | --- |
| `INITIALIZE` | the Inspire hand first settles for 0.4 s in the open approach configuration; MotionGen receives that same locked-finger geometry and the live Cartesian target, and jointly solves reachability, collision-aware IK and trajectory optimization; the result is checked in MuJoCo and physically probed |
| `APPROACH` | the dense, collision-aware MotionGen trajectory is tracked with the hand open; at its endpoint the arm holds still while the fingers interpolate into the hook-shaped `PREGRASP_HAND` over the 0.5 s grasp delay |
| `GRASP` | with the fingers held in `PREGRASP_HAND`, empty-world/self-collision-aware IK aims the palm directly at the live handle centre; the complete CNC is excluded from this cuRobo stage, deeper unreachable waypoints truncate rather than reject the continuous plan, and MuJoCo contact freezes the measured arm pose before the six Inspire masters finish closing around the pinned bar |
| `OPTIMIZE_OPENING` | CasADi plans the whole opening from the **measured** grasped state |
| `EXECUTE_OPENING` | the optimized `q(t)` is tracked; the door is released and dragged open |
| `HOLD` | the final command is held while the plant settles |
| `DOOR_OPEN_SUCCESS` | the physical `door_slide` success is latched |
| `RELEASE` / `RETREAT` / `RETURN_HOME` | while the thumb disengages and the fingers open completely, the arm command blends continuously from the final opening target to its measured state; a zero-endpoint-velocity retreat then runs regardless of residual contact count, and the opening chain, hand and head return to their measured initial poses (with a separate 0.15 rad tolerance for the compliant hand) |
| `COMPLETE` / `FAILED` | cleanup completed, or an unrecoverable phase failed |

## The optimizer

`simple.planning.h2_door_opening.plan_opening` solves one NLP over the whole motion.

* **Decision variable** — `q ∈ R^(10 × 39)`: the 10-DoF opening chain (waist yaw/roll/pitch
  plus the seven right-arm joints) at 39 nodes.
* **Hard constraints** — node 0 equals the measured state; the palm position equals the
  handle line exactly at every later node; total tool rotation stays away from the
  180° blind spot of the skew residual; per-node joint boxes (raw at node 0, tightened by
  a 0.01 rad margin after); `|Δq| ≤ 0.12` per node; sphere-based self-collision between
  the torso and the right shoulder with a 0.04 m margin.
* **Objective** — weighted joint-step and acceleration norms (shoulders down-weighted to
  0.25), waist posture terms (yaw 0.1, roll and pitch 5.0), and a palm-orientation cost of
  5.0 split so that rotation *about the handle bar* is charged only 0.1 — the closed
  fingers can pivot around a vertical bar, so that axis is nearly free.
* **Solver** — IPOPT, `max_iter` 1000, `tol` 1e-7.

Symbolic FK is built directly from the vendored `h2_inspire_curobo.urdf`, so the optimizer,
cuRobo and MuJoCo all describe the same robot.

## Control law

Position targets only: the MotionGen approach and optimized opening `q(t)` are interpolated
at the current simulation time and written to the joints' position actuators, re-evaluated
**every physics step** so the trajectory the robot receives never depends on the batch size.
The model's own gains are used (waist 200, shoulder 90/60/20, elbow 60, wrists 4, hand 5),
scaled per phase against a baseline captured before anything touches them. Gravity is cancelled by writing
`qfrc_applied = qfrc_bias` on the ten chain DoFs — without it the wrists at kp 4 cannot hold
the arm up. Update rate is the physics rate, 500 Hz.

## Recording schema

| | |
| --- | --- |
| action | 16 — the 10 chain joints then the 6 right-hand masters (`ACTION_JOINTS`) |
| state | 44 — the 43 actuated joints then `door_slide` (`STATE_JOINTS`) |
| cameras | `external` (640×360) |
| info | `phase`, `door_position`, `door_target`, `door_reference`, `solver_success`, `grasp_contacts`, `tracking_error`, `success` |

The 12 mimic finger joints are never in the action vector; MuJoCo's equality constraints
drive them.

## Results

Requested 0.700 m of door travel, achieved **0.7114 m** (101.6 %), with the palm following
the planned handle line to a solver residual under 1e-6 m. Peak chain tracking error during
the pull is 0.209 rad, and 8–10 hand/door contacts are held throughout. MuJoCo↔Genesis sync
is 1.487e-06 m / 1.458e-04 deg in both renderers, with `scene.t = 0` — Genesis is never
stepped.

## Domain randomization

`dr_level=0` is the deterministic nominal task. `dr_level=1` adds a small, deliberately
conservative geometric/physical distribution, sampled from the episode RNG and expressed in
task frames rather than world coordinates:

| variable | frame | range |
| --- | --- | --- |
| longitudinal | nominal pelvis +X (toward the machine) | ±2 cm |
| lateral | nominal pelvis +Y (robot's left) | ±2 cm |
| yaw | about world Z | ±2° |
| grasp height | handle site +Z (the bar axis) | ±3 cm |
| pregrasp standoff | handle approach axis | 0.10 m ±1 cm |
| door frictionloss | — | 1.0 ±20 % |

At every DR level, `MotionGen.plan_single` receives the current joint state and the live
Cartesian palm target. Its internal IK establishes reachability while trajectory
optimization checks joint limits, self-collision and the MC70 collision world. The dense
result is replayed kinematically in MuJoCo and then in a physical scratch probe. The final
grasp is planned separately from the physical palm position reached by that approach. Its
raw direction is the full line from the measured palm pose to the live, height-randomized
centre of the bar, correcting both frontal and lateral pregrasp offsets. Sequential
warm-started IK waypoints retain the reached orientation and aim at zero geometric
clearance. The target is intentionally inside the bar: the complete CNC is absent from
this insertion solver, while robot self-collision remains active. If a deeper waypoint has
no IK, the deepest continuous valid prefix is executed instead of rejecting the grasp.
During this insertion the fingers remain exactly in `PREGRASP_HAND` and finger contacts do
not stop the arm. Contact is classified by geom ID because MuJoCo merges
the fixed Inspire links into the wrist body: only the `right_palm_force_sensor` collision
mesh touching either handle mesh pauses insertion. A 75 ms persistent palm contact freezes
the measured arm configuration and starts finger closure; a transient palm contact resumes
insertion at one quarter speed. If the deepest valid command settles without persistent
palm contact, closure starts from the measured pose and a separate fixed-orientation IK
target adds a 5 mm Cartesian follow-through toward the live handle point while the fingers
close. MuJoCo stops that extra advance at the first palm/handle contact or at the 2 mm
penetration guard; if the extra IK target is unavailable, closure falls back to the
measured pose. MC70 collision checking is disabled only for this intentional-contact
segment; robot self-collision and MuJoCo contact physics remain active.
The four fingers use the task's `grasp_strength` (nominally 0.50). Thumb closure is staged:
`thumb_1` reaches 1.00 strength during the first half of closure, while `thumb_2` starts at
25 % progress and reaches 0.90 strength at the end, so its two mimic-driven distal joints
curl only after the base is opposed. The whole grasp frame is neutral around the bar
(`PREGRASP_BAR_ANGLE = 0`), rotated -15 degrees from the poorly opposed checkpoint.
Release traverses the same continuous profile in reverse.
Incidental hand/panel contact is allowed, but a valid grasp requires persistent palm/handle
contact as well as multiple fingers on the handle. After closure, the structured gate also
measures penetration, palm/handle distance, waist attitude and door creep.

**`demo_valid` is separate from task success.** An episode can pass `door_slide ≥ 0.685 m`
and still be a poor demonstration; acceptance additionally requires the grasp held for
≥ 90 % of the pull, peak tracking < 0.40 rad, joint-limit saturation < 35 %, penetration
< 8 mm and a converged solver. Rejection reasons are recorded and aggregated by the
datagen CLI, which retries with a new seed under a finite budget:

```bash
python -m simple.cli.datagen simple/H2OpenCNCDoorMP-v0 --dr-level=1 \
  --num-episodes=20 --max-attempts=60 --seed=0 ...
```

## Known limitations

* **The handle is an intentional-contact exception in the MotionGen world.** The static
  machine and door panel use the MC70 collision meshes, while the two handle collision
  pieces are omitted so the open hand may reach its pregrasp. The resulting trajectory is
  still checked densely against the complete MuJoCo scene before its physical probe.
* **MotionGen is process-global**, like the G1 datagen planner. Its expensive CUDA stack is
  reused while the MC70 obstacle poses are updated for each episode.
* **No visual randomization** — one camera, flat MC70 materials, fixed lighting.
