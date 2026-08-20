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
randomizers, so the scene *and the pregrasp* are nominal for every seed — cuRobo's IK keeps
its own default seed there, because different IK seeds land in different null-space
branches and some of them do not grasp. Repeated resets agree to ~1e-5 rad on the pregrasp
and ~6e-6 m on the final door position; the residual is cuRobo's float32 GPU reduction,
not the seeding.

## Phases

| Phase | What happens |
| --- | --- |
| `INITIALIZE` | cuRobo IK for the pregrasp palm pose, derived from the live `door_handle_site` |
| `APPROACH` | timed blend from the initial pose to that solution, at full actuator gain |
| `GRASP` | the six Inspire master joints ramp to 90 % closure; the door is pinned shut |
| `OPTIMIZE_OPENING` | CasADi plans the whole opening from the **measured** grasped state |
| `EXECUTE_OPENING` | the optimized `q(t)` is tracked; the door is released and dragged open |
| `HOLD` | the final command is held while the plant settles |
| `SUCCESS` / `FAILED` | judged on the physical `door_slide` value |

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

Position targets only: the optimized `q(t)` is linearly interpolated at the current
simulation time and written to the joints' position actuators, re-evaluated **every physics
step** so the trajectory the robot receives never depends on the batch size. The model's own
gains are used (waist 200, shoulder 90/60/20, elbow 60, wrists 4, hand 5), scaled per phase
against a baseline captured before anything touches them. Gravity is cancelled by writing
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

At level ≥ 1 the pregrasp is no longer a single cuRobo branch. One `solve_single` call
returns 12 null-space branches; each is scored (distance from the validated posture, sweep
length from the start, wrist magnitude, joint-limit headroom), ranked, and screened by
flying the approach kinematically and checking for machine-body collisions and palm pose
error. After the physical closure a structured grasp gate measures contacts, distinct
digits, penetration, palm/handle distance, waist attitude and door creep.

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

* **No cleanup phases.** The reference implementation releases, retreats and returns home
  after the door is open; this port stops at `HOLD`, which is where the task's success is
  decided.
* **The approach is a timed joint blend to a cuRobo IK solution**, not a full cuRobo motion
  plan. It is validated by dense contact checking rather than by a planner.
* **cuRobo's IK is randomly seeded**, so the pregrasp solution can vary slightly between
  runs. The outcome does not: repeated runs reach the same final door position.
* **cuRobo's IK solver is stateful.** It is reused across episodes at level ≥ 1 (worth
  ~20 s each), which makes the returned branch depend on how many solves preceded it: two
  identical resets differ by 0.32 rad in the branch, and re-seeding torch does not reset
  it. A campaign is reproducible end to end (same seeds, same order, one process) but
  replaying one seed alone may pick a different branch — which is why the pool is ranked
  and gated. Level 0 rebuilds the solver per episode so the nominal path stays exact;
  `H2OpenCNCDoorTask.persistent_ik_solver` forces either behaviour.
* **No visual randomization** — one camera, flat MC70 materials, fixed lighting.
