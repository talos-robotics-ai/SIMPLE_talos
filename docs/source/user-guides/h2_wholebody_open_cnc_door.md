# H2 opens the MC70 door, whole-body

The fixed-base door task with the weld removed: the H2 stands on its own legs — balanced
by the talos_walk **AnyAdapter** walking checkpoint in its stand mode — while the entire
manipulation control law from `h2_open_cnc_door` runs unchanged on the upper body.

```text
H2WholebodyOpenCNCDoorTask                scene: H2InspireWholebody + MC70Asset
  └── H2WholebodyDoorOpeningController    inherits every phase of the door task
        ├── balance_substep               legs: AnyAdapter policy → PD torque @ 500 Hz
        └── (inherited)                   waist/head/arms/hands: position actuators
              └── MuJoCo                  the only physics authority — gravity ON
```

## Running it

```bash
# The whole-body gym environment (same H2ManipulationEnv as the fixed-base task)
python -c "
import gymnasium as gym, simple.envs
env = gym.make('simple/H2WholebodyOpenCNCDoorMP-v0', sim_mode='mujoco', headless=True)
obs, info = env.reset(seed=0)
"

# The standing-balance gate — run after touching the driver, the MJCF or the cadence
MUJOCO_GL=egl python scripts/h2_wholebody_stand_check.py
MUJOCO_GL=egl python scripts/h2_wholebody_stand_check.py --yaw 90        # gyro-frame trap
MUJOCO_GL=egl python scripts/h2_wholebody_stand_check.py --arm-pose arms_down

# Structural tests (MJCF facts, checkpoint tables, driver conventions)
MUJOCO_GL=egl pytest scripts/tests/test_h2_wholebody_model.py -v
```

Measured on the nominal seed: the full lifecycle completes with `success=True` — door
0.72 m of its 0.80 m travel, pelvis tilt never above ~3.2°, return-home settles; ~75 s
of wall clock for the ~42 s episode on CPU (planner and probe included).

## The pieces

| piece | where |
|---|---|
| Vendored talos_walk inference stack | `src/simple/robots/policy/anyadapter/` |
| Policy driver (reference gen + obs + nets) | `src/simple/robots/policy/H2AnyAdapter_Policy.py` |
| Checkpoint + run data | `src/simple/robots/policy/h2_policy/` |
| Floating-base MJCF | `data/robots/h2_inspire/h2_inspire_floating.xml` |
| MJCF generator (fixed → floating) | `scripts/build_h2_inspire_floating_mjcf.py` |
| Robot class (balance loop host) | `src/simple/robots/h2_inspire_wholebody.py` |
| Task + controller | `src/simple/tasks/h2_wholebody_open_cnc_door.py` |
| Standing gate | `scripts/h2_wholebody_stand_check.py` |
| Structural tests | `scripts/tests/test_h2_wholebody_model.py` |

## The walking policy, in one paragraph

`h2_policy/` holds a talos_walk **AnyAdapter** run (`cfgs.pkl` + `model_7600.pt`),
trained in Genesis at 50 Hz. It is not a plain MLP: the action is a **residual on a live
reference** (`q_des + 0.25·action`, where `q_des` = HZD gait library + the phi_walk AMO
residual + the commanded arm pose), and the network reads three inputs — a 4×187
observation stack, a 79×68 proprioceptive history, and a 5×69 **innovation** channel:
the difference between what a world model (shipped inside the checkpoint) predicted and
what actually happened. The driver reimplements the reference generator and observation
assembly from the vendored talos_walk building blocks (torch-only — no Genesis, no
rsl-rl at inference) and reads every scale, gain and dimension from `cfgs.pkl` rather
than duplicating it. Because the training run enabled AMO **stand mode**, a zero
velocity command pins the reference to the default pose and freezes the gait clock — the
checkpoint is a standing balance controller, which is the only regime this task uses.

## Division of authority

| joints | driven by | how |
|---|---|---|
| 12 legs | policy | PD **torque** on the `<motor>` actuators; targets from the 50 Hz policy tick, torque at the 500 Hz physics rate, clipped to the training torque limits |
| 3 waist | task | position actuators, unchanged; mirrored into the policy's `amo_rpy` command |
| head, arms, wrists, hands | task | position actuators, exactly as on the fixed base; arm targets mirrored into `amo_arm` (clamped to the training box) |

The policy still *observes* all 31 of its joints. Each policy tick the AMO command is
re-read from the live position-actuator **targets** (`ctrl`, not `qpos` — commands stay
smooth mid-transient), so the reference generator tracks what the upper body is being
asked to do and the policy's tracking-error channels stay honest. Its own waist, arm and
head actions are discarded.

## What the whole-body variant changes, exhaustively

Everything else — approach planning, grasp probe, insertion, the CasADi opening
optimization, release and return home — is inherited, not copied.

1. **Gravity is on** (`need_gravity: True`). The fixed-base task runs in the engine's
   gravity-off stepping mode (`need_gravity: False` zeroes `opt.gravity` in
   `MujocoSim._setup_scene`, whatever the task's metadata comment says); a balance task
   without gravity is meaningless. The inherited qfrc-bias compensation on the opening
   chain now cancels real gravity — same code, live meaning.
2. **The pelvis frame is live.** `_pelvis_frame()` reads the free joint instead of the
   layout. Every planner quantity is expressed in this frame.
3. **The trajectory screen seeds its scratch base** from the live free joint
   (`_screen_seed_base`): the palm target is expressed in the live pelvis frame, and
   `mj_resetData` would leave the scratch pelvis at its compile-time pose, several cm
   away by the time the plan is screened. Foot–ground contacts are whitelisted in the
   screen's collision scan — a standing robot's feet touch the floor in every sample.
4. **The physical grasp probe balances too.** The probe hooks
   (`_probe_begin/_probe_substep/_probe_end`) run the same balance loop against the
   scratch `MjData`, using the live policy with its warm histories; a full
   snapshot/restore of the policy's loop state keeps the probe's alternate reality out
   of the live episode.
5. **Spawn on the stand reference.** Legs spawn ON the policy's reference (default pose
   + phi residual — ~0.34 rad at the knee) with the pelvis at the training height
   (1.023 m, vs the fixed task's 1.05 m weld). Training resets onto the reference;
   anything else is a step input the policy spends its first second driving out.
6. **Cleanup gates budget the standing noise.** The return-home settle check now judges
   only the joints the task commands (the balancing legs sway forever by design), the
   settle velocity gate is 0.30 rad/s (the leg dither keeps a measured ~0.12 rad/s
   wobble in the waist at steady state), and `opening_tolerance` is 0.10 m: the pelvis
   leans ~2.3° under the pull's reaction, which costs ~3 cm of door travel
   (measured 0.72 m vs the fixed base's ≥0.75 m). The door still opens 90 % of its
   physical range; only the bookkeeping thresholds moved.
7. **The pelvis PBR visual rides the pelvis body** — on the fixed base it had to be
   anchored to the placement because the MJCF merged the pelvis into `world`.

## The floating MJCF

`h2_inspire_floating.xml` is generated from the committed fixed-base model by
`scripts/build_h2_inspire_floating_mjcf.py` — the exact inverse of the URDF builder's
fixed-base merge, so the two files stay byte-identical everywhere it does not touch:

* a `pelvis` body with `<freejoint name="floating_base"/>` wraps the world body's robot
  content (two pelvis geoms + three kinematic subtrees);
* the pelvis `<inertial>` (8.55 kg) is restored from the committed URDF — a welded
  body's inertia is irrelevant, a floating one's is not (total: 76.5 kg);
* the four ankle `<motor>` ctrlranges are raised from the URDF's **per-motor** values
  (±66.88 / ±19 N·m) to the ankle parallel-mechanism **joint** torque limits the policy
  was trained against (±120 / ±60, from `cfgs.pkl`). With the per-motor values the
  ankles saturate under the standing load and the legs fold.

## Conventions that bite

* **The gyro is body-frame already.** MuJoCo stores the free joint's angular velocity
  (`qvel[3:6]`) in the body frame; rotating it by the base quaternion is a double
  transform that is *invisible at identity yaw* and falls over at 90°. This is what
  `h2_wholebody_stand_check.py --yaw 90` exists to catch — yaw-0 and yaw-90 must give
  identical numbers.
* **Prediction before physics.** The world model predicts from
  `(state_t, latent_t, action_t)`, so the driver forms the prediction as the *last*
  thing its `step()` does, after the action is known. Wrong ordering silently compares
  against a prediction made with the wrong action; nothing crashes.
* **The elbow's zero is a 90° L-bend.** The AMO arm box caps the elbow at 1.0 rad, so
  the MJCF rest pose (1.57) clamps: the policy permanently sees ~0.57 rad of elbow
  tracking error. Off-distribution but bounded — the standing gate's
  `--arm-pose arms_down` regime measures exactly this (1.7° max tilt, stable).
* **One torch thread.** Batch-size-1 inference is ~3 ms/tick with one thread and ~40 ms
  with 24 (kernel-launch overhead, not arithmetic); the driver pins it on construction.
* **Physics dt must divide 0.02 s.** The gait clock and the world model both assume the
  training rate; `balance_reset` refuses a timestep that does not divide it.

## Standing envelope (measured, 10 s, seed-free)

| regime | max tilt | xy drift | note |
|---|---|---|---|
| nominal | 0.93° | 3.8 cm | |
| yaw 90° | 0.93° | 3.8 cm | identical to nominal — gyro frame is right |
| arms at MJCF rest (door regime) | 1.72° | 3.7 cm | elbow outside the AMO box |
| spawn on default pose | 2.55° | 5.2 cm | robustness check, not the normal path |

Peak leg torque in all regimes: ≤ 0.29 of the joint limits.

## Known limits

* **The probe's viability verdict is calibrated on the rigid base.** Under base sway the
  probed palm stops a few mm short of the handle and contact flickers during closure, so
  `probe_viability` reports `viable: 0` (palm persistence 0.00, contact persistence
  ~0.47 vs the 0.8 floor) even though the *live* grasp forms, passes `measure_grasp`,
  and opens the door. Execution is unaffected — the report is diagnostic — but datagen
  quality filters reading `pregrasp_report["viable"]` will under-count valid whole-body
  episodes until the probe thresholds are recalibrated from whole-body measurement.
* **Door-contact wrenches are off-distribution** for the policy (training pushed the
  base, never loaded the hand). Measured effect at the nominal pull: ~2.3° lean, no
  instability. Heavier doors or faster pulls need the standing gate re-run with a
  hand-load regime before trusting them.
* **Datagen works, with two diagnostic audit FAILs.** The standard pipeline records
  accepted LeRobot episodes end-to-end (verified: `simple.cli.datagen
  simple/H2WholebodyOpenCNCDoorMP-v0 --sim-mode=mujoco_genesis --genesis-renderer=raster
  --no-physical-probe --seed=0` → 1/1 accepted, terminal COMPLETE, peak door 0.716 m,
  1274 frames + head-cam video). The phase audit marks two diagnostics FAIL on the
  balanced base: GRASP "no palm/handle contact" (the sway leaves the palm mm short of
  the bar — the fingers hook it and the pull succeeds; the same signature the probe
  sees) and RELEASE "timed out" (~0.56 rad residual finger error opening against the
  held door under gravity; the timeout path continues and RETURN_HOME settles). Both are
  audit annotations, not acceptance gates.
* `mujoco_genesis` runs and renders the floating robot (episodes record through the
  raster path), but a pixel/state-level `genesis_sync_check` pass has not been done for
  this embodiment; closed-loop physics validation was in `sim_mode="mujoco"`.
