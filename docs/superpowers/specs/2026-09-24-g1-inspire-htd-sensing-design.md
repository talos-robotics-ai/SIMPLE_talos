# G1 Inspire HTD Sensing and Dataset Design

**Status:** approved in conversation for specification

**Date:** 2026-09-24

**Target task:** `simple/G1InspireWholebodyPickNPlaceMP-v0`

**Physics/rendering:** MuJoCo physics with Genesis rendering

## 1. Purpose

Extend the G1 + Inspire whole-body data-generation path with the simulated sensory
information required to train an HTD-style policy:

- a structured 1062-value tactile observation for each hand;
- six physical-motor torque values for each hand;
- sequentially aligned observations and actions from which a training loader can construct
  future action, motor-torque, and tactile targets over one shared horizon `H`.

The result is a simulation-native approximation of HTD's published interface. It is not a
claim of sensor-level equivalence with the unpublished hardware implementation.

## 2. Source constraints and compatibility boundary

The supplied HTD architecture description fixes the following relevant invariants:

- tactile input is 1062 values per hand;
- each hand is divided into 17 spatial regions;
- each non-thumb finger contributes 185 values over three patches;
- the thumb contributes 210 values over four patches;
- the palm contributes 112 values over one patch;
- hand-joint force feedback is a separate proprioceptive modality;
- future hand-joint forces and future tactile latents are training targets;
- actions, forces, and tactile targets use the same future horizon `H`;
- touch-dreaming targets are training-only and are not needed during inference.

The paper does not specify physical taxel coordinates, patch grid shapes, taxel ordering,
calibration, force-vector dimensionality, filtering, noise, latency, or normalization. This
design therefore defines and versions those simulator-specific details explicitly.

## 3. Goals

1. Preserve HTD's published tactile anatomy and dimensions.
2. Expose motor-space effort that corresponds to the six signals available from each
   physical Inspire hand, rather than exposing simulation-only mimic-joint channels.
3. Derive tactile values from MuJoCo's solver-applied contacts without changing physics.
4. Keep all lookup and ordering name-based and documented.
5. Record enough clean diagnostic data to audit the simulated sensor model.
6. Support deterministic, configurable sim-to-real sensor corruption.
7. Correct observation/action timing for HTD datasets without changing legacy recorder
   semantics by default.

## 4. Non-goals

- Reproducing the undisclosed physical tactile calibration or exact taxel layout.
- Implementing the HTD neural-network architecture or its training loop.
- Materially changing the manipulation task, motion planner, controller, reward, or success
  condition.
- Feeding passive/mimic-joint forces to HTD.
- Storing precomputed future windows redundantly in every frame.
- Making dreamed tactile or force predictions part of inference.

## 5. Current-system findings

### 5.1 Existing dataset

The whole-body task currently records seven RGB streams, a 53-value joint-position vector,
a 53-value action vector, and AMO whole-body-controller observations. It does not record
tactile data or Inspire motor effort.

### 5.2 Existing Inspire hand dynamics

The downloaded G1 Inspire MJCF defines 12 hand actuators per side: six proximal/primary
actuators and six distal/mimic actuators. The Python robot copies scaled primary position
targets into the mimic actuators. The MJCF equality constraints are commented out, so these
are not six physical motors coupled to passive joints.

Consequently, selecting only six entries from `MjData.actuator_force` would omit effort
applied at the simulated distal joints. The HTD signal must be obtained by projecting the
12 simulated joint-space efforts into six motor coordinates. The joint-space source is
`MjData.qfrc_actuator` at each named hinge joint's DoF address: this is MuJoCo's generalized
actuator contribution in N·m and avoids relying on actuator-array order.

### 5.3 Existing tactile geometry

The asset bundle contains left/right palm and finger force-sensor meshes representing the
17-region Inspire layout. The G1 MJCF does not instantiate those meshes. The H2 Inspire
model contains corresponding body attachments and local transforms and is a useful
in-repository reference for building a G1 tactile-layout manifest.

### 5.4 Existing whole-body launch blocker

`G1InspireWholebody` references
`robots/g1_inspire/g1_29dof_wholebody_with_inspire_hand.xml`, but the downloaded robot
bundle does not contain that file. The HTD integration cannot be accepted until a
deterministic floating-base G1 Inspire MJCF is supplied or generated and compiled.

## 6. Architecture

The feature consists of four isolated components:

1. **Inspire layout manifest** -- declares motor/joint coupling, 17 virtual sensor surfaces,
   patch grids, flattening order, units, and a schema version.
2. **MuJoCo HTD sensor** -- reads solver contacts and joint-space actuator effort, produces
   clean tactile arrays and clean six-motor torque vectors, and accumulates physics
   substeps into one policy-rate sample.
3. **Sensor corruption model** -- converts clean simulator values into deterministic
   HTD-facing observations using a named profile.
4. **HTD recording mode** -- exposes the fields through the task observation space and
   records pre-action observations with the action that follows them.

The sensor is owned by the MuJoCo-side task/environment path. Genesis remains a visual
twin and is not a source of tactile or torque values.

```text
MuJoCo physics substep
  |-- mj_contactForce -----------------> tactile projection/accumulator
  `-- joint-space actuator effort --C^T-> motor torque accumulator

30 Hz observation boundary
  -> temporal aggregation
  -> corruption profile
  -> task observation
  -> HTD-aligned LeRobot frame
```

## 7. Motor-space torque modality

### 7.1 HTD-facing order and shape

Each hand exposes six signed motor torques in this fixed order:

```text
[thumb_yaw, thumb_pitch, index, middle, ring, pinky]
```

Dataset fields:

```text
observation.hand_motor_torque_left   float32[6]
observation.hand_motor_torque_right  float32[6]
```

The concatenated HTD force-proprioception modality is 12D, left then right. Values are
stored in N·m before training-time normalization.

### 7.2 Projection from simulated joint effort

For one hand, let `tau_joint` contain the 12 signed joint-space actuator efforts in the
declared joint order. The motor-space value is

```text
tau_motor = C^T tau_joint
```

with the current G1 coupling:

```text
thumb_yaw   = tau_thumb_yaw
thumb_pitch = tau_thumb_pitch
            + 1.6 * tau_thumb_intermediate
            + 2.4 * tau_thumb_distal
index       = tau_index_proximal  + 1.0 * tau_index_intermediate
middle      = tau_middle_proximal + 1.0 * tau_middle_intermediate
ring        = tau_ring_proximal   + 1.0 * tau_ring_intermediate
pinky       = tau_pinky_proximal  + 1.0 * tau_pinky_intermediate
```

This mapping is declared once in the layout manifest and shared by extraction, metadata,
and tests. Extraction uses MuJoCo joint/actuator names, never numeric positions assumed from
the model file.

If the model is later corrected to contain six actual actuators plus hard mimic constraints,
the sensor may use those six motor actuator forces directly. That change requires a new
signal-source version in dataset metadata; it must not silently alter an existing schema.

### 7.3 Diagnostic fields

The recorder may retain values excluded from HTD:

```text
debug.sim_hand_joint_force_left       float32[12]
debug.sim_hand_joint_force_right      float32[12]
debug.clean_hand_motor_torque_left    float32[6]
debug.clean_hand_motor_torque_right   float32[6]
```

Debug recording is enabled by default in HTD recording mode and can be disabled to reduce
dataset size. HTD loaders must select only the four documented HTD-facing observation keys.

## 8. Simulator-defined tactile modality

### 8.1 Flattening order

Each hand is flattened in this order:

```text
thumb, index, middle, ring, pinky, palm
```

Within a non-thumb finger:

```text
tip, top, palm_facing
```

Within the thumb:

```text
tip, top, mid, palm_facing
```

Every 2D patch is flattened in row-major order. Left and right use mirrored surface frames
but identical semantic and row-major ordering.

### 8.2 Grid allocation

```text
Non-thumb finger, 185 values:
  tip          5 x 7  =  35
  top          5 x 10 =  50
  palm_facing  5 x 20 = 100

Thumb, 210 values:
  tip          5 x 7  = 35
  top          5 x 10 = 50
  mid          5 x 10 = 50
  palm_facing  5 x 15 = 75

Palm, 112 values:
  palm         8 x 14 = 112

Total per hand:
  4 * 185 + 210 + 112 = 1062
```

Dataset fields:

```text
observation.tactile_left   float32[1062]
observation.tactile_right  float32[1062]
```

Each taxel stores a nonnegative compressive normal-force contribution in newtons.

### 8.3 Virtual sensor surfaces

The layout manifest binds each patch to:

- a MuJoCo hand body;
- a local sensor-surface transform;
- local 2D bounds and grid shape;
- the corresponding source sensor mesh for visualization/debugging;
- a maximum assignment distance.

The sensor meshes are reference surfaces only. They are not added as collision geometry,
so sensing cannot perturb contact generation.

### 8.4 Contact projection

For every MuJoCo contact involving a hand collision geometry:

1. Call `mujoco.mj_contactForce` to obtain the solver-applied contact wrench.
2. Transform the compressive normal-force magnitude and contact position into candidate
   sensor-patch frames.
3. Select the nearest valid patch whose projected point is inside its bounds within the
   configured tolerance.
4. Gaussian-splat the normal force onto neighboring taxels in patch coordinates.
5. Normalize splat weights so the taxel sum equals the assigned normal force.

Finger-to-finger contacts are sensed on both eligible surfaces. Contacts on the nonsensing
back of the hand are ignored and counted in diagnostics. Tangential force is excluded from
the 1062D input but may be accumulated as a diagnostic scalar per patch.

### 8.5 Temporal aggregation

The policy and dataset operate at 30 Hz while MuJoCo advances through multiple physics
substeps. Clean tactile force and motor torque are sampled after every physics substep.
For one output frame the sensor reports their time-weighted mean over the interval. This
avoids losing brief contacts or making the value depend on whichever substep happened to be
last.

Accumulators and filter/latency state are reset to zero at episode boundaries. The first
observation after reset contains zero tactile force and zero delayed motor torque.

## 9. Sensor corruption profiles

Two named profiles are required:

- `clean`: no synthetic corruption;
- `nominal_sim2real_v1`: saturation, first-order low-pass filtering, quantization, seeded
  Gaussian noise, and integer-frame latency with the defaults below.

The v1 processing order is time-weighted frame averaging, low-pass filtering, one-frame
latency, additive noise, saturation, then quantization. Its initial defaults are:

```text
motor torque:
  low-pass time constant       0.020 s
  latency                      1 frame
  Gaussian noise sigma         1% of the channel saturation magnitude
  quantization step            0.001 N·m
  saturation                   C^T projection of the source joints' force ranges

tactile:
  low-pass time constant       0.010 s
  latency                      1 frame
  Gaussian noise sigma         0.01 N per taxel
  quantization step            0.001 N
  saturation                   [0, 100] N per taxel
```

HTD data generation selects `nominal_sim2real_v1` by default. `clean` remains available for
debugging and ablation. Later calibration changes require a new named profile rather than
changing v1 in place.

The corruption sequence and parameters are versioned. Randomness is derived from the
episode seed. The defaults are synthetic rather than hardware-calibrated, must live in
configuration rather than code, and are written into episode metadata.

Clean values are computed before corruption. With debug recording enabled, the dataset also
contains:

```text
debug.clean_tactile_left   float32[1062]
debug.clean_tactile_right  float32[1062]
```

These fields allow later recalibration without conflating the policy input with the
underlying simulation measurement.

## 10. Observation/action alignment

The existing `LerobotRecorder.step` calls the environment first and then pairs the returned
post-action observation with the action that produced it. HTD requires the conventional
training tuple `(o_t, a_t)` and future sequences following that time index.

HTD recording mode therefore caches the observation returned by `reset` or the preceding
step. When action `a_t` is submitted, the recorder:

1. retains cached `o_t`;
2. advances the environment with `a_t`;
3. records `(o_t, a_t)` after the transition result is known;
4. caches the returned observation as `o_(t+1)`.

This mode is opt-in so existing datasets retain their historical semantics. Dataset
metadata declares the alignment convention. Failed attempts continue to be discarded.

## 11. Future HTD targets

The dataset stores sequential per-frame values, not redundant pre-windowed arrays. An HTD
training loader constructs, without crossing episode boundaries:

```text
input:          observation at t
action target:  actions [t+1, t+1+H)
force target:   motor torques [t+1, t+1+H)
tactile target: raw tactile [t+1, t+1+H)
```

This is alignment version `htd_v1` and follows the supplied HTD definition in which every
target is future to `o_t`. A different convention requires a new alignment version. Actions,
forces, and tactile always share one declared horizon. The loader, not data generation,
produces EMA tactile latents.

## 12. Whole-body MJCF prerequisite

A deterministic build step must create the missing floating-base G1 Inspire MJCF from the
downloaded fixed-base source. It must:

- add the pelvis free joint expected by whole-body control;
- preserve all named robot joints, actuators, hand bodies, meshes, cameras, inertias, and
  collision geometry;
- preserve current controller compatibility for this feature;
- emit a generated-file header and be reproducible;
- compile with MuJoCo and pass expected joint/actuator/body checks;
- be resolved before construction of `G1InspireWholebody`.

This requirement does not redesign the hand coupling. Motor-space projection remains
necessary while the generated model retains the current 12-actuator-per-hand dynamics.
Genesis consumes the synchronized MuJoCo articulation and remains visualization-only.

## 13. Error handling and diagnostics

Construction fails before an episode starts when:

- the floating-base MJCF cannot be resolved or generated;
- a required joint, actuator, collision body, or patch frame is missing;
- a coupling matrix has the wrong shape or rank;
- patch sizes do not sum to 1062 per hand;
- emitted observation shapes disagree with the declared spaces or LeRobot schema.

Runtime checks reject non-finite signals. Contacts that cannot be assigned to a sensing
surface are counted by body and exposed through debug diagnostics rather than silently
misassigned. Dataset metadata includes:

- tactile-layout version;
- motor-projection version and joint ordering;
- units;
- temporal aggregation mode;
- corruption profile and sampled parameters;
- observation/action alignment version.

## 14. Verification strategy

### 14.1 Unit tests

- Exact `C^T` projection for known left/right 12D inputs.
- Name-based extraction remains correct after actuator ordering is permuted.
- Missing or duplicate names fail with useful messages.
- Patch grid sizes and offsets total exactly 1062.
- No contacts produce all-zero tactile arrays.
- Synthetic contacts select the correct region and taxel neighborhood.
- Mirrored contacts produce the same semantic indices on opposite hands.
- Gaussian splatting preserves assigned normal force.
- Multiple contacts add linearly.
- Substep aggregation produces the expected time-weighted mean.
- Corruption is deterministic for a fixed seed and resets between episodes.
- Filtering, clipping, quantization, and latency follow the declared order.

### 14.2 Integration tests

- The generated whole-body MJCF compiles and contains the expected free joint, bodies,
  joints, and actuators.
- The task observation space and emitted observations contain the four HTD-facing fields
  with exact shapes and `float32` dtype.
- The LeRobot schema contains all HTD and enabled debug fields.
- HTD recording mode pairs cached pre-action observations with the following action.
- Window construction never crosses episode boundaries and uses one shared `H`.
- A controlled grasp produces nonzero tactile values on plausible opposing regions and
  nonzero projected motor torque.
- Running identical actions and seeds with sensing enabled and disabled yields identical
  MuJoCo state, contacts, reward, and success.
- Genesis images and camera keys remain unchanged by sensing.

### 14.3 Acceptance run

Generate one successful episode of
`simple/G1InspireWholebodyPickNPlaceMP-v0` with MuJoCo physics and Genesis rendering. Verify:

- the episode is committed in LeRobot format;
- all seven RGB streams remain present;
- both tactile arrays have shape 1062;
- both HTD motor-torque arrays have shape 6;
- debug 12D joint efforts are present when requested;
- contact phases contain nonzero, spatially localized tactile values;
- all signals are finite and metadata fully describes their interpretation;
- replay or a physics-invariance check confirms that sensing did not alter the trajectory.

## 15. Expected implementation areas

The implementation plan may refine exact filenames, but responsibility should remain split
along these boundaries:

- a focused Inspire HTD sensing/layout module;
- the G1 Inspire whole-body robot's physics-substep hook;
- G1 Inspire task observation declarations and emission;
- opt-in HTD behavior in the LeRobot recorder;
- a deterministic whole-body MJCF builder/resolver;
- unit and end-to-end tests;
- a short user guide documenting launch and dataset fields.

Unrelated H2, Genesis-rendering, task-control, and policy code must not be refactored as part
of this work.
