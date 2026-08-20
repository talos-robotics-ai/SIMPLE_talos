# H2 + Inspire Hands

The Unitree H2 with Inspire Hands. The model is vendored in SIMPLE and used through the
existing abstractions:

```text
H2+Inspire  ->  MuJoCo physics  ->  MuJoCo state snapshot  ->  Genesis visual twin
                                                                ├── raster
                                                                └── nyx
```

## Assets

Everything H2 needs lives in `data/robots/h2_inspire` and is tracked in this repository —
MJCF, cuRobo URDF, 92 meshes, collision spheres, cuRobo config, Unitree license. There is no
setup step, no download and no external checkout: clone the repo and the robot works.
`data/robots/h2_inspire/SOURCE.md` records where the model came from and the two changes
made to it.

## What the model actually is

Read back from the MJCF, not assumed from the public H2 description:

| | |
| --- | --- |
| `nq` / `nv` / `njnt` | 55 / 55 / 55, all hinge |
| actuators | 43 — 12 leg `<motor>` (torque) + 31 `<position>` |
| equality constraints | 12 Inspire mimic joints |
| base | **fixed**: the URDF root `pelvis` is merged into the MJCF world body |
| policy DoF (manipulation) | 31 position-actuated joints |
| arm DoF | 7 per arm | 
| hand DoF | 6 actuated per hand, 6 more driven by constraints |
| right palm / EE | `right_wrist_yaw_link` + site `right_palm_site` = cuRobo `right_palm_force_sensor` |
| left palm / EE | `left_wrist_yaw_link` (no site; offset in `H2Inspire.palm_offset_in_wrist`) |

Three traps this embodiment sets, all handled by name-based mappings in
`simple/robots/h2_inspire.py`:

* **actuator names are not joint names** (`<joint>_motor` / `<joint>_position`);
* **qpos order is not actuator order** — the hand qpos indices interleave actuated and
  mimic joints;
* **mimic-driven finger joints must never be action dimensions**, but they *must* be
  synchronized to Genesis, which has no equality constraints (the state bridge now copies
  every 1-DoF joint the Genesis entity owns, not just the actuated ones).

## Validation

```bash
MUJOCO_GL=egl pytest scripts/tests/test_h2_inspire.py -v          # model, mappings, cuRobo
MUJOCO_GL=egl python scripts/h2_genesis_check.py --renderer=raster # MuJoCo <-> Genesis sync
MUJOCO_GL=egl python scripts/h2_genesis_check.py --renderer=nyx --save-dir=data/output/h2_nyx
```

Across six poses (standing, three arm reaches, open and closed hand) and all 55 shared
links, the worst MuJoCo↔Genesis error is **4.1e-7 m / 7.3e-5 deg** — the same level as G1.

## cuRobo

`curobo/h2_curobo.yml` is committed in SIMPLE's own cuRobo schema and loaded directly: base
`pelvis`, `ee_link` `right_palm_force_sensor`, 8 active DoF (waist yaw + the seven right-arm
joints), everything else locked, 191 collision spheres. `H2Inspire.curobo_robot_cfg()` only
makes `external_asset_path` / `external_robot_configs_path` absolute — no schema rewriting
happens at runtime. The grasp-contact link list that used to sit in the config now lives on
`H2Inspire.RIGHT_HAND_CONTACT_LINKS`, since it is not cuRobo kinematics.

cuRobo FK of the tool frame matches the MuJoCo palm site, and IK solves a forward pose; both
are asserted in the test suite.

## The thumb contact exclusion

The MJCF carries two `<contact><exclude>` entries, one per hand, for
`*_wrist_yaw_link` ↔ `*_thumb_2`. The Inspire thumb's proximal hub is assembled inside the
hand base housing, so the convex hulls MuJoCo builds for the two overlap — 8.6 mm at rest,
16.0 mm at the flexion limit — and the resulting contact pinned `*_thumb_2_joint` at zero,
freezing the whole thumb through its mimic chain. `*_thumb_1` is already filtered as a direct
child of the wrist; `*_thumb_2` is a grandchild and needs the exclusion stated explicitly.

Exactly one body pair per hand is excluded. Every other hand contact stays enabled, including
thumb-against-finger opposition — `test_hand_contacts_are_not_globally_disabled` closes the
whole right hand and asserts the thumb still collides with the fingers.

## Known limitations

* **No gravity compensation.** The shipped position gains leave a steady-state droop under
  gravity; SIMPLE has no controller for this embodiment yet, so validation runs with gravity
  disabled or the base supported.
* **No locomotion.** The legs are torque-actuated and not part of the action space.
* **Head camera is uncalibrated.** The URDF places a `camera` link on `head_yaw_link` at
  `xyz="0.08667 0.03 0.0099"`, with no optical-frame convention and no intrinsics. The mount
  is exposed with that exact position and the URDF's identity rotation, and
  `H2Inspire.head_camera_calibrated` stays `False` until it is measured. Use a world-mounted
  camera meanwhile.
* **No Isaac Sim USD**, so `mujoco_isaac` does not support this embodiment.
