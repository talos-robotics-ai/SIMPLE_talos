# H2 + Inspire Hands — asset provenance

This directory is the **authoritative** H2 + Inspire Hands model for SIMPLE. It is
self-contained: nothing outside SIMPLE is needed to load, simulate, render, plan for or
test this robot.

## Where the model came from

The robot is Unitree H2 fitted with Inspire FTP hands. The MJCF and the cuRobo URDF were
derived from `talos-robotics-ai/h2_mc70` (commit `0c628e1`, 2026-08-13), which generated
them from Unitree's `h2_description` URDF plus the Inspire hand description. The underlying
robot description is licensed by Unitree Robotics — see `LICENSE.unitree_ros`.

This is attribution, not a dependency. That repository is not read at setup, build, test or
run time, and SIMPLE's copies below are now the source of truth: re-importing from upstream
would discard the corrections recorded here.

## Contents

| Path | What it is |
| --- | --- |
| `h2_inspire.xml` | MuJoCo model: 55 hinge joints, 43 actuators, 12 Inspire mimic equalities, fixed base |
| `h2_inspire_curobo.urdf` | Kinematic URDF for cuRobo — a mimic-free variant, since cuRobo cannot represent joint equalities |
| `meshes/` | The 92 meshes those two models reference (`meshes/inspire_ftp/` holds the hand) |
| `curobo/h2_curobo.yml` | cuRobo configuration in SIMPLE's schema |
| `curobo/h2_spheres.yml` | 191 collision spheres |
| `LICENSE.unitree_ros` | Unitree license for the robot description |

## Changes made to the upstream assets

**`h2_inspire.xml` — added two `<contact><exclude>` entries.** The Inspire thumb's proximal
hub is assembled inside the hand base housing, so the convex hulls MuJoCo builds for
`*_base_link` (a geom of `*_wrist_yaw_link`) and `*_thumb_2` overlap: 8.6 mm at rest,
16.0 mm at the flexion limit. The contact pinned `*_thumb_2_joint` at zero and, through the
mimic chain, froze the whole thumb. `*_thumb_1` is already filtered as a direct child of
`*_wrist_yaw_link`; `*_thumb_2` is a grandchild and needs the exclusion stated. Exactly one
body pair per hand is excluded; every other hand contact stays enabled. Geometry, inertias,
joints, ranges, actuators and equalities are untouched.

**`curobo/h2_curobo.yml` — rewritten into SIMPLE's cuRobo schema.** The upstream file
targets nvidia-curobo 0.8 (schema 2.0); SIMPLE ships an older build. The conversion was
performed once and committed, so nothing is rewritten at runtime:

* `format_version: 2.0` removed — the file is now in SIMPLE's schema, not that one.
* `tool_frames: [right_palm_force_sensor]` replaced by `ee_link: right_palm_force_sensor`,
  the same frame under the name SIMPLE's cuRobo reads.
* `cspace.default_joint_position` renamed to `cspace.retract_config` — same eight values.
* `link_names` added (aliasing the collision-link list). SIMPLE's cuRobo build does not
  extend the kinematic chain with `collision_link_names` the way upstream does, so without
  this the head, left arm and hand branches are pruned and locking their joints fails.
* `grasp_contact_link_names` removed; it is not cuRobo kinematics. The same list lives on
  `H2Inspire.RIGHT_HAND_CONTACT_LINKS`.
* `external_asset_path` / `external_robot_configs_path` point at SIMPLE's data directory.

Every kinematic value — base link, tool frame, locked joints, retract pose, weights, limits,
collision spheres and self-collision rules — is unchanged.

The other files (`h2_inspire_curobo.urdf`, `meshes/`, `curobo/h2_spheres.yml`,
`LICENSE.unitree_ros`) are verbatim copies.
