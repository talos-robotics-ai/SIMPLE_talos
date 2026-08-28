#!/usr/bin/env python3
"""Generate the floating-base H2 + Inspire MJCF from the fixed-base one.

``data/robots/h2_inspire/h2_inspire.xml`` was built from the URDF with the pelvis merged
into the world body (fixed base). The whole-body locomotion task needs the same robot on
a free joint. Rather than re-running the URDF builder, this script performs the exact
inverse of the merge on the committed MJCF, so the two models stay byte-identical
everywhere it does not touch:

1. A ``<body name="pelvis" pos="0 0 0">`` with ``<freejoint name="floating_base"/>`` is
   inserted, and the world body's robot content — the two pelvis geoms and the three
   kinematic subtrees (both hip pitch links and ``waist_yaw_link``) — moves into it.
2. The pelvis ``<inertial>`` is restored from the committed URDF
   (``h2_inspire_curobo.urdf``); the fixed-base merge dropped it because a welded body's
   inertia is irrelevant, but a floating base needs its 8.55 kg back.
3. The four ankle ``<motor>`` ctrlranges are raised from the URDF's per-motor values
   (±66.88 / ±19 N·m) to the ankle parallel-mechanism JOINT torque limits the walking
   policy was trained against (±120 pitch / ±60 roll, from ``cfgs.pkl``). With the
   per-motor values the ankles saturate under the standing load and the legs fold.

Run from the repository root:

    python scripts/build_h2_inspire_floating_mjcf.py

The output (``h2_inspire_floating.xml``) is committed; re-run only when the fixed-base
model changes, and re-run ``scripts/tests/test_h2_wholebody_model.py`` afterwards.
"""

from __future__ import annotations

import copy
import os
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data/robots/h2_inspire/h2_inspire.xml")
URDF = os.path.join(ROOT, "data/robots/h2_inspire/h2_inspire_curobo.urdf")
DST = os.path.join(ROOT, "data/robots/h2_inspire/h2_inspire_floating.xml")

#: Ankle JOINT torque limits from the training run (cfgs.pkl ``torque_limits``): the
#: parallel ankle mechanism's joint-space capability, not the URDF's per-motor numbers.
ANKLE_CTRLRANGE = {
    "left_ankle_pitch_joint_motor": 120.0,
    "right_ankle_pitch_joint_motor": 120.0,
    "left_ankle_roll_joint_motor": 60.0,
    "right_ankle_roll_joint_motor": 60.0,
}


def pelvis_inertial_from_urdf(urdf_path: str) -> dict[str, str]:
    """The pelvis <inertial> as MJCF attributes, read from the committed URDF."""
    urdf = ET.parse(urdf_path).getroot()
    for link in urdf.iter("link"):
        if link.get("name") != "pelvis":
            continue
        inertial = link.find("inertial")
        origin = inertial.find("origin")
        mass = inertial.find("mass")
        inertia = inertial.find("inertia")
        full = " ".join(
            inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
        )
        return {
            "pos": origin.get("xyz"),
            "mass": mass.get("value"),
            "fullinertia": full,
        }
    raise SystemExit(f"no pelvis link with an <inertial> in {urdf_path}")


def main() -> None:
    tree = ET.parse(SRC)
    root = tree.getroot()
    root.set("model", "H2_inspire_floating")
    worldbody = root.find("worldbody")

    # Everything currently sitting on the world body is the merged pelvis content.
    robot_content = list(worldbody)
    expected = {"left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link"}
    bodies = {c.get("name") for c in robot_content if c.tag == "body"}
    if bodies != expected:
        raise SystemExit(
            f"unexpected worldbody layout {sorted(bodies)}; the fixed-base model changed "
            "— revisit this script before regenerating"
        )
    for child in robot_content:
        worldbody.remove(child)

    pelvis = ET.SubElement(worldbody, "body", {"name": "pelvis", "pos": "0 0 0"})
    # MJCF order inside a body: inertial, then joints, then geoms/children.
    ET.SubElement(pelvis, "inertial", pelvis_inertial_from_urdf(URDF))
    ET.SubElement(pelvis, "freejoint", {"name": "floating_base"})
    for child in robot_content:
        pelvis.append(copy.deepcopy(child))

    for motor in root.find("actuator").iter("motor"):
        limit = ANKLE_CTRLRANGE.get(motor.get("name"))
        if limit is not None:
            motor.set("ctrlrange", f"-{limit:g} {limit:g}")

    ET.indent(tree, space="  ")
    header = (
        "<?xml version='1.0' encoding='utf-8'?>\n"
        "<!-- Generated from h2_inspire.xml by scripts/build_h2_inspire_floating_mjcf.py."
        " Do not edit by hand: edit the fixed-base model (or the script) and regenerate. -->\n"
    )
    body = ET.tostring(root, encoding="unicode")
    with open(DST, "w") as f:
        f.write(header + body + "\n")
    print(f"wrote {os.path.relpath(DST, ROOT)}")

    # compile check + a report of what changed
    try:
        import mujoco
    except ImportError:
        print("mujoco not importable here — compile check skipped", file=sys.stderr)
        return
    fixed = mujoco.MjModel.from_xml_path(SRC)
    floating = mujoco.MjModel.from_xml_path(DST)
    assert floating.nq == fixed.nq + 7 and floating.nv == fixed.nv + 6, (
        floating.nq, fixed.nq, floating.nv, fixed.nv,
    )
    assert floating.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    print(
        f"compiled: nq {fixed.nq}->{floating.nq}, nv {fixed.nv}->{floating.nv}, "
        f"mass {fixed.body('world').subtreemass[0] if hasattr(fixed.body('world'), 'subtreemass') else float(fixed.body_subtreemass[0]):.3f}"
        f"->{float(floating.body_subtreemass[floating.body('pelvis').id]):.3f} kg"
    )


if __name__ == "__main__":
    main()
