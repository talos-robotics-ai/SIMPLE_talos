"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.

Tests for the nominal visual environment: layout-owned lighting and the visual ground.

One ``Layout.lights`` description feeds both visual backends. These tests pin the mapping
onto the Nyx bridge's dict schema -- including the properties that deliberately do *not*
cross it -- the fallback order that keeps existing scenes lit, and the explicitly authored
ground surface. Nothing here names a task or an asset.

    MUJOCO_GL=egl pytest scripts/tests/test_visual_environment.py -v
"""

from __future__ import annotations

import inspect
import os
import types

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")

from simple.core.actor import RENDERER_LIGHT_TYPES, Light  # noqa: E402
from simple.core.types import Pose  # noqa: E402
from simple.engines.genesis import (  # noqa: E402
    GROUND_COLOR, GROUND_METALLIC, GROUND_ROUGHNESS, NYX_DEFAULT_LIGHTS, GenesisSimulator,
)


def _sim(lights, *, renderer="nyx", nyx_lights=None, use_layout_lights=True):
    """A GenesisSimulator shell with just enough state for the light helpers.

    The mapping is pure -- it reads ``task.layout.lights`` and a couple of scalars -- so it
    is exercised without building a Genesis scene, which keeps these tests fast.
    """
    stub = types.SimpleNamespace(
        task=types.SimpleNamespace(layout=types.SimpleNamespace(lights=list(lights))),
        use_layout_lights=use_layout_lights,
        light_intensity_scale=1e-4,
        renderer_name=renderer,
        _is_nyx=(renderer == "nyx"),
        _explicit_nyx_lights=None if nyx_lights is None else list(nyx_lights),
        _warned_light_limit=False,
    )
    for name in ("_nyx_lights", "_resolved_nyx_lights", "_light_world_position", "_light_color",
                 "_light_intensity", "_is_renderer_native", "_nyx_light_signature"):
        raw = inspect.getattr_static(GenesisSimulator, name)
        # staticmethods must not be re-bound, or `self` would be passed as their first arg
        setattr(stub, name, raw.__func__ if isinstance(raw, staticmethod)
                else getattr(GenesisSimulator, name).__get__(stub, GenesisSimulator))
    return stub


def _light(uid, kind, **attrs):
    light = Light(uid=uid, type=kind)
    light.light_color = (1.0, 1.0, 1.0)
    for key, value in attrs.items():
        setattr(light, key, value)
    return light


# -- A / B / C: the three light types the installed plugin accepts ----------------------


def test_directional_light_maps_to_nyx_directional():
    light = _light("key", "directional", light_direction=(-0.6, -0.4, -1.0), light_intensity=3.0)
    (entry,) = _sim([light])._nyx_lights()
    assert entry["type"] == "directional"
    assert entry["dir"] == (-0.6, -0.4, -1.0)
    assert entry["color"] == (1.0, 1.0, 1.0)
    assert entry["intensity"] == 3.0
    # a directional light has no place in space and no falloff
    assert "pos" not in entry and "range" not in entry


def test_point_light_maps_to_nyx_point():
    light = _light("lamp", "point", light_intensity=800.0, light_range=12.0)
    light.pose = Pose(position=[1.0, 2.0, 3.0])
    (entry,) = _sim([light])._nyx_lights()
    assert entry["type"] == "point"
    assert entry["pos"] == (1.0, 2.0, 3.0)
    assert entry["range"] == 12.0
    assert entry["intensity"] == 800.0
    assert "dir" not in entry


def test_spot_light_maps_to_nyx_spot():
    light = _light(
        "spot", "spot", light_direction=(0.0, 0.0, -1.0), light_intensity=1500.0,
        light_range=8.0, spot_inner_angle=15.0, spot_outer_angle=35.0,
    )
    light.pose = Pose(position=[0.0, 0.0, 4.0])
    (entry,) = _sim([light])._nyx_lights()
    assert entry["type"] == "spot"
    assert entry["pos"] == (0.0, 0.0, 4.0)
    assert entry["dir"] == (0.0, 0.0, -1.0)
    assert entry["inner_angle"] == 15.0 and entry["outer_angle"] == 35.0
    assert entry["range"] == 8.0


def test_only_plugin_supported_types_are_emitted():
    """Whatever the layout says, the bridge only ever sees directional / point / spot."""
    lights = [
        _light("a", "directional", light_direction=(0.0, 0.0, -1.0), light_intensity=1.0),
        _light("b", "point", light_intensity=1.0),
        _light("c", "spot", light_direction=(0.0, 0.0, -1.0), light_intensity=1.0),
        _light("legacy", "CylinderLight", light_intensity=6001.0),
    ]
    for light in lights:
        if not hasattr(light, "pose"):
            light.pose = Pose(position=[0.0, 0.0, 0.0])
    entries = _sim(lights)._nyx_lights()
    assert {e["type"] for e in entries} <= set(RENDERER_LIGHT_TYPES)
    # a USD rig has no bridge counterpart and degrades to a point light
    assert entries[-1]["type"] == "point"


# -- D / E: fallback order ---------------------------------------------------------------


def test_empty_layout_falls_back_to_nyx_defaults():
    sim = _sim([])
    assert sim._nyx_lights() == []
    assert sim._resolved_nyx_lights() == list(NYX_DEFAULT_LIGHTS)


def test_layout_lights_are_used_when_present():
    light = _light("key", "directional", light_direction=(-0.6, -0.4, -1.0), light_intensity=3.0)
    resolved = _sim([light])._resolved_nyx_lights()
    assert len(resolved) == 1 and resolved[0]["dir"] == (-0.6, -0.4, -1.0)
    assert resolved != list(NYX_DEFAULT_LIGHTS)


def test_explicit_nyx_lights_override_the_layout():
    explicit = [{"type": "directional", "dir": (0.0, 0.0, -1.0), "color": (1.0, 0.0, 0.0), "intensity": 9.0}]
    light = _light("key", "directional", light_direction=(-0.6, -0.4, -1.0), light_intensity=3.0)
    assert _sim([light], nyx_lights=explicit)._resolved_nyx_lights() == explicit
    # ... and it still wins when the layout is empty
    assert _sim([], nyx_lights=explicit)._resolved_nyx_lights() == explicit


def test_use_layout_lights_false_falls_back():
    light = _light("key", "directional", light_direction=(-0.6, -0.4, -1.0), light_intensity=3.0)
    sim = _sim([light], use_layout_lights=False)
    assert sim._resolved_nyx_lights() == list(NYX_DEFAULT_LIGHTS)


# -- F: properties that must NOT be invented ---------------------------------------------


def test_unsupported_light_properties_are_not_mapped():
    """radius / length / softness / ambient have no counterpart in the installed plugin."""
    light = _light("rig", "point", light_intensity=6001.0)
    light.pose = Pose(position=[0.0, 0.0, 2.0])
    light.light_radius = 0.21     # USD area-light shape
    light.light_length = 2.1      # USD cylinder-light shape
    (entry,) = _sim([light])._nyx_lights()
    assert set(entry) <= {"type", "pos", "dir", "range", "color", "intensity",
                          "inner_angle", "outer_angle"}
    for forbidden in ("radius", "length", "light_radius", "light_length", "softness",
                      "ambient", "area", "shape", "size"):
        assert forbidden not in entry


def test_directional_light_without_direction_fails_loudly():
    light = _light("key", "directional", light_intensity=3.0)
    with pytest.raises(ValueError, match="light_direction"):
        _sim([light])._nyx_lights()


def test_renderer_native_intensity_is_not_usd_scaled():
    """The USD intensity scale applies to USD rigs, not to renderer-native lights."""
    native = _light("key", "directional", light_direction=(0.0, 0.0, -1.0), light_intensity=3.0)
    legacy = _light("rig", "CylinderLight", light_intensity=6001.0)
    legacy.pose = Pose(position=[0.0, 0.0, 0.0])
    sim = _sim([native, legacy])
    assert sim._light_intensity(native) == 3.0
    assert sim._light_intensity(legacy) == pytest.approx(6001.0 * 1e-4)


# -- structural signature ----------------------------------------------------------------


def test_light_changes_alter_the_nyx_structural_signature():
    """Nyx bakes lights at build time, so a different light set must force a rebuild."""
    a = _light("key", "directional", light_direction=(-0.6, -0.4, -1.0), light_intensity=3.0)
    b = _light("key", "directional", light_direction=(-0.6, -0.4, -1.0), light_intensity=5.0)
    c = _light("key", "directional", light_direction=(0.0, 0.0, -1.0), light_intensity=3.0)
    sig = lambda lights: _sim(lights)._nyx_light_signature()
    assert sig([a]) == sig([a])            # stable
    assert sig([a]) != sig([b])            # intensity change
    assert sig([a]) != sig([c])            # direction change
    assert sig([a]) != sig([a, a])         # light count change
    assert sig([]) == _sim([])._nyx_light_signature()


# -- G: ground surface -------------------------------------------------------------------


def test_ground_surface_constants_are_industrial_and_dielectric():
    assert GROUND_METALLIC == 0.0
    assert 0.65 <= GROUND_ROUGHNESS <= 0.75
    r, g, b = GROUND_COLOR
    assert all(0.25 <= c <= 0.6 for c in GROUND_COLOR), "expected a medium grey"
    assert max(GROUND_COLOR) - min(GROUND_COLOR) < 0.08, "expected a neutral grey"


@pytest.mark.parametrize("renderer", ["raster"])
def test_ground_entity_carries_the_authored_surface(renderer):
    """The built scene's ground really has those values -- not Genesis' default checker."""
    pytest.importorskip("genesis")
    import sys

    sys.path.insert(0, "scripts")
    from mc70_genesis_check import MC70ValidationTask

    from simple.engines.mujoco import MujocoSimulator

    task = MC70ValidationTask(width=320, height=180)
    mujoco_sim = MujocoSimulator(task, headless=True)
    mujoco_sim.update_layout()
    mujoco_sim.step(render=False)
    sim = GenesisSimulator(task, headless=True, renderer=renderer)
    sim.update_layout()
    try:
        surface = sim.ground.surface
        assert surface.metallic == GROUND_METALLIC
        assert surface.roughness == GROUND_ROUGHNESS
        np.testing.assert_allclose(surface.color[:3], GROUND_COLOR, atol=1e-6)

        # H: rendering advances no physics
        sim.step(mujoco_sim)
        sim.render()
        sim.assert_no_physics_advanced()
        assert sim.scene.t == 0
    finally:
        sim.close()


def test_usd_rig_with_numpy_centre_frame_maps_cleanly():
    """A randomizer may hand us numpy arrays, not lists.

    ``LightingDR`` stores a ``transforms3d`` quaternion straight into
    ``center_light_orientation``, so any ``value or default`` defaulting in the mapping
    raises "truth value of an array ... is ambiguous". Regression test for that.
    """
    t3d = pytest.importorskip("transforms3d")

    light = _light("Light_0_0", "CylinderLight", light_intensity=6001.0,
                   light_color_temperature=6001.0)
    light.light_color = None                       # exercise the colour-temperature path too
    light.pose = Pose(position=np.array([0.5, 0.0, 0.0]))
    light.center_light_postion = np.array([0.0, 0.0, 1.0])
    light.center_light_orientation = t3d.euler.euler2quat(0.0, 0.0, 0.0)

    (entry,) = _sim([light])._nyx_lights()
    assert entry["type"] == "point"
    np.testing.assert_allclose(entry["pos"], (0.5, 0.0, 1.0), atol=1e-9)
    assert entry["intensity"] == pytest.approx(6001.0 * 1e-4)
    assert len(entry["color"]) == 3
