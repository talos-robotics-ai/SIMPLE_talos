"""Scratch Nyx GLB smoke test (NOT part of SIMPLE). Scene.step() is never called."""
import argparse, os, numpy as np, genesis as gs
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--door", required=True); ap.add_argument("--static", required=True)
ap.add_argument("--out", required=True);  ap.add_argument("--tag", default="v")
ap.add_argument("--offsets", default="0.0,-0.78"); ap.add_argument("--spp", type=int, default=64)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

from gs_nyx import nyx_py_renderer as npr
from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions

LIGHTS = [
    {"type": "directional", "dir": (-0.6, -0.4, -1.0), "color": (1.0, 1.0, 1.0), "intensity": 3.0},
    {"type": "directional", "dir": (0.7, 0.5, -0.6),   "color": (1.0, 1.0, 1.0), "intensity": 1.0},
]
gs.init(backend=gs.gpu, logging_level="warning")
scene = gs.Scene(show_viewer=False, renderer=gs.renderers.Rasterizer(),
                 rigid_options=gs.options.RigidOptions(enable_collision=False, enable_joint_limit=False,
                                                       gravity=(0.0, 0.0, 0.0)))
mk = lambda f: gs.morphs.Mesh(file=f, fixed=True, collision=False, visualization=True,
                              group_by_material=True, convexify=False, merge_submeshes_for_collision=False)
# TEMPORARY NYX COMPATIBILITY WORKAROUND (see docs/source/user-guides/mujoco_genesis.md):
# the plugin only uploads RigidEntity transforms, so Nyx mode builds Rigid entities.
stat = scene.add_entity(mk(a.static), material=gs.materials.Rigid())
door = scene.add_entity(mk(a.door),   material=gs.materials.Rigid())

VIEWS = {"front": ((-13.80, 18.6, 1.60), (-13.80, 24.2, 1.50), 32.0),
         "iso":   ((-17.6, 19.4, 3.30),  (-13.85, 24.5, 1.55), 40.0)}
sensors = {n: scene.add_sensor(NyxCameraOptions(res=(1280, 1000), fov=f, near=0.05, far=100.0,
             spp=a.spp, render_mode=npr.ERenderMode.FastPathTracer, denoise=True, lights=LIGHTS))
           for n, (p, l, f) in VIEWS.items()}
scene.build()
assert scene.t == 0, scene.t
base = door.get_pos().cpu().numpy().copy()
for off in [float(x) for x in a.offsets.split(",")]:
    door.set_pos(gs.tensor(base + np.array([off, 0.0, 0.0], dtype=np.float32)))
    for n, (p, l, f) in VIEWS.items():
        sensors[n].update_camera_pose(pos=p, lookat=l, up=(0.0, 0.0, 1.0))
    scene.visualizer.update_visual_states(force_render=True)
    for n in VIEWS:
        rgb = sensors[n].read().rgb
        if rgb.ndim == 4: rgb = rgb[0]
        img = np.ascontiguousarray(rgb.cpu().numpy())
        pth = os.path.join(a.out, f"{a.tag}_nyx_{n}_off{off:+.2f}.png")
        Image.fromarray(img).save(pth); print("WROTE", pth)
    print(f"  off={off:+.2f} scene.t={scene.t} door pos={np.round(door.get_pos().cpu().numpy(),4).tolist()}")
assert scene.t == 0, f"Scene.step() was called! scene.t={scene.t}"
print("NYX_DONE scene.t==0 invariant held")
