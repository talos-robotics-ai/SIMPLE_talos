"""Scratch GLB smoke test (NOT part of SIMPLE). Visual-only: no rigid solver, no Scene.step()."""
import argparse, os, numpy as np, genesis as gs

ap = argparse.ArgumentParser()
ap.add_argument("--door", required=True)
ap.add_argument("--static", required=True)
ap.add_argument("--renderer", default="raster")
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="v")
ap.add_argument("--offsets", default="0.0,-0.78")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

gs.init(backend=gs.gpu, logging_level="warning")
renderer = gs.renderers.Rasterizer() if a.renderer == "raster" else gs.renderers.RayTracer()
scene = gs.Scene(
    show_viewer=False,
    renderer=renderer,
    vis_options=gs.options.VisOptions(ambient_light=(0.35, 0.35, 0.36), shadow=False, plane_reflection=False),
    rigid_options=gs.options.RigidOptions(enable_collision=False, enable_joint_limit=False),
)
mk = lambda f: gs.morphs.Mesh(file=f, fixed=True, collision=False, visualization=True,
                              group_by_material=True, convexify=False, merge_submeshes_for_collision=False)
stat = scene.add_entity(mk(a.static), material=gs.materials.Kinematic())
door = scene.add_entity(mk(a.door),   material=gs.materials.Kinematic())
cams = {
  "front": scene.add_camera(res=(1280, 1000), pos=(-13.80, 18.6, 1.60), lookat=(-13.80, 24.2, 1.50), fov=32, GUI=False),
  "iso":   scene.add_camera(res=(1280, 1000), pos=(-17.6, 19.4, 3.30), lookat=(-13.85, 24.5, 1.55), fov=40, GUI=False),
}
scene.build()
def vaabb(ent):
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for vg in ent.vgeoms:
        v = vg.get_vverts()
        v = np.asarray(v.cpu() if hasattr(v, "cpu") else v).reshape(-1, 3)
        lo = np.minimum(lo, v.min(0)); hi = np.maximum(hi, v.max(0))
    return np.round(np.stack([lo, hi]), 4).tolist()
print("STATIC_AABB", vaabb(stat), "vgeoms:", len(stat.vgeoms))
print("DOOR_AABB  ", vaabb(door), "vgeoms:", len(door.vgeoms))
base = door.get_pos().cpu().numpy().copy()
for off in [float(x) for x in a.offsets.split(",")]:
    door.set_pos(gs.tensor(base + np.array([off, 0.0, 0.0], dtype=np.float32)))
    scene.visualizer.update(force=True)
    first = True
    for name, cam in cams.items():
        img = cam.render(rgb=True, force_render=first)[0]
        first = False
        import PIL.Image as I
        p = os.path.join(a.out, f"{a.tag}_{a.renderer}_{name}_off{off:+.2f}.png")
        I.fromarray(img).save(p)
        print("WROTE", p)
    print(f"  off={off:+.2f} door pos={np.round(door.get_pos().cpu().numpy(),4).tolist()}")
print("SMOKE_DONE")
