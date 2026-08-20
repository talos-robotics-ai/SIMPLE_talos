"""Probe: can Nyx show the glass at all if surface.opacity is set pre-build?"""
import sys, numpy as np, genesis as gs
from PIL import Image
from gs_nyx import nyx_py_renderer as npr
from gs_nyx_plugin.nyx_camera_options import NyxCameraOptions
OP = float(sys.argv[1]); TAG = sys.argv[2]
LIGHTS=[{"type":"directional","dir":(-0.6,-0.4,-1.0),"color":(1,1,1),"intensity":3.0},
        {"type":"directional","dir":(0.7,0.5,-0.6),"color":(1,1,1),"intensity":1.0}]
gs.init(backend=gs.gpu, logging_level="warning")
sc=gs.Scene(show_viewer=False, renderer=gs.renderers.Rasterizer(),
            rigid_options=gs.options.RigidOptions(enable_collision=False, gravity=(0,0,0)))
mk=lambda f: gs.morphs.Mesh(file=f, fixed=True, collision=False, group_by_material=True, convexify=False)
st=sc.add_entity(mk("mc70_assets/export_test/mc70_static.glb"), material=gs.materials.Rigid())
dr=sc.add_entity(mk("mc70_assets/export_test/glass_variants/door_B_alpha_glass.glb"), material=gs.materials.Rigid())
# tag ONLY the glass vgeom (48 verts, FAMUP_VETRO base colour) before build
n=0
for ent in (st,dr):
    for vg in ent.vgeoms:
        c=getattr(getattr(vg.surface,"diffuse_texture",None),"color",None)
        if c is not None and abs(c[0]-0.80001)<1e-3 and abs(c[1]-0.774)<1e-3 and abs(c[2]-0.76263)<1e-3:
            vg._surface=gs.surfaces.Glass() if OP<0 else vg.surface
            if OP>=0: vg.surface.opacity=OP; vg.surface.roughness=0.05; vg.surface.metallic=0.0
            n+=1
            print("  tagged glass vgeom", vg.idx, "on", ent.uid, "nverts", vg.n_vverts)
print("glass vgeoms tagged:", n)
s=sc.add_sensor(NyxCameraOptions(res=(1280,1000), fov=32.0, near=0.05, far=100.0, spp=64,
        render_mode=npr.ERenderMode.FastPathTracer, denoise=True, lights=LIGHTS))
sc.build(); assert sc.t==0
s.update_camera_pose(pos=(-13.80,18.6,1.60), lookat=(-13.80,24.2,1.50), up=(0,0,1))
sc.visualizer.update_visual_states(force_render=True)
rgb=s.read().rgb
if rgb.ndim==4: rgb=rgb[0]
p=f"mc70_assets/export_test/renders/{TAG}_nyx_front_off+0.00.png"
Image.fromarray(np.ascontiguousarray(rgb.cpu().numpy())).save(p); print("WROTE",p,"scene.t",sc.t)
