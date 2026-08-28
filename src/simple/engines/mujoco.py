"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Dict, Tuple, Any, List

if TYPE_CHECKING:
    # from simple.core.asset import Asset
    # from simple.core.actor import Actor
    from simple.core.task import Task
    from simple.core.actor import RobotActor, ObjectActor, CameraEntity, ArticulatedObjectActor
    from simple.assets.primitive import Primitive # , Box
    # from simple.sensors.config import CameraCfg
    

import numpy as np
from simple.core.simulator import Simulator

from simple.core.object import SemanticAnnotated # , Object, SpatialAnnotated
# from simple.core.robot import Robot
from simple.robots.protocols import Controllable
from simple.utils import resolve_data_path
# from simple.assets.objects import ObjectsAsset
# from simple.assets.graspnet import Graspnet1BAsset
# from dm_control import mjcf
import mujoco

from PIL import Image
import os
import cv2
import transforms3d as t3d

xyzw_to_wxyz = lambda q: np.array([q[3], q[0], q[1], q[2]])

def _revive_egl_display() -> None:
    """Re-initialize MuJoCo's EGL display if another renderer in this process ended it.

    MuJoCo's EGL backend initializes one process-wide display and keeps it in a module
    global. Other renderers that share EGL -- Genesis and its pyrender rasterizer above
    all -- terminate the same display when their scene is destroyed, after which every
    later ``mujoco.Renderer`` fails at ``eglChooseConfig``. That only shows up when the two
    backends are used in sequence in one process, which is exactly what a test session
    does.

    ``eglInitialize`` on a live display is a documented no-op, so this is safe to call
    before every renderer. A display that cannot be revived is left alone: the real error
    should come from the renderer, not from here.
    """
    if os.environ.get("MUJOCO_GL", "").lower() != "egl":
        return
    try:
        from mujoco import egl as mujoco_egl
        from OpenGL import EGL
    except ImportError:
        return
    display = getattr(mujoco_egl, "EGL_DISPLAY", None)
    if display is None or display == EGL.EGL_NO_DISPLAY:
        return
    try:
        EGL.eglInitialize(display, None, None)
    except Exception as exc:  # noqa: BLE001 - diagnosing is the renderer's job
        print(f"[mujoco] could not revive the EGL display: {exc}")


class MujocoSimulator(Simulator):

    def __init__(self, task:Task, render_hz:int=30, physics_dt: float = 0.002, headless=True) -> None:
        self.task = task
        self.render_hz = task.metadata["render_hz"] if "render_hz" in self.task.metadata else render_hz
        self.physics_dt = task.metadata["physics_dt"] if "physics_dt" in self.task.metadata else physics_dt

        # TODO move to reset? 
        # self.mj_physics = None
        self.mj_worldbody = None
        self.robot_mjcf = None
        self.render_option = None
        self.renderers = {}
        self.default_camera_name = None
        self.render_step = 0
        self.last_action = [0 for _ in range(17)]#TODO

        self.viewer = None
        self.headless=headless
        
        self.need_gravity = self.task.metadata.get("need_gravity", False)
        self._is_sonic = None
        self.articulated_object_joints = None
        # canonical actor-instance id (layout actor key) -> MuJoCo body name
        self.mj_object_body_names: Dict[str, str] = {}
        self._mj_object_body_name_set: set[str] = set()
        self._camera_mount_warnings: set[tuple[str, str]] = set()

    def update_layout(self, **kwargs) -> None:
        # FIXME
        self._is_sonic = ("sonic_config" in kwargs)
        self._setup_scene(**kwargs)

    def step(self, render=True, render_robot_mask=False, **kwargs) -> Dict[str, np.ndarray] | None:
        if self.need_gravity:
            if self.task.robot.command is None:# probably resetting?
                mujoco.mj_step(self.mjModel, self.mjData, nstep=1)
            else:
                self.task.robot.step(self.task.robot.command, replay=self.task.robot.is_replay ,eval = self.task.robot.is_eval)
        else:
            timestep = self.mjModel.opt.timestep
            current_physics_time = self.mjData.time
            num_physics_steps = int(((self.render_step + 1) / self.render_hz - current_physics_time) // timestep)
            assert num_physics_steps > 0 and num_physics_steps < 100000, "warning: why so many physics steps?"
            mujoco.mj_step(self.mjModel, self.mjData, nstep=num_physics_steps)

        self.render_step += 1
        if self.viewer is not None:
            self.viewer.sync()

        # updata self.task.layout.objects pose, at beginning few steps don't update
        if self.render_step > 5:
            for objtype , mj_obj in self.mj_objects.items():
                self.task.layout.actors[objtype].pose.position = list(mj_obj.xpos)
                self.task.layout.actors[objtype].pose.quaternion = list(mj_obj.xquat)
            self.task.layout.actors["robot"].pose.position = list(np.round(self.mjData.qpos[:3], 3))
            self.task.layout.actors["robot"].pose.quaternion = list(np.round(self.mjData.qpos[3:7], 3))

        if render:
            return self.render(render_robot_mask)
    
    def set_states(self, states: Dict[str, Any]) -> None: 
        raise NotImplementedError

    def get_states(self) -> Dict[str, Any]:
        obj_positions = [mj_obj.xpos for mj_obj in self.mj_objects.values()]
        obj_orientations = [mj_obj.xquat for mj_obj in self.mj_objects.values()]
        # joint_state = np.array([joint.qpos[0] for joint in self.joints])
        joint_state = self.task.robot.get_robot_qpos()
        robot_position = np.round(self.mjData.qpos[:7], 4)
        if self.articulated_object_joints is not None:
            articulated_joints_state = {}
            for articulate_joint in self.articulated_object_joints:
                qpos = self.mjData.joint(articulate_joint).qpos[0]
                # Hinge angles are compared modulo 2*pi. A slide joint's value is a
                # distance, so wrapping it would silently teleport the part.
                if self.mjModel.joint(articulate_joint).type == mujoco.mjtJoint.mjJNT_HINGE:
                    qpos = (qpos + np.pi) % (2 * np.pi) - np.pi
                articulated_joints_state[articulate_joint] = qpos

            # An asset may name the body that carries it (`base_body`); otherwise fall back
            # to SIMPLE's `articulate_floating_base` / `articulate_base` naming convention.
            base_body = getattr(self._articulated_asset(), "base_body", None)
            if base_body is not None:
                body_ptr = self.mjData.body(base_body)
                articulate_object_position = np.round(
                    np.concatenate([body_ptr.xpos, body_ptr.xquat]), 4
                )
            else:
                try:
                    articulate_object_position = np.round(self.mjData.joint("articulate_floating_base").qpos, 4)
                except (KeyError, ValueError):
                    body_ptr = self.mjData.body("articulate_base")
                    combined_pos = np.concatenate([body_ptr.xpos, body_ptr.xquat])
                    articulate_object_position = np.round(combined_pos, 4)
            return [self.render_step, joint_state, self.obj_names, obj_positions, obj_orientations, robot_position, articulated_joints_state, articulate_object_position]
       
            
        else:
            return [self.render_step, joint_state, self.obj_names, obj_positions, obj_orientations, robot_position]


    def _setup_scene(self, **kwargs):
        from simple.core.actor import RobotActor, ObjectActor, ArticulatedObjectActor, CameraEntity
        from simple.assets.primitive import Primitive

        # https://mujoco.readthedocs.io/en/stable/computation/index.html
        # https://mujoco.readthedocs.io/en/stable/modeling.html#preventing-slip
        mjSpec = mujoco.MjSpec()
        mjSpec.option.timestep = self.physics_dt
        mjSpec.option.impratio = 10
        mjSpec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        mjSpec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        mjSpec.option.noslip_iterations = 2
        
        mj_worldbody = mjSpec.worldbody
        
        mj_worldbody.add_light(
            # type="directional_light",
            pos=[0, 0, 1.5], 
            dir=[0, 0, -1],
            # directional=True, 
            castshadow=False,
            # ambient=1.5
        )

        # canonical actor-instance id (the layout actor key) -> MuJoCo body name
        self._mj_object_body_name_set: set[str] = set()
        self.mj_object_body_names: Dict[str, str] = {}
        for objtype, actor in self.task.layout.actors.items():
            if isinstance(actor, ObjectActor):
                # This is a string, which means it's a name of an asset
                # asset = self.task.layout.assets[actor]
                # actor = Actor.from_asset(asset)
                self.mj_object_body_names[objtype] = self._build_object(
                    mjSpec, mj_worldbody, actor, actor_id=objtype
                )
            elif isinstance(actor, RobotActor):
                self._build_robot(mjSpec, mj_worldbody, actor) # HACK make sure called first
            elif isinstance(actor, Primitive):
                self._build_primitive(mjSpec, mj_worldbody, actor, table_name=objtype)
            elif isinstance(actor, ArticulatedObjectActor):
                self._build_articulated_object(mjSpec, mj_worldbody, actor)
            else:
                raise TypeError(f"Unsupported actor type: {type(actor)}")
            
        self.mj_worldbody = mj_worldbody

        for cname, camera in self.task.layout.cameras.items():
            self._build_camera(cname, camera)

        if not self._is_sonic:
            table = self.task.layout.scene.table
            if getattr(self.task, "keep_ground_at_world_origin", False):
                z_minus = 0.0
            else:
                z_minus = table.pose.position[2] + 0.5 * table.size[2]
            if hasattr(self.task.robot, "z_offset"):
                # HACK for vega robot base height
                z_minus += self.task.robot.z_offset-self.robot_z
        else:
            z_minus = 0.0

        # add ground plane
        #
        # The checkerboard material is defined by the robot MJCF (the G1 family ships a
        # `groundplane` material), so it is only referenced when the attached robot actually
        # provides it -- otherwise compiling fails on a dangling material reference.
        ground_kwargs = {}
        if any(material.name == "groundplane" for material in mjSpec.materials):
            ground_kwargs["material"] = "groundplane"
        ground = mj_worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE,  # type: ignore
            name="ground",
            size=[0, 0, 1],
            pos=[0, 0, -z_minus],
            **ground_kwargs,
        )
        # add some friction for contact stability
        ground.friction = [1.0, 0.005, 0.0001]  # [sliding, torsional, rolling]

        # 5. disable gravity (for better PID control of arms)
        self.mjModel=mjSpec.compile()
        self.mjData=mujoco.MjData(self.mjModel)
        self.mjSpec=mjSpec

        if not self.need_gravity:
            self.mjModel.opt.gravity= (0,0,0) # type: ignore
            # physics = mjcf.Physics.from_mjcf_model(mjcf_model)
            # physics.model.opt.gravity= (0,0,0) # type: ignore
            pseudo_gravity = np.zeros(6)
            pseudo_gravity[2] = -9.81 * 0.1#0.1 # 0.1 is the mass of the object. When changing the mass, this value should be changed accordingly!
        else:
            self.mjModel.opt.gravity = (0,0,-9.81)
            pseudo_gravity = np.zeros(6)
            pseudo_gravity[2] = -9.81 * 0.1

        mj_objects = {}
        obj_names = []
        for objtype, actor in self.task.layout.actors.items():
            if isinstance(actor, ObjectActor):
                # Instance-unique body name resolved while building the model above.
                label = self.mj_object_body_names[objtype]
                name = actor.asset.uid
                uid = actor.asset.uid
                if isinstance(actor.asset, SemanticAnnotated):
                    name = actor.asset.name
                    uid = actor.asset.uid
                # mj_obj=physics.data.body(f"{label}")
                # mj_obj.xfrc_applied = pseudo_gravity
                mj_obj=self.mjData.body(f"{label}")
                if objtype == "container":
                    gravity= pseudo_gravity.copy()
                    gravity[2] = -9.81*1
                    mj_obj.xfrc_applied = gravity
                else:
                    mj_obj.xfrc_applied = pseudo_gravity
                mj_objects[objtype] = mj_obj
                obj_names.append(label)

        self.mj_objects = mj_objects
        self.obj_names = obj_names

        # if isinstance(self.task.robot, Controllable):
        #     self.task.robot.initialize_controller(data)

        # 6. setup control
        assert isinstance(self.task.robot, Controllable), "Task robot is None."
        self.joints, self.actuators=self.task.robot.setup_control(self.mjData, self.mjModel, mjSpec=self.mjSpec)
        
        
        if self.articulated_object_joints is not None:
            articulate_joint_qpos = self._articulated_asset().articulate_init_joint_qpos
            if articulate_joint_qpos is not None:
                for joint_name, qpos in articulate_joint_qpos.items():
                    self.mjData.joint(joint_name).qpos[0] = qpos



        

        # CHECK
        mujoco.mj_forward(self.mjModel, self.mjData)

        # 8. rendering
        self.render_option = mujoco.MjvOption() # type: ignore
        mujoco.mjv_defaultOption(self.render_option) # type: ignore
        # self.render_option.flags[mujoco.mjtVisFlag.mjVIS_CONVEXHULL] = 1 # type: ignore

        # in case of forgetting to close the env before reset
        if (hasattr(self, "renderers") and len(self.renderers) > 0):
            self.close()

        self.renderers = {}
        _revive_egl_display()
        for cname, camera in self.task.layout.cameras.items():
            self.renderers[cname] = mujoco.Renderer(
                self.mjModel,
                height=camera.resolution[1],
                width=camera.resolution[0]
            ) # type: ignore

        if not self._is_sonic:
            if self.viewer is not None:
                self.viewer.close()

            if not self.headless:
                # This will display the int running physics
                from mujoco import viewer
                self.viewer = viewer.launch_passive(self.mjModel, self.mjData)
            
        # ?. reset render step
        self.render_step = 0

    def _build_object(self, mjSpec, mjWorld, actor: ObjectActor, actor_id: str | None = None):
        """Build one object instance. Returns the MuJoCo body name it was given.

        MuJoCo names are unique per model, so the semantic asset label can only name one
        instance: a second actor holding the same asset would collide. The label is kept
        (so existing models, datasets and the Isaac backend are unchanged) whenever it is
        still free, and later instances of the same asset get a name qualified with their
        canonical actor-instance id -- the key of the actor in ``layout.actors``.
        """
        # asset_id = actor.asset.uid

        # TODO primitive types
        collision_meshes = actor.asset.collision_meshes_mujoco
        num_convex = len(collision_meshes)

        label = actor.asset.uid
        name = actor.asset.uid
        if isinstance(actor.asset, SemanticAnnotated):
            label = actor.asset.label
            name = actor.asset.name

        if label in self._mj_object_body_name_set:
            if actor_id is None:
                raise ValueError(
                    f"[mujoco] two object actors share the asset label '{label}' but no "
                    "canonical actor id was given to disambiguate them"
                )
            label = f"{label}__{actor_id}"
            if label in self._mj_object_body_name_set:
                raise ValueError(f"[mujoco] duplicate object body name '{label}'")
        self._mj_object_body_name_set.add(label)

        for i in range(num_convex):
            mjSpec.add_mesh(
                name=f'{label}_mesh_convex{i}', 
                file=collision_meshes[i],
            )

        mj_obj=mjWorld.add_body(
            name=label, 
            pos=actor.pose.position, 
            quat=actor.pose.quaternion)


        num_convex = len(collision_meshes)
        for i in range(num_convex):
            mj_obj.add_geom(
                name=f"{label}_convex_{i}", 
                meshname=f"{label}_mesh_convex{i}", 
                type=mujoco.mjtGeom.mjGEOM_MESH,
                # opposing slip in the tangent plane, rotation around the contact normal 
                # and rotation around the two axes of the tangent plane
                condim=4,  
                # total mass 0.1 helps preventing slipping
                mass=0.1/num_convex, 
                # rubber on rough ground: large static, sliding and torisonal friction
                friction=[0.8, 0.05, 0.005],  
                rgba=[1, 1, 1, 1],
                # stiff contact and no oscillation
                solref = [0.005, 2]
            )
        mj_obj.add_freejoint(name=f'{label}_joint')
        return label

    
    def _articulated_asset(self):
        """The layout's articulated asset, whatever the actor is keyed under."""
        from simple.core.actor import ArticulatedObjectActor

        for actor in self.task.layout.actors.values():
            if isinstance(actor, ArticulatedObjectActor):
                return actor.asset
        raise KeyError("[mujoco] no ArticulatedObjectActor in the layout")

    def _build_articulated_object(self, mjSpec, mjWorld, actor: ArticulatedObjectActor):
        """Build the articulated object in the Mujoco simulator."""
        articulated_object_mjcf = mujoco.MjSpec.from_file(resolve_data_path(actor.asset.mjcf_path, auto_download=True))
        # for geom in articulated_object_mjcf.geoms:
        #     geom.density = 30.0

        geoms = articulated_object_mjcf.geoms
        num_geoms = len(geoms)
        
        # if num_geoms > 0:
           
        #     target_total_mass = 2  
        #     mass_per_geom = target_total_mass / num_geoms
            
        #     for geom in geoms:
        #         geom.mass = mass_per_geom

        # Which joints of the asset are tracked. An asset may declare them (`movable_joints`),
        # which lets a model keep its own readable joint names; otherwise fall back to
        # SIMPLE's `articulate_joint*` naming convention.
        declared = getattr(actor.asset, "movable_joints", None)
        available = [joint.name for joint in articulated_object_mjcf.joints if joint.name]
        if declared:
            missing = [name for name in declared if name not in available]
            if missing:
                raise KeyError(
                    f"[mujoco] articulated asset '{actor.asset.uid}' declares joints that "
                    f"its MJCF does not define: {missing}"
                )
            self.articulated_object_joints = list(declared)
        else:
            self.articulated_object_joints = [
                name for name in available if name.startswith("articulate_joint")
            ]


        frame = mjWorld.add_frame(pos=actor.pose.position, quat=actor.pose.quaternion)
        mjSpec.attach(articulated_object_mjcf, frame=frame)
        self.articulated_object_mjcf = articulated_object_mjcf

    # def _build_articulated_object(self, mjSpec, mjWorld, actor: ArticulatedObjectActor):
    #     """Build the articulated object in the Mujoco simulator with volume-proportional mass."""
    #     articulated_object_mjcf = mujoco.MjSpec.from_file(resolve_data_path(actor.asset.mjcf_path, auto_download=True))
        
    #     # --- Step 1: Perform a "dummy compile" with a base density to probe the total volume ---
    #     base_density = 1000.0  # Assume an initial density of 1000 kg/m^3 (density of water)
    #     for geom in articulated_object_mjcf.geoms:
    #         # CRITICAL: mass must be strictly 0.0 so MuJoCo calculates mass using density * volume.
    #         # Note: Ensure your XML has <compiler boundmass="0.001" boundinertia="0.000001" /> 
    #         # to prevent crashes on zero-volume geoms.
    #         geom.mass = 0.0  
    #         geom.density = base_density
            
    #     # Compile a temporary model. This is very fast and forces MuJoCo to compute 
    #     # the exact volumes, inertias, and masses under the hood.
    #     temp_model = articulated_object_mjcf.compile()
        
    #     # Get the current total mass calculated using the base_density
    #     current_total_mass = sum(temp_model.body_mass)
        
    #     # --- Step 2: Calculate the true density required to hit the target mass ---
    #     target_total_mass = 2.0  # The strict total mass you want for the object
        
    #     if current_total_mass > 0:
    #         # Scale factor = Target Mass / Current Mass
    #         density_scale = target_total_mass / current_total_mass
    #         target_density = base_density * density_scale
            
    #         # --- Step 3: Apply the correct density back to all geometries ---
    #         for geom in articulated_object_mjcf.geoms:
    #             geom.mass = 0.0             # Ensure mass is still 0.0 to force density usage
    #             geom.density = target_density

    #     # Finally, attach the perfectly balanced object to the main world frame
    #     frame = mjWorld.add_frame(pos=actor.pose.position, quat=actor.pose.quaternion)
    #     mjSpec.attach(articulated_object_mjcf, frame=frame)
        
    #     self.articulated_object_mjcf = articulated_object_mjcf


        
      





    def _build_robot(self, mjSpec, mjWorld, actor: RobotActor):
        """Build the robot in the Mujoco simulator."""
        # try: 
        # 1. resolve some local file path which is need to run the script
        robot_mjcf=mujoco.MjSpec.from_file(resolve_data_path(actor.robot.mjcf_path, auto_download=True))
        # except FileNotFoundError:
        #     # 2. catch file not found error if files are not auto-downloaded
        #     from huggingface_hub import snapshot_download
        #     local_data_dir =self.resolve_data_path()
        #     # robot=actor.robot.mjcf_path.split('/')[-2]
        #     print(f"Auto downloading assets to {local_data_dir} ...")
        #     # # 3. Now auto download it using huggingface-hub
        #     snapshot_download(
        #         repo_id="SIMPLE-org/SIMPLE",
        #         allow_patterns=["robots.zip"],
        #         local_dir=local_data_dir,
        #         repo_type="dataset",
        #         # resume_download=True,
        #         token="YOUR_HF_TOKEN",
        #     )
        #     # 4. unzip the downloaded zip file
        #     import zipfile
        #     zip_path = os.path.join(local_data_dir, "robots.zip")
        #     with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        #         zip_ref.extractall(local_data_dir)
        #     if os.path.exists(zip_path):
        #         os.remove(zip_path)
        #         print(f"Deleted {zip_path}")

        #     robot_mjcf=mujoco.MjSpec.from_file(self.resolve_data_path(actor.robot.mjcf_path))

        for g in robot_mjcf.geoms:
            if "hand" in (g.name or g.meshname) or "gripper" in (g.name or g.meshname):
                # This solimp and solref comes from the Shadow Hand xml
                # They can generate larger force with smaller penetration
                # The body will be more "rigid" and less "soft"
                g.solimp[:3] = [0.9, 0.99, 0.0001]
                g.solref[:2] = [0.005, 1]

        self.robot_z = actor.pose.position[2]
        frame=mjWorld.add_frame(pos=actor.pose.position,quat=actor.pose.quaternion) 
        mjSpec.attach(robot_mjcf,frame=frame)

        self.robot_mjcf = robot_mjcf

    def _build_primitive(self, mjSpec, mjWorld, actor: Primitive, table_name: str = 'table'):
        from simple.assets.primitive import Box
        if isinstance(actor, Box):
            table_size = 0.5 * np.array(actor.size)
            table_position = actor.pose.position.copy()
            default_table_z = -0.5 * actor.size[2]
            if (
                not self._is_sonic
                and table_name == 'table'
                and np.isclose(table_position[2], default_table_z)
            ):
                table_z = - 0.5 * actor.size[2] 
                table_position[2] = table_z 
            
            table=mjWorld.add_body(name=table_name,
                                   pos=table_position,
                                   quat=actor.pose.quaternion)
            # Use table_name as geom name to avoid conflicts when multiple tables exist
            table.add_geom(name=f"{table_name}_geom",
                           type=mujoco.mjtGeom.mjGEOM_BOX, 
                           size=table_size,
                           condim=6, 
                           friction=[2, 0.04, 0.0005], # 0.8
                           priority=10,)
        else:
            raise TypeError(f"Unsupported primitive type: {type(actor)}")

    def _mujoco_camera_intrinsic_kwargs(self, camera: CameraEntity) -> dict[str, Any]:
        if camera.cam_cfg.intrinsics is None:
            W, H = camera.resolution
            fovy = 2 * np.arctan(H / (2 * camera.fy)) * 180 / np.pi
            return {"fovy": fovy}

        W, H = camera.resolution
        return {
            "fovy": 0.0,
            "resolution": [int(W), int(H)],
            "sensor_size": [float(W), float(H)],
            "focal_pixel": [float(camera.fx), float(camera.fy)],
            "principal_pixel": [
                float(camera.cx - 0.5 * W),
                float(camera.cy - 0.5 * H),
            ],
        }

    @staticmethod
    def _set_mujoco_camera_attr(mj_camera, names: tuple[str, ...], value) -> bool:
        for name in names:
            if hasattr(mj_camera, name):
                setattr(mj_camera, name, value)
                return True
        return False

    def _apply_mujoco_camera_intrinsics(self, mj_camera, camera: CameraEntity) -> None:
        if camera.cam_cfg.intrinsics is None:
            return

        W, H = camera.resolution
        self._set_mujoco_camera_attr(mj_camera, ("fovy",), 0.0)
        self._set_mujoco_camera_attr(mj_camera, ("resolution",), [int(W), int(H)])
        self._set_mujoco_camera_attr(
            mj_camera,
            ("sensor_size", "sensorsize"),
            [float(W), float(H)],
        )
        self._set_mujoco_camera_attr(
            mj_camera,
            ("focal_pixel", "focalpixel"),
            [float(camera.fx), float(camera.fy)],
        )
        self._set_mujoco_camera_attr(
            mj_camera,
            ("principal_pixel", "principalpixel"),
            [
                float(camera.cx - 0.5 * W),
                float(camera.cy - 0.5 * H),
            ],
        )

    def _add_mujoco_camera(self, parent, camera: CameraEntity, **kwargs) -> None:
        intrinsic_kwargs = self._mujoco_camera_intrinsic_kwargs(camera)
        try:
            mj_camera = parent.add_camera(**kwargs, **intrinsic_kwargs)
        except TypeError:
            W, H = camera.resolution
            fovy = 2 * np.arctan(H / (2 * camera.fy)) * 180 / np.pi
            mj_camera = parent.add_camera(**kwargs, fovy=fovy)
            self._apply_mujoco_camera_intrinsics(mj_camera, camera)
        else:
            self._apply_mujoco_camera_intrinsics(mj_camera, camera)

    def _find_body(self, body_name: str):
        """Body of the model under construction, or None. Names come from the attached MJCFs."""
        for body in self.mj_worldbody.find_all('body'):
            if body.name == body_name:
                return body
        return None

    def _resolve_camera_mount(self, cname: str, camera: CameraEntity):
        """Resolve where a camera is bolted on, as a (parent body, mount) pair.

        Order: the robot's declared :attr:`Robot.camera_mounts` (MuJoCo body names), then
        the Isaac-side ``wrist_cam_link`` / ``head_cam_link`` names in case that robot uses
        the same naming in both formats. Returns ``(None, None)`` for world-mounted cameras
        and for robots that declare no usable mount -- the caller then keeps the legacy
        static camera and says so, rather than silently attaching to the wrong link.
        """
        from simple.core.robot import CameraMount

        robot = self.task.robot
        mount = robot.camera_mount(cname, camera.mount) if hasattr(robot, "camera_mount") else None
        if mount is not None:
            parent = self._find_body(mount.parent_link)
            if parent is not None:
                return parent, mount
            self._warn_camera_mount(
                cname,
                f"robot '{robot.uid}' declares mount link '{mount.parent_link}' for "
                f"'{camera.mount}' but the MuJoCo model has no such body",
            )

        # Fall back to the Isaac link name when the two formats happen to agree.
        legacy_link = None
        if camera.mount == "eye_in_hand":
            legacy_link = getattr(robot, "wrist_cam_link", None)
            if legacy_link and "left" in cname:
                legacy_link = legacy_link.replace("right", "left")
        elif camera.mount == "eye_in_head":
            legacy_link = getattr(robot, "head_cam_link", None)
        if legacy_link:
            parent = self._find_body(legacy_link)
            if parent is not None:
                return parent, CameraMount(legacy_link)
            self._warn_camera_mount(
                cname,
                f"neither a declared mount nor '{legacy_link}' exists as a MuJoCo body; "
                "the camera stays world-mounted and will NOT follow the robot",
            )
        return None, None

    def _warn_camera_mount(self, cname: str, message: str) -> None:
        key = (self.task.robot.uid, cname)
        if key in self._camera_mount_warnings:
            return
        self._camera_mount_warnings.add(key)
        print(f"[mujoco] camera '{cname}': {message}")

    def _build_camera(self, cname:str, camera: CameraEntity):
        """Add the MuJoCo camera for one layout camera.

        ``eye_on_base`` cameras live in the world; ``eye_in_hand`` / ``eye_in_head`` cameras
        are attached to the body the robot's camera mount names, so MuJoCo's forward
        kinematics move them with the embodiment (this is also what makes them correct for
        the Genesis backend, which reads ``cam_xpos``/``cam_xmat`` straight out of MuJoCo).
        """
        # SIMPLE camera poses use the Isaac "world" camera axes (+X forward, +Z up); MuJoCo
        # cameras look down -Z with +Y up, hence this fixed change of basis.
        q_isaac_mujoco = t3d.quaternions.mat2quat(np.array([
            [ 0,  0, -1],
            [-1,  0,  0],
            [ 0,  1,  0]
        ]))
        if camera.mount == "eye_on_base":
            # cam_pose = self.task.layout.actors["robot"].pose * camera.pose
            cam_pose = camera.pose
            cam_q = t3d.quaternions.qmult(cam_pose.quaternion, q_isaac_mujoco)

            self._add_mujoco_camera(
                self.mj_worldbody,
                camera,
                name=cname,
                pos=cam_pose.position,
                quat=cam_q,
            )
            return

        if camera.mount not in ("eye_in_hand", "eye_in_head"):
            raise ValueError(f"Unsupported camera mount: {camera.mount}")

        parent, mount = self._resolve_camera_mount(cname, camera)
        if parent is None:
            # No mount could be resolved for this robot: keep the historical placeholder
            # camera so the task still runs, having warned that it does not follow the arm.
            self._add_mujoco_camera(
                self.mj_worldbody,
                camera,
                name=cname,
                pos=[1.5, 0., 0.8],  #  FIXME placeholder pose, not an embodiment mount
                xyaxes=[0,1,0,-0.5,0,1],
            )
            return

        # Mount and camera offsets compose the way SIMPLE has always composed them: the
        # camera's own offset is expressed in the parent-link frame (as it is in Isaac,
        # where the camera prim is a sibling of the mount under the link), so translations
        # add and rotations multiply. This keeps the head extrinsics and the stereo
        # baseline byte-identical to the previous hard-coded values.
        mount_pos = np.asarray(mount.position, dtype=np.float64)
        mount_quat = np.asarray(mount.quaternion, dtype=np.float64)
        cam_pos = mount_pos + np.asarray(camera.pose.position, dtype=np.float64)
        cam_quat = t3d.quaternions.qmult(
            t3d.quaternions.qmult(mount_quat, np.asarray(camera.pose.quaternion, dtype=np.float64)),
            q_isaac_mujoco,
        )
        self._add_mujoco_camera(parent, camera, name=cname, pos=cam_pos, quat=cam_quat)

    def get_robot_qpos(self) -> dict[str,float]:
        from simple.robots.protocols import Controllable
        if not isinstance(self.task.robot, Controllable):
            raise TypeError("The task robot is not a Robot instance.")
        return self.task.robot.get_robot_qpos()
    
    def get_actuators_action(self) -> dict[str,float]:
        from simple.robots.protocols import Controllable
        if not isinstance(self.task.robot, Controllable):
            raise TypeError("The task robot is not a Robot instance.")
        return self.task.robot.get_actuators_action()
    
    def apply_action(self, action_cmd) -> None: # target_qpos
        applied_action=self.task.robot.apply_action(action_cmd) # target_qpos[:self.task.robot.dof]
        self.last_action = applied_action
    
    # def apply_action_command(self, action_command):
    #     for act in action_command:
    #         self.actuators[act[0]].ctrl = act[1]
    #         self.last_action[act[0]] = act[1]

    def set_robot_qpos(self, qpos):
        joint_names = list(self.joints.keys())

        if len(qpos) > len(joint_names):
            qpos = qpos[:len(joint_names)]
        
        for joint_name, q in zip(joint_names, qpos):
            self.joints[joint_name].qpos = q
            self.joints[joint_name].qvel = 0
            self.joints[joint_name].qacc = 0

    def set_object_poses(self, obj_names, obj_positions, obj_orientations):
        for _, (name, p, q) in enumerate(zip(obj_names, obj_positions, obj_orientations)):
            self.mjData.joint(f"{name}_joint").qpos = np.concatenate([p, q], axis=0)
    
    def _robot_mask_geom_ids(self) -> set[int]:
        from simple.core.actor import ObjectActor
        from simple.assets.primitive import Primitive

        excluded_geom_names = {"ground"}
        excluded_body_names = {"world"}

        for actor_name, actor in self.task.layout.actors.items():
            if isinstance(actor, ObjectActor):
                excluded_body_names.add(actor.asset.uid)
            elif isinstance(actor, Primitive):
                excluded_body_names.add(actor_name)
                excluded_geom_names.add(f"{actor_name}_geom")

        robot_geom_ids: set[int] = set()
        for geom_id in range(self.mj_physics_model.ngeom):
            geom_name = mujoco.mj_id2name(self.mj_physics_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            if geom_name in excluded_geom_names:
                continue
            body_id = int(self.mj_physics_model.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(self.mj_physics_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if body_name in excluded_body_names:
                continue
            robot_geom_ids.add(int(geom_id))
        return robot_geom_ids

    def _render_robot_mask(self, renderer, camera_name: str, color: np.ndarray, robot_geom_ids: set[int]) -> np.ndarray:
        original_rgba = self.mj_physics_model.geom_rgba[sorted(robot_geom_ids)].copy()
        try:
            self.mj_physics_model.geom_rgba[sorted(robot_geom_ids), 3] = 0.0
            renderer.update_scene(
                self.mj_physics_data,
                scene_option=self.render_option,
                camera=camera_name,
            )
            background = renderer.render()[..., :3].astype(np.uint8)
        finally:
            self.mj_physics_model.geom_rgba[sorted(robot_geom_ids)] = original_rgba
            renderer.update_scene(
                self.mj_physics_data,
                scene_option=self.render_option,
                camera=camera_name,
            )

        color_i16 = color.astype(np.int16)
        background_i16 = background.astype(np.int16)
        return np.any(np.abs(color_i16 - background_i16) > 2, axis=-1)

    def render(self, render_robot_mask: bool | str = False) -> Dict[str, np.ndarray]:
        image_observations = {}
        mask_camera_name = None
        if isinstance(render_robot_mask, str):
            mask_camera_name = render_robot_mask
        elif render_robot_mask:
            mask_camera_name = "front_stereo_left"

        robot_geom_ids = self._robot_mask_geom_ids() if mask_camera_name is not None else set()
        for mjCamera in self.mj_worldbody.find_all('camera'):
            renderer = self.renderers[mjCamera.name]
            if renderer is None:
                continue
            
            # with self._telemetry.timer(f"render.updatescene.{mjCamera.name}"):
            renderer.update_scene(
                self.mjData, 
                scene_option=self.render_option, 
                camera=mjCamera.name
            )
            # with self._telemetry.timer(f"render.render.{mjCamera.name}"):
            render_product = renderer.render()
            color = render_product[..., :3].astype(np.uint8) if render_product.dtype != np.uint8 else render_product[..., :3]
            image_observations[mjCamera.name] = color

            # with self._telemetry.timer(f"render.mask.{mjCamera.name}"):
            if render_robot_mask and mjCamera.name == "front_stereo_left": # FIXME:
                renderer.enable_segmentation_rendering()
                try:
                    out = renderer.render()[...,0]
                    panda_geom_ids = []
                    for geom_id in np.unique(out):
                        if "panda" in self.mjModel.id2name(geom_id, 'geom'): # FIXME
                            panda_geom_ids.append(geom_id)

                    panda_mask = np.zeros_like(out, dtype=bool)
                    for pgid in panda_geom_ids:
                        panda_mask = np.logical_or(panda_mask, out == pgid)
                except:
                    robot_mask = np.ones_like(color[...,0], dtype=bool) # not sure why render seg fails
                image_observations["robot_mask"] = robot_mask
                
        return image_observations
    
    def close(self):
        # print("Closing Mujoco simulator...")
        if hasattr(self, "renderers") and self.renderers:
            for renderer in self.renderers.values():
                try:
                    renderer.close()
                except Exception:
                    # Freeing an EGL context fails once something else has already torn the
                    # EGL display down -- which happens when another renderer in the same
                    # process (Isaac Sim, Genesis, Nyx) shuts down first. Clear MuJoCo's
                    # references after that harmless race so its destructors do not retry
                    # the same invalid EGL operation and print an "Exception ignored" trace.
                    gl_context = getattr(renderer, "_gl_context", None)
                    if gl_context is not None:
                        try:
                            gl_context._context = None
                        except Exception:
                            pass
                    renderer._gl_context = None
                    renderer._mjr_context = None
            self.renderers = {}
