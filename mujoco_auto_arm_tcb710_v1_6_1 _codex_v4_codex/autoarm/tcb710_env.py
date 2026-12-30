"""TCB710 native MuJoCo backend with the v1.4 Episode/Replay public contract.

Uses the supplied TCB710 URDF link geometry and seven true joint axes / ranges.
It deliberately does NOT call robosuite's Panda model. The task scene is a
minimal PickPlaceCan-compatible scene with the supplied articulated 4C2 gripper.

Requires the official `mujoco` Python binding (separate from `mujoco-py`).
Simulator success and physical calibration must be verified on Ubuntu.
"""
from __future__ import annotations

import math
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .pose_utils import quat_local_error
from .tcb710_control import (inverse_dynamics_servo, motion_settings, controller_version)
from .tcb710_model import JOINT_NAMES, build_xml, MODEL_ROOT
from .product_assets import PRODUCTS, PRODUCT_ROOT, product_files
from .rattan_basket_assets import RATTAN_ROOT, rattan_files
from .chair_assets import CHAIR_ROOT, chair_files
from .gripper_4c2 import (GRIPPER_ROOT, ALL_JOINTS, MASTER_JOINT,
                          GRIPPER_OPEN, GRIPPER_CLOSED, GRIPPER_ACTUATOR,
                          FINGER_CONTACT_NAMES)


class _Data:
    """Keep native MjData API plus robosuite-like free-joint accessors."""
    def __init__(self, model, data, mj):
        object.__setattr__(self, '_model', model)
        object.__setattr__(self, '_data', data)
        object.__setattr__(self, '_mj', mj)

    def __getattr__(self, name):
        if name == 'body_xpos':
            return self._data.xpos
        if name == 'body_xquat':
            return self._data.xquat
        return getattr(self._data, name)

    def __setattr__(self, name, value):
        if name.startswith('_'):
            object.__setattr__(self, name, value)
        else:
            setattr(self._data, name, value)

    def get_joint_qpos(self, joint):
        idx=self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_JOINT, joint)
        if idx < 0:
            raise KeyError('Unknown joint: '+joint)
        adr=int(self._model.jnt_qposadr[idx])
        if int(self._model.jnt_type[idx]) == int(self._mj.mjtJoint.mjJNT_FREE):
            return np.asarray(self._data.qpos[adr:adr+7]).copy()
        return np.asarray(self._data.qpos[adr:adr+1]).copy()

    def set_joint_qpos(self, joint, values):
        idx=self._mj.mj_name2id(self._model, self._mj.mjtObj.mjOBJ_JOINT, joint)
        if idx < 0:
            raise KeyError('Unknown joint: '+joint)
        adr=int(self._model.jnt_qposadr[idx])
        count=7 if int(self._model.jnt_type[idx])==int(self._mj.mjtJoint.mjJNT_FREE) else 1
        self._data.qpos[adr:adr+count] = np.asarray(values, dtype=float).reshape(count)


class _Model:
    """Portable model signature for strict state replay after copying the project."""
    def __init__(self, model, xml, root):
        self._model = model
        prefix = str(Path(root).resolve())
        filenames = ([Path(root)/'tl_tcb710.urdf', GRIPPER_ROOT/'4C2.urdf'] +
                     sorted((Path(root)/'meshes').glob('*.STL')) +
                     sorted((GRIPPER_ROOT/'meshes').glob('*.STL')))
        from .realsense_mount import MOUNT_ROOT
        if 'realsense_mount_mesh' in xml:
            filenames += [MOUNT_ROOT/'mount_datums.json',
                          MOUNT_ROOT/'meshes'/'realsense_mount.stl']
        if 'wtnmc_box_mesh' in xml:
            filenames += product_files()
        if 'rattan_basket_mesh' in xml:
            filenames += rattan_files()
        if 'laila_chair_mesh' in xml:
            filenames += chair_files()
        if 'home_sideboard_mesh0' in xml:
            from .dining_scene import dining_files
            filenames += dining_files()
        h = hashlib.sha256()
        for path in filenames:
            h.update(path.name.encode('utf-8'))
            h.update(hashlib.sha256(path.read_bytes()).digest())
        self._canonical = (xml.replace(prefix, 'TCB710_PORTABLE_ASSET_ROOT')
                           .replace(str(GRIPPER_ROOT.resolve()), 'GRIPPER_4C2_PORTABLE_ASSET_ROOT')
                           .replace(str(MOUNT_ROOT.resolve()), 'REALSENSE_MOUNT_PORTABLE_ASSET_ROOT')
                           .replace(str(PRODUCT_ROOT.resolve()), 'PRODUCTS_PORTABLE_ASSET_ROOT')
                           .replace(str(RATTAN_ROOT.resolve()), 'RATTAN_BASKET_PORTABLE_ASSET_ROOT')
                           .replace(str(CHAIR_ROOT.resolve()), 'CHAIRS_PORTABLE_ASSET_ROOT')
                           + '<!-- assets_sha256='+h.hexdigest()+' -->')
        if 'home_sideboard_mesh0' in xml:
            from .dining_scene import DINING_ROOT
            self._canonical = self._canonical.replace(str(DINING_ROOT.resolve()),
                                                       'HOME_DINING_PORTABLE_ASSET_ROOT')

    def __getattr__(self, name):
        return getattr(self._model, name)

    def get_xml(self):
        return self._canonical


class _Sim:
    def __init__(self, mj, model, data, xml, root):
        self._mj=mj
        self.model=_Model(model, xml, root)
        self.data=_Data(model,data,mj)

    def forward(self):
        self._mj.mj_forward(self.model,self.data._data)


class _Can:
    name='Can'
    joints=['can_free_joint']
    contact_geoms=('can_geom',)

    def __init__(self, half_size=(0.026, 0.026, 0.06), *, name='Can',
                 joint='can_free_joint', geom='can_geom', asset_name=None):
        self._half_size = half_size
        self.name = name
        self.joints = [joint]
        self.contact_geoms = (geom,)
        self.asset_name = asset_name

    def get_bounding_box_half_size(self):
        return np.array(self._half_size,dtype=np.float32)


class _IKPoseController:
    user_sensitivity=0.3

    def __init__(self, env):
        self.env=env
        self.reference_target_pos=np.zeros(3,dtype=np.float64)
        self.reference_target_quat=np.array([0,0,0,1],dtype=np.float64)
        self.reset_goal()

    def reset_goal(self):
        pos,quat=self.env._eef_pose()
        self.reference_target_pos=np.asarray(pos,dtype=np.float64).copy()
        self.reference_target_quat=np.asarray(quat,dtype=np.float64).copy()


def full_joint_mass_matrix(mj, model, data, destination):
    """Convert MuJoCo inertia into a dense nv x nv matrix, v3.16 compatible.

    MuJoCo 3.16 removed MjData.qM and changed mj_fullM's signature from
    mj_fullM(model, dst, data.qM) to mj_fullM(model, data, dst).
    This guard preserves v3.15 and earlier support without relying on string
    comparisons of version numbers. No mass matrix approximation is used.
    """
    if destination.shape != (int(model.nv), int(model.nv)):
        raise ValueError('Dense mass destination must be nv x nv')
    if getattr(data, 'qM', None) is None:
        mj.mj_fullM(model, data, destination)  # MuJoCo >= 3.16
    else:
        mj.mj_fullM(model, destination, data.qM)  # MuJoCo <= 3.15
    if not np.isfinite(destination).all():
        raise RuntimeError('MuJoCo mass matrix contains nonfinite values')
    return destination


class TCB710Env:
    """Robot-specific env shim; existing runner/capture/replay remain unchanged."""

    def __init__(self, *, render=False, camera_width=640, camera_height=480,
                 controller='IK_POSE', seed=0, contact_profile='baseline',
                 wrist_camera_profile='legacy', gripper_collision_profile='cad_hulls',
                 arm_motion_profile='legacy', collision_guard=True, external_camera_profile='legacy',
                 object_scene='products', environment_profile='legacy'):
        if controller != 'IK_POSE':
            raise ValueError('TCB710 uses a compatible relative IK_POSE interface')
        try:
            import mujoco as mj
        except ImportError as exc:
            raise RuntimeError('TCB710 requires official MuJoCo Python bindings. '
                               'Install: python -m pip install "mujoco>=2.3.7,<4"') from exc
        self.mj=mj
        self.controller_law_version=controller_version(arm_motion_profile, collision_guard)
        self.arm_motion_profile=arm_motion_profile
        self._motion_settings=motion_settings(arm_motion_profile)
        self.collision_guard=bool(collision_guard)
        self.contact_profile=contact_profile
        self.wrist_camera_profile=wrist_camera_profile
        self.external_camera_profile=external_camera_profile
        self.gripper_collision_profile=gripper_collision_profile
        self.object_scene=object_scene
        self.environment_profile=environment_profile
        self._xml=build_xml(MODEL_ROOT, contact_profile=contact_profile,
                            wrist_camera_profile=wrist_camera_profile,
                            gripper_collision_profile=gripper_collision_profile,
                            external_camera_profile=external_camera_profile,
                            object_scene=object_scene, environment_profile=environment_profile)
        self.model=mj.MjModel.from_xml_string(self._xml)
        self.data=mj.MjData(self.model)
        self.sim=_Sim(mj,self.model,self.data,self._xml,MODEL_ROOT)
        self.gui=bool(render)
        self.width=int(camera_width)
        self.height=int(camera_height)
        self._renderer=None
        self._viewer=None
        self._physics_substeps=round(.05 / float(self.model.opt.timestep))
        if abs(self._physics_substeps*float(self.model.opt.timestep)-.05)>1e-6:
            raise RuntimeError('TCB710 physics timestep must divide 0.05s exactly')
        self.objects = ([_Can(product.half_size,
                             name='Can' if i == 0 else product.key,
                             joint='can_free_joint' if i == 0 else product.key + '_free_joint',
                             geom='can_geom' if i == 0 else product.key + '_collision',
                             asset_name=product.key)
                         for i, product in enumerate(PRODUCTS)]
                        if object_scene == 'products' else [_Can()])
        self.object_to_id = {'can': 0, **{obj.asset_name or obj.name: i
                                         for i, obj in enumerate(self.objects)}}
        self.obj_body_id = {obj.name: self._id(mj.mjtObj.mjOBJ_BODY, obj.name)
                            for obj in self.objects}
        if object_scene == 'products':
            self.obj_body_id[PRODUCTS[0].key] = self.obj_body_id['Can']
        self.bin_size=np.array([.48,.50,.14],dtype=np.float64)
        self.bin1_pos=np.array([.17,-.27,.74],dtype=np.float64)
        self.bin2_pos=np.array([.17,.27,.74],dtype=np.float64)
        self.target_bin_placements=np.array([[.17,.27,.74]] * len(self.objects),dtype=np.float64)
        self.autoarm_target_xy=None
        self._eef_site=self._id(mj.mjtObj.mjOBJ_SITE,'eef_site')
        self._can_geom=self._id(mj.mjtObj.mjOBJ_GEOM,'can_geom')
        self._robot_collision_geoms={i for i in range(self.model.ngeom)
            if ((self.model.geom(i).name or '').startswith('collision_') or
                self.model.geom(i).name in FINGER_CONTACT_NAMES)}
        # Keep exact name/id mapping: sorted geom IDs are not a reliable
        # left/right identification when the MJCF generator order changes.
        self._finger_id_by_name={name:self._id(mj.mjtObj.mjOBJ_GEOM,name)
                                 for name in FINGER_CONTACT_NAMES}
        self._finger_geoms=set(self._finger_id_by_name.values())
        self._arm_qpos=[]
        self._arm_qvel=[]
        for name in JOINT_NAMES:
            jid=self._id(mj.mjtObj.mjOBJ_JOINT,name)
            self._arm_qpos.append(int(self.model.jnt_qposadr[jid]))
            self._arm_qvel.append(int(self.model.jnt_dofadr[jid]))
        self._finger_qpos=[int(self.model.jnt_qposadr[
            self._id(mj.mjtObj.mjOBJ_JOINT, name)]) for name in ALL_JOINTS]
        self._gripper_joint_qpos = self._finger_qpos[0]
        self._can_body = self.obj_body_id['Can']
        self._gripper_motor=self._id(mj.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR)
        if len(self._finger_qpos) != 6:
            raise RuntimeError('4C2 URDF gripper linkage is incomplete')
        self.action_spec=(np.full(7,-1.,dtype=np.float32),
                          np.full(7,1.,dtype=np.float32))
        self.robots=[SimpleNamespace(controller=None,gripper=SimpleNamespace(name='4C2_URDF'))]
        self.reset()

    def _id(self,kind,name):
        idx=int(self.mj.mj_name2id(self.model,kind,name))
        if idx<0:
            raise ValueError('TCB710 MJCF does not contain: %s'%name)
        return idx

    def _eef_pose(self):
        pos=np.asarray(self.data.site_xpos[self._eef_site],dtype=np.float64).copy()
        q_wxyz=np.zeros(4,dtype=np.float64)
        self.mj.mju_mat2Quat(q_wxyz,np.asarray(self.data.site_xmat[self._eef_site]).reshape(9))
        return pos,np.array([q_wxyz[1],q_wxyz[2],q_wxyz[3],q_wxyz[0]],dtype=np.float64)

    def _renderer_get(self):
        if self._renderer is None:
            try:
                self._renderer=self.mj.Renderer(self.model,height=self.height,width=self.width)
            except Exception as exc:
                raise RuntimeError('MuJoCo offscreen rendering failed. On Ubuntu try '
                                   'MUJOCO_GL=egl (GPU) or MUJOCO_GL=osmesa (CPU). '
                                   'Original error: %s'%exc) from exc
        return self._renderer

    def _camera(self,name):
        r=self._renderer_get()
        r.update_scene(self.data,camera=name)
        return np.array(r.render(),dtype=np.uint8,copy=True)

    def render_depth(self, camera):
        """Optical-axis depth in meters, aligned with the named RGB camera.

        Native mujoco.Renderer already converts the depth buffer to metric Z.
        Rendering reads the current physics state without advancing simulation.
        """
        renderer = self._renderer_get()
        renderer.enable_depth_rendering()
        try:
            renderer.update_scene(self.data, camera=camera)
            depth = np.array(renderer.render(), dtype=np.float32, copy=True)
        finally:
            renderer.disable_depth_rendering()
        far = float(self.model.vis.map.zfar * self.model.stat.extent)
        # The background is the far clipping plane, not a measured surface.
        depth[~np.isfinite(depth) | (depth <= 0) | (depth >= far * (1 - 1e-5))] = 0
        return depth

    def _get_observations(self, force_update=True):
        pos,quat=self._eef_pose()
        return {
            'robot0_eef_pos':pos.astype(np.float32),
            'robot0_eef_quat':quat.astype(np.float32),
            'agentview_image':self._camera('agentview'),
            'robot0_eye_in_hand_image':self._camera('robot0_eye_in_hand'),
        }

    def reset(self):
        self.mj.mj_resetData(self.model,self.data)
        for adr in self._arm_qpos:
            self.data.qpos[adr]=0.0
        for adr in self._finger_qpos:
            self.data.qpos[adr]=GRIPPER_OPEN
        self.data.ctrl[:7]=0.0
        self.data.ctrl[self._gripper_motor]=GRIPPER_OPEN
        self.sim.forward()
        self.robots[0].controller=_IKPoseController(self)
        return self._get_observations()

    def step(self, action):
        act=np.asarray(action,dtype=np.float64).reshape(-1)
        if act.shape!=(7,) or not np.isfinite(act).all():
            raise ValueError('TCB710 expects finite [dx,dy,dz,dRx,dRy,dRz,gripper] action')
        act=np.clip(act,-1.,1.)
        controller=self.robots[0].controller
        controller.reference_target_pos += controller.user_sensitivity*act[:3]
        # Rotation increments: Rodrigues represented as a small world-frame
        # rotation; XYZ Euler-like axis-angle output contract stays 7D.
        angle=float(np.linalg.norm(act[3:6]))*0.12
        if angle>1e-12:
            axis=act[3:6]/np.linalg.norm(act[3:6])
            half=angle/2
            dq=np.array([math.cos(half),*(axis*math.sin(half))])
            oq=controller.reference_target_quat[[3,0,1,2]]
            # quaternion wxyz multiplication dq * old
            w,x,y,z=dq; a,b,c,d=oq
            new=np.array([w*a-x*b-y*c-z*d,w*b+x*a+y*d-z*c,
                          w*c-x*d+y*a+z*b,w*d+x*c-y*b+z*a])
            controller.reference_target_quat=new[[1,2,3,0]]
        qpos=np.asarray(self.data.qpos)[self._arm_qpos]
        qvel=np.asarray(self.data.qvel)[self._arm_qvel]
        pos,quat=self._eef_pose()
        err_pos=controller.reference_target_pos-pos
        err_rot=quat_local_error(controller.reference_target_quat,quat)
        # Cartesian damped least-squares Jacobian of the *TCB710* robot.
        jp=np.zeros((3,self.model.nv),dtype=np.float64)
        jr=np.zeros_like(jp)
        self.mj.mj_jacSite(self.model,self.data,jp,jr,self._eef_site)
        J=np.vstack((jp[:,self._arm_qvel],0.35*jr[:,self._arm_qvel]))
        error=np.concatenate((np.clip(err_pos,-.15,.15),0.35*np.clip(err_rot,-.4,.4)))
        damping=.035
        dq_joint=J.T@np.linalg.solve(J@J.T+damping*damping*np.eye(6),error)
        joint_step=self._motion_settings['ik_joint_step']
        dq_joint=np.clip(dq_joint,-joint_step,joint_step)
        q_goal=qpos+dq_joint
        joint_range=np.asarray(self.model.jnt_range)[[
            self._id(self.mj.mjtObj.mjOBJ_JOINT,n) for n in JOINT_NAMES]]
        q_goal=np.clip(q_goal,joint_range[:,0]+.01,joint_range[:,1]-.01)
        grip_target=self.gripper_target_from_action(act[6])
        # Prior v1.6 used 65*(q_goal-q)-8*qdot+bias Nm, clipped to +/-40.
        # On the supplied light-link URDF this repeatedly saturated joints 1/3
        # and aliased rapid oscillation at the 20Hz observation sampling rate.
        # Inverse-dynamics acceleration limiting avoids commanding enormous
        # torque merely because one link has a small inertia.
        mass=np.empty((self.model.nv,self.model.nv),dtype=np.float64)
        sat_substeps=0
        max_abs_joint_speed=0.0
        collision_events={}
        blocked_goal=None
        for _ in range(self._physics_substeps):
            q=np.asarray(self.data.qpos)[self._arm_qpos].copy()
            v=np.asarray(self.data.qvel)[self._arm_qvel].copy()
            if self.collision_guard:
                from .collision import unexpected_contacts
                events=unexpected_contacts(self.mj,self.model,self.data,
                                            self._robot_collision_geoms,self._can_geom)
                for event in events:
                    key=tuple(event['geoms'])
                    if key not in collision_events or event['penetration_mm']>collision_events[key]['penetration_mm']:
                        collision_events[key]=event
                if events and blocked_goal is None:
                    blocked_goal=q.copy()
                    grip_target=float(self.data.qpos[self._gripper_joint_qpos])
            if blocked_goal is not None:
                # Brake through the same force-limited servo. The contact
                # solver keeps integrating; no body is frozen or teleported.
                q_goal=blocked_goal
            full_joint_mass_matrix(self.mj, self.model, self.data, mass)
            arm_mass=mass[np.ix_(self._arm_qvel,self._arm_qvel)]
            bias=np.asarray(self.data.qfrc_bias)[self._arm_qvel]
            torque,diag=inverse_dynamics_servo(arm_mass,bias,q,v,q_goal,
                max_speed=self._motion_settings['max_speed'],
                max_accel=self._motion_settings['max_accel'])
            sat_substeps += int(np.any(diag['saturated']))
            max_abs_joint_speed=max(max_abs_joint_speed,float(np.max(np.abs(v))))
            self.data.ctrl[:7]=torque
            self.data.ctrl[self._gripper_motor]=grip_target
            self.mj.mj_step(self.model,self.data)
        # Include contacts solved by the LAST substep in this control result.
        # The executor stops before issuing another action even when contact
        # begins at the end of the 50 ms interval.
        if self.collision_guard:
            from .collision import unexpected_contacts
            for event in unexpected_contacts(self.mj,self.model,self.data,
                                             self._robot_collision_geoms,self._can_geom):
                key=tuple(event['geoms'])
                if key not in collision_events or event['penetration_mm']>collision_events[key]['penetration_mm']:
                    collision_events[key]=event
        obs=self._get_observations()
        if collision_events:
            controller.reset_goal()
        return obs,0.0,False,{
            'collision_guard': {'blocked':bool(collision_events),
                                'contacts':list(collision_events.values())},
            'tcb710_control': {
                'law':self.controller_law_version,
                'any_torque_saturation_substep_ratio':sat_substeps / self._physics_substeps,
                'max_abs_joint_speed_rad_s':max_abs_joint_speed,
            }
        }

    @staticmethod
    def gripper_target_from_action(value):
        """Map action[-1] in [-1,+1] to 4C2 position actuator angle.

        -1 and +1 keep the original open/closed behavior. Intermediate
        values allow collision-aware closing WITHOUT unrecorded control state:
        all gripper targets are still encoded in saved 7D Actions.
        """
        value = float(value)
        if not np.isfinite(value):
            raise ValueError('Gripper action must be finite')
        return float(GRIPPER_OPEN + (GRIPPER_CLOSED - GRIPPER_OPEN) *
                     (np.clip(value, -1.0, 1.0) + 1.0) / 2.0)

    @staticmethod
    def gripper_action_from_target(angle):
        """The inverse map, suitable for the last value of the 7D Action."""
        angle = float(angle)
        if not np.isfinite(angle):
            raise ValueError('Gripper angle must be finite')
        return float(np.clip(2.0 * (angle - GRIPPER_OPEN) /
                             (GRIPPER_CLOSED - GRIPPER_OPEN) - 1.0, -1.0, 1.0))

    def get_4c2_grasp_state(self):
        """Actual post-step 4C2 contact diagnostics (simulation ground truth).

        This is ONLY used by the scripted GRASP verifier. It must not become a
        PreCheck / V-JEPA observation: force readings are only known after a
        contact has happened. mj_contactForce reads the most recent solver
        state and is not a continuously sampled substep force sensor.
        """
        normals={name:0.0 for name in FINGER_CONTACT_NAMES}
        capacities={name:0.0 for name in FINGER_CONTACT_NAMES}
        weighted_abs_normal_z={name:0.0 for name in FINGER_CONTACT_NAMES}
        touching=set()
        for i in range(int(self.data.ncon)):
            c=self.data.contact[i]
            a,b=int(c.geom1),int(c.geom2)
            if self._can_geom not in (a,b):
                continue
            for name,gid in self._finger_id_by_name.items():
                if gid not in (a,b):
                    continue
                touching.add(name)
                f=np.zeros(6,dtype=np.float64)
                self.mj.mj_contactForce(self.model,self.data,i,f)
                normal=max(0.0,float(f[0]))
                mu=max(0.0,float(np.asarray(c.friction)[0]))
                normals[name]+=normal
                capacities[name]+=mu*normal
                frame=np.asarray(c.frame,dtype=np.float64).reshape(3,3)
                weighted_abs_normal_z[name]+=normal*abs(float(frame[0,2]))
        right,left=FINGER_CONTACT_NAMES
        pad_a=np.asarray(self.data.geom_xpos[self._finger_id_by_name[right]],dtype=float)
        pad_b=np.asarray(self.data.geom_xpos[self._finger_id_by_name[left]],dtype=float)
        can_xyz=np.asarray(self.data.xpos[self._can_body],dtype=float)
        body_z=float(np.asarray(self.data.xmat[self._can_body]).reshape(3,3)[2,2])
        weight=float(self.model.body_mass[self._can_body] *
                     abs(float(self.model.opt.gravity[2])))
        cap=capacities[right]+capacities[left]
        return {
            'pad_touch_right': right in touching,
            'pad_touch_left': left in touching,
            'both_pads': len(touching)==2,
            'contact_pad_count': len(touching),
            'gripper_joint_rad': float(self.data.qpos[self._gripper_joint_qpos]),
            'gripper_target_angle_rad': float(self.data.ctrl[self._gripper_motor]),
            'gripper_motor_torque_nm': float(self.data.actuator_force[self._gripper_motor]),
            'can_xyz_m': can_xyz.copy(),
            'can_tilt_deg': float(np.degrees(np.arccos(np.clip(body_z,-1.0,1.0)))),
            'pad_center_distance_m': float(np.linalg.norm(pad_a-pad_b)),
            'pad_midpoint_xy_error_m': float(np.linalg.norm((pad_a+pad_b)[:2]/2.0-can_xyz[:2])),
            'pad_normal_right_n': normals[right],
            'pad_normal_left_n': normals[left],
            'pad_friction_capacity_right_n': capacities[right],
            'pad_friction_capacity_left_n': capacities[left],
            'pad_normal_vertical_fraction_right': (weighted_abs_normal_z[right]/normals[right]
                                                   if normals[right]>1e-10 else 0.0),
            'pad_normal_vertical_fraction_left': (weighted_abs_normal_z[left]/normals[left]
                                                  if normals[left]>1e-10 else 0.0),
            'can_weight_n': weight,
            'friction_capacity_upperbound_n': cap,
            'friction_capacity_to_weight_upperbound': cap/max(weight,1e-10),
        }

    def get_ground_truth(self):
        """Read current solver outputs without forwarding or stepping physics.

        mj_objectVelocity: [angular, linear], centered at the body's COM;
        flg_local=0 rotates both vectors into world axes. Can's inertial
        origin equals its body origin, so this is also Can-root velocity.
        """
        from .sim_env import get_can_pose, can_is_grasped, can_near_bin_goal
        velocity = np.empty(6, dtype=np.float64)
        self.mj.mj_objectVelocity(self.model, self.data, self.mj.mjtObj.mjOBJ_BODY,
                                  self._can_body, velocity, 0)
        master = self._id(self.mj.mjtObj.mjOBJ_JOINT, MASTER_JOINT)
        dofs = list(self._arm_qvel) + [int(self.model.jnt_dofadr[master])]
        pos, quat = get_can_pose(self)
        contact = self.get_4c2_grasp_state()
        return {
            'joint_velocity': np.asarray(self.data.qvel)[dofs].copy(),
            'object/can_pose': np.concatenate((pos, quat)),
            'object/can_velocity': velocity[[3, 4, 5, 0, 1, 2]],
            'contact/pad_touch': [contact['pad_touch_left'], contact['pad_touch_right']],
            'contact/pad_normal_force_n': [contact['pad_normal_left_n'], contact['pad_normal_right_n']],
            'contact/grasped': can_is_grasped(self),
            'contact/in_target': can_near_bin_goal(self),
        }

    def _check_grasp(self, gripper=None, object_geoms=None):
        fingers=set()
        for i in range(self.data.ncon):
            contact=self.data.contact[i]
            pair={int(contact.geom1),int(contact.geom2)}
            if self._can_geom in pair:
                fingers|=pair & self._finger_geoms
        return len(fingers)==2

    def _check_success(self):
        target=self.target_bin_placements[self.object_to_id['can']].copy()
        if self.autoarm_target_xy is not None:
            target[:2]=self.autoarm_target_xy
        p=np.asarray(self.data.xpos[self.obj_body_id['Can']])
        return bool(np.linalg.norm(p[:2]-target[:2])<.05 and
                    abs(float(p[2])-(self.bin2_pos[2]+self.objects[0].get_bounding_box_half_size()[2]))<.045 and
                    not self._check_grasp())

    def render(self):
        if not self.gui:
            return None
        if self._viewer is None:
            import mujoco.viewer
            self._viewer=mujoco.viewer.launch_passive(self.model,self.data)
            if self.environment_profile == 'warm_dining':
                self._viewer.cam.lookat[:] = [0.0, -0.25, 1.0]
                self._viewer.cam.distance = 5.7
                self._viewer.cam.azimuth = 235
                self._viewer.cam.elevation = -24
        if self._viewer.is_running():
            self._viewer.sync()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer=None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer=None
