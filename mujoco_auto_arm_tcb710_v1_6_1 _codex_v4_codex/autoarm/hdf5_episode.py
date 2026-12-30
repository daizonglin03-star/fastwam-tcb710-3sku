"""Single-file, streaming RGB-D/quaternion-state episodes (no sidecar files)."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from .action_normalization import (CONTROLLER_ACTION, CONTROLLER_ACTION_SPACE,
                                   MINMAX_ACTION_SPACE, normalize_action, read_controller_actions)
from .physics_trace import PhysicsTraceReader, PhysicsTraceRecorder, model_signature, _get
from .recorder import _json_default
from .sim_env import get_rgb, get_eef_pose

SCHEMA = 'autoarm_hdf5_episode_v3'
V2_SCHEMA = 'autoarm_hdf5_episode_v2'
LEGACY_SCHEMA = 'autoarm_hdf5_episode_v1'
CAMERAS = {'external': 'agentview', 'wrist': 'robot0_eye_in_hand'}
TRANSITIONS = {'action', 'action_timestamp', 'action_skill_id',
               CONTROLLER_ACTION, 'state/controller_reset_before_action', 'state/controller_reset_during_action'}
GROUND_TRUTH = {
    'joint_velocity': ((8,), np.float32, 'rad/s', 'joint'),
    'object/can_pose': ((7,), np.float32, 'm,unit_quaternion', 'world'),
    'object/can_velocity': ((6,), np.float32, 'm/s,rad/s', 'world'),
    'contact/pad_touch': ((2,), np.uint8, 'boolean', 'left,right'),
    'contact/pad_normal_force_n': ((2,), np.float32, 'N', 'left,right'),
    'contact/grasped': ((), np.uint8, 'boolean', 'none'),
    'contact/in_target': ((), np.uint8, 'boolean', 'world'),
}


def task_metadata(task, world):
    from .config import SKILLS
    instruction = task.get('instruction')
    source, language = 'unprovided', task.get('language', 'en')
    if instruction is not None:
        source = 'configured'
    elif (task['type'] == 'pick_place_can' and task.get('skills') == list(SKILLS)
          and language == 'en' and 'target_xy_world' in world):
        primary = world.get('primary_object', 'can')
        subject = 'can' if primary == 'can' else primary + ' carton'
        instruction = 'Pick up the %s and place it in the target bin.' % subject
        source = 'automatic'
    return dict(task_type=task['type'], instruction=instruction or '', language=language,
                instruction_source=source, instruction_valid=bool(instruction and instruction.strip()),
                goal_json=_json({'configured': task, 'resolved': world}))


def _finite_action(action):
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError('Action must be finite with shape (7,)')
    return action.copy()


def _check_pose(pose, name):
    if np.asarray(pose).shape != (7,) or not np.allclose(np.linalg.norm(pose[3:]), 1., atol=1e-5):
        raise ValueError('Invalid %s quaternion/pose' % name)


def episode_outcome(status, success, complete):
    if not complete or status in ('exception', 'video_verify_failed', 'not_started'):
        return 'technical_error', False
    if success:
        return 'success', True
    if status in ('skill_failed', 'collision_blocked', 'target_not_satisfied'):
        return 'observed_failure', True
    if status in ('censored_limit', 'interrupted', 'partial_sequence_completed',
                  'empty_live_session', 'command_failed', 'command_failures'):
        return 'truncated', False
    return 'technical_error', False


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=_json_default)


def output_path(output):
    path = Path(output).expanduser().resolve()
    # Old commands used an extensionless directory name. It now names a file.
    return path if path.suffix.lower() in ('.h5', '.hdf5') else Path(str(path) + '.hdf5')


class HDF5EpisodeRecorder:
    """Append synchronized images and measured poses, with XYZW orientation."""

    def __init__(self, path, *, fps=20, enabled=True, hold_frames=0,
                 recording=None, camera_width=640, camera_height=480, robot='TCB710'):
        if not enabled:
            raise ValueError('HDF5 collection requires both RGB cameras (video=True)')
        self.path = output_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(self.path, 'x')
        self.file.attrs.update(schema=SCHEMA, robot=robot, control_hz=fps,
                               complete=False, success=False, episode_result='incomplete',
                               status='recording', timestamp_unit='simulation_seconds',
                               quaternion_order='xyzw')
        self.shape = (int(camera_height), int(camera_width), 3)
        self.settings = recording or {}
        self.save_depth = bool(self.settings.get('save_depth', False))
        self.file.attrs['depth_recorded'] = self.save_depth
        self.robot = robot
        self.frames = 0
        self.steps = 0
        self.skill = 'RESET'
        self.skill_names = []
        self.last_time = None
        self.started = False
        self.closed = False
        self.datasets = {}
        self.error = ''
        self.pending_resets = 0
        self.during_resets = 0
        self.in_action = False
        self.active_action = None
        self.reset_controller = None
        self.original_reset = None
        self.watched_reset = None
        self.file.attrs.update(controller='IK_POSE', action_space=MINMAX_ACTION_SPACE,
                               controller_reset_events_recorded=False,
                               ground_truth_requested=bool(self.settings.get('save_ground_truth', True)),
                               skill_metadata_recorded=bool(self.settings.get('save_skill_metadata', True)),
                               physics_states_recorded=bool(self.settings.get('save_physics_states', True)))
        self.file.require_group('task').attrs.update(task_type='unknown', instruction='', language='',
            instruction_source='unprovided', instruction_valid=False, goal_json='{}')
        self._create('action', (7,), np.float32).attrs.update(
            columns='dx,dy,dz,dRx,dRy,dRz,gripper', action_space=MINMAX_ACTION_SPACE,
            controller='IK_POSE', robot=robot, unit='minmax_normalized_command',
            normalization='minmax', normalization_source='env.action_spec',
            feature_range=np.array([0., 1.]), clip_before_normalization=True,
            raw_before_clipping=False, timestamp='action_timestamp',
            semantics='action[t] drives observation[t] to observation[t+1]; '
                      'first six values encode reference-target increments; gripper encodes a setpoint')
        self._create(CONTROLLER_ACTION, (7,), np.float32).attrs.update(
            action_space=CONTROLLER_ACTION_SPACE, unit='controller_command',
            raw_before_clipping=True, timestamp='action_timestamp')
        self._create('action_timestamp', (2,), np.float64).attrs.update(
            columns='start,end', unit='s', clock='MuJoCo simulation time')
        for name in ('state/controller_reset_before_action', 'state/controller_reset_during_action'):
            self._create(name, (), np.int32).attrs.update(unit='count',
                semantics='observed calls to this controller instance; during-action calls replay naturally inside env.step')
        for name, camera in CAMERAS.items():
            ds = self._create('cameraColor/' + name, self.shape, np.uint8, image=True)
            ds.attrs.update(color_space='RGB', camera_name=camera, axes='F,H,W,C')
            if self.save_depth:
                ds = self._create('cameraDepth/' + name, self.shape[:2], np.float32, image=True)
                ds.attrs.update(unit='m', depth_type='optical_axis_z', invalid_value=0.,
                                camera_name=camera, axes='F,H,W',
                                aligned_to='cameraColor/' + name, timestamp='image_timestamp',
                                source='MuJoCo metric depth rendering')
        self._create('eef_pose', (7,), np.float32).attrs.update(
            columns='x,y,z,qx,qy,qz,qw', position_unit='m', frame='world', quaternion_order='xyzw')
        for name in ('motion_timestamp', 'image_timestamp'):
            self._create(name, (), np.float64)
        if self.settings.get('save_skill_metadata', True):
            from .config import SKILLS
            self.skill_names = ['RESET'] + list(SKILLS)
            self._create('skill_id', (), np.int32).attrs['alignment'] = 'observation'
            self._create('action_skill_id', (), np.int32)
        for name, ds in self.datasets.items():
            ds.attrs['alignment'] = 'transition' if name in TRANSITIONS else 'observation'

    def _create(self, name, shape, dtype, image=False):
        chunks = (1,) + shape if image else (128,) + shape
        ds = self.file.create_dataset(name, shape=(0,) + shape, maxshape=(None,) + shape,
                                      chunks=chunks, dtype=dtype, compression='gzip',
                                      compression_opts=1, shuffle=np.dtype(dtype).itemsize > 1, fletcher32=True)
        self.datasets[name] = ds
        return ds

    def _append(self, name, value):
        ds = self.datasets[name]
        n = len(ds)
        ds.resize(n + 1, axis=0)
        ds[n] = value

    def event(self, kind, **kwargs):
        # Result metadata is finalized in finish(); no event log is emitted.
        pass

    def set_skill(self, name):
        self.skill = str(name)

    def capture_boundary(self, *args, **kwargs):
        pass

    def set_task(self, task, world, env=None):
        resolved = dict(world)
        if env is not None:
            from .sim_env import get_can_pose, get_bin_object_goal_pose
            pos, quat = get_can_pose(env)
            resolved['source_pose_world_xyzw'] = np.concatenate((pos, quat)).tolist()
            if task['type'] == 'pick_place_can':
                pos, quat = get_bin_object_goal_pose(env)
                resolved['target_pose_world_xyzw'] = np.concatenate((pos, quat)).tolist()
        self.file['task'].attrs.update(task_metadata(task, resolved))

    def _watch_resets(self, env):
        controller = env.robots[0].controller
        reset = getattr(controller, 'reset_goal', None)
        if not callable(reset):
            return
        self.reset_controller, self.original_reset = controller, reset
        def watched_reset(*args, **kwargs):
            value = reset(*args, **kwargs)
            if self.in_action:
                self.during_resets += 1
            else:
                self.pending_resets += 1
            return value
        controller.reset_goal = watched_reset
        self.watched_reset = watched_reset
        # All calls to this controller instance, including snapshot restores and
        # collision resets inside env.step, now pass through the observer.
        self.file.attrs['controller_reset_events_recorded'] = True
        for field in ('reference_target_pos', 'reference_target_quat'):
            value = getattr(controller, field, None)
            if value is not None:
                self.file['state'].attrs['initial_' + field] = np.asarray(value)
        if hasattr(env,'gripper_action_from_target'):
            self.file['state'].attrs['initial_gripper_command']=float(
                env.gripper_action_from_target(env.data.ctrl[env._gripper_motor]))

    def before_action(self, action, env):
        try:
            if not self.started or self.closed:
                raise RuntimeError('Recorder is not running')
            if self.in_action:
                raise ValueError('Previous Action has no recorded end observation')
            if abs(float(env.sim.data.time) - self.last_time) > 1e-6:
                raise ValueError('Action start timestamps differ from latest observation')
            self.active_action = _finite_action(action)
            if self.reset_controller is not None and (self.reset_controller is not env.robots[0].controller or
                    self.reset_controller.reset_goal is not self.watched_reset):
                self.file.attrs['controller_reset_events_recorded'] = False
                raise ValueError('Controller/reset observer changed during recording')
            self.in_action = True
        except Exception as exc:
            self.error = str(exc)
            raise

    def controller_reset_goal(self, after_observation_step):
        if int(after_observation_step) != self.steps:
            raise ValueError('Controller reset does not match latest observation')

    def _joint(self, obs, env):
        if hasattr(env, '_arm_qpos') and hasattr(env, '_gripper_joint_qpos'):
            indices = list(env._arm_qpos) + [env._gripper_joint_qpos]
            return np.asarray(env.sim.data.qpos, dtype=np.float32)[indices]
        # Robosuite exposes measured arm and gripper joint positions separately.
        if 'robot0_joint_pos' in obs and 'robot0_gripper_qpos' in obs:
            return np.concatenate((obs['robot0_joint_pos'], obs['robot0_gripper_qpos'])).astype(np.float32)
        raise ValueError('Measured arm/gripper joint positions are unavailable')

    def start(self, obs, env):
        if self.started:
            raise RuntimeError('Episode already started')
        self.started = True
        self.env = env
        self.action_minimum, self.action_maximum = (np.asarray(v, dtype=np.float64).copy()
                                                   for v in env.action_spec)
        # Validate bounds once at start, including episodes with zero actions.
        normalize_action(np.zeros(7), self.action_minimum, self.action_maximum)
        self.datasets['action'].attrs.update(minimum=self.action_minimum, maximum=self.action_maximum)
        self.file.attrs['controller_law_version'] = getattr(env, 'controller_law_version', '')
        self.datasets['action'].attrs['controller_law_version'] = self.file.attrs['controller_law_version']
        self.file.attrs['model_signature'] = _json(model_signature(env.sim))
        self.file.attrs['mujoco_version'] = getattr(getattr(env, 'mj', None), '__version__', '')
        self._watch_resets(env)
        requested = bool(self.settings.get('save_ground_truth', True))
        available = callable(getattr(env, 'get_ground_truth', None))
        self.file.attrs.update(ground_truth_available=available, ground_truth_recorded=requested and available,
            ground_truth_unavailable_reason='' if available else 'backend has no get_ground_truth interface')
        if requested and available:
            from .gripper_4c2 import FINGER_CONTACT_NAMES
            for name, (shape, dtype, unit, frame) in GROUND_TRUTH.items():
                self._create(name, shape, dtype).attrs.update(unit=unit, frame=frame,
                    source='simulation_ground_truth', alignment='observation', timestamp='motion_timestamp')
            self.datasets['object/can_pose'].attrs.update(columns='x,y,z,qx,qy,qz,qw', quaternion_order='xyzw')
            primary = getattr(env.objects[0], 'asset_name', None)
            if primary:
                for field in ('object/can_pose', 'object/can_velocity'):
                    self.datasets[field].attrs['asset_name'] = primary
            self.datasets['object/can_velocity'].attrs.update(columns='vx,vy,vz,wx,wy,wz',
                sampling='instantaneous', origin='Can body COM (coincident with body origin)',
                api='mj_objectVelocity(mjOBJ_BODY, flg_local=0); angular,linear reordered to linear,angular')
            for field in ('pad_touch', 'pad_normal_force_n'):
                self.datasets['contact/'+field].attrs.update(columns='left,right',
                    geom_names=_json([FINGER_CONTACT_NAMES[1], FINGER_CONTACT_NAMES[0]]),
                    sampling='instantaneous latest MuJoCo contact solve; no interval averaging')
            self.datasets['contact/grasped'].attrs['predicate'] = 'sim_env.can_is_grasped / env._check_grasp'
            self.datasets['contact/in_target'].attrs['predicate'] = 'sim_env.can_near_bin_goal (XY quarter-bin + Z tolerance 0.035m); not task success'
        if self.save_depth:
            if not callable(getattr(env, 'render_depth', None)):
                raise ValueError('Depth capture requires an environment exposing render_depth(camera)')
            model = env.sim.model
            for name in CAMERAS:
                self.datasets['cameraDepth/' + name].attrs.update(
                    near_clip_m=float(model.vis.map.znear * model.stat.extent),
                    far_clip_m=float(model.vis.map.zfar * model.stat.extent))
        if self.robot == 'TCB710':
            from .tcb710_model import JOINT_NAMES
            from .gripper_4c2 import MASTER_JOINT
            labels = list(JOINT_NAMES) + [MASTER_JOINT]
        else:
            labels = list(getattr(env.robots[0], 'robot_joints', []))
        joint = self._joint(obs, env)
        if self.robot == 'TCB710' and joint.shape != (8,):
            raise ValueError('TCB710 requires eight measured joints')
        self._create('joint', joint.shape, np.float32).attrs.update(unit='rad', joint_names=_json(labels), alignment='observation')
        if 'joint_velocity' in self.datasets:
            self.datasets['joint_velocity'].attrs['joint_names'] = _json(labels)
        if self.settings.get('save_physics_states', True):
            group = self.file.require_group('state/simulation')
            group.attrs.update(model_signature=_json(model_signature(env.sim)),
                               format='mujoco_arrays', controller_reset_events_recorded=bool(self.file.attrs['controller_reset_events_recorded']),
                               full_qpos_qvel_available=True)
            if (callable(getattr(env.sim, 'get_state', None)) and
                    callable(getattr(env.sim, 'set_state_from_flattened', None))):
                flat = env.sim.get_state().flatten()
                self._create('state/simulation/state_flat', np.asarray(flat).shape, np.float64)
                group.attrs['format'] = 'mujoco_flattened_state'
            for name in PhysicsTraceRecorder.FIELDS:
                value = _get(env.sim, name)
                if value.size:
                    self._create('state/simulation/' + name, value.shape, np.float64)
        self.record(obs, env, 0)

    def record(self, obs, env, step, *, action=None, action_start_sim_time_s=None):
        try:
            return self._record(obs, env, step, action=action,
                                action_start_sim_time_s=action_start_sim_time_s)
        except BaseException as exc:
            self.error = '%s: %s' % (type(exc).__name__, exc)
            raise

    def _record(self, obs, env, step, *, action=None, action_start_sim_time_s=None):
        if not self.started or self.closed:
            raise RuntimeError('Recorder is not running')
        if step != self.frames:
            raise ValueError('Observation steps must be consecutive, starting at zero')
        stamp = float(env.sim.data.time)
        values = {name: get_rgb(obs, camera) for name, camera in CAMERAS.items()}
        if any(a.shape != self.shape for a in values.values()):
            raise ValueError('RGB cameras must have native shape %r' % (self.shape,))
        pos, quat = get_eef_pose(obs)
        rows = {'cameraColor/' + k: v for k, v in values.items()}
        if self.save_depth:
            for name, camera in CAMERAS.items():
                depth = env.render_depth(camera)
                if depth.shape != self.shape[:2] or depth.dtype != np.float32 or np.any(depth < 0):
                    raise ValueError('Expected nonnegative float32 metric depth aligned to RGB: ' + name)
                rows['cameraDepth/' + name] = depth
        rows.update(eef_pose=np.concatenate((pos, quat)), joint=self._joint(obs, env),
                    motion_timestamp=stamp, image_timestamp=stamp)
        if 'object/can_pose' in self.datasets:
            rows.update(env.get_ground_truth())
            _check_pose(rows['object/can_pose'], 'Can')
        _check_pose(rows['eef_pose'], 'EEF')
        if 'skill_id' in self.datasets:
            if self.skill not in self.skill_names:
                self.skill_names.append(self.skill)
            rows['skill_id'] = self.skill_names.index(self.skill)
        if step:
            if not self.in_action:
                self.file.attrs['controller_reset_events_recorded'] = False
            command = _finite_action(action)
            if self.active_action is not None and not np.array_equal(command, self.active_action):
                raise ValueError('Recorded Action differs from dispatched command')
            rows.update(action=normalize_action(command, self.action_minimum, self.action_maximum),
                        action_timestamp=[action_start_sim_time_s, stamp])
            rows[CONTROLLER_ACTION] = command
            rows['state/controller_reset_before_action'] = self.pending_resets
            rows['state/controller_reset_during_action'] = self.during_resets
            if 'action_skill_id' in self.datasets:
                rows['action_skill_id'] = rows['skill_id']
            t0 = float(action_start_sim_time_s)
            if (not stamp > t0 or abs(t0 - self.last_time) > 1e-6 or
                    abs(stamp - t0 - 1. / float(self.file.attrs['control_hz'])) > 1e-6):
                raise ValueError('Step timestamps do not align with observations')
        elif action is not None:
            raise ValueError('Initial observation cannot contain an Action')
        for name in self.datasets:
            if name.startswith('state/simulation/'):
                field = name.rsplit('/', 1)[1]
                rows[name] = (env.sim.get_state().flatten() if field == 'state_flat'
                              else _get(env.sim, field))
        if set(rows) != {k for k in self.datasets if step or k not in TRANSITIONS}:
            raise ValueError('Missing or extra observation/transition fields')
        for name, value in rows.items():
            if np.asarray(value).shape != self.datasets[name].shape[1:]:
                raise ValueError('Invalid row shape: ' + name)
        if any(not np.all(np.isfinite(v)) for v in rows.values()):
            raise ValueError('Episode contains NaN/Inf')
        sizes = {k: len(ds) for k, ds in self.datasets.items()}
        try:
            for name, value in rows.items():
                self._append(name, value)
        except Exception:
            for name, size in sizes.items():
                self.datasets[name].resize(size, axis=0)
            raise
        if step:
            self.pending_resets = self.during_resets = 0
            self.active_action = None
            self.in_action = False
        self.frames += 1
        self.steps = int(step)
        self.last_time = stamp
        if step % 20 == 0:
            self.file.flush()

    def finish(self, *, result=None):
        if self.closed:
            return {}
        result = result or {}
        try:
            config = result.get('config', {})
            n = self.steps
            complete = (self.frames == n + 1 and self.frames > 0 and
                        all(len(ds) == (n if k in TRANSITIONS else self.frames)
                            for k, ds in self.datasets.items()) and
                        result.get('control_steps', n) == n and not self.error and
                        'recording_exception' not in result)
            # An exception before any physical integration can leave a valid
            # captured prefix. A partially integrated/unrecorded step cannot.
            if complete and hasattr(self, 'env'):
                complete = abs(float(self.env.sim.data.time) - self.last_time) <= 1e-6
            status = result.get('status', 'unknown')
            success = bool(result.get('success', False)) and complete
            outcome, label_valid = episode_outcome(status, success, complete)
            self.file.attrs.update(success=success, status=status, episode_result=outcome,
                                   outcome_label_valid=label_valid, frame_count=self.frames,
                                   control_steps=int(result.get('control_steps', n)), action_count=n,
                                   failure_reason=result.get('failure_reason') or '',
                                   recording_exception=result.get('recording_exception', self.error),
                                   config_json=_json(config))
            if self.settings.get('save_skill_metadata', True):
                self.file.attrs['skill_results_json'] = _json(result.get('skill_results', []))
            if 'skill_id' in self.datasets:
                for field in ('skill_id', 'action_skill_id'):
                    self.datasets[field].attrs['names'] = _json(self.skill_names)
            self.file['state'].attrs['unconsumed_reset_count'] = self.pending_resets
            # Validate committed numeric streams before publishing complete=True.
            if complete:
                _validate_v3(self.file, self.file['motion_timestamp'][:])
            self.file.attrs['complete'] = complete
            self.file.flush()
            result['data_file'] = str(self.path)
            result['recorded_frame_count_per_stream'] = self.frames
        except BaseException as exc:
            self.file.attrs.update(complete=False, success=False, episode_result='technical_error',
                                   outcome_label_valid=False, recording_exception=str(exc))
            self.file.flush()
            raise
        finally:
            if self.reset_controller is not None:
                if self.reset_controller.reset_goal is self.watched_reset:
                    self.reset_controller.reset_goal = self.original_reset
            self.file.close()
            self.closed = True
        return {}


class HDF5PhysicsTrace(PhysicsTraceReader):
    """Reuse the existing checked physics restore without any NPZ file."""

    def __init__(self, group, times):
        self.metadata = dict(group.attrs)
        self.metadata['model_signature'] = json.loads(group.attrs['model_signature'])
        self.data = {name: ds[:] for name, ds in group.items()}
        self.count = len(times)
        self.data['sim_time_s'] = times.copy()
        self.data['control_step'] = np.arange(self.count)
        for field in PhysicsTraceRecorder.FIELDS:
            self.data.setdefault(field, np.empty((self.count, 0)))
        for field, values in self.data.items():
            if len(values) != self.count or not np.all(np.isfinite(values)):
                raise ValueError('Invalid physics state: ' + field)
        if not self.data['qpos'].shape[1] or not self.data['qvel'].shape[1]:
            raise ValueError('Missing qpos/qvel for physics replay')


def _validate_v3(f, times):
    """Validate both alignment domains without loading RGB-D into memory."""
    frames, n = len(times), len(times) - 1
    def numeric(name, shape, dtype):
        if name not in f or f[name].shape != shape or f[name].dtype != np.dtype(dtype):
            raise ValueError('Invalid v3 shape/dtype or missing dataset: ' + name)
        value = f[name][:]
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite v3 field: ' + name)
        return value
    if frames < 1 or not np.isfinite(times).all():
        raise ValueError('Invalid observation timestamps')
    hz = float(f.attrs['control_hz'])
    if hz != 20 or not np.allclose(np.diff(times), 1. / hz, atol=1e-6, rtol=0):
        raise ValueError('Unexpected control timestamps/cadence')
    for attr, count in (('frame_count', frames), ('control_steps', n), ('action_count', n)):
        if int(f.attrs[attr]) != count:
            raise ValueError('Invalid v3 counts: ' + attr)
    numeric('action', (n, 7), np.float32)
    action_space = f.attrs['action_space']
    if action_space == MINMAX_ACTION_SPACE:
        numeric(CONTROLLER_ACTION, (n, 7), np.float32)
        read_controller_actions(f)
    intervals = numeric('action_timestamp', (n, 2), np.float64)
    if not np.allclose(intervals, np.column_stack((times[:-1], times[1:])), atol=1e-6, rtol=0):
        raise ValueError('Action timestamps are misaligned')
    for name in ('state/controller_reset_before_action', 'state/controller_reset_during_action'):
        value = numeric(name, (n,), np.int32)
        if np.any(value < 0):
            raise ValueError('Negative controller reset counts')
    for key, value in dict(columns='dx,dy,dz,dRx,dRy,dRz,gripper',
                           action_space=action_space, controller='IK_POSE',
                           robot=f.attrs['robot'], controller_law_version=f.attrs['controller_law_version']).items():
        if f['action'].attrs.get(key) != value:
            raise ValueError('Invalid Action metadata: ' + key)
    if (action_space not in (CONTROLLER_ACTION_SPACE, MINMAX_ACTION_SPACE) or f.attrs['controller'] != 'IK_POSE'
            or f.attrs['quaternion_order'] != 'xyzw' or f.attrs['timestamp_unit'] != 'simulation_seconds'):
        raise ValueError('Invalid v3 control/pose/time metadata')
    numeric('motion_timestamp', (frames,), np.float64)
    image_times = numeric('image_timestamp', (frames,), np.float64)
    if not np.allclose(image_times, times, atol=1e-6, rtol=0):
        raise ValueError('Image timestamps differ from motion')
    poses = numeric('eef_pose', (frames, 7), np.float32)
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-5):
        raise ValueError('Invalid EEF quaternion')
    if f.attrs['robot'] == 'TCB710':
        numeric('joint', (frames, 8), np.float32)
    for camera in CAMERAS:
        ds = f['cameraColor/' + camera]
        if ds.shape != (frames, 480, 640, 3) or ds.dtype != np.uint8:
            raise ValueError('Invalid RGB stream: ' + camera)
    if bool(f.attrs['depth_recorded']) != ('cameraDepth' in f):
        raise ValueError('Missing declared depth streams')
    if 'cameraDepth' in f:
        if set(f['cameraDepth']) != set(CAMERAS):
            raise ValueError('Both external and wrist depth streams are required')
        for camera in CAMERAS:
            ds = f['cameraDepth/' + camera]
            if ds.shape != (frames, 480, 640) or ds.dtype != np.float32:
                raise ValueError('Invalid depth stream: ' + camera)
    if bool(f.attrs['physics_states_recorded']) != ('state/simulation' in f):
        raise ValueError('Missing declared physics states')
    skills = 'skill_id' in f
    if bool(f.attrs['skill_metadata_recorded']) != skills:
        raise ValueError('Missing declared skill metadata')
    if skills != ('action_skill_id' in f):
        raise ValueError('Missing observation/Action skill IDs')
    if skills:
        observation = numeric('skill_id', (frames,), np.int32)
        action = numeric('action_skill_id', (n,), np.int32)
        names = json.loads(f['skill_id'].attrs['names'])
        from .config import SKILLS
        if (names != json.loads(f['action_skill_id'].attrs['names']) or
                len(names) != len(set(names)) or not set(SKILLS).issubset(names)):
            raise ValueError('Invalid skill name mapping')
        if (np.any(observation < 0) or np.any(observation >= len(names)) or
                not np.array_equal(observation[1:], action)):
            raise ValueError('Invalid skill IDs/boundary alignment')
    gt = bool(f.attrs['ground_truth_recorded'])
    if gt and not f.attrs['ground_truth_available']:
        raise ValueError('Unavailable ground truth declared recorded')
    if not gt and any(name in f for name in GROUND_TRUTH):
        raise ValueError('Undeclared ground truth fields')
    if gt:
        for name, (shape, dtype, unit, frame) in GROUND_TRUTH.items():
            value = numeric(name, (frames,) + shape, dtype)
            ds = f[name]
            if (ds.attrs.get('source') != 'simulation_ground_truth' or
                    ds.attrs.get('alignment') != 'observation' or
                    ds.attrs.get('unit') != unit or ds.attrs.get('frame') != frame):
                raise ValueError('Invalid ground truth metadata: ' + name)
            if name == 'object/can_pose' and not np.allclose(
                    np.linalg.norm(value[:, 3:], axis=1), 1., atol=1e-5):
                raise ValueError('Invalid Can quaternion')
            if name in ('contact/pad_touch', 'contact/grasped', 'contact/in_target') and np.any(value > 1):
                raise ValueError('Invalid contact boolean: ' + name)
            if name == 'contact/pad_normal_force_n' and np.any(value < 0):
                raise ValueError('Negative contact force')
        from .gripper_4c2 import FINGER_CONTACT_NAMES
        for name in ('contact/pad_touch', 'contact/pad_normal_force_n'):
            if (f[name].attrs.get('columns') != 'left,right' or
                    json.loads(f[name].attrs['geom_names']) != [FINGER_CONTACT_NAMES[1], FINGER_CONTACT_NAMES[0]]):
                raise ValueError('Invalid left/right pad order')
        force, touch = f['contact/pad_normal_force_n'][:], f['contact/pad_touch'][:]
        if np.any(force[touch == 0] != 0):
            raise ValueError('Contact force without contact')
    task = f['task'].attrs
    for name in ('task_type', 'instruction', 'language', 'instruction_source', 'instruction_valid', 'goal_json'):
        if name not in task:
            raise ValueError('Missing task metadata: ' + name)
    if bool(task['instruction_valid']) != bool(task['instruction'].strip()):
        raise ValueError('Invalid task instruction validity')
    goal = json.loads(task['goal_json'])
    config = json.loads(f.attrs['config_json'])
    configured_task = config.get('task')
    if configured_task and task['task_type'] not in ('unknown', configured_task['type']):
        raise ValueError('Task type differs from executed configuration')
    if task['instruction_source'] not in ('unprovided', 'automatic', 'configured'):
        raise ValueError('Unknown instruction source')
    if task['instruction_source'] == 'configured' and configured_task is not None:
        if task['instruction'] != configured_task['instruction'] or task['language'] != configured_task['language']:
            raise ValueError('Configured instruction differs from stored task')
    if task['instruction_source'] == 'automatic':
        expected = task_metadata(configured_task, goal['resolved'])
        if not expected['instruction_valid'] or expected['instruction'] != task['instruction']:
            raise ValueError('Invalid automatic task instruction')
    if bool(f.attrs['controller_reset_events_recorded']) and f.attrs['robot'] == 'TCB710':
        for field, shape in (('pos', (3,)), ('quat', (4,))):
            value = np.asarray(f['state'].attrs['initial_reference_target_' + field])
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError('Invalid initial controller reference')
    if 'episode_result' in f.attrs and f.attrs['episode_result'] != 'incomplete':
        outcome, valid = episode_outcome(f.attrs['status'], bool(f.attrs['success']), True)
        if f.attrs['episode_result'] != outcome or bool(f.attrs['outcome_label_valid']) != valid:
            raise ValueError('Invalid episode outcome labels')
    signature = json.loads(f.attrs['model_signature'])
    if not signature:
        raise ValueError('Missing model signature')
    if 'state/simulation' in f:
        HDF5PhysicsTrace(f['state/simulation'], times)


def read_task(path):
    """Episode-level language/goal metadata; historical episodes return None."""
    with h5py.File(path, 'r') as f:
        return dict(f['task'].attrs) if 'task' in f else None


def read_ground_truth(path):
    """Small observation-aligned labels, separate from the legacy 7-item API."""
    with h5py.File(path, 'r') as f:
        return {name: f[name][:] for name in GROUND_TRUTH if name in f}


def read_episode(path):
    """Load small numeric fields; RGB/depth stay on disk for per-frame reads."""
    with h5py.File(path, 'r') as f:
        schema = f.attrs.get('schema')
        if schema not in (SCHEMA, V2_SCHEMA, LEGACY_SCHEMA) or not f.attrs.get('complete', False):
            raise ValueError('Unsupported or incomplete HDF5 episode')
        poses, times = f['eef_pose'][:], f['motion_timestamp'][:]
        n = len(times) - 1
        if n < 0 or poses.shape != (n + 1, 7) or times.shape != (n + 1,):
            raise ValueError('Incomplete observation sequence')
        if (int(f.attrs.get('frame_count', n + 1)) != n + 1 or
                int(f.attrs.get('action_count' if schema == LEGACY_SCHEMA else 'control_steps', n)) != n):
            raise ValueError('Recorded counts do not match observation sequence')
        if not all(np.all(np.isfinite(a)) for a in (poses, times)):
            raise ValueError('Nonfinite Motion/timestamps')
        if not np.all(np.diff(times) > 0):
            raise ValueError('Observation time must increase')
        if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=0.03):
            raise ValueError('Invalid EEF quaternion')
        actions = resets = None
        if schema in (LEGACY_SCHEMA, SCHEMA):
            actions = read_controller_actions(f) if schema == SCHEMA else f['action'][:]
            if actions.ndim != 2 or len(actions) != n or not np.isfinite(actions).all():
                raise ValueError('Invalid legacy Action sequence')
            intervals = f['action_timestamp'][:]
            if intervals.shape != (n, 2) or not np.allclose(
                    intervals, np.column_stack((times[:-1], times[1:])), atol=1e-6, rtol=0):
                raise ValueError('Action timestamps do not match image timeline')
            resets = f['state/controller_reset_before_action'][:]
            if resets.shape != (n,) or np.any(resets < 0):
                raise ValueError('Invalid controller reset counts')
        elif any(name in f for name in ('action', 'action_timestamp', 'state/controller_reset_before_action')):
            raise ValueError('Quaternion episodes must not contain controller actions')
        if not np.allclose(f['image_timestamp'][:], times, atol=1e-6, rtol=0):
            raise ValueError('Image and motion timestamps differ')
        for name in CAMERAS:
            ds = f['cameraColor/' + name]
            if ds.shape != (n + 1, 480, 640, 3) or ds.dtype != np.uint8:
                raise ValueError('Invalid RGB stream: ' + name)
        has_depth = 'cameraDepth' in f
        if bool(f.attrs.get('depth_recorded', has_depth)) != has_depth:
            raise ValueError('Missing declared depth streams')
        if has_depth:
            if set(f['cameraDepth']) != set(CAMERAS):
                raise ValueError('Both external and wrist depth streams are required')
            for name in CAMERAS:
                ds = f['cameraDepth/' + name]
                if ds.shape != (n + 1, 480, 640) or ds.dtype != np.float32:
                    raise ValueError('Invalid depth stream: ' + name)
                if (ds.attrs.get('unit') != 'm' or ds.attrs.get('depth_type') != 'optical_axis_z'
                        or ds.attrs.get('aligned_to') != 'cameraColor/' + name
                        or ds.attrs.get('timestamp') != 'image_timestamp'
                        or ds.attrs.get('invalid_value') != 0.):
                    raise ValueError('Invalid depth units or alignment metadata: ' + name)
        if f['joint'].ndim != 2 or len(f['joint']) != n + 1 or not np.isfinite(f['joint'][:]).all():
            raise ValueError('Invalid measured joint state')
        if 'skill_id' in f and f['skill_id'].shape != (n + 1,):
            raise ValueError('Invalid skill ID alignment')
        if schema == SCHEMA:
            _validate_v3(f, times)
        trace = HDF5PhysicsTrace(f['state/simulation'], times) if 'state/simulation' in f else None
        summary = {'config': json.loads(f.attrs['config_json']), 'robot': f.attrs['robot'],
                   'status': f.attrs['status'], 'success': bool(f.attrs['success'])}
        # Old RGB-only episodes predate save_depth; preserve their recorded format.
        summary['config'].setdefault('recording', {})['save_depth'] = has_depth
        manifest = {'schema': schema, 'frames': n + 1, 'control_steps': n,
                    'controller_law_version': f.attrs['controller_law_version'],
                    'depth_recorded': has_depth, 'action_recorded': actions is not None}
        if schema == SCHEMA:
            # This API returns controller commands; disk storage may be Min-Max encoded.
            manifest.update(action_space=CONTROLLER_ACTION_SPACE, stored_action_space=f.attrs['action_space'],
                controller=f.attrs['controller'],
                robot=f.attrs['robot'], model_signature=json.loads(f.attrs['model_signature']),
                mujoco_version=f.attrs['mujoco_version'],
                controller_reset_events_recorded=bool(f.attrs['controller_reset_events_recorded']),
                initial_controller={k: np.asarray(v).copy() for k, v in f['state'].attrs.items()
                                    if k.startswith('initial_reference_')})
        if trace is not None:
            manifest['physics_replay'] = trace.metadata
        return summary, manifest, poses, actions, times, resets, trace


def validate_episode(path):
    summary, manifest, _, actions, times, _, trace = read_episode(path)
    # Read every RGB/depth chunk to verify values and Fletcher32 checksums.
    with h5py.File(path, 'r') as f:
        for camera in CAMERAS:
            for i in range(len(times)):
                f['cameraColor/' + camera][i]
                if manifest['depth_recorded']:
                    depth = f['cameraDepth/' + camera][i]
                    if not np.all(np.isfinite(depth)) or np.any(depth < 0):
                        raise ValueError('Invalid metric depth values: %s frame %d' % (camera, i))
        details = {'robot': f.attrs['robot'], 'time_alignment': True,
                   'episode_result': f.attrs['episode_result'],
                   'complete': bool(f.attrs['complete']),
                   'shapes': {name: list(f[name].shape) for name in
                       ['cameraColor/external','cameraColor/wrist','cameraDepth/external','cameraDepth/wrist',
                        'eef_pose','joint','action'] + list(GROUND_TRUTH) if name in f}}
        if manifest['schema'] == SCHEMA:
            details.update(task_type=f['task'].attrs['task_type'],
                task_instruction=f['task'].attrs['instruction'],
                instruction_valid=bool(f['task'].attrs['instruction_valid']),
                outcome_label_valid=bool(f.attrs['outcome_label_valid']),
                ground_truth_recorded=bool(f.attrs['ground_truth_recorded']),
                controller_reset_events_recorded=bool(f.attrs['controller_reset_events_recorded']))
    return dict(details, **{'verified': True, 'schema': manifest['schema'], 'frames_per_camera': len(times),
            'control_steps': len(times) - 1, 'action_recorded': manifest['action_recorded'],
            'action_count': 0 if actions is None else len(actions), 'native_resolution': [640, 480],
            'depth_recorded': manifest['depth_recorded'],
            'physics_replay': trace is not None, 'status': summary['status'],
            'success': summary['success']})
