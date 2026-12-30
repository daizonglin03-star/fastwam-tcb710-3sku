"""Single-file capture, strict alignment, failure persistence and real replay."""
import copy
import hashlib
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from autoarm.config import DEFAULT, load
from autoarm.action_normalization import CONTROLLER_ACTION_SPACE, MINMAX_ACTION_SPACE, denormalize_action
from autoarm.hdf5_episode import HDF5EpisodeRecorder, LEGACY_SCHEMA, V2_SCHEMA, SCHEMA, read_episode, validate_episode
from autoarm.runner import run
from autoarm.replay import EpisodeReplayData, ReplayError, ReplaySession, replay
from autoarm.tcb710_env import TCB710Env
from test_collision_guard_and_mount import probe_scene


def cfg_for(commands=None):
    cfg = copy.deepcopy(DEFAULT)
    # These RGB-only fixtures stub the color renderer; depth uses real rendering
    # in the dedicated metric-depth integration tests.
    cfg['recording']['save_depth'] = False
    cfg['simulation'].update(gui=False, arm_motion_profile='fast',
                             camera_width=640, camera_height=480, playback_rate=0)
    cfg['task'].update(type='command_sequence', commands=commands or [{'action':'hold','steps':3}])
    return cfg


def blank_camera(self, name):
    color = [11, 37, 192] if name == 'agentview' else [205, 41, 7]
    return np.full((480, 640, 3), color, np.uint8)


def test_defaults_and_recommended_preset_use_single_hdf5():
    assert load()['recording']['mode'] == 'hdf5'
    assert load()['simulation']['camera_width'] == 640
    assert load('configs/tcb710_realsense_fast.json')['recording']['mode'] == 'hdf5'


def test_streaming_exact_rgb_and_quaternion_state_replay_without_sidecars(tmp_path):
    cfg = cfg_for([{'action':'move_delta','delta_xyz':[.012,0,0]}, {'action':'hold','steps':2}])
    with patch.object(TCB710Env, '_camera', blank_camera), \
            patch('autoarm.capture.probe_hevc_tools', side_effect=AssertionError('HDF5 needs no ffmpeg')):
        result = run(cfg, tmp_path/'one')
        file = tmp_path/'one.hdf5'
        assert result['success']
        assert list(tmp_path.iterdir()) == [file]
        assert validate_episode(file)['verified']
        n = result['control_steps']
        with h5py.File(file, 'r') as f:
            assert set(f) == {'cameraColor','eef_pose','joint','motion_timestamp','image_timestamp',
                              'skill_id','state','action','action_timestamp','action_skill_id',
                              'task','object','contact','joint_velocity'}
            assert set(f['cameraColor']) == {'external','wrist'}
            assert f['cameraColor/external'].shape == (n+1,480,640,3)
            assert f['cameraColor/external'].compression == 'gzip'
            assert f['cameraColor/external'].chunks == (1,480,640,3)
            assert f['cameraColor/external'].fletcher32
            np.testing.assert_equal(f['cameraColor/external'][0], np.full((480,640,3),[11,37,192]))
            np.testing.assert_equal(f['cameraColor/wrist'][-1], np.full((480,640,3),[205,41,7]))
            assert f['joint'].shape == (n+1,8)
            assert f['eef_pose'].shape == (n+1,7)
            assert f['eef_pose'].attrs['columns'] == 'x,y,z,qx,qy,qz,qw'
            assert f['eef_pose'].attrs['quaternion_order'] == 'xyzw'
            np.testing.assert_allclose(np.linalg.norm(f['eef_pose'][:,3:], axis=1), 1, atol=1e-6)
            assert f.attrs['schema'] == SCHEMA
            assert f.attrs['control_steps'] == n
            assert f.attrs['action_count'] == n
            assert 'action_alignment' not in f.attrs
            assert f['state/controller_reset_before_action'].shape == (n,)
            ts = f['motion_timestamp'][:]
            np.testing.assert_array_equal(f['image_timestamp'][:], ts)
            assert f.attrs['episode_result'] == 'success'
        digest = hashlib.sha256(file.read_bytes()).digest()
        ep = EpisodeReplayData(file)
        assert ep.total == n and ep.actions.shape == (n,7)
        assert 'action' in ep.data
        report = replay(file, mode='state', interactive=False)
        assert report['status'] == 'complete'
        assert report['trajectory_within_tolerance']
        assert report['output_dir'] is None
        env = TCB710Env(arm_motion_profile='fast')
        try:
            actions_session = ReplaySession(ep,env,mode='actions')
            actions_session.goto(n)
            assert actions_session.fidelity_good
            session = ReplaySession(ep,env,mode='state')
            session.goto(n)
            np.testing.assert_equal(env.data.qpos,ep.trace.data['qpos'][-1])
            session.goto(0)
            np.testing.assert_equal(env.data.qpos,ep.trace.data['qpos'][0])
        finally:
            env.close()
        assert hashlib.sha256(file.read_bytes()).digest() == digest
        assert list(tmp_path.iterdir()) == [file]
        with pytest.raises(FileExistsError):
            run(cfg,file)


@pytest.mark.parametrize('kind', ['truncated', 'failure', 'zero_actions', 'exception'])
def test_partial_outcomes_are_saved_and_closed(tmp_path, kind):
    commands = [{'action':'hold','steps':4}]
    if kind == 'failure':
        commands = [{'action':'check','condition':'can_grasped'}]
    cfg = cfg_for(commands)
    if kind == 'truncated':
        cfg['simulation']['max_control_steps'] = 2
    file = tmp_path/'out.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera):
        if kind in ('zero_actions','exception'):
            original = TCB710Env.step
            count = [0]
            def broken(env,action):
                count[0] += 1
                if count[0] > (0 if kind == 'zero_actions' else 1):
                    raise RuntimeError('test controller failure')
                return original(env,action)
            with patch.object(TCB710Env,'step',broken):
                result = run(cfg,file)
        else:
            result = run(cfg,file)
    assert not result['success']
    assert list(tmp_path.iterdir()) == [file]
    with h5py.File(file,'r+') as f:
        assert f.attrs['complete']
        assert not f.attrs['success']
        assert f.attrs['episode_result'] == ('truncated' if kind in ('truncated','failure') else 'technical_error')
        assert len(f['eef_pose']) == result['control_steps']+1
        assert f.attrs['control_steps'] == result['control_steps']
        assert f['action'].shape == (result['control_steps'],7)
        assert f['action_timestamp'].shape == (result['control_steps'],2)
        if kind in ('zero_actions','failure'):
            assert f['eef_pose'].shape == (1,7)
    read_episode(file)


def test_collision_stop_keeps_last_executed_state(tmp_path):
    cfg = cfg_for()
    cfg['task'].update(type='move_to_pose',eef_target_xyz=[.22,0,1.01935])
    file = tmp_path/'collision.hdf5'
    with patch('autoarm.tcb710_env.build_xml',return_value=probe_scene()), \
            patch.object(TCB710Env,'_camera',blank_camera):
        result = run(cfg,file)
        assert result['status'] == 'collision_blocked'
        ep = EpisodeReplayData(file)
        assert ep.total == result['control_steps']
        with h5py.File(file) as f:
            assert f['state/controller_reset_during_action'][-1] == 1
            assert f.attrs['outcome_label_valid']
        env = TCB710Env(arm_motion_profile='fast')
        try:
            session = ReplaySession(ep,env,mode='state')
            session.goto(ep.total)
            np.testing.assert_allclose(env.data.qpos,ep.trace.data['qpos'][-1],atol=1e-12)
            actions = ReplaySession(ep,env,mode='actions')
            actions.goto(ep.total)
            assert actions.fidelity_good
        finally:
            env.close()


def test_invalid_clock_is_rejected_and_incomplete_write_is_marked(tmp_path):
    cfg = cfg_for()
    file = tmp_path/'clock.hdf5'
    with patch.object(TCB710Env,'_camera',blank_camera):
        env = TCB710Env()
        rec = HDF5EpisodeRecorder(file)
        try:
            obs = env.reset()
            rec.start(obs,env)
            with pytest.raises(ValueError,match='timestamps'):
                rec.record(obs,env,1,action=np.zeros(7),action_start_sim_time_s=0)
            rec.finish(result={'config':cfg,'control_steps':1,'status':'exception'})
            assert rec.closed
        finally:
            env.close()
    with h5py.File(file,'r') as f:
        assert not f.attrs['complete']
    with pytest.raises(ValueError,match='incomplete'):
        read_episode(file)


def test_reader_rejects_misaligned_image_times(tmp_path):
    file = tmp_path/'bad.hdf5'
    with patch.object(TCB710Env,'_camera',blank_camera):
        run(cfg_for(),file)
    with h5py.File(file,'r+') as f:
        f['image_timestamp'][0] += .01
    with pytest.raises(ValueError,match='timestamps'):
        read_episode(file)


def test_quaternion_episode_without_optional_metadata_or_physics(tmp_path):
    cfg = cfg_for()
    cfg['recording'].update(save_skill_metadata=False, save_physics_states=False, save_ground_truth=False)
    file = tmp_path/'minimal.hdf5'
    with patch.object(TCB710Env,'_camera',blank_camera):
        result = run(cfg,file)
    with h5py.File(file) as f:
        assert set(f) == {'cameraColor', 'eef_pose', 'joint', 'motion_timestamp', 'image_timestamp',
                          'action', 'action_timestamp', 'state', 'task'}
    ep = EpisodeReplayData(file)
    assert ep.total == result['control_steps']
    assert ep.trace is None and ep.actions.shape == (ep.total,7)
    assert validate_episode(file)['action_count'] == ep.total
    with pytest.raises(ReplayError, match='save_physics_states=true'):
        ReplaySession(ep,None,mode='state')


@pytest.mark.parametrize('corruption, message', [('quaternion', 'quaternion'), ('counts', 'counts')])
def test_reader_checks_quaternion_and_frame_counts(tmp_path, corruption, message):
    file = tmp_path/'bad.hdf5'
    with patch.object(TCB710Env,'_camera',blank_camera):
        run(cfg_for(),file)
    with h5py.File(file,'r+') as f:
        if corruption == 'quaternion':
            f['eef_pose'][0,3:] = 0
        else:
            f.attrs['control_steps'] += 1
    with pytest.raises(ValueError, match=message):
        read_episode(file)


@pytest.fixture
def legacy_episode(tmp_path):
    """Capture actual inputs/reset events to exercise the historical v1 reader."""
    actions, resets = [], []
    pending = [0]
    original_record = HDF5EpisodeRecorder.record
    original_reset = HDF5EpisodeRecorder.controller_reset_goal
    def record(rec, obs, env, step, **kwargs):
        if step:
            actions.append(np.asarray(kwargs['action']).copy())
            resets.append(pending[0])
            pending[0] = 0
        return original_record(rec,obs,env,step,**kwargs)
    def reset(rec, step):
        original_reset(rec,step)
        pending[0] += 1
    file = tmp_path/'legacy.hdf5'
    with patch.object(TCB710Env,'_camera',blank_camera), \
            patch.object(HDF5EpisodeRecorder,'record',record), \
            patch.object(HDF5EpisodeRecorder,'controller_reset_goal',reset):
        run(cfg_for([{'action':'move_delta','delta_xyz':[.012,0,0]}]),file)
    with h5py.File(file,'r+') as f:
        for name in ('action_skill_id','joint_velocity','object','contact','task',
                     'state/controller_reset_during_action'):
            del f[name]
        f.attrs['schema'] = LEGACY_SCHEMA
        f.attrs['action_count'] = len(actions)
        del f.attrs['control_steps']
        for name in ('action','action_timestamp','state/controller_reset_before_action'):
            del f[name]
        f.create_dataset('action',data=np.asarray(actions,dtype=np.float32))
        ts = f['motion_timestamp'][:]
        f.create_dataset('action_timestamp',data=np.column_stack((ts[:-1],ts[1:])))
        f.create_dataset('state/controller_reset_before_action',data=np.asarray(resets,dtype=np.int32))
        f['state/simulation'].attrs['controller_reset_events_recorded'] = True
    return file


def test_legacy_hdf5_actions_still_replay(legacy_episode):
    ep = EpisodeReplayData(legacy_episode)
    assert ep.manifest['action_recorded']
    assert ep.actions.shape == (ep.total,7)
    assert ep.controller_reset_counts.sum() > 0
    report = replay(legacy_episode,mode='actions',interactive=False)
    assert report['status'] == 'complete' and report['trajectory_within_tolerance']
    state_report = replay(legacy_episode,mode='state',interactive=False)
    assert state_report['trajectory_within_tolerance']


def test_legacy_reader_still_rejects_misaligned_action_times(legacy_episode):
    with h5py.File(legacy_episode,'r+') as f:
        f['action_timestamp'][0,0] += .01
    with pytest.raises(ValueError,match='timestamps'):
        read_episode(legacy_episode)


def test_v2_reader_and_state_replay_keep_action_prohibition(tmp_path):
    file = tmp_path/'v2.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera):
        run(cfg_for(), file)
    with h5py.File(file, 'r+') as f:
        for name in ('joint_velocity','object','contact','task'):
            del f[name]
        f.attrs['schema'] = V2_SCHEMA
        for name in ('action','action_timestamp','action_skill_id',
                     'state/controller_action','state/controller_reset_before_action','state/controller_reset_during_action'):
            del f[name]
    assert read_episode(file)[3] is None
    with patch.object(TCB710Env, '_camera', blank_camera):
        assert replay(file, mode='state', interactive=False)['trajectory_within_tolerance']
    with h5py.File(file, 'r+') as f:
        f.create_dataset('action', data=np.zeros((3,7),np.float32))
    with pytest.raises(ValueError, match='must not contain'):
        read_episode(file)


def test_minmax_action_matches_actual_dispatch_and_adjacent_observations(tmp_path):
    from autoarm.executor import AutoExecutor
    commands, snapshots, intervals, starts, ends = [], [], [], [], []
    original = TCB710Env.step
    def step(env, action):
        commands.append(np.asarray(action, dtype=np.float32).copy())
        start = float(env.data.time)
        starts.append(np.concatenate(env._eef_pose()).astype(np.float32))
        result = original(env, action)
        ends.append(np.concatenate(env._eef_pose()).astype(np.float32))
        intervals.append([start, float(env.data.time)])
        snapshots.append((env.data.qvel.copy(), env.data.xpos[env._can_body].copy(),
                          env.data.xquat[env._can_body][[1,2,3,0]].copy()))
        return result
    def execute(ex, command):
        ex.recorder.set_skill('GRASP')
        ex.env.robots[0].controller.reset_goal()
        ex.env.robots[0].controller.reset_goal()
        ex._step(np.array([0,0,0,0,0,0,1.5]))
        ex.recorder.set_skill('LIFT')
        ex._step(np.array([.001,0,0,0,0,0,-1]))
        # Terminal reset belongs to no future Action.
        ex.env.robots[0].controller.reset_goal()
        return True, None
    file = tmp_path/'dispatch.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera), patch.object(TCB710Env, 'step', step), \
            patch('autoarm.runner.execute_command', execute):
        run(cfg_for(), file)
    with h5py.File(file) as f:
        assert f.attrs['action_space'] == MINMAX_ACTION_SPACE
        action = f['action']
        assert action.attrs['normalization'] == 'minmax'
        assert action.attrs['alignment'] == 'transition'
        assert action.attrs['timestamp'] == 'action_timestamp'
        np.testing.assert_array_equal(action.attrs['minimum'], [-1.] * 7)
        np.testing.assert_array_equal(action.attrs['maximum'], [1.] * 7)
        np.testing.assert_array_equal(action.attrs['feature_range'], [0., 1.])
        # The original 1.5 command remains available for exact controller replay.
        np.testing.assert_array_equal(f['state/controller_action'][:], commands)
        assert action[0,-1] == 1. and action[1,-1] == 0.
        np.testing.assert_array_equal(action[0,:6], [.5] * 6)
        assert 0.5 < action[1,0] < 1.
        np.testing.assert_allclose(denormalize_action(action[:], action.attrs['minimum'], action.attrs['maximum']),
                                   np.clip(commands, -1., 1.), atol=6e-8, rtol=0)
        np.testing.assert_array_equal(f['action_timestamp'][:], intervals)
        np.testing.assert_array_equal(f['action_timestamp'][:,0], f['motion_timestamp'][:-1])
        np.testing.assert_array_equal(f['action_timestamp'][:,1], f['motion_timestamp'][1:])
        np.testing.assert_array_equal(f['eef_pose'][:-1], starts)
        np.testing.assert_array_equal(f['eef_pose'][1:], ends)
        np.testing.assert_array_equal(f['state/controller_reset_before_action'][:], [2,0])
        np.testing.assert_array_equal(f['state/controller_reset_during_action'][:], [0,0])
        assert f['state'].attrs['unconsumed_reset_count'] == 1
        names = __import__('json').loads(f['skill_id'].attrs['names'])
        assert [names[i] for i in f['skill_id'][:]] == ['RESET','GRASP','LIFT']
        assert [names[i] for i in f['action_skill_id'][:]] == ['GRASP','LIFT']
        for i, (qvel, pos, quat) in enumerate(snapshots, 1):
            np.testing.assert_array_equal(f['object/can_pose'][i], np.r_[pos,quat].astype(np.float32))
    # Tests use real native MuJoCo physics; only the RGB renderer is stubbed.
    ep = EpisodeReplayData(file)
    np.testing.assert_array_equal(ep.actions, commands)
    env = TCB710Env(arm_motion_profile='fast')
    try:
        session = ReplaySession(ep, env, mode='actions')
        session.goto(ep.total)
        assert session.fidelity_good
    finally:
        env.close()


@pytest.mark.parametrize('corruption', ['action', 'bounds', 'range', 'raw', 'missing_raw'])
def test_reader_rejects_inconsistent_minmax_storage(tmp_path, corruption):
    file = tmp_path/'bad_minmax.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera):
        run(cfg_for(), file)
    with h5py.File(file, 'r+') as f:
        if corruption == 'action':
            f['action'][0,0] = .75
        elif corruption == 'bounds':
            f['action'].attrs['maximum'] = f['action'].attrs['minimum']
        elif corruption == 'range':
            f['action'].attrs['feature_range'] = [-1., 1.]
        elif corruption == 'raw':
            f['state/controller_action'][0,0] = .25
        else:
            del f['state/controller_action']
    with pytest.raises(ValueError, match='Min-Max|controller Action'):
        read_episode(file)


def test_action_cannot_start_after_unobserved_physics_step(tmp_path):
    file = tmp_path/'unobserved.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera):
        env = TCB710Env()
        rec = HDF5EpisodeRecorder(file)
        try:
            rec.start(env.reset(), env)
            env.step(np.zeros(7))
            with pytest.raises(ValueError, match='start timestamps'):
                rec.before_action(np.zeros(7), env)
            assert not rec.in_action and rec.steps == 0
        finally:
            rec.finish(result={'status':'exception'})
            env.close()
    with h5py.File(file) as f:
        assert not f.attrs['complete']
        assert len(f['action']) == 0 and len(f['eef_pose']) == 1


def test_original_v3_controller_actions_remain_readable_and_replayable(tmp_path):
    file = tmp_path/'original_v3.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera):
        run(cfg_for(), file)
    with h5py.File(file, 'r+') as f:
        raw = f['state/controller_action'][:]
        f['action'][:] = raw
        del f['state/controller_action']
        for attrs in (f.attrs, f['action'].attrs):
            attrs['action_space'] = CONTROLLER_ACTION_SPACE
        for key in ('normalization', 'normalization_source', 'minimum', 'maximum', 'feature_range',
                    'clip_before_normalization'):
            del f['action'].attrs[key]
    np.testing.assert_array_equal(read_episode(file)[3], raw)
    with patch.object(TCB710Env, '_camera', blank_camera):
        assert replay(file, mode='actions', interactive=False)['trajectory_within_tolerance']


@pytest.mark.parametrize('task_type', ['pick_place_can','move_to_pose','command_sequence','live_control'])
@pytest.mark.parametrize('explicit', [False, True])
def test_task_language_uses_actual_task_and_preserves_explicit_text(tmp_path, task_type, explicit):
    import json
    from autoarm.hdf5_episode import task_metadata, read_task
    cfg = cfg_for()
    cfg['task']['type'] = task_type
    cfg['task']['eef_target_xyz'] = [.3,0,1]
    if explicit:
        cfg['task'].update(instruction='  User supplied task.  ', language='custom')
    world = {'target_xy_world':[.17,.27], 'source_xyz_actual':[.17,-.27,.8]}
    meta = task_metadata(cfg['task'], world)
    assert meta['instruction_valid'] == (explicit or task_type == 'pick_place_can')
    if explicit:
        assert meta['instruction'] == '  User supplied task.  '
    if task_type == 'pick_place_can' and not explicit:
        cfg['task']['skills'] = ['APPROACH','GRASP']
        assert not task_metadata(cfg['task'], world)['instruction_valid']
    # Persist actual world metadata without running long motions in this unit test.
    file = tmp_path/'label.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera):
        env = TCB710Env()
        rec = HDF5EpisodeRecorder(file, recording={'save_physics_states':False})
        try:
            obs = env.reset()
            from autoarm.executor import configure_world
            resolved = configure_world(env, cfg)
            rec.set_task(cfg['task'], resolved, env)
            rec.start(obs, env)
            rec.finish(result={'config':cfg, 'status':'interrupted','control_steps':0})
        finally:
            if not rec.closed:
                rec.finish()
            env.close()
    task = read_task(file)
    goal = json.loads(task['goal_json'])
    assert 'configured' in goal and 'source_pose_world_xyzw' in goal['resolved']
    if task_type == 'pick_place_can':
        assert goal['resolved']['target_pose_world_xyzw'][:2] == goal['resolved']['target_xy_world']
    if explicit:
        assert task['instruction'] == cfg['task']['instruction']


@pytest.mark.parametrize('action', [np.zeros(6), np.zeros((1,7)), np.full(7,np.nan), np.full(7,np.inf)])
def test_invalid_action_never_steps_or_publishes_complete(tmp_path, action):
    def execute(ex, command):
        ex._step(action)
        return True, None
    file = tmp_path/'invalid.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera), patch('autoarm.runner.execute_command',execute), \
            patch.object(TCB710Env,'step',side_effect=AssertionError('Must not dispatch invalid input')) as step:
        result = run(cfg_for(),file)
    assert not step.called and result['control_steps'] == 0
    with h5py.File(file) as f:
        assert not f.attrs['complete']
        assert f['action'].shape == (0,7)
        assert f.attrs['episode_result'] == 'technical_error'


def test_partial_hdf5_append_failure_rolls_back_and_closes(tmp_path):
    original = HDF5EpisodeRecorder._append
    def append(rec, name, value):
        original(rec, name, value)
        if rec.frames == 1 and name == 'joint':
            raise OSError('Injected disk write failure')
    file = tmp_path/'io_error.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera), patch.object(HDF5EpisodeRecorder,'_append',append):
        result = run(cfg_for(),file)
    assert result['control_steps'] == 1
    with h5py.File(file) as f:
        assert not f.attrs['complete']
        assert f.attrs['episode_result'] == 'technical_error'
        assert f['action'].shape == (0,7) and f['eef_pose'].shape == (1,7)
        assert 'Injected disk' in f.attrs['recording_exception']


@pytest.mark.parametrize('field', ['action','object/can_velocity','contact/pad_touch','joint_velocity'])
def test_missing_core_or_declared_ground_truth_is_rejected(tmp_path, field):
    file = tmp_path/'missing.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera):
        run(cfg_for(), file)
    with h5py.File(file, 'r+') as f:
        del f[field]
    with pytest.raises((KeyError,ValueError)):
        validate_episode(file)


@pytest.mark.parametrize('field', ['object/can_pose','joint_velocity','contact/pad_normal_force_n'])
def test_invalid_ground_truth_is_rejected(tmp_path, field):
    file = tmp_path/'bad_gt.hdf5'
    with patch.object(TCB710Env, '_camera', blank_camera):
        run(cfg_for(),file)
    with h5py.File(file, 'r+') as f:
        f[field][0] = 0 if field == 'object/can_pose' else np.nan
    with pytest.raises(ValueError):
        validate_episode(file)


def test_observed_skill_failure_and_interrupt_have_distinct_validity(tmp_path):
    for interrupted in (False,True):
        cfg = cfg_for()
        cfg['task']['type'] = 'pick_place_can'
        def execute(ex, name):
            ex._step(ex._action())
            if interrupted:
                raise KeyboardInterrupt()
            return False
        file = tmp_path/('interrupt.hdf5' if interrupted else 'failure.hdf5')
        with patch.object(TCB710Env,'_camera',blank_camera), \
                patch('autoarm.executor.AutoExecutor.execute',execute):
            run(cfg,file)
        with h5py.File(file) as f:
            assert f.attrs['complete']
            assert f.attrs['episode_result'] == ('truncated' if interrupted else 'observed_failure')
            assert bool(f.attrs['outcome_label_valid']) == (not interrupted)
            assert f['action'].shape == (1,7)


def test_native_velocity_is_world_frame_and_reads_distinct_dof_addresses():
    with patch.object(TCB710Env, '_camera', blank_camera):
        env = TCB710Env()
    try:
        mj = env.mj
        np.testing.assert_array_equal(env.model.body_ipos[env._can_body],np.zeros(3))
        joint = env.model.joint('can_free_joint')
        qa, va = joint.qposadr[0], joint.dofadr[0]
        env.data.qpos[qa:qa+7] = [.3,0,1.5,np.sqrt(.5),0,0,np.sqrt(.5)]
        env.data.qvel[:] = np.linspace(-.2,.2,env.model.nv)
        env.data.qvel[va:va+6] = [.1,-.2,.3,.4,.5,.6]
        env.sim.forward()
        before = (env.data.qpos.copy(),env.data.qvel.copy(),env.data.ctrl.copy(),env.data.time)
        gt = env.get_ground_truth()
        jp, jr = np.zeros((3,env.model.nv)), np.zeros((3,env.model.nv))
        mj.mj_jacBodyCom(env.model, env.data, jp, jr, env._can_body)
        expected = np.r_[jp@env.data.qvel,jr@env.data.qvel]
        np.testing.assert_allclose(gt['object/can_velocity'],expected,atol=1e-12)
        np.testing.assert_allclose(expected[:3],[.1,-.2,.3],atol=1e-12)
        np.testing.assert_allclose(expected[3:],[-.5,.4,.6],atol=1e-12)
        names = __import__('autoarm.tcb710_model',fromlist=['JOINT_NAMES']).JOINT_NAMES
        from autoarm.gripper_4c2 import MASTER_JOINT
        addresses = [env.model.joint(name).dofadr[0] for name in list(names)+[MASTER_JOINT]]
        np.testing.assert_allclose(gt['joint_velocity'],env.data.qvel[addresses])
        assert not np.any(gt['contact/pad_touch'])
        assert not np.any(gt['contact/pad_normal_force_n'])
        for current,saved in zip((env.data.qpos,env.data.qvel,env.data.ctrl,env.data.time),before):
            np.testing.assert_array_equal(current,saved)
        start = env.data.xpos[env._can_body].copy()
        for _ in range(5):
            mj.mj_step(env.model,env.data)
        env.sim.forward()
        change = env.data.xpos[env._can_body]-start
        np.testing.assert_allclose(change[:2]/(5*env.model.opt.timestep), expected[:2],atol=1e-6)
    finally:
        env.close()


def test_task_instruction_has_no_effect_on_control_or_physics(tmp_path):
    recorded = []
    for instruction in (None, 'Keep this original user label.'):
        cfg = cfg_for([{'action':'move_delta','delta_xyz':[.012,0,0]}])
        cfg['task']['instruction'] = instruction
        file = tmp_path/('implicit.hdf5' if instruction is None else 'explicit.hdf5')
        with patch.object(TCB710Env,'_camera',blank_camera):
            assert run(cfg,file)['success']
        with h5py.File(file) as f:
            recorded.append({name: f[name][:] for name in
                ('action','eef_pose','state/simulation/qpos','state/simulation/qvel','state/simulation/ctrl')})
    for name in recorded[0]:
        np.testing.assert_array_equal(recorded[0][name],recorded[1][name])


def test_unsupported_ground_truth_backend_is_declared_without_fabricated_values(tmp_path):
    cfg = cfg_for()
    cfg['simulation'].update(robot='Panda', arm_motion_profile='legacy')
    # A deterministic non-native backend with real measured joint fields.
    from test_physics_replay import ReplayFakeEnv
    class Backend(ReplayFakeEnv):
        def _obs(self):
            obs = super()._obs()
            obs.update(robot0_joint_pos=np.arange(7,dtype=np.float32),
                       robot0_gripper_qpos=np.array([.1,.1],dtype=np.float32))
            return obs
    file = tmp_path/'backend.hdf5'
    with patch('autoarm.runner.make_env',return_value=Backend()):
        assert run(cfg,file)['success']
    with h5py.File(file) as f:
        assert not f.attrs['ground_truth_available'] and not f.attrs['ground_truth_recorded']
        assert f.attrs['ground_truth_unavailable_reason']
        assert 'object' not in f and 'contact' not in f and 'joint_velocity' not in f
    assert read_episode(file)[3].shape == (3,7)


@pytest.mark.parametrize('mutation', ['version','model','robot','events','mujoco'])
def test_v3_action_replay_guards(tmp_path, mutation):
    file = tmp_path/'guard.hdf5'
    with patch.object(TCB710Env,'_camera',blank_camera):
        run(cfg_for(),file)
        env = TCB710Env(arm_motion_profile='fast')
    try:
        ep = EpisodeReplayData(file)
        if mutation == 'version':
            env.controller_law_version = 'unknown_law'
        elif mutation == 'model':
            ep.manifest['model_signature']['nq'] += 1
        elif mutation == 'robot':
            ep.manifest['robot'] = 'Panda'
        elif mutation == 'events':
            ep.manifest['controller_reset_events_recorded'] = False
        else:
            ep.manifest['mujoco_version'] = 'different-engine'
        with pytest.raises(ReplayError, match='mismatch|incomplete'):
            ReplaySession(ep,env,mode='actions')
    finally:
        env.close()


def test_physics_step_exception_without_terminal_observation_is_incomplete(tmp_path):
    original = TCB710Env.step
    def step(env, action):
        original(env,action)
        raise RuntimeError('Interrupted after physical integration')
    file = tmp_path/'partial_step.hdf5'
    with patch.object(TCB710Env,'_camera',blank_camera),patch.object(TCB710Env,'step',step):
        result = run(cfg_for(),file)
    # Existing executor did not count this failed env.step. Do not invent an action.
    assert result['control_steps'] == 0
    with h5py.File(file) as f:
        assert f['action'].shape == (0,7)
        assert not f.attrs['complete'] and f.attrs['episode_result'] == 'technical_error'
