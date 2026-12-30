"""Real MuJoCo depth: metric scale, RGB alignment and single-file persistence."""
import copy

import h5py
import numpy as np
import pytest

from autoarm.config import DEFAULT, validate
from autoarm.hdf5_episode import validate_episode, read_episode
from autoarm.replay import EpisodeReplayData
from autoarm.runner import run
from autoarm.tcb710_env import TCB710Env


def test_native_depth_is_metric_camera_z_and_preserves_rgb_and_physics():
    env = TCB710Env(camera_width=128, camera_height=128,
                    external_camera_profile='tabletop_overview')
    try:
        env.reset()
        camera = env.model.camera('agentview').id
        original_pos = env.model.cam_pos[camera].copy()
        original_quat = env.model.cam_quat[camera].copy()
        # Looking vertically at an unobstructed tabletop patch, exactly 1 m away.
        # Every pixel on this plane has Z=1 m, while radial range grows off-axis.
        env.model.cam_pos[camera] = [.50, 0, 1.74]
        env.model.cam_quat[camera] = [1, 0, 0, 0]
        env.sim.forward()
        rgb_before = env._camera('agentview')
        time_before = env.data.time
        qpos_before = env.data.qpos.copy()
        depth = env.render_depth('agentview')
        assert depth.shape == (128, 128) and depth.dtype == np.float32
        np.testing.assert_allclose(depth[52:76,52:76], 1., atol=2e-4)
        np.testing.assert_array_equal(env._camera('agentview'), rgb_before)
        np.testing.assert_array_equal(env.data.qpos, qpos_before)
        assert env.data.time == time_before
        env.model.cam_pos[camera] = original_pos
        env.model.cam_quat[camera] = original_quat
        env.sim.forward()
        depth = env.render_depth('agentview')
        assert np.any(depth == 0), 'Background must be invalid=0, not the far plane distance'
        assert np.any(depth > 0)
        wrist = env.render_depth('robot0_eye_in_hand')
        assert wrist.shape == depth.shape and np.all(np.isfinite(wrist))
        assert np.any(wrist > 0)
    finally:
        env.close()


def test_rgbd_episode_has_two_aligned_depth_fields_and_checks_corruption(tmp_path):
    cfg = copy.deepcopy(DEFAULT)
    cfg['simulation'].update(playback_rate=0, external_camera_profile='tabletop_overview',
                             camera_width=640, camera_height=480)
    cfg['task'].update(type='command_sequence', commands=[{'action':'hold','steps':2}])
    assert cfg['recording']['save_depth']
    path = tmp_path/'rgbd.hdf5'
    result = run(cfg, path)
    assert result['success']
    assert list(tmp_path.iterdir()) == [path]
    assert validate_episode(path)['depth_recorded']
    ep = EpisodeReplayData(path)
    env = TCB710Env(external_camera_profile='tabletop_overview')
    try:
        ep.trace.restore(env.sim, 0)
        with h5py.File(path,'r') as f:
            assert set(f['cameraDepth']) == {'external','wrist'}
            assert f['action'].shape == (2,7)
            assert f['object/can_pose'].shape == (3,7)
            assert f['joint_velocity'].shape == (3,8)
            times = f['motion_timestamp'][:]
            np.testing.assert_array_equal(f['image_timestamp'][:],times)
            np.testing.assert_allclose(f['action_timestamp'][:],
                np.column_stack((times[:-1],times[1:])),atol=1e-6,rtol=0)
            for name,camera in [('external','agentview'),('wrist','robot0_eye_in_hand')]:
                ds = f['cameraDepth/'+name]
                assert ds.shape == (3,480,640) and ds.dtype == np.float32
                assert ds.chunks == (1,480,640) and ds.compression == 'gzip' and ds.fletcher32
                assert ds.attrs['unit'] == 'm'
                assert ds.attrs['aligned_to'] == 'cameraColor/'+name
                assert ds.attrs['timestamp'] == 'image_timestamp'
                assert ds.attrs['near_clip_m'] > 0
                assert ds.attrs['far_clip_m'] > ds.attrs['near_clip_m']
                np.testing.assert_array_equal(ds[0], env.render_depth(camera))
                # Separate GL contexts can round a few shaded RGB channels by 1.
                # Depth/pixel geometry above must still match exactly.
                np.testing.assert_allclose(f['cameraColor/'+name][0], env._camera(camera),
                                           atol=1, rtol=0)
                assert np.any(ds[:] > 0)
    finally:
        env.close()
    with h5py.File(path,'r+') as f:
        f['cameraDepth/wrist'][1,12,18] = np.nan
    with pytest.raises(ValueError,match='Invalid metric depth'):
        validate_episode(path)
    with h5py.File(path,'r+') as f:
        del f['cameraDepth/wrist']
    with pytest.raises(ValueError,match='Both external and wrist'):
        read_episode(path)


def test_save_depth_must_be_boolean():
    cfg = copy.deepcopy(DEFAULT)
    cfg['recording']['save_depth'] = 'true'
    with pytest.raises(ValueError,match='save_depth must be bool'):
        validate(cfg)
