"""Physics Replay tests with a deterministic MuJoCo-shaped simulator fake.

These tests exercise actual saved physics snapshots/restore, reverse seek,
action-driven stepping, control resets, checksums, model/layout validation and
v1.3 compatibility. They do NOT claim a real robosuite installation exists.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from autoarm.config import DEFAULT
from autoarm.runner import run
from autoarm.replay import (EpisodeReplayData, ReplayError, ReplaySession,
                            _parse_control, replay)
from autoarm.physics_trace import PhysicsTraceReader
from scripts.validate_episode import validate as validate_episode
from test_capture import FakeEnvNative


class State:
    def __init__(self, env):
        self.env = env

    def flatten(self):
        env = self.env
        return np.concatenate([
            [env.sim.data.time], env.sim.data.qpos, env.sim.data.qvel,
            env.eef, [env.step_n],
        ]).astype(np.float64)


class FullFakeSim:
    class FakeModel:
        nq = 7
        nv = 7
        na = 0
        nu = 7
        nbody = 1
        ngeom = 1
        nsite = 1
        nmocap = 0
        def get_xml(self):
            return '<mujoco model="fake_panda_pickplace"/>'

    def __init__(self, env):
        from test_standalone import FakeData
        self.env = env
        self.data = FakeData(env)
        self.data.qvel = np.zeros(7, dtype=np.float64)
        self.data.ctrl = np.zeros(7, dtype=np.float64)
        self.data.act = np.zeros(0, dtype=np.float64)
        self.model = self.FakeModel()

    def get_state(self):
        return State(self.env)

    def set_state_from_flattened(self, array):
        array = np.asarray(array)
        if array.shape != (19,):
            raise ValueError('Bad simulator state shape')
        self.data.time = float(array[0])
        self.data.qpos[:] = array[1:8]
        self.data.qvel[:] = array[8:15]
        self.env.eef[:] = array[15:18]
        self.env.step_n = int(array[18])

    def forward(self):
        self.data.body_xpos[0] = self.data.qpos[:3]


class ReplayFakeEnv(FakeEnvNative):
    def __init__(self):
        super().__init__()
        self.sim = FullFakeSim(self)

    def reset(self):
        self.eef[:] = [0, -0.3, 1.05]
        self.robots[0].controller.reference_target_pos[:] = self.eef
        self.sim.data.qpos[:] = [0.02, -0.42, 0.86, 1, 0, 0, 0]
        self.sim.data.qvel[:] = 0
        self.sim.data.time = 0
        self.sim.forward()
        self.step_n = 0
        return self._obs()


def create_recording(root, *, physics=True, commands=None):
    cfg = copy.deepcopy(DEFAULT)
    cfg['simulation'].update({'gui': False, 'video': True,
                              'camera_width': 640, 'camera_height': 480,
                              'terminal_hold_frames': 0, 'max_wall_seconds': 300})
    cfg['recording'].update({'mode': 'episode', 'include_full_video': False,
                             'lossless_stride_steps': 5, 'save_physics_states': physics,
                             'save_skill_metadata': False, 'h265_preset': 'ultrafast'})
    cfg['task'].update({'type': 'command_sequence', 'commands': commands or [
        {'action': 'move_xyz', 'xyz': [0.08, -0.3, 1.05], 'speed': 0.8},
        {'action': 'hold', 'steps': 5},
    ]})
    with patch('autoarm.runner.make_env', return_value=ReplayFakeEnv()):
        summary = run(cfg, str(root))
    assert summary['success'], summary.get('failure_reason')
    return summary


class ReplayTests(unittest.TestCase):
    def test_snapshots_physically_restore_and_allow_arbitrary_seek(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'episode'
            summary = create_recording(root)
            self.assertGreater(summary['control_steps'], 0)
            info = validate_episode(root)
            self.assertTrue(info['physics_replay'])
            self.assertTrue(info['full_qpos_qvel_available'])
            ep = EpisodeReplayData(root)
            self.assertIsNotNone(ep.trace)
            self.assertEqual(ep.trace.count, summary['control_steps'] + 1)
            env = ReplayFakeEnv()
            env.reset()
            session = ReplaySession(ep, env, mode='state', tolerance_m=1e-4)
            self.assertTrue(session.fidelity_good)
            session.goto(ep.total)
            session.goto(1)
            session.goto(0)
            self.assertLess(session.max_position_error, 1e-6)
            self.assertLess(session.max_object_error, 1e-6)
            self.assertEqual(session.step, 0)

    def test_headless_state_replay_command_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'episode'
            summary = create_recording(root)
            output = Path(directory) / 'replayed'
            digest_before = hashlib.sha256((root/'physics_states.npz').read_bytes()).hexdigest()
            report = replay(root, gui=False, mode='state', output=output,
                            rate=10, interactive=False,
                            env_factory=lambda **_: ReplayFakeEnv())
            self.assertEqual(report['status'], 'complete')
            self.assertTrue(report['trajectory_within_tolerance'])
            self.assertEqual(report['last_step'], summary['control_steps'])
            self.assertTrue((output / 'replay_summary.json').is_file())
            self.assertEqual(len((output/'trajectory_comparison.csv').read_text().splitlines()),
                             summary['control_steps'] + 2)
            self.assertEqual(report['max_eef_position_error_m'], 0.0)
            self.assertEqual(hashlib.sha256((root/'physics_states.npz').read_bytes()).hexdigest(),
                             digest_before, 'Replay must not alter original Episode')

    def test_action_re_simulation_runs_real_environment_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'episode'
            summary = create_recording(root)
            ep = EpisodeReplayData(root)
            self.assertEqual(ep.controller_reset_counts.shape, (summary['control_steps'],))
            self.assertGreater(int(ep.controller_reset_counts.sum()), 0)
            report = replay(root, gui=False, mode='actions',
                            output=Path(directory)/'actions_replay', rate=10,
                            interactive=False, env_factory=lambda **_: ReplayFakeEnv())
            self.assertEqual(report['status'], 'complete')
            self.assertTrue(report['reset_events_available'])
            self.assertTrue(report['trajectory_within_tolerance'])
            self.assertLess(report['max_eef_position_error_m'], 1e-6)

    def test_legacy_episode_has_explicit_action_fallback_not_exact_states(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'legacy'
            create_recording(root, physics=False, commands=[{'action':'hold','steps':6}])
            # Emulate a real v1.3 archive: these new fields did not exist.
            summary_file = root / 'episode_summary.json'
            meta_file = root / 'capture_manifest.json'
            summary_data = json.loads(summary_file.read_text(encoding='utf-8'))
            summary_data['config']['recording'].pop('save_physics_states', None)
            summary_file.write_text(json.dumps(summary_data), encoding='utf-8')
            with np.load(root/'episode_numeric.npz', allow_pickle=False) as f:
                old = {k: np.asarray(f[k]).copy() for k in f.files
                       if k != 'controller_reset_before_action'}
            with (root/'episode_numeric.npz').open('wb') as f:
                np.savez_compressed(f, **old)
            manifest_data = json.loads(meta_file.read_text(encoding='utf-8'))
            manifest_data['episode_numeric']['sha256'] = hashlib.sha256(
                (root/'episode_numeric.npz').read_bytes()).hexdigest()
            meta_file.write_text(json.dumps(manifest_data), encoding='utf-8')
            ep = EpisodeReplayData(root)
            self.assertIsNone(ep.trace)
            self.assertIsNone(ep.controller_reset_counts)
            env = ReplayFakeEnv()
            env.reset()
            with self.assertRaisesRegex(ReplayError, 'no saved physics states'):
                ReplaySession(ep, env, mode='state')
            report = replay(root, gui=False, mode='actions', rate=10,
                            output=Path(directory)/'old_actions', interactive=False,
                            env_factory=lambda **_: ReplayFakeEnv())
            self.assertEqual(report['status'], 'complete')
            self.assertFalse(report['physics_state_available'])
            self.assertFalse(report['reset_events_available'])

    def test_corrupt_physics_trace_or_different_scene_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'episode'
            create_recording(root, commands=[{'action':'hold','steps':2}])
            ep = EpisodeReplayData(root)
            class ChangedSim(FullFakeSim):
                class FakeModel(FullFakeSim.FakeModel):
                    def get_xml(self):
                        return '<mujoco model="different"/>'
            env = ReplayFakeEnv()
            env.reset()
            env.sim = ChangedSim(env)
            with self.assertRaisesRegex(RuntimeError, 'model changed'):
                ReplaySession(ep, env, mode='state')
            physics = root / 'physics_states.npz'
            physics.write_bytes(physics.read_bytes() + b'broken')
            with self.assertRaisesRegex(RuntimeError, 'checksum'):
                EpisodeReplayData(root)

    def test_tcb710_action_replay_controller_version_guard(self):
        # Python controller source changes do not affect MJCF fingerprint.
        # A v1.6 recorded Action must not silently replay under v1.6.1 PD.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'episode'
            create_recording(root, commands=[{'action':'hold','steps':2}])
            ep = EpisodeReplayData(root)
            env = ReplayFakeEnv()
            env.reset()
            env.controller_law_version = 'new_controller_version'
            with self.assertRaisesRegex(ReplayError, 'controller mismatch'):
                ReplaySession(ep, env, mode='actions')
            # Same model + state restore remains legal: state is not re-simulated.
            self.assertTrue(ReplaySession(ep, env, mode='state').fidelity_good)

    def test_replay_stdin_parser(self):
        self.assertEqual(_parse_control('seek 123'), ('seek', 123))
        self.assertEqual(_parse_control('speed 2'), ('speed', 2.0))
        self.assertEqual(_parse_control('pause'), ('pause', None))
        for line in ('seek NOT_NUMBER', 'speed nan', 'speed 30', 'unknown', 'resume now'):
            with self.assertRaises(ReplayError):
                _parse_control(line)


def test_v3_replay_verifies_internal_reset_events_and_preserves_saved_physics(tmp_path):
    import h5py
    import pytest
    from autoarm.tcb710_env import TCB710Env
    cfg = copy.deepcopy(DEFAULT)
    cfg['simulation'].update(camera_width=640, camera_height=480, playback_rate=0)
    cfg['recording']['save_depth'] = False
    cfg['task'].update(type='command_sequence', commands=[{'action':'hold','steps':2}])
    path = tmp_path/'v3.hdf5'
    camera = lambda *_: np.zeros((480,640,3),np.uint8)
    with patch.object(TCB710Env,'_camera',camera):
        assert run(cfg,path)['success']
        env = TCB710Env()
        try:
            ep = EpisodeReplayData(path)
            state = ReplaySession(ep,env,mode='state')
            for frame in (2,0,1):
                state.goto(frame)
                np.testing.assert_array_equal(env.data.qpos,ep.trace.data['qpos'][frame])
                np.testing.assert_array_equal(env.data.qvel,ep.trace.data['qvel'][frame])
            session = ReplaySession(ep,env,mode='actions')
            assert session.controller_events_available
            ep.data['controller_reset_during_action'][0] = 1
            with pytest.raises(ReplayError,match='events during Action'):
                session.next()
            # The diagnostic observer is removed even when verification fails.
            assert env.robots[0].controller.reset_goal.__name__ == 'reset_goal'
        finally:
            env.close()
    with h5py.File(path) as f:
        assert f.attrs['complete']


if __name__ == '__main__':
    unittest.main()
