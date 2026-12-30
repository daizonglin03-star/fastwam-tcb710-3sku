"""Regression tests for MuJoCo 3.16 inertia API and zero-step abort."""
from __future__ import annotations
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

import numpy as np

from autoarm.tcb710_env import full_joint_mass_matrix
from autoarm.config import DEFAULT
from autoarm.runner import run
from test_capture import FakeEnvNative


class InertiaCompatibilityTests(unittest.TestCase):
    def test_mujoco_316_uses_data_object(self):
        model=SimpleNamespace(nv=3)
        data=SimpleNamespace(M=np.array([1., 2., 3.]))
        expected=np.diag([1.,2.,3.])
        class NewMujoco:
            def mj_fullM(self, m, d, dest):
                assert m is model and d is data
                dest[:]=expected
        dense=np.zeros((3,3))
        self.assertIs(full_joint_mass_matrix(NewMujoco(),model,data,dense),dense)
        np.testing.assert_array_equal(dense,expected)

    def test_mujoco_315_still_supported(self):
        model=SimpleNamespace(nv=2)
        data=SimpleNamespace(qM=np.array([3.,5.]))
        expected=np.diag([3.,5.])
        class OldMujoco:
            def mj_fullM(self, m, dest, compact):
                assert m is model and compact is data.qM
                dest[:]=expected
        dense=np.zeros((2,2))
        np.testing.assert_array_equal(full_joint_mass_matrix(OldMujoco(),model,data,dense),expected)

    def test_corrupt_mass_rejected(self):
        model=SimpleNamespace(nv=1)
        class NewMujoco:
            def mj_fullM(self, m, data, dest):
                dest[:]=np.nan
        with self.assertRaisesRegex(RuntimeError,'nonfinite'):
            full_joint_mass_matrix(NewMujoco(),model,SimpleNamespace(M=np.array([1.])),np.zeros((1,1)))
        with self.assertRaisesRegex(ValueError,'nv x nv'):
            full_joint_mass_matrix(NewMujoco(),model,SimpleNamespace(),np.zeros((2,2)))

    def test_controller_crash_at_step_zero_keeps_error_and_empty_actions(self):
        class FirstActionBroken(FakeEnvNative):
            def step(self, action):
                raise RuntimeError('synthetic first action failure')
        cfg=copy.deepcopy(DEFAULT)
        cfg['simulation'].update({'gui':False,'video':True,'camera_width':640,'camera_height':480,
                                  'terminal_hold_frames':0,'max_wall_seconds':300})
        cfg['recording'].update({'mode':'episode','include_full_video':False,
                                 'save_physics_states':False,'save_skill_metadata':False,
                                 'h265_preset':'ultrafast'})
        cfg['task'].update({'type':'command_sequence','commands':[{'action':'hold','steps':3}]})
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fail0'
            with patch('autoarm.runner.make_env',return_value=FirstActionBroken()):
                result=run(cfg,str(path))
            self.assertEqual(result['status'],'exception')
            self.assertIn('synthetic first action failure',result['failure_reason'])
            self.assertNotIn('recording_exception',result)
            with np.load(path/'episode_numeric.npz',allow_pickle=False) as d:
                self.assertEqual(d['action'].shape,(0,0))
                self.assertEqual(d['eef_pose_xyz_xyzw'].shape,(1,7))
                self.assertEqual(d['observation_control_step'].tolist(),[0])
            self.assertTrue((path/'capture_manifest.json').is_file())
            self.assertTrue((path/'episode_external.mp4').is_file())

if __name__=='__main__': unittest.main()
