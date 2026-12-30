"""HEVC, native RGB, strict time-alignment tests using fake physics only."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from autoarm.config import DEFAULT, validate
from autoarm.capture import probe_hevc_tools
from autoarm.executor import AutoExecutor
from autoarm.recorder import EpisodeRecorder
from autoarm.runner import run
from test_standalone import FakeEnv
from scripts.validate_episode import validate as validate_episode
from scripts.export_keyframes_npz import export as export_transitions


class FakeEnvNative(FakeEnv):
    def _obs(self):
        obj = super()._obs()
        value = int(self.step_n % 251)
        obj['agentview_image'] = np.full((480, 640, 3), (value, 50, 100), dtype=np.uint8)
        obj['robot0_eye_in_hand_image'] = np.full((480, 640, 3), (90, value, 200), dtype=np.uint8)
        return obj


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            probe_hevc_tools()
        except Exception as exc:
            raise unittest.SkipTest('FFmpeg/libx265 not installed: %s' % exc)

    def test_native_640_episode_hevc_windows_and_motion(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg['simulation'].update({'gui':False, 'video':True, 'camera_width':640,
                                  'camera_height':480, 'terminal_hold_frames':10,
                                  'max_wall_seconds':300})
        cfg['recording'].update({'mode':'skillwm', 'include_full_video':False,
                                 'key_skills':['CMD_001_HOLD'], 'h265_preset':'ultrafast'})
        cfg['task'].update({'type':'command_sequence', 'commands':[{'action':'hold', 'steps':40}]})
        validate(cfg)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/'recording'
            with patch('autoarm.runner.make_env', return_value=FakeEnvNative()):
                summary = run(cfg, str(out))
            self.assertTrue(summary['success'])
            self.assertEqual(summary['control_steps'], 40)
            self.assertEqual(summary['recorded_frame_count_per_stream'], 41)
            self.assertEqual(summary['video']['external']['width'], 640)
            self.assertEqual(summary['video']['external']['height'], 480)
            self.assertEqual(set(summary['video']), {'external','wrist'})
            self.assertTrue(all(x['verified'] for x in summary['video'].values()))
            checked = validate_episode(out)
            self.assertEqual(checked['frames_per_camera'], 41)
            self.assertEqual(checked['incomplete_windows'], 1)
            self.assertEqual(checked['unique_lossless_steps'], 9)
            windows=[json.loads(x) for x in (out/'keyframes'/'windows.jsonl').read_text().splitlines()]
            self.assertEqual(windows[0]['actual_steps'], [0])
            self.assertFalse(windows[0]['complete'])
            self.assertEqual(windows[1]['actual_steps'], [5,10,15,20,25,30,35,40])
            with np.load(out/'episode_numeric.npz') as n:
                self.assertEqual(n['eef_pose_xyz_xyzw'].shape, (41,7))
                self.assertEqual(n['action'].shape, (40,7))
                self.assertTrue(np.array_equal(n['observation_control_step'], np.arange(41)))
                self.assertTrue(np.allclose(n['action_start_sim_time_s'], n['observation_sim_time_s'][:-1]))
                self.assertTrue(np.allclose(n['action_end_sim_time_s'], n['observation_sim_time_s'][1:]))
            png=(out/'keyframes'/'external'/'step_0000040.png')
            self.assertEqual(cv2.imread(str(png)).shape,(480,640,3))
            self.assertEqual(export_transitions(out,Path(d)/'derived'), []) # Incomplete before

    def test_complete_before_after_and_exact_pixels(self):
        cfg=copy.deepcopy(DEFAULT)['recording']
        cfg.update({'mode':'skillwm','key_skills':['GRASP'], 'include_full_video':True,
                    'h265_preset':'ultrafast'})
        env=FakeEnv()
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'run'
            recorder=EpisodeRecorder(out, recording=cfg, camera_width=32,camera_height=32)
            ex=AutoExecutor(env, recorder=recorder)
            ex.reset(); ex.begin()
            act=np.zeros(7,dtype=np.float32)
            for _ in range(35): ex._step(act)
            recorder.capture_boundary('GRASP','before',ex.steps,float(env.sim.data.time))
            recorder.set_skill('GRASP')
            for _ in range(35): ex._step(act)
            recorder.capture_boundary('GRASP','after',ex.steps,float(env.sim.data.time))
            result={'success':True,'skill_results':[
                {'name':'GRASP','start_step':35,'end_step':70,'success':True}]}
            rec_video=recorder.finish(result=result)
            self.assertTrue(all(x['verified'] for x in rec_video.values()))
            windows=[json.loads(x) for x in (out/'keyframes'/'windows.jsonl').read_text().splitlines()]
            self.assertTrue(windows[0]['complete'] and windows[1]['complete'])
            self.assertEqual(windows[0]['actual_steps'],[0,5,10,15,20,25,30,35])
            self.assertEqual(windows[1]['actual_steps'],[35,40,45,50,55,60,65,70])
            self.assertEqual(len(list((out/'keyframes'/'external').glob('*.png'))), 15)
            # Source RGB pixel = FakeEnv.step_n; PNG must preserve it exactly.
            frame=cv2.cvtColor(cv2.imread(str(out/'keyframes'/'external'/'step_0000065.png')),
                                  cv2.COLOR_BGR2RGB)
            self.assertTrue(np.all(frame == 65))
            # Exporter supports 640x480 official captures, so it is deliberately
            # not run here on a tiny synthetic fixture.

    def test_native_lossless_windows_export_transition(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg['simulation'].update({'gui':False, 'video':True, 'camera_width':640,
                                  'camera_height':480, 'terminal_hold_frames':0,
                                  'max_wall_seconds':300})
        cfg['recording'].update({'mode':'skillwm', 'include_full_video':False,
                                 'key_skills':['CMD_002_HOLD'], 'h265_preset':'ultrafast'})
        cfg['task'].update({'type':'command_sequence', 'commands':[
            {'action':'hold', 'steps':40}, {'action':'hold','steps':40}]})
        validate(cfg)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)/'recording'
            with patch('autoarm.runner.make_env', return_value=FakeEnvNative()):
                summary = run(cfg, str(out))
            self.assertTrue(summary['success'])
            checked = validate_episode(out, strict_windows=True)
            self.assertEqual(checked['incomplete_windows'],0)
            artifacts = export_transitions(out,Path(d)/'derived')
            self.assertEqual(len(artifacts),1)
            with np.load(artifacts[0], allow_pickle=False) as data:
                self.assertEqual(data['before_external'].shape, (8,480,640,3))
                self.assertEqual(data['before_wrist'].shape, (8,480,640,3))
                self.assertEqual(data['after_external'].shape, (8,480,640,3))
                self.assertEqual(data['motion_xyz_xyzw'].shape, (41,7))
                self.assertEqual(data['action'].shape, (40,7))
                self.assertEqual(data['before_steps'].tolist(), [5,10,15,20,25,30,35,40])
                self.assertEqual(data['after_steps'].tolist(), [45,50,55,60,65,70,75,80])
                # Verifies the exported RGB contains exact original values.
                self.assertTrue(np.all(data['before_external'][0,:,:,:] == [5,50,100]))
                self.assertEqual(int(data['success']),1)

    def test_fail_closed_camera_resolution(self):
        c=copy.deepcopy(DEFAULT)
        c['recording']['mode']='skillwm'
        with self.assertRaisesRegex(ValueError,'640x480'):
            validate(c)
        c['simulation'].update({'camera_width':640,'camera_height':480})
        self.assertEqual(validate(c)['recording']['mode'],'skillwm')
        c['simulation']['video']=False
        with self.assertRaisesRegex(ValueError,'video'):
            validate(c)

    def test_episode_only_all_frames_actions_and_uniform_lossless_rgb(self):
        """One task, NOT split by command/Skill: step 0, 5, 10 and final 13."""
        cfg = copy.deepcopy(DEFAULT)
        cfg['simulation'].update({'gui':False, 'video':True, 'camera_width':640,
                                  'camera_height':480, 'terminal_hold_frames':0,
                                  'max_wall_seconds':300})
        cfg['recording'].update({'mode':'episode', 'include_full_video':False,
                                 'save_skill_metadata':False, 'lossless_stride_steps':5,
                                 'lossless_include_last':True, 'h265_preset':'ultrafast'})
        cfg['task'].update({'type':'command_sequence', 'commands':[
            {'action':'hold', 'steps':7}, {'action':'hold','steps':6}]})
        validate(cfg)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'episode'
            with patch('autoarm.runner.make_env', return_value=FakeEnvNative()):
                summary=run(cfg,str(out))
            self.assertTrue(summary['success'])
            self.assertEqual(summary['control_steps'],13)
            self.assertEqual(summary['recorded_frame_count_per_stream'],14)
            checked=validate_episode(out)
            self.assertTrue(checked['episode_level_only'])
            self.assertEqual(checked['frames_per_camera'],14)
            self.assertEqual(checked['lossless_steps_per_camera'],4)
            self.assertEqual(checked['action_count'],13)
            self.assertEqual(checked['motion_count'],14)
            self.assertFalse(checked['skill_metadata'])
            self.assertFalse((out/'keyframes').exists())
            self.assertFalse((out/'skill_timeline.csv').exists())
            index=[json.loads(x) for x in (out/'lossless_rgb'/'frames.jsonl').read_text().splitlines()]
            self.assertEqual([r['control_step'] for r in index],[0,5,10,13])
            self.assertEqual(len(list((out/'lossless_rgb'/'external').glob('*.png'))),4)
            self.assertEqual(len(list((out/'lossless_rgb'/'wrist').glob('*.png'))),4)
            with np.load(out/'episode_numeric.npz', allow_pickle=False) as n:
                self.assertEqual(n['eef_pose_xyz_xyzw'].shape,(14,7))
                self.assertEqual(n['action'].shape,(13,7))
                self.assertNotIn('observation_skill',n.files)
                self.assertNotIn('action_skill',n.files)
                self.assertTrue(np.allclose(n['action_start_sim_time_s'],n['observation_sim_time_s'][:-1]))
                self.assertTrue(np.allclose(n['action_end_sim_time_s'],n['observation_sim_time_s'][1:]))
                self.assertTrue(np.allclose([r['sim_time_s'] for r in index],
                                            n['observation_sim_time_s'][[0,5,10,13]]))
            rgb=cv2.cvtColor(cv2.imread(str(out/'lossless_rgb'/'external'/'step_0000013.png')),
                              cv2.COLOR_BGR2RGB)
            self.assertTrue(np.all(rgb == [13,50,100]))

    def test_episode_only_optional_skill_metadata_and_sampling_config(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg['simulation'].update({'gui':False, 'video':True, 'camera_width':640,
                                  'camera_height':480, 'terminal_hold_frames':0})
        cfg['recording'].update({'mode':'episode', 'include_full_video':False,
                                 'save_skill_metadata':True, 'lossless_stride_steps':4,
                                 'lossless_include_last':False, 'h265_preset':'ultrafast'})
        cfg['task'].update({'type':'command_sequence', 'commands':[
            {'action':'hold','steps':10}]})
        validate(cfg)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'episode'
            with patch('autoarm.runner.make_env', return_value=FakeEnvNative()):
                run(cfg,str(out))
            checked=validate_episode(out)
            self.assertEqual(checked['lossless_steps_per_camera'],3)
            self.assertTrue(checked['skill_metadata'])
            self.assertTrue((out/'skill_timeline.csv').is_file())
            with np.load(out/'episode_numeric.npz', allow_pickle=False) as n:
                self.assertEqual(n['observation_skill'].shape,(11,))
                self.assertEqual(n['action_skill'].shape,(10,))
            idx=[json.loads(x)['control_step'] for x in (out/'lossless_rgb'/'frames.jsonl').read_text().splitlines()]
            self.assertEqual(idx,[0,4,8])

    def test_episode_mode_rejects_invalid_uniform_stride(self):
        c=copy.deepcopy(DEFAULT)
        c['recording']['mode']='episode'
        c['simulation'].update({'camera_width':640, 'camera_height':480})
        c['recording']['lossless_stride_steps']=0
        with self.assertRaisesRegex(ValueError,'lossless_stride_steps'):
            validate(c)
        c['recording']['lossless_stride_steps']=5
        self.assertEqual(validate(c)['recording']['mode'],'episode')


if __name__ == '__main__':
    unittest.main()
