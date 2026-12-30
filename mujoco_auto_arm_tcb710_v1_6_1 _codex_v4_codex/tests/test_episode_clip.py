"""Extraction never depends on Skill labels or fabricates RGB frames."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from autoarm.config import DEFAULT
from autoarm.runner import run
from scripts.extract_episode_clip import extract
from test_capture import FakeEnvNative


class EpisodeClipTests(unittest.TestCase):
    def test_derive_one_clip_using_uniform_episode_pngs(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg['simulation'].update({'gui':False,'video':True,'camera_width':640,
                                  'camera_height':480,'terminal_hold_frames':0})
        cfg['recording'].update({'mode':'episode','include_full_video':False,
                                 'save_skill_metadata':False,'lossless_stride_steps':5,
                                 'h265_preset':'ultrafast'})
        cfg['task'].update({'type':'command_sequence','commands':[{'action':'hold','steps':40}]})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch('autoarm.runner.make_env',return_value=FakeEnvNative()):
                run(cfg,str(root/'episode'))
            clip = extract(root/'episode',end_step=40,clip_len=8,stride_steps=5)
            self.assertEqual(clip['external_rgb'].shape,(8,480,640,3))
            self.assertEqual(clip['control_steps'].tolist(),[5,10,15,20,25,30,35,40])
            self.assertTrue(np.all(clip['external_rgb'][0] == [5,50,100]))
            with self.assertRaisesRegex(ValueError,'Missing lossless RGB'):
                extract(root/'episode',end_step=39,clip_len=8,stride_steps=5)


if __name__ == '__main__':
    unittest.main()
