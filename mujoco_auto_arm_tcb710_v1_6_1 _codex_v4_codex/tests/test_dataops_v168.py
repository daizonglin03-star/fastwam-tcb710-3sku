"""No-MuJoCo regression tests for dataset collection & replay metadata utilities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import unittest

from scripts.collect_batch import classify, prepare_plan, main as collect_main
from scripts.build_temporal_index import episode_split, windows_for_episode, write_index
from scripts.replay_batch import build_replay_cmd
from scripts.audit_dataset import audit


class BatchPlanningTests(unittest.TestCase):
    def args(self, **updates):
        a = dict(episodes=3, start_episode_id=100, seed=20261023,
                 source_jitter_mm=0.0, target_jitter_mm=0.0,
                 source_center=(.17,-.27), target_center=(.17,.27),
                 contact_profile='elliptic5_noslip2')
        a.update(updates)
        return argparse.Namespace(**a)

    def test_forward_proven_contact_profile(self):
        plan = prepare_plan(self.args(), Path('fast.json'), Path('/tmp/batch'))
        self.assertEqual(len(plan), 3)
        for row in plan:
            self.assertIn('--contact-profile', row['command'])
            self.assertEqual(row['command'][row['command'].index('--contact-profile')+1],
                             'elliptic5_noslip2')
            self.assertNotIn('--source-xy', row['command'])
        self.assertEqual(len({r['seed'] for r in plan}), 3)

    def test_deterministic_jitter(self):
        args = self.args(source_jitter_mm=10.0, target_jitter_mm=10.0)
        a = prepare_plan(args, Path('fast.json'), Path('/tmp/a'))
        b = prepare_plan(args, Path('fast.json'), Path('/tmp/b'))
        self.assertEqual([(x['source_xy_requested'], x['target_xy_requested']) for x in a],
                         [(x['source_xy_requested'], x['target_xy_requested']) for x in b])
        self.assertGreater(len({tuple(r['source_xy_requested']) for r in a}), 1)
        for row in a:
            self.assertIn('--source-xy', row['command'])
            self.assertIn('--target-xy', row['command'])
            self.assertLessEqual(abs(row['source_xy_requested'][0]-.17), .010001)

    def test_classification_censoring(self):
        self.assertEqual(classify('success', True, 0), 'success')
        self.assertEqual(classify('skill_failed', False, 1), 'observed_failure')
        self.assertEqual(classify('censored_limit', False, 1), 'censored')
        self.assertEqual(classify('exception', False, 1), 'technical_error')

    def test_v3_non_success_cli_exit_does_not_hide_physical_failure_or_censoring(self):
        self.assertEqual(classify('skill_failed', False, 1,
            episode_result='observed_failure', complete=True), 'observed_failure')
        self.assertEqual(classify('censored_limit', False, 1,
            episode_result='truncated', complete=True), 'censored')
        self.assertEqual(classify('command_failed', False, 1,
            episode_result='truncated', complete=True), 'censored')
        self.assertEqual(classify('skill_failed', False, 1,
            episode_result='technical_error', complete=False), 'technical_error')
        self.assertEqual(classify('success', True, -15,
            episode_result='success', complete=True), 'technical_error')

    def test_dry_run_does_not_run_or_create_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'batch'
            code = collect_main(['--config', 'configs/skillwm_capture_fast.json',
                                 '--out', str(path), '--episodes', '2', '--dry-run'])
            self.assertEqual(code, 0)
            self.assertFalse(path.exists())


class TemporalTests(unittest.TestCase):
    def make_episode(self, root, changing=True):
        ep = root / 'ep0100000'
        (ep / 'lossless_rgb').mkdir(parents=True)
        samples = []
        for k in range(10):
            i = k * 5
            samples.append({'control_step': i, 'sim_time_s': i/20,
                            'external_png': 'x.png', 'wrist_png': 'y.png',
                            'external_rgb_sha256': str(i if changing else 0),
                            'wrist_rgb_sha256': str(i if changing else 0)})
        (ep / 'lossless_rgb' / 'frames.jsonl').write_text('\n'.join(json.dumps(x) for x in samples))
        (ep / 'capture_manifest.json').write_text(json.dumps({
            'schema': 'skillwm_full_episode_v2', 'native_image_height': 480,
            'native_image_width': 640,
            'lossless_rgb': {'index_file': 'lossless_rgb/frames.jsonl',
                             'sampled_steps': 10, 'stride_steps': 5}}))
        (ep / 'episode_summary.json').write_text(json.dumps({'status': 'success', 'task_success': True}))
        return ep

    def test_eight_frames_are_true_temporal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = self.make_episode(root)
            clips, counts = windows_for_episode(ep)
            self.assertEqual(len(clips), 3)
            self.assertEqual(clips[0]['control_steps'], [0,5,10,15,20,25,30,35])
            self.assertAlmostEqual(clips[0]['span_seconds'], 1.75)
            self.assertEqual(clips[0]['unique_rgb_frames'], {'external': 8, 'wrist': 8})
            self.assertEqual(counts['kept'], 3)
            dest = root / 'out.jsonl'
            info = write_index(root, dest)
            self.assertEqual(info["windows_kept"], 3)
            self.assertTrue(dest.is_file())

    def test_static_sequence_is_not_mistaken_for_temporal(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = self.make_episode(Path(tmp), changing=False)
            clips, counts = windows_for_episode(ep)
            self.assertEqual(len(clips), 0)
            self.assertEqual(counts['static_skipped'], 3)

    def test_missing_planned_episode_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch = root / 'batch'
            batch.mkdir()
            target = batch / 'ep0100000'
            (batch / 'batch_plan.json').write_text(json.dumps({
                'episodes': [{'episode': str(target)}]}))
            result = audit(batch, root / 'audit', quick=True)
            self.assertEqual(result['episode_count'], 1)
            self.assertEqual(result['validated_count'], 0)
            self.assertEqual(result['episodes'][0]['status'], 'missing_episode')

    def test_episode_group_split_is_stable(self):
        name = Path('ep0100000')
        self.assertIn(episode_split(name), ('train', 'calibration', 'test'))
        self.assertEqual(episode_split(name), episode_split(name))


class ReplayTests(unittest.TestCase):
    def test_full_replay_command(self):
        cmd = build_replay_cmd(Path('/tmp/ep001'), 'actions', Path('/tmp/report'), 2.0)
        self.assertIn('--headless', cmd)
        self.assertEqual(cmd[cmd.index('--mode') + 1], 'actions')
        self.assertIn('--output', cmd)


if __name__ == '__main__':
    unittest.main()
