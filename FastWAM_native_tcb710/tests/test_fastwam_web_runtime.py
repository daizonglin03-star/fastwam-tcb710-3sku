"""CPU checks for model lifetime and cancellation, without loading FastWAM."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import fastwam_inference_web as web
import fastwam_web_runtime as runtime


class ModelLifetimeTests(unittest.TestCase):
    def test_reuse_switch_and_normalization_invalidation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'prepared').mkdir()
            stats = root / 'prepared/dataset_stats.json'
            stats.write_text('{}')
            a = dict(checkpoint='a.pt', sha256='a' * 64, prepared='prepared')
            b = dict(a, checkpoint='b.pt', sha256='b' * 64)
            session = runtime.ModelSession()
            with patch.object(runtime, 'load_model', side_effect=lambda *_: (object(), {}, {})) as load:
                first, _, audit = session.acquire(a, root)
                self.assertFalse(audit['model_reused'])
                second, _, audit = session.acquire(a, root)
                self.assertIs(first, second)
                self.assertTrue(audit['model_reused'])
                self.assertEqual(load.call_count, 1)
                third, _, audit = session.acquire(b, root)
                self.assertIsNot(first, third)
                self.assertEqual(audit['load_generation'], 2)
                stats.write_text('{"changed": true}')
                session.acquire(b, root)
                self.assertEqual(load.call_count, 3)
                session.release()
                self.assertIsNone(session.model)


class ApplicationLifetimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        with patch.object(web, 'registry', return_value=dict(runtime_dir=str(self.root))):
            self.app = web.Application(self.root / 'catalog.json')
        self.job = self.root / 'sessions/test_job'
        self.job.mkdir()
        web.save(self.root / 'current.json', dict(job=self.job.name))
        self.state = dict(phase='complete', job=self.job.name, completed=[], **web.process_identity(os.getpid()))
        web.save(self.job / 'state.json', self.state)
        self.app.pending_job = self.job.name
        self.app.child = types.SimpleNamespace(pid=os.getpid(), poll=lambda: None, stdin=io.StringIO())

    def test_completed_job_is_idle_even_when_model_process_lives(self):
        self.assertFalse(self.app.state()['busy'])

    def test_running_stop_is_cooperative_and_keeps_worker(self):
        web.save(self.job / 'state.json', dict(self.state, phase='running'))
        with patch.object(web.os, 'killpg') as kill:
            self.app.stop()
            kill.assert_not_called()
        self.assertTrue((self.job / 'STOP').exists())
        self.assertEqual(web.read(self.job / 'state.json')['phase'], 'stopping')
        self.assertTrue(self.app.state()['busy'])

    def test_release_idle_worker_and_reject_release_during_task(self):
        self.app.release()
        self.assertEqual(json.loads(self.app.child.stdin.getvalue()), dict(op='release'))
        web.save(self.job / 'state.json', dict(self.state, phase='running'))
        with self.assertRaises(RuntimeError):
            self.app.release()

    def test_dead_model_identity_is_not_reported_as_loaded(self):
        identity = web.process_identity(os.getpid())
        web.save(self.root / 'model_runtime.json', dict(identity, start_ticks=identity['start_ticks'] + 1,
                                                       loaded=True, phase='ready'))
        self.assertFalse(self.app.model_state()['loaded'])

    def test_partial_action_log_does_not_publish_partial_frame(self):
        (self.job / 'actions.jsonl').write_text('{"frame": 15}\n{"frame": 16')
        self.assertEqual(web.latest_frame(self.job), 15)


if __name__ == '__main__':
    unittest.main()
