"""Offline fake-physics tests only. They are not real MuJoCo acceptance tests."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from autoarm.commands import (
    execute_command, parse_live_line, read_commands_file, validate_command,
    validate_commands, live_command_generator,
)
from autoarm.config import DEFAULT, apply_args, load, validate
from autoarm.executor import AutoExecutor
from autoarm.runner import run

from test_standalone import FakeEnv

ROOT = Path(__file__).resolve().parents[1]


class FreeValidationTests(unittest.TestCase):
    def test_free_task_file_valid(self):
        cfg = load(ROOT / "configs" / "free_task.json")
        self.assertEqual(cfg["task"]["type"], "command_sequence")
        self.assertEqual(len(cfg["task"]["commands"]), 6)

    def test_command_file(self):
        cmds = read_commands_file(ROOT / "configs" / "free_commands.json")
        self.assertEqual(len(cmds), 6)

    def test_invalid_commands_fail_closed(self):
        examples = [
            {"action": "move_xyz", "xyz": [0, 0, 99]},
            {"action": "move_xyz", "xyz": [0, 0, float("nan")]},
            {"action": "move_delta", "delta_xyz": [0.3, 0, 0]},
            {"action": "move_xyz", "xyz": [0, 0, 1], "speed": -1},
            {"action": "move_xyz", "xyz": [0, 0, 1], "unknown": True},
            {"action": "hold", "steps": 0},
            {"action": "gripper", "state": "both"},
            {"action": "skill", "name": "INVALID"},
            {"action": "check", "condition": "joint_force"},
            {"action": "move_delta", "delta_xyz": [0, 0, 0], "on_failure": "ignore"},
            {"action": "path", "points": []},
        ]
        for item in examples:
            with self.subTest(item=item):
                with self.assertRaises(ValueError):
                    validate_command(item)

    def test_command_count_capped(self):
        with self.assertRaises(ValueError):
            validate_commands([{"action":"hold","steps":1}] * 129)

    def test_free_commands_need_no_fixed_skill_sequence(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg["task"].update({"type": "command_sequence", "skills": [],
                            "commands": [{"action":"move_delta", "delta_xyz":[0.02,0.0,0.0]}]})
        self.assertEqual(validate(cfg)["task"]["skills"], [])
        cmd = validate_command({"action":"skill", "name":"GRASP", "speed":0.5})
        self.assertEqual(cmd["speed"], 0.5)

    def test_no_mutating_original_command(self):
        raw = {"action":"move_xyz", "xyz":[0.0,-0.2,1.0]}
        out = validate_command(raw)
        self.assertEqual(raw, {"action":"move_xyz", "xyz":[0.0,-0.2,1.0]})
        self.assertEqual(out["on_failure"], "abort")

    def test_live_parser(self):
        kind, cmd = parse_live_line("move 0,-0.2,1.05 0.6")
        self.assertEqual((kind, cmd["action"], cmd["speed"]), ("command", "move_xyz", 0.6))
        kind, cmd = parse_live_line("delta 0.02,0,0")
        self.assertEqual(cmd["action"], "move_delta")
        self.assertEqual(parse_live_line("speed 0.5"), ("speed", 0.5))
        self.assertEqual(parse_live_line("exit"), ("quit", None))
        self.assertEqual(parse_live_line("halt"), ("halt", None))
        self.assertEqual(parse_live_line("status"), ("status", None))
        self.assertEqual(parse_live_line("open 18")[1]["steps"], 18)
        self.assertEqual(len(parse_live_line("path 0,-0.2,1.0;0.1,-0.2,1.1")[1]["points"]), 2)
        for invalid in ("move 0,0", "delta 3,0,0", "speed -1", "open 0", "os.system hi"):
            with self.subTest(invalid=invalid):
                with self.assertRaises((ValueError, TypeError)):
                    parse_live_line(invalid)


class FreeFakeMotionTests(unittest.TestCase):
    def test_command_speed_and_tolerance_restored(self):
        ex = AutoExecutor(FakeEnv(), render=False, speed_scale=0.7)
        ex.reset()
        old_speed, old_tol = ex.speed_scale, ex.pos_tol
        ok, err = execute_command(ex, {"action":"move_xyz", "xyz":[0.04,-0.28,1.08],
                                       "speed":0.3, "tolerance_m":0.02})
        self.assertTrue(ok, err)
        self.assertAlmostEqual(ex.speed_scale, old_speed)
        self.assertAlmostEqual(ex.pos_tol, old_tol)

    def test_out_of_bounds_relative_goal_rejected_without_runtime_crash(self):
        from autoarm.commands import CommandRejected
        ex = AutoExecutor(FakeEnv(), render=False)
        ex.reset()
        # A valid input delta would push EEF XYZ outside bounded workspace.
        ex.obs["robot0_eef_pos"] = __import__("numpy").array([0.89,0.0,1.0])
        with self.assertRaises(CommandRejected):
            execute_command(ex, {"action":"move_delta", "delta_xyz":[0.05,0,0]})

    def test_live_command_physics(self):
        ex = AutoExecutor(FakeEnv(), render=False, speed_scale=0.5)
        ex.reset()
        ok, err = execute_command(ex, {"action":"move_delta","delta_xyz":[0.03,0.02,0.05]})
        self.assertTrue(ok, err)
        self.assertTrue(execute_command(ex, {"action":"gripper","state":"open","steps":4})[0])
        self.assertTrue(ex.execute.__self__ is ex)
        self.assertTrue(execute_command(ex, {"action":"hold","steps":3})[0])
        self.assertTrue(execute_command(ex, {"action":"path","points":[[0.04,-0.25,1.09]]})[0])
        self.assertFalse(execute_command(ex, {"action":"check","condition":"can_grasped"})[0])
        self.assertGreater(ex.steps, 0)

    def test_sequence_run_and_record_fake_only(self):
        cfg = load(ROOT / "configs" / "free_task.json")
        cfg['recording']['mode'] = 'legacy'
        cfg["simulation"].update({"gui": False, "camera_size":128, "max_wall_seconds":30})
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "free_seq"
            with patch("autoarm.runner.make_env", return_value=FakeEnv()):
                summary = run(cfg, str(target))
            self.assertTrue(summary["task_success"])
            self.assertEqual(summary["command_count_executed"], 6)
            self.assertGreater(summary["control_steps"], 20)
            self.assertTrue((target / "episode_full.mp4").is_file())
            self.assertTrue((target / "episode_summary.json").is_file())
            self.assertEqual(summary["recorded_frame_count_per_stream"],
                             summary["video"]["external"]["frames_decoded"])

    def test_continue_after_failed_check_preserves_failure(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg['recording']['mode'] = 'legacy'
        cfg["task"]["type"] = "command_sequence"
        cfg["task"]["commands"] = [
            {"action":"check","condition":"can_grasped","on_failure":"continue"},
            {"action":"hold","steps":3},
        ]
        cfg["simulation"]["video"] = False
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "failed"
            with patch("autoarm.runner.make_env", return_value=FakeEnv()):
                summary = run(cfg, str(target))
            self.assertEqual(summary["status"], "command_failures")
            self.assertFalse(summary["task_success"])
            self.assertEqual(len(summary["skill_results"]), 2)
            self.assertFalse(summary["skill_results"][0]["success"])

    def test_operator_halt_interrupts_control_step(self):
        import threading
        from autoarm.executor import CommandCancelled
        ex = AutoExecutor(FakeEnv(), render=False)
        ex.reset()
        ex.begin()
        ex.cancel_event = threading.Event()
        ex.cancel_event.set()
        with self.assertRaises(CommandCancelled):
            execute_command(ex, {"action":"move_xyz", "xyz":[0.05,-0.24,1.11]})
        self.assertEqual(ex.steps, 0)
        ex.cancel_event.clear()
        self.assertTrue(execute_command(ex, {"action":"hold", "steps":1})[0])
        self.assertEqual(ex.steps, 1)

    def test_interactive_stream_fake_only(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg['recording']['mode'] = 'legacy'
        cfg["task"]["type"] = "live_control"
        cfg["simulation"]["video"] = False
        cfg["simulation"]["gui"] = False
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "session"
            script = io.StringIO("status\nmove 0.03,-0.28,1.07 0.4\nopen 3\nhold 4\nquit\n")
            with patch("sys.stdin", script), patch("autoarm.runner.make_env", return_value=FakeEnv()):
                summary = run(cfg, str(output))
            self.assertTrue(summary["success"])
            self.assertEqual(summary["command_count_executed"], 3)
            self.assertEqual(summary["status"], "success")


if __name__ == "__main__":
    unittest.main()
