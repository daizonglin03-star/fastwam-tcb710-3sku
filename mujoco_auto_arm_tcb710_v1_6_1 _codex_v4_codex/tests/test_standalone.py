"""Offline tests: contracts and fake-MuJoCo stepping, never real robosuite claims."""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from autoarm.config import DEFAULT, apply_args, load, validate, parse_waypoints
from autoarm.pose_utils import pose_matrix, matrix_to_pose, relative_pose, compose_pose
from autoarm.executor import AutoExecutor, configure_world
from autoarm.recorder import EpisodeRecorder

ROOT = Path(__file__).resolve().parents[1]


class FakeController:
    def __init__(self, env):
        self.env = env
        self.user_sensitivity = 0.3
        self.reference_target_pos = env.eef.copy()

    def reset_goal(self):
        self.reference_target_pos = self.env.eef.copy()


class FakeCan:
    name = "Can"
    contact_geoms = ["can_geom"]
    joints = ["Can_joint0"]

    def get_bounding_box_half_size(self):
        return np.array([0.024, 0.024, 0.045], dtype=np.float32)


class FakeData:
    def __init__(self, fake):
        self.fake = fake
        self.time = 0.0
        self.body_xpos = np.array([[0.02, -0.42, 0.86]], dtype=np.float64)
        self.body_xquat = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        self.qpos = np.array([0.02, -0.42, 0.86, 1, 0, 0, 0], dtype=np.float64)

    def get_joint_qpos(self, name):
        return self.qpos.copy()

    def set_joint_qpos(self, name, q):
        self.qpos = np.asarray(q).copy()
        self.body_xpos[0] = self.qpos[:3]


class FakeSim:
    def __init__(self, fake):
        self.data = FakeData(fake)

    def forward(self):
        self.data.body_xpos[0] = self.data.qpos[:3]


class FakeRobot:
    def __init__(self, fake):
        self.controller = FakeController(fake)
        self.gripper = object()


class FakeEnv:
    def __init__(self):
        self.eef = np.array([0.0, -0.3, 1.05], dtype=np.float64)
        self.sim = FakeSim(self)
        self.robots = [FakeRobot(self)]
        self.obj_body_id = {"Can": 0}
        self.objects = [FakeCan()]
        self.object_to_id = {"can": 0}
        self.target_bin_placements = np.array([[0.1975, 0.4025, 0.70]], dtype=np.float64)
        self.bin1_pos = np.array([0.0, -0.40, 0.8])
        self.bin2_pos = np.array([0.1, 0.4025, 0.8])
        self.bin_size = np.array([0.39, 0.49, 0.2])
        self.action_spec = (np.array([-1.0]*6+[-1.0]), np.array([1.0]*6+[1.0]))
        self.step_n = 0
        self.autoarm_target_xy = None

    def _obs(self):
        pixel = int(self.step_n % 255)
        base = np.full((32,32,3), pixel, dtype=np.uint8)
        wrist = np.full((32,32,3), min(pixel+10,255), dtype=np.uint8)
        return {
            "robot0_eef_pos": self.eef.copy(),
            "robot0_eef_quat": np.array([0,0,0,1], dtype=np.float64),
            "agentview_image": base,
            "robot0_eye_in_hand_image": wrist,
        }

    def _get_observations(self, force_update=True):
        return self._obs()

    def reset(self):
        self.step_n = 0
        self.sim.data.time = 0.0
        return self._obs()

    def step(self, action):
        action = np.asarray(action)
        c = self.robots[0].controller
        c.reference_target_pos += action[:3] * c.user_sensitivity
        self.eef += 0.35 * (c.reference_target_pos - self.eef)
        self.step_n += 1
        self.sim.data.time += 0.05
        return self._obs(), 0.0, False, {}

    def render(self):
        pass

    def _check_grasp(self, gripper, object_geoms):
        return False

    def _check_success(self):
        return False

    def close(self):
        pass


class ConfigTests(unittest.TestCase):
    def test_default_and_custom_config(self):
        cfg = load(ROOT / "configs" / "default.json")
        self.assertEqual(cfg["task"]["type"], "pick_place_can")
        self.assertTrue(cfg["simulation"]["gui"])

    def test_unknown_config_rejected(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg["simulation"]["unexpected"] = 1
        self.assertRaises(ValueError, lambda: validate({**cfg, "task":{**cfg["task"], "skills":[]}}))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "bad.json"
            f.write_text('{"simulation":{"unexpected":5}}')
            with self.assertRaisesRegex(ValueError, "Unknown configuration key"):
                load(f)

    def test_nonfinite_rejected(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg["task"]["source_xy_world"] = [0.1, float("nan")]
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_speed_range(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg["motion"]["speed_scale"] = 5
        with self.assertRaisesRegex(ValueError, "speed_scale"):
            validate(cfg)

    def test_two_modes(self):
        for name in ("move_eef.json", "waypoints.json"):
            self.assertIn(load(ROOT / "configs" / name)["task"]["type"],
                          ("move_to_pose", "waypoints"))

    def test_waypoint_parser(self):
        x = parse_waypoints("0.1,0.2,0.3;0.4,0.5,0.6")
        self.assertEqual(len(x), 2)
        with self.assertRaises(ValueError):
            parse_waypoints("0.1,0.2")

    def test_skill_prefix_required(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg["task"]["skills"] = ["RELEASE"]
        with self.assertRaisesRegex(ValueError, "prefix"):
            validate(cfg)


class GeometryTests(unittest.TestCase):
    def test_pose_roundtrip(self):
        pos = np.array([0.2,-0.4,0.9])
        q = np.array([0.2,0.3,-0.1,0.9])
        T = pose_matrix(pos, q)
        v, quat = matrix_to_pose(T)
        self.assertTrue(np.allclose(v, pos, atol=1e-6))
        self.assertTrue(np.allclose(pose_matrix(v, quat), T, atol=1e-6))

    def test_relative_compose(self):
        a = pose_matrix([1,2,3], [0,0,0,1])
        b = pose_matrix([3,4,5], [0,0,0,1])
        self.assertTrue(np.allclose(compose_pose(a, relative_pose(a,b)), b))


class IntegrationFakeTests(unittest.TestCase):
    def test_world_target_offset_without_legacy_project(self):
        env = FakeEnv()
        cfg = copy.deepcopy(DEFAULT)
        cfg["task"]["target_offset_xy"] = [0.015, -0.03]
        d = configure_world(env, cfg)
        self.assertTrue(np.allclose(d["target_xy_world"], [0.2125, 0.3725]))

    def test_set_can_xy(self):
        env = FakeEnv()
        cfg = copy.deepcopy(DEFAULT)
        cfg["task"]["source_xy_world"] = [0.01, -0.43]
        d = configure_world(env, cfg)
        self.assertTrue(np.allclose(env.sim.data.body_xpos[0][:2], [0.01,-0.43]))

    def test_legacy_ik_command_algorithm_on_fake_physics(self):
        env = FakeEnv()
        ex = AutoExecutor(env, render=False, speed_scale=1.0)
        ex.reset()
        reached, err = ex.move_eef([0.06, -0.27, 1.08])
        self.assertTrue(reached)
        self.assertLess(err, 0.012)
        self.assertGreater(ex.steps, 0)

    def test_multiview_mp4_and_timestamps_fake_only(self):
        env = FakeEnv()
        with tempfile.TemporaryDirectory() as tmp:
            recorder = EpisodeRecorder(Path(tmp)/"run1", fps=20, enabled=True, hold_frames=2)
            ex = AutoExecutor(env, recorder=recorder, render=False)
            ex.reset()
            ex.begin()
            reached, err = ex.move_eef([0.04, -0.28, 1.07])
            output = recorder.finish(result={"schema":"offline_fake_test", "success":reached})
            self.assertEqual(set(output), {"external","wrist","full"})
            self.assertTrue(all(x["verified"] for x in output.values()))
            self.assertEqual(output["full"]["frames_recorded"], ex.steps+3)
            with (Path(tmp)/"run1"/"episode_summary.json").open() as f:
                summary = json.load(f)
            self.assertTrue(summary["video"]["full"]["verified"])
            self.assertTrue((Path(tmp)/"run1"/"episode_report.html").exists())

    def test_episode_step_limit(self):
        env = FakeEnv()
        ex = AutoExecutor(env, render=False, max_control_steps=1)
        ex.reset()
        ex.begin()
        from autoarm.executor import EpisodeLimit
        with self.assertRaises(EpisodeLimit):
            ex.move_eef([0.2,-0.2,1.2])

    def test_complete_cli_runner_on_fake_environment_only(self):
        from autoarm.runner import run
        cfg = copy.deepcopy(DEFAULT)
        cfg['recording']['mode'] = 'legacy'
        cfg["task"]["type"] = "move_to_pose"
        cfg["task"]["eef_target_xyz"] = [0.04, -0.28, 1.07]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fake_run"
            with patch("autoarm.runner.make_env", return_value=FakeEnv()):
                summary = run(cfg, str(out))
            self.assertTrue(summary["task_success"])
            self.assertEqual(summary["status"], "success")
            self.assertGreater(summary["control_steps"], 0)
            self.assertTrue((out / "episode_full.mp4").is_file())
            self.assertTrue((out / "skill_timeline.csv").is_file())
            self.assertTrue((out / "frame_timeline.csv").is_file())
            self.assertEqual(summary["video"]["full"]["frames_decoded"],
                             summary["recorded_frame_count_per_stream"])

    def test_no_import_of_custom_project(self):
        roots = [ROOT/"autoarm", ROOT/"main.py", ROOT/"launcher.py", ROOT/"control_panel.py"]
        forbidden = {"skillwm", "skillwm_data", "skillwm_vjepa", "skillwm_sim"}
        for root in roots:
            paths = list(root.glob("*.py")) if root.is_dir() else [root]
            for path in paths:
                tree = ast.parse(path.read_text(encoding="utf-8"))
                imports = [x for x in ast.walk(tree) if isinstance(x, (ast.Import, ast.ImportFrom))]
                for imp in imports:
                    roots_ = ([a.name.split(".")[0] for a in imp.names] if isinstance(imp, ast.Import)
                              else [(imp.module or "").split(".")[0]])
                    self.assertFalse(set(roots_) & forbidden, path.name)


if __name__ == "__main__":
    unittest.main()
