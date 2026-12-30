"""Offline v1.6.5 tests: no native MuJoCo dependency."""
from __future__ import annotations

import types
import unittest
from types import SimpleNamespace

import numpy as np

from autoarm.skills import AtomicSkillExecutor
from autoarm.tcb710_env import TCB710Env


class TinyController:
    user_sensitivity = 0.3

    def __init__(self, env):
        self.env = env
        self.reference_target_pos = np.asarray(env.pos, dtype=float).copy()

    def reset_goal(self):
        self.reference_target_pos = np.asarray(self.env.pos, dtype=float).copy()


class MicroPoseEnv:
    def __init__(self):
        self.pos = np.array([0.1, 0.1, 1.0], dtype=float)
        self.action_spec = (np.full(7, -1.0, dtype=np.float32),
                            np.full(7, 1.0, dtype=np.float32))
        self.robots = [SimpleNamespace(controller=TinyController(self))]


def pose_executor():
    env = MicroPoseEnv()
    ex = AtomicSkillExecutor(env)
    ex.obs = {'robot0_eef_pos': env.pos.astype(np.float32),
              'robot0_eef_quat': np.array([0, 0, 0, 1], dtype=np.float32)}
    commands = []

    def step(self, action):
        commands.append(np.asarray(action, dtype=float).copy())
        env.robots[0].controller.reference_target_pos += np.asarray(action[:3], dtype=float) * 0.3
        env.pos[:] = env.robots[0].controller.reference_target_pos
        self.obs['robot0_eef_pos'] = env.pos.astype(np.float32)
        return self.obs

    ex._step = types.MethodType(step, ex)
    return ex, commands


class FakeLiftEnv:
    """Fake can follows eef by a chosen factor, with 2-pad contact."""
    gripper_action_from_target = staticmethod(TCB710Env.gripper_action_from_target)

    def __init__(self, follow=1.0):
        self.action_spec = (np.full(7, -1.0, dtype=np.float32),
                            np.full(7, 1.0, dtype=np.float32))
        self.follow = follow
        self.eef_z = 1.0
        self.can_z = 0.8
        self.target_angle = 0.3291
        self.actual_angle = 0.3259
        self.motion_calls = []

    def get_4c2_grasp_state(self):
        return dict(can_xyz_m=np.array([0.0, 0.0, self.can_z]),
                    can_tilt_deg=0.4,
                    gripper_target_angle_rad=self.target_angle,
                    gripper_joint_rad=self.actual_angle,
                    both_pads=True,
                    pad_normal_left_n=0.49,
                    pad_normal_right_n=0.50,
                    friction_capacity_to_weight_upperbound=2.0)


def lift_executor(follow):
    env = FakeLiftEnv(follow)
    ex = AtomicSkillExecutor(env)
    ex.obs = {'robot0_eef_pos': np.array([0., 0., env.eef_z], dtype=np.float32),
              'robot0_eef_quat': np.array([0, 0, 0, 1], dtype=np.float32)}

    def step(self, action):
        env.target_angle = TCB710Env.gripper_target_from_action(float(action[-1]))
        env.actual_angle = min(env.target_angle, env.target_angle - 0.003)
        return self.obs

    def fake_move(self, target, quat, **kwargs):
        env.motion_calls.append(kwargs.copy())
        old_z = env.eef_z
        env.eef_z = float(target[2])
        env.can_z += (env.eef_z - old_z) * env.follow
        self.obs['robot0_eef_pos'] = np.array([0., 0., env.eef_z], dtype=np.float32)
        if kwargs.get('step_hook') is not None and not kwargs['step_hook']():
            return False, 0.004, 0.0
        return True, 0.0002, 0.0

    ex._step = types.MethodType(step, ex)
    ex.move_to_pose = types.MethodType(fake_move, ex)
    ex.gripper_cmd = TCB710Env.gripper_action_from_target(env.target_angle)
    return ex, env


class GripHoldTests(unittest.TestCase):
    def test_sub_12mm_move_requires_override(self):
        ex, commands = pose_executor()
        target = np.array([0.1, 0.1, 1.005])
        self.assertTrue(ex.move_to_pose(target, None, max_steps=5)[0])
        self.assertEqual(len(commands), 0)
        self.assertTrue(ex.move_to_pose(target, None, max_steps=5,
                                        pos_tol_override=0.0015,
                                        max_reference_step_override=0.0025)[0])
        self.assertGreaterEqual(len(commands), 2)
        self.assertTrue(np.all(np.abs(commands[0][:3]) <= 0.0025 / 0.3 + 1e-5))

    def test_hook_aborts_move_mid_step(self):
        ex, commands = pose_executor()
        self.assertFalse(ex.move_to_pose([0.1, 0.1, 1.025], None,
                                         max_steps=10, settle_steps=3,
                                         step_hook=lambda: False)[0])
        self.assertEqual(len(commands), 1)

    def test_reject_bad_micro_tol(self):
        ex, _ = pose_executor()
        for value in (-0.01, 0, float('nan')):
            with self.assertRaises(ValueError):
                ex.move_to_pose([0.1, 0.1, 1.025], None,
                                pos_tol_override=value)
        for value in (-0.01, 0, float('inf')):
            with self.assertRaises(ValueError):
                ex.move_to_pose([0.1, 0.1, 1.025], None,
                                max_reference_step_override=value)

    def test_full_object_follows_five_segments(self):
        ex, env = lift_executor(1.0)
        self.assertTrue(ex._4c2_test_lift(np.zeros(2)))
        self.assertEqual(len(env.motion_calls), 5)
        for kwargs in env.motion_calls:
            self.assertAlmostEqual(kwargs['pos_tol_override'], 0.0015)
            self.assertAlmostEqual(kwargs['max_reference_step_override'], 0.0025)
            self.assertTrue(callable(kwargs['step_hook']))

    def test_partial_following_triggers_early_abort(self):
        ex, env = lift_executor(0.5)
        self.assertFalse(ex._4c2_test_lift(np.zeros(2)))
        self.assertLess(len(env.motion_calls), 5)
        self.assertLessEqual(env.target_angle, 0.3291 + 0.018001)

    def test_corrective_pressure_is_recordable_action(self):
        ex, env = lift_executor(0.75)
        self.assertFalse(ex._4c2_test_lift(np.zeros(2)))
        self.assertGreater(env.target_angle, 0.3291)
        self.assertLessEqual(env.target_angle, 0.3291 + 0.018001)
        self.assertTrue(-1 <= ex.gripper_cmd <= 1)


if __name__ == '__main__':
    unittest.main()
