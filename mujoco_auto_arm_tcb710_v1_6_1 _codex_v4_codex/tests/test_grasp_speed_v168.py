"""No-native-MuJoCo regressions for opt-in GRASP micro-motion speedup."""
import copy
from types import SimpleNamespace
import unittest

import numpy as np

from autoarm.config import DEFAULT, validate
from autoarm.skills import AtomicSkillExecutor, TCB710_GRASP_POLICY_VERSION
from autoarm.tcb710_env import TCB710Env
from autoarm.sim_env import get_eef_pose


class ReferenceController:
    user_sensitivity = .3

    def __init__(self, env):
        self.env = env
        self.reference_target_pos = env.eef.copy()

    def reset_goal(self):
        self.reference_target_pos = self.env.eef.copy()


class LoadedContactEnv:
    """Simple repeatable 2.15 mm contact load offset at each 5mm target."""
    gripper_action_from_target = staticmethod(TCB710Env.gripper_action_from_target)
    gripper_target_from_action = staticmethod(TCB710Env.gripper_target_from_action)

    def __init__(self, follow=1.0):
        self.eef = np.array([0.0, 0.0, 1.0], dtype=float)
        self.can = np.array([0.0, 0.0, .8], dtype=float)
        self.follow = follow
        self.target = .3291
        self.action_spec = (np.full(7, -1.0, dtype=np.float32),
                            np.full(7, 1.0, dtype=np.float32))
        self.robots = [SimpleNamespace(controller=ReferenceController(self))]

    def get_4c2_grasp_state(self):
        return dict(can_xyz_m=self.can.copy(), can_tilt_deg=0.4,
                    gripper_target_angle_rad=self.target,
                    gripper_joint_rad=self.target-0.003,
                    both_pads=True,
                    pad_normal_left_n=1.5, pad_normal_right_n=1.5,
                    friction_capacity_to_weight_upperbound=6.0)


def loaded_test_executor(profile='proven', follow=1.0):
    env = LoadedContactEnv(follow)
    ex = AtomicSkillExecutor(env, grasp_speed_profile=profile)
    ex.obs = {'robot0_eef_pos': env.eef.astype(np.float32),
              'robot0_eef_quat': np.array([0,0,0,1],dtype=np.float32)}
    ex.steps = 0
    ex.gripper_cmd = env.gripper_action_from_target(env.target)

    def step(action):
        old_z = float(env.eef[2])
        # This control stub models a bounded accumulating IK reference whose
        # physical EEF keeps a constant static 2.15 mm error under grasp load.
        ctrl = env.robots[0].controller
        ctrl.reference_target_pos += np.asarray(action[:3], dtype=float)*.3
        env.eef[2] = max(old_z, float(ctrl.reference_target_pos[2])-.00215)
        env.can[2] += (env.eef[2]-old_z)*env.follow
        env.target = env.gripper_target_from_action(action[-1])
        ex.obs['robot0_eef_pos'] = env.eef.astype(np.float32)
        ex.steps += 1
        return ex.obs

    ex._step = step
    return ex,env


class SpeedProfileTests(unittest.TestCase):
    def test_config_backward_compatible_proven_default(self):
        cfg = copy.deepcopy(DEFAULT)
        self.assertEqual(cfg['motion']['grasp_speed_profile'],'proven')
        self.assertEqual(validate(cfg)['motion']['grasp_speed_profile'],'proven')

    def test_config_rejects_bad_profile(self):
        for val in ('turbo', 5, None):
            cfg = copy.deepcopy(DEFAULT)
            cfg['motion']['grasp_speed_profile'] = val
            with self.assertRaises(ValueError): validate(cfg)

    def test_panda_cannot_select_adaptive(self):
        cfg = copy.deepcopy(DEFAULT)
        cfg['simulation']['robot'] = 'Panda'
        cfg['motion']['grasp_speed_profile']='adaptive'
        with self.assertRaises(ValueError): validate(cfg)

    def test_motion_probe_exits_as_partial_not_exact(self):
        ex,_=loaded_test_executor('adaptive')
        seen=[]
        reached,err,_=ex.move_to_pose(np.array([0,0,1.005]), None,
                            max_steps=22, settle_steps=1,
                            pos_tol_override=.0015,
                            max_reference_step_override=.0025,
                            progress_probe=lambda xyz,error: seen.append(error) or error <=.0022)
        self.assertFalse(reached)
        self.assertLess(err,.0023)
        self.assertTrue(seen)
        self.assertLess(ex.steps,22*2)

    def test_motion_probe_never_overrides_abort_hook(self):
        ex,_=loaded_test_executor('adaptive')
        seen=[]
        reached,err,_=ex.move_to_pose(np.array([0,0,1.005]),None,
                           max_steps=22,settle_steps=1,
                           pos_tol_override=.0015,
                           step_hook=lambda:False,
                           progress_probe=lambda *_:seen.append(True) or True)
        self.assertFalse(reached)
        self.assertEqual(ex.steps,1)
        self.assertEqual(seen,[])

    def test_fast_admission_checks_all_safety_constraints(self):
        f=AtomicSkillExecutor._4c2_fast_progress_safe
        base=dict(segment=1,pose_error_m=.00215,eef_rise_m=.00285,
                  can_rise_m=.00277,prior_eef_rise_m=0,
                  both_pads=True,abort_reason=None)
        self.assertTrue(f(**base))
        for modify in (dict(pose_error_m=.0023),dict(can_rise_m=.0001),
                       dict(eef_rise_m=.0020),dict(both_pads=False),
                       dict(abort_reason='tilt_or_xy_shift'),
                       dict(prior_eef_rise_m=.0023)):
            self.assertFalse(f(**(base|modify)),modify)

    def test_true_five_segment_trial_uses_fewer_control_steps(self):
        proven,pev=loaded_test_executor('proven',follow=1)
        self.assertTrue(proven._4c2_test_lift(np.zeros(2)))
        quick,qev=loaded_test_executor('adaptive',follow=1)
        self.assertTrue(quick._4c2_test_lift(np.zeros(2)))
        self.assertGreaterEqual(qev.eef[2]-1.0,.0225)
        self.assertLess(abs((qev.eef[2]-1.0)-(qev.can[2]-.8)),.0025)
        self.assertLess(quick.steps, proven.steps * .6)
        self.assertGreater(proven.steps,330)

    def test_adaptive_still_aborts_slip(self):
        quick,qev=loaded_test_executor('adaptive',follow=.5)
        self.assertFalse(quick._4c2_test_lift(np.zeros(2)))
        self.assertLess(quick.steps,330)


if __name__=='__main__':
    unittest.main()
