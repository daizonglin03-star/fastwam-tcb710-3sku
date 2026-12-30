"""Safety regressions for v1.6.3 4C2 staged closing (no MuJoCo dependency)."""
import types
import unittest
import numpy as np
from autoarm.skills import AtomicSkillExecutor
from autoarm.tcb710_env import TCB710Env
from autoarm.gripper_4c2 import GRIPPER_OPEN, GRIPPER_CLOSED


class FakeContactEnv:
    def __init__(self, *, first_contact_angle=0.06, bad_tilt_after=None,
                 one_frame_contact=False, normal_scale=8.0, right_scale=1.0):
        self.action_spec=(np.full(7,-1,dtype=np.float32),
                          np.full(7,1,dtype=np.float32))
        self.angle=0.0
        self.count=0
        self.commands=[]
        self.first_contact_angle=first_contact_angle
        self.bad_tilt_after=bad_tilt_after
        self.one_frame_contact=one_frame_contact
        self.normal_scale=normal_scale
        self.right_scale=right_scale
    gripper_action_from_target=staticmethod(TCB710Env.gripper_action_from_target)
    def get_4c2_grasp_state(self):
        contacting=(self.angle>=self.first_contact_angle)
        if self.one_frame_contact:
            contacting=contacting and self.count==6
        normal=((0.05 + self.normal_scale*max(0.0,self.angle-self.first_contact_angle))
                if contacting else 0.0)
        left_cap=2.5*normal
        right_cap=left_cap*self.right_scale
        return dict(both_pads=contacting,contact_pad_count=2 if contacting else 0,
                    gripper_joint_rad=self.angle,
                    can_xyz_m=np.array([0.,0.,0.8]),
                    can_tilt_deg=18.0 if self.bad_tilt_after and self.count>=self.bad_tilt_after else 0.3,
                    pad_center_distance_m=0.080-0.080*self.angle,
                    pad_midpoint_xy_error_m=0.0,
                    can_weight_n=1.177,
                    pad_normal_left_n=normal,
                    pad_normal_right_n=normal*self.right_scale,
                    pad_friction_capacity_left_n=left_cap,
                    pad_friction_capacity_right_n=right_cap,
                    friction_capacity_to_weight_upperbound=(left_cap+right_cap)/1.177,
                    gripper_motor_torque_nm=0.0)


def build(ex_env):
    executor=AtomicSkillExecutor(ex_env)
    def step(self, action):
        ex_env.count += 1
        ex_env.commands.append(np.asarray(action).copy())
        ex_env.angle=TCB710Env.gripper_target_from_action(action[6])
        return None
    executor._step=types.MethodType(step,executor)
    return executor


class GripperGuardTests(unittest.TestCase):
    def test_encode_intermediate_target_replayable(self):
        for action, expected in [(-1.0,GRIPPER_OPEN),
                                 (1.0,GRIPPER_CLOSED),
                                 (0.0,GRIPPER_CLOSED/2)]:
            self.assertAlmostEqual(TCB710Env.gripper_target_from_action(action),expected)
        for a in np.linspace(0,GRIPPER_CLOSED,11):
            value=TCB710Env.gripper_action_from_target(a)
            self.assertAlmostEqual(TCB710Env.gripper_target_from_action(value),a)
        for bad in (np.nan,np.inf):
            with self.assertRaises(ValueError):
                TCB710Env.gripper_target_from_action(bad)

    def test_slew_target_not_ahead_of_actual_joint(self):
        env=FakeContactEnv(first_contact_angle=1.0)
        ex=AtomicSkillExecutor(env)
        target_ahead=[]
        def lagging_step(self,action):
            target=TCB710Env.gripper_target_from_action(action[6])
            target_ahead.append(target-env.angle)
            env.angle += 0.1*(target-env.angle)
            env.count += 1
        ex._step=types.MethodType(lagging_step,ex)
        self.assertFalse(ex._4c2_close_with_contact_guard(np.array([0.,0.])))
        self.assertLessEqual(max(target_ahead),0.0250001)

    def test_stop_closing_after_both_contacts(self):
        env=FakeContactEnv()
        executor=build(env)
        self.assertTrue(executor._4c2_close_with_contact_guard(np.array([0.,0.])))
        self.assertLess(env.angle,0.15)
        self.assertLess(max(float(a[6]) for a in env.commands),0.0)
        self.assertGreaterEqual(env.count,10)

    def test_no_force_does_not_count_as_valid_grasp(self):
        env=FakeContactEnv(normal_scale=0)
        ex=build(env)
        self.assertFalse(ex._4c2_close_with_contact_guard(np.array([0.,0.])))
        self.assertLessEqual(env.angle,0.06+0.012+0.065+1e-6)
        self.assertTrue(all(a.shape==(7,) for a in env.commands))
        self.assertTrue(all(-1.0 <= a[-1] <= 1.0 for a in env.commands))

    def test_unbalanced_grip_cannot_pass_force_gate(self):
        env=FakeContactEnv(right_scale=0.1)
        ex=build(env)
        self.assertFalse(ex._4c2_close_with_contact_guard(np.array([0.,0.])))

    def test_tilt_during_pressure_ramp_aborts(self):
        env=FakeContactEnv(normal_scale=0.0,bad_tilt_after=15)
        ex=build(env)
        self.assertFalse(ex._4c2_close_with_contact_guard(np.array([0.,0.])))
        self.assertLessEqual(env.count,15)

    def test_force_condition_checks_each_pad_and_nonfinite(self):
        state=dict(both_pads=True,can_weight_n=1.177,
                   pad_friction_capacity_left_n=1.0,
                   pad_friction_capacity_right_n=1.0)
        self.assertTrue(AtomicSkillExecutor._4c2_force_ready(state))
        self.assertFalse(AtomicSkillExecutor._4c2_force_ready({**state,'both_pads':False}))
        self.assertFalse(AtomicSkillExecutor._4c2_force_ready({**state,'pad_friction_capacity_left_n':0.2}))
        self.assertFalse(AtomicSkillExecutor._4c2_force_ready({**state,'pad_friction_capacity_right_n':float('nan')}))

    def test_tilt_abort_early(self):
        env=FakeContactEnv(first_contact_angle=0.8,bad_tilt_after=5)
        executor=build(env)
        self.assertFalse(executor._4c2_close_with_contact_guard(np.array([0.,0.])))
        self.assertLessEqual(env.count,5)
        self.assertLess(env.angle,0.09)

    def test_lost_contact_not_success(self):
        env=FakeContactEnv(one_frame_contact=True)
        executor=build(env)
        self.assertFalse(executor._4c2_close_with_contact_guard(np.array([0.,0.])))

    def test_no_contact_is_not_grasp_success(self):
        env=FakeContactEnv(first_contact_angle=1.0)
        executor=build(env)
        self.assertFalse(executor._4c2_close_with_contact_guard(np.array([0.,0.])))

    def test_trial_lift_checks_object_tracking(self):
        for object_rise, expected in [(0.023,True),(0.018,False),(0.002,False)]:
            env=FakeContactEnv()
            env.angle=0.07
            env.get_4c2_grasp_state=lambda: dict(
                both_pads=True, contact_pad_count=2,
                gripper_joint_rad=0.07,
                can_xyz_m=np.array([0.,0.,0.8+env.can_rise]),
                can_tilt_deg=0.5, pad_center_distance_m=0.04,
                pad_midpoint_xy_error_m=0.0)
            env.can_rise=0.0
            ex=AtomicSkillExecutor(env)
            ex.obs={'robot0_eef_pos':np.array([0.1,0.1,1.0],dtype=np.float32),
                    'robot0_eef_quat':np.array([0,0,0,1],dtype=np.float32)}
            def move_to_pose(target, quat, **kwargs):
                ex.obs['robot0_eef_pos']=np.array([0.1,0.1,1.025],dtype=np.float32)
                env.can_rise=object_rise
                return True,0.005,0.0
            ex.move_to_pose=move_to_pose
            ex._step=lambda action:None
            self.assertEqual(ex._4c2_test_lift(np.array([0.,0.])),expected)

    def test_legacy_action_replay_endpoints_only(self):
        from autoarm.replay import ReplaySession, ReplayError
        from unittest.mock import patch
        from types import SimpleNamespace
        live=SimpleNamespace(action_spec=(np.full(7,-1),np.full(7,1)),
            controller_law_version='tcb710_mass_scaled_velocity_servo_v1_grip_linear_v2')
        def ep(actions):
            return SimpleNamespace(actions=actions,trace=None,
                                   controller_reset_counts=None,
                                   manifest={'controller_law_version':
                                   'tcb710_mass_scaled_velocity_servo_v1'})
        with patch.object(ReplaySession,'_record_error',lambda self,step:None):
            sess=ReplaySession(ep(np.array([[-1]*7,[1]*7],dtype=float)),live,
                               mode='actions')
            self.assertEqual(sess.mode,'actions')
            bad=np.zeros((1,7),dtype=float)
            with self.assertRaises(ReplayError):
                ReplaySession(ep(bad),live,mode='actions')

    def test_original_gripper_commands_unchanged(self):
        self.assertEqual(TCB710Env.gripper_target_from_action(-1),GRIPPER_OPEN)
        self.assertEqual(TCB710Env.gripper_target_from_action(1),GRIPPER_CLOSED)


if __name__=='__main__': unittest.main()
