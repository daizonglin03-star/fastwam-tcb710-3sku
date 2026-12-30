"""v1.6.7 regression: bounded progress under strong contacts, strict finish."""
import types
import unittest
import numpy as np
from tests.test_grip_hold_v165 import lift_executor
from autoarm.skills import AtomicSkillExecutor, TCB710_GRASP_POLICY_VERSION


class MicroLiftProgressTests(unittest.TestCase):
    def test_policy_has_episode_provenance(self):
        self.assertEqual(TCB710_GRASP_POLICY_VERSION, 'grip_collision_guard_fast_v1.6.10')
    def test_noslip_observation_admitted_as_progress_not_exact(self):
        result=AtomicSkillExecutor._4c2_micro_checkpoint_progress(
            segment=1,reached=False,position_error_m=.0022,
            eef_rise_m=.00285,can_rise_m=.00277,prior_eef_rise_m=0,
            both_pads=True,abort_reason=None)
        self.assertEqual(result,'partial_progress')

    def test_stall_and_slip_never_admitted(self):
        f=AtomicSkillExecutor._4c2_micro_checkpoint_progress
        base=dict(segment=1,reached=False,position_error_m=.0022,
                  eef_rise_m=.00285,can_rise_m=.00277,
                  prior_eef_rise_m=0,both_pads=True,abort_reason=None)
        for change in [dict(eef_rise_m=.0001,position_error_m=.0049),
                       dict(can_rise_m=.0001),dict(both_pads=False),
                       dict(abort_reason='bilateral_contact_lost'),
                       dict(position_error_m=.003),dict(prior_eef_rise_m=.0024),
                       dict(can_rise_m=float('nan'))]:
            self.assertEqual(f(**(base | change)),'reject',change)

    def test_exact_reached_remains_exact(self):
        self.assertEqual(AtomicSkillExecutor._4c2_micro_checkpoint_progress(
            segment=1,reached=True,position_error_m=.0005,
            eef_rise_m=.0047,can_rise_m=.0046,prior_eef_rise_m=0,
            both_pads=True,abort_reason=None),'exact')

    def test_progress_advances_five_targets_and_keeps_final_strict(self):
        ex,env=lift_executor(1.0)
        results=[]
        def under_target(self,target,quat,**kwargs):
            old=env.eef_z
            env.eef_z=float(target[2])-0.00215
            env.can_z += env.eef_z-old
            self.obs['robot0_eef_pos']=np.array([0,0,env.eef_z],dtype=np.float32)
            results.append(float(target[2]))
            if kwargs.get('step_hook') and not kwargs['step_hook']():
                return False,0.00215,0.0
            return False,0.00215,0.0
        ex.move_to_pose=types.MethodType(under_target,ex)
        self.assertTrue(ex._4c2_test_lift(np.zeros(2)))
        self.assertEqual(len(results),5)
        self.assertAlmostEqual(env.eef_z-1.0, .02285, places=4)
        self.assertAlmostEqual(env.can_z-.8, .02285, places=4)

    def test_cannot_fake_success_when_total_lift_too_small(self):
        ex,env=lift_executor(1.0)
        def under_target(self,target,quat,**kwargs):
            old=env.eef_z
            # First four checkpoints are exact; last is 4 mm short.
            n=len(env.motion_calls)
            env.motion_calls.append(kwargs.copy())
            commanded=float(target[2])
            env.eef_z=commanded-(.004 if n==4 else 0.0)
            env.can_z+=env.eef_z-old
            self.obs['robot0_eef_pos']=np.array([0,0,env.eef_z],dtype=np.float32)
            if kwargs.get('step_hook') and not kwargs['step_hook']():
                return False,0.004,0
            return n!=4, 0.004 if n==4 else .0002,0
        ex.move_to_pose=types.MethodType(under_target,ex)
        self.assertFalse(ex._4c2_test_lift(np.zeros(2)))


if __name__=='__main__': unittest.main()
