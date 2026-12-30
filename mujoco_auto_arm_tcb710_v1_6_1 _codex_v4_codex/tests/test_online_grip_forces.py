"""No-render force-interface tests for the 4C2 run-time contact sensor."""
import unittest
from types import SimpleNamespace
import numpy as np
from autoarm.gripper_4c2 import FINGER_CONTACT_NAMES
from autoarm.tcb710_env import TCB710Env


class FakeMJ:
    def mj_contactForce(self, model, data, index, out):
        out[:] = data.solver_forces[index]


class RuntimeContactTests(unittest.TestCase):
    def make_env(self, *, right_n=0.4, left_n=0.35, mu=2.5):
        r, l = FINGER_CONTACT_NAMES
        e = TCB710Env.__new__(TCB710Env)
        e.mj = FakeMJ()
        e._can_geom = 10
        e._can_body = 0
        e._gripper_joint_qpos = 0
        e._gripper_motor = 0
        e._finger_id_by_name = {r:11, l:12}
        e.model = SimpleNamespace(body_mass=np.array([0.12]),
            opt=SimpleNamespace(gravity=np.array([0,0,-9.81])))
        mk = lambda pad: SimpleNamespace(geom1=10, geom2=pad,
                                         friction=np.array([mu,0.1,0.01]),
                                         frame=np.eye(3).reshape(-1))
        e.data=SimpleNamespace(ncon=2,contact=[mk(11),mk(12)],
            solver_forces=[np.array([right_n,0,0,0,0,0]),
                           np.array([left_n,0,0,0,0,0])],
            geom_xpos=np.pad(np.array([[0.08,0,0.8],[0.03,0,0.8]]),
                              ((11,0),(0,0)),constant_values=0),
            xpos=np.array([[0.055,0.0,0.8]]),
            xmat=np.eye(3).reshape((1,9)),
            qpos=np.array([0.25]),
            ctrl=np.array([0.26]),
            actuator_force=np.array([0.15]))
        return e

    def test_recovered_force_and_asymmetry(self):
        state=self.make_env().get_4c2_grasp_state()
        self.assertTrue(state['both_pads'])
        self.assertAlmostEqual(state['pad_normal_right_n'],0.4)
        self.assertAlmostEqual(state['pad_normal_left_n'],0.35)
        self.assertAlmostEqual(state['friction_capacity_upperbound_n'],1.875)
        self.assertAlmostEqual(state['can_weight_n'],1.1772)
        self.assertAlmostEqual(state['gripper_motor_torque_nm'],0.15)
        self.assertTrue(TCB710Env.gripper_target_from_action(0)<0.5)

    def test_contact_without_force_fails_gate(self):
        env=self.make_env(right_n=0,left_n=0)
        state=env.get_4c2_grasp_state()
        self.assertTrue(state['both_pads'])
        from autoarm.skills import AtomicSkillExecutor
        self.assertFalse(AtomicSkillExecutor._4c2_force_ready(state))

if __name__=='__main__':unittest.main()
