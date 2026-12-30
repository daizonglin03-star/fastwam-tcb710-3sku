"""Control stability and replay audit tests; no installed MuJoCo required."""
import unittest
import numpy as np

from autoarm.tcb710_control import (
    CONTROL_LAW_VERSION, inverse_dynamics_servo,
    MAX_ACCEL_RAD_S2, MAX_SPEED_RAD_S,
)
from autoarm.tcb710_env import TCB710Env


class TCB710ServoTests(unittest.TestCase):
    def test_zero_error_has_no_extra_torque(self):
        M=np.diag([0.008, 0.01, .03, .2, .08, .04, .03])
        bias=np.array([0.02, 5, .02, 4.6, 0., .2, 0.])
        torque, info=inverse_dynamics_servo(M,bias,np.zeros(7),np.zeros(7),np.zeros(7))
        np.testing.assert_allclose(torque,bias)
        self.assertFalse(info['saturated'].any())

    def test_high_speed_is_braked_without_huge_torque(self):
        M=np.diag([.009,.03,.008,.1,.04,.02,.015])
        q=np.zeros(7)
        v=np.array([5.538,0,-5.666,0,0,0,0])
        torque,info=inverse_dynamics_servo(M,np.zeros(7),q,v,q)
        self.assertLess(torque[0],0)
        self.assertGreater(torque[2],0)
        self.assertLess(abs(torque[0]),1.0)
        self.assertLess(abs(torque[2]),1.0)
        self.assertFalse(info['saturated'].any())
        self.assertAlmostEqual(info['requested_accel_rad_s2'][0],-MAX_ACCEL_RAD_S2)

    def test_bounded_velocity_and_acceleration(self):
        torque,info=inverse_dynamics_servo(np.eye(7)*0.1,np.zeros(7),
                    np.zeros(7),np.zeros(7),np.ones(7)*100)
        self.assertTrue(np.all(np.abs(info['requested_velocity_rad_s'])<=MAX_SPEED_RAD_S))
        self.assertTrue(np.all(np.abs(info['requested_accel_rad_s2'])<=MAX_ACCEL_RAD_S2))
        self.assertTrue(np.all(np.abs(torque)<40))

    def test_cross_coupled_mass_matrix(self):
        M=np.eye(7)*.1
        M[0,1]=M[1,0]=.02
        q=np.zeros(7)
        target=np.array([.02,0,0,0,0,0,0])
        torque,info=inverse_dynamics_servo(M,np.zeros(7),q,q,target)
        np.testing.assert_allclose(torque,M@info['requested_accel_rad_s2'])
        self.assertNotEqual(torque[1],0.)

    def test_invalid_arrays_rejected(self):
        q=np.zeros(7)
        for val in (np.eye(6),np.ones((7,8))):
            with self.assertRaises(ValueError):
                inverse_dynamics_servo(val,q,q,q,q)
        with self.assertRaises(ValueError):
            inverse_dynamics_servo(np.eye(7),q,q,q,np.full(7,np.nan))

    def test_critical_damped_proxy_servo(self):
        # Deterministic diagonal-M dynamics proxy; controller convergence
        # is a unit test, not proof of full TCB710 + 4C2 physics stability.
        M=np.diag([.01,.04,.009,.09,.04,.02,.015])
        q=np.zeros(7); v=np.zeros(7)
        desired=np.array([.08,-.05,.06,-.04,.05,-.03,.02])
        for i in range(1500):  # 1.5s @ 1kHz
            tau,_=inverse_dynamics_servo(M,np.zeros(7),q,v,desired)
            accel=np.linalg.solve(M,tau)
            v+=.001*accel
            q+=.001*v
        self.assertLess(np.max(np.abs(desired-q)),.001)
        self.assertLess(np.max(np.abs(v)),.01)

    def test_controller_is_versioned(self):
        self.assertTrue(CONTROL_LAW_VERSION.startswith('tcb710_'))
        self.assertIn('inverse_dynamics_servo', TCB710Env.step.__code__.co_names)

if __name__=='__main__':
    unittest.main()
