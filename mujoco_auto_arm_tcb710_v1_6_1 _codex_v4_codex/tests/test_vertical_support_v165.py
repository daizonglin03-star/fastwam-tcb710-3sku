"""Unit tests for signed world-coordinate can reaction force."""
import unittest
from types import SimpleNamespace
import numpy as np
from scripts.diagnose_4c2_vertical_support import can_contact_force_world


class FakeMJ:
    def mj_contactForce(self, model, data, index, out):
        out[:] = data.raw_forces[index]


class CanContactForceTests(unittest.TestCase):
    def test_force_on_geom2_can_positive(self):
        data = SimpleNamespace(contact=[SimpleNamespace(geom1=1, geom2=2,
            frame=np.eye(3).reshape(-1))],
            raw_forces=[np.array([0.5, 0.0, 0.7, 0, 0, 0])])
        self.assertAlmostEqual(can_contact_force_world(FakeMJ(),None,data,0,2)[2],0.7)

    def test_force_on_geom1_can_opposite(self):
        data = SimpleNamespace(contact=[SimpleNamespace(geom1=2, geom2=1,
            frame=np.eye(3).reshape(-1))],
            raw_forces=[np.array([0.5, 0.0, -0.3, 0, 0, 0])])
        self.assertAlmostEqual(can_contact_force_world(FakeMJ(),None,data,0,2)[2],0.3)

    def test_contact_frame_rotation_transposed(self):
        # Contact normal is world +Z, tangent basis spans X/Y.
        frame=np.array([[0,0,1],[1,0,0],[0,1,0]],dtype=float)
        data=SimpleNamespace(contact=[SimpleNamespace(geom1=1, geom2=2,
            frame=frame.reshape(-1))], raw_forces=[np.array([0.9,0.1,0.2,0,0,0])])
        result=can_contact_force_world(FakeMJ(),None,data,0,2)
        np.testing.assert_allclose(result,[0.1,0.2,0.9])

    def test_irrelevant_pair_is_none(self):
        data = SimpleNamespace(contact=[SimpleNamespace(geom1=1, geom2=3,
            frame=np.eye(3).reshape(-1))])
        self.assertIsNone(can_contact_force_world(FakeMJ(),None,data,0,2))


if __name__=='__main__':
    unittest.main()
