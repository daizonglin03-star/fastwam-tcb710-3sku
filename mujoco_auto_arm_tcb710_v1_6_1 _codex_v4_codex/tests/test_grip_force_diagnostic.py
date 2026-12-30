"""Offline tests of contact force parsing. No MuJoCo installation required."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import unittest
import numpy as np

module_path = Path(__file__).resolve().parents[1]/'scripts'/'diagnose_4c2_grip_force.py'
spec = importlib.util.spec_from_file_location('diagnose_4c2_grip_force',module_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class FakeMJ:
    def mj_contactForce(self, model, data, index, output):
        output[:]=data.loads[index]

class ForceParsingTests(unittest.TestCase):
    def test_two_opposed_pads_counted_and_other_contacts_not(self):
        mk=lambda a,b,mu=2: SimpleNamespace(geom1=a,geom2=b,
                  friction=np.array([mu,0,0]),pos=np.array([0,0,0.8]),
                  frame=np.eye(3).reshape(9))
        data=SimpleNamespace(ncon=3,contact=[mk(1,3),mk(4,1),mk(1,5)],
             loads=[np.array([0.5,0.2,0,0,0,0]),np.array([0.8,0.3,0,0,0,0]),np.zeros(6)])
        force,other=mod.aggregate_forces(FakeMJ(),None,data,1,{'right':3,'left':4})
        self.assertEqual(other,1)
        self.assertAlmostEqual(force['right']['normal_n'],0.5)
        self.assertAlmostEqual(force['left']['normal_n'],0.8)
        self.assertAlmostEqual(force['left']['friction_capacity_n'],1.6)
        self.assertEqual(force['right']['contact_count'],1)
    def test_zero_normal_means_contact_not_load_bearing(self):
        c=SimpleNamespace(geom1=1,geom2=2,friction=[3,0,0],pos=[0,0,0],frame=np.eye(3))
        d=SimpleNamespace(ncon=1,contact=[c],loads=[np.zeros(6)])
        f,_=mod.aggregate_forces(FakeMJ(),None,d,1,{'pad':2})
        self.assertEqual(f['pad']['normal_n'],0)
        self.assertEqual(f['pad']['contact_count'],1)
    def test_force_orientation_world_vertical(self):
        frame=np.array([[0,0,1],[0,1,0],[-1,0,0]],dtype=float)
        c=SimpleNamespace(geom1=1,geom2=2,friction=[1.5,0,0],pos=[0,0,0],frame=frame.flatten())
        d=SimpleNamespace(ncon=1,contact=[c],loads=[np.array([2,0,0,0,0,0])])
        f,_=mod.aggregate_forces(FakeMJ(),None,d,1,{'pad':2})
        self.assertAlmostEqual(f['pad']['vertical_contact_force_magnitude_n'],2.0)

if __name__=='__main__':unittest.main()
