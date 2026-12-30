import unittest
from scripts.compare_grasp_times import comparison


class CompareTests(unittest.TestCase):
    def test_compare_requires_matching_simulation(self):
        x=dict(seed=10,contact_profile='elliptic5_noslip2',control_hz=20,
               status='success',task_success=True,
               steps={'GRASP':415,'LIFT':45})
        y=dict(x,steps={'GRASP':240,'LIFT':45})
        report=comparison(x,y)
        self.assertEqual(report['rows'][0]['saved_steps'],175)
        self.assertTrue(report['comparable_success'])
        with self.assertRaises(ValueError):
            comparison(x,dict(y,seed=99))
        with self.assertRaises(ValueError):
            comparison(x,dict(y,contact_profile='baseline'))

if __name__=='__main__': unittest.main()
