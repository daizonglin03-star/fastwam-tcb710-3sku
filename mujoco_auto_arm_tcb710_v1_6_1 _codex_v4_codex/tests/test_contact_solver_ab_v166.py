"""v1.6.6: offline verification of three solver profiles and trace fidelity."""
import copy
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from autoarm.contact_profiles import CONTACT_PROFILES, normalize_contact_profile, solver_options, profile_from_episode
from autoarm.tcb710_model import build_xml
from autoarm.config import DEFAULT, validate
from scripts.ab_4c2_contact_solver import parse_test_lift, summary_from_episode

class ContactSolverTests(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(CONTACT_PROFILES, ('baseline','elliptic5','elliptic5_noslip2'))
    def test_reject_invalid_profile(self):
        with self.assertRaises(ValueError):normalize_contact_profile('no_realistic_profile')
    def test_baseline_mjcf_untouched(self):
        default=build_xml()
        baseline=build_xml(contact_profile='baseline')
        self.assertEqual(default,baseline)
        attrs=ET.fromstring(default).find('option').attrib
        self.assertNotIn('cone',attrs)
        self.assertNotIn('impratio',attrs)
        self.assertNotIn('noslip_iterations',attrs)
    def test_elliptic_profile(self):
        attrs=ET.fromstring(build_xml(contact_profile='elliptic5')).find('option').attrib
        self.assertEqual((attrs['cone'],attrs['impratio']),('elliptic','5'))
        self.assertNotIn('noslip_iterations',attrs)
    def test_noslip_profile(self):
        attrs=ET.fromstring(build_xml(contact_profile='elliptic5_noslip2')).find('option').attrib
        self.assertEqual((attrs['cone'],attrs['impratio'],attrs['noslip_iterations']),('elliptic','5','2'))
    def test_only_solver_changed(self):
        b=ET.fromstring(build_xml())
        c=ET.fromstring(build_xml(contact_profile='elliptic5'))
        b.find('option').attrib.clear()
        c.find('option').attrib.clear()
        self.assertEqual(ET.tostring(b),ET.tostring(c))
    def test_config_persistence(self):
        cfg=copy.deepcopy(DEFAULT)
        cfg['simulation']['contact_profile']='elliptic5'
        self.assertEqual(validate(cfg)['simulation']['contact_profile'],'elliptic5')
    def test_no_custom_profile_on_panda(self):
        cfg=copy.deepcopy(DEFAULT)
        cfg['simulation']['robot']='Panda'
        cfg['simulation']['contact_profile']='elliptic5'
        with self.assertRaises(ValueError):validate(cfg)
    def test_profile_from_old_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'episode_summary.json').write_text(json.dumps({'config':{'simulation':{'robot':'TCB710'}}}))
            self.assertEqual(profile_from_episode(root),'baseline')
    def test_profile_from_new_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'episode_summary.json').write_text(json.dumps({'config':{'simulation':{'contact_profile':'elliptic5_noslip2'}}}))
            self.assertEqual(profile_from_episode(root),'elliptic5_noslip2')
    def test_trial_lift_log_parse(self):
        logs='[GRASP TEST LIFT] eef_dz_mm= 5.39 can_dz_mm= 0.42 slip_mm= 4.97 max_slip_mm= 4.97 abort= vertical_slip_over_4.5mm success= False'
        res=parse_test_lift(logs)
        self.assertAlmostEqual(res['trial_slip_mm'],4.97)
        self.assertEqual(res['trial_abort'],'vertical_slip_over_4.5mm')
        self.assertEqual(res['trial_success'],'False')
    def test_comparison_episode_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            payload={'status':'skill_failed','success':False,'control_steps':143,
                     'skill_results':[{'name':'GRASP','success':False}],
                     'config':{'simulation':{'contact_profile':'elliptic5'}}}
            (root/'episode_summary.json').write_text(json.dumps(payload))
            row=summary_from_episode(root,'elliptic5','',1)
            self.assertEqual(row['control_steps'],143)
            self.assertEqual(row['task_success'],False)
            with self.assertRaises(RuntimeError):summary_from_episode(root,'baseline','',1)

if __name__=='__main__':unittest.main()
