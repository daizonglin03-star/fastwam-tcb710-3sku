"""Native dynamics: unexpected contact stops execution and remains replayable."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import mujoco as mj

from autoarm.collision import CollisionBlocked, unexpected_contacts
from autoarm.config import DEFAULT
from autoarm.executor import AutoExecutor
from autoarm.recorder import EpisodeRecorder
from autoarm.realsense_mount import FLANGE_FACE_Z, MOUNT_ROOT, datums
from autoarm.realsense_mount import FRONT_PROFILE
from autoarm.replay import EpisodeReplayData, ReplaySession
from autoarm.tcb710_env import TCB710Env
from autoarm.tcb710_model import build_xml


def probe_scene():
    root = ET.fromstring(build_xml())
    # A fixed obstruction beside the initial palm, with an initial air gap.
    ET.SubElement(root.find('worldbody'), 'geom', {
        'name': 'fixed_probe', 'type': 'box', 'pos': '0.165 0 1.10',
        'size': '0.015 0.02 0.015', 'rgba': '0.9 0.65 0.1 1'})
    return ET.tostring(root, encoding='unicode')


class CollisionGuardTests(unittest.TestCase):
    def test_runner_reports_collision_as_a_stopped_task(self):
        from autoarm.runner import run
        cfg = copy.deepcopy(DEFAULT)
        cfg['recording']['mode'] = 'legacy'
        cfg['simulation'].update(video=False, arm_motion_profile='fast')
        cfg['task'].update(type='move_to_pose', eef_target_xyz=[.22,0,1.01935])
        with tempfile.TemporaryDirectory() as tmp, \
                patch('autoarm.tcb710_env.build_xml', return_value=probe_scene()), \
                patch.object(TCB710Env, '_camera', return_value=np.zeros((128,128,3),np.uint8)):
            result = run(cfg, str(Path(tmp)/'probe'))
            self.assertEqual(result['status'], 'collision_blocked')
            self.assertFalse(result['success'])
            self.assertTrue(result['collision_contacts'])
            self.assertLess(result['control_steps'], 30)

    def test_fast_pick_place_with_step_camera_keeps_real_grasp_contacts(self):
        with patch.object(TCB710Env, '_camera', return_value=np.zeros((128,128,3),np.uint8)):
            env = TCB710Env(arm_motion_profile='fast', contact_profile='elliptic5_noslip2',
                            wrist_camera_profile=FRONT_PROFILE)
            try:
                ex = AutoExecutor(env, grasp_speed_profile='adaptive', playback_rate=0)
                ex.reset()
                ex.begin()
                for skill in ('approach','grasp','lift','transfer','lower','release'):
                    self.assertTrue(getattr(ex, skill)(), skill)
                    if skill in ('grasp','lift','transfer'):
                        state = env.get_4c2_grasp_state()
                        self.assertTrue(state['both_pads'])
                        self.assertGreater(state['pad_normal_right_n'], .2)
                        self.assertGreater(state['pad_normal_left_n'], .2)
                        self.assertLess(state['can_tilt_deg'], 10)
                self.assertLess(env.data.time, 15)
                self.assertTrue(env._check_success())
            finally:
                env.close()

    def test_fixed_obstacle_brakes_and_records_the_executed_collision_step(self):
        blank = np.zeros((480, 640, 3), np.uint8)
        cfg = copy.deepcopy(DEFAULT)
        cfg['simulation'].update(arm_motion_profile='fast', collision_guard=True,
                                  camera_width=640, camera_height=480)
        cfg['recording'].update(mode='episode', include_full_video=False,
                                h265_preset='ultrafast')
        with tempfile.TemporaryDirectory() as tmp, \
                patch('autoarm.tcb710_env.build_xml', return_value=probe_scene()), \
                patch.object(TCB710Env, '_camera', return_value=blank):
            env = TCB710Env(arm_motion_profile='fast')
            rec = EpisodeRecorder(Path(tmp)/'episode', recording=cfg['recording'],
                                  camera_width=640, camera_height=480, hold_frames=0)
            ex = AutoExecutor(env, recorder=rec, playback_rate=0)
            ex.reset()
            ex.begin()
            action = np.array([.02, 0, 0, 0, 0, 0, -1], np.float32)
            try:
                with self.assertRaises(CollisionBlocked) as caught:
                    for _ in range(30):
                        ex._step(action)
                events = caught.exception.contacts
                self.assertLess(ex.steps, 30)
                self.assertTrue(any('collision_gripper_4c2_base_link' in c['geoms']
                                    and 'fixed_probe' in c['geoms'] for c in events))
                self.assertGreater(max(c['normal_force_n'] for c in events), .2)
                self.assertLess(max(c['penetration_mm'] for c in events), .5)
                self.assertAlmostEqual(env.data.time, ex.steps*.05, places=10)
                # The real servo brakes through torque; it does not zero qvel.
                self.assertGreater(np.linalg.norm(env.data.qvel[:7]), 1e-5)
                np.testing.assert_allclose(env.robots[0].controller.reference_target_pos,
                                           env._eef_pose()[0], atol=1e-9)
                end_qpos = env.data.qpos.copy()
                rec.finish(result={'config': cfg, 'control_steps': ex.steps,
                                   'success': False, 'status': 'collision_blocked'})
                ep = EpisodeReplayData(rec.root)
                self.assertEqual(ep.total, ex.steps)
                self.assertEqual(ep.trace.count, ex.steps+1)
                np.testing.assert_allclose(ep.actions[-1], action)
                logged = [json.loads(s) for s in (rec.root/'events.jsonl').read_text().splitlines()]
                self.assertEqual(logged[-1]['event'], 'collision_blocked')
                replay_env = TCB710Env(arm_motion_profile='fast')
                try:
                    session = ReplaySession(ep, replay_env, mode='actions', tolerance_m=1e-7)
                    session.goto(ep.total)
                    self.assertTrue(session.fidelity_good)
                    np.testing.assert_allclose(replay_env.data.qpos, end_qpos, atol=1e-10)
                finally:
                    replay_env.close()
            finally:
                env.close()

    def test_finger_contacts_are_allowed_but_palm_is_blocked(self):
        with patch.object(TCB710Env, '_camera', return_value=np.zeros((128,128,3),np.uint8)):
            env = TCB710Env()
            try:
                # Put the cylinder into the palm deliberately, then solve forces.
                body = env.model.body('gripper_4c2_base_link').id
                adr = int(env.model.joint('can_free_joint').qposadr[0])
                env.data.qpos[adr:adr+3] = env.data.xpos[body] + \
                    env.data.xmat[body].reshape(3,3) @ np.array([0,0,.143])
                env.sim.forward()
                found = unexpected_contacts(mj, env.model, env.data,
                                            env._robot_collision_geoms, env._can_geom)
                self.assertTrue(any('collision_gripper_4c2_base_link' in c['geoms'] for c in found))
                self.assertFalse(any('gripper_4c2_r_contact' in c['geoms'] or
                                     'gripper_4c2_l_contact' in c['geoms'] for c in found))
            finally:
                env.close()


class StepMountTests(unittest.TestCase):
    def test_front_assembly_clocks_bracket_and_camera_together(self):
        old = ET.fromstring(build_xml(wrist_camera_profile='realsense_d435i_step'))
        front = ET.fromstring(build_xml(wrist_camera_profile=FRONT_PROFILE))
        mount = front.find('.//body[@name="realsense_mount"]')
        self.assertIsNotNone(mount.get('quat'))
        # All CAD-relative transforms, gripper pose, optics and collisions are
        # identical. Only the complete mount's flange clocking changes.
        mount.attrib.pop('quat')
        self.assertEqual(ET.tostring(old), ET.tostring(front))

        model = mj.MjModel.from_xml_string(build_xml(wrist_camera_profile=FRONT_PROFILE))
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        cam = model.camera('robot0_eye_in_hand').id
        a = model.geom('gripper_4c2_r_contact').id
        b = model.geom('gripper_4c2_l_contact').id
        jaw_axis = data.geom_xpos[a]-data.geom_xpos[b]
        jaw_axis /= np.linalg.norm(jaw_axis)
        image_right = data.cam_xmat[cam].reshape(3,3)[:,0]
        self.assertGreater(abs(float(jaw_axis @ image_right)), .999)
        from autoarm.config import load
        self.assertEqual(load(Path(__file__).resolve().parents[1] /
                              'configs/tcb710_realsense_fast.json')['simulation']
                         ['wrist_camera_profile'], FRONT_PROFILE)

    def test_rigid_camera_pose_and_plate_thickness_match_cad_datums(self):
        root = ET.fromstring(build_xml(wrist_camera_profile='realsense_d435i_step'))
        d = datums()
        mount = root.find('.//body[@name="realsense_mount"]')
        self.assertAlmostEqual(float(mount.get('pos').split()[2]), FLANGE_FACE_Z)
        base = root.find('.//body[@name="gripper_4c2_base_link"]')
        self.assertAlmostEqual(float(base.get('pos').split()[2]), FLANGE_FACE_Z+.005)
        cam = mount.find('camera')
        np.testing.assert_allclose(np.fromstring(cam.get('pos'), sep=' '),
                                   d['rgb_camera_pos_mount_m'], atol=1e-12)
        axes = np.fromstring(cam.get('xyaxes'), sep=' ').reshape(2,3)
        np.testing.assert_allclose(-np.cross(*axes), d['camera_forward_mount'], atol=1e-11)
        self.assertAlmostEqual(d['camera_rear_screw_spacing_m'], .045)
        self.assertEqual(d['step_feature_ids']['camera_mount_face'], 121)
        self.assertAlmostEqual(d['camera_plate_thickness_m'], .004)
        np.testing.assert_allclose(d['rgb_camera_pos_mount_m'],
                                   [-.00246543279725549, -.07172481787446268,
                                    .02172702123215815], atol=1e-12)
        # The new case/bracket participate in environment contact.
        for name in ('collision_realsense_case', 'collision_realsense_mount'):
            self.assertEqual(mount.find('geom[@name="%s"]'%name).get('contype'), '4')
        self.assertTrue((MOUNT_ROOT/'reference'/'realsense_d435i_centered714.step').is_file())


if __name__ == '__main__':
    unittest.main()
