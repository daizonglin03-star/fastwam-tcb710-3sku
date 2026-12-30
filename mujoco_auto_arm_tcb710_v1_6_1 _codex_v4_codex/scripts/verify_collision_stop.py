#!/usr/bin/env python3
"""Deliberately drive the palm into a fixed obstacle and audit the stop.

This is a controlled negative example, not a successful pick/place Episode.
The obstacle exists in MJCF and generates real contact forces. Only the
executor's normal CollisionBlocked exception stops issuing new actions.
"""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cv2
import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoarm.collision import CollisionBlocked
from autoarm.executor import AutoExecutor
from autoarm.tcb710_env import TCB710Env
from autoarm.tcb710_model import build_xml


def verify(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = ET.fromstring(build_xml())
    ET.SubElement(root.find('worldbody'), 'geom', {
        'name': 'fixed_probe', 'type': 'box', 'pos': '0.165 0 1.10',
        'size': '0.015 0.02 0.015', 'rgba': '0.9 0.65 0.1 1'})
    xml = ET.tostring(root, encoding='unicode')
    (out/'probe_scene.xml').write_text(xml)
    action = np.array([.02, 0, 0, 0, 0, 0, -1], np.float32)
    with patch('autoarm.tcb710_env.build_xml', return_value=xml):
        env = TCB710Env(arm_motion_profile='fast')
        ex = AutoExecutor(env, playback_rate=0)
        snapshots = []
        contacts = None
        try:
            ex.reset()
            ex.begin()
            can = env.model.geom('can_geom').id
            palm = env.model.geom('collision_gripper_4c2_base_link').id
            obstacle = env.model.geom('fixed_probe').id
            initial_gap = mj.mj_geomDistance(env.model, env.data, palm, obstacle, 1, None)
            for step in range(30):
                snapshots.append(env.data.qpos.copy())
                try:
                    ex._step(action)
                except CollisionBlocked as exc:
                    contacts = exc.contacts
                    break
            snapshots.append(env.data.qpos.copy())
            if not contacts:
                raise AssertionError('Expected a real obstacle collision')
            camera = mj.MjvCamera()
            camera.lookat[:] = [.145, 0, 1.12]
            camera.distance = .35
            camera.azimuth = 115
            camera.elevation = -10
            renderer = env._renderer_get()
            renderer.update_scene(env.data, camera=camera)
            cv2.imwrite(str(out/'stopped_contact.png'),
                        cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
            result = {'expected_outcome': 'collision_blocked',
                      'obstacle_fixed_to_world': True,
                      'stop_control_step': ex.steps, 'sim_time_s': float(env.data.time),
                      'initial_palm_obstacle_gap_mm': float(initial_gap*1000),
                      'contacts': contacts, 'commanded_action': action.tolist(),
                      'qvel_at_stop_rad_s': env.data.qvel[:7].tolist(),
                      'no_pose_or_velocity_reset': True}
            saved_qpos = env.data.qpos.copy()
        finally:
            env.close()
        replay_env = TCB710Env(arm_motion_profile='fast')
        try:
            for _ in range(result['stop_control_step']):
                replay_env.step(action)
            error = float(np.max(np.abs(replay_env.data.qpos-saved_qpos)))
            result['repeat_action_max_qpos_error'] = error
            if error > 1e-10:
                raise AssertionError('Collision stop must repeat deterministically')
        finally:
            replay_env.close()
    np.savez_compressed(out/'probe_qpos.npz', qpos=np.stack(snapshots), action=action)
    (out/'collision_stop_report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    verify(parser.parse_args().out)
