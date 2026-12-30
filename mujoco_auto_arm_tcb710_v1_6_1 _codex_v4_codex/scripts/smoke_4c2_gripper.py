#!/usr/bin/env python3
"""Real MuJoCo smoke: URDF 4C2 opens/closes, both RGB cameras render.

This test checks control integration, NOT grasp task success or calibration.
Requires the user-supplied TCB710 + 4C2 model and native mujoco runtime.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from autoarm.tcb710_env import TCB710Env
from autoarm.gripper_4c2 import (MASTER_JOINT, GRIPPER_OPEN, GRIPPER_CLOSED,
                                 FINGER_CONTACT_NAMES)


def test_motion(steps=25,width=640,height=480):
    env=TCB710Env(render=False,camera_width=width,camera_height=height)
    try:
        obs=env.reset()
        assert obs['agentview_image'].shape==(height,width,3)
        assert obs['robot0_eye_in_hand_image'].shape==(height,width,3)
        mj=env.mj
        j=env._id(mj.mjtObj.mjOBJ_JOINT,MASTER_JOINT)
        a=int(env.model.jnt_qposadr[j])
        pad_ids=[env._id(mj.mjtObj.mjOBJ_GEOM,n) for n in FINGER_CONTACT_NAMES]
        def status():
            return {
                'gripper_joint_rad':float(env.data.qpos[a]),
                'pad_center_distance_m':float(np.linalg.norm(
                    env.data.geom_xpos[pad_ids[0]] - env.data.geom_xpos[pad_ids[1]])),
                'sim_time_s':float(env.data.time),
                'eef_xyz_m':np.asarray(env._eef_pose()[0]).round(5).tolist(),
            }
        initial=status()
        command=np.zeros(7,dtype=float)
        command[-1]=1.0
        for _ in range(steps):
            env.step(command)
        closed=status()
        command[-1]=-1.0
        for _ in range(steps):
            env.step(command)
        reopened=status()
        output={'status':'ok', 'arm_joint_count':7,'gripper_model':'4C2_URDF',
                'motor_actuators':int(env.model.nu),'image_wh':[width,height],
                'open_angle_rad':GRIPPER_OPEN,'closed_target_angle_rad':GRIPPER_CLOSED,
                'initial':initial,'after_close':closed,'after_reopen':reopened,
                'closing_changed_finger_distance':closed['pad_center_distance_m'] < initial['pad_center_distance_m']-0.005,
                'reopening_changed_finger_distance':reopened['pad_center_distance_m'] > closed['pad_center_distance_m']+0.005}
        if (not output['closing_changed_finger_distance'] or
            not output['reopening_changed_finger_distance']):
            output['status']='failed_gripper_motion'
        print(json.dumps(output,indent=2,ensure_ascii=False))
        return 0 if output['status']=='ok' else 1
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=25)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=480)
    args=p.parse_args()
    if not 1<=args.steps<=1000: p.error('--steps must be 1..1000')
    raise SystemExit(test_motion(args.steps,args.width,args.height))
