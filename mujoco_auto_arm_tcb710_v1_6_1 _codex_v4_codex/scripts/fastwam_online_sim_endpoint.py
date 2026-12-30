#!/usr/bin/env python3
"""Persistent TCB710 simulator endpoint for Fast-WAM closed-loop experiments.

Line-delimited JSON on stdin; responses prefixed FASTWAM_RPC: on stdout.
No model inference or training dependencies. Uses versioned stateless IK targets.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from autoarm.fastwam_action_contract import (TARGET_ACTION_SPACE,encode_target,
                                             EEF_STATE_SPACE,JOINT_STATE_SPACE)

PREFIX = "FASTWAM_RPC:"


def emit(value):
    print(PREFIX + json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def environment(cfg):
    from autoarm.sim_env import make_env
    c = cfg["simulation"]
    names = (
        "robot", "controller", "camera_width", "camera_height",
        "contact_profile", "wrist_camera_profile", "external_camera_profile",
        "gripper_collision_profile", "arm_motion_profile", "collision_guard",
        "object_scene", "environment_profile",
    )
    return make_env(render=False, **{key: c[key] for key in names})


def resize_policy_rgb(rgb,external_crop=None):
    import cv2
    if rgb.ndim!=3 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('Expected uint8 RGB camera frame')
    if external_crop is not None:
        if rgb.shape!=(480,640,3):
            raise ValueError('Native camera resolution differs from the image contract')
        x0,y0,x1,y1=external_crop
        if not (0<=x0<x1<=rgb.shape[1] and 0<=y0<y1<=rgb.shape[0]):
            raise ValueError('Camera crop outside native frame')
        rgb=rgb[y0:y1,x0:x1]
    return cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA)


def observation(env, root, n,external_crop=None):
    import cv2
    from autoarm.sim_env import get_rgb, get_can_pos
    obs = env._get_observations(force_update=True)
    paths = {}
    for key, cam in (("external", "agentview"), ("wrist", "robot0_eye_in_hand")):
        rgb = get_rgb(obs, cam)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise RuntimeError("Unexpected camera image: " + key)
        if key=='external' and external_crop is not None:
            full_path=(root/f'frame_{n:05d}_external_full.png').resolve()
            if not cv2.imwrite(str(full_path),cv2.cvtColor(resize_policy_rgb(rgb),cv2.COLOR_RGB2BGR)):
                raise RuntimeError('Failed to save full scene review image')
            paths['external_full']=str(full_path)
        scaled = resize_policy_rgb(rgb,external_crop if key=='external' else None)
        path = (root / (f"frame_{n:05d}_{key}.png")).resolve()
        if not cv2.imwrite(str(path), cv2.cvtColor(scaled, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("Failed to save image: " + str(path))
        paths[key] = str(path)
    idx = list(env._arm_qpos) + [env._gripper_joint_qpos]
    joints = np.asarray(env.data.qpos)[idx].astype(float)
    if joints.shape != (8,) or not np.isfinite(joints).all():
        raise RuntimeError("Invalid 8D measured robot joint observation")
    truth = env.get_ground_truth()
    controller = env.robots[0].controller
    reference = encode_target(controller.reference_target_pos,controller.reference_target_quat,
                              env.gripper_action_from_target(env.data.ctrl[env._gripper_motor]))
    pos,quat=env._eef_pose()
    eef_state=np.r_[encode_target(pos,quat,joints[-1]),np.asarray(truth['joint_velocity'])[-1]]
    return {
        "frame": int(n), "images": paths, "state8": joints.tolist(),
        "ik_reference7": reference.tolist(),
        "eef_state8": eef_state.tolist(),
        "eef_xyz": np.asarray(env._eef_pose()[0], dtype=float).tolist(),
        "object_xyz": np.asarray(get_can_pos(env), dtype=float).tolist(),
        # Evaluation telemetry only; never passed to the learned policy.
        "object_linear_velocity_m_s": np.asarray(truth['object/can_velocity'][:3],dtype=float).tolist(),
        "sim_time_s": float(env.sim.data.time),
        "grasped": bool(truth["contact/grasped"]),
        "in_target": bool(truth["contact/in_target"]),
        "task_success": bool(env._check_success()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tcb710_realsense_fast.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-xy", type=float, nargs=2, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--action-space", choices=(TARGET_ACTION_SPACE,), required=True)
    parser.add_argument('--state-space',choices=(EEF_STATE_SPACE,JOINT_STATE_SPACE),default=JOINT_STATE_SPACE)
    parser.add_argument('--external-crop',nargs=4,type=int,metavar=('X0','Y0','X1','Y1'))
    args = parser.parse_args()
    if not 1 <= args.max_steps <= 1000:
        parser.error("max-steps must be in 1..1000")
    args.out.mkdir(parents=True, exist_ok=False)
    from autoarm.config import load
    from autoarm.executor import configure_world
    from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter, SafetyStop
    cfg = load(args.config)
    expected = {
        "robot": "TCB710", "controller": "IK_POSE", "control_hz": 20,
        "object_scene": "products", "environment_profile": "warm_dining",
        "external_camera_profile": "tabletop_overview",
        "wrist_camera_profile": "realsense_d435i_front",
        "arm_motion_profile": "fast", "contact_profile": "elliptic5_noslip2",
    }
    for key, required in expected.items():
        if cfg["simulation"][key] != required:
            raise RuntimeError(f"Scene mismatch {key}: expected {required!r}")
    if not cfg["simulation"]["collision_guard"] or cfg["task"]["type"] != "pick_place_can":
        raise RuntimeError("Invalid task or collision guard")
    xy = np.asarray(args.source_xy, dtype=float)
    if (not np.isfinite(xy).all() or
            np.any(np.abs((xy - np.array([0.17, -0.27])) * 1000.0) > 30.001)):
        raise ValueError("Source XY outside trained +/-30mm range")
    cfg["task"]["source_xy_world"] = xy.tolist()
    env = environment(cfg)
    step = 0
    try:
        env.reset()
        scene = configure_world(env, cfg)
        # One explicit initial reset mirrors the atomic-motion startup reset.
        # No recorded HDF5 reset events are used in Policy mode.
        env.robots[0].controller.reset_goal()
        adapter = FastWAMTargetAdapter(env)
        image_preprocessing=(dict(kind='native_rgb_external_crop_v1',
            external_crop_xyxy=args.external_crop,image_size=224,source_rgb_size=[480,640])
            if args.external_crop is not None else None)
        emit({"ok": True, "initial": observation(env, args.out, step,args.external_crop),
              'image_preprocessing':image_preprocessing,
              "execute_enabled": bool(args.execute), "initial_reset": 1,
              "scene": scene, "action_space": adapter.action_space,'state_space':args.state_space})
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                cmd = json.loads(line)
                if cmd.get("op") == "close":
                    emit({"ok": True, "closed": True, "executed_steps": step})
                    break
                if cmd.get('op') == 'snapshot':
                    from autoarm.recovery_snapshot import save_snapshot
                    from autoarm.sim_env import get_can_pos
                    truth = env.get_ground_truth()
                    snapshot = save_snapshot(env, args.out / f'recovery_{step:05d}.npz',
                        dict(policy_control_step=step, source_xy=args.source_xy,
                             object_xyz=np.asarray(get_can_pos(env)).tolist(),
                             grasped=bool(truth['contact/grasped']),
                             purpose='offline expert recovery data collection'))
                    emit(dict(ok=True, snapshot=snapshot, executed_steps=step))
                    continue
                if cmd.get("op") != "step":
                    raise ValueError("Only step/close/snapshot operations are supported")
                if cmd.get("action_space") != adapter.action_space:
                    raise ValueError("Action-space handshake mismatch; command was not executed")
                if not args.execute:
                    raise RuntimeError("Execution disabled (shadow mode)")
                if step >= args.max_steps:
                    raise RuntimeError("Step limit reached")
                raw = np.asarray(cmd.get("action7"), dtype=np.float64)
                if raw.shape != (7,) or not np.isfinite(raw).all():
                    raise ValueError("Expected finite raw 7D action")
                # Full targets replace the IK reference on each action. Safety
                # rejects invalid commands before stepping; no action is skipped.
                info, report = adapter.step(raw, gripper_authorized=True,
                                            grip_distance_m=0.085)
                step += 1
                obs = observation(env, args.out, step,args.external_crop)
                obs["distance_to_object_m"] = float(np.linalg.norm(
                    np.asarray(obs["eef_xyz"]) - np.asarray(obs["object_xyz"])))
                emit({"ok": True, "step": step, "observation": obs,
                      "adapter": report,
                      "collision": bool(info.get("collision_guard", {}).get("blocked", False))})
                if report["collision"]:
                    print("[SAFETY] collision_guard blocked; session stops", file=sys.stderr, flush=True)
                    break
            except (ValueError, RuntimeError, SafetyStop) as exc:
                emit({"ok": False, "executed_steps": step, "error": str(exc),
                      "kind": type(exc).__name__})
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
