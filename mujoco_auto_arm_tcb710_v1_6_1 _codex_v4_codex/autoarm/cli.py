"""CLI front-end with offline validation and real MuJoCo task execution."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from .config import DEFAULT, load, apply_args

ROOT = Path(__file__).resolve().parents[1]


def create_parser():
    parser = argparse.ArgumentParser(description="MuJoCo TCB710 auto-arm + original Panda compatibility")
    sub = parser.add_subparsers(dest="command")
    for name in ("plan", "run", "doctor", "live"):
        p = sub.add_parser(name, help={"plan":"Validate and print task configuration without starting MuJoCo",
                                        "run":"Start MuJoCo robot and execute the task",
                                        "doctor":"Check installed simulator dependencies",
                                        "live":"Open MuJoCo and accept interactive Cartesian / gripper commands"}[name])
        p.add_argument("--config", default=str(ROOT / "configs" / "default.json"))
        p.add_argument("--task", choices=("pick_place_can", "move_to_pose", "waypoints", "command_sequence", "live_control"))
        p.add_argument("--seed", type=int)
        p.add_argument("--robot", choices=('TCB710','Panda'), help='Select robot backend')
        p.add_argument('--contact-profile', choices=('baseline', 'elliptic5', 'elliptic5_noslip2'),
                       help='Reproducible 4C2 solver A/B profile, saved for Replay')
        p.add_argument("--gui", action="store_true", help="Open live MuJoCo/robosuite window")
        p.add_argument("--headless", action="store_true")
        p.add_argument("--no-video", action="store_true")
        p.add_argument("--speed", type=float, help="IK target speed scale (0.1..1.0)")
        p.add_argument("--playback-rate", type=float, help="GUI timeline speed (1=realtime, 0=uncapped)")
        p.add_argument("--gui-hold-seconds", type=float)
        p.add_argument("--source-xy", help="Can source world XY, e.g. 0.02,-0.42")
        p.add_argument("--target-xy", help="Can target world XY in target bin, e.g. 0.195,0.403")
        p.add_argument("--target-offset", help="Target bin center offset XY, e.g. 0.02,-0.01")
        p.add_argument("--eef-target", help="Single EEF XYZ for move_to_pose task")
        p.add_argument("--waypoints", help="EEF XYZ waypoints x,y,z;x,y,z")
        p.add_argument("--commands-file", help="JSON list of user-defined command actions")
        p.add_argument("--max-control-steps", type=int)
        p.add_argument("--max-wall-seconds", type=float)
        p.add_argument("--camera-size", type=int)
        p.add_argument("--camera-width", type=int, help="Native renderer width")
        p.add_argument("--camera-height", type=int, help="Native renderer height")
        p.add_argument("--recording-mode", choices=("hdf5", "legacy", "skillwm", "episode"))
        p.add_argument("--h265-crf", type=int)
        p.add_argument("--lossless-stride-steps", type=int,
                       help="For Episode capture, save lossless RGB every N control steps")
        if name in ("run", "live"):
            p.add_argument("--output", help="New HDF5 file (legacy modes: directory); must not exist")
        if name == "doctor":
            p.add_argument("--probe", action="store_true", help="Actually create/reset MuJoCo env")
    replay = sub.add_parser('replay', help='Reconstruct an Episode inside a live MuJoCo simulator')
    replay.add_argument('--episode', required=True, help='HDF5 episode file or legacy Episode directory')
    replay.add_argument('--mode', choices=('state', 'actions'), default='state',
                        help='state = saved physics states; actions = rollout from historical saved actions')
    replay.add_argument('--gui', action='store_true', help='Display live MuJoCo 3D scene')
    replay.add_argument('--headless', action='store_true', help='Run replay verification without window')
    replay.add_argument('--playback-rate', type=float, default=1.0,
                        help='GUI replay speed, 1=real time, 2=double speed')
    replay.add_argument('--hold-at-end', action='store_true',
                        help='Keep GUI open at last frame until quit; allows rewind/seek')
    replay.add_argument('--pause-at-start', action='store_true',
                        help='Wait for resume/next/seek controls on stdin')
    replay.add_argument('--start-step', type=int, default=0)
    replay.add_argument('--end-step', type=int)
    replay.add_argument('--tolerance-mm', type=float, default=2.0,
                        help='EEF/object position deviation threshold in millimeters')
    replay.add_argument('--allow-model-mismatch', action='store_true',
                        help='Unsafe diagnostic override for scene hash difference')
    replay.add_argument('--output', help='New Replay report directory; never overwrites Episode')
    view = sub.add_parser('view', help='Play two RGB or depth streams directly from one HDF5 file')
    view.add_argument('--episode', required=True, help='HDF5 episode file')
    view.add_argument('--playback-rate', type=float, default=1.0)
    view.add_argument('--depth', action='store_true', help='Display saved metric depth streams')
    view.add_argument('--gui', action='store_true', help=argparse.SUPPRESS)
    view.add_argument('--headless', action='store_true', help='Validate the file without opening a player')
    return parser


def doctor(cfg, probe=False):
    import numpy as np
    print("[DOCTOR] Python:", sys.executable)
    print("[DOCTOR] Numpy:", np.__version__)
    if cfg["simulation"]["gui"]:
        print("[DOCTOR] DISPLAY:", os.environ.get("DISPLAY", "(unset)"))
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            print("[WARN] No desktop display detected; --gui may fail (SSH needs X forwarding)")
    robot = cfg['simulation']['robot']
    if cfg['recording']['mode'] == 'hdf5':
        import h5py
        print('[DOCTOR] HDF5:', h5py.__version__)
    if robot == 'TCB710':
        try:
            import mujoco
            from .tcb710_model import build_xml, JOINT_NAMES
            import xml.etree.ElementTree as ET
            xml = build_xml(contact_profile=cfg['simulation']['contact_profile'],
                            object_scene=cfg['simulation']['object_scene'],
                            environment_profile=cfg['simulation']['environment_profile'],
                            gripper_collision_profile=cfg['simulation']['gripper_collision_profile'],
                            external_camera_profile=cfg['simulation']['external_camera_profile'],
                            wrist_camera_profile=cfg['simulation'].get('wrist_camera_profile', 'legacy'))
            print('[DOCTOR] TCB710 contact solver profile:',cfg['simulation']['contact_profile'])
            print('[DOCTOR] 4C2 collision profile:',cfg['simulation']['gripper_collision_profile'])
            print('[DOCTOR] 4C2 wrist camera profile:',cfg['simulation'].get('wrist_camera_profile', 'legacy'))
            print('[DOCTOR] External camera profile:',cfg['simulation']['external_camera_profile'])
            ET.fromstring(xml)
            from .gripper_4c2 import ALL_JOINTS, FOLLOWER_JOINTS
            print('[DOCTOR] TCB710 MJCF: generated, %d arm joints + 4C2 (%d hinges, %d mimics)' %
                  (len(JOINT_NAMES), len(ALL_JOINTS), len(FOLLOWER_JOINTS)))
            print('[DOCTOR] native mujoco:', getattr(mujoco, '__version__', 'installed'))
        except Exception as exc:
            print('[FAIL] TCB710 native MuJoCo or MJCF:', type(exc).__name__, exc)
            return False
    else:
        try:
            import robosuite
            print('[DOCTOR] robosuite:', getattr(robosuite, '__version__', 'installed'))
            from robosuite.controllers import load_controller_config
            load_controller_config(default_controller='IK_POSE')
            print('[DOCTOR] Panda legacy IK_POSE: available')
        except Exception as exc:
            print('[FAIL] Panda robosuite/IK_POSE:', type(exc).__name__, exc)
            return False
    if cfg["recording"]["mode"] in ("skillwm", "episode"):
        try:
            from .capture import probe_hevc_tools
            ffmpeg, ffprobe, _ = probe_hevc_tools()
            print("[DOCTOR] HEVC encoder:", ffmpeg, "| probe:", ffprobe)
        except Exception as exc:
            print("[FAIL] HEVC unavailable:", type(exc).__name__, exc)
            return False
    if cfg["simulation"]["video"]:
        try:
            import cv2
            print("[DOCTOR] OpenCV:", cv2.__version__)
        except Exception as exc:
            print("[FAIL] Video enabled but OpenCV import failed:", exc)
            return False
    if probe:
        from .sim_env import make_env
        env = None
        try:
            env = make_env(render=cfg["simulation"]["gui"],
                           image_size=cfg["simulation"]["camera_size"],
                           camera_width=cfg["simulation"]["camera_width"],
                           camera_height=cfg["simulation"]["camera_height"],
                           controller=cfg["simulation"]["controller"],
                           robot=cfg["simulation"]["robot"],
                           contact_profile=cfg["simulation"]["contact_profile"],
                           gripper_collision_profile=cfg['simulation']['gripper_collision_profile'],
                           arm_motion_profile=cfg['simulation']['arm_motion_profile'],
                           collision_guard=cfg['simulation']['collision_guard'],
                           object_scene=cfg['simulation']['object_scene'],
                           **({'environment_profile': cfg['simulation']['environment_profile']}
                              if cfg['simulation']['environment_profile'] != 'legacy' else {}),
                           **({'external_camera_profile': cfg['simulation']['external_camera_profile']}
                              if cfg['simulation'].get('external_camera_profile', 'legacy') != 'legacy' else {}),
                           **({'wrist_camera_profile': cfg['simulation']['wrist_camera_profile']}
                              if cfg['simulation'].get('wrist_camera_profile', 'legacy') != 'legacy' else {}))
            obs = env.reset()
            required = ["robot0_eef_pos", "robot0_eef_quat", "agentview_image", "robot0_eye_in_hand_image"]
            missing = [k for k in required if k not in obs]
            if missing:
                raise RuntimeError("Required camera/pose observations missing: %s" % missing)
            if cfg["recording"]["mode"] in ("skillwm", "episode"):
                for key in ("agentview_image", "robot0_eye_in_hand_image"):
                    if list(obs[key].shape) != [480, 640, 3]:
                        raise RuntimeError("Camera not native 640x480: %s=%s" %
                                           (key, obs[key].shape))
            c = env.robots[0].controller
            if not all(hasattr(c, a) for a in ("reset_goal", "reference_target_pos")):
                raise RuntimeError("Legacy IK_POSE API incompatible: reset_goal/reference_target_pos missing")
            if robot == 'TCB710':
                from .gripper_4c2 import MASTER_JOINT, GRIPPER_ACTUATOR
                if int(env.model.nu) != 8:
                    raise RuntimeError('TCB710 + 4C2 must contain 7 arm torque motors and 1 gripper drive')
                if env.mj.mj_name2id(env.model,env.mj.mjtObj.mjOBJ_JOINT,MASTER_JOINT) < 0:
                    raise RuntimeError('Missing the authentic 4C2 master gripper joint')
                if env.mj.mj_name2id(env.model,env.mj.mjtObj.mjOBJ_ACTUATOR,GRIPPER_ACTUATOR) != 7:
                    raise RuntimeError('4C2 gripper actuator order invalid; arm controls must be indices 0..6')
                print('[DOCTOR] 4C2 physical joints and actuator: PASS')
                # A reset-only probe missed v1.6.1's missing MjData.qM API;
                # test one real IK action before starting a recording.
                obs1, _, _, _ = env.step(np.zeros(7, dtype=np.float64))
                if not np.all(np.isfinite(obs1['robot0_eef_pos'])):
                    raise RuntimeError('TCB710 first-action pose is invalid')
                if not float(env.sim.data.time) > 0.0:
                    raise RuntimeError('TCB710 control action did not advance MuJoCo time')
                print('[DOCTOR] TCB710 first control action: PASS')
            print("[DOCTOR] Real MuJoCo reset: PASS", {k: list(obs[k].shape) for k in required})
        except Exception as exc:
            print("[FAIL] Real MuJoCo reset:", type(exc).__name__, exc)
            traceback.print_exc()
            return False
        finally:
            if env is not None:
                env.close()
    print("[DOCTOR] PASS%s" % (" (real MuJoCo reset performed)" if probe else " (imports only)"))
    return True


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.gui and args.headless:
        parser.error("--gui and --headless cannot be combined")
    try:
        if args.command == 'view':
            if args.headless:
                from .hdf5_episode import validate_episode
                print(json.dumps(validate_episode(args.episode), ensure_ascii=False, indent=2))
            else:
                from .hdf5_viewer import play
                play(args.episode, rate=args.playback_rate, depth=args.depth)
            return 0
        if args.command == 'replay':
            from .replay import replay
            report = replay(args.episode, mode=args.mode, gui=args.gui and not args.headless,
                            rate=args.playback_rate, start_paused=args.pause_at_start,
                            start_step=args.start_step, end_step=args.end_step,
                            tolerance_mm=args.tolerance_mm, output=args.output,
                            allow_model_mismatch=args.allow_model_mismatch,
                            hold_at_end=args.hold_at_end)
            return 0 if (report['status'] == 'complete' and
                         report.get('trajectory_within_tolerance', False)) else 1
        cfg = apply_args(load(args.config), args)
        if args.command == "live":
            from .config import validate
            cfg["task"]["type"] = "live_control"
            cfg = validate(cfg)
        if args.command == "plan":
            print("[PLAN] No MuJoCo runtime required; config validated")
            print(json.dumps(cfg, indent=2, ensure_ascii=False))
            return 0
        if args.command == "doctor":
            return 0 if doctor(cfg, args.probe) else 2
        if args.command in ("run", "live"):
            from .runner import run
            summary = run(cfg, args.output)
            return 0 if summary["success"] else 1
    except ModuleNotFoundError as exc:
        if exc.name != 'h5py':
            raise
        import shlex
        print("[FAIL] 当前 Python 环境缺少 h5py。请运行：\n%s -m pip install 'h5py>=3.8,<4'" %
              shlex.quote(sys.executable), file=sys.stderr)
        return 2
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print("[FAIL] %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 2
    return 0
