"""Validation and configuration for standalone MuJoCo Panda tasks."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path


DEFAULT = {
    "simulation": {
        "env_name": "PickPlaceCan",
        "robot": "TCB710",
        "controller": "IK_POSE",
        "contact_profile": "baseline",
        "gripper_collision_profile": "cad_hulls",
        "collision_guard": True,
        "arm_motion_profile": "legacy",
        "wrist_camera_profile": "legacy",
        "external_camera_profile": "legacy",
        "object_scene": "products",
        "environment_profile": "legacy",
        "seed": 20261020,
        "control_hz": 20,
        "camera_size": 384,
        "camera_width": None,
        "camera_height": None,
        "gui": False,
        "video": True,
        "max_control_steps": 3500,
        "max_wall_seconds": 300.0,
        "terminal_hold_frames": 10,
        "playback_rate": 1.0,
        "gui_hold_seconds": 3.0,
    },
    "recording": {
        "mode": "hdf5",
        "h265_crf": 26,
        "h265_preset": "veryfast",
        "include_full_video": True,
        "key_skills": ["GRASP", "LIFT", "RELEASE"],
        "clip_len": 8,
        "clip_stride": 5,
        "lossless_stride_steps": 5,
        "lossless_include_last": True,
        "save_skill_metadata": True,
        "png_compression": 3,
        "save_physics_states": True,
        "save_depth": True,
        "save_ground_truth": True
    },
    "task": {
        "type": "pick_place_can",
        "instruction": None,
        "language": "en",
        "source_xy_world": None,
        "target_xy_world": None,
        "target_offset_xy": [0.0, 0.0],
        "eef_target_xyz": None,
        "waypoints_xyz": [],
        "commands": [],
        "skills": ["APPROACH", "GRASP", "LIFT", "TRANSFER", "LOWER", "RELEASE"],
        "target_xy_tolerance_m": 0.06,
    },
    "motion": {
        "speed_scale": 1.0,
        "pos_tol": 0.012,
        "pregrasp_clearance": 0.07,
        "lift_clearance": 0.12,
        "transfer_clearance": 0.08,
        "retreat_clearance": 0.08,
        "grasp_speed_profile": "proven",
    },
}
SKILLS = tuple(DEFAULT["task"]["skills"])
TASKS = ("pick_place_can", "move_to_pose", "waypoints", "command_sequence", "live_control")


def _vector(value, n, name, nullable=False):
    if value is None and nullable:
        return
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError("%s must be a list with %d numbers" % (name, n))
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ValueError("%s must contain only finite numbers" % name)


def _merge_known(dst, user, prefix=""):
    if not isinstance(user, dict):
        raise ValueError("Expected JSON object for %s" % (prefix or "root"))
    for key, value in user.items():
        if key not in dst:
            raise ValueError("Unknown configuration key: %s%s" % (prefix, key))
        if isinstance(dst[key], dict):
            _merge_known(dst[key], value, prefix + key + ".")
        else:
            dst[key] = copy.deepcopy(value)


def validate(config):
    s, t, m = (config[k] for k in ("simulation", "task", "motion"))
    rec = config["recording"]
    rec.setdefault('save_ground_truth', True)
    t.setdefault('instruction', None)
    t.setdefault('language', 'en')
    if t['instruction'] is not None and not isinstance(t['instruction'], str):
        raise ValueError('task.instruction must be a string or null')
    if not isinstance(t['language'], str) or not t['language'].strip():
        raise ValueError('task.language must be a nonempty string')
    if s["env_name"] != "PickPlaceCan" or s["robot"] not in ("TCB710", "Panda") or s["controller"] != "IK_POSE":
        raise ValueError("Supported: PickPlaceCan/TCB710 or Panda/IK_POSE")
    from .contact_profiles import normalize_contact_profile
    profile = normalize_contact_profile(s['contact_profile'])
    from .gripper_4c2 import normalize_collision_profile
    normalize_collision_profile(s['gripper_collision_profile'])
    from .tcb710_control import motion_settings
    motion_settings(s['arm_motion_profile'])
    if type(s['collision_guard']) is not bool:
        raise ValueError('simulation.collision_guard must be boolean')
    if s['robot'] != 'TCB710' and s['arm_motion_profile'] != 'legacy':
        raise ValueError('Fast arm motion requires TCB710')
    from .gripper_4c2 import WRIST_CAMERA_PROFILES
    if s['wrist_camera_profile'] not in WRIST_CAMERA_PROFILES:
        raise ValueError('Unknown simulation.wrist_camera_profile: %r' % s['wrist_camera_profile'])
    if s['robot'] != 'TCB710' and s['wrist_camera_profile'] != 'legacy':
        raise ValueError('Wide 4C2 wrist camera requires TCB710')
    from .external_camera import EXTERNAL_CAMERA_PROFILES
    if s['external_camera_profile'] not in EXTERNAL_CAMERA_PROFILES:
        raise ValueError('Unknown simulation.external_camera_profile: %r' % s['external_camera_profile'])
    if s['robot'] != 'TCB710' and s['external_camera_profile'] != 'legacy':
        raise ValueError('Tabletop overview camera requires TCB710')
    if s['robot'] == 'Panda' and profile != 'baseline':
        raise ValueError('Custom MuJoCo contact profiles are only supported for TCB710')
    from .product_assets import OBJECT_SCENES
    if s['object_scene'] not in OBJECT_SCENES:
        raise ValueError('Unknown simulation.object_scene: %r' % s['object_scene'])
    from .dining_scene import ENVIRONMENT_PROFILES
    s.setdefault('environment_profile', 'legacy')
    if s['environment_profile'] not in ENVIRONMENT_PROFILES:
        raise ValueError('Unknown simulation.environment_profile: %r' % s['environment_profile'])
    if s['robot'] != 'TCB710' and s['environment_profile'] != 'legacy':
        raise ValueError('Room furnishing requires TCB710')
    for k in ("seed", "control_hz", "camera_size", "max_control_steps", "terminal_hold_frames"):
        if isinstance(s[k], bool) or not isinstance(s[k], int):
            raise ValueError("simulation.%s must be integer" % k)
    if s["seed"] < 0 or s["control_hz"] != 20 or not 128 <= s["camera_size"] <= 512:
        raise ValueError("Use seed>=0, control_hz=20, camera_size=128..512")
    w, h = s["camera_width"], s["camera_height"]
    if (w is None) != (h is None):
        raise ValueError("camera_width and camera_height must be set together")
    if w is not None and (type(w) is not int or type(h) is not int or
                          not 128 <= w <= 2048 or not 128 <= h <= 2048):
        raise ValueError("camera_width/height must be integers in 128..2048")
    if rec["mode"] not in ("legacy", "skillwm", "episode", "hdf5"):
        raise ValueError("recording.mode must be hdf5, legacy, skillwm or episode")
    if rec['mode'] == 'hdf5' and w is None:
        s['camera_width'], s['camera_height'] = w, h = 640, 480
    if type(rec["h265_crf"]) is not int or not 0 <= rec["h265_crf"] <= 51:
        raise ValueError("recording.h265_crf must be 0..51")
    if rec["h265_preset"] not in ("ultrafast", "superfast", "veryfast", "faster", "fast",
                                  "medium", "slow", "slower"):
        raise ValueError("Invalid recording.h265_preset")
    if type(rec["include_full_video"]) is not bool:
        raise ValueError("recording.include_full_video must be bool")
    if (not isinstance(rec["key_skills"], list) or
            any(not isinstance(x, str) or not x or len(x) > 48 for x in rec["key_skills"])):
        raise ValueError("recording.key_skills must be list of skill names")
    for field in ("clip_len", "clip_stride"):
        if type(rec[field]) is not int or not 1 <= rec[field] <= 64:
            raise ValueError("recording.%s must be integer 1..64" % field)
    if (type(rec['lossless_stride_steps']) is not int or
            not 1 <= rec['lossless_stride_steps'] <= 500):
        raise ValueError('recording.lossless_stride_steps must be integer 1..500')
    for field in ('lossless_include_last', 'save_skill_metadata', 'save_physics_states', 'save_depth', 'save_ground_truth'):
        if type(rec[field]) is not bool:
            raise ValueError('recording.%s must be bool' % field)
    if rec['mode'] == 'hdf5' and rec['save_depth'] and s['robot'] != 'TCB710':
        raise ValueError('Metric depth capture currently requires TCB710; set recording.save_depth=false for Panda')
    if type(rec["png_compression"]) is not int or not 0 <= rec["png_compression"] <= 9:
        raise ValueError("recording.png_compression must be 0..9")
    if rec["mode"] in ("skillwm", "episode", "hdf5"):
        if not s["video"]:
            raise ValueError("Episode capture requires simulation.video=True")
        if (w, h) != (640, 480):
            raise ValueError("Episode capture requires native 640x480 cameras, set camera_width=640 camera_height=480")
    if not 1 <= s["max_control_steps"] <= 100000 or not 0 <= s["terminal_hold_frames"] <= 100:
        raise ValueError("Invalid max_control_steps or terminal_hold_frames")
    if not isinstance(s["gui"], bool) or not isinstance(s["video"], bool):
        raise ValueError("simulation.gui and video must be booleans")
    gh = s["gui_hold_seconds"]
    if isinstance(gh, bool) or not isinstance(gh, (int, float)) or not math.isfinite(gh) or not 0 <= gh <= 60:
        raise ValueError("simulation.gui_hold_seconds must be 0..60")
    rate = s["playback_rate"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 <= rate <= 5:
        raise ValueError("simulation.playback_rate must be 0..5, 0 means maximum speed")
    w = s["max_wall_seconds"]
    if isinstance(w, bool) or not isinstance(w, (float, int)) or not math.isfinite(w) or not 10 <= w <= 86400:
        raise ValueError("simulation.max_wall_seconds must be 10..86400")
    if t["type"] not in TASKS:
        raise ValueError("task.type must be one of %s" % str(TASKS))
    _vector(t["source_xy_world"], 2, "task.source_xy_world", True)
    _vector(t["target_xy_world"], 2, "task.target_xy_world", True)
    _vector(t["target_offset_xy"], 2, "task.target_offset_xy")
    _vector(t["eef_target_xyz"], 3, "task.eef_target_xyz", True)
    if not isinstance(t["waypoints_xyz"], list) or len(t["waypoints_xyz"]) > 32:
        raise ValueError("waypoints_xyz must be a list with at most 32 points")
    for idx, waypoint in enumerate(t["waypoints_xyz"]):
        _vector(waypoint, 3, "task.waypoints_xyz[%d]" % idx)
    from .commands import validate_commands
    t["commands"] = validate_commands(t["commands"], allow_empty=t["type"] != "command_sequence")
    if t["type"] == "move_to_pose" and t["eef_target_xyz"] is None:
        raise ValueError("move_to_pose requires task.eef_target_xyz")
    if t["type"] == "waypoints" and not t["waypoints_xyz"]:
        raise ValueError("waypoints requires task.waypoints_xyz")
    if t["target_xy_world"] is not None and any(abs(float(v)) > 1e-9 for v in t["target_offset_xy"]):
        raise ValueError("Do not set both target_xy_world and target_offset_xy")
    if not isinstance(t["skills"], list) or any(k not in SKILLS for k in t["skills"]):
        raise ValueError("task.skills must contain only valid Skill names")
    if len(set(t["skills"])) != len(t["skills"]):
        raise ValueError("task.skills must not contain duplicates")
    if t["type"] == "pick_place_can" and (
            not t["skills"] or t["skills"] != list(SKILLS)[:len(t["skills"])]):
        raise ValueError("pick_place_can task.skills must be a prefix of %s" % str(SKILLS))
    xytol = t["target_xy_tolerance_m"]
    if not isinstance(xytol, (float, int)) or not math.isfinite(xytol) or not 0.015 <= xytol <= 0.15:
        raise ValueError("target_xy_tolerance_m must be 0.015..0.15")
    if m['grasp_speed_profile'] not in ('proven', 'adaptive'):
        raise ValueError('motion.grasp_speed_profile must be proven or adaptive')
    if s['robot'] != 'TCB710' and m['grasp_speed_profile'] != 'proven':
        raise ValueError('Adaptive grasp speed is only supported for TCB710')
    for k in m:
        if k == 'grasp_speed_profile':
            continue
        x = m[k]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError("motion.%s must be a finite number" % k)
        if k == "speed_scale":
            if not 0.1 <= x <= 1.0:
                raise ValueError("speed_scale must be 0.1..1.0; higher speeds are not validated")
        elif not 0.003 <= x <= 0.5:
            raise ValueError("motion.%s must be 0.003..0.5" % k)
    return config


def load(path=None):
    cfg = copy.deepcopy(DEFAULT)
    if path:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(str(p))
        _merge_known(cfg, json.loads(p.read_text(encoding="utf-8")))
    return validate(cfg)


def parse_numbers(text, n, name):
    try:
        vec = [float(x.strip()) for x in text.split(",")]
    except ValueError as exc:
        raise ValueError("%s must be comma separated numbers" % name) from exc
    _vector(vec, n, name)
    return vec


def parse_waypoints(text):
    result = [parse_numbers(x.strip(), 3, "waypoint") for x in text.split(";") if x.strip()]
    if not result or len(result) > 32:
        raise ValueError("Expected 1..32 waypoints in x,y,z;x,y,z format")
    return result


def apply_args(cfg, args):
    s, t, m = cfg["simulation"], cfg["task"], cfg["motion"]
    if getattr(args, "robot", None) is not None:
        s["robot"] = args.robot
    if getattr(args, "gui", False):
        s["gui"] = True
    if getattr(args, "headless", False):
        s["gui"] = False
    if getattr(args, "no_video", False):
        s["video"] = False
    for name in ("seed", "max_control_steps"):
        value = getattr(args, name, None)
        if value is not None:
            s[name] = value
    if getattr(args, "gui_hold_seconds", None) is not None:
        s["gui_hold_seconds"] = args.gui_hold_seconds
    if getattr(args, "contact_profile", None) is not None:
        s["contact_profile"] = args.contact_profile
    if getattr(args, "playback_rate", None) is not None:
        s["playback_rate"] = args.playback_rate
    if getattr(args, "camera_size", None) is not None:
        s["camera_size"] = args.camera_size
    for key in ("camera_width", "camera_height"):
        if getattr(args, key, None) is not None:
            s[key] = getattr(args, key)
    if getattr(args, "recording_mode", None) is not None:
        cfg["recording"]["mode"] = args.recording_mode
    if getattr(args, "h265_crf", None) is not None:
        cfg["recording"]["h265_crf"] = args.h265_crf
    if getattr(args, "lossless_stride_steps", None) is not None:
        cfg["recording"]["lossless_stride_steps"] = args.lossless_stride_steps
    if getattr(args, "max_wall_seconds", None) is not None:
        s["max_wall_seconds"] = args.max_wall_seconds
    if getattr(args, "task", None) is not None:
        t["type"] = args.task
    if getattr(args, "source_xy", None) is not None:
        t["source_xy_world"] = parse_numbers(args.source_xy, 2, "--source-xy")
    if getattr(args, "target_xy", None) is not None:
        t["target_xy_world"] = parse_numbers(args.target_xy, 2, "--target-xy")
        t["target_offset_xy"] = [0.0, 0.0]
    if getattr(args, "target_offset", None) is not None:
        t["target_offset_xy"] = parse_numbers(args.target_offset, 2, "--target-offset")
        t["target_xy_world"] = None
    if getattr(args, "eef_target", None) is not None:
        t["eef_target_xyz"] = parse_numbers(args.eef_target, 3, "--eef-target")
    if getattr(args, "waypoints", None) is not None:
        t["waypoints_xyz"] = parse_waypoints(args.waypoints)
    if getattr(args, "commands_file", None) is not None:
        from .commands import read_commands_file
        t["commands"] = read_commands_file(args.commands_file)
        t["type"] = "command_sequence"
    if getattr(args, "speed", None) is not None:
        m["speed_scale"] = args.speed
    return validate(cfg)
