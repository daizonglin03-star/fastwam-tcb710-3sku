"""Standalone, per-control-step double-view video and audit logs."""
from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path
import time

import numpy as np
from .sim_env import get_rgb, get_can_pos, get_eef_pose, can_is_grasped, can_in_bin


def _json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError("Not JSON serializable: %s" % type(x).__name__)


def atomic_json(path, obj):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False,
                              default=_json_default) + "\n", encoding="utf-8")
    tmp.replace(p)


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class EpisodeRecorder:
    def __init__(self, output_dir, *, fps=20, enabled=True, hold_frames=10,
                 recording=None, camera_width=384, camera_height=384, robot='TCB710'):
        self.root = Path(output_dir).expanduser().resolve()
        if self.root.exists():
            raise FileExistsError("Output directory already exists; refuse overwrite: %s" % self.root)
        self.root.mkdir(parents=True)
        self.robot = robot
        self.fps = int(fps)
        self.enabled = bool(enabled)
        self.hold_frames = int(hold_frames)
        self.frames = 0
        self.capture_mode = bool(recording and recording.get("mode") in ("skillwm", "episode"))
        self.episode_only = bool(recording and recording.get('mode') == 'episode')
        self.save_skill_metadata = bool(recording and recording.get('save_skill_metadata', True))
        self.capture_settings = recording
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.capture = None
        self.steps = 0
        self.skill = "RESET"
        self.start_time = None
        self._writers = {}
        self._cv2 = None
        self._last = None
        self._events_f = (self.root / "events.jsonl").open("w", encoding="utf-8")
        self._timeline_f = (self.root / "frame_timeline.csv").open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._timeline_f, fieldnames=[
            "frame_index", "control_step", "sim_time_s", "skill", "eef_x", "eef_y", "eef_z",
            "eef_qx", "eef_qy", "eef_qz", "eef_qw",
            "can_x", "can_y", "can_z", "grasped", "in_bin", "wall_since_start_s"])
        self._writer.writeheader()
        self.skills = []
        self.video_info = {}
        if self.capture_mode:
            if not self.enabled:
                raise ValueError("SkillWM capture requires enabled video")
            from .capture import SkillWMCapture
            self.capture = SkillWMCapture(self.root, recording, fps=self.fps,
                                           width=self.camera_width, height=self.camera_height)
            if self.robot == 'TCB710':
                from .tcb710_control import CONTROL_LAW_VERSION
                self.capture.controller_law_version = CONTROL_LAW_VERSION
        if self.enabled:
            try:
                import cv2
            except ImportError as exc:
                raise RuntimeError("Video needs OpenCV. Install opencv-python-headless in this conda env") from exc
            self._cv2 = cv2

    def event(self, event_type, **payload):
        value = {"event": event_type, "wall_utc": time.time(), "details": payload}
        self._events_f.write(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                        default=_json_default) + "\n")
        self._events_f.flush()

    def set_skill(self, skill):
        self.skill = str(skill)

    def _info(self, obs, env, step):
        can = get_can_pos(env).astype(float)
        eef, quat = get_eef_pose(obs)
        eef = eef.astype(float)
        return {
            "frame_index": self.frames, "control_step": int(step),
            "sim_time_s": float(env.sim.data.time),
            "skill": self.skill if not self.episode_only or self.save_skill_metadata else "",
            "eef_x": float(eef[0]), "eef_y": float(eef[1]), "eef_z": float(eef[2]),
            "eef_qx": float(quat[0]), "eef_qy": float(quat[1]),
            "eef_qz": float(quat[2]), "eef_qw": float(quat[3]),
            "can_x": float(can[0]), "can_y": float(can[1]), "can_z": float(can[2]),
            "grasped": int(can_is_grasped(env)), "in_bin": int(can_in_bin(env)),
            "wall_since_start_s": float(time.perf_counter() - self.start_time),
        }

    def _make_full(self, ext, wrist, row):
        cv2 = self._cv2
        h, w = ext.shape[:2]
        full = np.zeros((h + 72, w * 2, 3), dtype=np.uint8)
        full[:h, :w] = cv2.cvtColor(ext, cv2.COLOR_RGB2BGR)
        full[:h, w:] = cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR)
        cv2.putText(full, "EXTERNAL", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(full, "WRIST", (w+10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        line = "%s   STEP %d   SIM %.2fs" % (
            row["skill"] or "EPISODE", row["control_step"], row["sim_time_s"])
        cv2.putText(full, line, (10, h+27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230,230,230), 1)
        cv2.putText(full, "%s / PickPlaceCan  |  MuJoCo simulation" % self.robot, (10, h+55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180,180,180), 1)
        return full

    def _write_frames(self, ext, wrist, row):
        if not self.enabled:
            return
        cv2 = self._cv2
        if ext.dtype != np.uint8 or wrist.dtype != np.uint8 or ext.shape != wrist.shape:
            raise ValueError("Expected synchronized uint8 RGB cameras of the same size")
        if ext.ndim != 3 or ext.shape[-1] != 3:
            raise ValueError("Expected RGB [H,W,3]")
        h, w = ext.shape[:2]
        if not self._writers:
            for name, wh in (("external", (w,h)), ("wrist",(w,h)), ("full",(w*2,h+72))):
                filepath = self.root / ("episode_%s.mp4" % name)
                writer = cv2.VideoWriter(str(filepath), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, wh)
                if not writer.isOpened():
                    raise RuntimeError("Failed to initialize mp4v OpenCV VideoWriter: %s" % filepath)
                self._writers[name] = writer
        self._writers["external"].write(cv2.cvtColor(ext, cv2.COLOR_RGB2BGR))
        self._writers["wrist"].write(cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR))
        self._writers["full"].write(self._make_full(ext, wrist, row))
        self.frames += 1
        self._last = (ext.copy(), wrist.copy(), row.copy())

    def start(self, obs, env):
        self.start_time = time.perf_counter()
        if self.capture is not None and hasattr(env, 'controller_law_version'):
            self.capture.controller_law_version = env.controller_law_version
        self.event("reset", time_s=float(env.sim.data.time))
        self.record(obs, env, 0)

    def record(self, obs, env, step, *, action=None, action_start_sim_time_s=None):
        if self.start_time is None:
            raise RuntimeError("start must be called first")
        row = self._info(obs, env, step)
        self.steps = int(step)
        self._writer.writerow(row)
        if self.capture_mode:
            ext, wrist = get_rgb(obs, "agentview"), get_rgb(obs, "robot0_eye_in_hand")
            full_rgb = None
            if self.capture.include_full_video:
                full_rgb = self._cv2.cvtColor(self._make_full(ext, wrist, row),
                                                 self._cv2.COLOR_BGR2RGB)
            self.capture.record(obs, env, step, self.skill, ext, wrist,
                                action=action, action_start_sim_time_s=action_start_sim_time_s,
                                full_rgb=full_rgb)
            self.frames += 1
        elif self.enabled:
            self._write_frames(get_rgb(obs, "agentview"), get_rgb(obs, "robot0_eye_in_hand"), row)
        else:
            self.frames += 1
        if step % 100 == 0:
            self._timeline_f.flush()

    def controller_reset_goal(self, after_observation_step):
        """Record IK reference resets, independent of Skill metadata."""
        if self.capture is not None:
            self.capture.controller_reset_goal(after_observation_step)

    def capture_boundary(self, skill, phase, step, sim_time_s):
        """Persist a real, unpadded history window at a Skill boundary."""
        if self.capture is not None:
            return self.capture.capture_boundary(skill, phase, control_step=step,
                                                 sim_time_s=sim_time_s)
        return None

    def finish(self, *, result=None):
        # This may also be used on exception paths; never invent missing steps.
        if self._last is not None and self.enabled and not self.capture_mode:
            ext, wrist, row = self._last
            for _ in range(self.hold_frames):
                self._write_frames(ext, wrist, row)
        capture_error = None
        if self.capture_mode:
            try:
                capture_manifest = self.capture.finish()
                self.video_info = capture_manifest["video"]
                if result is not None:
                    result["capture"] = {k: v for k, v in capture_manifest.items() if k != "video"}
            except Exception as exc:
                # Always close CSV / event files, even when FFmpeg fails.
                capture_error = exc
        for writer in self._writers.values():
            writer.release()
        self._writers.clear()
        self._timeline_f.close()
        self._events_f.close()
        if capture_error is not None:
            raise capture_error
        if self.enabled and not self.capture_mode:
            for camera in ("external", "wrist", "full"):
                p = self.root / ("episode_%s.mp4" % camera)
                cap = self._cv2.VideoCapture(str(p))
                count = 0
                while cap.isOpened():
                    ok, _ = cap.read()
                    if not ok:
                        break
                    count += 1
                cap.release()
                self.video_info[camera] = {
                    "file": p.name, "frames_recorded": self.frames, "frames_decoded": count,
                    "verified": count == self.frames, "size_bytes": p.stat().st_size,
                    "sha256": _sha256(p), "fps": self.fps,
                }
        if result is not None:
            result["video"] = self.video_info
            result["recorded_frame_count_per_stream"] = int(self.frames)
            atomic_json(self.root / "episode_summary.json", result)
        self._report(result)
        return self.video_info

    def _report(self, result):
        info = result or {}
        videos = "".join('<section><h3>%s</h3><video controls preload="metadata" width="700" src="episode_%s.mp4"></video></section>' % (html.escape(name), html.escape(name)) for name in ("full", "external", "wrist") if (self.root / ("episode_%s.mp4" % name)).exists())
        doc = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>MuJoCo Auto Arm</title>'
               '<style>body{font-family:system-ui;margin:24px;max-width:920px;background:#fafafa;color:#222}'
               'video{width:100%%;max-width:800px}pre{white-space:pre-wrap;background:white;padding:12px;border:1px solid #ddd}'
               'section{margin:18px 0}</style><body><h1>MuJoCo Robot Episode</h1>'
               '<pre>%s</pre>%s</body></html>' %
               (html.escape(json.dumps(info, indent=2, ensure_ascii=False, default=_json_default)), videos))
        (self.root / "episode_report.html").write_text(doc, encoding="utf-8")
