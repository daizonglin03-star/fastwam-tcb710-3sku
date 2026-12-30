"""Full-episode recorder: HEVC video + optional lossless RGB snapshots.

This module does not resize or subsample camera observations. Video frames and
numeric state share the same MuJoCo control-step index. In ``episode`` mode
lossless PNGs are sampled uniformly in simulation time, without Skill labels,
*before* lossy HEVC encoding. The older ``skillwm`` boundary-window mode is
retained for compatibility with existing experiments.
"""
from __future__ import annotations

from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .sim_env import get_eef_pose
from .physics_trace import PhysicsTraceRecorder


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for data in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def probe_hevc_tools():
    """Fail *before* collecting if an installed FFmpeg cannot encode HEVC."""
    ffmpeg = shutil.which('ffmpeg')
    ffprobe = shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:
        raise RuntimeError('SkillWM recording requires ffmpeg and ffprobe on PATH')
    check = subprocess.run([ffmpeg, '-hide_banner', '-encoders'],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=20, check=True)
    if 'libx265' not in check.stdout:
        raise RuntimeError('This FFmpeg build has no libx265 encoder; install FFmpeg with libx265')
    try:
        import cv2  # needed only for lossless PNG and optional composite video
    except ImportError as exc:
        raise RuntimeError('SkillWM recording requires opencv-python-headless') from exc
    return ffmpeg, ffprobe, cv2


class HEVCStream:
    """Incrementally encode raw RGB frames with FFmpeg; do not buffer episode."""

    def __init__(self, root, camera, size, fps, crf, preset, ffmpeg):
        self.name = camera
        self.root = Path(root)
        self.path = self.root / ('episode_%s.mp4' % camera)
        self.log_path = self.root / ('ffmpeg_%s.log' % camera)
        self.width, self.height = map(int, size)
        self.frames = 0
        self._log = self.log_path.open('wb')
        # Disable giant automatic x265 thread pools: essential for headless sim.
        cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin',
               '-f', 'rawvideo', '-pixel_format', 'rgb24',
               '-video_size', '%dx%d' % (self.width, self.height),
               '-framerate', str(fps), '-i', 'pipe:0',
               '-an', '-c:v', 'libx265', '-preset', str(preset),
               '-crf', str(crf), '-pix_fmt', 'yuv420p',
               '-x265-params', 'pools=2:frame-threads=2:log-level=error',
               '-tag:v', 'hvc1', '-movflags', '+faststart', str(self.path)]
        try:
            self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL, stderr=self._log)
        except Exception:
            self._log.close()
            raise

    def write(self, rgb):
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError('%s expects original RGB uint8 [%d,%d,3], got %s/%s' % (
                self.name, self.height, self.width, rgb.shape, rgb.dtype))
        try:
            self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError('HEVC encoder failed for %s; inspect %s' % (
                self.name, self.log_path)) from exc
        self.frames += 1

    def finish(self, ffprobe):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            code = self.process.wait(timeout=300)
        except subprocess.TimeoutExpired as exc:
            self.process.kill()
            self.process.wait()
            self._log.close()
            raise RuntimeError('FFmpeg finalize timed out for %s' % self.name) from exc
        self._log.close()
        if code:
            detail = self.log_path.read_text(errors='replace')[-1200:]
            raise RuntimeError('FFmpeg HEVC %s exited %d: %s' % (self.name, code, detail))
        query = subprocess.run([
            ffprobe, '-v', 'error', '-select_streams', 'v:0', '-count_frames',
            '-show_entries', 'stream=nb_read_frames,codec_name,width,height',
            '-of', 'json', str(self.path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        if query.returncode:
            raise RuntimeError('ffprobe failure for %s: %s' % (self.path, query.stderr))
        streams = json.loads(query.stdout).get('streams', [])
        if len(streams) != 1:
            raise RuntimeError('Expected exactly one HEVC video stream in %s' % self.path)
        info = streams[0]
        decoded = int(info.get('nb_read_frames', -1))
        verified = (decoded == self.frames and info.get('codec_name') == 'hevc' and
                    int(info.get('width', -1)) == self.width and
                    int(info.get('height', -1)) == self.height)
        return {'file': self.path.name, 'codec': info.get('codec_name'),
                'width': self.width, 'height': self.height,
                'frames_recorded': self.frames, 'frames_decoded': decoded,
                'verified': verified, 'sha256': _sha256(self.path),
                'size_bytes': self.path.stat().st_size}

    def abort(self):
        if self.process.poll() is None:
            self.process.kill()
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        self.process.wait()
        if not self._log.closed:
            self._log.close()


class SkillWMCapture:
    """Stream full HEVC episodes and store lossless RGB by the chosen policy.

    Each observation at step i corresponds to a frame from the *same* env.step
    result and to EEF pose at t_i. Action row i corresponds to t_(i-1)->t_i.
    Episode mode samples every ``lossless_stride_steps`` control steps and
    optionally retains the terminal frame. It does not segment on Skill ID.
    Legacy ``skillwm`` windows contain [end-35,...,end] by default; incomplete
    windows remain incomplete. Neither mode pads by repeating frames.
    """

    def __init__(self, output_dir, config, *, fps=20, width=640, height=480):
        self.root = Path(output_dir)
        self.config = dict(config)
        self.fps = int(fps)
        self.width = int(width)
        self.height = int(height)
        self.episode_only = self.config.get('mode') == 'episode'
        self.physics_trace = (PhysicsTraceRecorder() if self.episode_only and
                              self.config.get('save_physics_states', True) else None)
        self._pending_controller_resets = 0
        self._controller_resets = []
        self.save_skill_metadata = bool(self.config.get('save_skill_metadata', True))
        self.lossless_stride = int(self.config.get('lossless_stride_steps', 5))
        self.lossless_include_last = bool(self.config.get('lossless_include_last', True))
        self.clip_len = int(self.config['clip_len'])
        self.stride = int(self.config['clip_stride'])
        self.key_skills = set(self.config['key_skills'])
        self.include_full_video = bool(self.config['include_full_video'])
        self.ffmpeg, self.ffprobe, self.cv2 = probe_hevc_tools()
        self.images = deque(maxlen=(self.clip_len - 1) * self.stride + 1)
        self._streams = {}
        self._stored_steps = set()
        self._last_observation = None
        self.windows = []
        self._step = -1
        self._observed_time = []
        self._observed_step = []
        self._observed_skill = []
        self._poses = []
        self._action_step = []
        self._action_t0 = []
        self._action_t1 = []
        self._action_values = []
        self._action_skill = []
        self.frames = 0
        if self.episode_only:
            (self.root / 'lossless_rgb' / 'external').mkdir(parents=True, exist_ok=True)
            (self.root / 'lossless_rgb' / 'wrist').mkdir(parents=True, exist_ok=True)
            self._sample_file = (self.root / 'lossless_rgb' / 'frames.jsonl').open('w', encoding='utf-8')
            self._window_file = None
        else:
            (self.root / 'keyframes' / 'external').mkdir(parents=True, exist_ok=True)
            (self.root / 'keyframes' / 'wrist').mkdir(parents=True, exist_ok=True)
            self._window_file = (self.root / 'keyframes' / 'windows.jsonl').open('w', encoding='utf-8')
            self._sample_file = None
        self._action_file = (self.root / 'actions.csv').open('w', newline='', encoding='utf-8')
        self._actions_csv = csv.writer(self._action_file)
        self._actions_csv.writerow(['control_step', 'skill', 'action_start_sim_time_s',
                                   'action_end_sim_time_s', 'action_values_json'])

    def controller_reset_goal(self, after_observation_step):
        """Save legacy IK_POSE reset boundaries for action-driven replay."""
        if self.physics_trace is not None:
            if int(after_observation_step) != self._step:
                raise RuntimeError('Controller reset must follow the latest observed step')
            self._pending_controller_resets += 1

    def _store_uniform_lossless(self, step, when, external, wrist):
        """Persist one *original* two-camera observation, exactly once."""
        if step in self._stored_steps:
            return
        record = {'control_step': int(step), 'sim_time_s': float(when)}
        for name, rgb in (('external', external), ('wrist', wrist)):
            target = self.root / 'lossless_rgb' / name / ('step_%07d.png' % step)
            bgr = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
            ok, data = self.cv2.imencode('.png', bgr,
                [self.cv2.IMWRITE_PNG_COMPRESSION, int(self.config['png_compression'])])
            if not ok:
                raise RuntimeError('PNG encoding failed for %s at step %d' % (name, step))
            target.write_bytes(data.tobytes())
            record[name + '_png'] = str(target.relative_to(self.root))
            record[name + '_rgb_sha256'] = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
        self._sample_file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        self._sample_file.flush()
        self._stored_steps.add(step)

    def _init_streams(self, full_shape=None):
        if self._streams:
            return
        for name in ('external', 'wrist'):
            self._streams[name] = HEVCStream(self.root, name,
                (self.width, self.height), self.fps,
                self.config['h265_crf'], self.config['h265_preset'], self.ffmpeg)
        if self.include_full_video:
            if full_shape is None:
                raise ValueError('Full composite video needs an image')
            h, w = full_shape[:2]
            self._streams['full'] = HEVCStream(self.root, 'full', (w, h), self.fps,
                self.config['h265_crf'], self.config['h265_preset'], self.ffmpeg)

    def record(self, obs, env, step, skill, external, wrist, *, action=None,
               action_start_sim_time_s=None, full_rgb=None):
        step = int(step)
        if step != self._step + 1:
            raise ValueError('Noncontiguous control step: got %s after %s' % (step, self._step))
        when = float(env.sim.data.time)
        if not np.isfinite(when) or (self._observed_time and when <= self._observed_time[-1]):
            raise ValueError('Observation sim time not strictly increasing at step %d' % step)
        for name, frame in (('external', external), ('wrist', wrist)):
            if frame.dtype != np.uint8 or frame.shape != (self.height, self.width, 3):
                raise ValueError('%s must be native [%d,%d,3] RGB uint8; got %s/%s' % (
                    name, self.height, self.width, frame.shape, frame.dtype))
        pos, quat = get_eef_pose(obs)
        pose = np.concatenate((pos, quat)).astype(np.float32)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError('Invalid EEF XYZ+quaternion [7] at step %d' % step)
        if abs(np.linalg.norm(pose[3:]) - 1.0) > 0.03:
            raise ValueError('EEF quaternion not normalized at step %d' % step)
        if step == 0:
            if action is not None or action_start_sim_time_s is not None:
                raise ValueError('Step 0 must be initial observation, without action')
        else:
            if action is None or action_start_sim_time_s is None:
                raise ValueError('Missing action or start time at step %d' % step)
            t0 = float(action_start_sim_time_s)
            arr = np.asarray(action, dtype=np.float32).reshape(-1)
            if not np.isfinite(arr).all() or not t0 < when:
                raise ValueError('Invalid action or sim-time interval at step %d' % step)
            if abs(t0 - self._observed_time[-1]) > 1e-4:
                raise ValueError('Action time not aligned with prior observation at step %d' % step)
            if self._action_values and len(arr) != len(self._action_values[0]):
                raise ValueError('Action dimension changed within Episode')
        if self.include_full_video and full_rgb is None:
            raise ValueError('Missing composite frame')
        self._init_streams(None if full_rgb is None else full_rgb.shape)
        self._streams['external'].write(external)
        self._streams['wrist'].write(wrist)
        if self.include_full_video:
            self._streams['full'].write(full_rgb)
        if self.physics_trace is not None:
            self.physics_trace.append(env.sim, step, when)
        # Snapshot original RGB before any lossy video decode can occur.
        if self.episode_only:
            if step % self.lossless_stride == 0:
                self._store_uniform_lossless(step, when, external, wrist)
            if self.lossless_include_last:
                self._last_observation = (step, when, external.copy(), wrist.copy())
        else:
            self.images.append((step, when, external.copy(), wrist.copy()))
        self._observed_step.append(step)
        self._observed_time.append(when)
        if self.save_skill_metadata:
            self._observed_skill.append(str(skill))
        self._poses.append(pose)
        self._step = step
        self.frames += 1
        if step:
            self._controller_resets.append(self._pending_controller_resets)
            self._pending_controller_resets = 0
            self._action_step.append(step)
            self._action_t0.append(t0)
            self._action_t1.append(when)
            self._action_values.append(arr)
            if self.save_skill_metadata:
                self._action_skill.append(str(skill))
            self._actions_csv.writerow([step, skill if self.save_skill_metadata else '',
                                        '%.9f' % t0, '%.9f' % when,
                                        json.dumps(arr.tolist(), separators=(',', ':'))])
            if step % 100 == 0:
                self._action_file.flush()

    def capture_boundary(self, skill, phase, *, control_step, sim_time_s):
        if self.episode_only:
            return None  # Episode-level capture does not depend on Skill events.
        skill = str(skill)
        if skill not in self.key_skills:
            return None
        if phase not in ('before', 'after'):
            raise ValueError('phase must be before or after')
        end_step = int(control_step)
        if end_step != self._step:
            raise ValueError('Boundary step %d != last observed step %d' % (end_step, self._step))
        if abs(float(sim_time_s) - self._observed_time[-1]) > 1e-4:
            raise ValueError('Boundary sim time does not match recorded image time')
        wanted = [end_step - (self.clip_len - 1 - i) * self.stride
                  for i in range(self.clip_len)]
        index = {step: (step, stamp, a, b) for step, stamp, a, b in self.images}
        selected = [index[step] for step in wanted if step in index]
        frame_metadata = []
        for step, timestamp, ext, wrist in selected:
            if step not in self._stored_steps:
                for name, rgb in (('external', ext), ('wrist', wrist)):
                    target = self.root / 'keyframes' / name / ('step_%07d.png' % step)
                    # cv2 PNG needs BGR input; conversion is lossless and invertible.
                    bgr = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
                    ok, png = self.cv2.imencode('.png', bgr,
                        [self.cv2.IMWRITE_PNG_COMPRESSION, int(self.config['png_compression'])])
                    if not ok:
                        raise RuntimeError('PNG encoding failed at step %d for %s' % (step, name))
                    target.write_bytes(png.tobytes())
                self._stored_steps.add(step)
            frame_metadata.append({
                'control_step': step, 'sim_time_s': timestamp,
                'external_png': 'keyframes/external/step_%07d.png' % step,
                'wrist_png': 'keyframes/wrist/step_%07d.png' % step,
                'external_rgb_sha256': hashlib.sha256(ext.tobytes()).hexdigest(),
                'wrist_rgb_sha256': hashlib.sha256(wrist.tobytes()).hexdigest(),
            })
        window = {
            'skill': skill, 'phase': phase,
            'boundary_step': end_step, 'boundary_time_s': float(sim_time_s),
            'requested_steps': wanted,
            'actual_steps': [f['control_step'] for f in frame_metadata],
            'complete': len(selected) == self.clip_len,
            'clip_len': self.clip_len, 'stride': self.stride,
            'image_shape_hwc': [self.height, self.width, 3],
            'frames': frame_metadata,
        }
        self.windows.append(window)
        self._window_file.write(json.dumps(window, ensure_ascii=False, allow_nan=False) + '\n')
        self._window_file.flush()
        return window

    def finish(self):
        """Finalize all streams, then numeric arrays; return verifiable metadata."""
        if self.episode_only and self._last_observation is not None:
            self._store_uniform_lossless(*self._last_observation)
        self._last_observation = None
        if self._sample_file is not None and not self._sample_file.closed:
            self._sample_file.close()
        if self._window_file is not None and not self._window_file.closed:
            self._window_file.close()
        if not self._action_file.closed:
            self._action_file.close()
        videos, errors = {}, []
        for name, stream in list(self._streams.items()):
            try:
                videos[name] = stream.finish(self.ffprobe)
            except Exception as exc:
                errors.append('%s: %s' % (name, exc))
                stream.abort()
        # Keep numeric arrays even if an encoder fails so timing remains auditable.
        numeric = self.root / 'episode_numeric.npz'
        tmp = numeric.with_suffix('.npz.tmp')
        # A controller/preflight failure at control step 0 leaves zero actions.
        # np.asarray([]).reshape(-1, 0) raises; record a genuine empty sequence
        # instead of inventing actions or hiding the original failure.
        action_array = (np.stack(self._action_values).astype(np.float32, copy=False)
                        if self._action_values else np.empty((0, 0), dtype=np.float32))
        arrays = {
            'eef_pose_xyz_xyzw': np.asarray(self._poses, dtype=np.float32).reshape(-1, 7),
            'observation_control_step': np.asarray(self._observed_step, dtype=np.int64),
            'image_frame_index': np.arange(self.frames, dtype=np.int64),
            'observation_sim_time_s': np.asarray(self._observed_time, dtype=np.float64),
            'external_image_sim_time_s': np.asarray(self._observed_time, dtype=np.float64),
            'wrist_image_sim_time_s': np.asarray(self._observed_time, dtype=np.float64),
            'action': action_array,
            'action_control_step': np.asarray(self._action_step, dtype=np.int64),
            'action_start_sim_time_s': np.asarray(self._action_t0, dtype=np.float64),
            'action_end_sim_time_s': np.asarray(self._action_t1, dtype=np.float64),
            'controller_reset_before_action': np.asarray(self._controller_resets, dtype=np.int16),
        }
        if self.save_skill_metadata:
            arrays['observation_skill'] = np.asarray(self._observed_skill, dtype='U48')
            arrays['action_skill'] = np.asarray(self._action_skill, dtype='U48')
        with tmp.open('wb') as file:
            np.savez_compressed(file, **arrays)
        tmp.replace(numeric)
        metadata = {
            'schema': 'skillwm_full_episode_v2' if self.episode_only else 'skillwm_episode_capture_v1',
            'format': ('H265_all_frames_plus_lossless_PNG_uniform_stride' if self.episode_only
                       else 'H265_all_frames_plus_lossless_PNG_selected_windows'),
            'capture_mode': 'episode' if self.episode_only else 'skillwm',
            'native_image_width': self.width, 'native_image_height': self.height,
            'image_resize_during_recording': False,
            'fps': self.fps, 'frames': self.frames,
            'control_steps': self._step,
            'initial_frame_included': True,
            'terminal_hold_frames_in_training_video': 0,
            'eef_pose_frame': 'world XYZ+quaternion xyzw (robot0_eef observation convention)',
            'eef_pose_columns': ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'],
            'image_alignment': 'observation frame i uses both camera images and EEF pose from same env.step',
            'action_alignment': 'action at control step i advances observation i-1 to i',
            'hevc_is_lossy': True,
            'lossless_rgb_source': 'original RGB before H265 encoding, encoded as PNG',
            'save_skill_metadata': self.save_skill_metadata,
            'controller_law_version': getattr(self, 'controller_law_version', None),
            'video': videos,
            'episode_numeric': {'file': numeric.name, 'sha256': _sha256(numeric),
                                'size_bytes': numeric.stat().st_size},
            'encoder_errors': errors,
        }
        if self.physics_trace is not None:
            metadata['physics_replay'] = self.physics_trace.save(self.root)
            metadata['physics_replay']['controller_reset_events_recorded'] = True
        if self.episode_only:
            metadata['episode_level_only'] = True
            metadata['requires_skill_segmentation'] = False
            metadata['lossless_rgb'] = {
                'index_file': 'lossless_rgb/frames.jsonl',
                'stride_steps': self.lossless_stride,
                'include_initial': True,
                'include_terminal': self.lossless_include_last,
                'sampled_steps': len(self._stored_steps),
                'frames_per_camera': len(self._stored_steps),
                'pixels_are_lossless': True,
            }
        else:
            metadata.update({
                'key_skills': list(self.config['key_skills']),
                'clip_len': self.clip_len, 'clip_stride': self.stride,
                'keyframe_windows': len(self.windows),
                'keyframe_windows_complete': sum(int(w['complete']) for w in self.windows),
                'keyframe_unique_step_count': len(self._stored_steps),
            })
        out = self.root / 'capture_manifest.json'
        out.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                       encoding='utf-8')
        if errors:
            raise RuntimeError('HEVC encoding error: ' + '; '.join(errors))
        return metadata
