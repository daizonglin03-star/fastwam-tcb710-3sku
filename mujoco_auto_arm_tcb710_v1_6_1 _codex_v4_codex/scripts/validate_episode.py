#!/usr/bin/env python3
"""Validate an entire recorded episode without robosuite or V-JEPA.

Example: python scripts/validate_episode.py outputs/my_run
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _verify_file_hash(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise AssertionError('SHA256 mismatch: %s' % path)


def _video_info(path):
    probe = subprocess.run([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_read_frames,width,height,codec_name', '-of', 'json', str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    streams = json.loads(probe.stdout)['streams']
    if len(streams) != 1:
        raise AssertionError('Expected one video stream: %s' % path)
    return streams[0]


def validate(root, strict_windows=False):
    root = Path(root)
    if root.is_file() and root.suffix.lower() in ('.h5', '.hdf5'):
        from autoarm.hdf5_episode import validate_episode
        result = validate_episode(root)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return result
    import cv2
    meta = json.loads((root / 'capture_manifest.json').read_text())
    w, h = int(meta['native_image_width']), int(meta['native_image_height'])
    schema = meta.get('schema')
    if schema not in ('skillwm_episode_capture_v1', 'skillwm_full_episode_v2'):
        raise AssertionError('Unexpected capture schema')
    if (w, h) != (640, 480):
        raise AssertionError('Official SkillWM capture must use native 640x480')
    arrays_path = root / meta['episode_numeric']['file']
    _verify_file_hash(arrays_path, meta['episode_numeric']['sha256'])
    with np.load(arrays_path, allow_pickle=False) as arrays:
        data = {key: arrays[key] for key in arrays.files}
    count = int(meta['frames'])
    step = data['observation_control_step']
    ts = data['observation_sim_time_s']
    pose = data['eef_pose_xyz_xyzw']
    action = data['action']
    action_step = data['action_control_step']
    start = data['action_start_sim_time_s']
    end = data['action_end_sim_time_s']
    assert count > 0, 'Episode has no images'
    assert np.array_equal(step, np.arange(count)), 'Missing/repeated observation steps'
    assert np.array_equal(data['image_frame_index'], np.arange(count))
    assert len(ts) == len(pose) == count and pose.shape == (count, 7)
    assert np.array_equal(data['external_image_sim_time_s'], ts)
    assert np.array_equal(data['wrist_image_sim_time_s'], ts)
    assert np.isfinite(ts).all() and np.isfinite(pose).all()
    assert np.all(np.diff(ts) > 0), 'Observation time not monotonic'
    assert np.all(abs(np.linalg.norm(pose[:, 3:], axis=1) - 1) <= 0.03)
    assert np.array_equal(action_step, np.arange(1, count))
    assert len(action) == len(start) == len(end) == count-1
    assert np.allclose(start, ts[:-1], atol=1e-4)
    assert np.allclose(end, ts[1:], atol=1e-4)
    assert np.isfinite(action).all()
    if 'observation_skill' in data:
        assert len(data['observation_skill']) == count
    if 'action_skill' in data:
        assert len(data['action_skill']) == count - 1
    if 'controller_reset_before_action' in data:
        resets = data['controller_reset_before_action']
        assert len(resets) == count - 1 and np.all(resets >= 0)
    if 'physics_replay' in meta:
        from autoarm.physics_trace import PhysicsTraceReader
        trace = PhysicsTraceReader(root, meta['physics_replay'], expected_count=count)
        assert np.allclose(trace.data['sim_time_s'], ts, atol=1e-6)
        assert np.array_equal(trace.data['control_step'], step)
        assert trace.data['qpos'].shape[0] == count
    if schema == 'skillwm_full_episode_v2':
        assert meta.get('episode_level_only') is True
        assert meta.get('requires_skill_segmentation') is False
        assert meta.get('save_skill_metadata') == ('observation_skill' in data)
        assert meta.get('save_skill_metadata') == ('action_skill' in data)
    # There may be tiny floating-point clock variations: a tolerance is appropriate.
    assert np.allclose(np.diff(ts), 1.0 / meta['fps'], atol=1e-3), 'Unexpected control cadence'
    if count != int(meta['control_steps']) + 1:
        raise AssertionError('Initial frame/control step count mismatch')
    for stream, spec in meta['video'].items():
        path = root / spec['file']
        _verify_file_hash(path, spec['sha256'])
        v = _video_info(path)
        vw, vh = (w, h) if stream != 'full' else (2*w, h+72)
        assert v.get('codec_name') == 'hevc', (stream, v)
        assert int(v['width']) == vw and int(v['height']) == vh, (stream, v)
        assert int(v.get('nb_read_frames', -1)) == count, (stream, v, count)
    if schema == 'skillwm_full_episode_v2':
        spec = meta['lossless_rgb']
        stride = int(spec['stride_steps'])
        assert stride >= 1
        path = root / spec['index_file']
        samples = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
        actual = [int(frame['control_step']) for frame in samples]
        expected = list(range(0, count, stride))
        if spec['include_terminal'] and expected[-1] != count - 1:
            expected.append(count - 1)
        assert actual == expected, (actual[:10], expected[:10], actual[-10:], expected[-10:])
        assert len(actual) == int(spec['sampled_steps']) == int(spec['frames_per_camera'])
        assert not (root / 'keyframes' / 'windows.jsonl').exists(), 'Skill-dependent windows not allowed'
        for frame in samples:
            i = int(frame['control_step'])
            assert abs(float(frame['sim_time_s']) - float(ts[i])) < 1e-4
            for camera in ('external', 'wrist'):
                png_path = root / frame[camera+'_png']
                bgr = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
                assert bgr is not None and bgr.shape == (h, w, 3), str(png_path)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                digest = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
                assert digest == frame[camera+'_rgb_sha256'], str(png_path)
        result = {'verified': True, 'schema': schema, 'control_steps': count-1,
                  'frames_per_camera': count, 'native_resolution': [w, h],
                  'videos': sorted(meta['video']), 'episode_level_only': True,
                  'lossless_stride_steps': stride, 'lossless_steps_per_camera': len(samples),
                  'action_count': len(action), 'motion_count': len(pose),
                  'skill_metadata': bool(meta['save_skill_metadata'])}
    else:
        windows = []
        path = root / 'keyframes' / 'windows.jsonl'
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                windows.append(json.loads(line))
        assert len(windows) == int(meta['keyframe_windows'])
        incomplete = 0
        for window in windows:
            desired = window['requested_steps']
            actual = window['actual_steps']
            assert len(desired) == int(meta['clip_len'])
            assert all(desired[i+1]-desired[i] == int(meta['clip_stride'])
                       for i in range(len(desired)-1))
            assert actual == [f['control_step'] for f in window['frames']]
            assert all(x in desired for x in actual)
            assert window['complete'] == (desired == actual)
            if not window['complete']:
                incomplete += 1
            for frame in window['frames']:
                i = int(frame['control_step'])
                assert abs(float(frame['sim_time_s']) - float(ts[i])) < 1e-4
                for camera in ('external', 'wrist'):
                    png_path = root / frame[camera+'_png']
                    bgr = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
                    assert bgr is not None and bgr.shape == (h, w, 3), str(png_path)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    digest = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
                    assert digest == frame[camera+'_rgb_sha256'], str(png_path)
        if strict_windows and incomplete:
            raise AssertionError('%d incomplete windows (real frames only, intentionally unpadded)' % incomplete)
        result = {'verified': True, 'schema': schema, 'control_steps': count-1,
                  'frames_per_camera': count, 'native_resolution': [w, h],
                  'videos': sorted(meta['video']), 'window_count': len(windows),
                  'incomplete_windows': incomplete,
                  'unique_lossless_steps': int(meta['keyframe_unique_step_count'])}
    if 'physics_replay' in meta:
        result['physics_replay'] = True
        result['physics_samples'] = count
        result['physics_format'] = meta['physics_replay']['format']
        result['full_qpos_qvel_available'] = meta['physics_replay']['full_qpos_qvel_available']
    else:
        result['physics_replay'] = False
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('episode', help='HDF5 file or legacy Episode directory')
    parser.add_argument('--strict-windows', action='store_true',
                        help='Fail if any key Skill window is not fully populated')
    args = parser.parse_args()
    try:
        validate(args.episode, args.strict_windows)
    except Exception as exc:
        print('[FAIL]', str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
