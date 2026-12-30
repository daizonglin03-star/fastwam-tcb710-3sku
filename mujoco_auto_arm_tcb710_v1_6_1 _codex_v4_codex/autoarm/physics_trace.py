"""Physics state snapshots for task-level MuJoCo replay.

A complete trace stores simulator state at *every* observation, including the
initial state after configuring the world. This is separate from video and is
not segmented by Skill. State-mode playback restores these samples into a real
MuJoCo simulator without rerunning the controller; action-mode playback
actually steps the physics engine and measures divergence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def model_signature(sim):
    """Compare geometry/layout before accepting a recorded state."""
    model = getattr(sim, 'model', None)
    info = {}
    for key in ('nq', 'nv', 'na', 'nu', 'nbody', 'ngeom', 'nsite', 'nmocap'):
        value = getattr(model, key, None)
        if value is not None:
            info[key] = int(value)
    get_xml = getattr(model, 'get_xml', None)
    if callable(get_xml):
        try:
            info['model_xml_sha256'] = hashlib.sha256(get_xml().encode('utf-8')).hexdigest()
        except (AttributeError, TypeError, ValueError):
            pass
    return info


def _get(sim, name):
    value = getattr(sim.data, name, None)
    if value is None:
        return np.zeros((0,), dtype=np.float64)
    return np.asarray(value, dtype=np.float64).copy()


class PhysicsTraceRecorder:
    """Keep compact numeric MuJoCo state per 20Hz control step (not RGB)."""

    FIELDS = ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat',
              'userdata', 'qacc_warmstart', 'qfrc_applied', 'xfrc_applied')

    def __init__(self):
        self.rows = {field: [] for field in self.FIELDS}
        self.flat = []
        self.kind = None
        self.signature = None
        self.steps = []
        self.times = []

    def append(self, sim, step, stamp):
        step = int(step)
        stamp = float(stamp)
        if step != len(self.steps):
            raise ValueError('Physics trace must have consecutive control steps')
        if abs(float(sim.data.time) - stamp) > 1e-6:
            raise ValueError('Physics state time differs from recorded image time')
        kind = 'arrays'
        flat = None
        if (callable(getattr(sim, 'get_state', None)) and
                callable(getattr(sim, 'set_state_from_flattened', None))):
            state = sim.get_state()
            if hasattr(state, 'flatten'):
                flat = np.asarray(state.flatten(), dtype=np.float64).reshape(-1).copy()
                kind = 'flat'
        if self.kind is None:
            self.kind = kind
            self.signature = model_signature(sim)
        elif self.kind != kind:
            raise RuntimeError('MuJoCo physics snapshot method changed during Episode')
        if kind == 'flat':
            if not np.all(np.isfinite(flat)):
                raise RuntimeError('MuJoCo flattened state contains NaN/Inf')
            self.flat.append(flat)
        for field in self.FIELDS:
            array = _get(sim, field)
            if not np.all(np.isfinite(array)):
                raise RuntimeError('MuJoCo physics field %s contains NaN/Inf at step %d' % (field, step))
            if self.rows[field] and self.rows[field][0].shape != array.shape:
                raise ValueError('Physics state %s shape changed at step %d' % (field, step))
            self.rows[field].append(array)
        self.steps.append(step)
        self.times.append(stamp)

    def save(self, root):
        if not self.steps:
            raise RuntimeError('Cannot save an empty physics trace')
        root = Path(root)
        path = root / 'physics_states.npz'
        tmp = root / 'physics_states.npz.tmp'
        arrays = {
            'control_step': np.asarray(self.steps, dtype=np.int64),
            'sim_time_s': np.asarray(self.times, dtype=np.float64),
        }
        arrays.update({field: np.stack(values) for field, values in self.rows.items()})
        if self.kind == 'flat':
            arrays['state_flat'] = np.stack(self.flat)
        with tmp.open('wb') as out:
            np.savez_compressed(out, **arrays)
        tmp.replace(path)
        return {
            'file': path.name,
            'sha256': file_sha256(path),
            'bytes': path.stat().st_size,
            'format': 'mujoco_flattened_state' if self.kind == 'flat' else 'mujoco_arrays',
            'state_samples': len(self.steps),
            'model_signature': self.signature,
            'array_shapes': {k: list(v.shape[1:]) for k, v in arrays.items() if k != 'state_flat'},
            'full_qpos_qvel_available': bool(arrays['qpos'].shape[1] and arrays['qvel'].shape[1]),
        }


class PhysicsTraceReader:
    def __init__(self, episode_dir, metadata, *, expected_count=None):
        root = Path(episode_dir)
        file = root / metadata['file']
        if not file.is_file():
            raise FileNotFoundError('Missing physics state trace: %s' % file)
        if file_sha256(file) != metadata['sha256']:
            raise RuntimeError('Physics state checksum mismatch: %s' % file)
        with np.load(file, allow_pickle=False) as data:
            self.data = {k: np.asarray(data[k]).copy() for k in data.files}
        self.metadata = metadata
        self.count = len(self.data['sim_time_s'])
        if expected_count is not None and self.count != expected_count:
            raise ValueError('Physics samples (%d) != Episode observations (%d)' %
                             (self.count, expected_count))
        if not np.array_equal(self.data['control_step'], np.arange(self.count)):
            raise ValueError('Physics trace has skipped/nonsequential steps')
        if self.metadata['format'] == 'mujoco_flattened_state' and 'state_flat' not in self.data:
            raise ValueError('Missing flattened MuJoCo state')
        if self.metadata['format'] not in ('mujoco_flattened_state', 'mujoco_arrays'):
            raise ValueError('Unrecognized physics trace format')

    def check_model(self, sim, allow_mismatch=False):
        expected = self.metadata.get('model_signature', {})
        found = model_signature(sim)
        mismatches = {key: (value, found.get(key)) for key, value in expected.items()
                      if key in found and value != found[key]}
        if mismatches and not allow_mismatch:
            raise RuntimeError('MuJoCo scene/model changed since capture: %s. '
                               'Use the same robosuite/asset versions. '
                               '--allow-model-mismatch only for explicit diagnostics.' % mismatches)
        for field in ('qpos', 'qvel', 'act'):
            target = getattr(sim.data, field, None)
            target_shape = np.asarray(target).shape if target is not None else (0,)
            if self.data[field].shape[1:] != target_shape:
                raise RuntimeError('MuJoCo %s dimensions changed: stored %s, current %s' %
                                   (field, self.data[field].shape[1:], () if target is None else np.asarray(target).shape))
        return mismatches

    def restore(self, sim, index):
        if not 0 <= index < self.count:
            raise IndexError('Replay state index out of bounds: %d' % index)
        if self.metadata['format'] == 'mujoco_flattened_state':
            sim.set_state_from_flattened(self.data['state_flat'][index].copy())
        else:
            for field in ('qpos', 'qvel', 'act'):
                saved = self.data[field][index]
                current = getattr(sim.data, field, None)
                if current is None and saved.size:
                    raise RuntimeError('Simulator missing state variable %s' % field)
                if current is not None:
                    current[:] = saved
            sim.data.time = float(self.data['sim_time_s'][index])
        # Some versions of MuJoCo omit mocap/ctrl/userdata from flattened state.
        for field in ('ctrl', 'mocap_pos', 'mocap_quat', 'userdata', 'qacc_warmstart',
                      'qfrc_applied', 'xfrc_applied'):
            current = getattr(sim.data, field, None)
            saved = self.data[field][index]
            if current is not None and np.asarray(current).shape == saved.shape:
                current[:] = saved
        sim.forward()
        if abs(float(sim.data.time) - float(self.data['sim_time_s'][index])) > 1e-5:
            raise RuntimeError('Restored simulation time differs from recorded time')

