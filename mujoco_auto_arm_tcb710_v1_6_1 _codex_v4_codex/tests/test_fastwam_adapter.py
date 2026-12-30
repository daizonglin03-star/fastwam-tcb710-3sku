"""Synthetic HDF5 v3 tests; no MuJoCo, GPU or external LeRobot download."""
from pathlib import Path
import json
import numpy as np
import h5py
import pytest

from autoarm.fastwam_adapter import (
    ACTION_HORIZON, audit_hdf5, export_lerobot_v3, list_hdf5_sources,
)
from autoarm.action_normalization import CONTROLLER_ACTION_SPACE, MINMAX_ACTION_SPACE, normalize_action


def make_v3(path: Path, *, outcome: str = "success", steps: int = 34,
            task: str = "Pick up the box and place it into the bin.") -> Path:
    f = steps + 1
    height, width = 32, 40
    rng = np.random.default_rng(7)
    with h5py.File(path, "w") as h:
        h.attrs.update(schema="autoarm_hdf5_episode_v3", robot="TCB710", complete=True,
                       success=(outcome == "success"), episode_result=outcome,
                       control_hz=20, action_count=steps, action_space="normalized_relative_ik_pose")
        t = np.arange(f, dtype=np.float64) * 0.05
        h.create_dataset("motion_timestamp", data=t)
        h.create_dataset("image_timestamp", data=t)
        h.create_dataset("action_timestamp", data=np.stack([t[:-1], t[1:]], axis=1))
        h.create_dataset("action", data=rng.uniform(-0.5, 0.5, size=(steps, 7)).astype(np.float32))
        pose = np.zeros((f, 7), np.float32)
        pose[:, 3:] = [0, 0, 0, 1]
        h.create_dataset("eef_pose", data=pose)
        joint = rng.uniform(-0.2, 0.2, size=(f, 8)).astype(np.float32)
        h.create_dataset("joint", data=joint)
        g = h.require_group("task")
        g.attrs.update(instruction=task, instruction_valid=True)
        c = h.require_group("cameraColor")
        for cam in ("external", "wrist"):
            arr = rng.integers(0, 255, size=(f, height, width, 3), dtype=np.uint8)
            c.create_dataset(cam, data=arr)
    return path


class FakeWriter:
    instance = None

    @classmethod
    def create(cls, **kwargs):
        cls.instance = cls()
        cls.instance.kwargs = kwargs
        cls.instance.episodes = []
        cls.instance.current = []
        cls.instance.finalized = False
        return cls.instance

    def add_frame(self, frame):
        self.current.append(frame)

    def save_episode(self):
        self.episodes.append(self.current)
        self.current = []

    def finalize(self):
        self.finalized = True
        # The actual LeRobot writer would populate metadata and video files.
        # Make root exist so exporter can write its non-training manifest.
        Path(self.kwargs["root"]).mkdir(parents=True, exist_ok=True)


def test_audit_valid_and_window_counts(tmp_path):
    p = make_v3(tmp_path / "ok.hdf5", steps=212)
    a = audit_hdf5(p)
    assert a.observations == 213 and a.actions == 212
    assert a.raw_complete_windows == 181
    assert a.lerobot_complete_windows == 180
    assert a.instruction_valid and a.episode_result == "success"


def test_audit_bad_timestamps(tmp_path):
    p = make_v3(tmp_path / "bad.hdf5")
    with h5py.File(p, "r+") as h:
        h["action_timestamp"][0, 0] = 9.0
    with pytest.raises(ValueError, match="Action transition timestamps"):
        audit_hdf5(p)


def test_audit_fails_invalid_language(tmp_path):
    p = make_v3(tmp_path / "missing.hdf5")
    with h5py.File(p, "r+") as h:
        h["task"].attrs["instruction_valid"] = False
    with pytest.raises(ValueError, match="Missing or invalid task instruction"):
        audit_hdf5(p)


def test_audit_rejects_static_video_in_strict_mode(tmp_path):
    p = make_v3(tmp_path / "static.hdf5")
    with h5py.File(p, "r+") as h:
        h["cameraColor/external"][:] = h["cameraColor/external"][0]
    assert audit_hdf5(p).cameras_dynamic["external"] is False
    with pytest.raises(ValueError, match="low sampled motion"):
        audit_hdf5(p, reject_static=True)


def test_failure_excluded_by_default(tmp_path):
    p = make_v3(tmp_path / "failed.hdf5", outcome="observed_failure")
    with pytest.raises(ValueError, match="No eligible Episode"):
        export_lerobot_v3([p], tmp_path / "out", writer_cls=FakeWriter, image_size=32)
    assert FakeWriter.instance is None or FakeWriter.instance.finalized


def test_export_preserves_exact_action_rows_and_text(tmp_path):
    p = make_v3(tmp_path / "failed.hdf5", outcome="observed_failure")
    report = export_lerobot_v3([p], tmp_path / "out", include_failures=True,
                               writer_cls=FakeWriter, image_size=32)
    assert report["episodes_exported"] == 1
    instance = FakeWriter.instance
    assert instance.finalized and len(instance.episodes) == 1
    with h5py.File(p, "r") as h:
        for i, frame in enumerate(instance.episodes[0]):
            assert np.array_equal(frame["action"], h["action"][i])
            assert np.array_equal(frame["observation.state"], h["joint"][i])
            assert frame["observation.images.image"].shape == (32, 32, 3)
            assert frame["observation.images.wrist_image"].shape == (32, 32, 3)
            assert frame["task"] == h["task"].attrs["instruction"]
    assert len(instance.episodes[0]) == 34   # 35 original observations, 34 real actions.
    saved = json.loads((tmp_path / "out" / "fastwam_export_report.json").read_text())
    assert saved["terminal_observation_omitted_to_avoid_fabricated_action"]


def test_prevent_overwrite(tmp_path):
    p = make_v3(tmp_path / "ok.hdf5")
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        export_lerobot_v3([p], tmp_path / "out", writer_cls=FakeWriter)


def test_export_decodes_minmax_storage_without_changing_training_commands(tmp_path):
    p = make_v3(tmp_path / "minmax.hdf5")
    with h5py.File(p, 'r+') as h:
        raw = h['action'][:]
        h.attrs['action_space'] = MINMAX_ACTION_SPACE
        low, high = np.full(7, -1.), np.full(7, 1.)
        h['action'][:] = normalize_action(raw, low, high)
        h['action'].attrs.update(normalization='minmax', normalization_source='env.action_spec',
                                 minimum=low, maximum=high, feature_range=[0., 1.],
                                 clip_before_normalization=True)
        h.create_dataset('state/controller_action', data=raw).attrs.update(
            action_space=CONTROLLER_ACTION_SPACE, alignment='transition')
    export_lerobot_v3([p], tmp_path / 'out', writer_cls=FakeWriter, image_size=32)
    for i, frame in enumerate(FakeWriter.instance.episodes[0]):
        np.testing.assert_array_equal(frame['action'], raw[i])


def test_source_listing(tmp_path):
    a = make_v3(tmp_path / "a.hdf5")
    b = make_v3(tmp_path / "b.h5")
    assert list_hdf5_sources(tmp_path) == sorted([a, b])
