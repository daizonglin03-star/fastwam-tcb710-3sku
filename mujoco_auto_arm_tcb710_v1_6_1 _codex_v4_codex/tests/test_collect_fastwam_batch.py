"""Offline regression tests for the randomized Fast-WAM HDF5 batch collector."""
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from autoarm.executor import place_can_xy
from scripts.collect_fastwam_batch import (
    audit_one, build_parser, config_and_plan, save_report, split_success,
    validate_source_xy, validate_target_xy,
)


def fake_hdf5(path, *, xy=(.17, -.27), steps=65, outcome='success', static=False):
    n = steps + 1
    rng = np.random.default_rng(43)
    times = np.arange(n, dtype=np.float64) * .05
    with h5py.File(path, 'w') as h:
        h.attrs.update(schema='autoarm_hdf5_episode_v3', robot='TCB710', complete=True,
                       success=(outcome == 'success'), episode_result=outcome,
                       control_hz=20, action_count=steps,
                       action_space='normalized_relative_ik_pose')
        h.create_dataset('motion_timestamp', data=times)
        h.create_dataset('image_timestamp', data=times)
        h.create_dataset('action_timestamp', data=np.column_stack((times[:-1], times[1:])))
        h.create_dataset('action', data=np.zeros((steps, 7), np.float32))
        eef = np.zeros((n, 7), np.float32)
        eef[:, 3:] = [0, 0, 0, 1]
        h.create_dataset('eef_pose', data=eef)
        h.create_dataset('joint', data=np.zeros((n, 8), np.float32))
        pose = eef.copy()
        pose[:, :3] = [xy[0], xy[1], .7955]
        h.create_dataset('object/can_pose', data=pose)
        inside = np.zeros(n, dtype=bool)
        inside[-24:] = outcome == 'success'
        h.create_dataset('contact/in_target', data=inside)
        h.create_dataset('contact/grasped', data=np.zeros(n, dtype=bool))
        h.create_dataset('object/can_velocity', data=np.zeros((n, 6)))
        t = h.create_group('task')
        resolved = {'source_pose_world_xyzw': pose[0].astype(float).tolist(),
                    'source_xyz_actual': pose[0, :3].astype(float).tolist(),
                    'source_xy_requested': list(xy)}
        t.attrs['goal_json'] = json.dumps({'resolved': resolved})
        t.attrs['instruction'] = 'Pick up the wtnmc_box carton and place it in the target bin.'
        t.attrs['instruction_valid'] = True
        for c in ('external', 'wrist'):
            frames = rng.integers(0, 255, size=(n, 16, 24, 3), dtype=np.uint8)
            if static:
                frames[:] = frames[0]
            h.create_dataset('cameraColor/' + c, data=frames)


def test_fixed_scene_plan_moves_source_and_preserves_all_other_scene_flags(tmp_path):
    args = build_parser().parse_args(['--out', str(tmp_path / 'new'), '--episodes', '30',
                                      '--seed', '20261029', '--source-jitter-mm', '20'])
    out, cfg, plan = config_and_plan(args)
    assert not out.exists()
    assert len(plan) == 30
    assert len({tuple(x['source_xy_requested']) for x in plan}) == 30
    for row in plan:
        xy = row['source_xy_requested']
        assert abs(xy[0] - .17) <= .020001
        assert abs(xy[1] + .27) <= .020001
        assert row['log'].endswith('_run.log')
        assert '--source-xy' in row['command']
        assert '--target-xy' not in row['command']
        assert '--headless' in row['command']
        assert '--contact-profile' in row['command']
    _, _, again = config_and_plan(args)
    assert [row['source_xy_requested'] for row in plan] == [row['source_xy_requested'] for row in again]


def test_layout_preflight_prevents_collision_and_outside_bin():
    validate_source_xy([.17, -.27])
    validate_source_xy([.15, -.28])
    with pytest.raises(ValueError, match='too close'):
        validate_source_xy([.295, -.27])
    with pytest.raises(ValueError, match='outside'):
        validate_source_xy([.43, -.27])
    validate_target_xy([.17, .27])
    with pytest.raises(ValueError, match='outside'):
        validate_target_xy([.4, .27])


def test_source_grid_covers_all_axis_pairs_and_changes_the_actual_commands(tmp_path):
    args=build_parser().parse_args(['--out',str(tmp_path/'grid'),'--episodes','16',
        '--source-grid-size','4','--source-jitter-mm','18','--seed','27'])
    _,_,plan=config_and_plan(args)
    positions={tuple(row['source_xy_requested']) for row in plan}
    xs={.152,.164,.176,.188}
    ys={-.288,-.276,-.264,-.252}
    assert positions=={(x,y) for x in xs for y in ys}
    for row in plan:
        value=row['command'][row['command'].index('--source-xy')+1]
        assert [float(x) for x in value.split(',')]==row['source_xy_requested']
    _,_,again=config_and_plan(args)
    assert plan==again
    args.episodes=15
    with pytest.raises(ValueError,match='square'):
        config_and_plan(args)


def test_real_joint_move_is_before_recording_without_mujoco():
    class DummyData:
        def __init__(self):
            self.qpos = np.array([.17, -.27, .7955, 1., 0., 0., 0.])
        def get_joint_qpos(self, name):
            assert name == 'can_free_joint'
            return self.qpos.copy()
        def set_joint_qpos(self, name, value):
            self.qpos[:] = value
    class DummySim:
        def __init__(self):
            self.data = DummyData()
            self.forward_calls = 0
        def forward(self):
            self.forward_calls += 1
    env = SimpleNamespace(objects=[SimpleNamespace(name='Can', joints=['can_free_joint'])], sim=DummySim())
    place_can_xy(env, [.153, -.286])
    assert np.allclose(env.sim.data.qpos[:3], [.153, -.286, .7955])
    assert np.allclose(env.sim.data.qpos[3:], [1., 0., 0., 0.])
    assert env.sim.forward_calls == 1


def test_hdf5_source_position_verified(tmp_path):
    p = tmp_path / 'good.hdf5'
    fake_hdf5(p, xy=(.181, -.263))
    data = audit_one(p, (.181, -.263), reject_static=True)
    assert data['valid_hdf5'] is True
    assert data['episode_result'] == 'success'
    assert data['initial_object_xy_error_mm'] < .01
    assert data['cameras_dynamic']['external']
    assert data['cameras_dynamic']['wrist']
    assert data['lerobot_complete_windows'] == 33
    with pytest.raises(ValueError, match='was not placed'):
        audit_one(p, (.17, -.27))


def test_corrupt_task_metadata_rejected(tmp_path):
    p = tmp_path / 'bad.hdf5'
    fake_hdf5(p, xy=(.15, -.28))
    with h5py.File(p, 'r+') as h:
        h['task'].attrs['goal_json'] = json.dumps({'resolved': {
            'source_pose_world_xyzw': [.17, -.27, .7955, 0, 0, 0, 1],
            'source_xyz_actual': [.17, -.27, .7955],
        }})
    with pytest.raises(ValueError, match='disagree'):
        audit_one(p, (.15, -.28))


def test_static_stream_rejected_by_default(tmp_path):
    p = tmp_path / 'static.hdf5'
    fake_hdf5(p, static=True)
    with pytest.raises(ValueError, match='low sampled motion'):
        audit_one(p, (.17, -.27), reject_static=True)
    d = audit_one(p, (.17, -.27), reject_static=False)
    assert not all(d['cameras_dynamic'].values())


def test_episode_split_disjoint_and_stable(tmp_path):
    rows = [dict(episode_id=i, episode=str(tmp_path / f'ep{i}.hdf5'),
                 source_xy_requested=[.17 + i * 0.001, -.27],
                 training_eligible=(i < 9)) for i in range(10)]
    train, val = split_success(rows, ratio=.2, seed=123)
    assert len(train) == 7 and len(val) == 2
    assert set(r['episode_id'] for r in train).isdisjoint(r['episode_id'] for r in val)
    assert all(r['episode_id'] < 9 for r in train + val)
    assert split_success(rows, ratio=.2, seed=123) == (train, val)
    args = build_parser().parse_args(['--out', str(tmp_path / 'out'), '--episodes', '10'])
    out = tmp_path / 'out'
    out.mkdir()
    total = save_report(out, rows, args, completed=True)
    assert total['training_episodes'] == 7
    assert total['validation_episodes'] == 2
    assert total['training_eligible'] == 9
    assert len((out / 'train_episodes.txt').read_text().splitlines()) == 7
    assert (out / 'batch_summary.json').exists()
    assert (out / 'batch_totals.json').exists()
    assert (out / 'episodes.csv').exists()


def test_dry_run_does_not_create_output(tmp_path):
    from scripts.collect_fastwam_batch import main
    out = tmp_path / 'never_create'
    assert main(['--out', str(out), '--episodes', '3', '--workers', '1', '--dry-run']) == 0
    assert not out.exists()


def test_full_batch_orchestration_with_mocked_sim_process(tmp_path, monkeypatch):
    """Plan -> independent outputs -> data quality -> distinct Episode splits."""
    from scripts import collect_fastwam_batch as collector
    out = tmp_path / 'multi'

    def fake_collect_one(row, timeout):
        assert timeout >= 30
        assert '--source-xy' in row['command']
        xy = row['source_xy_requested']
        is_success = row['episode_id'] != 100002
        fake_hdf5(row['episode'], xy=xy,
                  outcome='success' if is_success else 'observed_failure')
        Path(row['log']).write_text('[MOCK] no MuJoCo executed\n')
        return {k: v for k, v in row.items() if k != 'command'} | {
            'class': 'success' if is_success else 'observed_failure',
            'status': 'success' if is_success else 'skill_failed',
            'returncode': 0 if is_success else 1,
            'task_success': is_success,
            'failure_reason': None if is_success else 'mocked grasp failure',
            'wall_seconds': .01,
        }

    monkeypatch.setattr(collector, 'collect_one', fake_collect_one)
    result = collector.main(['--out', str(out), '--episodes', '3', '--workers', '2',
                             '--source-jitter-mm', '10'])
    assert result == 0
    totals = json.loads((out / 'batch_totals.json').read_text())
    assert totals['completed']
    assert totals['training_eligible'] == 2
    assert totals['distinct_successful_initial_xy'] == 2
    assert totals['counts']['observed_failure'] == 1
    assert totals['training_episodes'] == 1
    assert totals['validation_episodes'] == 1
    results = json.loads((out / 'batch_summary.json').read_text())
    assert len(results) == 3
    assert all(r['quality_pass'] for r in results)
    assert sum(r['training_eligible'] for r in results) == 2
    assert len(list(out.glob('ep*.hdf5'))) == 3
    assert len(list(out.glob('ep*_run.log'))) == 3
