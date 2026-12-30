#!/usr/bin/env python3
"""Export approved native expert corrections, with no history sidecar.

Run with the existing fastwam-export environment, which provides the official
LeRobot v3 writer. --verify-only can audit an already finalized dataset.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from tcb710_native_data import SIM, ACTION_SPACE, STATE_SPACE, INSTRUCTION, read, write

sys.path.insert(0, str(SIM))
from autoarm.fastwam_adapter import audit_hdf5, _get_lerobot_class, _features, _resize_rgb
from autoarm.fastwam_action_contract import read_target_actions, read_policy_states


def sources_from_batches(batches, validation_dir, split='train'):
    assert split in ('train', 'val')
    heldout = {Path(row['source']).name for row in
               read(validation_dir / 'fastwam_export_report.json')['episodes']}
    sources, attempts = [], 0
    for batch in batches:
        totals, rows = read(batch / 'batch_totals.json'), read(batch / 'batch_summary.json')
        assert totals['completed']
        assert len(rows) == totals['attempts_finished'] == totals['attempts_planned']
        approved = {Path(row['episode']).resolve() for row in rows
                    if row['training_eligible'] and row['quality_pass'] and row['class'] == 'success'}
        manifests = {name: [Path(line).resolve() for line in
                           (batch / f'{name}_episodes.txt').read_text().splitlines() if line]
                     for name in ('train', 'val')}
        train, val = manifests['train'], manifests['val']
        assert len(train) == len(set(train)) and len(val) == len(set(val))
        assert not set(train) & set(val)
        assert set(train) | set(val) == approved
        plan = read(batch / 'batch_plan.json')
        if plan.get('split_assigned_before_collection'):
            intended = {Path(row['episode']).resolve(): row['intended_split']
                        for row in plan['episodes']}
            for name, manifest in manifests.items():
                assert all(intended[path] == name for path in manifest)
        sources.extend(manifests[split])
        attempts += len(rows)
    names = [path.name for path in sources]
    assert sources and len(set(names)) == len(names) and not set(names) & heldout
    return sources, attempts, len(heldout)


def export(sources, out):
    assert not out.exists(), 'Choose a fresh dataset directory'
    audits = [audit_hdf5(source, reject_static=True) for source in sources]
    for audit in audits:
        assert audit.episode_result == 'success' and audit.instruction == INSTRUCTION
    writer = _get_lerobot_class().create(
        repo_id='local/tcb710_native_corrections', root=out, fps=20, robot_type='tcb710',
        features=_features(224, 224, ACTION_SPACE, STATE_SPACE), use_videos=True,
        image_writer_threads=2, image_writer_processes=0)
    try:
        for audit in audits:
            with h5py.File(audit.source) as h:
                states = read_policy_states(h, STATE_SPACE)
                actions = read_target_actions(h)
                assert len(states) == len(actions) + 1 == audit.actions + 1
                for frame in range(audit.actions):
                    writer.add_frame({
                        'observation.images.image': _resize_rgb(
                            np.asarray(h['cameraColor/external'][frame]), 224, 224),
                        'observation.images.wrist_image': _resize_rgb(
                            np.asarray(h['cameraColor/wrist'][frame]), 224, 224),
                        'observation.state': states[frame],
                        'action': np.asarray(actions[frame], dtype=np.float32),
                        'task': audit.instruction})
                writer.save_episode()
    finally:
        writer.finalize()
    write(out / 'fastwam_export_report.json', dict(
        format='LeRobot 3.0 via official LeRobot writer',
        repo_id='local/tcb710_native_corrections', dataset_dir=str(out),
        episodes_exported=len(audits), frames_exported=sum(a.actions for a in audits),
        episodes_skipped=[], episodes=[asdict(a) for a in audits],
        state_space=STATE_SPACE, action_space=ACTION_SPACE, source_video_fps=20,
        image_shape=[224, 224, 3], native_camera_preprocessing='read raw HDF5 using native crop',
        terminal_observation_omitted_to_avoid_fabricated_action=True,
        history_or_reference_sidecar_exported=False))


def verify(sources, out, batches, attempts, heldout, split='train'):
    report = read(out / 'fastwam_export_report.json')
    assert report['state_space'] == STATE_SPACE and report['action_space'] == ACTION_SPACE
    assert report['episodes_exported'] == len(report['episodes']) == len(sources)
    assert not report['episodes_skipped']
    assert {Path(row['source']).resolve() for row in report['episodes']} == set(sources)
    frames = pd.concat([pq.read_table(path).to_pandas() for path in
                        sorted((out / 'data').rglob('*.parquet'))]).sort_values('index')
    assert len(frames) == report['frames_exported']
    np.testing.assert_array_equal(frames['index'], np.arange(len(frames)))
    assert frames['episode_index'].nunique() == len(sources)
    for index, group in frames.groupby('episode_index', sort=True):
        item = report['episodes'][int(index)]
        assert item['actions'] == len(group)
        with h5py.File(item['source']) as h:
            assert bool(h.attrs['complete'])
            np.testing.assert_array_equal(np.stack(group['action'].to_numpy()),
                                          np.asarray(read_target_actions(h), np.float32))
            np.testing.assert_array_equal(np.stack(group['observation.state'].to_numpy()),
                                          np.asarray(read_policy_states(h, STATE_SPACE), np.float32)[:-1])
    assert read(out / 'meta/info.json')['total_episodes'] == len(sources)
    paired_validation_count = sum(len((batch / 'val_episodes.txt').read_text().splitlines())
                                  for batch in batches)
    proof = dict(passed=True, training_only=split == 'train', data_split=split,
                 source_batches=[str(p) for p in batches],
                 source_attempts=attempts, episodes=len(sources), frames=len(frames),
                 validation_overlap=0, validation_episodes=paired_validation_count or heldout,
                 paired_batch_validation_episodes=paired_validation_count,
                 legacy_reference_validation_episodes=heldout,
                 legacy_reference_validation_overlap=0,
                 all_state_action_rows_exactly_match_raw_float32=True,
                 terminal_observation_omitted=True,
                 export_status='official_lerobot_writer_finalized_native_fields_verified',
                 legacy_controller_history_sidecar='not_exported_or_used_by_native_policy')
    write(out / ('training_source_audit.json' if split == 'train' else 'validation_source_audit.json'), proof)
    print(proof, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--validation-dir', type=Path,
                   default=SIM / 'outputs/v4_target250_pose_lerobot/val')
    p.add_argument('--verify-only', action='store_true')
    p.add_argument('--split', choices=['train', 'val'], default='train')
    args = p.parse_args()
    args.out = args.out.resolve()
    args.batch = [batch.resolve() for batch in args.batch]
    sources, attempts, heldout = sources_from_batches(args.batch, args.validation_dir, args.split)
    if not args.verify_only:
        export(sources, args.out)
    verify(sources, args.out, args.batch, attempts, heldout, args.split)


if __name__ == '__main__':
    main()
