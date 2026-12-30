#!/usr/bin/env python3
"""Prepare audited, per-instruction native HDF5 for original FastWAM layers.

Uses the same raw RGB and versioned action/state readers as the single-SKU
trainer. No duplicate video export or auxiliary policy labels are needed.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from tcb710_native_data import (ACTION_SPACE, STATE_SPACE, CROP, digest, read,
                                write, read_native_episode, normalizers)


def prepare(dataset, out):
    audit = read(dataset / 'final_audit.json')
    index = read(dataset / 'dataset_manifest.json')
    assert audit['passed'] and audit['dataset_manifest_sha256'] == digest(dataset / 'dataset_manifest.json')
    train, val = [], []
    for row in index['records']:
        entry = dict(source=row['episode'], instruction=row['instruction'], target_sku=row['target_sku'],
                     frames=row['actions'], export=str(dataset.resolve()),
                     layout_fingerprint=row['layout_fingerprint'], sha256=row['sha256'])
        (train if row['split'] == 'train' else val).append(entry)
    assert len(set(r['source'] for r in train + val)) == len(train + val)
    assert not {r['layout_fingerprint'] for r in train} & {r['layout_fingerprint'] for r in val}
    assert len(set(Counter(r['target_sku'] for r in train).values())) == 1
    arrays = [read_native_episode(row) for row in train]
    stats = {}
    for field, key in [('action', 'actions'), ('state', 'states')]:
        data = np.concatenate([r[key] for r in arrays])
        stats[field] = {'default': {
            'global_min': data.min(0).tolist(), 'global_max': data.max(0).tolist(),
            'global_mean': data.mean(0).tolist(), 'global_std': data.std(0).tolist(),
            'global_q01': np.quantile(data, .01, axis=0).tolist(),
            'global_q99': np.quantile(data, .99, axis=0).tolist()}}
    stats.update(num_episodes=len(train), num_transition=sum(r['frames'] for r in train))
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'dataset_stats.json', stats)
    manifest = dict(dataset_format='native_prompt_labelled_hdf5', dataset_index=str(dataset.resolve()),
                    include_recovery=False, action_space=ACTION_SPACE, state_space=STATE_SPACE,
                    normalization='official_min_max_from_selected_training_rows_only',
                    stats_sha256=digest(out / 'dataset_stats.json'),
                    per_episode_instruction=True, train=train, val=val,
                    image_preprocessing=dict(external_crop_xyxy=CROP, size=224, source_size=[480,640]),
                    policy_inputs=['current_dual_RGB','current_measured_state8','task_text'])
    mapping = {sku: {row['instruction'] for row in train + val if row['target_sku'] == sku}
               for sku in {row['target_sku'] for row in train + val}}
    assert all(len(values) == 1 for values in mapping.values())
    manifest['instruction_by_sku'] = {sku: next(iter(values)) for sku, values in mapping.items()}
    write(out / 'data_manifest.json', manifest)
    state_norm, action_norm = normalizers(stats)
    import torch
    clipped, outside_unit = {}, {}
    for split, rows in [('train', arrays), ('validation', [read_native_episode(r) for r in val])]:
        clipped[split] = {}
        outside_unit[split] = {}
        for field, key, norm in [('state', 'states', state_norm), ('action', 'actions', action_norm)]:
            raw = torch.from_numpy(np.concatenate([r[key] for r in rows]))
            unbounded = raw * norm.scale + norm.offset
            outside_unit[split][field] = int((unbounded.abs() > 1.00001).any(1).sum())
            clipped[split][field] = int((unbounded.abs() > 5.).any(1).sum())
    proof = dict(passed=True, train_episodes=len(train), validation_episodes=len(val),
                 train_by_sku=dict(Counter(r['target_sku'] for r in train)),
                 validation_by_sku=dict(Counter(r['target_sku'] for r in val)),
                 validation_used_for_statistics=False, clipping_diagnostic_rows=clipped,
                 normalized_outside_unit_interval_rows=outside_unit,
                 dataset_index_sha256=digest(dataset / 'dataset_manifest.json'),
                 raw_state_action_contract='same_versioned_readers_as_previous_native_training',
                 auxiliary_inputs=False, per_episode_instruction=True)
    assert all(n == 0 for n in clipped['train'].values())
    write(out / 'preparation_audit.json', proof)
    print(proof, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    prepare(a.dataset.resolve(), a.out.resolve())
