#!/usr/bin/env python3
"""Build explicit training-only range bounds for a new warm-start experiment.

Preserves source episodes, verified instructions, image processing and validation
split. The official min/max normalizer is unchanged. Historical training bounds
provide a floor for nearly constant orientation dimensions, while current
training extrema retain the full three-slot workspace. No evaluation values
are used to choose any bound.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tcb710_native_data import (digest, normalizers, prepared_stats, read,
                                read_native_episode, write)


def prepare(source, reference, out):
    manifest = read(source / 'data_manifest.json')
    reference_manifest = read(reference / 'data_manifest.json')
    source_stats = prepared_stats(source)
    historical = prepared_stats(reference)
    assert manifest['dataset_format'] == 'native_prompt_labelled_hdf5'
    assert manifest['action_space'] == reference_manifest['action_space']
    assert manifest['state_space'] == reference_manifest['state_space']
    assert source_stats.get('policy_action_encoding') == historical.get('policy_action_encoding')
    assert reference_manifest['normalization'] == 'official_min_max_from_all_selected_training_rows'
    train = [read_native_episode(row) for row in manifest['train']]
    training_sources = {row['source'] for row in manifest['train'] + reference_manifest['train']}
    assert not training_sources & {row['source'] for row in manifest['val']}
    assert not {row['layout_fingerprint'] for row in manifest['train']} & {
        row['layout_fingerprint'] for row in manifest['val']}
    stats = {}
    current_arrays = {}
    for field, key in [('state', 'states'), ('action', 'actions')]:
        array = np.concatenate([row[key] for row in train])
        current_arrays[field] = array
        h = historical[field]['default']
        stats[field] = {'default': dict(
            global_min=np.minimum(array.min(0), h['global_min']).tolist(),
            global_max=np.maximum(array.max(0), h['global_max']).tolist(),
            global_mean=array.mean(0).tolist(), global_std=array.std(0).tolist(),
            global_q01=np.quantile(array, .01, axis=0).tolist(),
            global_q99=np.quantile(array, .99, axis=0).tolist())}
    provenance = dict(source_prepared=str(source), source_manifest_sha256=digest(source/'data_manifest.json'),
        reference_prepared=str(reference), reference_manifest_sha256=digest(reference/'data_manifest.json'),
        reference_stats_sha256=digest(reference/'dataset_stats.json'),
        method='coordinatewise_union_of_current_training_extrema_and_declared_historical_training_extrema',
        reference_training_episodes=len(reference_manifest['train']),
        reference_episodes_sampled_in_new_training=False,
        moments_and_quantiles='current_training_only; official_min_max_uses_only_extrema',
        evaluation_used_to_choose_bounds=False, current_validation_split_unchanged=True,
        raw_files_changed=False)
    stats.update(num_episodes=len(train), num_transition=sum(row['frames'] for row in train),
                 normalization_range_provenance=provenance)
    # Bounds are fixed before reading any validation actions or states.
    norms = dict(zip(('state', 'action'), normalizers(stats)))
    validations = [read_native_episode(row) for row in manifest['val']]
    clipped = {}
    for split, arrays in [('train', current_arrays), ('validation', {
        field:np.concatenate([r[key] for r in validations])
        for field,key in [('state','states'),('action','actions')]})]:
        clipped[split] = {}
        for field, array in arrays.items():
            norm = norms[field]
            unbounded = torch.from_numpy(array)*norm.scale+norm.offset
            clipped[split][field] = int((unbounded.abs()>5.).any(1).sum())
    assert all(count == 0 for fields in clipped.values() for count in fields.values()), clipped
    out.mkdir(parents=True, exist_ok=False)
    write(out/'dataset_stats.json', stats)
    manifest.update(normalization='official_min_max_from_current_and_declared_historical_training_extrema',
        stats_sha256=digest(out/'dataset_stats.json'), normalization_range_provenance=provenance)
    assert manifest['train'] == read(source/'data_manifest.json')['train']
    assert manifest['val'] == read(source/'data_manifest.json')['val']
    write(out/'data_manifest.json',manifest)
    proof = dict(passed=True,train_episodes=len(train),validation_episodes=len(validations),
        train_by_sku=dict(Counter(row['target_sku'] for row in train)),
        validation_by_sku=dict(Counter(row['target_sku'] for row in validations)),
        clipped_rows=clipped,training_episodes_unchanged=True,validation_episodes_unchanged=True,
        instruction_mapping_unchanged=True,normalization_range_provenance=provenance,
        scale_by_field={field:norm.scale.tolist() for field,norm in norms.items()},
        stats_sha256=digest(out/'dataset_stats.json'),
        data_manifest_sha256=digest(out/'data_manifest.json'))
    write(out/'normalization_audit.json',proof)
    print(proof,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--reference-prepared',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.source.resolve(),args.reference_prepared.resolve(),args.out.resolve())
