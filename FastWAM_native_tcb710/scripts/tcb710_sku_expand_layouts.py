#!/usr/bin/env python3
"""Append audited, independent three-target layouts without refitting scales."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil

import torch

from tcb710_native_data import digest, normalizers, read, read_native_episode, write
from tcb710_sku_dataset_audit import inspect_batch


def expand(prepared, batches, evaluation_plans, out):
    manifest = read(prepared / 'data_manifest.json')
    stats_path = prepared / 'dataset_stats.json'
    assert digest(stats_path) == manifest['stats_sha256']
    validation = manifest['val']
    occupied = {row['layout_fingerprint'] for row in manifest['train'] + validation}
    sources = {str(Path(row['source']).resolve()) for row in manifest['train'] + validation}
    evaluation_hashes = {}
    for path in evaluation_plans:
        plan = read(path)
        assert plan['split'] in ('development', 'formal')
        occupied.update(row['layout_fingerprint'] for row in plan.get('layouts', plan.get('requests', [])))
        evaluation_hashes[str(path.resolve())] = digest(path)
    assert any(read(path)['split'] == 'formal' for path in evaluation_plans)
    state_norm, action_norm = normalizers(read(stats_path))
    added, batch_proofs, clipped = [], [], Counter()
    for batch in batches:
        batch_audit = inspect_batch(batch)
        write(batch / 'final_audit.json', batch_audit)
        paired = defaultdict(list)
        for row in batch_audit['records']:
            assert row['split'] == 'train', 'Expansion must not add or change validation'
            paired[row['layout_fingerprint']].append(row)
        assert not occupied.intersection(paired), 'Initial layouts overlap an existing or evaluation layout'
        for fingerprint, rows in paired.items():
            assert len(rows) == 3
            assert {row['target_sku'] for row in rows} == set(manifest['instruction_by_sku'])
            for row in rows:
                source = str(Path(row['episode']).resolve())
                assert source not in sources
                sources.add(source)
                sku = row['target_sku']
                entry = dict(source=source, frames=row['actions'], export=str(batch.resolve()),
                             target_sku=sku, instruction=manifest['instruction_by_sku'][sku],
                             recorded_instruction=row['instruction'], sha256=row['sha256'],
                             layout_fingerprint=fingerprint, layout_group_id=row['layout_group_id'])
                episode = read_native_episode(entry)
                counts = {}
                for key, norm in [('states', state_norm), ('actions', action_norm)]:
                    values = torch.from_numpy(episode[key]) * norm.scale + norm.offset
                    counts[key] = int((values.abs() > 5.).any(1).sum())
                    clipped[key] += counts[key]
                assert not any(counts.values()), (source, counts)
                added.append(entry)
        occupied.update(paired)
        batch_proofs.append(dict(batch=str(batch.resolve()), layouts=len(paired),
                                 batch_plan_sha256=digest(batch / 'batch_plan.json'),
                                 final_audit_sha256=digest(batch / 'final_audit.json'),
                                 episodes=batch_audit['collected_episodes']))
        print('[EXPANSION AUDIT]', batch, len(paired), 'independent layouts', flush=True)
    assert added
    manifest['train'] = manifest['train'] + added
    # New rows are ordinary complete demonstrations. Keep the existing
    # correction-only extra-data sampler pool separate from this expansion.
    provenance = dict(base_prepared=str(prepared.resolve()),
                      base_manifest_sha256=digest(prepared / 'data_manifest.json'),
                      batches=batch_proofs, evaluation_plan_sha256=evaluation_hashes,
                      episodes_added=len(added), layouts_added=len(added) // 3,
                      added_by_sku=dict(Counter(row['target_sku'] for row in added)),
                      validation_and_normalization_unchanged=True,
                      complete_ordinary_demonstrations=True,
                      normalization_clipped_rows=dict(clipped))
    manifest.setdefault('layout_expansions', []).append(provenance)
    assert manifest['val'] == validation
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(stats_path, out / 'dataset_stats.json')
    assert digest(out / 'dataset_stats.json') == manifest['stats_sha256']
    write(out / 'data_manifest.json', manifest)
    ordinary = [row for row in manifest['train'] if not row.get('offline_recovery')]
    proof = dict(passed=True, **provenance, train_episodes=len(manifest['train']),
                 validation_episodes=len(validation), ordinary_train_episodes=len(ordinary),
                 ordinary_train_by_sku=dict(Counter(row['target_sku'] for row in ordinary)),
                 independent_train_layouts=len({row['layout_fingerprint'] for row in ordinary}),
                 data_manifest_sha256=digest(out / 'data_manifest.json'))
    write(out / 'layout_expansion_audit.json', proof)
    print(proof, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--batch', type=Path, action='append', required=True)
    parser.add_argument('--evaluation-plan', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    expand(args.prepared.resolve(), [path.resolve() for path in args.batch],
           [path.resolve() for path in args.evaluation_plan], args.out.resolve())
