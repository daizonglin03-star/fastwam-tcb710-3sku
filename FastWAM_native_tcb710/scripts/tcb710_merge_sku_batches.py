#!/usr/bin/env python3
"""Audit and index disjoint native SKU batches without copying their raw data."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from tcb710_native_data import ACTION_SPACE, STATE_SPACE, digest
from tcb710_sku_dataset_audit import inspect_batch


def merge_batches(batches, out, expected_per_sku=100, expected_train=None, expected_validation=None):
    if (expected_train is None) != (expected_validation is None):
        raise ValueError('Specify both expected split counts, or neither')
    expected = (dict(train=expected_per_sku*4//5, validation=expected_per_sku//5)
                if expected_train is None else dict(train=expected_train, validation=expected_validation))
    if min(expected.values()) <= 0:
        raise ValueError('Expected split counts must be positive')
    records, batch_proofs = [], []
    for batch in batches:
        print('[VERIFY BATCH]', str(batch), flush=True)
        proof = inspect_batch(batch)
        (batch/'final_audit.json').write_text(json.dumps(proof, indent=2) + '\n')
        records.extend(proof['records'])
        batch_proofs.append(dict(batch=str(batch), episodes=proof['collected_episodes'],
                                  plan_sha256=digest(batch/'batch_plan.json'),
                                  audit_sha256=digest(batch/'final_audit.json'),
                                  raw_gib=proof['raw_gib']))
    paths, hashes, group_split, physical_split = set(), set(), {}, {}
    for row in records:
        if row['episode'] in paths or row['sha256'] in hashes:
            raise ValueError('Duplicate episode path or file content between batches')
        paths.add(row['episode'])
        hashes.add(row['sha256'])
        for key, mapping in [('layout_group_id', group_split), ('layout_fingerprint', physical_split)]:
            value = row[key]
            if value in mapping and mapping[value] != row['split']:
                raise ValueError('Train/validation leakage between batches')
            mapping[value] = row['split']
    skus = sorted({r['target_sku'] for r in records})
    per_sku = {}
    for sku in skus:
        rows = [r for r in records if r['target_sku']==sku]
        counts = Counter(r['split'] for r in rows)
        if len(rows) != sum(expected.values()) or counts != expected:
            raise ValueError(f'Expected {expected} per SKU: {sku}, {counts}')
        unique_positions = {tuple(r['source_xy_m']) for r in rows}
        if len(unique_positions) != len(rows):
            raise ValueError('Repeated target start position within SKU')
        if len({r['instruction'] for r in rows}) != 1 or len({r['prompt'] for r in rows}) != 1:
            raise ValueError('Inconsistent target identity instruction within SKU')
        per_sku[sku] = dict(episodes=len(rows), train=counts['train'], validation=counts['validation'],
                           distinct_start_positions=len(unique_positions),
                           slot_counts=dict(Counter(r['source_slot'] for r in rows)),
                           actions=sum(r['actions'] for r in rows),
                           raw_gib=sum(r['byte_size'] for r in rows)/2**30)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema='tcb710_prompt_labelled_native_raw_dataset_v1',
                    collected_date=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(),
                    raw_hdf5_files_copied=False,
                    action_space=ACTION_SPACE, state_space=STATE_SPACE,
                    image_shape=[480,640,3], cameras=['external','wrist'], control_hz=20,
                    reference_step_cap_m=.0072, expert_only=True, learned_policy_evaluated=False,
                    per_sku=per_sku, batches=batch_proofs,
                    train_validation_layout_overlap=0, duplicate_episode_files=0,
                    original_recording_spec_preserved=True, per_episode_prompt_verified=True,
                    final_basket_geometry_verified=True, all_raw_files_sha256_verified=True,
                    total_episodes=len(records), total_actions=sum(r['actions'] for r in records),
                    total_raw_gib=sum(r['byte_size'] for r in records)/2**30,
                    records=records)
    for split in ('train','validation'):
        selected = [r for r in records if r['split']==split]
        (out/f'{split}_episodes.json').write_text(json.dumps(selected,indent=2)+'\n')
        (out/f'{split}_episodes.txt').write_text(''.join(r['episode']+'\n' for r in selected))
        for sku in skus:
            subset=[r for r in selected if r['target_sku']==sku]
            (out/f'{sku}_{split}.json').write_text(json.dumps(subset,indent=2)+'\n')
    (out/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    audit=dict(passed=True, dataset_manifest_sha256=digest(out/'dataset_manifest.json'),
               **{k:v for k,v in manifest.items() if k!='records'})
    (out/'final_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--expected-per-sku',type=int,default=100)
    parser.add_argument('--expected-train',type=int)
    parser.add_argument('--expected-validation',type=int)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Choose a new output index directory')
    if args.expected_train is None and (args.expected_per_sku < 5 or args.expected_per_sku % 5):
        raise ValueError('Expected count must be a positive multiple of five')
    result=merge_batches([p.resolve() for p in args.batch],args.out.resolve(),args.expected_per_sku,
                         args.expected_train,args.expected_validation)
    print(json.dumps({k:v for k,v in result.items() if k!='batches'},indent=2),flush=True)


if __name__=='__main__':
    main()
