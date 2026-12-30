#!/usr/bin/env python3
"""Diagnose grasp and grip retention on held-out demonstrated observations."""
import argparse
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from tcb710_native_data import (Samples, episodes_from_manifest, normalizers,
                                prepared_stats, read, text_context, write)
from tcb710_native_model import checkpoint_metadata, load_model
from tcb710_native_online import infer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--episodes-per-sku', type=int, default=3)
    a = p.parse_args()
    prepared = Path(checkpoint_metadata(a.checkpoint)['prepared'])
    manifest, stats = read(prepared/'data_manifest.json'), prepared_stats(prepared)
    episodes = episodes_from_manifest(manifest)[1]
    samples = Samples(episodes, stats)
    state_norm, action_norm = normalizers(stats)
    cases = []
    counts = defaultdict(int)
    for i, row in enumerate(episodes):
        sku = row['target_sku']
        if counts[sku] >= a.episodes_per_sku:
            continue
        counts[sku] += 1
        with h5py.File(row['source']) as h:
            names = __import__('json').loads(h['skill_id'].attrs['names'])
            skill = np.asarray(h['action_skill_id'])
            grasped = h['contact/grasped'][:-1].astype(bool)
        state = row['states']
        masks = dict(
            descent=(skill == names.index('GRASP')) & (state[:, 2] < .875)
                    & (state[:, 2] > .85) & (row['actions'][:, 6] < -.95),
            grip_building=(skill == names.index('GRASP')) & (row['actions'][:, 6] > -.75),
            carry=(skill == names.index('TRANSFER')) & grasped,
            lower=(skill == names.index('LOWER')) & grasped)
        for phase, mask in masks.items():
            frames = np.flatnonzero(mask)
            assert len(frames), (row['source'], phase)
            frame = int(frames[len(frames)//2])
            cases.append((i, phase, frame))
    model, records = load_model(a.checkpoint), []
    for i, phase, frame in cases:
        row, sample = episodes[i], samples.get(i, frame)
        actual = row['actions'][np.arange(frame, frame+32).clip(max=len(row['actions'])-1)]
        for seed in (2026110801, 2026110802):
            pred = infer(model, sample['image'][0], row['states'][frame], state_norm,
                         action_norm, text_context(row['instruction']), seed, 20, True)
            records.append(dict(target_sku=row['target_sku'], phase=phase, frame=frame, seed=seed,
                source=row['source'], xyz_prefix16_mean_error_m=float(np.linalg.norm(pred[:16,:3]-actual[:16,:3],axis=1).mean()),
                xy_prefix16_mean_error_m=float(np.linalg.norm(pred[:16,:2]-actual[:16,:2],axis=1).mean()),
                z_prefix16_mean_signed_error_m=float((pred[:16,2]-actual[:16,2]).mean()),
                xyz_first_error_m=float(np.linalg.norm(pred[0,:3]-actual[0,:3])),
                rotation_prefix16_mean_error_rad=float(np.linalg.norm(pred[:16,3:6]-actual[:16,3:6],axis=1).mean()),
                grip_prefix16_mean_absolute_error=float(np.abs(pred[:16,6]-actual[:16,6]).mean()),
                predicted_first_grip=float(pred[0,6]), expert_first_grip=float(actual[0,6]),
                predicted_first_z=float(pred[0,2]), expert_first_z=float(actual[0,2])))
    grouped = defaultdict(list)
    for row in records:
        grouped[row['target_sku']+':'+row['phase']].append(row)
    summary = {key:dict(cases=len(rows), **{metric:float(np.mean([r[metric] for r in rows]))
        for metric in ('xyz_prefix16_mean_error_m','xy_prefix16_mean_error_m',
                       'z_prefix16_mean_signed_error_m','xyz_first_error_m','rotation_prefix16_mean_error_rad',
                       'grip_prefix16_mean_absolute_error','predicted_first_grip','expert_first_grip')})
        for key, rows in grouped.items()}
    write(a.out, dict(kind='teacher_forced_validation_diagnostic_not_closed_loop_success',
                     checkpoint=str(a.checkpoint.resolve()), records=records, summary=summary))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
