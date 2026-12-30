#!/usr/bin/env python3
"""Summarize recorded closed-loop failures without changing policy actions."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tcb710_native_data import digest, normalizers, prepared_stats, read, write


def diagnose(benchmark, prepared, out):
    stats = prepared_stats(prepared)
    state_norm, _ = normalizers(stats)
    trials = read(benchmark / 'benchmark_summary.json')
    records = []
    for trial in trials['results']:
        path = Path(trial['output']) / 'actions.jsonl'
        rows = [__import__('json').loads(line) for line in path.read_text().splitlines()]
        result = {key: trial[key] for key in (
            'target_sku', 'status', 'executed_steps', 'observed_grasp',
            'max_object_lift_m', 'placement_stable_steps', 'collision', 'wrong_pickup')}
        result.update(output=trial['output'], action_log_sha256=digest(path))
        if rows:
            states = np.asarray([row['measured_state8'] for row in rows])
            actions = np.asarray([row['action_sent'] for row in rows])
            unbounded = torch.from_numpy(states) * state_norm.scale + state_norm.offset
            target = np.asarray(trial['source_xy'])
            grip_frames = [i+1 for i, row in enumerate(rows) if row['grasped']]
            result.update(
                state_clipped_rows=int((unbounded.abs() > 5.).any(1).sum()),
                state_clipped_rows_by_dimension=(unbounded.abs() > 5.).sum(0).tolist(),
                max_abs_unbounded_normalized_state=unbounded.abs().max(0).values.tolist(),
                min_eef_xy_distance_to_initial_target_m=float(np.linalg.norm(states[:, :2]-target, axis=1).min()),
                measured_eef_z_range_m=[float(states[:, 2].min()), float(states[:, 2].max())],
                first_observed_grasp_frame=min(grip_frames) if grip_frames else None,
                total_observed_grasp_frames=len(grip_frames),
                sent_target_to_post_step_measured_gap_max_m=float(np.linalg.norm(actions[:, :3]-states[:, :3], axis=1).max()),
                final_adapter=rows[-1]['adapter'])
        result['failure_observation'] = (
            'success' if trial.get('grasp_and_place_verified') else
            'wrong_pickup' if trial['wrong_pickup'] else
            'collision_protection_stop' if trial['collision'] else
            'no_verified_40mm_lift' if trial['max_object_lift_m'] < .04 else
            'lifted_without_stable_basket_release')
        records.append(result)
    report = dict(kind='recorded_rollout_diagnostic_not_policy_or_expert_intervention',
                  benchmark=str(benchmark.resolve()), prepared=str(prepared.resolve()),
                  stats_sha256=digest(prepared/'dataset_stats.json'),
                  trials_completed=len(records), trials_planned=trials['trials_planned'],
                  failure_observations=dict(Counter(r['failure_observation'] for r in records)),
                  records=records)
    write(out, report)
    print({key: value for key, value in report.items() if key != 'records'}, flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    diagnose(a.benchmark, a.prepared, a.out)
