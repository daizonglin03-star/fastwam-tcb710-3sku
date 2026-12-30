#!/usr/bin/env python3
"""Read existing Fast-WAM rollout.jsonl to audit action mutilation (no simulator)."""
import argparse
import json
from pathlib import Path
import numpy as np


def audit(path):
    records = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    pairs = [(r['raw_action'], r['simulation']['executed'])
             for r in records if 'simulation' in r and 'executed' in r['simulation']]
    if not pairs:
        raise ValueError('No executed action pairs in rollout JSONL')
    r = np.asarray([p[0] for p in pairs], dtype=float)
    e = np.asarray([p[1] for p in pairs], dtype=float)
    if r.shape != e.shape or r.ndim != 2 or r.shape[1] != 7:
        raise ValueError('Expected paired 7D model and executed actions')
    changed_arm = np.any(np.abs(r[:, :6] - e[:, :6]) > 1e-6, axis=1)
    changed_grip = np.abs(r[:, 6] - e[:, 6]) > 1e-6
    simrows = [x['simulation'] for x in records if 'simulation' in x]
    distances = [v['eef_to_object_center_m'] for v in simrows if 'eef_to_object_center_m' in v]
    return {
        'executed_steps': len(pairs),
        'arm_modified_steps': int(changed_arm.sum()),
        'gripper_modified_steps': int(changed_grip.sum()),
        'arm_mean_abs_change_per_dim': np.mean(np.abs(r[:, :6] - e[:, :6]), axis=0).tolist(),
        'model_gripper_range': [float(r[:,6].min()), float(r[:,6].max())],
        'executed_gripper_unique': np.unique(e[:, 6]).tolist(),
        'min_distance_to_object_m': float(min(distances)) if distances else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rollout', required=True)
    args = p.parse_args()
    print(json.dumps(audit(args.rollout), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
