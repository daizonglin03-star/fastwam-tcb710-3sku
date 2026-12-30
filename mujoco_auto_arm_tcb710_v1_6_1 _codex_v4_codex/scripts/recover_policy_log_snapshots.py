#!/usr/bin/env python3
"""Reconstruct training-only snapshots from logged policy commands, checking every state.

This replays an existing policy log. It is not a new model evaluation or a
successful grasp. Reconstructed states must agree with the recorded trajectory
before they can be used to collect offline expert corrections.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-step', type=int, default=400)
    parser.add_argument('--every', type=int, default=16)
    parser.add_argument('--min-step', type=int, default=1)
    parser.add_argument('--include-grasped', action='store_true',
                        help='Also reconstruct physically grasped states for offline carry corrections')
    args = parser.parse_args()
    if args.every < 1 or args.min_step < 1 or args.max_step < args.min_step:
        parser.error('Need positive interval and 1 <= min-step <= max-step')
    from autoarm.config import load
    from autoarm.executor import configure_world
    from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter
    from autoarm.recovery_snapshot import save_snapshot
    from autoarm.sim_env import get_can_pos
    from fastwam_online_sim_endpoint import environment

    args.out.mkdir(parents=True, exist_ok=False)
    results = json.loads((args.benchmark / 'benchmark_summary.json').read_text())
    audit = []
    for source in sorted(args.benchmark.iterdir()):
        if not (source / 'rollout_summary.json').is_file():
            continue
        summary = json.loads((source / 'rollout_summary.json').read_text())
        if summary['grasp_and_place_verified']:
            continue
        target = args.out / source.name
        target.mkdir()
        cfg = load(ROOT / 'configs/tcb710_realsense_fast.json')
        cfg['task']['source_xy_world'] = summary['source_xy']
        env = environment(cfg)
        records = [json.loads(line) for line in (source / 'actions.jsonl').read_text().splitlines()]
        snapshots = []
        maximum = 0.
        try:
            env.reset()
            configure_world(env, cfg)
            env.robots[0].controller.reset_goal()
            adapter = FastWAMTargetAdapter(env)
            for step, row in enumerate(records[:args.max_step], 1):
                if row.get('collision'):
                    break
                adapter.step(np.asarray(row['action_sent'], dtype=float),
                             gripper_authorized=True, grip_distance_m=.085)
                actual = np.asarray(env.data.qpos)[list(env._arm_qpos) + [env._gripper_joint_qpos]]
                error = float(np.max(np.abs(actual - np.asarray(row['state8']))))
                maximum = max(maximum, error)
                if error > 1e-7:
                    raise RuntimeError(f'{source.name} step {step}: reconstructed joints differ by {error}')
                truth = env.get_ground_truth()
                if (step >= args.min_step and step % args.every == 0
                        and (args.include_grasped or not truth['contact/grasped'])):
                    snapshot = save_snapshot(env, target / f'recovery_{step:05d}.npz', dict(
                        policy_control_step=step, source_xy=summary['source_xy'],
                        object_xyz=np.asarray(get_can_pos(env)).tolist(),
                        grasped=bool(truth['contact/grasped']), purpose='offline expert correction of verified logged policy state',
                        source_policy_log=str(source.resolve())))
                    snapshot['policy_checkpoint'] = summary['head_checkpoint']
                    snapshots.append(snapshot)
            shutil.copy2(source / 'rollout_summary.json', target / 'rollout_summary.json')
            shutil.copy2(source / 'actions.jsonl', target / 'actions.jsonl')
            (target / 'recovery_snapshots.json').write_text(json.dumps(snapshots, indent=2) + '\n')
            audit.append(dict(source=str(source), max_joint_error=maximum, snapshots=len(snapshots)))
            print(audit[-1], flush=True)
        finally:
            env.close()
    proof = dict(kind='offline_logged_policy_reconstruction_not_model_evaluation', passed=True,
                 source_benchmark_trials=results['trials'], trajectories=audit,
                 snapshots=sum(row['snapshots'] for row in audit))
    (args.out / 'reconstruction_audit.json').write_text(json.dumps(proof, indent=2) + '\n')


if __name__ == '__main__':
    main()
