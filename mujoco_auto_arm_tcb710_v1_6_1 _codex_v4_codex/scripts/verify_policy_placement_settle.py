#!/usr/bin/env python3
"""Verify placement stability by replaying logged commands and holding the last one.

No new task policy, expert correction or forced gripper release is used. This is
an additional offline postcondition check, not another model success trial.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--hold-steps', type=int, default=20)
    args = parser.parse_args()
    if args.hold_steps < 10:
        raise ValueError('Need at least ten stable control observations')
    from autoarm.config import load
    from autoarm.executor import configure_world
    from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter
    from fastwam_online_sim_endpoint import environment

    benchmark = json.loads((args.benchmark / 'benchmark_summary.json').read_text())
    results = []
    for source in sorted(args.benchmark.iterdir()):
        if not (source / 'rollout_summary.json').is_file():
            continue
        summary = json.loads((source / 'rollout_summary.json').read_text())
        if not summary['grasp_and_place_verified']:
            continue
        cfg = load(ROOT / 'configs/tcb710_realsense_fast.json')
        cfg['task']['source_xy_world'] = summary['source_xy']
        env = environment(cfg)
        records = [json.loads(line) for line in (source / 'actions.jsonl').read_text().splitlines()]
        maximum = 0.
        try:
            env.reset()
            configure_world(env, cfg)
            env.robots[0].controller.reset_goal()
            adapter = FastWAMTargetAdapter(env)
            for step, row in enumerate(records, 1):
                adapter.step(np.asarray(row['action_sent'], dtype=float),
                             gripper_authorized=True, grip_distance_m=.085)
                actual = np.asarray(env.data.qpos)[list(env._arm_qpos) + [env._gripper_joint_qpos]]
                maximum = max(maximum, float(np.max(np.abs(actual - np.asarray(row['state8'])))))
                if maximum > 1e-7:
                    raise RuntimeError(f'{source.name} step {step}: replay differs by {maximum}')
            if not env._check_success():
                raise RuntimeError(f'{source.name}: replayed terminal state is not a placement')
            stable = []
            for _ in range(args.hold_steps):
                adapter.step(np.asarray(records[-1]['action_sent'], dtype=float),
                             gripper_authorized=True, grip_distance_m=.085)
                stable.append(bool(env._check_success()))
            truth = env.get_ground_truth()
            speed = float(np.linalg.norm(truth['object/can_velocity'][:3]))
            passed = all(stable[-10:]) and not truth['contact/grasped'] and speed < .02
            row = dict(source=str(source), passed=passed, max_replay_joint_error=maximum,
                       hold_steps=args.hold_steps, last_ten_placements=stable[-10:],
                       final_object_xyz=truth['object/can_pose'][:3].tolist(),
                       final_object_speed_m_s=speed, final_grasped=bool(truth['contact/grasped']))
            results.append(row)
            print(row, flush=True)
        finally:
            env.close()
    proof = dict(kind='offline_logged_placement_stability_not_additional_model_trials',
                 benchmark=str(args.benchmark), model_trials=benchmark['trials'],
                 model_successes=benchmark['successes'], checked_successes=len(results),
                 stable_placements=sum(r['passed'] for r in results),
                 passed=bool(results) and len(results) == benchmark['successes'] and all(r['passed'] for r in results),
                 results=results)
    args.out.write_text(json.dumps(proof, indent=2) + '\n')
    return 0 if proof['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
