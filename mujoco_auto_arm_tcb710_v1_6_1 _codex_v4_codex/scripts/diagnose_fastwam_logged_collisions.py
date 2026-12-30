#!/usr/bin/env python3
"""Reproduce failed policy commands and report actual collision solver contacts.

This is an offline diagnostic, not another model trial. Joint-state agreement is
required at every step before attributing contacts to the recorded rollout.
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
    args = parser.parse_args()
    from autoarm.config import load
    from autoarm.executor import configure_world
    from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter
    from fastwam_online_sim_endpoint import environment

    results = []
    for path in sorted(args.benchmark.glob('*/rollout_summary.json')):
        summary = json.loads(path.read_text())
        if not summary['collision']:
            continue
        cfg = load(ROOT / 'configs/tcb710_realsense_fast.json')
        cfg['task']['source_xy_world'] = summary['source_xy']
        env = environment(cfg)
        maximum = 0.
        events = []
        divergence = None
        records = [json.loads(line) for line in
                   (path.parent / 'actions.jsonl').read_text().splitlines()]
        try:
            env.reset()
            configure_world(env, cfg)
            env.robots[0].controller.reset_goal()
            adapter = FastWAMTargetAdapter(env)
            env._get_observations(force_update=True)
            for step, record in enumerate(records, 1):
                info, report = adapter.step(record['action_sent'])
                env._get_observations(force_update=True)
                joints = np.asarray(env.data.qpos)[
                    list(env._arm_qpos) + [env._gripper_joint_qpos]]
                maximum = max(maximum, float(np.max(
                    np.abs(joints - np.asarray(record['state8'])))))
                if maximum > 1e-7:
                    divergence = dict(step=step, maximum_joint_error=maximum)
                    break
                if report['collision']:
                    events.append(dict(step=step, contacts=info['collision_guard']['contacts']))
            if divergence is None and (not events or events[0]['step'] != len(records)):
                raise RuntimeError('Replayed collision timing differs from the recorded stop')
            result = dict(trial=path.parent.name, source_xy=summary['source_xy'],
                          replay_matched=divergence is None, divergence=divergence,
                          replay_max_joint_error=maximum, events=events,
                          observed_grasp=summary['observed_grasp'],
                          maximum_object_lift_m=summary['max_object_lift_m'],
                          placement_stable_steps=summary['placement_stable_steps'],
                          terminal_command=records[-1]['action_sent'],
                          terminal_eef_xyz=records[-1]['eef_xyz'])
            results.append(result)
            print(json.dumps(result), flush=True)
        finally:
            env.close()
    report = dict(kind='offline_policy_command_replay_collision_diagnostic',
                  benchmark=str(args.benchmark.resolve()), results=results,
                  joint_error_tolerance=1e-7,
                  collisions_reproduced=sum(r['replay_matched'] for r in results),
                  maximum_joint_error=max((r['replay_max_joint_error'] for r in results), default=0.))
    args.out.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
