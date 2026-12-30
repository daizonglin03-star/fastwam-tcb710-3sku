#!/usr/bin/env python3
"""Replay immutable training rollouts to collect later grasped-state snapshots.

This creates offline supervision inputs. It does not evaluate a new policy.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from tcb710_native_data import ROOT, SIM, digest, read, write
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / 'scripts'))
from tcb710_sku_expert_worker import activate_target
from tcb710_sku_sim_endpoint import telemetry
from tcb710_native_recovery import measured_state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rollouts', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--every', type=int, default=32)
    p.add_argument('--min-step', type=int, default=128)
    a = p.parse_args()
    assert a.every > 0 and a.min_step > 0
    from autoarm.config import load
    from autoarm.executor import configure_world
    from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter
    from autoarm.recovery_snapshot import save_snapshot
    from fastwam_online_sim_endpoint import environment
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(a.rollouts/'benchmark_plan.json', a.out/'benchmark_plan.json')
    audits = []
    for source in sorted(a.rollouts.glob('case_*')):
        req = read(source/'scene_request.json')
        assert req['split'] == 'train'
        target = req['target_sku']
        positions = req['initial_positions_xy_m']
        cfg = load(SIM/'configs/tcb710_realsense_fast.json')
        cfg['task'].update(source_xy_world=positions[target], target_xy_world=[.17,.27])
        np.random.seed(req['seed'])
        env = activate_target(environment(cfg), target)
        directory = a.out/source.name
        directory.mkdir()
        shutil.copy2(source/'scene_request.json', directory/'scene_request.json')
        (directory/'actions.jsonl').symlink_to((source/'actions.jsonl').resolve())
        rows = [json.loads(line) for line in (source/'actions.jsonl').read_text().splitlines()]
        selected = []; maximum = 0.
        try:
            env.reset()
            for sku, xy in positions.items():
                joint = env.collection_registry[sku]['joint']
                pose = env.sim.data.get_joint_qpos(joint)
                pose[:2] = xy
                env.sim.data.set_joint_qpos(joint, pose)
            env.sim.forward()
            configure_world(env, cfg)
            env.robots[0].controller.reset_goal()
            adapter = FastWAMTargetAdapter(env)
            for step, row in enumerate(rows, 1):
                assert row['frame'] == step
                if row['collision']:
                    break
                eef = np.asarray(env._eef_pose()[0])
                near_any = any(np.linalg.norm(eef-env.data.xpos[r['body_id']]) <= .085
                               for r in env.collection_registry.values())
                _, report = adapter.step(np.asarray(row['action_sent']),
                                         gripper_authorized=near_any, grip_distance_m=2.)
                assert not report['collision']
                actual = measured_state(env)
                objects = telemetry(env)
                error = max(float(np.max(np.abs(actual-row['measured_state8']))),
                            max(float(np.max(np.abs(np.asarray(r['xyz'])-row['objects'][sku]['xyz'])))
                                for sku,r in objects.items()))
                maximum = max(maximum, error)
                assert error <= 1e-7, (source.name, step, error)
                if (step >= a.min_step and step % a.every == 0
                        and objects[target]['grasped'] and not objects[target]['in_basket']
                        and all(not r['grasped'] and np.linalg.norm(np.asarray(r['xyz'][:2])-positions[sku]) <= .0008
                                for sku,r in objects.items() if sku != target)):
                    selected.append(save_snapshot(env,directory/f'recovery_{step:05d}.npz',dict(
                        target_sku=target, policy_control_step=step, scene_request=req,
                        objects=objects, measured_state8=actual.tolist(),
                        purpose='offline_training_only_expert_correction')))
            write(directory/'recovery_snapshots.json',selected)
            audits.append(dict(source=str(source.resolve()), source_action_sha256=digest(source/'actions.jsonl'),
                               max_replay_state_error=maximum, snapshots=len(selected)))
            print('[SKU CARRY REPLAY]',source.name,len(selected),maximum,flush=True)
        finally:
            env.close()
    write(a.out/'reconstruction_audit.json',dict(passed=True,training_only=True,
        kind='physical_replay_not_new_policy_evaluation', trajectories=audits,
        snapshots=sum(r['snapshots'] for r in audits)))


if __name__ == '__main__':
    main()
