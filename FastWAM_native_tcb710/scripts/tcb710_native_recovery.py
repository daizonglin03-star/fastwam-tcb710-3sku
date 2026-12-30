#!/usr/bin/env python3
"""Collect training-only expert corrections of verified native policy states.

Physical replay creates supervision, never an online policy input or task result.
No enhanced FastWAM policy code is imported.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from tcb710_native_data import ROOT, SIM, INSTRUCTION, read, write, digest
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / 'scripts'))


def measured_state(env):
    from autoarm.fastwam_action_contract import encode_target
    pos, quat = env._eef_pose()
    truth = env.get_ground_truth()
    return np.r_[encode_target(pos, quat, env.data.qpos[env._gripper_joint_qpos]),
                 np.asarray(truth['joint_velocity'])[-1]]


def reconstruct(args):
    from autoarm.config import load
    from autoarm.executor import configure_world
    from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter
    from autoarm.recovery_snapshot import save_snapshot
    from autoarm.sim_env import get_can_pos
    from fastwam_online_sim_endpoint import environment
    args.out.mkdir(parents=True, exist_ok=False)
    audits, snapshots = [], []
    for index, source in enumerate(args.rollout):
        source = source.resolve()
        summary = read(source / 'rollout_summary.json')
        assert summary['model'] == 'original_fastwam_no_extra_modules'
        assert not summary['grasp_and_place_verified']
        cfg = load(SIM / 'configs/tcb710_realsense_fast.json')
        cfg['task']['source_xy_world'] = summary['source_xy']
        env = environment(cfg)
        records = [json.loads(line) for line in (source / 'actions.jsonl').read_text().splitlines()]
        directory = args.out / f'trajectory_{index:03d}'
        directory.mkdir()
        maximum = 0.
        selected = []
        try:
            env.reset()
            configure_world(env, cfg)
            env.robots[0].controller.reset_goal()
            adapter = FastWAMTargetAdapter(env)
            for step, row in enumerate(records[:args.max_step], 1):
                assert row['frame'] == step
                if row['collision']:
                    break
                _, report = adapter.step(np.asarray(row['action_sent']), gripper_authorized=True, grip_distance_m=.085)
                assert not report['collision']
                actual = measured_state(env)
                error = max(float(np.max(np.abs(actual-np.asarray(row['measured_state8'])))),
                            float(np.max(np.abs(np.asarray(get_can_pos(env))-row['object_xyz']))))
                maximum = max(maximum, error)
                if error > 1e-7:
                    raise RuntimeError(f'{source} frame {step}: replay mismatch {error}')
                if step >= args.min_step and step % args.every == 0:
                    truth = env.get_ground_truth()
                    snapshot = save_snapshot(env, directory / f'recovery_{step:05d}.npz', dict(
                        policy_control_step=step, source_xy=summary['source_xy'],
                        object_xyz=np.asarray(get_can_pos(env)).tolist(),
                        grasped=bool(truth['contact/grasped']),
                        task_success=bool(env._check_success()), measured_state8=actual.tolist(),
                        source_policy_log=str(source), source_action_log_sha256=digest(source/'actions.jsonl'),
                        purpose='offline_native_policy_expert_correction_training_only'))
                    selected.append(snapshot)
            write(directory / 'snapshots.json', selected)
            snapshots.extend(selected)
            audits.append(dict(source=str(source), max_replay_state_error=maximum, snapshots=len(selected)))
            print('[NATIVE RECONSTRUCT]', audits[-1], flush=True)
        finally:
            env.close()
    write(args.out / 'reconstruction_audit.json', dict(passed=True,
        kind='physical_replay_not_new_policy_evaluation', train_only=True,
        trajectories=audits, snapshots=snapshots, validation_episodes_added=0))


def one_recovery(args):
    from autoarm.config import load
    from autoarm.runner import run
    snapshot = args.one_snapshot
    with np.load(snapshot, allow_pickle=False) as payload:
        meta = json.loads(str(payload['metadata_json']))
    provenance = meta['provenance']
    cfg = load(SIM / 'configs/tcb710_realsense_fast.json')
    cfg['simulation'].update(seed=args.seed, gui=False, playback_rate=0.)
    cfg['task']['source_xy_world'] = provenance['source_xy']
    cfg['task']['instruction'] = INSTRUCTION
    context = None
    if provenance['grasped']:
        cfg['task']['type'] = 'command_sequence'
        cfg['task']['commands'] = [dict(action='skill', name=name)
                                  for name in ['LIFT','TRANSFER','LOWER','RELEASE']]
        # This is only the expert's physical carry initialization. Native
        # training never reads policy context/history fields from the HDF5.
        context = dict(recovery_kind='carry', measured_history8=[provenance['measured_state8']],
                       controller_reference=meta['controller_reference'])
    elif provenance['task_success']:
        cfg['task']['type'] = 'command_sequence'
        cfg['task']['commands'] = [dict(action='skill', name='RELEASE'), dict(action='hold', steps=64),
                                  dict(action='check', condition='can_in_bin')]
    result = run(cfg, args.out, initial_snapshot=snapshot, initial_policy_context=context)
    return 0 if result['success'] else 1


def collect(args):
    from scripts.collect_fastwam_batch import collect_and_validate, save_report
    all_snapshots = read(args.reconstructed / 'reconstruction_audit.json')
    assert all_snapshots['passed'] and all_snapshots['train_only']
    snapshots = all_snapshots['snapshots']
    if len(snapshots) > args.max_snapshots:
        snapshots = [snapshots[i] for i in np.linspace(0, len(snapshots)-1, args.max_snapshots, dtype=int)]
    assert snapshots
    args.out.mkdir(parents=True, exist_ok=False)
    plan = []
    for i, snapshot in enumerate(snapshots):
        assert digest(snapshot['path']) == snapshot['sha256']
        episode_id = args.start_id+i
        episode = args.out / f'ep{episode_id:07d}.hdf5'
        row = dict(episode_id=episode_id, seed=args.seed+i, episode=str(episode),
                   log=str(args.out / f'ep{episode_id:07d}_run.log'),
                   source_xy_requested=snapshot['provenance']['object_xyz'][:2], target_xy_requested=None,
                   offline_recovery=snapshot)
        row['command'] = [sys.executable, str(Path(__file__).resolve()), 'collect',
                          '--out', str(episode), '--one-snapshot', snapshot['path'], '--seed', str(row['seed'])]
        plan.append(row)
    write(args.out / 'batch_plan.json', dict(episodes=plan, training_only=True,
                                           reason='Native policy states; independent validation unchanged'))
    settings = SimpleNamespace(episodes=len(plan), seed=args.seed, validation_ratio=0.,
        source_jitter_mm=0., target_jitter_mm=0., timeout_seconds=1200,
        min_actions=64, allow_static=False, full_validation=True, min_placement_stable_steps=20)
    completed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(collect_and_validate, row, settings) for row in plan]
        for future in as_completed(futures):
            row = future.result()
            completed.append(row)
            save_report(args.out, completed, settings, completed=False)
            print('[NATIVE RECOVERY]', row['episode_id'], row['class'], row['training_eligible'],
                  row.get('validation_error'), flush=True)
    totals = save_report(args.out, completed, settings, completed=True)
    print(json.dumps(totals, indent=2), flush=True)
    return 0 if totals['training_eligible'] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='operation', required=True)
    r = sub.add_parser('reconstruct')
    r.add_argument('--rollout', type=Path, nargs='+', required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--every', type=int, default=16)
    r.add_argument('--min-step', type=int, default=32)
    r.add_argument('--max-step', type=int, default=400)
    c = sub.add_parser('collect')
    c.add_argument('--reconstructed', type=Path)
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--workers', type=int, default=2)
    c.add_argument('--max-snapshots', type=int, default=64)
    c.add_argument('--start-id', type=int, default=510000)
    c.add_argument('--seed', type=int, default=2026110398)
    c.add_argument('--one-snapshot', type=Path)
    args = p.parse_args()
    args.out = args.out.resolve()
    if args.operation == 'reconstruct':
        assert args.every > 0 and 0 < args.min_step <= args.max_step
        reconstruct(args)
    elif args.one_snapshot:
        raise SystemExit(one_recovery(args))
    else:
        assert args.reconstructed and 1 <= args.workers <= 4 and args.max_snapshots > 0
        raise SystemExit(collect(args))


if __name__ == '__main__':
    main()
