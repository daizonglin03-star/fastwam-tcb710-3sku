#!/usr/bin/env python3
"""Collect expert recoveries from policy snapshots, exclusively for training.

Use independent ordinary episodes for validation. Snapshots within one learned
rollout are correlated and must never be randomly split into train/validation.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def eligible_snapshot_rows(rollout,kind='full_task'):
    """Select causal states for source, release, or held-object corrections."""
    rollout=Path(rollout)
    actions={row['frame']:row for row in
             (json.loads(line) for line in (rollout/'actions.jsonl').read_text().splitlines())}
    result=[]
    for row in json.loads((rollout/'recovery_snapshots.json').read_text()):
        provenance=row['provenance']
        step=provenance['policy_control_step']
        if step==0 or bool(provenance['grasped']) != (kind=='carry'):
            continue
        if step not in actions:
            raise ValueError('Recovery snapshot lacks its executed policy observation')
        if bool(actions[step]['task_success'])==(kind=='release'):
            result.append(row)
    return result


def recover(config, snapshot, output, seed,context_path=None,kind='full_task'):
    from autoarm.config import load
    from autoarm.runner import run
    with np.load(snapshot, allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata_json']))
    provenance = metadata['provenance']
    if bool(provenance['grasped']) != (kind=='carry'):
        raise ValueError('Carry recovery requires a grasped object; other recoveries require an ungrasped object')
    xyz = np.asarray(provenance['object_xyz'], dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError('Invalid recovery object pose')
    cfg = load(config)
    cfg['simulation']['seed'] = seed
    cfg['simulation']['gui'] = False
    cfg['simulation']['playback_rate'] = 0.
    cfg['task']['source_xy_world'] = xyz[:2].tolist()
    context=json.loads(Path(context_path).read_text()) if context_path else None
    if kind=='carry':
        if context is None:
            raise ValueError('Carry continuation requires the original policy context')
        context=dict(context,recovery_kind='carry')
        summary=json.loads((Path(context['source_rollout'])/'rollout_summary.json').read_text())
        cfg['task']['type']='command_sequence'
        cfg['task']['instruction']=summary['instruction']
        cfg['task']['commands']=[dict(action='skill',name=name)
                                 for name in ['LIFT','TRANSFER','LOWER','RELEASE']]
    if kind=='release':
        if context is None:
            raise ValueError('Release continuation requires the original policy context')
        rollout=Path(context['source_rollout'])
        summary=json.loads((rollout/'rollout_summary.json').read_text())
        # Build the configured scene with its valid original source. The saved
        # physical state then restores the object at the goal before recording.
        cfg['task']['source_xy_world']=summary['source_xy']
        actions={row['frame']:row for row in map(json.loads,(rollout/'actions.jsonl').read_text().splitlines())}
        if not actions[context['policy_control_step']]['task_success']:
            raise ValueError('Release continuation requires an observed object at the task goal')
        cfg['task']['type']='command_sequence'
        cfg['task']['instruction']=summary['instruction']
        # Recorded expert release, retreat and settling only. Both the release
        # skill and the final check require the object to remain in the bin.
        cfg['task']['commands']=[dict(action='skill',name='RELEASE'),
                                 dict(action='hold',steps=64),
                                 dict(action='check',condition='can_in_bin')]
    result = run(cfg, output, initial_snapshot=snapshot,initial_policy_context=context)
    return 0 if result['success'] else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/tcb710_realsense_fast.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rollouts', type=Path, nargs='*', default=[])
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--max-snapshots', type=int, default=64)
    p.add_argument('--max-policy-step',type=int,default=0,
                   help='Optional causal prefix limit for failed-grasp correction; zero keeps all eligible snapshots')
    p.add_argument('--start-episode-id', type=int, default=470000)
    p.add_argument('--seed', type=int, default=20261104)
    p.add_argument('--recovery-kind',choices=('full_task','release','carry'),default='full_task',
                   help='Source correction, release/retreat at the goal, or preload/transfer from an actual grasp')
    p.add_argument('--one-snapshot', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--policy-context',type=Path,help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.one_snapshot:
        return recover(args.config, args.one_snapshot, args.out, args.seed,args.policy_context,args.recovery_kind)
    if args.workers < 1 or args.workers > 4 or args.max_snapshots < 1 or args.max_policy_step<0:
        p.error('workers must be 1..4, max-snapshots must be positive')
    from autoarm.physics_trace import file_sha256
    from scripts.collect_fastwam_batch import collect_and_validate, save_report
    from scripts.collect_batch import atomic_write
    from autoarm.recovery_snapshot import context_from_policy_rollout
    snapshots = []
    seen = set()
    for rollout in args.rollouts:
        for row in eligible_snapshot_rows(rollout,args.recovery_kind):
            provenance = row['provenance']
            if args.max_policy_step and provenance['policy_control_step']>args.max_policy_step:
                continue
            path = Path(row['path']).resolve()
            if (bool(provenance['grasped']) != (args.recovery_kind=='carry')
                    or provenance['policy_control_step'] == 0 or path in seen):
                continue
            if file_sha256(path) != row['sha256']:
                raise ValueError('Recovery snapshot checksum mismatch: '+str(path))
            seen.add(path)
            snapshots.append(dict(row,policy_context=context_from_policy_rollout(rollout,provenance['policy_control_step'])))
    if not snapshots:
        p.error('No eligible ungrasped policy snapshots')
    if len(snapshots) > args.max_snapshots:
        snapshots = [snapshots[i] for i in np.linspace(0,len(snapshots)-1,args.max_snapshots,dtype=int)]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan = []
    for i, snapshot in enumerate(snapshots):
        episode_id = args.start_episode_id+i
        episode = out/f'ep{episode_id:07d}.hdf5'
        context_path=out/f'ep{episode_id:07d}_initial_context.json'
        atomic_write(context_path,snapshot['policy_context'])
        row = dict(episode_id=episode_id, seed=args.seed+i, episode=str(episode),
                   log=str(out/f'ep{episode_id:07d}_run.log'),
                   source_xy_requested=snapshot['provenance']['object_xyz'][:2],
                   target_xy_requested=None, offline_recovery=snapshot)
        row['offline_recovery_kind']=args.recovery_kind
        row['command'] = [sys.executable, str(Path(__file__).resolve()),
                          '--config', str(args.config.resolve()), '--out', str(episode),
                          '--one-snapshot', snapshot['path'], '--seed', str(row['seed']),
                          '--recovery-kind',args.recovery_kind,
                          '--policy-context',str(context_path)]
        plan.append(row)
    atomic_write(out/'batch_plan.json',dict(episodes=plan,training_only=True,
        reason='Correlated policy snapshots; independent validation episodes remain held out'))
    settings=SimpleNamespace(episodes=len(plan),seed=args.seed,validation_ratio=0.,
                             source_jitter_mm=0.,target_jitter_mm=0.,timeout_seconds=1200,
                             min_actions=64,allow_static=False,full_validation=True)
    settings.min_placement_stable_steps=20
    completed=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(collect_and_validate,row,settings) for row in plan]
        for future in as_completed(futures):
            row=future.result()
            completed.append(row)
            save_report(out,completed,settings,completed=False)
            print(f'[RECOVERY] {row["episode_id"]} class={row["class"]} '
                  f'eligible={row["training_eligible"]} error={row.get("validation_error")}',flush=True)
    totals=save_report(out,completed,settings,completed=True)
    print(json.dumps(totals,indent=2),flush=True)
    return 0 if totals['training_eligible'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
