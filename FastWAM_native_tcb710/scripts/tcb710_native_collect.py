#!/usr/bin/env python3
"""Collect steadier ordinary demonstrations, with a predeclared episode split.

Run in tcb710_sim. Reuses the existing simulator, expert, recorder and full
quality checks. It never imports a learned policy or supplies truth to one.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import random
import sys
from types import SimpleNamespace

from tcb710_native_data import SIM, read, write, digest

sys.path.insert(0, str(SIM))
from scripts.collect_batch import prepare_plan, atomic_write
from scripts.collect_fastwam_batch import (collect_and_validate, save_report, validate_source_xy,
                                          audit_one, audit_placement_tail)


def report(out, rows, args, plan, completed=False):
    totals = save_report(out, rows, args, completed=completed)
    assigned = {row['episode_id']: row['intended_split'] for row in plan}
    for split in ('train', 'val'):
        good = sorted([row for row in rows if row['training_eligible'] and
                       assigned[row['episode_id']] == split], key=lambda row: row['episode_id'])
        (out / f'{split}_episodes.txt').write_text(''.join(row['episode'] + '\n' for row in good))
        totals['training_episodes' if split == 'train' else 'validation_episodes'] = len(good)
    totals.update(split_assigned_before_collection=True, workers=args.workers,
                  expert_only=True, model_inference_or_acceptance=False)
    totals['important'] = 'Episode split fixed before collection. Failed attempts excluded; no learned policy evaluated.'
    atomic_write(out / 'batch_totals.json', totals)
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--grid-size', type=int, default=14)
    p.add_argument('--seed', type=int, default=20261116)
    p.add_argument('--start-id', type=int, default=530000)
    p.add_argument('--validation-episodes', type=int, default=40)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--workers', type=int, default=1, help='Dedicated collection phase only; never alongside training')
    p.add_argument('--reference-step-cap', type=float, default=0.,
                   help='Offline expert only: use the existing move_to_pose increment override')
    args = p.parse_args()
    args.out, args.config = args.out.resolve(), args.config.resolve()
    assert 2 <= args.grid_size <= 100
    assert 1 <= args.workers <= 4
    assert 0 < args.validation_episodes < args.grid_size**2
    config = read(args.config)
    assert config['motion']['pos_tol'] == .003
    assert 0 <= args.reference_step_cap <= .024
    assert config['motion']['speed_scale'] == (.1 if args.reference_step_cap else .5)
    assert config['recording']['save_physics_states'] and not config['recording']['save_depth']
    settings = SimpleNamespace(episodes=args.grid_size**2, start_episode_id=args.start_id,
        seed=args.seed, source_jitter_mm=20., target_jitter_mm=0., source_center=(.17, -.27),
        target_center=(.17, .27), contact_profile='elliptic5_noslip2',
        timeout_seconds=1200, min_actions=64, min_placement_stable_steps=20,
        allow_static=False, full_validation=True, validation_ratio=0., source_grid_size=args.grid_size,
        workers=args.workers)
    plan = prepare_plan(settings, args.config, args.out, mode='hdf5')
    positions = [(round(.15 + .04*x/(args.grid_size-1), 6),
                  round(-.29 + .04*y/(args.grid_size-1), 6))
                 for x in range(args.grid_size) for y in range(args.grid_size)]
    random.Random(args.seed).shuffle(positions)
    validation_ids = set(random.Random(args.seed+900001).sample(
        range(settings.episodes), args.validation_episodes))
    for i, (row, xy) in enumerate(zip(plan, positions)):
        validate_source_xy(xy)
        row['source_xy_requested'] = list(xy)
        row['command'][row['command'].index('--source-xy')+1] = '%.6f,%.6f' % xy
        if args.reference_step_cap:
            row['command'] = [sys.executable, str(Path(__file__).with_name('tcb710_native_expert_worker.py')),
                '--config', str(args.config), '--output', row['episode'],
                '--source-xy', *map(str, xy), '--seed', str(row['seed']),
                '--reference-step-cap', str(args.reference_step_cap)]
        row['log'] = str(args.out / f"ep{row['episode_id']:07d}_run.log")
        row['intended_split'] = 'val' if i in validation_ids else 'train'
    declaration = dict(episodes=plan, split_assigned_before_collection=True,
        config=str(args.config), config_sha256=digest(args.config),
        instruction='Pick up the wtnmc_box carton and place it in the target bin.',
        heldout_attempts=args.validation_episodes, workers=1,
        expert_settings=dict(pos_tol_m=.003, speed_scale=config['motion']['speed_scale'], depth_recorded=False),
        training_or_policy_inference=False)
    if args.reference_step_cap:
        declaration['expert_settings']['reference_step_cap_m'] = args.reference_step_cap
        declaration['expert_wrapper_sha256'] = digest(Path(__file__).with_name('tcb710_native_expert_worker.py'))
    if args.resume:
        assert read(args.out / 'batch_plan.json') == declaration
        rows = read(args.out / 'batch_summary.json')
        # A partial file from an interrupted attempt is never silently reused.
        assert all(Path(row['episode']).is_file() for row in rows)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / 'batch_plan.json', declaration)
        rows = []
    finished = {row['episode_id'] for row in rows}
    for row in plan:
        if row['episode_id'] in finished or not Path(row['episode']).exists():
            continue
        # A worker can finish after its launcher was stopped. Recover only a
        # fully finalized recording with its normal DONE log, then
        # rerun all content/physics quality checks. No inferred exit code.
        import h5py
        with h5py.File(row['episode'], 'r') as h:
            assert bool(h.attrs['complete'])
            outcome = str(h.attrs['episode_result'])
            assert outcome in ('success', 'observed_failure')
            success = bool(h.attrs['success'])
            assert success == (outcome == 'success')
            status = str(h.attrs['status'])
            result = {key: value for key, value in row.items() if key != 'command'}
            result.update(status=status, task_success=success, **{'class': outcome},
                control_steps=int(h.attrs['action_count']), returncode=None, timed_out=False,
                wall_seconds=None, recovered_from_finalized_hdf5=True,
                subprocess_exit_code='unknown_after_launcher_restart')
        assert f'[DONE] status={status} success={success}' in Path(row['log']).read_text()
        result.update(audit_one(Path(row['episode']), row['source_xy_requested'],
                                min_actions=64, reject_static=True, full_validation=True))
        if success:
            result['terminal_placement'] = audit_placement_tail(Path(row['episode']), 20)
            assert result['terminal_placement']['passed']
        result.update(quality_pass=True, training_eligible=success, validation_error=None)
        rows.append(result)
        finished.add(row['episode_id'])
    report(args.out, rows, settings, plan)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(collect_and_validate, row, settings): row for row in plan
                   if row['episode_id'] not in finished}
        for future in as_completed(pending):
            row = pending[future]
            result = future.result()
            result['intended_split'] = row['intended_split']
            rows.append(result)
            report(args.out, rows, settings, plan)
            print('[STEADY EXPERT]', len(rows), '/', len(plan), row['source_xy_requested'],
                  result['class'], 'quality', result['quality_pass'], 'split', row['intended_split'],
                  'seconds', result.get('wall_seconds'), 'error', result.get('validation_error'), flush=True)
    totals = report(args.out, rows, settings, plan, completed=True)
    print('[STEADY EXPERT DONE]', totals, flush=True)


if __name__ == '__main__':
    main()
