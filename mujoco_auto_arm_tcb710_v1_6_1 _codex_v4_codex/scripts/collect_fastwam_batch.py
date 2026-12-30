#!/usr/bin/env python3
"""TCB710 single-scene Fast-WAM data collection, with true object XY jitter.

This launcher REUSES the latest project's existing ``main.py run --source-xy``
path; it does not modify the scene, robot, cameras, IK or HDF5 writer.
Every episode runs in a fresh subprocess. Original failed/incomplete HDF5
files are retained, but never placed in successful training manifests.

Examples:
  python scripts/collect_fastwam_batch.py --out outputs/fastwam_smoke --episodes 3 --workers 1 --source-jitter-mm 10 --dry-run
  python scripts/collect_fastwam_batch.py --out outputs/fastwam_smoke --episodes 3 --workers 1 --source-jitter-mm 10
  python scripts/collect_fastwam_batch.py --out outputs/fastwam_batch_30 --episodes 30 --workers 2 --source-jitter-mm 20
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.collect_batch import (  # Reuse the proven independent-Episode launcher
    atomic_write,
    collect_one,
    prepare_plan,
    xy_arg,
)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default='configs/tcb710_realsense_fast.json',
                   help='Existing v3 fast HDF5 config, relative to project root')
    p.add_argument('--out', required=True, help='New directory; existing directories are never overwritten')
    p.add_argument('--episodes', type=int, default=30, help='Number of attempted Episodes (not guaranteed successes)')
    p.add_argument('--workers', type=int, default=24,
                   help='Maximum simultaneous MuJoCo jobs. Start with 1; 24 can exhaust GPU memory.')
    p.add_argument('--start-episode-id', type=int, default=100000)
    p.add_argument('--seed', type=int, default=20261029)
    p.add_argument('--source-jitter-mm', type=float, default=10.0,
                   help='Uniform XY jitter around source center, each axis in [-jitter,+jitter] mm. Max 30.')
    p.add_argument('--source-grid-size',type=int,default=0,
                   help='Use a shuffled N by N position grid within the jitter extent; episodes must equal N squared')
    p.add_argument('--target-jitter-mm', type=float, default=0.0,
                   help='Optional target XY jitter (max 20 mm); keep 0 for first experiments.')
    p.add_argument('--source-center', type=xy_arg, default=(0.17, -0.27))
    p.add_argument('--target-center', type=xy_arg, default=(0.17, 0.27))
    p.add_argument('--contact-profile', default='elliptic5_noslip2',
                   choices=('baseline', 'elliptic5', 'elliptic5_noslip2'))
    p.add_argument('--timeout-seconds', type=int, default=1200)
    p.add_argument('--min-actions', type=int, default=64,
                   help='Quality gate; must also satisfy Fast-WAM 32-action window.')
    p.add_argument('--min-placement-stable-steps', type=int, default=20,
                   help='Require this many final released, stationary in-bin observations for successful training episodes')
    p.add_argument('--validation-ratio', type=float, default=0.2,
                   help='Hold out distinct successful Episodes, not overlapped windows.')
    p.add_argument('--allow-static', action='store_true',
                   help='Disable rejection of nonmoving camera streams (not recommended).')
    p.add_argument('--full-validation', action='store_true',
                   help='Read every RGB/depth frame and check full v3 invariants (slower).')
    p.add_argument('--dry-run', action='store_true',
                   help='Print seeded Episode positions, commands, and safety margins; no simulation runs.')
    return p


def config_and_plan(args):
    from autoarm.config import load
    cfg_path = Path(args.config).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg_path = cfg_path.resolve()
    cfg = load(cfg_path)
    if cfg['simulation']['robot'] != 'TCB710':
        raise ValueError('This script requires TCB710')
    if cfg['simulation']['object_scene'] != 'products':
        raise ValueError('Expected products scene with wtnmc_box as primary Can object')
    if cfg['task']['type'] != 'pick_place_can':
        raise ValueError('Expected task.type=pick_place_can')
    if cfg['recording']['mode'] != 'hdf5':
        raise ValueError('Expected recording.mode=hdf5 for Fast-WAM export')
    if not (cfg['recording']['save_physics_states'] and cfg['recording']['save_depth']
            and cfg['recording'].get('save_ground_truth', True)):
        raise ValueError('Physics states, depth and ground truth must be enabled')
    if cfg['motion']['grasp_speed_profile'] != 'adaptive':
        raise ValueError('Use the established adaptive-grasp config')
    if cfg['simulation']['control_hz'] != 20:
        raise ValueError('Fast-WAM HDF5 adapter expects 20Hz')
    if (cfg['simulation']['camera_width'], cfg['simulation']['camera_height']) != (640, 480):
        raise ValueError('This project validator requires native 640x480 RGB-D')
    if cfg['task'].get('source_xy_world') is not None or cfg['task'].get('target_xy_world') is not None:
        raise ValueError('Keep source/target overrides in CLI flags, not the base config')
    if any(float(v) != 0.0 for v in cfg['task'].get('target_offset_xy', [0, 0])):
        raise ValueError('Base target_offset_xy must be zero')

    out = Path(args.out).expanduser()
    if not out.is_absolute():
        out = ROOT / out
    out = out.resolve()
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite existing output directory: {out}')

    plan = prepare_plan(args, cfg_path, out, mode='hdf5')
    grid_size=getattr(args,'source_grid_size',0)
    if grid_size:
        if not 2<=grid_size<=100 or args.episodes!=grid_size**2:
            raise ValueError('source-grid-size must be 2..100 and episodes must equal its square')
        offsets=[args.source_jitter_mm/1000.*(-1+2*i/(grid_size-1)) for i in range(grid_size)]
        positions=[(x,y) for x in offsets for y in offsets]
        random.Random(args.seed).shuffle(positions)
        for row,(dx,dy) in zip(plan,positions):
            xy=[round(args.source_center[0]+dx,6),round(args.source_center[1]+dy,6)]
            row['source_xy_requested']=xy
            argument=row['command'].index('--source-xy')+1
            row['command'][argument]='%.6f,%.6f'%tuple(xy)
    if args.source_jitter_mm <= 0:
        raise ValueError('Specify --source-jitter-mm > 0 for diverse object positions')
    for row in plan:
        row['log'] = str(out / f"ep{row['episode_id']:07d}_run.log")
        assert row['source_xy_requested'] is not None
        validate_source_xy(row['source_xy_requested'])
        if row['target_xy_requested'] is not None:
            validate_target_xy(row['target_xy_requested'])
    positions = {tuple(row['source_xy_requested']) for row in plan}
    if grid_size and len(positions)!=len(plan):
        raise ValueError('Source grid positions collapse at command precision; increase the jitter extent')
    if len(plan) > 1 and len(positions) < 2:
        raise ValueError('Generated positions not diverse')
    return out, cfg_path, plan


def validate_source_xy(xy):
    """Static conservative footprint preflight; runtime checks actual MuJoCo scene."""
    from autoarm.product_assets import PRODUCTS
    x, y = map(float, xy)
    if not all(math.isfinite(v) for v in (x, y)):
        raise ValueError('Nonfinite source XY')
    half_x, half_y, _ = PRODUCTS[0].half_size
    # Actual bin size and source center from TCB710Env, plus established 5mm margin.
    if abs(x - .17) > .48/2 - half_x - .005 or abs(y + .27) > .50/2 - half_y - .005:
        raise ValueError(f'Source XY outside source region: {xy}')
    # Avoid initial overlap with the two untouched boxes. An additional 10 mm
    # separation is enforced on their axis-aligned bounding boxes.
    gap = .010
    for other in PRODUCTS[1:]:
        ox, oy = other.xy
        ohx, ohy, _ = other.half_size
        if abs(x - ox) < half_x + ohx + gap and abs(y - oy) < half_y + ohy + gap:
            raise ValueError(f'Source XY too close to {other.key}: {xy}')


def validate_target_xy(xy):
    from autoarm.product_assets import PRODUCTS
    x, y = map(float, xy)
    half_x, half_y, _ = PRODUCTS[0].half_size
    # Exact bounds from configure_world: bsize[:2] / 4 - half - .005.
    if abs(x - .17) > .48/4 - half_x - .005 or abs(y - .27) > .50/4 - half_y - .005:
        raise ValueError(f'Target XY outside permitted goal region: {xy}')


def audit_one(path, source_requested, *, min_actions=64, reject_static=True,
              full_validation=False):
    """Confirm the object REALLY moved in the saved episode, not only CLI args."""
    from autoarm.fastwam_adapter import audit_hdf5
    import h5py
    import numpy as np

    audit = audit_hdf5(path, reject_static=reject_static)
    if audit.actions < min_actions:
        raise ValueError(f'Too few actual controller actions: {audit.actions} < {min_actions}')
    with h5py.File(path, 'r') as h:
        if 'object/can_pose' not in h:
            raise ValueError('Missing saved primary object pose ground truth')
        first_pose = np.asarray(h['object/can_pose'][0], dtype=float)
        actual_xy = first_pose[:2]
        requested_xy = np.asarray(source_requested, dtype=float)
        if not np.allclose(actual_xy, requested_xy, rtol=0, atol=0.001):
            raise ValueError(f'Object was not placed at requested XY: '
                             f'requested={requested_xy.tolist()} actual={actual_xy.tolist()}')
        goal = json.loads(h['task'].attrs['goal_json'])
        resolved = goal.get('resolved', {})
        pose = np.asarray(resolved.get('source_pose_world_xyzw', []), dtype=float)
        if pose.shape != (7,) or not np.allclose(pose[:2], actual_xy, atol=0.001, rtol=0):
            raise ValueError('Task metadata and recorded initial object pose disagree')
        source_xyz = np.asarray(resolved.get('source_xyz_actual', []), dtype=float)
        if source_xyz.shape != (3,) or not np.allclose(source_xyz[:2], actual_xy, atol=0.001, rtol=0):
            raise ValueError('configure_world source_xyz_actual disagrees with recorded pose')
        result = {
            'initial_object_xyz': [round(float(x), 6) for x in first_pose[:3]],
            'initial_object_xy_error_mm': round(float(np.max(np.abs(actual_xy - requested_xy)) * 1000), 5),
            'instruction': audit.instruction,
            'actions': audit.actions, 'observations': audit.observations,
            'raw_complete_windows': audit.raw_complete_windows,
            'lerobot_complete_windows': audit.lerobot_complete_windows,
            'cameras_dynamic': audit.cameras_dynamic,
            'episode_result': audit.episode_result,
            'valid_hdf5': True,
        }
    if full_validation:
        from autoarm.hdf5_episode import validate_episode
        full = validate_episode(path)
        if not full.get('verified') or not full.get('time_alignment'):
            raise ValueError('Full v3 validation failed')
        result['full_validation'] = True
    return result


def audit_placement_tail(path, required_steps=20):
    """Training quality only; no simulator truth is added to policy inputs."""
    import h5py
    import numpy as np

    if type(required_steps) is not int or required_steps < 1:
        raise ValueError('Placement quality requires a positive number of stable steps')
    with h5py.File(path, 'r') as episode:
        inside = np.asarray(episode['contact/in_target'], dtype=bool)
        grasped = np.asarray(episode['contact/grasped'], dtype=bool)
        velocity = np.asarray(episode['object/can_velocity'], dtype=float)
    if (inside.ndim != 1 or not len(inside) or grasped.shape != inside.shape
            or velocity.shape != (len(inside), 6) or not np.isfinite(velocity).all()):
        raise ValueError('Invalid placement quality telemetry')
    speed = np.linalg.norm(velocity[:, :3], axis=1)
    stable = inside & ~grasped & (speed < .02)
    failed = np.flatnonzero(~stable)
    tail = len(stable) if not len(failed) else len(stable)-1-int(failed[-1])
    return dict(passed=tail >= required_steps, tail_stable_steps=tail,
                required_steps=required_steps, criterion='released_stationary_tail_v1',
                final_speed_m_s=float(speed[-1]))


def collect_and_validate(row, args):
    result = collect_one(row, args.timeout_seconds)
    result['quality_pass'] = False
    result['training_eligible'] = False
    result['validation_error'] = None
    episode_path = Path(row['episode'])
    if not episode_path.is_file():
        result['validation_error'] = 'HDF5 output missing'
        return result
    try:
        info = audit_one(episode_path, row['source_xy_requested'], min_actions=args.min_actions,
                         reject_static=not args.allow_static,
                         full_validation=args.full_validation)
        result.update(info)
        stable_steps = getattr(args, 'min_placement_stable_steps', 0)
        if result.get('class') == 'success' and stable_steps:
            result['terminal_placement'] = audit_placement_tail(episode_path, stable_steps)
            if not result['terminal_placement']['passed']:
                raise ValueError('Released stationary placement tail has only '
                                 f"{result['terminal_placement']['tail_stable_steps']} steps; requires {stable_steps}")
        result['quality_pass'] = True
        result['training_eligible'] = (result.get('class') == 'success'
                                       and info['episode_result'] == 'success')
    except Exception as exc:
        result['validation_error'] = f'{type(exc).__name__}: {exc}'
    return result


def split_success(rows, *, ratio, seed):
    good = [r for r in rows if r.get('training_eligible')]
    good.sort(key=lambda r: r['episode_id'])
    rng = random.Random(seed + 900001)
    rng.shuffle(good)
    nv = min(len(good) - 1, max(1, round(len(good)*ratio))) if len(good) >= 2 and ratio > 0 else 0
    valid = sorted(good[:nv], key=lambda r: r['episode_id'])
    train = sorted(good[nv:], key=lambda r: r['episode_id'])
    assert set(r['episode_id'] for r in train).isdisjoint(r['episode_id'] for r in valid)
    return train, valid


def write_csv(path, rows):
    fields = [
        'episode_id', 'seed', 'class', 'quality_pass', 'training_eligible', 'status',
        'episode_result', 'source_xy_requested', 'initial_object_xyz',
        'initial_object_xy_error_mm', 'target_xy_requested', 'actions', 'observations',
        'lerobot_complete_windows', 'cameras_dynamic', 'returncode', 'timed_out',
        'wall_seconds', 'failure_reason', 'validation_error', 'episode', 'log',
    ]
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    with tmp_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row.get(k), (list, dict))
                             else row.get(k) for k in fields})
    tmp_path.replace(path)


def save_report(out, rows, args, *, completed=False):
    rows = sorted(rows, key=lambda r: r['episode_id'])
    atomic_write(out / 'batch_summary.json', rows)
    write_csv(out / 'episodes.csv', rows)
    train, val = split_success(rows, ratio=args.validation_ratio, seed=args.seed)
    (out / 'train_episodes.txt').write_text(''.join(row['episode'] + '\n' for row in train), encoding='utf-8')
    (out / 'val_episodes.txt').write_text(''.join(row['episode'] + '\n' for row in val), encoding='utf-8')
    counts = {c: sum(r.get('class') == c for r in rows)
              for c in ('success', 'observed_failure', 'censored', 'technical_error')}
    total = {
        'completed': completed, 'attempts_planned': args.episodes,
        'attempts_finished': len(rows), 'counts': counts,
        'quality_pass': sum(bool(r.get('quality_pass')) for r in rows),
        'training_eligible': sum(bool(r.get('training_eligible')) for r in rows),
        'training_episodes': len(train), 'validation_episodes': len(val),
        'distinct_successful_initial_xy': len({tuple(r['source_xy_requested']) for r in rows
                                               if r.get('training_eligible')}),
        'source_jitter_mm': args.source_jitter_mm,
        'source_grid_size':getattr(args,'source_grid_size',0),
        'target_jitter_mm': args.target_jitter_mm,
        'split_unit': 'independent Episode',
        'important': 'Train/val split only after successful quality audit. No model training done here.',
    }
    atomic_write(out / 'batch_totals.json', total)
    return total


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if not 1 <= args.episodes <= 100000 or not 1 <= args.workers <= 24:
        p.error('episodes must be 1..100000, workers 1..24')
    if args.start_episode_id < 0 or args.seed < 0 or args.timeout_seconds < 30:
        p.error('start-episode-id, seed must be >=0, timeout >=30')
    if not 0 < args.source_jitter_mm <= 30 or not 0 <= args.target_jitter_mm <= 20:
        p.error('source jitter must be (0,30] mm; target jitter [0,20] mm')
    if not 0 <= args.validation_ratio < 1 or args.min_actions < 32:
        p.error('validation-ratio must be [0,1) and min-actions >=32')
    if args.min_placement_stable_steps < 1:
        p.error('min-placement-stable-steps must be positive')
    try:
        out, cfg, plan = config_and_plan(args)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'output': str(out), 'config': str(cfg),
                          'workers_requested': args.workers, 'episodes': [
                              {'episode_id': r['episode_id'], 'seed': r['seed'],
                               'source_xy': r['source_xy_requested'],
                               'target_xy': r['target_xy_requested'],
                               'command': r['command']} for r in plan]}, indent=2, ensure_ascii=False))
        return 0
    out.mkdir(parents=True, exist_ok=False)
    atomic_write(out / 'batch_plan.json', {
        'config': str(cfg), 'jitter_mm': {'source': args.source_jitter_mm,
                                       'target': args.target_jitter_mm},
        'seed': args.seed, 'workers': args.workers,
        'source_grid_size':args.source_grid_size,
        'episodes': plan, 'note': 'Object XY changed BEFORE recording via main.py --source-xy.'
    })
    completed = []
    print(f'[FASTWAM BATCH] attempts={len(plan)} workers={args.workers} '
          f'source_jitter=+/-{args.source_jitter_mm}mm output={out}', flush=True)
    if args.workers > 2:
        print('[CAUTION] MuJoCo EGL jobs are GPU-heavy; first test --workers 1 or 2. '
              '24 processes are NOT guaranteed to fit RTX 5090 memory.', flush=True)
    with ThreadPoolExecutor(max_workers=min(args.workers, len(plan))) as pool:
        futures = {pool.submit(collect_and_validate, row, args): row for row in plan}
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {k: v for k, v in row.items() if k != 'command'}
                result.update({'returncode': -1, 'class': 'technical_error',
                               'status': 'launcher_exception', 'task_success': False,
                               'quality_pass': False, 'training_eligible': False,
                               'validation_error': f'{type(exc).__name__}: {exc}'})
            completed.append(result)
            summary = save_report(out, completed, args, completed=False)
            print(f"[EPISODE] {result['episode_id']:07d} "
                  f"class={result.get('class')} valid={result.get('quality_pass')} "
                  f"train_eligible={result.get('training_eligible')} "
                  f"actions={result.get('actions', '?')} "
                  f"source={result.get('source_xy_requested')} "
                  f"error={result.get('validation_error') or result.get('failure_reason') or ''}", flush=True)
    final = save_report(out, completed, args, completed=True)
    print('\n========== FASTWAM BATCH SUMMARY ==========', flush=True)
    print(json.dumps(final, indent=2, ensure_ascii=False), flush=True)
    print(f'Batch files: {out}', flush=True)
    # Preserve nonzero exit for infra/data errors; observed physical failures
    # are valid experiment outcomes and are retained outside expert splits.
    return 1 if not final['training_eligible'] or final['counts']['technical_error'] or final['counts']['censored'] or any(
        r.get('class') == 'success' and not r.get('training_eligible') for r in completed
    ) else 0


if __name__ == '__main__':
    raise SystemExit(main())
