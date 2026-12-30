#!/usr/bin/env python3
"""Batch TCB710 Episode collection, preserving the proven v1.6.8 control settings.

Each Episode runs in its own Python process. Default --workers=24 is a
scheduling limit, NOT a guarantee that 24 concurrent EGL+FFmpeg jobs fit.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def xy_arg(value):
    try:
        xs = [float(v.strip()) for v in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected X,Y numbers') from exc
    if len(xs) != 2 or not all(abs(x) < 10 for x in xs):
        raise argparse.ArgumentTypeError('Expected finite X,Y pair')
    return tuple(xs)


def classify(status, task_success, returncode, *, episode_result=None, complete=None):
    if episode_result is not None:
        # CLI uses 1 for an executed task that did not succeed (including
        # observed physical failure and censoring), not just process errors.
        if not complete or returncode not in (0, 1):
            return 'technical_error'
        if episode_result == 'success':
            return 'success' if task_success and returncode == 0 else 'technical_error'
        return {'observed_failure': 'observed_failure', 'truncated': 'censored',
                'technical_error': 'technical_error'}.get(episode_result, 'technical_error')
    if status == 'success' and task_success and returncode == 0:
        return 'success'
    if status in ('skill_failed', 'target_not_satisfied', 'command_failed', 'collision_blocked'):
        return 'observed_failure'
    if status in ('censored_limit', 'interrupted', 'partial_sequence_completed'):
        return 'censored'
    return 'technical_error'


def prepare_plan(args, config, out, mode='hdf5'):
    rows = []
    for i in range(args.episodes):
        episode_id, seed = args.start_episode_id + i, args.seed + i
        rng = random.Random(seed * 1000003 + episode_id)
        source = None
        target = None
        if args.source_jitter_mm > 0:
            d = args.source_jitter_mm / 1000.0
            source = [round(args.source_center[0] + rng.uniform(-d, d), 6),
                      round(args.source_center[1] + rng.uniform(-d, d), 6)]
        if args.target_jitter_mm > 0:
            d = args.target_jitter_mm / 1000.0
            target = [round(args.target_center[0] + rng.uniform(-d, d), 6),
                      round(args.target_center[1] + rng.uniform(-d, d), 6)]
        episode = out / ('ep%07d%s' % (episode_id, '.hdf5' if mode == 'hdf5' else ''))
        logfile = out / ('ep%07d_run.log' % episode_id) if mode != 'hdf5' else None
        cmd = [sys.executable, str(ROOT / 'main.py'), 'run', '--config', str(config),
               '--headless', '--playback-rate', '0', '--seed', str(seed),
               '--contact-profile', args.contact_profile, '--output', str(episode)]
        if source is not None:
            cmd += ['--source-xy', '%.6f,%.6f' % tuple(source)]
        if target is not None:
            cmd += ['--target-xy', '%.6f,%.6f' % tuple(target)]
        rows.append({'episode_id': episode_id, 'seed': seed, 'episode': str(episode),
                     'log': str(logfile) if logfile is not None else None, 'source_xy_requested': source,
                     'target_xy_requested': target, 'contact_profile': args.contact_profile,
                     'config': str(config), 'command': cmd})
    return rows


def atomic_write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def collect_one(row, timeout_seconds):
    episode = Path(row['episode'])
    logfile = Path(row['log']) if row['log'] else None
    started = time.perf_counter()
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    timed_out = False
    with (logfile.open('w', encoding='utf-8') if logfile is not None else
          tempfile.TemporaryFile(mode='w+', encoding='utf-8')) as log:
        process = subprocess.Popen(row['command'], cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = 124
            log.write('\n[BATCH] Episode subprocess group timed out.\n')
        if logfile is None and code:
            log.flush()
            log.seek(0)
            print(log.read()[-4000:], flush=True)
    summary = {}
    summary_path = episode / 'episode_summary.json'
    if episode.is_file():
        import h5py
        try:
            with h5py.File(episode, 'r') as f:
                summary = dict(f.attrs)
                summary['control_steps'] = int(f.attrs.get('control_steps', f.attrs.get('action_count', 0)))
                ts = f['motion_timestamp']
                summary['sim_elapsed_s'] = float(ts[-1]-ts[0]) if len(ts) else 0
        except (OSError, KeyError, ValueError):
            pass
    elif summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            pass
    status = summary.get('status', 'missing_summary')
    task_success = bool(summary.get('task_success', summary.get('success', False)))
    result = {key: value for key, value in row.items() if key != 'command'}
    episode_class = classify(status, task_success, code)
    if summary.get('schema') == 'autoarm_hdf5_episode_v3':
        episode_class = classify(status, task_success, code,
            episode_result=summary.get('episode_result', 'incomplete'), complete=summary.get('complete', False))
    result.update({'returncode': code, 'timed_out': timed_out,
                   'status': status, 'task_success': task_success,
                   'class': episode_class,
                   'control_steps': summary.get('control_steps', 0),
                   'sim_elapsed_s': summary.get('sim_elapsed_s'),
                   'failure_reason': summary.get('failure_reason'),
                   'world_setup': summary.get('world_setup'),
                   'first_failed_skill': next((s.get('name') for s in summary.get('skill_results', [])
                                               if not s.get('success')), None),
                   'wall_seconds': round(time.perf_counter() - started, 3)})
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/tcb710_realsense_fast.json')
    p.add_argument('--out', required=True)
    p.add_argument('--episodes', type=int, default=1)
    p.add_argument('--workers', type=int, default=24)
    p.add_argument('--start-episode-id', type=int, default=100000)
    p.add_argument('--seed', type=int, default=20261023)
    p.add_argument('--contact-profile', choices=('baseline', 'elliptic5', 'elliptic5_noslip2'),
                   default='elliptic5_noslip2')
    p.add_argument('--source-jitter-mm', type=float, default=0.0,
                   help='Per-Episode uniform source X/Y jitter in +/-mm (0 keeps proven scene)')
    p.add_argument('--target-jitter-mm', type=float, default=0.0,
                   help='Per-Episode uniform target X/Y jitter in +/-mm')
    p.add_argument('--source-center', type=xy_arg, default=(0.17, -0.27))
    p.add_argument('--target-center', type=xy_arg, default=(0.17, 0.27))
    p.add_argument('--timeout-seconds', type=int, default=1200)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)
    if not 1 <= args.episodes <= 100000 or not 1 <= args.workers <= 24:
        p.error('--episodes must be 1..100000; --workers must be 1..24')
    if args.start_episode_id < 0 or args.seed < 0 or args.timeout_seconds < 30:
        p.error('Episode IDs, seeds and timeout must be nonnegative and timeout >=30s')
    if not 0 <= args.source_jitter_mm <= 30 or not 0 <= args.target_jitter_mm <= 20:
        p.error('Jitter must be 0..30mm (source), 0..20mm (target)')
    cfg_path = Path(args.config).expanduser()
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg_path = cfg_path.resolve()
    from autoarm.config import load
    config = load(cfg_path)
    if (config['simulation']['robot'] != 'TCB710'
            or config['recording']['mode'] not in ('episode', 'hdf5')
            or config['motion']['grasp_speed_profile'] != 'adaptive'
            or not config['recording']['save_physics_states']):
        p.error('Use TCB710, hdf5/episode capture, adaptive GRASP and physics states (fast config)')
    out = Path(args.out).expanduser()
    if not out.is_absolute():
        out = ROOT / out
    out = out.resolve()
    if out.exists():
        p.error('Refusing to overwrite existing batch: %s' % out)
    hdf5_mode = config['recording']['mode'] == 'hdf5'
    plan = prepare_plan(args, cfg_path, out, mode=config['recording']['mode'])
    if args.dry_run:
        print(json.dumps({'workers': args.workers, 'episodes': plan}, indent=2))
        return 0
    out.mkdir(parents=True, exist_ok=False)
    if not hdf5_mode:
        atomic_write(out / 'batch_plan.json', {'config': str(cfg_path), 'workers': args.workers,
                                             'episodes': plan, 'note': 'Seed alone does not move the TCB710 can.'})
    completed = []
    print('[BATCH] episodes=%d workers=%d contact=%s source_jitter_mm=%.2f' %
          (args.episodes, args.workers, args.contact_profile, args.source_jitter_mm), flush=True)
    with ThreadPoolExecutor(max_workers=min(args.workers, args.episodes)) as pool:
        jobs = {pool.submit(collect_one, row, args.timeout_seconds): row for row in plan}
        for future in as_completed(jobs):
            row = jobs[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {key: value for key, value in row.items() if key != 'command'}
                result.update({'returncode': -1, 'class': 'technical_error', 'status': 'launcher_error',
                               'task_success': False, 'error': '%s: %s' % (type(exc).__name__, exc)})
            completed.append(result)
            completed.sort(key=lambda r: r['episode_id'])
            if not hdf5_mode:
                atomic_write(out / 'batch_summary.json', completed)
            print('[EPISODE] %07d class=%s status=%s steps=%s' %
                  (result['episode_id'], result['class'], result['status'],
                   result.get('control_steps', '?')), flush=True)
    counts = {name: sum(r['class'] == name for r in completed)
              for name in ('success', 'observed_failure', 'censored', 'technical_error')}
    if not hdf5_mode:
        atomic_write(out / 'batch_totals.json', {'episodes': len(completed), 'counts': counts,
                                             'contact_profile': args.contact_profile,
                                             'source_jitter_mm': args.source_jitter_mm,
                                             'target_jitter_mm': args.target_jitter_mm})
    print('[BATCH DONE] %s out=%s' % (counts, out), flush=True)
    return 1 if counts['technical_error'] or counts['censored'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
