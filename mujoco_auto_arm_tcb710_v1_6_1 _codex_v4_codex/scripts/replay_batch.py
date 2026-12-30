#!/usr/bin/env python3
"""Verify recorded Episode state/actions Replay without overwriting raw data."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.build_temporal_index import episode_dirs


def build_replay_cmd(ep, mode, out, tolerance_mm):
    return [sys.executable, str(ROOT / 'main.py'), 'replay',
            '--episode', str(ep.resolve()), '--mode', mode, '--headless',
            '--playback-rate', '10', '--tolerance-mm', str(tolerance_mm),
            '--output', str(out.resolve())]


def replay_one(ep, mode, out, tolerance_mm):
    ep = Path(ep)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError('Replay result already exists: %s' % out)
    log_path = out.parent / (out.name + '.log')
    cmd = build_replay_cmd(ep, mode, out, tolerance_mm)
    with log_path.open('w', encoding='utf-8') as log:
        completed = subprocess.run(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
    report_path = out / 'replay_summary.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else {}
    good = (completed.returncode == 0 and report.get('status') == 'complete'
            and report.get('trajectory_within_tolerance') is True)
    return {'episode': ep.name, 'mode': mode, 'valid': good,
            'returncode': completed.returncode,
            'status': report.get('status', 'missing_report'),
            'trajectory_within_tolerance': report.get('trajectory_within_tolerance'),
            'max_eef_error_mm': (1000.0 * report['max_eef_position_error_m']
                                 if report.get('max_eef_position_error_m') is not None else None),
            'max_object_error_mm': (1000.0 * report['max_object_position_error_m']
                                    if report.get('max_object_position_error_m') is not None else None),
            'error': report.get('error'), 'report': str(report_path), 'log': str(log_path)}


def run_batch(batch, out, *, mode='both', only_success=False, limit=0, workers=1, tolerance_mm=2.0):
    eps = episode_dirs(batch)
    if only_success:
        eligible = []
        for ep in eps:
            summary_path = ep / 'episode_summary.json'
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding='utf-8'))
                if summary.get('task_success', False):
                    eligible.append(ep)
        eps = eligible
    if limit:
        eps = eps[:limit]
    if not eps:
        raise ValueError('No Episodes selected for Replay')
    modes = ('state', 'actions') if mode == 'both' else (mode,)
    out = Path(out)
    if out.exists():
        raise FileExistsError('Refuse overwrite: %s' % out)
    out.mkdir(parents=True, exist_ok=False)
    tasks = [(ep, one_mode, out / ep.name / one_mode) for ep in eps for one_mode in modes]
    rows = []
    with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        futures = {pool.submit(replay_one, ep, one_mode, path, tolerance_mm): (ep.name, one_mode)
                   for ep, one_mode, path in tasks}
        for future in as_completed(futures):
            name, one_mode = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {'episode': name, 'mode': one_mode, 'valid': False,
                       'error': '%s: %s' % (type(exc).__name__, exc)}
            rows.append(row)
            print('[REPLAY BATCH] %s %s valid=%s max_eef_mm=%s' %
                  (name, one_mode, row['valid'], row.get('max_eef_error_mm')), flush=True)
    rows.sort(key=lambda x: (x['episode'], x['mode']))
    report = {'batch': str(Path(batch).resolve()), 'attempted': len(rows),
              'verified': sum(row['valid'] for row in rows), 'results': rows}
    (out / 'batch_replay_summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n',
                                                   encoding='utf-8')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out / 'batch_replay_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print('[REPLAY DONE] verified=%d/%d dir=%s' % (report['verified'], report['attempted'], out))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--mode', choices=('state', 'actions', 'both'), default='both')
    p.add_argument('--only-success', action='store_true')
    p.add_argument('--limit', type=int, default=0, help='Number of Episodes to verify; 0 means all')
    p.add_argument('--workers', type=int, default=1, help='Replay uses separate MuJoCo contexts')
    p.add_argument('--tolerance-mm', type=float, default=2.0)
    args = p.parse_args(argv)
    if not 1 <= args.workers <= 24 or args.limit < 0 or args.tolerance_mm <= 0:
        p.error('Require workers 1..24, limit>=0, tolerance-mm>0')
    try:
        summary = run_batch(args.batch, args.out, mode=args.mode, only_success=args.only_success,
                            limit=args.limit, workers=args.workers, tolerance_mm=args.tolerance_mm)
    except (OSError, ValueError) as exc:
        p.exit(1, '[REPLAY FAIL] %s\n' % exc)
    return 0 if summary['attempted'] == summary['verified'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
