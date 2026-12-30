#!/usr/bin/env python3
"""Audit an Episode batch: timestamps, H265/PNGs, physics and real 8-frame dynamics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_temporal_index import episode_dirs, read_samples, windows_for_episode


def inspect_one(ep, quick=False):
    row = {'episode': ep.name, 'valid': False, 'error': None,
           'status': 'missing_summary', 'task_success': False}
    try:
        summary = json.loads((ep / 'episode_summary.json').read_text(encoding='utf-8'))
        row['status'] = summary.get('status', 'unknown')
        row['task_success'] = bool(summary.get('task_success', False))
        row['control_steps'] = summary.get('control_steps', 0)
        row['first_failed_skill'] = next((s.get('name') for s in summary.get('skill_results', [])
                                          if not s.get('success')), '')
        manifest, samples = read_samples(ep)
        row['frames_per_camera'] = manifest['frames']
        row['lossless_samples_per_camera'] = len(samples)
        row['videos'] = ','.join(sorted(manifest.get('video', {})))
        row['physics_replay'] = 'physics_replay' in manifest
        if row['control_steps'] != manifest['control_steps']:
            raise ValueError('Control step count mismatch')
        if not row['physics_replay']:
            raise ValueError('Physics Replay data missing')
        from scripts.build_temporal_index import windows_for_episode
        clips, metrics = windows_for_episode(ep, hop=1, clip_len=8)
        row['dynamic_8frame_windows'] = len(clips)
        row['total_8frame_windows'] = metrics['considered']
        row['static_skipped'] = metrics['static_skipped']
        row['unique_external_frames'] = len({s['external_rgb_sha256'] for s in samples})
        row['unique_wrist_frames'] = len({s['wrist_rgb_sha256'] for s in samples})
        if manifest['control_steps'] >= 35 and not clips:
            raise ValueError('No dynamic 8-frame clips in BOTH cameras')
        if not quick:
            from scripts.validate_episode import validate
            validate(ep)
        row['valid'] = True
    except Exception as exc:
        row['error'] = '%s: %s' % (type(exc).__name__, exc)
    return row


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(batch, output, quick=False):
    batch = Path(batch)
    episodes = episode_dirs(batch)
    plan_path = batch / 'batch_plan.json'
    planned = []
    if plan_path.is_file():
        planned = json.loads(plan_path.read_text(encoding='utf-8')).get('episodes', [])
    if not episodes and not planned:
        raise ValueError('No Episode directories or batch plan found')
    rows = [inspect_one(ep, quick=quick) for ep in episodes]
    actual_names = {ep.name for ep in episodes}
    for requested in planned:
        ep_name = Path(requested['episode']).name
        if ep_name not in actual_names:
            rows.append({'episode': ep_name, 'valid': False, 'status': 'missing_episode',
                         'task_success': False,
                         'error': 'Batch plan expected Episode, but no Episode directory exists'})
    rows.sort(key=lambda row: row['episode'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = {'episode_count': len(rows),
            'validated_count': sum(r['valid'] for r in rows),
            'task_success_count': sum(r['task_success'] for r in rows),
            'task_failure_count': sum(r['status'] in ('skill_failed', 'target_not_satisfied') for r in rows),
            'censored_count': sum(r['status'] in ('censored_limit', 'interrupted') for r in rows),
            'quick_validation_only': bool(quick),
            'episodes': rows}
    (output / 'audit_summary.json').write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n',
                                               encoding='utf-8')
    write_csv(output / 'audit_episodes.csv', rows)
    print('[AUDIT] episodes=%d valid=%d successful=%d failed=%d censored=%d out=%s' %
          (data['episode_count'], data['validated_count'], data['task_success_count'],
           data['task_failure_count'], data['censored_count'], output), flush=True)
    for row in rows:
        print('[AUDIT EP] %s valid=%s status=%s dynamic_8=%s error=%s' %
              (row['episode'], row['valid'], row['status'], row.get('dynamic_8frame_windows'), row['error']),
              flush=True)
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--quick', action='store_true', help='Skip full PNG/hash/ffprobe validation')
    args = p.parse_args(argv)
    try:
        report = audit(args.batch, args.out, quick=args.quick)
    except (OSError, ValueError) as exc:
        p.exit(1, '[AUDIT FAIL] %s\n' % exc)
    return 0 if report['validated_count'] == report['episode_count'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
