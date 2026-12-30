#!/usr/bin/env python3
"""Create an Episode-grouped index of real 8-frame, 2-camera temporal clips.

Original H265, PNGs, numeric NPZ, action streams, and physics are unchanged.
The derived JSONL is a view into stored frames, not fake/pre-expanded video.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_samples(ep):
    manifest = json.loads((ep / 'capture_manifest.json').read_text(encoding='utf-8'))
    if manifest['schema'] != 'skillwm_full_episode_v2':
        raise ValueError('Episode-only v2 required: %s' % ep)
    info = manifest['lossless_rgb']
    samples = [json.loads(line) for line in (ep / info['index_file']).read_text(encoding='utf-8').splitlines()
               if line.strip()]
    if len(samples) != info['sampled_steps']:
        raise ValueError('Lossless RGB index length mismatch for %s' % ep)
    if not all(samples[i]['control_step'] < samples[i+1]['control_step']
               and samples[i]['sim_time_s'] < samples[i+1]['sim_time_s']
               for i in range(len(samples)-1)):
        raise ValueError('Non-increasing frame step/time in %s' % ep)
    return manifest, samples


def episode_split(ep, key=None):
    """Group by whole Episode; never put windows from one Episode in multiple splits."""
    value = str(key if key is not None else ep.name)
    bucket = int(hashlib.sha256(value.encode('utf-8')).hexdigest()[:12], 16) % 100
    return 'train' if bucket < 70 else 'calibration' if bucket < 85 else 'test'


def windows_for_episode(ep, *, clip_len=8, hop=1, require_dynamic=True, split='auto'):
    ep = Path(ep)
    manifest, samples = read_samples(ep)
    stride = int(manifest['lossless_rgb']['stride_steps'])
    summary_path = ep / 'episode_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else {}
    result = []
    counts = {'considered': 0, 'static_skipped': 0, 'irregular_skipped': 0, 'kept': 0}
    for start in range(0, max(0, len(samples) - clip_len + 1), hop):
        window = samples[start:start + clip_len]
        counts['considered'] += 1
        steps = [int(f['control_step']) for f in window]
        if any(steps[i+1] - steps[i] != stride for i in range(clip_len-1)):
            counts['irregular_skipped'] += 1
            continue
        distinct = {cam: len({f[cam + '_rgb_sha256'] for f in window})
                    for cam in ('external', 'wrist')}
        if require_dynamic and min(distinct.values()) < 2:
            counts['static_skipped'] += 1
            continue
        times = [float(f['sim_time_s']) for f in window]
        if any(times[i+1] <= times[i] for i in range(clip_len-1)):
            raise ValueError('Nonmonotonic clip timestamps in %s' % ep)
        result.append({'episode_id': ep.name, 'episode_path': str(ep.resolve()),
                       'split': episode_split(ep) if split == 'auto' else split,
                       'episode_status': summary.get('status'),
                       'episode_task_success': bool(summary.get('task_success', False)),
                       'clip_len': clip_len, 'raw_hw': [manifest['native_image_height'],
                                                       manifest['native_image_width']],
                       'control_stride_steps': stride,
                       'control_steps': steps, 'sim_time_s': times,
                       'span_seconds': times[-1]-times[0],
                       'unique_rgb_frames': distinct,
                       'external_png': [f['external_png'] for f in window],
                       'wrist_png': [f['wrist_png'] for f in window]})
    counts['kept'] = len(result)
    return result, counts


def episode_dirs(batch):
    return [p for p in sorted(Path(batch).glob('ep[0-9]*')) if p.is_dir()]


def write_index(batch, out, *, clip_len=8, hop=1, require_dynamic=True, split='auto'):
    if split not in ('auto', 'train', 'calibration', 'test'):
        raise ValueError('Unknown dataset split')
    if clip_len < 2 or hop < 1:
        raise ValueError('clip_len>=2, hop>=1 required')
    episodes = episode_dirs(batch)
    if not episodes:
        raise ValueError('No epNNN Episode directories found in %s' % batch)
    out = Path(out)
    if out.exists():
        raise FileExistsError('Refusing to overwrite: %s' % out)
    out.parent.mkdir(parents=True, exist_ok=True)
    totals = {'episodes': len(episodes), 'windows_kept': 0, 'skipped_episodes': [],
              'counts_by_split': {'train': 0, 'calibration': 0, 'test': 0},
              'per_episode': [], 'clip_len': clip_len, 'hop_samples': hop}
    with out.open('w', encoding='utf-8') as stream:
        for ep in episodes:
            if not (ep / 'capture_manifest.json').is_file():
                totals['skipped_episodes'].append({'episode': ep.name, 'reason': 'missing_manifest'})
                continue
            clips, metrics = windows_for_episode(ep, clip_len=clip_len, hop=hop,
                                                 require_dynamic=require_dynamic, split=split)
            for record in clips:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                totals['counts_by_split'][record['split']] += 1
            totals['windows_kept'] += len(clips)
            totals['per_episode'].append({'episode': ep.name, **metrics})
    dest = out.with_suffix('.summary.json')
    dest.write_text(json.dumps(totals, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('[TEMPORAL] episodes=%d clips=%d split=%s output=%s' %
          (totals['episodes'], totals['windows_kept'], totals['counts_by_split'], out), flush=True)
    return totals


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--clip-len', type=int, default=8)
    p.add_argument('--hop-samples', type=int, default=4,
                   help='4 means one new 8-frame clip per second at 20Hz, lossless stride=5')
    p.add_argument('--include-static', action='store_true', help='Do not filter static 8-frame clips')
    p.add_argument('--split', choices=('auto', 'train', 'calibration', 'test'), default='auto',
                   help='Override whole-Episode split; use for separate train/calibration batches')
    args = p.parse_args(argv)
    try:
        summary = write_index(args.batch, args.out, clip_len=args.clip_len,
                              hop=args.hop_samples, require_dynamic=not args.include_static, split=args.split)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, '[TEMPORAL FAIL] %s\n' % exc)
    return 0 if summary['windows_kept'] > 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
