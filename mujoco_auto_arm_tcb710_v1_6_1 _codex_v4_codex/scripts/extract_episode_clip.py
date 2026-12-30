#!/usr/bin/env python3
"""Optionally extract a time-aligned RGB clip from an Episode-only recording.

This is *not* a Skill Transition export. It only accesses original lossless
PNG observations sampled at collection time, and does not resize any image.
An end step or sampling interval not represented by lossless PNGs is rejected.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def extract(episode_dir, *, end_step, clip_len=8, stride_steps=5, output=None):
    root = Path(episode_dir)
    meta = json.loads((root / 'capture_manifest.json').read_text(encoding='utf-8'))
    if meta['schema'] != 'skillwm_full_episode_v2':
        raise ValueError('Requires an Episode-only recording (schema skillwm_full_episode_v2)')
    idx = root / meta['lossless_rgb']['index_file']
    rows = {int(rec['control_step']): rec for line in idx.read_text(encoding='utf-8').splitlines()
            if line.strip() for rec in [json.loads(line)]}
    steps = [int(end_step) - (clip_len-1-i)*stride_steps for i in range(clip_len)]
    missing = [step for step in steps if step not in rows]
    if missing:
        raise ValueError('Missing lossless RGB at steps %s; sample only from saved PNG steps '
                         '(collection stride=%s), without repeating frames' %
                         (missing, meta['lossless_rgb']['stride_steps']))
    stacks = {'external': [], 'wrist': []}
    for step in steps:
        for camera in ('external','wrist'):
            p = root / rows[step][camera+'_png']
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(str(p))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape != (meta['native_image_height'], meta['native_image_width'], 3):
                raise ValueError('Unexpected image shape %s for %s' % (rgb.shape, p))
            stacks[camera].append(rgb)
    values = {'external_rgb': np.stack(stacks['external']),
              'wrist_rgb': np.stack(stacks['wrist']),
              'control_steps': np.asarray(steps, dtype=np.int64),
              'sim_time_s': np.asarray([rows[s]['sim_time_s'] for s in steps], dtype=np.float64)}
    if output:
        dst = Path(output)
        if dst.exists():
            raise FileExistsError('Refusing to overwrite %s' % dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open('wb') as f:
            np.savez_compressed(f, **values)
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('episode')
    ap.add_argument('--end-step', type=int, required=True)
    ap.add_argument('--clip-len', type=int, default=8)
    ap.add_argument('--stride-steps', type=int, default=5)
    ap.add_argument('--out', default=None, help='Optional derived clip NPZ (not a Transition)')
    args = ap.parse_args()
    if args.clip_len <= 0 or args.stride_steps <= 0:
        ap.error('--clip-len and --stride-steps must be positive')
    result = extract(args.episode, end_step=args.end_step, clip_len=args.clip_len,
                     stride_steps=args.stride_steps, output=args.out)
    print(json.dumps({'external_shape': result['external_rgb'].shape,
                      'wrist_shape': result['wrist_rgb'].shape,
                      'steps': result['control_steps'].tolist(),
                      'output': args.out}, ensure_ascii=False))


if __name__ == '__main__':
    main()
