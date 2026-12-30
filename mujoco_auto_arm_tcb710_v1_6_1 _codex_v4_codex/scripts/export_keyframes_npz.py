#!/usr/bin/env python3
"""Export optional SkillWM Transition NPZ files from *lossless* PNG windows.

No resizing is performed. 640x480 native RGB images are preserved, and any
model-specific resize/crop belongs in a shared train/inference preprocessor.
Incomplete Before/After windows and unknown outcomes are not exported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

SKILLS = ('APPROACH', 'GRASP', 'LIFT', 'TRANSFER', 'LOWER', 'RELEASE')


def _window_stack(root, window, camera):
    frames = []
    for frame in window['frames']:
        bgr = cv2.imread(str(root / frame[camera+'_png']), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(str(root / frame[camera+'_png']))
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.stack(frames, axis=0).astype(np.uint8)


def export(episode_dir, output_dir):
    root, out = Path(episode_dir), Path(output_dir)
    manifest = root / 'capture_manifest.json'
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding='utf-8'))
        if meta.get('schema') == 'skillwm_full_episode_v2':
            raise ValueError('This is an Episode-only recording, not Skill windows. '
                             'Use scripts/extract_episode_clip.py for optional RGB clips.')
    out.mkdir(parents=True, exist_ok=True)
    windows = [json.loads(row) for row in (root/'keyframes'/'windows.jsonl').read_text().splitlines() if row.strip()]
    paired = {}
    for item in windows:
        paired.setdefault(item['skill'], {})[item['phase']] = item
    summary = json.loads((root/'episode_summary.json').read_text())
    results = {x['name']: x for x in summary.get('skill_results', [])}
    with np.load(root/'episode_numeric.npz', allow_pickle=False) as n:
        numeric = {k: n[k] for k in n.files}
    written = []
    for skill, windows_for_skill in paired.items():
        if 'before' not in windows_for_skill or 'after' not in windows_for_skill:
            continue
        before, after = windows_for_skill['before'], windows_for_skill['after']
        if not before['complete'] or not after['complete']:
            print('[SKIP] %s incomplete 8-frame history' % skill)
            continue
        if skill not in results:
            print('[SKIP] %s no observed skill outcome (may be censored)' % skill)
            continue
        info = results[skill]
        st, en = int(info['start_step']), int(info['end_step'])
        if st < 0 or en < st or en >= len(numeric['eef_pose_xyz_xyzw']):
            raise ValueError('Invalid control step range for %s' % skill)
        # Motion includes pre-action pose and all real post-action poses in skill.
        first_action = st
        last_action = en
        name = '%s_%s.npz' % (root.name, skill)
        dest = out / name
        if dest.exists():
            raise FileExistsError(str(dest))
        with dest.open('wb') as f:
            np.savez_compressed(f,
                before_external=_window_stack(root, before, 'external'),
                before_wrist=_window_stack(root, before, 'wrist'),
                after_external=_window_stack(root, after, 'external'),
                after_wrist=_window_stack(root, after, 'wrist'),
                before_steps=np.asarray(before['actual_steps'], dtype=np.int64),
                after_steps=np.asarray(after['actual_steps'], dtype=np.int64),
                before_times_s=np.asarray([x['sim_time_s'] for x in before['frames']], dtype=np.float64),
                after_times_s=np.asarray([x['sim_time_s'] for x in after['frames']], dtype=np.float64),
                motion_xyz_xyzw=numeric['eef_pose_xyz_xyzw'][st:en+1],
                motion_time_s=numeric['observation_sim_time_s'][st:en+1],
                action=numeric['action'][first_action:last_action],
                action_start_time_s=numeric['action_start_sim_time_s'][first_action:last_action],
                action_end_time_s=numeric['action_end_sim_time_s'][first_action:last_action],
                skill_name=np.asarray(skill),
                skill_id=np.int64(SKILLS.index(skill) if skill in SKILLS else -1),
                success=np.int8(bool(info['success'])),
                original_image_size_hw=np.asarray([480, 640], dtype=np.int64))
        written.append(dest)
        print('[SAVED]', dest)
    print('[DONE] %d Transition NPZ, original episode unchanged' % len(written))
    return written


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('episode')
    p.add_argument('--out', required=True)
    a=p.parse_args()
    export(a.episode, a.out)
