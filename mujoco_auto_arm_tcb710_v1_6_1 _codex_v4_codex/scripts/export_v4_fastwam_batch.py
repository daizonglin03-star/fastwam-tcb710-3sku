#!/usr/bin/env python3
"""Strict v4 Fast-WAM batch -> separate LeRobot 3.0 train/validation exports.

Runs from TCB710 v4 root. Requires 'lerobot[dataset]>=0.6,<0.7' only for
actual exports, NOT for the --check-only audit. Never edits the source HDF5.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from autoarm.fastwam_action_contract import (TARGET_ACTION_SPACE, LEGACY_ACTION_SPACE,
                                             EEF_OFFSET_ACTION_SPACE,
                                             EEF_STATE_SPACE,JOINT_STATE_SPACE)


def local_episode(batch, entry):
    """Prefer batch-local episodes when the project has been copied."""
    original = Path(entry).expanduser()
    local = batch / original.name
    return (local if local.is_file() else original).resolve()


def read_split(batch: Path) -> tuple[list[Path], list[Path]]:
    import h5py
    from autoarm.action_normalization import MINMAX_ACTION_SPACE, CONTROLLER_ACTION
    from autoarm.fastwam_adapter import audit_hdf5

    summary = batch / 'batch_summary.json'
    totals = batch / 'batch_totals.json'
    if not summary.is_file() or not totals.is_file():
        raise ValueError('Missing batch_summary.json / batch_totals.json: collect v4 Episodes first')
    records = json.loads(summary.read_text(encoding='utf-8'))
    meta = json.loads(totals.read_text(encoding='utf-8'))
    if not meta.get('completed') or int(meta.get('attempts_finished', -1)) != int(meta.get('attempts_planned', -2)):
        raise ValueError('Collection not complete; do not export a partial batch')
    if len(records) != meta['attempts_finished']:
        raise ValueError('Batch summary length differs from completed attempt count')
    successes = {local_episode(batch, r['episode']): r for r in records
                 if r.get('training_eligible') and r.get('quality_pass') and r.get('class') == 'success'}
    if not successes:
        raise ValueError('No validated successful v4 Episode')
    def load_manifest(name: str) -> list[Path]:
        f = batch / name
        if not f.is_file():
            raise FileNotFoundError(f)
        p = [local_episode(batch, line.strip()) for line in f.read_text(encoding='utf-8').splitlines() if line.strip()]
        if len(set(p)) != len(p):
            raise ValueError(f'Duplicate HDF5 in {name}')
        return p
    train, val = load_manifest('train_episodes.txt'), load_manifest('val_episodes.txt')
    if not train or not val:
        raise ValueError('Need at least one successful v4 train Episode AND one held-out val Episode')
    if set(train) & set(val) or (set(train) | set(val)) != set(successes):
        raise ValueError('Train/val manifests leak, omit or include ineligible Episodes')
    for file in train + val:
        if not file.is_file():
            raise FileNotFoundError(file)
        audit = audit_hdf5(file, reject_static=True)
        if audit.episode_result != 'success' or audit.actions != int(successes[file]['actions']):
            raise ValueError(f'Non-success or changed action length: {file}')
        with h5py.File(file, 'r') as h:
            # v4 reuses the historical HDF5 schema label but changes Action storage.
            if h.attrs.get('action_space') != MINMAX_ACTION_SPACE or CONTROLLER_ACTION not in h:
                raise ValueError(f'Not v4 Min-Max with raw controller actions: {file}')
    return train, val


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True, help='v4 collect_fastwam_batch output directory')
    p.add_argument('--out-root', type=Path, required=True, help='New directory to contain two LeRobot datasets')
    p.add_argument('--check-only', action='store_true', help='Audit before export, no LeRobot required')
    p.add_argument('--action-space', choices=(TARGET_ACTION_SPACE, LEGACY_ACTION_SPACE,EEF_OFFSET_ACTION_SPACE),
                   default=TARGET_ACTION_SPACE,
                   help='Versioned targets for new training; legacy for historical diagnostics')
    p.add_argument('--state-space',choices=(EEF_STATE_SPACE,JOINT_STATE_SPACE),default=EEF_STATE_SPACE)
    args = p.parse_args(argv)
    batch = args.batch.expanduser().resolve()
    out = args.out_root.expanduser().resolve()
    try:
        train, val = read_split(batch)
        summary = {'source_batch': str(batch), 'train_episodes': len(train),
                   'val_episodes': len(val), 'train_hdf5': [str(f) for f in train],
                   'val_hdf5': [str(f) for f in val], 'output_root': str(out),
                   'action_space': args.action_space,
                   'state_space': args.state_space, 'status': 'checked'}
        if args.check_only:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0
        if out.exists():
            raise FileExistsError(f'Output root exists: {out}; exports are never overwritten')
        from autoarm.fastwam_adapter import export_lerobot_v3
        out.mkdir(parents=True, exist_ok=False)
        train_report = export_lerobot_v3(train, out / 'train', repo_id='local/tcb710_v4_train', reject_static=True,
                                        action_space=args.action_space,state_space=args.state_space)
        val_report = export_lerobot_v3(val, out / 'val', repo_id='local/tcb710_v4_val', reject_static=True,
                                      action_space=args.action_space,state_space=args.state_space)
        if (train_report['episodes_exported'] != len(train) or
                val_report['episodes_exported'] != len(val) or
                train_report['episodes_skipped'] or val_report['episodes_skipped']):
            raise RuntimeError('Exported Episode count differs from source manifests')
        summary.update(status='exported', train_dir=str(out / 'train'), val_dir=str(out / 'val'),
                       train_frames=train_report['frames_exported'], val_frames=val_report['frames_exported'])
        (out / 'bridge_manifest.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'[V4 EXPORT ERROR] {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
