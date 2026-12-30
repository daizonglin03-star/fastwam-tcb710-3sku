#!/usr/bin/env python3
"""Collect an immutable, prompt-labelled batch with native physical QA.

Each subprocess records a real complete pick/place episode. Train/validation
are assigned by whole initial-layout groups before collection. Failed attempts
remain on disk and do not enter successful episode manifests.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

from tcb710_native_data import ROOT, SIM, digest
from tcb710_three_sku_plan import build_plan


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def make_requests(spec):
    requests = []
    for split in ('train', 'validation'):
        plan = build_plan(spec, 'single', split)
        groups = {row['layout_group_id']: row for row in plan['layouts']}
        for row in plan['records']:
            if row['target_sku'] not in spec['collect_skus']:
                continue
            request = dict(**groups[row['layout_group_id']])
            request.update(row)
            if spec.get('collection_batch_id'):
                namespace = spec['collection_batch_id']
                request['layout_group_id'] = namespace + '_' + request['layout_group_id']
                request['episode_id'] = namespace + '_' + request['episode_id']
            request['seed'] = plan['seed'] + len(requests) * 101
            rng = random.Random(request['seed'] + 700001)
            jitter = spec['recording']['target_placement_jitter_m']
            request['target_xy_world'] = [round(.17+rng.uniform(-jitter, jitter), 6),
                                          round(.27+rng.uniform(-jitter, jitter), 6)]
            requests.append(request)
    return requests


def collect_one(request, out, config, cap):
    name = request['episode_id']
    request_path = out / 'requests' / f'{name}.json'
    output = out / 'episodes' / f'{name}.hdf5'
    log = out / 'logs' / f'{name}.log'
    command = [sys.executable, str(ROOT/'scripts/tcb710_sku_expert_worker.py'),
               '--request', str(request_path), '--output', str(output),
               '--config', str(config), '--reference-step-cap', str(cap)]
    started = time.monotonic()
    with log.open('w') as stream:
        try:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=1200)
            rc, error = result.returncode, None
        except subprocess.TimeoutExpired:
            rc, error = None, 'worker_timeout_1200s'
    audit_path = output.with_suffix('.audit.json')
    audit = json.loads(audit_path.read_text()) if audit_path.is_file() else {}
    return dict(episode_id=name, target_sku=request['target_sku'], split=request['split'],
                layout_group_id=request['layout_group_id'], slot=request['slot_by_sku'][request['target_sku']],
                request=str(request_path), episode=str(output), log=str(log),
                returncode=rc, error=error, wall_seconds=round(time.monotonic()-started, 3),
                quality_pass=rc == 0 and audit.get('quality_pass', False), audit=audit)


def report(out, plan, results, completed=False, stopped=None):
    expected = plan['requests']
    stats = {}
    for sku in plan['collect_skus']:
        rows = [r for r in results if r['target_sku'] == sku]
        stats[sku] = dict(planned=sum(r['target_sku']==sku for r in expected),
                          attempted=len(rows), successful=sum(bool(r['quality_pass']) for r in rows),
                          train=sum(r['quality_pass'] and r['split']=='train' for r in rows),
                          validation=sum(r['quality_pass'] and r['split']=='validation' for r in rows),
                          failed=sum(not r['quality_pass'] for r in rows))
    summary = dict(completed=completed, stopped_reason=stopped, per_sku=stats,
                   total_attempts=len(results), planned_attempts=len(expected),
                   successful_episodes=sum(bool(r['quality_pass']) for r in results),
                   total_raw_bytes=sum(Path(r['episode']).stat().st_size for r in results if Path(r['episode']).is_file()),
                   disk_free_gib=round(shutil.disk_usage(out).free/2**30, 3),
                   original_recording_spec=True, expert_only=True, learned_policy_inference=False,
                   collection_plan_sha256=digest(out/'batch_plan.json'), results=results)
    atomic_json(out/'batch_summary.json', summary)
    for split in ('train', 'validation'):
        approved = [r for r in results if r['quality_pass'] and r['split']==split]
        atomic_json(out/f'{split}_episodes.json', approved)
        (out/f'{split}_episodes.txt').write_text(''.join(r['episode']+'\n' for r in approved))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, default=ROOT/'configs/experiments/tcb710_sku_collection_v1.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    out = args.out.resolve()
    config = ROOT/spec['recording']['base_config']
    requests = make_requests(spec)
    sources = [Path(__file__), ROOT/'scripts/tcb710_sku_expert_worker.py',
               ROOT/'scripts/tcb710_three_sku_plan.py', config,
               *sorted((SIM/'autoarm').glob('*.py'))]
    plan = dict(spec=spec, spec_sha256=digest(args.spec), collect_skus=spec['collect_skus'],
                requests=requests, split_assigned_before_collection=True,
                source_hashes={str(p): digest(p) for p in sources},
                initial_layout_applied_before_recording_only=True, real_simulator_execution=True)
    if args.resume:
        if json.loads((out/'batch_plan.json').read_text()) != plan:
            raise ValueError('Resume requires identical plan, sources and settings')
        results = json.loads((out/'batch_summary.json').read_text())['results']
    else:
        out.mkdir(parents=True, exist_ok=False)
        for folder in ('requests','episodes','logs'):
            (out/folder).mkdir()
        atomic_json(out/'batch_plan.json', plan)
        snapshot = out/'source_snapshot'
        snapshot.mkdir()
        saved_sources = {}
        for source, expected in plan['source_hashes'].items():
            path = Path(source)
            folder = 'autoarm' if path.parent.name == 'autoarm' else 'native'
            target = snapshot/folder/path.name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(path, target)
            if digest(target) != expected:
                raise ValueError('Collection source changed while snapshotting')
            saved_sources[source] = dict(snapshot=str(target), sha256=expected)
        atomic_json(snapshot/'manifest.json', saved_sources)
        for request in requests:
            atomic_json(out/'requests'/f'{request["episode_id"]}.json', request)
        results = []
    done = {r['episode_id'] for r in results}
    remaining = [r for r in requests if r['episode_id'] not in done]
    workers = spec['recording']['workers']
    reserve = spec['recording']['reserve_disk_gib']
    if workers not in (1, 2, 3, 4):
        raise ValueError('Invalid native expert worker count')
    report(out, plan, results)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(remaining), workers):
            batch = remaining[offset:offset+workers]
            # Reserve for at most 1000 RGB frames per in-flight worker, based
            # on measured native episode sizes, in addition to free-space floor.
            if shutil.disk_usage(out).free/2**30 < reserve + 1.2*len(batch):
                report(out, plan, results, stopped='insufficient_disk_for_next_batch')
                raise SystemExit('Stopped before new episodes to preserve disk reserve')
            futures = [pool.submit(collect_one, request, out, config,
                                   spec['recording']['reference_step_cap_m']) for request in batch]
            for future in futures:
                row = future.result()
                results.append(row)
                report(out, plan, results)
                print('[COLLECT SKU]', len(results), '/', len(requests), row['target_sku'],
                      row['split'], row['slot'], 'quality=', row['quality_pass'],
                      'seconds=', row['wall_seconds'], flush=True)
            if any(not r['quality_pass'] for r in results[-len(batch):]):
                report(out, plan, results, stopped='quality_failure_review_required')
                raise SystemExit('Stopped after quality failure; original recordings retained')
    summary = report(out, plan, results, completed=True)
    print('[BATCH DONE]', json.dumps(summary['per_sku']), flush=True)


if __name__ == '__main__':
    main()
