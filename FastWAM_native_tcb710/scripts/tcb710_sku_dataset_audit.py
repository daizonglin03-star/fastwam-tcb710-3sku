#!/usr/bin/env python3
"""Independently check a completed SKU batch and hash its retained raw files."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

import h5py
import numpy as np

from tcb710_native_data import digest
from tcb710_three_sku_plan import validate_layout


def inspect_batch(batch):
    plan = json.loads((batch/'batch_plan.json').read_text())
    summary = json.loads((batch/'batch_summary.json').read_text())
    if not summary['completed'] or summary['total_attempts'] != summary['planned_attempts']:
        raise ValueError('Cannot certify an incomplete batch')
    snapshot_manifest = json.loads((batch/'source_snapshot/manifest.json').read_text())
    for source, expected in plan['source_hashes'].items():
        saved = snapshot_manifest[source]
        if saved['sha256'] != expected or digest(Path(saved['snapshot'])) != expected:
            raise ValueError('Frozen collection source snapshot hash mismatch')
    worker_hash = next(value for source, value in plan['source_hashes'].items()
                       if Path(source).name == 'tcb710_sku_expert_worker.py')
    requests = {r['episode_id']: r for r in plan['requests']}
    scene = plan['spec']['scene_design']
    if len(requests) != len(summary['results']):
        raise ValueError('Attempt count/identity mismatch')
    splits, fingerprints, initial_states, rows = {}, {}, {}, []
    paired_rgb_max_difference, paired_rgb_max_mean_difference = 0, 0.
    for entry in summary['results']:
        request = requests[entry['episode_id']]
        validate_layout(request['initial_positions_xy_m'], scene)
        group, split = request['layout_group_id'], request['split']
        if group in splits and splits[group] != split:
            raise ValueError('Layout group leaks between train and validation')
        splits[group] = split
        fingerprint = request['layout_fingerprint']
        if fingerprint in fingerprints and fingerprints[fingerprint] != split:
            raise ValueError('Initial physical layout leaks between splits')
        fingerprints[fingerprint] = split
        path = Path(entry['episode'])
        with h5py.File(path) as h:
            sku = request['target_sku']
            if not entry['quality_pass'] or not h.attrs['complete'] or not h.attrs['success']:
                raise ValueError(f'Failed or incomplete episode: {path}')
            if h.attrs['target_sku'] != sku or h['object/can_pose'].attrs['asset_name'] != sku:
                raise ValueError('Target role does not identify the requested physical SKU')
            if h.attrs['collection_worker_sha256'] != worker_hash:
                raise ValueError('Recorded collection worker differs from the frozen batch source')
            if json.loads(h.attrs['collection_request_json']) != request:
                raise ValueError('Recorded request differs from predeclared batch plan')
            if h['task'].attrs['instruction'] != request['instruction'] or h['task'].attrs['prompt'] != request['prompt']:
                raise ValueError('Task text was lost or mismatched')
            n = int(h.attrs['action_count'])
            for camera in ('external', 'wrist'):
                assert h[f'cameraColor/{camera}'].shape == (n+1, 480, 640, 3)
                assert h[f'cameraColor/{camera}'].dtype == np.uint8
            initial = hashlib.sha256()
            for field in ('state/simulation/qpos', 'state/simulation/qvel'):
                initial.update(np.asarray(h[field][0]).tobytes())
            images = {camera: np.asarray(h[f'cameraColor/{camera}'][0]) for camera in ('external', 'wrist')}
            if group in initial_states:
                previous_physics, previous_images = initial_states[group]
                if previous_physics != initial.hexdigest():
                    raise ValueError('Paired target branches do not share identical initial physics')
                for camera in images:
                    difference = np.abs(images[camera].astype(np.int16)-previous_images[camera].astype(np.int16))
                    paired_rgb_max_difference = max(paired_rgb_max_difference, int(difference.max()))
                    paired_rgb_max_mean_difference = max(paired_rgb_max_mean_difference, float(difference.mean()))
                    if difference.max() > 1 or difference.mean() > .0001:
                        raise ValueError('Paired target initial camera images differ beyond render quantization')
            initial_states[group] = initial.hexdigest(), images
            assert len(h['state/simulation/qpos']) == n+1
            assert len(h['action']) == n
            assert abs(float(h.attrs['control_hz']) - 20) < 1e-8
            assert h.attrs['offline_expert_reference_step_cap_m'] == .0072
            registry = json.loads(h.attrs['collection_registry_json'])
            # The first original asset retains its physical compatibility body
            # name Can; newer assets use their SKU as body name.
            assert registry[sku]['body_name'] == ('Can' if sku == 'wtnmc_box' else sku)
            pose = np.asarray(h['object/can_pose'][-1], dtype=float)
            matrix = quaternion_rotation(pose[3:])
            half = np.asarray(registry[sku]['half_size_m'])
            corners = np.asarray(list(itertools.product((-1, 1), repeat=3))) * half
            corners = corners @ matrix.T + pose[:3]
            # Conservative footprint within the existing basket support proxy.
            lower, upper = np.array([.005, .135]), np.array([.335, .405])
            if not (np.all(corners[:, :2] >= lower) and np.all(corners[:, :2] <= upper)):
                raise ValueError('Released object footprint extends outside conservative basket support')
            speed = np.linalg.norm(h['object/can_velocity'][-20:, :3], axis=1)
            angular = np.linalg.norm(h['object/can_velocity'][-20:, 3:], axis=1)
            assert np.max(speed) < .02 and np.max(angular) < .2
            rows.append(dict(episode=str(path), target_sku=sku, split=split,
                             layout_group_id=group, source_slot=request['slot_by_sku'][sku],
                             layout_fingerprint=fingerprint,
                             instruction=request['instruction'], prompt=request['prompt'],
                             source_xy_m=request['initial_positions_xy_m'][sku], actions=n,
                             final_object_xyz_m=pose[:3].tolist(), basket_footprint_verified=True,
                             byte_size=path.stat().st_size, sha256=digest(path)))
    by_sku = {}
    for sku in plan['collect_skus']:
        subset = [r for r in rows if r['target_sku']==sku]
        positions = {tuple(r['source_xy_m']) for r in subset}
        assert len(positions)==len(subset)
        assert {r['source_slot'] for r in subset} == set(scene['source_slot_ids'])
        by_sku[sku] = dict(episodes=len(subset), split_counts=dict(Counter(r['split'] for r in subset)),
                           slot_counts=dict(Counter(r['source_slot'] for r in subset)),
                           distinct_start_positions=len(positions), actions=sum(r['actions'] for r in subset),
                           min_actions=min(r['actions'] for r in subset), max_actions=max(r['actions'] for r in subset))
    return dict(passed=True, expert_demonstrations_only=True, learned_policy_evaluated=False,
                collected_episodes=len(rows), per_sku=by_sku,
                raw_gib=sum(r['byte_size'] for r in rows)/2**30,
                layout_group_split_overlap=0, physical_layout_split_overlap=0,
                original_dual_rgb_state_action_spec_preserved=True,
                per_episode_prompt_verified=True, basket_final_footprints_verified=True,
                paired_target_initial_physics_identical=True,
                paired_target_initial_rgb_max_absolute_difference=paired_rgb_max_difference,
                paired_target_initial_rgb_max_mean_absolute_difference=paired_rgb_max_mean_difference,
                all_raw_files_sha256_verified=True, records=rows)


def quaternion_rotation(quat):
    x, y, z, w = np.asarray(quat)/np.linalg.norm(quat)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    args = parser.parse_args()
    result = inspect_batch(args.batch.resolve())
    (args.batch/'final_audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}, indent=2))


if __name__ == '__main__':
    main()
