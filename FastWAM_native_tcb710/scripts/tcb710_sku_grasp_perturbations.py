#!/usr/bin/env python3
"""Collect offline alignment corrections after small real robot motions.

Only existing training demonstrations are restored. The perturbation is applied
through the original actuator adapter, with fixed objects and unchanged physics.
These snapshots and the expert are never used by the online learned policy.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np

from tcb710_native_data import ROOT, SIM, STATE_SPACE, digest, read, write
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / 'scripts'))


def select_sources(manifest, expected_signature=None, spec=None):
    from autoarm.fastwam_action_contract import read_policy_states, read_target_actions
    spec=spec or read(ROOT/'configs/experiments/tcb710_three_sku_source_v4.json')
    slot_ids=spec['scene_design']['source_slot_ids']
    selected = {}
    validation_layouts = {r['layout_fingerprint'] for r in manifest['val']}
    for row in manifest['train']:
        assert row['layout_fingerprint'] not in validation_layouts
        with h5py.File(row['source']) as h:
            if expected_signature is not None and json.loads(h['state/simulation'].attrs['model_signature']) != expected_signature:
                continue
            request = json.loads(h.attrs['collection_request_json'])
            assert request['split'] == 'train'
            sku = row['target_sku']
            assert request['layout_version']==spec['scene_design']['layout_version']
            assert request['instruction']==spec['instruction_by_sku'][sku]
            slot = slot_ids.index(request['slot_by_sku'][sku])
            if (sku, slot) in selected:
                continue
            state = read_policy_states(h, STATE_SPACE)[:-1]
            actions = read_target_actions(h)
            names = json.loads(h['skill_id'].attrs['names'])
            if 'GRASP' not in names:
                continue
            grasp_skill = names.index('GRASP')
            valid = np.flatnonzero((h['skill_id'][:-1] == grasp_skill)
                & (state[:, 2] > .864) & (state[:, 2] < .878)
                & (actions[:, 6] < -.95) & ~h['contact/grasped'][:-1].astype(bool))
            if not len(valid):
                continue
            frame = int(valid[np.abs(state[valid, 2]-.87).argmin()])
            selected[sku, slot] = dict(source=row['source'], frame=frame, request=request,
                                      target_sku=sku, slot=slot, source_sha256=digest(row['source']))
    assert len(selected) == 9, list(selected)
    return [selected[k] for k in sorted(selected)]


def create_snapshot(source, offset, destination):
    from autoarm.config import load
    from autoarm.executor import configure_world
    from autoarm.fastwam_action_contract import encode_target
    from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter
    from autoarm.hdf5_episode import HDF5PhysicsTrace
    from autoarm.recovery_snapshot import save_snapshot
    from fastwam_online_sim_endpoint import environment
    from tcb710_sku_expert_worker import activate_target
    from tcb710_sku_sim_endpoint import telemetry

    request = source['request']
    cfg = load(ROOT/'configs/tcb710_native_smallstep_expert.json')
    cfg['task'].update(source_xy_world=request['initial_positions_xy_m'][source['target_sku']],
                       target_xy_world=[.17, .27])
    env = activate_target(environment(cfg), source['target_sku'])
    try:
        env.reset()
        configure_world(env, cfg)
        with h5py.File(source['source']) as h:
            trace = HDF5PhysicsTrace(h['state/simulation'], h['motion_timestamp'][:])
            trace.check_model(env.sim)
            trace.restore(env.sim, source['frame'])
            restore_error = float(np.abs(env.data.qpos-trace.data['qpos'][source['frame']]).max())
            assert restore_error == 0.
        env.robots[0].controller.reset_goal()
        pos, quat = env._eef_pose()
        initial_eef = np.asarray(pos).copy()
        initial_objects = telemetry(env)
        goal = initial_eef.copy()
        goal[:2] += offset
        action = encode_target(goal, quat, -1.)
        adapter = FastWAMTargetAdapter(env)
        for _ in range(12):
            info, report = adapter.step(action, gripper_authorized=True, grip_distance_m=2.)
            assert not report['collision'] and not info.get('collision_guard', {}).get('blocked', False)
        actual_eef = np.asarray(env._eef_pose()[0]).copy()
        objects = telemetry(env)
        displacement = {sku: float(np.linalg.norm(np.asarray(r['xyz'])-initial_objects[sku]['xyz']))
                        for sku, r in objects.items()}
        assert max(displacement.values()) < .0008, displacement
        assert not any(r['grasped'] for r in objects.values())
        assert np.linalg.norm(actual_eef[:2]-goal[:2]) < .003
        assert np.linalg.norm(actual_eef[:2]-initial_eef[:2]) > .003
        provenance = dict(purpose='offline_training_only_alignment_perturbation',
            scene_request=request, source_expert_episode=source['source'],
            source_expert_episode_sha256=source['source_sha256'], source_expert_frame=source['frame'],
            restored_qpos_max_error=restore_error, perturbation_via_real_adapter=True,
            perturbation_control_steps=12, commanded_offset_xy_m=np.asarray(offset).tolist(),
            initial_eef_xyz=initial_eef.tolist(), actual_eef_xyz=actual_eef.tolist(),
            max_object_motion_m=max(displacement.values()), objects=objects)
        snapshot = save_snapshot(env, destination, provenance)
        return snapshot
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--spec', type=Path, default=ROOT/'configs/experiments/tcb710_three_sku_source_v4.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--limit', type=int, default=18)
    p.add_argument('--reserve-gib', type=float, default=12.)
    a = p.parse_args()
    assert 1 <= a.workers <= 3 and 1 <= a.limit <= 18 and a.reserve_gib >= 12.
    # The validated 377-action pilot occupies 0.330 GiB; reserve 0.5 GiB per
    # shortened alignment continuation, plus the explicit 12 GiB minimum.
    assert shutil.disk_usage(a.out.parent).free/2**30 > a.reserve_gib+.5*a.limit
    manifest = read(a.prepared/'data_manifest.json')
    from autoarm.config import load
    from autoarm.physics_trace import model_signature
    from fastwam_online_sim_endpoint import environment
    probe = environment(load(ROOT/'configs/tcb710_native_smallstep_expert.json'))
    try:
        signature = model_signature(probe.sim)
    finally:
        probe.close()
    sources = select_sources(manifest, signature, read(a.spec))
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    for directory in ('snapshots', 'episodes', 'requests', 'logs'):
        (a.out/directory).mkdir()
    plan = []
    offsets = ([.006, -.004], [-.006, .004])
    for source in sources:
        for variant, offset in enumerate(offsets):
            if len(plan) >= a.limit:
                break
            name = f'alignment_{source["target_sku"]}_slot{source["slot"]}_v{variant}'
            snapshot = create_snapshot(source, offset, a.out/'snapshots'/f'{name}.npz')
            request = dict(source['request'], episode_id=name, initial_snapshot=snapshot['path'],
                offline_recovery_snapshot_sha256=snapshot['sha256'], expert_start_at_grasp=True,
                expert_recovery_kind='alignment', source_expert_episode=source['source'],
                source_expert_episode_sha256=source['source_sha256'], source_expert_frame=source['frame'],
                perturbation_provenance=snapshot['provenance'])
            for field in ('source_policy_rollout','source_policy_action_sha256',
                          'counterfactual_snapshot_group_id','source_policy_target_sku',
                          'source_policy_instruction','initial_policy_context'):
                request.pop(field, None)
            request_path = a.out/'requests'/f'{name}.json'
            write(request_path, request)
            plan.append(dict(episode_id=name, request=request, request_path=str(request_path),
                episode=str(a.out/'episodes'/f'{name}.hdf5'), log=str(a.out/'logs'/f'{name}.log')))
            print('[ALIGNMENT SNAPSHOT]', name, flush=True)
    write(a.out/'collection_plan.json', dict(training_only=True, validation_added=0,
        source_manifest_sha256=digest(a.prepared/'data_manifest.json'), requests=plan,
        worker_sha256=digest(ROOT/'scripts/tcb710_sku_expert_worker.py'),
        generator_sha256=digest(Path(__file__))))

    def collect(row):
        try:
            with Path(row['log']).open('w') as log:
                result = subprocess.run([sys.executable, str(ROOT/'scripts/tcb710_sku_expert_worker.py'),
                    '--request', row['request_path'], '--output', row['episode']], cwd=ROOT,
                    stdout=log, stderr=subprocess.STDOUT, timeout=1200)
            audit_path = Path(row['episode']).with_suffix('.audit.json')
            audit = read(audit_path) if audit_path.is_file() else {}
            return dict(row, returncode=result.returncode, audit=audit,
                quality_pass=bool(result.returncode == 0 and audit.get('quality_pass')),
                sha256=digest(row['episode']) if Path(row['episode']).is_file() else None)
        except subprocess.TimeoutExpired:
            return dict(row, returncode=None, quality_pass=False, audit={}, error='collection_timeout')

    results = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        pending = [pool.submit(collect, row) for row in plan]
        for future in as_completed(pending):
            row = future.result()
            results.append(row)
            write(a.out/'collection_progress.json', dict(completed=False, planned=len(plan), results=results))
            print('[ALIGNMENT COLLECT]', len(results), '/', len(plan), row['episode_id'], row['quality_pass'], flush=True)
    write(a.out/'collection_result.json', dict(completed=True, training_only=True, planned=len(plan),
        successful=sum(r['quality_pass'] for r in results), failed=sum(not r['quality_pass'] for r in results), results=results))


if __name__ == '__main__':
    main()
