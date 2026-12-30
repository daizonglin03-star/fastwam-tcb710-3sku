#!/usr/bin/env python3
"""Freeze a native checkpoint, then require fresh physical closed-loop success."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from tcb710_native_data import ROOT, SIM, read, write, digest, prepared_stats
from tcb710_native_model import load_model, checkpoint_metadata
from tcb710_native_online import benchmark


DEVELOPMENT = [(.17,-.27),(.18,-.28),(.16,-.26),(.151,-.289),(.151,-.251),
               (.189,-.289),(.189,-.251),(.18,-.26),(.16,-.28)]


def source_hashes():
    paths = [*sorted((ROOT / 'src/fastwam').rglob('*.py')),
             *sorted((ROOT / 'scripts').glob('tcb710_native_*.py')),
             ROOT / 'configs/model/fastwam.yaml', ROOT / 'scripts/run_tcb710_native_sim.sh',
             SIM / 'scripts/fastwam_online_sim_endpoint.py',
             SIM / 'configs/tcb710_realsense_fast.json',
             *sorted((SIM / 'autoarm').rglob('*.py'))]
    return {str(p): digest(p) for p in paths}


def verify_records(result):
    rows = []
    for trial in result['results']:
        directory = Path(trial['output'])
        records = [json.loads(s) for s in (directory / 'actions.jsonl').read_text().splitlines()]
        assert trial['grasp_and_place_verified'] and trial['status'] == 'success'
        assert len(records) == trial['executed_steps'] <= 600
        assert [r['frame'] for r in records] == list(range(1,len(records)+1))
        assert not trial['collision'] and not any(r['collision'] for r in records)
        assert trial['observed_grasp'] and any(r['grasped'] for r in records)
        assert trial['max_object_lift_m'] >= .04 and trial['tracking_hold_steps'] == 0
        assert trial['placement_stable_steps'] >= 20
        for row in records:
            np.testing.assert_array_equal(row['prediction'][:6], row['action_sent'][:6])
            assert row['adapter']['state'] == 'policy_target'
            assert np.isfinite(row['action_sent']).all()
        for row in records[-20:]:
            assert row['task_success'] and not row['grasped']
            assert np.linalg.norm(row['object_linear_velocity_m_s']) < .02
        assert all(trial[key] is False for key in ['initial_memory','state_history','time_context',
                                                  'auxiliary_network','grip_hold','target_projection'])
        video = Path(trial['video'])
        probe = subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
             '-show_entries','stream=nb_read_frames','-of','json',str(video)],
             check=True,capture_output=True,text=True)
        count = int(json.loads(probe.stdout)['streams'][0]['nb_read_frames'])
        assert count == len(records)+1
        rows.append(dict(source_xy=trial['source_xy'], seed=trial['seed'],
                         executed_steps=len(records), max_object_lift_m=trial['max_object_lift_m'],
                         placement_stable_steps=trial['placement_stable_steps'], collision=False,
                         action_log_sha256=digest(directory/'actions.jsonl'),
                         video_sha256=digest(video), video_frames=count, output=str(directory)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--position-seed', type=int, default=2026110391)
    parser.add_argument('--action-seed', type=int, default=2026110392)
    parser.add_argument('--chunk-steps', type=int, default=4)
    parser.add_argument('--denoise-steps', type=int, default=20)
    parser.add_argument('--fixed-noise', action='store_true',
                        help='Deterministic policy: reuse action-seed on every replan and trial')
    parser.add_argument('--fp32-flow', action='store_true')
    args = parser.parse_args()
    args.checkpoint, args.out = args.checkpoint.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    assert subprocess.check_output(['git','diff','--','src'],cwd=ROOT) == b''
    checkpoint_hash = digest(args.checkpoint)
    payload = checkpoint_metadata(args.checkpoint)
    prepared = Path(payload['prepared'])
    stats = prepared_stats(prepared)
    assert digest(prepared/'dataset_stats.json') == payload['stats_sha256']
    rng = np.random.default_rng(args.position_seed)
    formal = DEVELOPMENT[:3]+[tuple(np.array([.17,-.27])+rng.uniform(-.02,.02,2)) for _ in range(17)]
    frozen = source_hashes()
    plan = dict(checkpoint=str(args.checkpoint),checkpoint_sha256=checkpoint_hash,
                chunk_steps=args.chunk_steps,denoise_steps=args.denoise_steps,
                position_seed=args.position_seed,action_seed=args.action_seed,
                resample_noise=not args.fixed_noise,
                fp32_flow=args.fp32_flow,
                development_positions=DEVELOPMENT,formal_positions=formal,
                policy_inputs=['current_dual_RGB','current_measured_state8','task_text'],
                policy_action_encoding=stats.get('policy_action_encoding', 'world_eef_target_downward_rotvec_v1'),
                model='unmodified_upstream_fastwam',additional_learned_modules=0,
                enhanced_execution_helpers=False,source_hashes=frozen)
    write(args.out/'frozen_acceptance_plan.json',plan)
    model = load_model(args.checkpoint)
    development = benchmark(model,stats,args.out/'development9',DEVELOPMENT,
                            args.action_seed if args.fixed_noise else args.action_seed+10000,
                            args.denoise_steps,args.chunk_steps,True,not args.fixed_noise,args.fp32_flow)
    if development['trials'] != 9 or development['successes'] != 9:
        write(args.out/'result.json',dict(passed=False,stage='development',result=development))
        raise SystemExit(1)
    dev_rows = verify_records(development)
    acceptance = benchmark(model,stats,args.out/'acceptance20',formal,args.action_seed,
                           args.denoise_steps,args.chunk_steps,False,not args.fixed_noise,args.fp32_flow)
    passed = acceptance['trials'] == acceptance['successes'] == 20
    proof = dict(passed=passed,stage='formal_acceptance',checkpoint=str(args.checkpoint),
                 checkpoint_sha256=checkpoint_hash,development_successes=9,
                 trials=acceptance['trials'],successes=acceptance['successes'],
                 collisions=acceptance['collisions'],additional_learned_modules=0)
    if passed:
        proof.update(results=verify_records(acceptance),development_results=dev_rows,
                     policy_inputs=plan['policy_inputs'],source_hashes=frozen,
                     all_videos_and_action_logs_verified=True)
        assert digest(args.checkpoint) == checkpoint_hash and source_hashes() == frozen
        preserve=read(ROOT/'runs/enhanced_preservation_audit.json')
        for path, expected in preserve['preserved_files'].items():
            assert digest(path) == expected
        proof['enhanced_version_unchanged']=True
    write(args.out/'result.json',proof)
    print(json.dumps({k:v for k,v in proof.items() if k not in
                      ['results','development_results','source_hashes']},indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
