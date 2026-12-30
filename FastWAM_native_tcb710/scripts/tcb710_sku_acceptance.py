#!/usr/bin/env python3
"""Freeze a multi-SKU policy and verify independent, paired prompt-following trials."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np

from tcb710_native_data import (ROOT, SIM, Samples, digest, episodes_from_manifest,
                                prepared_stats, read, write)
from tcb710_native_model import load_model, checkpoint_metadata
from tcb710_native_audit import audit_forward
from tcb710_sku_online import benchmark_skus


def source_hashes():
    paths = [*sorted((ROOT/'src/fastwam').rglob('*.py')),
             *sorted((ROOT/'scripts').glob('tcb710_native_*.py')),
             *sorted((ROOT/'scripts').glob('tcb710_sku_*.py')),
             ROOT/'scripts/tcb710_three_sku_plan.py',
             SIM/'scripts/fastwam_online_sim_endpoint.py',
             *sorted((SIM/'autoarm').glob('*.py'))]
    return {str(p):digest(p) for p in paths}


def verify_records(benchmark):
    proof = []
    for trial in benchmark['results']:
        out = Path(trial['output'])
        records = [json.loads(line) for line in (out/'actions.jsonl').read_text().splitlines()]
        if trial.get('frame_cache_pruned'):
            assert digest(out/'frame_cache_manifest.json') == trial['frame_cache_manifest_sha256']
            cache = read(out/'frame_cache_manifest.json')
            assert cache['video_sha256'] == digest(trial['video'])
            assert cache['action_log_sha256'] == digest(out/'actions.jsonl')
            assert cache['video_frames'] == trial['video_frames']
        assert len(records) == trial['executed_steps']
        assert [r['frame'] for r in records] == list(range(1,len(records)+1))
        for row in records:
            np.testing.assert_array_equal(row['prediction'][:6],row['action_sent'][:6])
            assert row['adapter']['state'] == 'policy_target'
            np.testing.assert_array_equal(row['action_sent'][:6],row['adapter']['action7'][:6])
            assert row['adapter']['reset_before'] == 0
            assert not row['adapter']['expert_reset_events_used']
        if trial['grasp_and_place_verified']:
            assert trial['status']=='success' and trial['observed_grasp']
            assert trial['max_object_lift_m'] >= .04 and trial['placement_stable_steps'] >= 20
            assert not trial['collision'] and not trial['wrong_pickup']
            assert len(records) >= 20
            for row in records[-20:]:
                obj = row['objects'][trial['target_sku']]
                assert obj['in_basket'] and not obj['grasped']
                assert np.linalg.norm(obj['linear_velocity']) < .02
                assert np.linalg.norm(obj['angular_velocity']) < .2
        for key in ['initial_memory','state_history','time_context','auxiliary_network','grip_hold','target_projection']:
            assert trial[key] is False
        if records:
            output = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
                '-show_entries','stream=nb_read_frames','-of','json',trial['video']],text=True)
            assert int(json.loads(output)['streams'][0]['nb_read_frames']) == len(records)+1
        proof.append(dict(target_sku=trial['target_sku'], status=trial['status'],
                          action_log_sha256=digest(out/'actions.jsonl'),
                          video_sha256=digest(trial['video']) if records else None, output=str(out)))
    return proof


def gate(result, trials_per_sku, minimum_successes):
    return (result['trials'] == 3*trials_per_sku and len(result['by_sku']) == 3
            and all(r['trials']==trials_per_sku and r['successes']>=minimum_successes
                    for r in result['by_sku'].values())
            and result['wrong_pickups']==0 and result['collisions']==0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--development-plan',type=Path,default=ROOT/'runs/three_sku_source_layout_v4/development20_plan.json')
    p.add_argument('--formal-plan',type=Path,default=ROOT/'runs/three_sku_source_layout_v4/formal100_plan.json')
    p.add_argument('--chunk-steps',type=int,default=16)
    p.add_argument('--denoise-steps',type=int,default=20)
    p.add_argument('--prediction-samples', type=int, choices=(1,4), default=1,
                   help='Mean of this many independently generated original-policy action samples')
    p.add_argument('--inference-precision', choices=('bf16','fp32'), default='bf16',
                   help='Precision of existing network weights and operations; flow accumulator stays FP32')
    p.add_argument('--fixed-noise',action='store_true',
                   help='Reuse the same Gaussian at every replan, matching the selected development configuration')
    p.add_argument('--keep-frame-cache',action='store_true',help='Retain temporary PNGs in addition to verified videos and frame hashes')
    a=p.parse_args()
    assert 1 <= a.chunk_steps <= 32 and a.denoise_steps > 0
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=False)
    metadata=checkpoint_metadata(a.checkpoint)
    prepared=Path(metadata['prepared'])
    manifest=read(prepared/'data_manifest.json')
    stats=prepared_stats(prepared)
    plans=[read(a.development_plan),read(a.formal_plan)]
    training_layouts={r['layout_fingerprint'] for r in manifest['train']+manifest['val']}
    development_layouts={r['layout_fingerprint'] for r in plans[0]['requests']}
    formal_layouts={r['layout_fingerprint'] for r in plans[1]['requests']}
    assert not training_layouts & (development_layouts|formal_layouts)
    assert not development_layouts & formal_layouts
    assert subprocess.check_output(['git','diff','--','src'],cwd=ROOT)==b''
    hashes=source_hashes()
    checkpoint_hash=digest(a.checkpoint)
    write(a.out/'frozen_plan.json',dict(checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=checkpoint_hash,
          source_hashes=hashes, data_manifest_sha256=digest(prepared/'data_manifest.json'),
          development_plan_sha256=digest(a.development_plan),formal_plan_sha256=digest(a.formal_plan),
          gates=dict(development='>=18/20 per SKU; zero wrong pickups and collisions',
                     formal='>=95/100 per SKU; zero wrong pickups and collisions'),
          denoise_steps=a.denoise_steps,chunk_steps=a.chunk_steps,fp32_flow=True,prediction_samples=a.prediction_samples,inference_precision=a.inference_precision,
          diffusion_noise='same_noise_each_replan' if a.fixed_noise else 'fresh_seeded_noise_each_replan',
          policy_inputs=['current_dual_RGB','current_measured_state8','task_text'],
          closure_safety_gate='any_object_proximity_independent_of_prompt',
          geometry_and_success_telemetry='evaluation_only_not_policy_inputs'))
    model=load_model(a.checkpoint, prediction_samples=a.prediction_samples, inference_precision=a.inference_precision)
    validation=episodes_from_manifest(manifest)[1]
    samples=Samples(validation,stats)
    for sku in ('wtnmc_box','wznnhz_box','ylcnn_box'):
        i=next(i for i,r in enumerate(validation) if r['target_sku']==sku)
        audit_forward(model,samples.get(i,0),a.out/f'{sku}_upstream_forward_audit.json')
    development=benchmark_skus(model,stats,a.out/'development',plans[0],
                               denoise_steps=a.denoise_steps,chunk_steps=a.chunk_steps,
                               resample_noise=not a.fixed_noise,
                               prune_frame_cache=not a.keep_frame_cache)
    assert all(t['denoise_steps']==a.denoise_steps and t['chunk_steps']==a.chunk_steps
               and t['diffusion_noise']==('same_noise_each_replan' if a.fixed_noise else 'fresh_seeded_noise_each_replan')
               and t['prediction_samples']==a.prediction_samples and t['inference_precision']==a.inference_precision
               for t in development['results'])
    development_proof=verify_records(development)
    if not gate(development,20,18):
        write(a.out/'result.json',dict(passed=False,stage='development',result=development,prediction_samples=a.prediction_samples,inference_precision=a.inference_precision,
                                      records_verified=development_proof))
        raise SystemExit(1)
    formal=benchmark_skus(model,stats,a.out/'formal',plans[1],
                          denoise_steps=a.denoise_steps,chunk_steps=a.chunk_steps,
                          resample_noise=not a.fixed_noise,
                          prune_frame_cache=not a.keep_frame_cache)
    assert all(t['denoise_steps']==a.denoise_steps and t['chunk_steps']==a.chunk_steps
               and t['diffusion_noise']==('same_noise_each_replan' if a.fixed_noise else 'fresh_seeded_noise_each_replan')
               and t['prediction_samples']==a.prediction_samples and t['inference_precision']==a.inference_precision
               for t in formal['results'])
    proof=verify_records(formal)
    assert hashes==source_hashes() and checkpoint_hash==digest(a.checkpoint)
    result=dict(passed=gate(formal,100,95),stage='formal',checkpoint=str(a.checkpoint.resolve()),
                checkpoint_sha256=checkpoint_hash,added_model_parameters=0,official_model_source_unchanged=True,prediction_samples=a.prediction_samples,inference_precision=a.inference_precision,
                development_by_sku=development['by_sku'],formal_by_sku=formal['by_sku'],
                collisions=formal['collisions'],wrong_pickups=formal['wrong_pickups'],
                formal_trials=formal['trials'],formal_successes=formal['successes'],
                all_action_logs_and_videos_verified=True,records=proof,development_records=development_proof)
    write(a.out/'result.json',result)
    print({k:v for k,v in result.items() if k not in ('records','development_records')},flush=True)
    raise SystemExit(0 if result['passed'] else 1)


if __name__=='__main__':
    main()
