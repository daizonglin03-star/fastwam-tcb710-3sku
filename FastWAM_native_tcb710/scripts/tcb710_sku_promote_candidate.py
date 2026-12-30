#!/usr/bin/env python3
"""Run the ordered noise, development and frozen formal gates for a candidate."""
import argparse
import copy
from pathlib import Path
import subprocess
import sys

from tcb710_native_data import ROOT, digest, prepared_stats, read, write
from tcb710_native_model import checkpoint_metadata, load_model
from tcb710_sku_acceptance import gate, source_hashes, verify_records
from tcb710_sku_online import benchmark_skus


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--training-benchmark', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--chunk-steps', type=int, default=16)
    p.add_argument('--denoise-steps', type=int, default=20)
    p.add_argument('--prediction-samples', type=int, choices=(1,4), default=1,
                   help='Mean of this many independently generated original-policy action samples')
    p.add_argument('--inference-precision', choices=('bf16','fp32'), default='bf16',
                   help='Precision of existing network weights and operations; flow accumulator stays FP32')
    p.add_argument('--fixed-noise', action='store_true',
                   help='Keep the same initial Gaussian at each replan, as in the candidate training-task benchmark')
    p.add_argument('--keep-frame-cache', action='store_true', help='Retain PNGs through every ordered gate')
    a = p.parse_args()
    assert 1 <= a.chunk_steps <= 32 and a.denoise_steps > 0
    a.checkpoint = a.checkpoint.resolve()
    a.training_benchmark = a.training_benchmark.resolve()
    training = read(a.training_benchmark)
    assert gate(training, 6, 6), 'First pass all 18 training tasks with zero collision/wrong pickup'
    assert a.training_benchmark.parent.parent == a.checkpoint.parent
    metadata = checkpoint_metadata(a.checkpoint)
    assert a.training_benchmark.parent.name == f"online_{metadata['step']:06d}"
    noise_mode = 'same_noise_each_replan' if a.fixed_noise else 'fresh_seeded_noise_each_replan'
    assert all(t['chunk_steps'] == a.chunk_steps and t['denoise_steps'] == a.denoise_steps
               and t['diffusion_noise'] == noise_mode
               and t.get('prediction_samples',1)==a.prediction_samples
               and t.get('inference_precision','bf16')==a.inference_precision for t in training['results'])
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    hashes = source_hashes()
    checkpoint_hash = digest(a.checkpoint)
    root = ROOT / 'runs/three_sku_continuation_20261109'
    noise_plan = copy.deepcopy(read(root / 'capacity18_training_plan.json'))
    original_seeds = {r['action_seed'] for r in noise_plan['requests']}
    for request in noise_plan['requests']:
        request['action_seed'] += 10000019
    assert not original_seeds & {r['action_seed'] for r in noise_plan['requests']}
    noise_plan['note'] = 'Same 18 seen training tasks; independent Gaussian seed streams. Not independent scene generalization.'
    write(a.out / 'independent_noise_plan.json', noise_plan)
    small = ROOT / 'runs/three_sku_source_v4_joint_20261106/development3_plan.json'
    full = ROOT / 'runs/three_sku_source_layout_v4/development20_plan.json'
    small_fingerprints = {r['layout_fingerprint'] for r in read(small)['requests']}
    full_plan = read(full)
    assert len(small_fingerprints) == 3
    assert small_fingerprints <= {r['layout_fingerprint'] for r in full_plan['requests']}
    write(a.out / 'promotion_plan.json', dict(checkpoint=str(a.checkpoint), checkpoint_sha256=checkpoint_hash,
        training_benchmark_sha256=digest(a.training_benchmark), source_hashes=hashes,
        sequence=['independent_noise18', 'reused_development9', 'development60', 'formal300'],
        reused_development_requests_in_full60=sum(r['layout_fingerprint'] in small_fingerprints
                                                  for r in full_plan['requests']),
        note='The first nine development tasks have been reused for selection. Report those nine separately from the other 51.',
        model_inputs=['current_dual_RGB', 'current_measured_state8', 'task_text'],
        denoise_steps=a.denoise_steps, chunk_steps=a.chunk_steps, fp32_flow=True,prediction_samples=a.prediction_samples,inference_precision=a.inference_precision,
        fresh_noise_each_replan=not a.fixed_noise, diffusion_noise=noise_mode))
    model = load_model(a.checkpoint, prediction_samples=a.prediction_samples, inference_precision=a.inference_precision)
    stats = prepared_stats(Path(metadata['prepared']))
    for label, plan, per_sku in [('independent_noise18', noise_plan, 6),
                                 ('reused_development9', read(small), 3)]:
        result = benchmark_skus(model, stats, a.out / label, plan, stop_on_failure=False,
                                denoise_steps=a.denoise_steps, chunk_steps=a.chunk_steps, resample_noise=not a.fixed_noise,
                                prune_frame_cache=not a.keep_frame_cache)
        assert all(t['prediction_samples']==a.prediction_samples
                   and t['inference_precision']==a.inference_precision for t in result['results'])
        write(a.out / label / 'records_audit.json', verify_records(result))
        if not gate(result, per_sku, per_sku):
            write(a.out / 'result.json', dict(passed=False, stage=label, result=result,prediction_samples=a.prediction_samples,inference_precision=a.inference_precision,
                development60_run=False, formal300_run=False, next='review failures and continue training development'))
            return 1
    assert hashes == source_hashes() and checkpoint_hash == digest(a.checkpoint)
    del model
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    command = [sys.executable, str(ROOT / 'scripts/tcb710_sku_acceptance.py'),
               '--checkpoint', str(a.checkpoint), '--out', str(a.out / 'acceptance'),
               '--chunk-steps', str(a.chunk_steps), '--denoise-steps', str(a.denoise_steps),
               '--prediction-samples', str(a.prediction_samples),
               '--inference-precision', a.inference_precision]
    if a.fixed_noise:
        command.append('--fixed-noise')
    if a.keep_frame_cache:
        command.append('--keep-frame-cache')
    code = subprocess.run(command, cwd=ROOT, check=False).returncode
    result = read(a.out / 'acceptance/result.json')
    assert hashes == source_hashes() and checkpoint_hash == digest(a.checkpoint)
    development = read(a.out / 'acceptance/development/benchmark_summary.json')
    separated = {}
    for label, reused in [('reused9', True), ('remaining51', False)]:
        trials = [t for t in development['results']
                  if (t['layout_fingerprint'] in small_fingerprints) == reused]
        separated[label] = dict(trials=len(trials),
            successes=sum(t['grasp_and_place_verified'] for t in trials),
            collisions=sum(t['collision'] for t in trials),
            wrong_pickups=sum(t['wrong_pickup'] for t in trials),
            by_sku={sku: dict(trials=sum(t['target_sku'] == sku for t in trials),
                             successes=sum(t['target_sku'] == sku and t['grasp_and_place_verified']
                                           for t in trials))
                    for sku in ('wtnmc_box', 'wznnhz_box', 'ylcnn_box')})
    assert separated['reused9']['trials'] == 9 and separated['remaining51']['trials'] == 51
    write(a.out / 'development60_separated_summary.json', separated)
    write(a.out / 'result.json', dict(passed=result['passed'], stage=result['stage'],prediction_samples=a.prediction_samples,inference_precision=a.inference_precision,
        acceptance_result_sha256=digest(a.out / 'acceptance/result.json'),
        development60_separated_summary=separated,
        development60_run=True, formal300_run=result['stage'] == 'formal'))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
