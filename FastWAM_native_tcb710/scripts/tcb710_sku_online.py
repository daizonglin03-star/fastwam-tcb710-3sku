#!/usr/bin/env python3
"""Prompt-selected, original FastWAM three-SKU closed-loop execution."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import numpy as np

from tcb710_native_data import (ROOT, ACTION_SPACE, STATE_SPACE, read, write, digest,
                                text_context, normalizers, image_from_observation, prepared_stats)
from tcb710_native_online import Simulator, SIM_PYTHON, infer, make_video
from tcb710_native_model import load_model, checkpoint_metadata


class SkuSimulator(Simulator):
    def __init__(self, out, request, max_steps):
        self.out = out
        self.log = (out / 'simulator_stdout.log').open('w')
        self.errors = (out / 'simulator_stderr.log').open('w')
        path = out / 'scene_request.json'
        write(path, request)
        env = dict(os.environ, MUJOCO_GL='egl', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        self.proc = subprocess.Popen([str(SIM_PYTHON), str(ROOT / 'scripts/tcb710_sku_sim_endpoint.py'),
            '--request', str(path), '--out', str(out / 'frames'), '--max-steps', str(max_steps)],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
            text=True, bufsize=1, env=env)
        self.responses = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def receive(self):
        try:
            return super().receive()
        except RuntimeError as exc:
            try:
                code = self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                code = self.proc.poll()
            raise RuntimeError(f'{exc}; simulator returncode={code}; see {self.out / "simulator_stderr.log"}') from exc

    def close(self):
        super().close()
        write(self.out/'simulator_exit.json',dict(returncode=self.proc.returncode))


def rollout_sku(model, stats, out, request, seed=20261104, denoise_steps=20,
                chunk_steps=16, max_steps=800, diagnose_prompt=False, resample_noise=True):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    target = request['target_sku']
    policy_instruction = request.get('policy_instruction') or stats.get('instruction_by_sku',{}).get(target,request['instruction'])
    text = text_context(policy_instruction)
    state_norm, action_norm = normalizers(stats)
    summary = dict(status='running', target_sku=target, instruction=request['instruction'],
                   policy_instruction=policy_instruction,
                   source_xy=request['initial_positions_xy_m'][target], seed=seed,
                   layout_fingerprint=request['layout_fingerprint'], executed_steps=0,
                   collision=False, wrong_pickup=False, observed_grasp=False,
                   max_object_lift_m=0., placement_stable_steps=0, tracking_hold_steps=0,
                   model='original_fastwam_no_extra_modules',
                   policy_inputs=['current_dual_RGB','current_measured_state8','task_text'],
                   denoise_steps=denoise_steps, chunk_steps=chunk_steps,
                   prediction_samples=getattr(model,'tcb710_prediction_samples',1),
                   inference_precision=getattr(model,'tcb710_inference_precision','bf16'),
                   network_parameter_dtype=str(next(model.parameters()).dtype),
                   flow_accumulator_dtype='float32', action_space=ACTION_SPACE, state_space=STATE_SPACE,
                   diffusion_noise='fresh_seeded_noise_each_replan' if resample_noise else 'same_noise_each_replan',
                   initial_memory=False, state_history=False, time_context=False,
                   auxiliary_network=False, grip_hold=False, target_projection=False,
                   closure_gate='any_object_proximity_independent_of_prompt', output=str(out))
    summary['image_preprocessing'] = stats.get('image_preprocessing', {})
    observations = []
    recovery_snapshots=[]
    simulator = SkuSimulator(out, dict(request,policy_instruction=policy_instruction,
                                      image_preprocessing=stats.get('image_preprocessing', {})), max_steps)
    rng = np.random.default_rng(seed)
    fixed_noise_seed = int(np.random.default_rng(seed).integers(0, 2**31-1))
    started = time.monotonic()
    try:
        handshake = simulator.receive()
        assert handshake['action_space'] == ACTION_SPACE and handshake['state_space'] == STATE_SPACE
        obs = handshake['initial']
        observations.append(obs)
        initial_z = {sku: row['xyz'][2] for sku, row in obs['objects'].items()}
        summary['initial_image_sha256'] = {k:digest(obs['images'][k]) for k in ('external','wrist')}
        with (out / 'actions.jsonl').open('w') as log:
            while summary['executed_steps'] < max_steps:
                begin = time.monotonic()
                noise_seed = int(rng.integers(0, 2**31-1)) if resample_noise else fixed_noise_seed
                predictions = infer(model, image_from_observation(obs['images']), obs['eef_state8'],
                                    state_norm, action_norm, text, noise_seed, denoise_steps, True)
                if diagnose_prompt and summary['executed_steps'] == 0:
                    instructions = stats.get('instruction_by_sku') or read(ROOT/'configs/experiments/tcb710_sku_collection_extension90.json')['instruction_by_sku']
                    diagnostic = {}
                    for sku, instruction in instructions.items():
                        alternative = infer(model, image_from_observation(obs['images']), obs['eef_state8'],
                            state_norm, action_norm, text_context(instruction), noise_seed, denoise_steps, True)
                        diagnostic[sku] = alternative[[0,15,31]].tolist()
                    write(out/'same_observation_prompt_diagnostic.json',dict(
                        kind='diagnostic_only_not_used_to_select_or_modify_executed_actions',
                        same_current_RGB_state_and_diffusion_noise=True, predictions=diagnostic))
                elapsed = time.monotonic() - begin
                for i in range(min(chunk_steps, max_steps-summary['executed_steps'])):
                    prediction = predictions[i].astype(float)
                    sent = prediction.copy()
                    sent[6] = np.clip(sent[6], -1., 1.)
                    response = simulator.step(sent)
                    obs = response['observation']
                    observations.append(obs)
                    obj = obs['objects'][target]
                    summary['executed_steps'] += 1
                    summary['collision'] |= bool(response['collision'])
                    summary['observed_grasp'] |= bool(obj['grasped'])
                    summary['max_object_lift_m'] = max(summary['max_object_lift_m'], obj['xyz'][2]-initial_z[target])
                    summary['wrong_pickup'] |= any(r['grasped'] and r['xyz'][2]-initial_z[sku] >= .01
                                                  for sku,r in obs['objects'].items() if sku != target)
                    stable = (obj['in_basket'] and not obj['grasped']
                              and np.linalg.norm(obj['linear_velocity']) < .02
                              and np.linalg.norm(obj['angular_velocity']) < .2)
                    summary['placement_stable_steps'] = summary['placement_stable_steps']+1 if stable else 0
                    log.write(json.dumps(dict(frame=obs['frame'], prediction=prediction.tolist(),
                        action_sent=sent.tolist(), measured_state8=obs['eef_state8'],
                        object_xyz=obj['xyz'], grasped=obj['grasped'], task_success=bool(stable),
                        objects=obs['objects'], wrong_pickup=summary['wrong_pickup'], collision=response['collision'],
                        object_linear_velocity_m_s=obj['linear_velocity'],
                        placement_stable_steps=summary['placement_stable_steps'],
                        inference_wall_s=elapsed, diffusion_noise_seed=noise_seed, adapter=response['adapter']))+'\n')
                    log.flush()
                    if (request.get('save_recovery_snapshots') and not response['collision']
                            and summary['executed_steps'] in request.get('snapshot_steps',[48,80,112])):
                        assert request['split']=='train'
                        recovery_snapshots.append(simulator.snapshot())
                        write(out/'recovery_snapshots.json',recovery_snapshots)
                    if summary['collision'] or summary['wrong_pickup'] or summary['placement_stable_steps'] >= 20:
                        break
                if summary['collision'] or summary['wrong_pickup'] or summary['placement_stable_steps'] >= 20:
                    break
        success = (summary['observed_grasp'] and summary['max_object_lift_m'] >= .04
                   and summary['placement_stable_steps'] >= 20
                   and not summary['collision'] and not summary['wrong_pickup'])
        summary['status'] = ('success' if success else 'wrong_pickup' if summary['wrong_pickup']
                             else 'collision' if summary['collision'] else 'step_limit')
        summary['grasp_and_place_verified'] = bool(success)
    except (RuntimeError, ValueError, queue.Empty) as exc:
        summary.update(status='error', error=str(exc), grasp_and_place_verified=False)
    finally:
        simulator.close()
        native_video=out/'frames/native_dual_camera.mp4'
        if native_video.is_file():
            summary['native_video']=str(native_video)
        if observations:
            video = out / 'rollout_dual_camera.mp4'
            make_video(observations, video)
            summary.update(video=str(video), video_frames=len(observations))
        summary['elapsed_wall_s'] = time.monotonic() - started
        write(out / 'rollout_summary.json', summary)
    print('[SKU ROLLOUT]', target, summary['status'], summary['executed_steps'],
          'lift=', round(summary['max_object_lift_m'],4), flush=True)
    return summary


def prune_verified_frame_cache(trial):
    """Keep videos and hashes while releasing newly generated acceptance PNGs."""
    out = Path(trial['output'])
    video = Path(trial['video'])
    probe = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
        '-show_entries','stream=nb_read_frames','-of','json',str(video)],text=True)
    assert int(json.loads(probe)['streams'][0]['nb_read_frames']) == trial['video_frames']
    frames = sorted((out/'frames').glob('frame_*.png'))
    manifest = dict(kind='transient_acceptance_RGB_cache_removed_after_video_verification',
        video_sha256=digest(video), video_frames=trial['video_frames'],
        action_log_sha256=digest(out/'actions.jsonl'),
        frames=[dict(name=p.name,sha256=digest(p),bytes=p.stat().st_size) for p in frames])
    write(out/'frame_cache_manifest.json',manifest)
    for path in frames:
        path.unlink()
    trial.update(frame_cache_pruned=True,frame_cache_manifest_sha256=digest(out/'frame_cache_manifest.json'))
    write(out/'rollout_summary.json',trial)


def benchmark_skus(model, stats, out, plan, stop_on_failure=False, denoise_steps=20, chunk_steps=16,
                   resample_noise=True, prune_frame_cache=False):
    # Release unused training allocations before the independent EGL renderer
    # asks the same GPU for its camera buffers.
    import torch
    torch.cuda.empty_cache()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'benchmark_plan.json', plan)
    results = []
    for i, request in enumerate(plan['requests']):
        result = rollout_sku(model, stats, out / f'case_{i:04d}_{request["target_sku"]}', request,
                             request['action_seed'], denoise_steps, chunk_steps,
                             plan.get('max_steps',800), diagnose_prompt=i==0, resample_noise=resample_noise)
        if prune_frame_cache and result.get('video'):
            prune_verified_frame_cache(result)
        results.append(result)
        by_sku = {}
        for sku in sorted({r['target_sku'] for r in results}):
            rows = [r for r in results if r['target_sku']==sku]
            by_sku[sku] = dict(trials=len(rows), successes=sum(r['grasp_and_place_verified'] for r in rows))
        summary = dict(trials_planned=len(plan['requests']), trials=len(results),
                       successes=sum(r['grasp_and_place_verified'] for r in results),
                       collisions=sum(r['collision'] for r in results),
                       wrong_pickups=sum(r['wrong_pickup'] for r in results), by_sku=by_sku, results=results)
        write(out / 'benchmark_summary.json', summary)
        if stop_on_failure and not result['grasp_and_place_verified']:
            break
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--plan', type=Path)
    p.add_argument('--request', type=Path)
    p.add_argument('--stop-on-failure', action='store_true')
    p.add_argument('--chunk-steps', type=int, default=16)
    p.add_argument('--denoise-steps', type=int, default=20)
    p.add_argument('--prediction-samples', type=int, choices=(1,4), default=1,
                   help='Mean of this many independently generated original-policy action samples')
    p.add_argument('--inference-precision', choices=('bf16','fp32'), default='bf16',
                   help='Precision of existing network weights and operations; flow accumulator stays FP32')
    p.add_argument('--fixed-noise',action='store_true',help='Reuse the same initial Gaussian at every replan')
    p.add_argument('--prune-frame-cache',action='store_true',
                   help='Remove temporary PNGs after verifying the retained video and recording hashes')
    a = p.parse_args()
    assert bool(a.plan) != bool(a.request)
    payload = checkpoint_metadata(a.checkpoint)
    stats = prepared_stats(Path(payload['prepared']))
    assert digest(Path(payload['prepared'])/'dataset_stats.json') == payload['stats_sha256']
    model = load_model(a.checkpoint, prediction_samples=a.prediction_samples, inference_precision=a.inference_precision)
    if a.plan:
        result = benchmark_skus(model, stats, a.out, read(a.plan), a.stop_on_failure,
                                a.denoise_steps, a.chunk_steps, not a.fixed_noise,
                                prune_frame_cache=a.prune_frame_cache)
        passed = result['trials'] == result['successes'] == result['trials_planned']
    else:
        request = read(a.request)
        result = rollout_sku(model, stats, a.out, request, request.get('action_seed',20261104),
                            a.denoise_steps, a.chunk_steps, resample_noise=not a.fixed_noise)
        if a.prune_frame_cache and result.get('video'):
            prune_verified_frame_cache(result)
        passed = result['grasp_and_place_verified']
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
