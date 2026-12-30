#!/usr/bin/env python3
"""Execute an unmodified FastWAM policy in the user's real MuJoCo scene."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

import numpy as np
import torch

from tcb710_native_data import (ROOT, SIM, ACTION_SPACE, STATE_SPACE, CROP, RELATIVE_POSITION,
    read, write, normalizers, text_context, image_from_observation, digest, prepared_stats)
from tcb710_native_model import load_model, checkpoint_metadata

SIM_PYTHON = Path('/home/yhn/miniforge3/envs/tcb710_sim/bin/python')


class Simulator:
    def __init__(self, out, xy, max_steps):
        self.log = (out / 'simulator_stdout.log').open('w')
        self.errors = (out / 'simulator_stderr.log').open('w')
        command = [str(SIM_PYTHON), str(SIM / 'scripts/fastwam_online_sim_endpoint.py'),
                   '--out', str(out / 'frames'), '--source-xy', *map(str, xy),
                   '--max-steps', str(max_steps), '--action-space', ACTION_SPACE,
                   '--state-space', STATE_SPACE, '--external-crop', *map(str, CROP), '--execute']
        env = dict(os.environ, MUJOCO_GL='egl', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        self.proc = subprocess.Popen(command, cwd=SIM, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.errors, text=True, bufsize=1, env=env)
        self.responses = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                if line.startswith('FASTWAM_RPC:'):
                    self.responses.put(json.loads(line[len('FASTWAM_RPC:'):]))
                else:
                    self.log.write(line)
                    self.log.flush()
        finally:
            self.responses.put(None)

    def receive(self):
        result = self.responses.get(timeout=240)
        if result is None:
            raise RuntimeError(f'Simulator exited: {self.proc.poll()}')
        if not result.get('ok'):
            raise RuntimeError(result.get('error', str(result)))
        return result

    def step(self, action):
        self.proc.stdin.write(json.dumps(dict(op='step', action7=action.tolist(), action_space=ACTION_SPACE))+'\n')
        self.proc.stdin.flush()
        return self.receive()

    def snapshot(self):
        self.proc.stdin.write('{"op":"snapshot"}\n')
        self.proc.stdin.flush()
        return self.receive()['snapshot']

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"op":"close"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.terminate()
                self.proc.wait(timeout=10)
        self.log.close()
        self.errors.close()


def infer(model, image, measured_state8, state_norm, action_norm, text, seed, steps, fp32_flow=False,
          relative_position=False):
    """Allowlisted model inputs: no object truth, reference, time or memory."""
    if getattr(model, 'tcb710_prediction_samples', 1) > 1:
        from tcb710_sku_noise_ensemble import infer_mean
        return infer_mean(model,image,measured_state8,state_norm,action_norm,text,seed,steps,fp32_flow,relative_position)
    state = torch.as_tensor(measured_state8, dtype=torch.float32)
    assert state.shape == (8,) and torch.isfinite(state).all()
    with torch.inference_mode():
        if fp32_flow:
            # Same original layers, initial Gaussian, schedule and Euler rule.
            # Keep the numerical integration accumulator in FP32 so a small
            # final correction is not rounded away at every BF16 update.
            from tcb710_native_model import condition
            sample = dict(image=image.unsqueeze(0), state=state_norm.forward(state).unsqueeze(0),
                          context=text['context'].unsqueeze(0),
                          context_mask=text['mask'].bool().unsqueeze(0))
            conditioned = condition(model, sample)
            generator = torch.Generator(device='cpu').manual_seed(int(seed))
            latents = torch.randn((1, 32, 7), generator=generator, dtype=torch.float32).to(model.device)
            timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(
                num_inference_steps=steps, device=model.device, dtype=torch.float32)
            for timestep, delta in zip(timesteps, deltas):
                prediction = model._denoise_action_with_video_cache(
                    latents_action=latents.to(model.torch_dtype),
                    timestep_action=timestep.unsqueeze(0).to(model.torch_dtype), **conditioned)
                latents = model.infer_action_scheduler.step(prediction.float(), delta, latents)
            result = dict(action=latents[0].cpu())
        else:
            result = model.infer_action(
                prompt=None, input_image=image.unsqueeze(0),
                proprio=state_norm.forward(state).unsqueeze(0),
                context=text['context'].unsqueeze(0), context_mask=text['mask'].bool().unsqueeze(0),
                action_horizon=32, num_inference_steps=steps, seed=int(seed),
                rand_device='cpu', compile_action_infer=False)
    actions = action_norm.backward(result['action']).numpy()
    if relative_position:
        actions[:, :3] += np.asarray(measured_state8[:3], dtype=np.float32)
    assert actions.shape == (32, 7) and np.isfinite(actions).all()
    return actions


def make_video(observations, path):
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 20, (448, 224))
    assert writer.isOpened()
    try:
        for obs in observations:
            paths = obs['images']
            images = [cv2.imread(paths.get('external_full', paths['external'])),
                      cv2.imread(paths['wrist'])]
            assert all(x is not None and x.shape == (224, 224, 3) for x in images)
            writer.write(np.concatenate(images, axis=1))
    finally:
        writer.release()


def rollout(model, stats, out, xy=(.17,-.27), seed=20261103,
            denoise_steps=20, chunk_steps=4, max_steps=600, resample_noise=True, snapshot_every=0,
            fp32_flow=False):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    state_norm, action_norm = normalizers(stats)
    text = text_context()
    relative_position = stats.get('policy_action_encoding') == RELATIVE_POSITION
    summary = dict(status='running', source_xy=list(xy), seed=seed,
                   executed_steps=0, collision=False, observed_grasp=False,
                   max_object_lift_m=0., placement_stable_steps=0,
                   tracking_hold_steps=0, model='original_fastwam_no_extra_modules',
                   policy_inputs=['current_dual_RGB', 'current_measured_state8', 'task_text'],
                   action_space=ACTION_SPACE, state_space=STATE_SPACE,
                   policy_action_encoding=stats.get('policy_action_encoding', ACTION_SPACE),
                   denoise_steps=denoise_steps, chunk_steps=chunk_steps,
                   flow_accumulator_dtype='float32' if fp32_flow else 'bfloat16_upstream_default',
                   diffusion_noise='fresh_seeded_noise_each_replan' if resample_noise else 'same_noise_each_replan',
                   snapshot_every=snapshot_every,
                   initial_memory=False, state_history=False, time_context=False,
                   auxiliary_network=False, grip_hold=False, target_projection=False,
                   output=str(out))
    observations = []
    snapshots = []
    noise_rng = np.random.default_rng(seed)
    simulator = Simulator(out, xy, max_steps)
    started = time.monotonic()
    try:
        initial = simulator.receive()
        assert initial['action_space'] == ACTION_SPACE and initial['state_space'] == STATE_SPACE
        obs = initial['initial']
        observations.append(obs)
        z0 = float(obs['object_xyz'][2])
        with (out / 'actions.jsonl').open('w') as log:
            while summary['executed_steps'] < max_steps:
                # Only this current observation and the fixed instruction enter
                # the policy. All object telemetry below is evaluation-only.
                image = image_from_observation(obs['images'])
                chunk_anchor_xyz = np.asarray(obs['eef_state8'][:3], dtype=np.float32).tolist()
                begin = time.monotonic()
                noise_seed = int(noise_rng.integers(0, 2**31-1)) if resample_noise else seed
                predictions = infer(model, image, obs['eef_state8'], state_norm, action_norm,
                                    text, noise_seed, denoise_steps, fp32_flow, relative_position)
                inference_s = time.monotonic() - begin
                for i in range(min(chunk_steps, max_steps-summary['executed_steps'])):
                    action = predictions[i].astype(float)
                    sent = action.copy()
                    sent[6] = np.clip(sent[6], -1, 1)
                    response = simulator.step(sent)
                    obs = response['observation']
                    observations.append(obs)
                    summary['executed_steps'] += 1
                    summary['observed_grasp'] |= bool(obs['grasped'])
                    summary['collision'] |= bool(response['collision'])
                    summary['max_object_lift_m'] = max(summary['max_object_lift_m'], float(obs['object_xyz'][2])-z0)
                    summary['tracking_hold_steps'] += int(response['adapter']['state'] == 'tracking_hold')
                    stationary = (obs['task_success'] and not obs['grasped']
                                  and np.linalg.norm(obs['object_linear_velocity_m_s']) < .02)
                    summary['placement_stable_steps'] = summary['placement_stable_steps']+1 if stationary else 0
                    log.write(json.dumps(dict(frame=obs['frame'], prediction=action.tolist(),
                        action_sent=sent.tolist(), measured_state8=obs['eef_state8'],
                        object_xyz=obs['object_xyz'], grasped=obs['grasped'],
                        task_success=obs['task_success'], collision=response['collision'],
                        object_linear_velocity_m_s=obs['object_linear_velocity_m_s'],
                        placement_stable_steps=summary['placement_stable_steps'],
                        inference_wall_s=inference_s, diffusion_noise_seed=noise_seed,
                        chunk_anchor_xyz=chunk_anchor_xyz,
                        adapter=response['adapter']))+'\n')
                    log.flush()
                    if snapshot_every and summary['executed_steps'] % snapshot_every == 0 and not response['collision']:
                        snapshots.append(simulator.snapshot())
                        write(out / 'recovery_snapshots.json', snapshots)
                    if summary['collision'] or summary['placement_stable_steps'] >= 20:
                        break
                if summary['collision'] or summary['placement_stable_steps'] >= 20:
                    break
        success = (summary['observed_grasp'] and summary['max_object_lift_m'] >= .04
                   and summary['placement_stable_steps'] >= 20 and not summary['collision']
                   and summary['tracking_hold_steps'] == 0)
        summary['status'] = 'success' if success else 'collision' if summary['collision'] else 'step_limit'
        summary['grasp_and_place_verified'] = bool(success)
    except (RuntimeError, ValueError, queue.Empty) as exc:
        summary.update(status='error', error=str(exc), grasp_and_place_verified=False)
    finally:
        simulator.close()
        if observations:
            video = out / 'rollout_dual_camera.mp4'
            make_video(observations, video)
            summary['video'] = str(video)
            summary['video_frames'] = len(observations)
        summary['elapsed_wall_s'] = time.monotonic()-started
        write(out / 'rollout_summary.json', summary)
    print('[NATIVE ROLLOUT]', out.name, summary['status'], summary['executed_steps'],
          'lift', round(summary['max_object_lift_m'], 4), flush=True)
    return summary


def benchmark(model, stats, out, positions, seed, denoise_steps=20,
              chunk_steps=4, stop_on_failure=False, resample_noise=True, fp32_flow=False):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    from tcb710_native_audit import audit_forward
    from tcb710_native_data import Samples, validation_episodes
    validation = validation_episodes(stats)
    audit_forward(model, Samples(validation, stats).get(0, 0), out / 'native_forward_audit.json')
    prediction_audit(model, stats, validation, out / 'heldout_prediction_audit.json', 2026110301,
                     denoise_steps, fp32_flow)
    trials = [dict(label=f'case_{i:03d}', source_xy=list(xy), seed=seed+i if resample_noise else seed)
              for i, xy in enumerate(positions)]
    write(out / 'benchmark_plan.json', dict(trials=trials, chunk_steps=chunk_steps,
           denoise_steps=denoise_steps, resample_noise=resample_noise,
           fp32_flow=fp32_flow,
           policy_inputs=['current_RGB','current_state8','text']))
    results = []
    for trial in trials:
        result = rollout(model, stats, out / trial['label'], trial['source_xy'], trial['seed'],
                         denoise_steps, chunk_steps, resample_noise=resample_noise, fp32_flow=fp32_flow)
        results.append(result)
        summary = dict(trials_planned=len(trials), trials=len(results),
                       successes=sum(r['grasp_and_place_verified'] for r in results),
                       collisions=sum(r['collision'] for r in results), results=results)
        write(out / 'benchmark_summary.json', summary)
        if stop_on_failure and not result['grasp_and_place_verified']:
            break
    return summary


def prediction_audit(model, stats, episodes, path, seed, denoise_steps=20, fp32_flow=False):
    """Teacher-forced inference error is diagnostic, never task acceptance."""
    from tcb710_native_data import Samples
    samples = Samples(episodes, stats)
    state_norm, action_norm = normalizers(stats)
    text = text_context()
    records = []
    for ep in [0, len(episodes)//2, len(episodes)-1]:
        episode = episodes[ep]
        for fraction in [0., .15, .20, .30, .50, .80, .95]:
            frame = min(int(fraction*len(episode['actions'])), len(episode['actions'])-1)
            prediction = infer(model, samples.get(ep, frame)['image'][0], episode['states'][frame],
                               state_norm, action_norm, text, seed, denoise_steps, fp32_flow,
                               stats.get('policy_action_encoding') == RELATIVE_POSITION)
            expected = episode['actions'][frame]
            difference = prediction[0]-expected
            records.append(dict(episode=ep, frame=frame, fraction=fraction,
                                xyz_error_m=float(np.linalg.norm(difference[:3])),
                                grip_abs_error=float(abs(difference[6])),
                                prediction=prediction[0].tolist(), expected=expected.tolist()))
    result = dict(kind='heldout_teacher_forced_inference_not_closed_loop_acceptance',
                  flow_accumulator_dtype='float32' if fp32_flow else 'bfloat16_upstream_default',
                  samples=len(records), mean_xyz_error_m=float(np.mean([r['xyz_error_m'] for r in records])),
                  max_xyz_error_m=max(r['xyz_error_m'] for r in records), records=records)
    write(path, result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--source-xy', type=float, nargs=2, default=[.17, -.27])
    p.add_argument('--denoise-steps', type=int, default=20)
    p.add_argument('--chunk-steps', type=int, default=4)
    p.add_argument('--seed', type=int, default=20261103)
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--fixed-noise', action='store_true', help='Diagnostic: reuse noise on each replan')
    p.add_argument('--fp32-flow', action='store_true', help='Original BF16 network with FP32 Euler accumulation')
    p.add_argument('--snapshot-every', type=int, default=0, help='Save physical states for offline expert corrections only')
    args = p.parse_args()
    payload = checkpoint_metadata(args.checkpoint)
    prepared = Path(payload['prepared'])
    assert payload['stats_sha256'] == digest(prepared / 'dataset_stats.json')
    if args.preflight:
        print(json.dumps(dict(passed=True, checkpoint=str(args.checkpoint),
              policy_inputs=['current_dual_RGB', 'current_measured_state8', 'task_text'], added_parameters=0), indent=2))
        return
    model = load_model(args.checkpoint)
    result = rollout(model, prepared_stats(prepared), args.out,
                     args.source_xy, args.seed, args.denoise_steps, args.chunk_steps,
                     resample_noise=not args.fixed_noise, snapshot_every=args.snapshot_every,
                     fp32_flow=args.fp32_flow)
    raise SystemExit(0 if result['grasp_and_place_verified'] else 1)


if __name__ == '__main__':
    main()
