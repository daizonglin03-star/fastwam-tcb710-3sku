#!/usr/bin/env python3
"""Check original FastWAM joint loss, temporal masks and memory on training data.

The small updates produced here are resource checks, never candidate weights.
The original network and its joint training_loss implementation are unchanged.
"""
import argparse
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from tcb710_native_data import (ROOT, Samples, digest, episodes_from_manifest,
    prepared_stats, preprocess_camera_rgb, read, write)
from tcb710_native_model import architecture, load_model, select_parameters


def video_sample(samples, rows, index, frame, image_spec):
    item = samples.get(index, frame)
    row = rows[index]
    n = len(row['actions'])
    offsets = np.arange(0, 33, 4)
    indices = np.minimum(frame+offsets, n)
    images = []
    with h5py.File(row['source']) as handle:
        assert handle['cameraColor/external'].shape[0] == n+1
        for i in indices:
            pair = [preprocess_camera_rgb(handle[f'cameraColor/{camera}'][int(i)], camera, image_spec)
                    for camera in ('external', 'wrist')]
            images.append(np.concatenate(pair, axis=1))
    video = torch.from_numpy(np.stack(images)).permute(3, 0, 1, 2).float()/127.5-1.
    assert torch.equal(video[:, 0], item['image'][0])
    return dict(video=video.unsqueeze(0), action=item['action'],
        action_is_pad=item['action_is_pad'], image_is_pad=torch.from_numpy(frame+offsets > n).unsqueeze(0),
        proprio=item['state'].unsqueeze(1), context=item['context'], context_mask=item['context_mask'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=4)
    parser.add_argument('--episode-index', type=int, default=0)
    parser.add_argument('--frame', type=int, default=64)
    args = parser.parse_args()
    assert 1 <= args.updates <= 4
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = read(args.prepared/'data_manifest.json')
    rows, _ = episodes_from_manifest(manifest)
    samples = Samples(rows, prepared_stats(args.prepared))
    batch = video_sample(samples, rows, args.episode_index, args.frame, manifest.get('image_preprocessing'))
    write(args.out/'plan.json', dict(checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=digest(args.checkpoint), manifest_sha256=digest(args.prepared/'data_manifest.json'),
        source=rows[args.episode_index]['source'], frame=args.frame, updates=args.updates,
        video_shape=list(batch['video'].shape), action_shape=list(batch['action'].shape),
        image_offsets=[0,4,8,12,16,20,24,28,32], training_only=True,
        original_joint_loss=True, optimizer='FP32 CPU master AdamW',
        purpose='resource_and_numerical_check_not_policy_training_or_acceptance',
        vae_execution='original eager encode function; skip cudagraph compilation for this resource check',
        note='Original joint loss also permits proprio gradients through video and uses uniform action weights; this is not claimed to be a single-factor comparison to cached-action training.',
        source_sha256=digest(Path(__file__))))
    model = load_model(args.checkpoint)
    signature = architecture(model)
    # Use the same original VAE function without recording a compilation graph.
    model._vae_encode_compiled = model.vae.model.encode
    # Black-box invariance check: future labels must not enter action inputs.
    # These are diagnostic forwards before any parameters are unfrozen.
    with torch.no_grad():
        inputs = model.build_inputs(batch)
        latent = inputs['input_latents']
        patch_t, patch_h, patch_w = model.video_expert.patch_size
        per_frame = (latent.shape[-2] // patch_h) * (latent.shape[-1] // patch_w)
        video_count = (latent.shape[-3] // patch_t) * per_frame
        mask = model._build_mot_attention_mask(video_count, 32, per_frame, model.device)
        assert not mask[video_count:, per_frame:video_count].any()
        assert not mask[:per_frame, per_frame:video_count].any()
        assert not mask[:video_count, video_count:].any()
        torch.manual_seed(2026110911)
        video_t = torch.full((1,), 500., device=model.device, dtype=model.torch_dtype)
        noisy_video = model.train_video_scheduler.add_noise(latent, torch.randn_like(latent), video_t)
        noisy_video[:, :, :1] = inputs['first_frame_latents']
        action = inputs['action']
        action_t = torch.full((1,), 500., device=model.device, dtype=model.torch_dtype)
        noisy_action = model.train_action_scheduler.add_noise(action, torch.randn_like(action), action_t)
        def predict(video, teacher_action):
            return model._joint_denoise_core(latents_video=video, latents_action=noisy_action,
                timestep_video=video_t, timestep_action=action_t, context=inputs['context'],
                context_mask=inputs['context_mask'], attention_mask=mask,
                fuse_vae_embedding_in_latents=inputs['fuse_vae_embedding_in_latents'],
                action_condition=teacher_action)
        video_a, action_a = predict(noisy_video, action)
        perturbed = noisy_video.clone()
        perturbed[:, :, 1:] = torch.randn_like(perturbed[:, :, 1:])
        video_b, action_b = predict(perturbed, -action.flip(1))
        torch.testing.assert_close(action_a, action_b, rtol=.02, atol=.02)
        action_difference = float((action_a.float() - action_b.float()).abs().max())
        future_difference = float((video_a.float() - video_b.float()).abs().max())
        assert future_difference > 0
        write(args.out/'causal_input_audit.json', dict(passed=True,
            future_video_and_video_teacher_actions_perturbed=True,
            current_image_text_state_and_noisy_actions_fixed=True,
            action_cannot_attend_to_future_video=True,
            first_frame_video_cannot_attend_to_future_video_or_actions=True,
            max_action_output_change=action_difference,
            max_video_output_change=future_difference, bf16_rtol=.02, bf16_atol=.02))
        del inputs, latent, mask, noisy_video, noisy_action, action, perturbed
        del video_a, video_b, action_a, action_b
    torch.cuda.empty_cache()
    selected = select_parameters(model, action_blocks=16, video_kv_blocks=1, video_patch=True,
                                 action_text_blocks=30, action_self_blocks=30, action_text_embedding=True)
    masters = [torch.nn.Parameter(p.detach().float().cpu().clone()) for _, p in selected]
    optimizer = torch.optim.AdamW(masters, lr=2e-6, betas=(.9,.95), weight_decay=.01, foreach=False)
    records = []
    started = time.monotonic()
    for step in range(1, args.updates+1):
        optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(2026110910+step)
        value, parts = model.training_loss(batch)
        assert torch.isfinite(value) and value.requires_grad
        value.backward()
        for (name, parameter), master in zip(selected, masters):
            assert parameter.grad is not None, name
            master.grad = parameter.grad.detach().float().cpu()
            parameter.grad = None
        norm = torch.nn.utils.clip_grad_norm_(masters, 1.)
        assert torch.isfinite(norm)
        optimizer.step()
        with torch.no_grad():
            for (_, parameter), master in zip(selected, masters):
                parameter.copy_(master)
        records.append(dict(step=step, loss=float(value.detach()), parts=parts,
            gradient_norm=float(norm), peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,
            elapsed_s=time.monotonic()-started))
        write(args.out/'progress.json', dict(completed=False, records=records))
        print('[JOINT RESOURCE]', records[-1], flush=True)
    assert architecture(model) == signature
    write(args.out/'result.json', dict(completed=True, resource_check_only=True,
        new_parameters=0, candidate_weights_saved=False, optimizer_device='cpu',
        trainable_parameters=sum(p.numel() for _, p in selected), records=records,
        peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30,
        inference_inputs_unchanged=True, original_model_source_sha256=digest(ROOT/'src/fastwam/models/wan22/fastwam.py')))


if __name__ == '__main__':
    main()
