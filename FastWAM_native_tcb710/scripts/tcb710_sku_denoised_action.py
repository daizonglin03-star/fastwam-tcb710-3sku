"""Pending training-only solver supervision; not installed or GPU verified.

Uses the same current observation, CPU Gaussian, original denoiser, schedule and
FP32 Euler accumulator as deployment. Expert actions enter only the final loss.
This replaces the velocity objective, so it must be labeled an objective
extension and cannot be described as the unchanged original Flow Matching loss.
"""
import torch
from torch.utils.checkpoint import checkpoint


def differentiable_prediction(model, sample, seed, steps=20, video_grad=False,
                              checkpoint_denoise=True):
    from tcb710_native_model import condition
    assert steps > 0 and not model.training
    assert sample['state'].shape[0] == 1, 'Resource-controlled single observation'
    conditioned = condition(model, sample, video_grad)
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    latents = torch.randn((1, 32, 7), generator=generator,
                          dtype=torch.float32).to(model.device)
    timesteps, deltas = model.infer_action_scheduler.build_inference_schedule(
        num_inference_steps=steps, device=model.device, dtype=torch.float32)

    def denoise(value, timestep):
        return model._denoise_action_with_video_cache(
            latents_action=value.to(model.torch_dtype),
            timestep_action=timestep.unsqueeze(0).to(model.torch_dtype),
            **conditioned)

    for timestep, delta in zip(timesteps, deltas):
        if checkpoint_denoise and torch.is_grad_enabled():
            # Original modules run in eval mode. No dropout/random layer needs
            # an RNG replay; non-reentrant checkpointing supports captured
            # visual-cache tensors even when the Gaussian is not trainable.
            prediction = checkpoint(denoise, latents, timestep,
                                    use_reentrant=False, preserve_rng_state=False)
        else:
            prediction = denoise(latents, timestep)
        latents = model.infer_action_scheduler.step(prediction.float(), delta, latents)
    return latents


def masked_action_error(prediction, target, action_is_pad,
                        first_action_weight=1., weighted_action_steps=16):
    assert prediction.shape == target.shape and prediction.shape[-2:] == (32, 7)
    assert action_is_pad.shape == prediction.shape[:2]
    assert first_action_weight > 0 and 1 <= weighted_action_steps <= 32
    error = (prediction.float()-target.float()).square().mean(-1)
    valid = (~action_is_pad.bool()).to(error.device, error.dtype)
    if first_action_weight != 1.:
        valid = valid.clone()
        valid[:, :weighted_action_steps] *= first_action_weight
    per_sample = (error*valid).sum(1)/valid.sum(1).clamp_min(1)
    return per_sample.mean()


def denoised_action_loss(model, sample, seed, steps=20, video_grad=False,
                         first_action_weight=1., weighted_action_steps=16,
                         checkpoint_denoise=True, diagnostics=None):
    prediction = differentiable_prediction(model, sample, seed, steps, video_grad,
                                           checkpoint_denoise)
    target = sample['action'].to(model.device, torch.float32)
    result = masked_action_error(prediction, target, sample['action_is_pad'],
                                 first_action_weight, weighted_action_steps)
    if diagnostics is not None:
        diagnostics.update(final_normalized_action_mse=float(result.detach()),
                           denoise_steps=steps, labels_used_as_denoiser_input=False)
    return result
