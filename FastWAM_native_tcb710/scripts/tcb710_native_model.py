"""Original upstream FastWAM modules, without learned additions or extra tokens."""
from contextlib import nullcontext
import torch
from hydra.utils import instantiate
from tcb710_native_data import ROOT, BASE, config, digest, read


def checkpoint_metadata(checkpoint):
    """Accept native partial weights or the exported official checkpoint layout."""
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if payload.get('format') == 'fastwam_tcb710_native_v1':
        return {k: v for k, v in payload.items() if k != 'trained_parameters'}
    assert set(['mot', 'proprio_encoder']) <= payload.keys()
    from pathlib import Path
    metadata = read(Path(checkpoint).with_suffix('.json'))
    assert metadata['format'] == 'upstream_full_fastwam_checkpoint'
    assert metadata['checkpoint_sha256'] == digest(checkpoint)
    return metadata


def architecture(model):
    return {name: list(value.shape) for name, value in model.state_dict().items()}


def load_model(checkpoint=None, prediction_samples=1, inference_precision="bf16"):
    assert prediction_samples in (1,4)
    assert inference_precision in ("bf16", "fp32")
    cfg = config()
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device='cuda:0')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True) if checkpoint else None
    full = payload is not None and 'mot' in payload
    if full:
        checkpoint_metadata(checkpoint)
    base = payload if full else torch.load(BASE, map_location='cpu', weights_only=True, mmap=True)
    model.mot.load_state_dict(base['mot'], strict=True)
    model.proprio_encoder.load_state_dict(base['proprio_encoder'], strict=True)
    model.requires_grad_(False)
    model.eval()
    names = dict(model.named_parameters())
    if checkpoint and not full:
        assert payload['format'] == 'fastwam_tcb710_native_v1'
        assert payload['architecture'] == architecture(model)
        assert payload['model_source_sha256'] == digest(ROOT / 'src/fastwam/models/wan22/fastwam.py')
        with torch.no_grad():
            for key, value in payload['trained_parameters'].items():
                assert key in names and names[key].shape == value.shape
                names[key].copy_(value)
    if inference_precision == "fp32":
        # Exact promotion of stored values; Module.float preserves complex buffers.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        model.float()
        model.torch_dtype = torch.float32
    model.tcb710_prediction_samples = prediction_samples
    model.tcb710_inference_precision = inference_precision
    return model


def condition(model, sample, video_grad=False):
    """The official action branch sees only the current video frame.

    First-frame causal attention makes future video tokens irrelevant to actions.
    This is the upstream cached inference path with gradients enabled for the
    selected original modules. No controller/history/time/position token exists.
    """
    context = sample['context'].to(model.device, model.torch_dtype)
    mask = sample['context_mask'].to(model.device, torch.bool)
    context, mask = model._append_proprio_to_context(
        context=context, context_mask=mask,
        proprio=sample['state'].to(model.device, model.torch_dtype))
    with torch.no_grad():
        image = sample['image'].to(model.device, model.torch_dtype)
        # The upstream image helper deliberately accepts one image at a time.
        latent = torch.cat([model._encode_input_image_latents_tensor(frame.unsqueeze(0))
                            for frame in image], dim=0)
    with (nullcontext() if video_grad else torch.no_grad()):
        video = model.video_expert.prepare(
            x=latent, timestep=torch.zeros(len(image), device=model.device, dtype=model.torch_dtype),
            context=context.detach(), context_mask=mask, action=None,
            fuse_vae_embedding_in_latents=bool(model.video_expert.fuse_vae_embedding_in_latents))
        tokens, _, modulation, visual_context, visual_mask, freqs, _, _, _, per_frame = video
        count = tokens.shape[1]
        attention = model._build_mot_attention_mask(
            video_seq_len=count, action_seq_len=32, video_tokens_per_frame=per_frame, device=model.device)
        keys, values = model.mot.prefill_video_cache_tensor(
            video_tokens=tokens, video_freqs=freqs, video_t_mod=modulation,
            video_context=visual_context, video_context_mask=visual_mask,
            video_attention_mask=attention[:count, :count])
    assert context.shape[1] == 129  # 128 text positions + upstream proprio token.
    return dict(context=context, context_mask=mask, video_cache_k=keys, video_cache_v=values,
                action_attention_mask=attention[count:, :])


def loss(model, sample, video_grad=False, first_action_weight=1., weighted_action_steps=4,
         timestep_fraction_range=None, conditional_endpoint=False, gripper_loss_weight=1.,
         xyz_loss_weights=None, reference_flow_entry=None, reference_flow_weight=0.,
         flow_diagnostics=None):
    conditioned = condition(model, sample, video_grad)
    actions = sample['action'].to(model.device, model.torch_dtype)
    noise = torch.randn_like(actions)
    scheduler = model.train_action_scheduler
    timestep = scheduler.sample_training_t(len(actions), model.device, actions.dtype)
    if timestep_fraction_range is not None:
        low, high = timestep_fraction_range
        timestep = timestep * (high-low) + low * scheduler.num_train_timesteps
    if conditional_endpoint:
        # At the pure-noise endpoint, the network must recover each branch
        # from current vision/text/state; noisy expert actions reveal nothing.
        # The official target is unchanged. A unit weight explicitly extends
        # the original scheduler, whose endpoint weight would otherwise be 0.
        timestep = torch.full_like(timestep,float(scheduler.num_train_timesteps))
    target = scheduler.training_target(actions, noise, timestep)
    noised_actions = scheduler.add_noise(actions, noise, timestep)
    prediction = model._denoise_action_with_video_cache(
        latents_action=noised_actions,
        timestep_action=timestep, **conditioned)
    squared = (prediction.float() - target.float()).square()
    if gripper_loss_weight==1. and xyz_loss_weights is None:
        error=squared.mean(-1)
    else:
        # Weight the existing gripper target in the original velocity loss.
        # No extra output, controller, target coordinates or inference rule.
        assert gripper_loss_weight>0 and squared.shape[-1]==7
        weights=torch.ones(7,device=squared.device,dtype=squared.dtype)
        weights[-1]=gripper_loss_weight
        if xyz_loss_weights is not None:
            assert len(xyz_loss_weights)==3 and all(w>0 for w in xyz_loss_weights)
            weights[:3]=torch.as_tensor(xyz_loss_weights,device=squared.device,dtype=squared.dtype)
        error=(squared*weights).sum(-1)/weights.sum()
    valid = (~sample['action_is_pad']).to(model.device, error.dtype)
    if first_action_weight != 1.:
        valid = valid.clone()
        valid[:, :weighted_action_steps] *= first_action_weight
    per_sample = (error * valid).sum(1) / valid.sum(1).clamp_min(1)
    weight = torch.ones_like(per_sample) if conditional_endpoint else scheduler.training_weight(timestep).to(per_sample)
    original = (per_sample * weight).mean()
    if reference_flow_entry is None:
        assert reference_flow_weight == 0.
        return original
    assert reference_flow_weight > 0 and not conditional_endpoint
    from tcb710_sku_flow_reference import reference_penalty
    penalty = reference_penalty(prediction, noised_actions, timestep, reference_flow_entry,
        sample, scheduler, first_action_weight, weighted_action_steps,
        gripper_loss_weight, xyz_loss_weights)
    if flow_diagnostics is not None:
        flow_diagnostics.update(original_flow_loss=float(original.detach()),
            reference_flow_loss=float(penalty.detach()))
    return original + reference_flow_weight * penalty


def select_parameters(model, action_blocks=8, video_kv_blocks=0, video_qo_blocks=0, video_patch=False,
                      video_ffn_blocks=0, text_embeddings=False, video_text_blocks=0, action_text_blocks=0,
                      action_self_blocks=0, action_text_embedding=False,
                      freeze_action_expert=False, freeze_proprio_encoder=False):
    model.requires_grad_(False)
    for block in model.action_expert.blocks[-action_blocks:] if action_blocks else []:
        block.requires_grad_(True)
    for module in [model.action_expert.head, model.action_expert.action_encoder, model.proprio_encoder]:
        module.requires_grad_(True)
    if video_kv_blocks:
        for block in model.video_expert.blocks[-video_kv_blocks:]:
            block.self_attn.k.requires_grad_(True)
            block.self_attn.v.requires_grad_(True)
    if video_qo_blocks:
        # Final video output is unused by action-only training; its Q/O have no
        # gradient. Adapt preceding original projections which affect later K/V.
        for block in model.video_expert.blocks[-video_qo_blocks-1:-1]:
            block.self_attn.q.requires_grad_(True)
            block.self_attn.o.requires_grad_(True)
    if video_patch:
        model.video_expert.patch_embedding.requires_grad_(True)
    if video_ffn_blocks:
        # The final video block output is not consumed by the action branch.
        # Adapt preceding upstream FFNs, whose output supplies later K/V.
        for block in model.video_expert.blocks[-video_ffn_blocks-1:-1]:
            block.ffn.requires_grad_(True)
    if text_embeddings:
        model.action_expert.text_embedding.requires_grad_(True)
        model.video_expert.text_embedding.requires_grad_(True)
    if video_text_blocks:
        for block in model.video_expert.blocks[-video_text_blocks-1:-1]:
            block.cross_attn.requires_grad_(True)
    if action_text_blocks:
        for block in model.action_expert.blocks[-action_text_blocks:]:
            block.cross_attn.requires_grad_(True)
    if action_self_blocks:
        for block in model.action_expert.blocks[-action_self_blocks:]:
            block.self_attn.requires_grad_(True)
    if action_text_embedding:
        model.action_expert.text_embedding.requires_grad_(True)
    if freeze_action_expert:
        model.action_expert.requires_grad_(False)
    if freeze_proprio_encoder:
        model.proprio_encoder.requires_grad_(False)
    return [(name, p) for name, p in model.named_parameters() if p.requires_grad]
