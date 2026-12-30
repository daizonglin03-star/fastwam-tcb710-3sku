#!/usr/bin/env python3
"""Train original FastWAM layers on independent TCB710 demonstrations."""
import argparse
import math
from pathlib import Path
import time
import numpy as np
import torch

from tcb710_native_data import ROOT, BASE, Samples, read, write, digest, load_episodes, episodes_from_manifest, prepared_stats, training_phase_frames, training_grasp_transition_frames, image_preprocessing_contract
from tcb710_native_model import load_model, architecture, select_parameters, loss


def merge(samples):
    return {key: torch.cat([s[key] for s in samples]) for key in samples[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--init', type=Path)
    p.add_argument('--warmstart-new-action-encoding', action='store_true',
                   help='Explicitly reuse original layer tensors while retraining a new action encoding; never claims resume equivalence')
    p.add_argument('--warmstart-new-normalization', action='store_true',
                   help='Reuse original tensors with newly fitted training-only scales; retrains rather than resumes the old objective')
    p.add_argument('--warmstart-new-image-preprocessing', action='store_true',
                   help='Explicitly adapt existing tensors to a new declared camera crop; not an equivalent resume')
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--training-objective', choices=('cached-action', 'upstream-joint', 'denoised-action'),
                   default='cached-action',
                   help='Use the original video/action training_loss with training-only future labels; inference inputs stay unchanged')
    p.add_argument('--denoised-action-steps', type=int, default=20,
                   help='Training-only objective extension: differentiate the deployed original solver and supervise final actions')
    p.add_argument('--optimizer-device',choices=('cuda','cpu'),default='cuda',
                   help='Store the same FP32 master weights, gradients and AdamW states on CPU when GPU memory is shared')
    p.add_argument('--cpu-optimizer-prefix', action='append', default=[],
                   help='With a CUDA optimizer, offload only matching original parameter masters and AdamW states to CPU; repeatable')
    p.add_argument('--action-blocks', type=int, default=8)
    p.add_argument('--video-kv-blocks', type=int, default=0)
    p.add_argument('--video-qo-blocks', type=int, default=0)
    p.add_argument('--video-patch', action='store_true', help='Finetune the original visual patch embedding')
    p.add_argument('--video-ffn-blocks', type=int, default=0,
                   help='Finetune preceding original visual FFNs; adds no model modules')
    p.add_argument('--text-embeddings', action='store_true', help='Train existing action/video text projections')
    p.add_argument('--video-text-blocks', type=int, default=0, help='Train preceding original video cross-attention layers')
    p.add_argument('--action-text-blocks',type=int,default=0,help='Train original action cross-attention even in otherwise frozen early blocks')
    p.add_argument('--action-self-blocks',type=int,default=0,help='Train original action mixed visual/action attention in early blocks')
    p.add_argument('--action-text-embedding',action='store_true',help='Train original action text projection while keeping the video backbone frozen')
    p.add_argument('--freeze-action-expert', action='store_true',
                   help='Freeze every existing action layer, including its head and encoders, after scope selection')
    p.add_argument('--freeze-proprio-encoder', action='store_true',
                   help='Freeze the original state encoder after scope selection')
    p.add_argument('--paired-initial-probability', type=float, default=0.,
                   help='Sample complete instruction triplets from an identical initial scene, sharing diffusion noise/time')
    p.add_argument('--paired-recovery-probability',type=float,default=0.,
                   help='Sample three audited instructions from an identical off-trajectory physical state')
    p.add_argument('--paired-recovery-min-xyz-separation',type=float,default=0.,
                   help='Only paired updates: minimum pairwise mean XYZ label distance over the 32-step prefix, in meters; zero keeps all groups')
    p.add_argument('--paired-noise-fraction-range',type=float,nargs=2,
                   help='Optional high-noise sampling range for paired initial branches; original flow target and time weight remain')
    p.add_argument('--paired-conditional-endpoint',action='store_true',
                   help='Supplement paired initial branches with pure-noise flow endpoint and unit time weight; explicit objective extension')
    p.add_argument('--unpaired-conditional-endpoint-probability',type=float,default=0.,
                   help='Apply the explicit pure-noise/unit-weight extension to this fraction of ordinary trajectory updates; zero preserves previous behavior')
    p.add_argument('--first-action-weight', type=float, default=1.,
                   help='Weight the deployed action prefix; validation retains uniform official weights')
    p.add_argument('--gripper-loss-weight',type=float,default=1.,
                   help='Weight the existing gripper channel of the action flow velocity loss; validation remains uniform')
    p.add_argument('--xyz-loss-weights', type=float, nargs=3,
                   help='Optional positive weights for existing normalized XYZ flow channels; validation stays uniform')
    p.add_argument('--reference-flow-cache', type=Path,
                   help='Fixed initialization flow predictions for this exact training stream; training only')
    p.add_argument('--reference-flow-weight', type=float, default=0.,
                   help='Optional preservation penalty added to the original flow loss; zero preserves the default objective')
    p.add_argument('--policy-reference-cache', type=Path,
                   help='Training-only frozen final-action references on recovered successful train states')
    p.add_argument('--policy-reference-weight', type=float, default=0.,
                   help='Final-action reference penalty; with a cache and weight0, compute a matched zero-gradient control')
    p.add_argument('--policy-reference-max-grad-norm', type=float,
                   help='Optional separate FP32 norm cap on the weighted reference gradient before adding expert gradients')
    p.add_argument('--weighted-action-steps', type=int, default=4)
    p.add_argument('--extra-sample-probability', type=float, default=0.,
                   help='Mixture probability for newly collected correction datasets; zero uses uniform episodes')
    p.add_argument('--regular-sample-probability', type=float,
                   help='Optional mixture mass for the 600 complete regular/grid demonstrations; remaining mass uses old recoveries')
    p.add_argument('--extra-initial-frame-probability', type=float, default=.05,
                   help='Sampling probability of the actual correction initial state, instead of a uniform episode frame')
    p.add_argument('--initial-frame-probability', type=float, default=.05)
    p.add_argument('--recovery-sample-probability',type=float,default=0.,
                   help='Mixture mass for audited training-only policy-state expert continuations')
    p.add_argument('--recovery-initial-frame-probability',type=float,default=.3)
    p.add_argument('--sku-development-plan', type=Path,
                   help='Evaluate every target instruction in a frozen multi-SKU development plan')
    p.add_argument('--low-source-sample-probability', type=float, default=0.,
                   help='Training-only sampling mass for measured Z<0.88 m and Y<0; adds no policy input')
    p.add_argument('--phase-balanced-probability',type=float,default=0.,
                   help='Training-only sampling of approach/grasp/carry/place from recorded expert labels; no online phase input')
    p.add_argument('--grasp-transition-probability',type=float,default=0.,
                   help='For unpaired non-initial frames, sample a recorded closure/contact transition window')
    p.add_argument('--initial-before-phase',action='store_true',
                   help='Apply the configured initial-frame probability before phase sampling for unpaired updates')
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--online-every', type=int, default=0)
    p.add_argument('--online-positions', choices=['baseline3', 'grid9'], default='baseline3')
    p.add_argument('--online-seed', type=int, default=2026120392,
                   help='Fixed development noise sequence, independent of training update')
    p.add_argument('--online-chunk-steps', type=int, default=4)
    p.add_argument('--online-denoise-steps', type=int, default=20)
    p.add_argument('--online-fp32-flow', action='store_true')
    p.add_argument('--stop-on-development-pass', action='store_true',
                   help='Save and stop when every planned development position succeeds; formal acceptance remains required')
    p.add_argument('--seed', type=int, default=20261103)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    assert 0 <= args.action_blocks <= 30 and 0 <= args.video_kv_blocks <= 30
    assert 0 <= args.video_qo_blocks < 30
    assert 0 <= args.video_ffn_blocks < 30
    assert 0 <= args.video_text_blocks < 30
    assert 0 <= args.action_text_blocks <= 30
    assert 0 <= args.action_self_blocks <= 30
    assert 0 <= args.paired_initial_probability <= 1
    assert 0 <= args.paired_recovery_probability <= 1-args.paired_initial_probability
    assert args.paired_recovery_min_xyz_separation >= 0
    if args.paired_noise_fraction_range:
        assert args.paired_initial_probability and 0 <= args.paired_noise_fraction_range[0] < args.paired_noise_fraction_range[1] <= 1
    assert not args.paired_conditional_endpoint or args.paired_initial_probability
    assert not (args.paired_conditional_endpoint and args.paired_noise_fraction_range)
    assert 0 <= args.unpaired_conditional_endpoint_probability <= 1
    assert args.first_action_weight > 0
    assert args.gripper_loss_weight > 0
    assert args.xyz_loss_weights is None or all(math.isfinite(w) and w > 0 for w in args.xyz_loss_weights)
    assert math.isfinite(args.reference_flow_weight) and args.reference_flow_weight >= 0
    assert bool(args.reference_flow_cache) == bool(args.reference_flow_weight)
    assert math.isfinite(args.policy_reference_weight) and args.policy_reference_weight >= 0
    assert args.policy_reference_cache or args.policy_reference_weight == 0
    assert args.policy_reference_max_grad_norm is None or (args.policy_reference_cache
        and math.isfinite(args.policy_reference_max_grad_norm) and args.policy_reference_max_grad_norm > 0)
    if args.policy_reference_cache:
        assert args.init and args.training_objective in ('cached-action', 'denoised-action') and args.batch == 1
        assert not args.reference_flow_cache and not args.paired_conditional_endpoint
        assert not args.unpaired_conditional_endpoint_probability
        assert args.online_fp32_flow and args.online_denoise_steps == 20
    if args.reference_flow_cache:
        assert args.init and args.training_objective == 'cached-action'
        assert not args.paired_conditional_endpoint and not args.unpaired_conditional_endpoint_probability
    if args.training_objective == 'denoised-action':
        assert args.denoised_action_steps > 0
        assert args.denoised_action_steps == args.online_denoise_steps
        assert not args.paired_noise_fraction_range and not args.paired_conditional_endpoint
        assert args.unpaired_conditional_endpoint_probability == 0
        assert args.gripper_loss_weight == 1. and args.xyz_loss_weights is None
    if args.training_objective == 'upstream-joint':
        assert args.first_action_weight == args.gripper_loss_weight == 1., 'Original joint loss uses uniform action weights'
        assert not args.paired_noise_fraction_range and not args.paired_conditional_endpoint
        assert args.unpaired_conditional_endpoint_probability == 0
        assert args.xyz_loss_weights is None, 'Original joint loss uses uniform action channels'
    assert 1 <= args.weighted_action_steps <= 32
    assert 0 <= args.extra_sample_probability <= 1
    assert 0 <= args.extra_initial_frame_probability <= 1
    assert 0 <= args.initial_frame_probability <= 1
    assert 0 <= args.recovery_sample_probability <= 1
    assert 0 <= args.recovery_initial_frame_probability <= 1
    assert 0 <= args.low_source_sample_probability <= 1
    assert 0 <= args.phase_balanced_probability <= 1
    assert 0 <= args.grasp_transition_probability <= 1
    assert args.online_denoise_steps > 0
    assert 1 <= args.online_chunk_steps <= 32
    if args.regular_sample_probability is not None:
        assert 0 <= args.regular_sample_probability <= 1 - args.extra_sample_probability
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = read(args.prepared / 'data_manifest.json')
    stats = prepared_stats(args.prepared)
    assert manifest['stats_sha256'] == digest(args.prepared / 'dataset_stats.json')
    reference_cache = None
    if args.reference_flow_cache:
        reference_cache = torch.load(args.reference_flow_cache, map_location='cpu', weights_only=True)
        reference_metadata = reference_cache['metadata']
        assert reference_metadata['format'] == 'fastwam_fixed_reference_flow_cache_v1'
        assert reference_metadata['initialization_sha256'] == digest(args.init)
        assert reference_metadata['data_manifest_sha256'] == digest(args.prepared / 'data_manifest.json')
        assert reference_metadata['training_only'] and not reference_metadata['uses_development_or_formal_states']
        assert len(reference_cache['entries']) == args.steps * args.accum
        assert args.batch == 1
        for key in ('seed', 'steps', 'accum', 'batch', 'paired_noise_fraction_range', 'first_action_weight',
                    'weighted_action_steps', 'gripper_loss_weight', 'xyz_loss_weights'):
            assert reference_metadata['baseline_config'][key] == getattr(args, key), key
    inherited_parameter_names = set()
    if args.init:
        previous = torch.load(args.init, map_location='cpu', weights_only=True, mmap=True)
        previous_images = image_preprocessing_contract(read(Path(previous['prepared'])/'data_manifest.json'))
        current_images = image_preprocessing_contract(manifest)
        if previous_images != current_images:
            assert args.warmstart_new_image_preprocessing, 'Changed camera crops require explicit adaptation'
        if not (args.warmstart_new_action_encoding or args.warmstart_new_normalization):
            assert previous['stats_sha256'] == manifest['stats_sha256'], 'Cannot warm-start with different normalization statistics'
        else:
            assert previous['stats_sha256'] != manifest['stats_sha256']
        inherited_parameter_names.update(previous['trained_parameters'])
        del previous
    train_rows, val_rows = episodes_from_manifest(manifest)
    assert [x['source'] for x in train_rows] == [x['source'] for x in manifest['train']]
    train, val = Samples(train_rows, stats), Samples(val_rows, stats)
    paired_groups = {}
    if args.paired_initial_probability or args.paired_recovery_probability:
        assert args.batch == 1 and args.accum % 3 == 0
        for i, row in enumerate(train_rows):
            if row.get('offline_recovery'):
                continue
            paired_groups.setdefault(row['layout_fingerprint'], []).append(i)
        assert all(len(g)==3 and len({train_rows[i]['instruction'] for i in g})==3
                   for g in paired_groups.values())
    paired_groups = list(paired_groups.values())
    paired_recovery_groups={}
    for i,row in enumerate(train_rows):
        group=row.get('counterfactual_snapshot_group_id')
        if group and 'paired_recovery_frame' in row:
            paired_recovery_groups.setdefault(group,[]).append(i)
    paired_recovery_groups=[g for g in paired_recovery_groups.values()
                            if len(g)==3 and len({train_rows[i]['instruction'] for i in g})==3]
    pairing_audit=[]
    from itertools import combinations
    for group in paired_recovery_groups:
        rows=[train_rows[i] for i in group]
        frames={row['paired_recovery_frame'] for row in rows}
        assert len(frames)==1
        frame=next(iter(frames))
        prefixes=[row['actions'][np.arange(frame,frame+32).clip(max=len(row['actions'])-1)] for row in rows]
        separation=min(float(np.linalg.norm(a[:,:3]-b[:,:3],axis=1).mean())
                       for a,b in combinations(prefixes,2))
        pairing_audit.append(dict(indices=group,group=rows[0]['counterfactual_snapshot_group_id'],
            frame=frame,minimum_xyz_separation_m=separation,
            eligible=separation>=args.paired_recovery_min_xyz_separation))
    paired_recovery_groups=[row['indices'] for row in pairing_audit if row['eligible']]
    write(args.out/'paired_recovery_sampling_audit.json',dict(
        threshold_m=args.paired_recovery_min_xyz_separation,groups_before=len(pairing_audit),
        groups_after=len(paired_recovery_groups),ordinary_episode_pool_unchanged=True,records=pairing_audit))
    assert not args.paired_recovery_probability or paired_recovery_groups
    recovery_indices=[i for i,row in enumerate(train_rows) if row.get('offline_recovery')]
    regular_sku_indices={}
    recovery_sku_indices={}
    for i,row in enumerate(train_rows):
        (recovery_sku_indices if row.get('offline_recovery') else regular_sku_indices).setdefault(row.get('target_sku','legacy'),[]).append(i)
    if args.recovery_sample_probability:
        assert recovery_indices and regular_sku_indices
    low_source_frames = [np.flatnonzero((row['states'][:, 1] < 0.) &
                                       (row['states'][:, 2] < .88)) for row in train_rows]
    if args.low_source_sample_probability:
        assert any(len(indices) for indices in low_source_frames)
    phase_frames = training_phase_frames(train_rows) if args.phase_balanced_probability or args.grasp_transition_probability else []
    transition_frames=training_grasp_transition_frames(train_rows,phase_frames) if args.grasp_transition_probability else []
    assert not args.grasp_transition_probability or all(len(pool) for pool in transition_frames)
    extra_exports = set(manifest.get('extra_exports', []))
    extra_indices = [i for i, row in enumerate(train_rows) if row['export'] in extra_exports]
    extra_index_set = set(extra_indices)
    base_indices = [i for i, row in enumerate(train_rows) if row['export'] not in extra_exports]
    regular_indices, old_recovery_indices = [], []
    if args.regular_sample_probability is not None:
        regular_names = {row['source'] for row in load_episodes(False)[0]}
        regular_indices = [i for i in base_indices if train_rows[i]['source'] in regular_names]
        old_recovery_indices = [i for i in base_indices if train_rows[i]['source'] not in regular_names]
        assert len(regular_indices) == 600 and old_recovery_indices
    if args.extra_sample_probability:
        assert extra_indices and base_indices, 'Correction sampling requires both base and extra datasets'
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    # Objective assignment must not change which episode/frame is sampled.
    # Keep endpoint comparisons matched, including pairs and model-noise seeds.
    endpoint_rng = np.random.default_rng([args.seed, 710, 1])
    policy_reference = None
    if args.policy_reference_cache:
        from tcb710_sku_policy_reference import PolicyReference
        policy_reference = PolicyReference(args.policy_reference_cache, stats, manifest, digest(args.init))
        policy_reference_rng = np.random.default_rng([args.seed, 710, 2])
    model = load_model(args.init)
    if args.training_objective == 'upstream-joint':
        from tcb710_sku_joint_feasibility import video_sample
        # Execute the same original VAE encode without compiling CUDA graphs.
        model._vae_encode_compiled = model.vae.model.encode
    signature = architecture(model)
    selected = select_parameters(model, args.action_blocks, args.video_kv_blocks, args.video_qo_blocks,
                                 args.video_patch, args.video_ffn_blocks, args.text_embeddings, args.video_text_blocks,
                                 args.action_text_blocks,args.action_self_blocks,args.action_text_embedding,
                                 args.freeze_action_expert,args.freeze_proprio_encoder)
    assert selected, 'The declared scope selects no trainable parameters'
    saved_names = inherited_parameter_names | {name for name, _ in selected}
    saved_parameters = [(name, value) for name, value in model.named_parameters() if name in saved_names]
    assert len(saved_parameters) == len(saved_names)
    parameters = [p for _, p in selected]
    assert not args.cpu_optimizer_prefix or args.optimizer_device == 'cuda'
    assert all(any(name.startswith(prefix) for name, _ in selected)
               for prefix in args.cpu_optimizer_prefix), args.cpu_optimizer_prefix
    master_devices = ['cpu' if any(name.startswith(prefix) for prefix in args.cpu_optimizer_prefix)
                      else args.optimizer_device for name, _ in selected]
    master = [torch.nn.Parameter(p.detach().to(device=device,dtype=torch.float32).clone())
              for p, device in zip(parameters, master_devices)]
    optimizer = torch.optim.AdamW(master, lr=args.lr, weight_decay=.01, betas=(.9, .95), foreach=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(train_episodes=len(train_rows), val_episodes=len(val_rows),
                  train_actions=sum(len(x['actions']) for x in train_rows),
                  effective_batch_size=args.batch * args.accum,
                  learning_rate_schedule='lr * (0.1 + 0.45 * (1 + cos(pi * (step - 1) / steps)))',
                  low_source_eligible_frames=sum(len(indices) for indices in low_source_frames),
                  sampling_pool_episodes=dict(regular=len(regular_indices),
                                             old_recovery=len(old_recovery_indices),
                                             extra=len(extra_indices)),
                  paired_counterfactual_recovery_groups=len(paired_recovery_groups),
                  grasp_transition_frames=sum(len(pool) for pool in transition_frames),
                  phase_sampling_frames={phase:sum(len(pool.get(phase, [])) for pool in phase_frames)
                                         for phase in ('approach','grasp','carry','place')} if phase_frames else None,
                  trainable_parameters=sum(p.numel() for p in parameters),
                  trainable_names=[name for name, _ in selected],
                  saved_parameter_names=[name for name, _ in saved_parameters],
                  model_source_sha256=digest(ROOT / 'src/fastwam/models/wan22/fastwam.py'),
                  base_checkpoint=str(BASE), added_parameters=0,
                  normalization_stats_sha256=manifest['stats_sha256'],
                  data_manifest_sha256=digest(args.prepared / 'data_manifest.json'),
                  policy_inputs=['current_dual_RGB', 'current_measured_state8', 'task_text'],
                  instruction_counts=dict(__import__('collections').Counter(row.get('instruction', '') for row in train_rows)),
                  objective=('upstream_action_flow_matching_plus_explicit_pure_noise_endpoint_with_unit_weight_including_ordinary_trajectory_states'
                             if args.unpaired_conditional_endpoint_probability else
                             'upstream_action_flow_matching_plus_explicit_paired_pure_noise_endpoint_with_unit_weight'
                             if args.paired_conditional_endpoint else
                             'upstream_action_flow_matching_weighted_by_scheduler_and_padding_mask'),
                  ordinary_endpoint_assignment='independent_numpy_rng_seed_sequence_seed_710_1_one_draw_per_update',
                  policy_action_encoding=stats.get('policy_action_encoding', manifest['action_space']),
                  optimizer_memory=f'FP32_master_AdamW_foreach_false_on_{args.optimizer_device}; release_BF16_gradients_before_optimizer',
                  video_backbone_proprio_gradient='detached; current proprio token trains through action context',
                  pipeline_code_hashes={str(p.relative_to(ROOT)): digest(p)
                      for p in sorted((ROOT / 'scripts').glob('tcb710_native_*.py'))})
    for freeze_flag in ('freeze_action_expert', 'freeze_proprio_encoder'):
        if not config[freeze_flag]:
            config.pop(freeze_flag)
    if args.policy_reference_max_grad_norm is None:
        config.pop('policy_reference_max_grad_norm')
    else:
        config['policy_reference_gradient_clipping'] = 'Separate weighted reference gradient norm cap in FP32 before expert accumulation; existing final global norm1 clip unchanged'
    if policy_reference is None:
        config.pop('policy_reference_cache')
        config.pop('policy_reference_weight')
    else:
        config['objective'] += '; explicit_frozen_policy_final_action_reference_penalty'
        config['policy_reference_cache_sha256'] = digest(args.policy_reference_cache)
        config['policy_reference_helper_sha256'] = digest(ROOT / 'scripts/tcb710_sku_policy_reference.py')
        config['policy_reference_observations'] = len(policy_reference.rows)
        config['expert_flow_observations_per_update'] = args.batch * args.accum
        config['policy_reference_observations_per_update'] = 1
        config['policy_reference_definition'] = 'one_SKU_balanced_train_state_per_update; recorded_Gaussian; first16_only; original20step_solver_checkpointed; target_generated_on_exact_cached_inputs'
        config['policy_reference_sampling'] = 'independent_numpy_rng_seed_sequence_seed_710_2'
    if args.cpu_optimizer_prefix:
        config['optimizer_cpu_parameter_names'] = [name for (name, _), device in zip(selected, master_devices)
                                                   if device == 'cpu']
        config['optimizer_memory'] = ('FP32_master_AdamW_foreach_false_on_cuda_with_declared_CPU_prefixes; '
                                      'same_global_clip_and_hyperparameters; release_BF16_gradients_before_optimizer')
    else:
        config.pop('cpu_optimizer_prefix')
    if args.gripper_loss_weight!=1.:
        config['objective']+='; explicit_gripper_channel_weighted_mean'
    if args.xyz_loss_weights is not None:
        config['objective']+='; explicit_normalized_xyz_channel_weighted_mean'
    if reference_cache is not None:
        config['objective'] += '; explicit_fixed_initialization_flow_preservation_penalty'
        config['reference_flow_cache_sha256'] = digest(args.reference_flow_cache)
        config['reference_flow_metadata'] = reference_cache['metadata']
        config['reference_flow_helper_sha256'] = digest(ROOT / 'scripts/tcb710_sku_flow_reference.py')
    if args.training_objective == 'upstream-joint':
        config.update(objective='original_model_training_loss_video_plus_action_with_original_schedulers_and_padding',
                      video_backbone_proprio_gradient='original joint path; gradient through video context enabled',
                      training_video_offsets=[0, 4, 8, 12, 16, 20, 24, 28, 32],
                      future_video_and_expert_action='training labels only; original first_frame_causal attention masks',
                      vae_execution='original eager encode; no CUDA graph compilation',
                      joint_data_source_sha256=digest(ROOT / 'scripts/tcb710_sku_joint_feasibility.py'))
    if args.freeze_proprio_encoder:
        config['video_backbone_proprio_gradient'] = (
            'original proprio encoder frozen; gradients may train selected original visual layers')
    if args.training_objective == 'denoised-action':
        config.update(objective='explicit_supervision_of_final_actions_through_original_inference_solver',
            solver_accumulator='FP32_as_deployed', solver_Gaussian='CPU_FP32_generator_with_declared_microbatch_seed',
            solver_gradient_checkpointing='non_reentrant_each_original_denoise_call',
            solver_target_precision='existing_FP32_normalized_expert_actions',
            solver_label_input=False, solver_compute_matched_to_cached_flow=False,
            solver_helper_sha256=digest(ROOT / 'scripts/tcb710_sku_denoised_action.py'))
        if policy_reference is not None:
            config['objective'] += '; explicit_frozen_policy_final_action_reference_penalty'
            config.pop('expert_flow_observations_per_update')
            config['expert_final_action_observations_per_update'] = args.batch * args.accum
    else:
        config.pop('denoised_action_steps')
    write(args.out / 'run_config.json', config)
    print('[NATIVE CONFIG]', config['trainable_parameters'], 'trainable; added modules=0', flush=True)
    started = time.monotonic()
    # Stratify validation by instruction, including all three target identities.
    validation_groups = {}
    for ep, row in enumerate(val_rows):
        validation_groups.setdefault(row.get('instruction', ''), []).append(ep)
    validation_indices = [ep for group in validation_groups.values() for ep in group[::5]]
    val_cases = [(ep, int(frame)) for ep in validation_indices
                 for frame in np.linspace(0, len(val_rows[ep]['actions'])-1, 4, dtype=int)]

    def evaluate():
        values = []
        with torch.no_grad():
            for ep, frame in val_cases[:2] if args.smoke else val_cases:
                torch.manual_seed(args.seed + 100000 + ep * 1000 + frame)
                values.append(float(loss(model, val.get(ep, frame))))
        return float(np.mean(values))

    def save(step, validation):
        payload = dict(format='fastwam_tcb710_native_v1', step=step,
                       architecture=signature, model_source_sha256=config['model_source_sha256'],
                       trained_parameters={name: value.detach().cpu().clone() for name, value in saved_parameters},
                       base_checkpoint=str(BASE), prepared=str(args.prepared.resolve()),
                       stats_sha256=manifest['stats_sha256'], validation_loss=validation,
                       training_config=config)
        target = args.out / f'step_{step:06d}.pt'
        temporary = target.with_suffix('.tmp')
        torch.save(payload, temporary)
        temporary.rename(target)
        return target

    initial = evaluate()
    write(args.out / 'initial_validation.json', dict(loss=initial, cases=len(val_cases)))
    print('[NATIVE] initial validation', initial, flush=True)
    log = (args.out / 'train_steps.jsonl').open('w')
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for m in master:
            m.grad = None
        optimizer.param_groups[0]['lr'] = args.lr * (.1 + .9 * .5 * (1 + math.cos(math.pi * (step-1) / args.steps)))
        loss_total = 0.
        reference_parts = {}
        joint_parts = {}
        solver_parts = {}
        policy_reference_info = None
        paired_indices = []
        paired_recovery_update=False
        paired_pool=[]
        if paired_groups or paired_recovery_groups:
            draw=rng.random()
            if draw<args.paired_recovery_probability:
                paired_pool=paired_recovery_groups
                paired_recovery_update=True
            elif draw<args.paired_recovery_probability+args.paired_initial_probability:
                paired_pool=paired_groups
        if paired_pool:
            for _ in range(args.accum // 3):
                paired_indices.extend(rng.permutation(paired_pool[int(rng.integers(len(paired_pool)))]).tolist())
        objective_draw = endpoint_rng.random()
        ordinary_endpoint_update = bool(not paired_indices
            and args.unpaired_conditional_endpoint_probability
            and objective_draw < args.unpaired_conditional_endpoint_probability)
        conditional_endpoint_update = bool(ordinary_endpoint_update
            or (paired_indices and args.paired_conditional_endpoint))
        sampled_frames=[]
        for micro in range(args.accum):
            draws = []
            for _ in range(args.batch):
                if paired_indices:
                    ep = paired_indices[micro]
                elif args.recovery_sample_probability:
                    pools=recovery_sku_indices if rng.random()<args.recovery_sample_probability else regular_sku_indices
                    sku=rng.choice(list(pools))
                    ep=int(rng.choice(pools[sku]))
                elif args.regular_sample_probability is not None:
                    draw = rng.random()
                    if draw < args.regular_sample_probability:
                        pool = regular_indices
                    elif draw < args.regular_sample_probability + args.extra_sample_probability:
                        pool = extra_indices
                    else:
                        pool = old_recovery_indices
                    ep = int(rng.choice(pool))
                elif args.extra_sample_probability:
                    pool = extra_indices if rng.random() < args.extra_sample_probability else base_indices
                    ep = int(rng.choice(pool))
                else:
                    ep = int(rng.integers(len(train_rows)))
                end = len(train_rows[ep]['actions'])
                initial_probability = args.extra_initial_frame_probability if ep in extra_index_set else args.initial_frame_probability
                if train_rows[ep].get('offline_recovery'):
                    initial_probability=args.recovery_initial_frame_probability
                if paired_recovery_update:
                    frame=train_rows[ep]['paired_recovery_frame']
                elif paired_indices:
                    frame = 0
                elif args.initial_before_phase and rng.random() < initial_probability:
                    frame = 0
                elif args.grasp_transition_probability and rng.random()<args.grasp_transition_probability:
                    frame=int(rng.choice(transition_frames[ep]))
                elif args.phase_balanced_probability and rng.random() < args.phase_balanced_probability:
                    pool=phase_frames[ep]
                    phase=rng.choice(list(pool))
                    frame=int(rng.choice(pool[phase]))
                elif not args.initial_before_phase and rng.random() < initial_probability:
                    frame = 0
                elif (args.low_source_sample_probability and len(low_source_frames[ep])
                      and rng.random() < args.low_source_sample_probability):
                    frame = int(rng.choice(low_source_frames[ep]))
                else:
                    frame = int(rng.integers(end))
                draws.append(video_sample(train, train_rows, ep, frame, manifest.get('image_preprocessing'))
                             if args.training_objective == 'upstream-joint' else train.get(ep, frame))
                sampled_frames.append(dict(episode=ep,frame=frame))
            model.zero_grad(set_to_none=True)
            torch.manual_seed(args.seed + step * args.accum + (micro // 3 * 3 if paired_indices else micro))
            if args.training_objective == 'upstream-joint':
                value, parts = model.training_loss(merge(draws))
                for key, part in parts.items():
                    joint_parts[key] = joint_parts.get(key, 0.) + part / args.accum
            elif args.training_objective == 'denoised-action':
                from tcb710_sku_denoised_action import denoised_action_loss
                parts = {}
                solver_seed = args.seed + step * args.accum + (micro // 3 * 3 if paired_indices else micro)
                value = denoised_action_loss(model, merge(draws), solver_seed,
                    args.denoised_action_steps,
                    bool(args.video_kv_blocks or args.video_qo_blocks or args.video_patch
                         or args.video_ffn_blocks or args.text_embeddings or args.video_text_blocks),
                    args.first_action_weight, args.weighted_action_steps, diagnostics=parts)
                key = 'final_normalized_action_mse'
                solver_parts[key] = solver_parts.get(key, 0.) + parts[key] / args.accum
            else:
                reference_entry = None
                flow_parts = None
                if reference_cache is not None:
                    reference_entry = reference_cache['entries'][(step-1)*args.accum+micro]
                    assert reference_entry['step'] == step and reference_entry['micro'] == micro
                    assert reference_entry['sample'] == sampled_frames[-1]
                    assert reference_entry['seed'] == args.seed + step * args.accum + (micro // 3 * 3 if paired_indices else micro)
                    assert reference_entry['sampling_kind'] == ('paired_recovery' if paired_recovery_update else 'paired_initial' if paired_indices else 'ordinary')
                    flow_parts = {}
                value = loss(model, merge(draws), bool(args.video_kv_blocks or args.video_qo_blocks or args.video_patch
                                                  or args.video_ffn_blocks or args.text_embeddings or args.video_text_blocks),
                         args.first_action_weight, args.weighted_action_steps,
                         args.paired_noise_fraction_range if paired_indices else None,
                         conditional_endpoint_update,args.gripper_loss_weight,args.xyz_loss_weights,
                         reference_entry,args.reference_flow_weight,flow_parts)
                if flow_parts is not None:
                    for key, part in flow_parts.items():
                        reference_parts[key] = reference_parts.get(key, 0.) + part / args.accum
            assert torch.isfinite(value) and value.requires_grad
            value.backward()
            for parameter, m in zip(parameters, master):
                assert parameter.grad is not None
                gradient = parameter.grad.detach().to(device=m.device,dtype=torch.float32)
                parameter.grad = None
                gradient.mul_(1. / args.accum)
                if m.grad is None:
                    m.grad = gradient
                else:
                    m.grad.add_(gradient)
                del gradient
            loss_total += float(value.detach()) / args.accum
        if policy_reference is not None:
            from tcb710_sku_denoised_action import denoised_action_loss
            reference_index = policy_reference.sample_index(policy_reference_rng)
            reference_sample, reference_seed = policy_reference.get(reference_index)
            model.zero_grad(set_to_none=True)
            reference_value = denoised_action_loss(model, reference_sample, reference_seed, 20,
                bool(args.video_kv_blocks or args.video_qo_blocks or args.video_patch
                     or args.video_ffn_blocks or args.text_embeddings or args.video_text_blocks), 1., 16)
            assert torch.isfinite(reference_value) and reference_value.requires_grad
            weighted_reference = reference_value * args.policy_reference_weight
            weighted_reference.backward()
            reference_gradient_info = {}
            if args.policy_reference_max_grad_norm is None:
                for parameter, m in zip(parameters, master):
                    assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
                    gradient = parameter.grad.detach().to(device=m.device, dtype=torch.float32)
                    parameter.grad = None
                    if m.grad is None:
                        m.grad = gradient
                    else:
                        m.grad.add_(gradient)
                    del gradient
            else:
                from tcb710_sku_policy_reference import accumulate_capped_reference_gradients
                reference_gradient_info = accumulate_capped_reference_gradients(
                    parameters, master, args.policy_reference_max_grad_norm)
            row = policy_reference.rows[reference_index]
            policy_reference_info = dict(index=reference_index, noise_seed=reference_seed,
                target_sku=row['target_sku'], frame=row['frame'],
                final_prefix16_mse=float(reference_value.detach()),
                weight=args.policy_reference_weight,
                weighted_mse=float(weighted_reference.detach()),
                **({'expert_final_action_loss': loss_total} if args.training_objective == 'denoised-action'
                   else {'expert_flow_loss': loss_total}),
                **reference_gradient_info)
            loss_total += float(weighted_reference.detach())
            del reference_value, weighted_reference, reference_sample
        # All accumulated gradients now belong to the FP32 masters. The BF16
        # copies are no longer needed for Adam and can otherwise waste >1 GiB.
        model.zero_grad(set_to_none=True)
        video_cross_gradient=None
        if args.video_text_blocks and step<=4:
            video_cross_gradient={name:float(m.grad.norm()) for (name,_),m in zip(selected,master)
                                  if name.startswith('video_expert.blocks.') and '.cross_attn.' in name}
            assert video_cross_gradient and all(math.isfinite(v) for v in video_cross_gradient.values())
            assert any(v>0 for v in video_cross_gradient.values())
        norm = torch.nn.utils.clip_grad_norm_(master, 1.)
        assert torch.isfinite(norm)
        optimizer.step()
        with torch.no_grad():
            for m, parameter in zip(master, parameters):
                parameter.copy_(m)
        record = dict(step=step, loss=loss_total, grad_norm=float(norm),
                      learning_rate=optimizer.param_groups[0]['lr'],
                      original_video_cross_attention_gradient_norms=video_cross_gradient,
                      sampling_kind='paired_recovery' if paired_recovery_update else 'paired_initial' if paired_indices else 'ordinary',
                      sampled_frames=sampled_frames,
                      gripper_loss_weight=args.gripper_loss_weight,
                      update_objective=('original_joint_video_action_flow_matching' if args.training_objective == 'upstream-joint'
                          else 'ordinary_pure_noise_endpoint_unit_weight' if ordinary_endpoint_update
                          else 'paired_recovery_pure_noise_endpoint_unit_weight' if conditional_endpoint_update and paired_recovery_update
                          else 'paired_initial_pure_noise_endpoint_unit_weight' if conditional_endpoint_update
                          else 'scheduler_weighted_flow_matching'),
                      observations_seen=step*args.batch*args.accum,
                      elapsed_s=round(time.monotonic()-started, 2),
                      peak_gpu_GiB=torch.cuda.max_memory_allocated()/1024**3)
        if joint_parts:
            assert all(math.isfinite(part) for part in joint_parts.values())
            record['joint_loss_parts'] = joint_parts
        if solver_parts:
            assert all(math.isfinite(part) for part in solver_parts.values())
            record['solver_loss_parts'] = solver_parts
            record['denoised_action_steps'] = args.denoised_action_steps
            record['update_objective'] = 'explicit_final_action_supervision_through_original_inference_solver'
        if policy_reference_info is not None:
            record['policy_reference'] = policy_reference_info
            record['policy_reference_observations_seen'] = step
            record['all_training_observations_seen'] = step * (args.batch * args.accum + 1)
            record['update_objective'] = ('explicit_final_action_supervision_plus_frozen_policy_final_action_reference'
                if args.training_objective == 'denoised-action' else
                'scheduler_weighted_expert_flow_plus_explicit_frozen_policy_final_action_reference')
        if reference_parts:
            assert all(math.isfinite(part) for part in reference_parts.values())
            record['flow_loss_parts'] = reference_parts
            record['reference_flow_weight'] = args.reference_flow_weight
            record['update_objective'] = 'scheduler_weighted_flow_matching_plus_fixed_reference_preservation'
        if args.xyz_loss_weights is not None:
            record['xyz_loss_weights'] = args.xyz_loss_weights
        log.write(__import__('json').dumps(record)+'\n')
        if step == 1 or step % 25 == 0:
            log.flush()
            print('[NATIVE]', record, flush=True)
            write(args.out / 'progress.json', record)
        if step % args.eval_every == 0 or step == args.steps:
            for m in master:
                m.grad = None
            torch.cuda.empty_cache()
            validation = evaluate()
            checkpoint = save(step, validation)
            print('[NATIVE] validation', step, validation, 'checkpoint', checkpoint, flush=True)
            if args.online_every and step % args.online_every == 0:
                if args.sku_development_plan:
                    from tcb710_sku_online import benchmark_skus
                    development_plan = read(args.sku_development_plan)
                    planned_trials = len(development_plan['requests'])
                    result = benchmark_skus(model, stats, args.out / f'online_{step:06d}',
                                            development_plan, False, args.online_denoise_steps,
                                            args.online_chunk_steps, prune_frame_cache=True)
                else:
                    from tcb710_native_online import benchmark
                    positions = [(.17,-.27),(.18,-.28),(.16,-.26)]
                    if args.online_positions == 'grid9':
                        positions += [(.151,-.289),(.151,-.251),(.189,-.289),
                                      (.189,-.251),(.18,-.26),(.16,-.28)]
                    planned_trials = len(positions)
                    result = benchmark(model, stats, args.out / f'online_{step:06d}',
                                       positions=positions,
                                       seed=args.online_seed, denoise_steps=args.online_denoise_steps,
                                       chunk_steps=args.online_chunk_steps,
                                       stop_on_failure=True, fp32_flow=args.online_fp32_flow)
                write(args.out / f'online_{step:06d}_summary.json', result)
                print('[NATIVE ONLINE]', step, result['successes'], '/', result['trials'], flush=True)
                if args.stop_on_development_pass and result['trials'] == result['successes'] == planned_trials:
                    print('[NATIVE] Development passed; stop for independent formal acceptance', flush=True)
                    break
    log.close()
    assert architecture(model) == signature
    write(args.out / 'summary.json', dict(completed=True, steps=step, planned_steps=args.steps,
          initial_validation_loss=initial, final_validation_loss=validation,
          checkpoint=str(checkpoint), elapsed_s=time.monotonic()-started,
          added_parameters=0, model_source_sha256=config['model_source_sha256']))
    status_path = ROOT / 'runs/native_training_status.json'
    if status_path.exists():
        status = read(status_path)
        if status.get('pid') == __import__('os').getpid():
            status.update(status='training_finished_pending_closed_loop_acceptance',
                          checkpoint=str(checkpoint), validation_loss=validation)
            write(status_path, status)


if __name__ == '__main__':
    main()
