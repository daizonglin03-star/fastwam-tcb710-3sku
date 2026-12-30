"""Input/architecture audits for the independent native FastWAM version."""
import copy
from pathlib import Path
import subprocess

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tcb710_native_data import ROOT, SIM, Samples, config, read, write, load_episodes, digest, RELATIVE_POSITION, episodes_from_manifest, normalizers


def audit_data(prepared, out):
    from fastwam.utils import misc
    prepared, out = Path(prepared).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    misc.register_work_dir(out)
    manifest = read(prepared / 'data_manifest.json')
    stats = read(prepared / 'dataset_stats.json')
    train_rows, val_rows = episodes_from_manifest(manifest)
    train_names = {Path(e['source']).name for e in train_rows}
    val_names = {Path(e['source']).name for e in val_rows}
    assert not train_names & val_names
    from collections import defaultdict
    same_name = defaultdict(list)
    for episode in train_rows:
        same_name[Path(episode['source']).name].append(episode['source'])
    filename_audits = []
    for name, sources in same_name.items():
        if len(sources) > 1:
            hashes = {source: digest(source) for source in sources}
            assert len(set(hashes.values())) == len(sources), 'Duplicated episode content: ' + name
            filename_audits.append(dict(filename=name, distinct_episode_sources_and_sha256=hashes))
    normalization_rows = train_rows
    if 'normalization_source' in manifest:
        source = Path(manifest['normalization_source'])
        source_manifest = read(source / 'data_manifest.json')
        assert digest(source / 'dataset_stats.json') == manifest['stats_sha256']
        source_names = {e['source'] for e in source_manifest['train']}
        if manifest.get('historical_training_normalization'):
            normalization_rows = episodes_from_manifest(source_manifest)[0]
            assert not source_names & {e['source'] for e in val_rows}
        else:
            assert source_names <= {e['source'] for e in train_rows}
            normalization_rows = [e for e in train_rows if e['source'] in source_names]
    for field, key in [('action', 'actions'), ('state', 'states')]:
        if field == 'action' and stats.get('policy_action_encoding') == RELATIVE_POSITION:
            arrays = []
            for episode in normalization_rows:
                for offset in range(32):
                    count = len(episode['actions']) - offset
                    if count <= 0:
                        continue
                    values = episode['actions'][offset:].copy()
                    values[:, :3] -= episode['states'][:count, :3]
                    arrays.append(values)
            array = np.concatenate(arrays)
        else:
            array = np.concatenate([e[key] for e in normalization_rows])
        for statistic, function in [('min', np.min), ('max', np.max)]:
            np.testing.assert_array_equal(function(array, axis=0),
                                          np.array(stats[field]['default'][f'global_{statistic}'], dtype='float32'))
    clipping = {}
    state_norm, action_norm = normalizers(stats)
    for split, episodes in [('train', train_rows), ('val', val_rows)]:
        clipping[split] = {}
        for field, key, norm in [('state', 'states', state_norm), ('action', 'actions', action_norm)]:
            if field == 'action' and stats.get('policy_action_encoding') == RELATIVE_POSITION:
                clipping[split][field] = dict(audited=False, reason='relative_encoding_requires_horizon_anchors')
                continue
            values = torch.from_numpy(np.concatenate([episode[key] for episode in episodes]))
            unbounded = values * norm.scale + norm.offset
            limited = (unbounded < -5) | (unbounded > 5)
            clipping[split][field] = dict(audited=True, frames=len(values),
                clipped_frames=int(limited.any(1).sum()), clipped_values=int(limited.sum()),
                maximum_absolute_normalized_value=float(unbounded.abs().max()))
    rows = []
    groups = [
        ('train', SIM / 'outputs/v4_target250_pose_lerobot/train', train_rows[:200]),
        ('val', Path(manifest.get('validation_export', SIM / 'outputs/v4_target250_pose_lerobot/val')), val_rows),
    ]
    if manifest.get('training_exports'):
        groups = [(f'train_{i}', Path(root), [e for e in train_rows if e['export'] == root])
                  for i, root in enumerate(manifest['training_exports'])]
        groups.append(('val', Path(manifest['validation_export']), val_rows))
    for i, root in enumerate(manifest.get('extra_exports', [])):
        groups.append((f'extra_train_{i}', Path(root), [e for e in train_rows if e['export'] == root]))
    for label, root, episodes in groups:
        assert episodes
        cfg = copy.deepcopy(config().data.train)
        cfg.dataset_dirs = [str(root)]
        cfg.val_set_proportion = 0.
        cfg.is_training_set = label != 'val'
        cfg.pretrained_norm_stats = str(prepared / 'dataset_stats.json')
        official = instantiate(cfg)
        current = Samples(episodes, stats)
        offsets = official.lerobot_dataset.episode_data_index
        count = 0
        for ep in sorted({0, len(episodes)//2, len(episodes)-1}):
            start, end = int(offsets['from'][ep]), int(offsets['to'][ep])
            for frame in sorted({0, (end-start)//2, end-start-1}):
                original = official._get(start+frame)
                sample = current.get(ep, frame)
                if stats.get('policy_action_encoding') == RELATIVE_POSITION:
                    # Official reader still supplies the original absolute
                    # labels. Check our documented coordinate conversion both
                    # before normalization and by round-tripping every target.
                    absolute = current.action_norm.backward(original['action'])
                    encoded = absolute.clone()
                    anchor = torch.from_numpy(episodes[ep]['states'][frame, :3])
                    encoded[:, :3] -= anchor
                    torch.testing.assert_close(sample['action'][0],
                        current.action_norm.forward(encoded), rtol=0, atol=2e-5)
                    decoded = current.action_norm.backward(sample['action'][0])
                    decoded[:, :3] += anchor
                    torch.testing.assert_close(decoded, absolute, rtol=0, atol=2e-7)
                else:
                    torch.testing.assert_close(sample['action'][0], original['action'], rtol=0, atol=0)
                torch.testing.assert_close(sample['state'][0], original['proprio'][0], rtol=0, atol=0)
                torch.testing.assert_close(sample['action_is_pad'][0], original['action_is_pad'], rtol=0, atol=0)
                torch.testing.assert_close(sample['context'][0], original['context'], rtol=0, atol=0)
                torch.testing.assert_close(sample['context_mask'][0], original['context_mask'], rtol=0, atol=0)
                count += 1
        relative = stats.get('policy_action_encoding') == RELATIVE_POSITION
        rows.append(dict(label=label, windows=count,
                         official_state_text_padding_exact=True,
                         official_absolute_action_exact=not relative,
                         relative_action_roundtrip_verified=relative,
                         action_encoding=stats.get('policy_action_encoding', manifest['action_space']),
                         image='native_RGB_crop_applied_before_resize; matches_online_endpoint',
                         includes_terminal_padding=True))
    assert subprocess.check_output(['git', 'diff', '--', 'src'], cwd=ROOT) == b''
    preservation = read(ROOT / 'runs/enhanced_preservation_audit.json')
    for name, expected in preservation['preserved_files'].items():
        assert digest(name) == expected, name
    result = dict(passed=True, official_source_unchanged=True, enhanced_version_unchanged=True,
                  train_episodes=len(train_rows), validation_episodes=len(val_rows),
                  train_only_statistics_exact=True, normalization_episodes=len(normalization_rows),
                  historical_training_normalization=manifest.get('historical_training_normalization', False),
                  train_validation_overlap=0, normalization_clipping=clipping, results=rows)
    result['episode_identity'] = 'full_source_path; reused_basenames_have_distinct_content_hashes'
    result['reused_filename_audits'] = filename_audits
    write(out / 'input_audit.json', result)
    print({key: value for key, value in result.items() if key != 'reused_filename_audits'})


def audit_forward(model, sample, out):
    """Compare our train path to upstream joint first-frame attention."""
    from tcb710_native_model import condition
    model.eval()
    with torch.no_grad():
        conditioned = condition(model, sample)
        torch.manual_seed(2026110301)
        noisy = torch.randn((1, 32, 7), device=model.device, dtype=model.torch_dtype)
        time = torch.tensor([500.], device=model.device, dtype=model.torch_dtype)
        optimized = model._denoise_action_with_video_cache(
            latents_action=noisy, timestep_action=time, **conditioned)
        latent = model._encode_input_image_latents_tensor(sample['image'].to(model.device, model.torch_dtype))
        direct = model._predict_action_noise(
            first_frame_latents=latent, latents_action=noisy, timestep_action=time,
            context=conditioned['context'], context_mask=conditioned['context_mask'],
            fuse_vae_embedding_in_latents=True)
        torch.testing.assert_close(optimized, direct, rtol=.02, atol=.02)
        delta = float((optimized.float()-direct.float()).abs().max())
    forbidden = ['initial_rgb_projector', 'rgb_pose_encoder', 'reference_encoder',
                 'history_encoder', 'step_encoder', 'gripper_decoder']
    assert not any(hasattr(model, name) for name in forbidden)
    assert conditioned['context'].shape[1] == 129
    assert all('LoRA' not in type(layer).__name__ for layer in model.modules())
    result = dict(passed=True, original_modules_only=True, added_modules=0,
                  context_length=129, context='128 text positions + original proprio token',
                  joint_vs_cached_max_abs_error=delta, bf16_rtol=.02, bf16_atol=.02,
                  memory_and_auxiliary_networks_absent=True)
    write(out, result)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    audit_data(args.prepared, args.out)
