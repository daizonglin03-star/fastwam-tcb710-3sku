"""Self-created TCB710 data for the unmodified upstream FastWAM architecture."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SIM = ROOT.parent / 'mujoco_auto_arm_tcb710_v1_6_1 _codex_v4_codex'
BASE = ROOT / 'checkpoints/fastwam_release/libero_uncond_2cam224.pt'
ACTION_SPACE = 'world_eef_target_downward_rotvec_v1'
STATE_SPACE = 'measured_eef_downward_rotvec_gripper_pos_vel_v1'
RELATIVE_POSITION = 'world_xyz_offset_from_current_chunk_anchor_rotvec_absolute_v1'
INSTRUCTION = 'Pick up the wtnmc_box carton and place it in the target bin.'
PROMPT = "A video recorded from a robot's point of view executing the following instruction: " + INSTRUCTION
CROP = [120, 120, 360, 360]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def config():
    from omegaconf import OmegaConf
    data = OmegaConf.load(ROOT / 'configs/data/libero_2cam_lerobot_v30.yaml')
    data.train.processor.delta_action_dim_mask = {'default': [False] * 7}
    data.train.text_embedding_cache_dir = str(ROOT / 'data/text_embeds_cache/tcb710')
    data.train.skip_padding_as_possible = False
    cfg = OmegaConf.create({'data': data, 'model': OmegaConf.load(ROOT / 'configs/model/fastwam.yaml')})
    cfg.model.skip_dit_load_from_pretrain = True
    return cfg


def cache_path(instruction=INSTRUCTION):
    prompt = "A video recorded from a robot's point of view executing the following instruction: " + instruction
    key = hashlib.sha256(prompt.encode()).hexdigest()
    return ROOT / 'data/text_embeds_cache/tcb710' / f'{key}.t5_len128.wan22ti2v5b.pt'


def text_context(instruction=INSTRUCTION):
    """Match RobotVideoDataset's Wan padding semantics exactly."""
    import torch
    payload = torch.load(cache_path(instruction), map_location='cpu', weights_only=True)
    context, mask = payload['context'].clone(), payload['mask'].bool()
    context[~mask] = 0.
    return dict(context=context, mask=torch.ones_like(mask))


def image_preprocessing_contract(manifest):
    spec = manifest.get('image_preprocessing', {})
    return dict(external_crop_xyxy=spec.get('external_crop_xyxy', CROP),
                wrist_crop_xyxy=spec.get('wrist_crop_xyxy'),
                size=spec.get('size', 224), source_size=spec.get('source_size', [480, 640]))


def preprocess_camera_rgb(image, camera, image_preprocessing=None):
    """Apply a declared, fixed camera crop before resizing, shared by data and RPC."""
    import cv2
    import numpy as np
    assert camera in ('external', 'wrist')
    assert image.shape == (480, 640, 3) and image.dtype == np.uint8
    spec = image_preprocessing or {}
    assert spec.get('size', 224) == 224
    crop = spec.get(f'{camera}_crop_xyxy', CROP if camera == 'external' else None)
    if crop is not None:
        assert len(crop) == 4 and all(isinstance(v, int) for v in crop)
        x0, y0, x1, y1 = crop
        assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480
        image = image[y0:y1, x0:x1]
    return cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)


def image_from_raw(source, frame, image_preprocessing=None):
    import h5py
    import numpy as np
    import torch
    images = []
    with h5py.File(source, 'r') as h:
        assert 0 <= frame < int(h.attrs['action_count'])
        for camera in ['external', 'wrist']:
            image = h[f'cameraColor/{camera}'][frame]
            images.append(preprocess_camera_rgb(image, camera, image_preprocessing))
    return torch.from_numpy(np.concatenate(images, axis=1).copy()).permute(2, 0, 1).float() / 127.5 - 1.


def image_from_observation(paths):
    import cv2
    import numpy as np
    import torch
    images = []
    for camera in ['external', 'wrist']:
        image = cv2.imread(paths[camera])
        if image is None or image.shape != (224, 224, 3):
            raise ValueError('Invalid current camera image')
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return torch.from_numpy(np.concatenate(images, axis=1).copy()).permute(2, 0, 1).float() / 127.5 - 1.


def read_export(root):
    """Read one official LeRobot export with declared native HDF5 provenance."""
    import numpy as np
    import pyarrow.parquet as pq
    root = Path(root).resolve()
    report = read(root / 'fastwam_export_report.json')
    assert report['action_space'] == ACTION_SPACE and report['state_space'] == STATE_SPACE
    frames = __import__('pandas').concat([
        pq.read_table(p, columns=['index', 'episode_index', 'action', 'observation.state']).to_pandas()
        for p in sorted((root / 'data').rglob('*.parquet'))]).sort_values('index')
    assert np.array_equal(frames['index'], np.arange(len(frames)))
    episodes = []
    for i, rows in frames.groupby('episode_index', sort=True):
        entry = report['episodes'][int(i)]
        source = Path(entry['source'])
        actions = np.stack(rows['action'].to_numpy()).astype('float32')
        states = np.stack(rows['observation.state'].to_numpy()).astype('float32')
        assert source.is_file() and len(actions) == len(states) > 0
        assert actions.shape[1] == 7 and states.shape[1] == 8
        assert np.isfinite(actions).all() and np.isfinite(states).all()
        episodes.append(dict(source=str(source), actions=actions, states=states, export=str(root),
                             instruction=entry.get('instruction', INSTRUCTION)))
    assert len(episodes) == len(report['episodes'])
    return episodes


def load_episodes(include_recovery=False, extra_exports=(), training_exports=None, validation_export=None):
    """Keep official parquet labels; replace only image decoding/preprocessing."""
    legacy = training_exports is None
    if not legacy:
        assert training_exports and not include_recovery and not extra_exports
    grid = SIM / 'outputs/v4_extra_grid_recovery550_lerobot'
    roots = ([SIM / 'outputs/v4_target250_pose_lerobot/train', grid] if legacy
             else [Path(path).resolve() for path in training_exports])
    if include_recovery:
        roots.append(SIM / 'outputs/v4_recovery_closed_loop202_lerobot')
    roots.extend(Path(path).resolve() for path in extra_exports)
    val_root = Path(validation_export or SIM / 'outputs/v4_target250_pose_lerobot/val').resolve()
    assert len({str(root.resolve()) for root in roots}) == len(roots)
    assert val_root not in [root.resolve() for root in roots]
    train, val = [], read_export(val_root)
    for root in roots:
        for item in read_export(root):
            if legacy and root == grid and not include_recovery and Path(item['source']).parent.name != 'v4_target_grid400':
                continue
            train.append(item)
    assert train and val
    if legacy:
        assert len(train) >= (952 if include_recovery else 600)
        if not validation_export:
            assert len(val) == 50
        if not extra_exports:
            assert len(train) == (952 if include_recovery else 600)
    # Episode counters are local to a source dataset; independent collection
    # batches may reuse a filename. Preserve their full provenance identity.
    assert len({str(Path(x['source']).resolve()) for x in train}) == len(train)
    assert not {Path(x['source']).name for x in train} & {Path(x['source']).name for x in val}
    return train, val


def episodes_from_manifest(manifest):
    if manifest.get('dataset_format') == 'native_prompt_labelled_hdf5':
        return [read_native_episode(row) for row in manifest['train']], [read_native_episode(row) for row in manifest['val']]
    return load_episodes(manifest['include_recovery'], manifest.get('extra_exports', []),
                         manifest.get('training_exports'), manifest.get('validation_export'))


def read_native_episode(row):
    import h5py
    import numpy as np
    sys.path.insert(0, str(SIM))
    from autoarm.fastwam_action_contract import read_target_actions, read_policy_states
    with h5py.File(row['source']) as h:
        assert bool(h.attrs['complete']) and bool(h.attrs['success'])
        instruction = str(h['task'].attrs['instruction'])
        assert instruction == row.get('recorded_instruction', row['instruction'])
        assert str(h.attrs['target_sku']) == row['target_sku']
        actions = np.asarray(read_target_actions(h), dtype=np.float32)
        states = np.asarray(read_policy_states(h, STATE_SPACE), dtype=np.float32)[:-1]
    assert actions.shape == (row['frames'], 7) and states.shape == (row['frames'], 8)
    assert np.isfinite(actions).all() and np.isfinite(states).all()
    return dict(row, actions=actions, states=states)


def training_phase_frames(rows):
    """Group recorded expert action frames for sampling only, never policy inputs."""
    import h5py
    import numpy as np
    phases = dict(RESET='approach', APPROACH='approach', RECOVERY_CLEARANCE='approach',
                  GRASP='grasp', RECOVERY_GRIP_HOLD='grasp', LIFT='carry', TRANSFER='carry',
                  LOWER='place', RELEASE='place')
    result = []
    for row in rows:
        with h5py.File(row['source']) as h:
            names = json.loads(h['skill_id'].attrs['names'])
            commands = json.loads(h.attrs['config_json'])['task'].get('commands', [])
            labels = np.asarray(h['action_skill_id'])
            by_phase = {}
            for i, name in enumerate(names):
                if name.startswith('CMD_'):
                    command = commands[int(name.split('_')[1])-1]
                    assert command['action'] == 'skill', command
                    name = command['name']
                assert name in phases, (row['source'], name)
                frames = np.flatnonzero(labels == i)
                if len(frames):
                    by_phase.setdefault(phases[name], []).append(frames)
            pool = {key: np.concatenate(value) for key, value in by_phase.items()}
            assert sorted(np.concatenate(list(pool.values())).tolist()) == list(range(row['frames']))
            result.append(pool)
    return result


def training_grasp_transition_frames(rows, phase_frames):
    """Recorded closure/contact windows for offline sampling, never policy inputs."""
    import h5py
    import numpy as np
    result=[]
    for row,phases in zip(rows,phase_frames):
        n=len(row['actions'])
        with h5py.File(row['source']) as h:
            contact=np.asarray(h['contact/grasped'][:-1],bool)
        # Use actual recorded target slew and bilateral contact. A low source
        # hand with an increasing gripper command is a closure transition.
        slew=np.diff(row['actions'][:,6],prepend=row['actions'][0,6])
        closing=np.flatnonzero((slew>.015)&(row['states'][:,2]<.86)&(row['states'][:,1]<0))
        selected=np.zeros(n,bool)
        for frame in closing:
            selected[max(0,int(frame)-2):min(n,int(frame)+3)]=True
        first=np.flatnonzero(contact)
        if len(first):
            frame=int(first[0]);selected[max(0,frame-8):min(n,frame+17)]=True
        allowed=np.zeros(n,bool);allowed[phases.get('grasp',[])]=True
        result.append(np.flatnonzero(selected&allowed))
    return result


def validation_episodes(stats):
    return read_export(stats.get('validation_export', SIM / 'outputs/v4_target250_pose_lerobot/val'))


def prepared_stats(prepared):
    """Keep normalization bytes immutable; validation routing is not a scale."""
    prepared = Path(prepared)
    manifest = read(prepared / 'data_manifest.json')
    assert digest(prepared / 'dataset_stats.json') == manifest['stats_sha256']
    stats = read(prepared / 'dataset_stats.json')
    if manifest.get('validation_export'):
        stats['validation_export'] = manifest['validation_export']
    if manifest.get('instruction_by_sku'):
        stats['instruction_by_sku'] = manifest['instruction_by_sku']
    if manifest.get('image_preprocessing'):
        stats['image_preprocessing'] = manifest['image_preprocessing']
    return stats


def prepare(out, include_recovery=False, normalization_from=None, extra_exports=(), relative_position=False,
            training_exports=None, validation_export=None, historical_normalization=False):
    import numpy as np
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    train, val = load_episodes(include_recovery, extra_exports, training_exports, validation_export)
    stats = {}
    for field, key in [('action', 'actions'), ('state', 'states')]:
        if field == 'action' and relative_position:
            # Each horizon is expressed relative to its own CURRENT observed
            # XYZ, never relative to a future measured state or hidden IK ref.
            arrays = []
            for row in train:
                for offset in range(32):
                    count = len(row['actions']) - offset
                    if count <= 0:
                        continue
                    value = row['actions'][offset:].copy()
                    value[:, :3] -= row['states'][:count, :3]
                    arrays.append(value)
            array = np.concatenate(arrays)
        else:
            array = np.concatenate([row[key] for row in train])
        stats[field] = {'default': {
            'global_min': array.min(0).tolist(), 'global_max': array.max(0).tolist(),
            'global_mean': array.mean(0).tolist(), 'global_std': array.std(0).tolist(),
            'global_q01': np.quantile(array, .01, axis=0).tolist(),
            'global_q99': np.quantile(array, .99, axis=0).tolist(),
        }}
    stats.update(num_episodes=len(train), num_transition=sum(len(e['actions']) for e in train))
    if relative_position:
        stats['policy_action_encoding'] = RELATIVE_POSITION
    if normalization_from:
        source = Path(normalization_from).resolve()
        source_manifest = read(source / 'data_manifest.json')
        assert source_manifest['stats_sha256'] == digest(source / 'dataset_stats.json')
        if not historical_normalization:
            assert {e['source'] for e in source_manifest['train']} <= {e['source'] for e in train}
        assert not {e['source'] for e in source_manifest['train']} & {e['source'] for e in val}
        stats = read(source / 'dataset_stats.json')
        assert (stats.get('policy_action_encoding') == RELATIVE_POSITION) == relative_position
    if not normalization_from and (training_exports is not None or validation_export is not None):
        stats['validation_export'] = str(Path(validation_export or SIM / 'outputs/v4_target250_pose_lerobot/val').resolve())
    write(out / 'dataset_stats.json', stats)
    manifest = dict(action_space=ACTION_SPACE, state_space=STATE_SPACE,
                    instruction=INSTRUCTION, policy_inputs=['current_RGB', 'current_measured_state8', 'text'],
                    image_preprocessing=dict(external_crop_xyxy=CROP, source_size=[480, 640], size=224),
                    normalization='official_min_max_from_all_selected_training_rows',
                    stats_sha256=digest(out / 'dataset_stats.json'), include_recovery=include_recovery,
                    extra_exports=[str(Path(p).resolve()) for p in extra_exports],
                    policy_action_encoding=stats.get('policy_action_encoding', ACTION_SPACE),
                    train=[dict(source=e['source'], frames=len(e['actions']), export=e['export']) for e in train],
                    val=[dict(source=e['source'], frames=len(e['actions']), export=e['export']) for e in val])
    if relative_position:
        manifest['normalization'] = 'official_min_max_from_train_only_valid_horizon_targets_in_current_XYZ_coordinates'
        manifest['relative_position_anchor'] = 'current_observed_eef_XYZ_shared_by_all_32_targets; no_future_state'
    if normalization_from:
        manifest['normalization'] = ('frozen_from_declared_historical_training_corpus_for_checkpoint_compatibility'
                                     if historical_normalization else
                                     'frozen_from_declared_training_subset_for_checkpoint_compatibility')
        manifest['normalization_source'] = str(source)
        manifest['historical_training_normalization'] = historical_normalization
    if training_exports is not None:
        manifest['training_exports'] = [str(Path(path).resolve()) for path in training_exports]
    if training_exports is not None or validation_export is not None:
        manifest['validation_export'] = str(Path(validation_export or SIM / 'outputs/v4_target250_pose_lerobot/val').resolve())
    write(out / 'data_manifest.json', manifest)
    print(json.dumps(dict(train_episodes=len(train), val_episodes=len(val),
                          train_frames=sum(len(e['actions']) for e in train),
                          normalization_frames=stats['num_transition'], stats=str(out / 'dataset_stats.json')), indent=2))


def normalizers(stats):
    import torch
    from fastwam.datasets.lerobot.utils.normalizer import SingleFieldLinearNormalizer
    output = []
    for field in ['state', 'action']:
        values = {key.removeprefix('global_'): torch.tensor(value, dtype=torch.float32)
                  for key, value in stats[field]['default'].items() if key.startswith('global_')}
        output.append(SingleFieldLinearNormalizer(values, mode='min/max'))
    return output


class Samples:
    def __init__(self, episodes, stats):
        import torch
        self.episodes = episodes
        self.image_preprocessing = stats.get('image_preprocessing')
        self.state_norm, self.action_norm = normalizers(stats)
        self.states = [self.state_norm.forward(torch.from_numpy(e['states'])) for e in episodes]
        self.actions = [self.action_norm.forward(torch.from_numpy(e['actions'])) for e in episodes]
        self.relative_position = stats.get('policy_action_encoding') == RELATIVE_POSITION
        self.texts = {instruction: text_context(instruction)
                      for instruction in {e.get('instruction', INSTRUCTION) for e in episodes}}

    def get(self, episode, frame):
        import torch
        end = len(self.actions[episode])
        indices = torch.arange(frame, frame + 32)
        action = self.actions[episode][indices.clamp_max(end-1)]
        if self.relative_position:
            encoded = torch.from_numpy(self.episodes[episode]['actions'])[indices.clamp_max(end-1)].clone()
            encoded[:, :3] -= torch.from_numpy(self.episodes[episode]['states'][frame, :3])
            action = self.action_norm.forward(encoded)
        text = self.texts[self.episodes[episode].get('instruction', INSTRUCTION)]
        return dict(image=image_from_raw(self.episodes[episode]['source'], frame,
                                        self.image_preprocessing).unsqueeze(0),
                    state=self.states[episode][frame:frame+1],
                    action=action.unsqueeze(0),
                    action_is_pad=(indices >= end).unsqueeze(0),
                    context=text['context'].unsqueeze(0), context_mask=text['mask'].bool().unsqueeze(0))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--include-recovery', action='store_true')
    p.add_argument('--normalization-from', type=Path)
    p.add_argument('--historical-normalization', action='store_true',
                   help='Explicitly retain scales from an earlier training corpus, even if not sampled in this phase')
    p.add_argument('--extra-export', type=Path, nargs='*', default=[])
    p.add_argument('--relative-position', action='store_true')
    p.add_argument('--train-export', type=Path, nargs='+', help='Only these native LeRobot exports form the training set')
    p.add_argument('--validation-export', type=Path, help='Independent episode export; never used to fit statistics')
    args = p.parse_args()
    assert not args.historical_normalization or args.normalization_from
    prepare(args.out, args.include_recovery, args.normalization_from, args.extra_export, args.relative_position,
            args.train_export, args.validation_export, args.historical_normalization)
