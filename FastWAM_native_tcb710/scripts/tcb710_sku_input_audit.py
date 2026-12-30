#!/usr/bin/env python3
"""Verify target conditioning, paired initial states and terminal action padding."""
import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import h5py
import numpy as np
import torch

from tcb710_native_data import (ROOT, Samples, PROMPT, INSTRUCTION, cache_path, digest,
                                episodes_from_manifest, prepared_stats, read, write)
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset, DEFAULT_PROMPT
from tcb710_sku_dataset_audit import quaternion_rotation


def audit(prepared, out):
    manifest = read(prepared / 'data_manifest.json')
    train, val = episodes_from_manifest(manifest)
    stats = prepared_stats(prepared)
    groups = defaultdict(list)
    counterfactual_groups = defaultdict(list)
    samples = Samples(train + val, stats)
    cache_reader = SimpleNamespace(text_embedding_cache_dir=str(cache_path().parent), context_len=128)
    instructions = sorted(samples.texts)
    contexts = []
    for instruction in instructions:
        context, mask = RobotVideoDataset._get_cached_text_context(cache_reader,
                                                                  DEFAULT_PROMPT.format(task=instruction))
        context[~mask] = 0.
        actual = samples.texts[instruction]
        torch.testing.assert_close(actual['context'], context, rtol=0, atol=0)
        assert actual['mask'].bool().all()
        contexts.append(context)
    assert len(contexts) == 3 and all(not torch.equal(a,b) for i,a in enumerate(contexts) for b in contexts[i+1:])
    maximum_image_difference = 0
    recovery_count = 0
    training_sources = {episode['source'] for episode in train}
    validation_layouts = {episode['layout_fingerprint'] for episode in val}
    for i, episode in enumerate(train + val):
        with h5py.File(episode['source']) as h:
            assert str(h['task'].attrs['instruction']) == episode.get('recorded_instruction',episode['instruction'])
            assert h.attrs['target_sku']==episode['target_sku']
            assert h['object/can_pose'].attrs['asset_name']==episode['target_sku']
            initial = {key:np.asarray(h[key][0]) for key in
                       ('state/simulation/qpos','state/simulation/qvel','cameraColor/external','cameraColor/wrist')}
        if episode.get('offline_recovery'):
            assert episode['source'] in training_sources
            assert episode['layout_fingerprint'] not in validation_layouts
            with h5py.File(episode['source']) as h:
                request = json.loads(h.attrs['collection_request_json'])
                velocity = np.asarray(h['object/can_velocity'][-20:])
                assert np.all(np.linalg.norm(velocity[:,:3],axis=1) < .02)
                assert np.all(np.linalg.norm(velocity[:,3:],axis=1) < .2)
                assert np.asarray(h['contact/in_target'][-20:],bool).all()
                assert not np.asarray(h['contact/grasped'][-20:],bool).any()
                registry = json.loads(h.attrs['collection_registry_json'])
                half = np.asarray(registry[episode['target_sku']]['half_size_m'])
                local_corners = np.asarray(list(itertools.product((-1,1),repeat=3))) * half
                for pose in np.asarray(h['object/can_pose'][-20:]):
                    corners = local_corners @ quaternion_rotation(pose[3:]).T + pose[:3]
                    assert np.all(corners[:,:2] >= [.005,.135])
                    assert np.all(corners[:,:2] <= [.335,.405])
            assert request['split'] == 'train'
            assert digest(request['initial_snapshot']) == episode['snapshot_sha256']
            assert request['layout_fingerprint'] == episode['layout_fingerprint']
            with np.load(request['initial_snapshot'],allow_pickle=False) as snapshot:
                for field in ('qpos','qvel'):
                    np.testing.assert_allclose(initial[f'state/simulation/{field}'],snapshot[field],rtol=0,atol=1e-10)
            if request.get('source_expert_episode'):
                assert request['source_expert_episode'] in training_sources
                assert digest(request['source_expert_episode'])==episode['source_expert_episode_sha256']
            if request.get('expert_recovery_kind')=='grasp_continuation':
                proof=request['grasp_continuation_provenance']
                assert proof['restored_qpos_qvel_exact']
                with h5py.File(request['source_expert_episode']) as original:
                    for field in ('qpos','qvel'):
                        np.testing.assert_array_equal(initial[f'state/simulation/{field}'],
                            original[f'state/simulation/{field}'][request['source_expert_frame']])
                from tcb710_native_data import read_native_episode
                first=read_native_episode(episode)['actions'][0,6]
                # The normalized command encodes the real 4C2 hinge target.
                assert .865*(float(first)+1)/2 >= proof['initial_gripper_angle_rad']-1e-4
            decision=request.get('offline_branch_decision')
            if decision:
                assert decision['used_only_for_offline_expert_labels']
                assert request['instruction']==manifest['instruction_by_sku'][episode['target_sku']]
                state=np.asarray(decision['measured_state8']);xyz=np.asarray(decision['target_xyz'])
                assert abs(np.linalg.norm(state[:2]-xyz[:2])-decision['xy_distance_m'])<1e-10
                local=(decision['xy_distance_m']<=.025 and
                       decision['target_grasp_z_m']-.004<=state[2]<=decision['target_grasp_z_m']+.070)
                assert bool(local)==request['expert_local_grasp_continuation']==request['expert_start_at_grasp']
                assert request['expert_clearance_before_approach']==bool(not local and state[2]<.93)
                assert digest(Path(request['source_policy_rollout'])/'actions.jsonl')==request['source_policy_action_sha256']
            if request.get('expert_recovery_kind') == 'alignment':
                assert request['source_expert_episode'] in training_sources
                assert digest(request['source_expert_episode']) == episode['source_expert_episode_sha256']
                proof=request['perturbation_provenance']
                assert proof['perturbation_via_real_adapter'] and proof['restored_qpos_max_error']==0.
                assert proof['max_object_motion_m'] < .0008
                assert np.linalg.norm(np.asarray(proof['actual_eef_xyz'])[:2]-proof['initial_eef_xyz'][:2]) > .003
                with np.load(request['initial_snapshot'],allow_pickle=False) as snapshot, h5py.File(episode['source']) as h:
                    for field in ('qpos','qvel'):
                        np.testing.assert_allclose(h[f'state/simulation/{field}'][0],snapshot[field],rtol=0,atol=1e-10)
            group=episode.get('counterfactual_snapshot_group_id')
            if group:
                pair_frame=episode.get('paired_recovery_frame',0)
                with h5py.File(episode['source']) as h:
                    paired_state={key:np.asarray(h[key][pair_frame]) for key in
                        ('state/simulation/qpos','state/simulation/qvel','cameraColor/external','cameraColor/wrist')}
                counterfactual_groups[group].append((episode,pair_frame,paired_state))
            recovery_count += 1
        else:
            groups[episode['layout_fingerprint']].append((episode, initial))
        # A terminal horizon must repeat the last actual action and mark the
        # other 31 positions as padding; no fabricated terminal action is valid.
        sample = samples.get(i, len(episode['actions'])-1)
        assert sample['action_is_pad'].tolist() == [[False] + [True]*31]
        torch.testing.assert_close(sample['action'][0], sample['action'][0,:1].expand(32,7), rtol=0, atol=0)
        torch.testing.assert_close(sample['context'][0], samples.texts[episode['instruction']]['context'], rtol=0, atol=0)
    for paired in groups.values():
        assert {e['target_sku'] for e,_ in paired} == {'wtnmc_box','wznnhz_box','ylcnn_box'}
        assert len(paired) == 3
        baseline = paired[0][1]
        for _, initial in paired[1:]:
            for key in ('state/simulation/qpos','state/simulation/qvel'):
                np.testing.assert_array_equal(initial[key],baseline[key])
            for key in ('cameraColor/external','cameraColor/wrist'):
                delta = np.abs(initial[key].astype(np.int16)-baseline[key].astype(np.int16))
                maximum_image_difference = max(maximum_image_difference, int(delta.max()))
                assert delta.max() <= 1 and delta.mean() < .0001
    complete_counterfactual=0
    for paired in counterfactual_groups.values():
        if len(paired)!=3 or not all('paired_recovery_frame' in e for e,_,_ in paired):
            continue
        assert {e['target_sku'] for e,_,_ in paired}=={'wtnmc_box','wznnhz_box','ylcnn_box'}
        assert len({frame for _,frame,_ in paired})==1
        baseline=paired[0][2]
        for _,_,value in paired[1:]:
            for key in ('state/simulation/qpos','state/simulation/qvel'):
                np.testing.assert_allclose(value[key],baseline[key],rtol=0,atol=1e-10)
            for key in ('cameraColor/external','cameraColor/wrist'):
                delta=np.abs(value[key].astype(np.int16)-baseline[key].astype(np.int16))
                assert delta.max()<=1 and delta.mean()<.0001
        complete_counterfactual+=1
    assert subprocess.check_output(['git','diff','--','src'],cwd=ROOT) == b''
    proof = dict(passed=True, train_episodes=len(train), validation_episodes=len(val), paired_layouts=len(groups),
                 training_only_recovery_episodes=recovery_count,
                 recovery_stable_release_and_basket_footprint_verified=True,
                 complete_counterfactual_state_groups=complete_counterfactual,
                 counterfactual_paired_physics_and_RGB_verified=True,
                 identical_initial_physics_across_target_instructions=True,
                 maximum_paired_initial_image_difference=maximum_image_difference,
                 per_episode_condition_matches_official_text_loader=True,
                 distinct_target_contexts=True, terminal_padding_verified_all_episodes=True,
                 official_model_source_unchanged=True,
                 data_manifest_sha256=digest(prepared/'data_manifest.json'),
                 text_cache_sha256={s:digest(cache_path(s)) for s in instructions})
    write(out,proof)
    print(proof,flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    audit(a.prepared,a.out)
