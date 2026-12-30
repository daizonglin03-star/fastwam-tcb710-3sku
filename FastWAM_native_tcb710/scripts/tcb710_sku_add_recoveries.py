#!/usr/bin/env python3
"""Add audited policy-state continuations to training; freeze validation and scales."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import numpy as np
import torch

from tcb710_native_data import digest,normalizers,read,read_native_episode,write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--recoveries',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--skip-outside-normalization',action='store_true',
                   help='Exclude whole continuations that would hit the frozen official normalization clamp')
    p.add_argument('--mark-as-extra-export',action='store_true',
                   help='Expose this audited collection as a separate pool for the existing extra-data sampler')
    p.add_argument('--ancestor-prepared',type=Path,action='append',default=[],
                   help='Audited train-only parent versions containing a continuation source that is retired from this active manifest')
    a=p.parse_args()
    manifest=read(a.prepared/'data_manifest.json')
    validation_before=manifest['val']
    validation_sources={r['source'] for r in validation_before}
    validation_layouts={r['layout_fingerprint'] for r in validation_before}
    training_layouts={r['layout_fingerprint'] for r in manifest['train']}
    ancestor_sources={r['source'] for r in manifest['train']}
    ancestors=[]
    for prepared in a.ancestor_prepared:
        parent=read(prepared/'data_manifest.json')
        assert parent['val']==validation_before and parent['stats_sha256']==manifest['stats_sha256']
        assert digest(prepared/'dataset_stats.json')==manifest['stats_sha256']
        assert not {r['layout_fingerprint'] for r in parent['train']} & validation_layouts
        ancestor_sources.update(r['source'] for r in parent['train'])
        ancestors.append(dict(prepared=str(prepared.resolve()),manifest_sha256=digest(prepared/'data_manifest.json')))
    result=read(a.recoveries/'collection_result.json')
    assert result['completed'] and result['training_only']
    added=[]
    for row in result['results']:
        if not row['quality_pass']:continue
        request=row['request'];audit=row['audit'];source=Path(row['episode']).resolve()
        assert request['split']=='train' and request['layout_fingerprint'] in training_layouts
        assert request['layout_fingerprint'] not in validation_layouts and str(source) not in validation_sources
        assert digest(source)==row['sha256']
        assert digest(request['initial_snapshot'])==request['offline_recovery_snapshot_sha256']
        sku=request['target_sku']
        added.append(dict(source=str(source),frames=audit['actions'],export=str(a.recoveries.resolve()),
          instruction=manifest['instruction_by_sku'][sku],recorded_instruction=request['instruction'],target_sku=sku,
          layout_fingerprint=request['layout_fingerprint'],sha256=row['sha256'],offline_recovery=True,
          original_training_layout_group=request['layout_group_id'],snapshot_sha256=request['offline_recovery_snapshot_sha256'],
          counterfactual_snapshot_group_id=request.get('counterfactual_snapshot_group_id'),
          source_policy_action_sha256=request.get('source_policy_action_sha256'),
          source_expert_episode_sha256=request.get('source_expert_episode_sha256'),
          source_expert_frame=request.get('source_expert_frame'),
          expert_recovery_kind=request.get('expert_recovery_kind','pregrasp')))
        if request.get('source_expert_episode'):
            original=Path(request['source_expert_episode']).resolve()
            assert str(original) in ancestor_sources
            assert digest(original)==request['source_expert_episode_sha256']
    assert added
    states,actions=normalizers(read(a.prepared/'dataset_stats.json'))
    clipping={};accepted=[];excluded=[]
    for entry in added:
        episode=read_native_episode(entry)
        episode_clipping={}
        for key,norm in [('states',states),('actions',actions)]:
            value=torch.from_numpy(episode[key])*norm.scale+norm.offset
            episode_clipping[key]=int((value.abs()>5).any(1).sum())
        if any(episode_clipping.values()) and a.skip_outside_normalization:
            excluded.append(dict(source=entry['source'],target_sku=entry['target_sku'],
                                 normalized_outside_clamp_rows=episode_clipping))
            continue
        accepted.append(entry)
        for key,count in episode_clipping.items():
            clipping[key]=clipping.get(key,0)+count
    assert not any(clipping.values()),clipping
    added=accepted
    assert added
    paired={}
    for entry in added:
        group=entry.get('counterfactual_snapshot_group_id')
        if group:paired.setdefault(group,[]).append(entry)
    complete_pairs=0
    for group,entries in paired.items():
        if len(entries)!=3 or len({e['target_sku'] for e in entries})!=3:
            continue
        # Select the last shared physical state before the expert branches.
        # Common withdrawal actions must not hide instruction differences in
        # the 32-step labels used by the paired sampling update.
        import h5py
        physics=[]
        for entry in entries:
            with h5py.File(entry['source']) as h:
                physics.append(np.concatenate([h['state/simulation/qpos'][:],
                                               h['state/simulation/qvel'][:]],axis=1))
        limit=min(e['frames'] for e in entries)
        same=np.ones(limit,dtype=bool)
        for value in physics[1:]:
            same &= np.all(np.abs(value[:limit]-physics[0][:limit])<=1e-10,axis=1)
        assert same[0],group
        different=np.flatnonzero(~same)
        frame=int(different[0]-1) if len(different) else 0
        for entry in entries:entry['paired_recovery_frame']=frame
        complete_pairs+=1
    manifest['train']=manifest['train']+added
    if a.mark_as_extra_export:
        manifest['extra_exports']=sorted(set(manifest.get('extra_exports',[])) | {str(a.recoveries.resolve())})
    manifest['recovery_augmentation']=dict(collection=str(a.recoveries.resolve()),
      collection_result_sha256=digest(a.recoveries/'collection_result.json'),
      base_prepared=str(a.prepared.resolve()),base_manifest_sha256=digest(a.prepared/'data_manifest.json'),
      training_only=True,validation_and_normalization_unchanged=True,episodes_added=len(added),
      excluded_outside_frozen_normalization=excluded,
      complete_counterfactual_state_groups=complete_pairs,
      audited_training_ancestor_versions=ancestors,
      added_by_sku=dict(Counter(r['target_sku'] for r in added)))
    assert manifest['val']==validation_before
    a.out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(a.prepared/'dataset_stats.json',a.out/'dataset_stats.json')
    assert digest(a.out/'dataset_stats.json')==manifest['stats_sha256']
    write(a.out/'data_manifest.json',manifest)
    proof=dict(passed=True,**manifest['recovery_augmentation'],normalization_clipped_rows=clipping,
               validation_episodes=len(manifest['val']),train_episodes=len(manifest['train']))
    write(a.out/'recovery_augmentation_audit.json',proof)
    print(proof,flush=True)


if __name__=='__main__':
    main()
