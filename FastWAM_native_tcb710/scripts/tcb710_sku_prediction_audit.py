#!/usr/bin/env python3
"""Diagnose instruction/position grounding without executing or altering actions."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from tcb710_native_data import (Samples, digest, episodes_from_manifest, normalizers,
                                prepared_stats, read, text_context, write)
from tcb710_native_model import checkpoint_metadata, load_model
from tcb710_native_online import infer


def audit_predictions(model, prepared, out, group_count=3):
    manifest=read(prepared/'data_manifest.json')
    stats=prepared_stats(prepared)
    state_norm,action_norm=normalizers(stats)
    records=[]
    for split,episodes in zip(('train','validation'),episodes_from_manifest(manifest)):
        samples=Samples(episodes,stats)
        groups=defaultdict(list)
        for i,row in enumerate(episodes):
            groups[row['layout_fingerprint']].append(i)
        for group,indices in list(groups.items())[:group_count]:
            assert len(indices)==3
            targets={episodes[i]['target_sku']:episodes[i]['actions'][:32,:3] for i in indices}
            for i in indices:
                row=episodes[i]
                for fraction in (0.,.2,.5,.8):
                    frame=min(int(fraction*len(row['actions'])),len(row['actions'])-1)
                    sample=samples.get(i,frame)
                    pred=infer(model,sample['image'][0],row['states'][frame],state_norm,action_norm,
                               text_context(row['instruction']),2026110611,20,True)
                    actual=row['actions'][np.arange(frame,frame+32).clip(max=len(row['actions'])-1)]
                    item=dict(split=split,layout_fingerprint=group,target_sku=row['target_sku'],fraction=fraction,frame=frame,
                        xyz_first_error_m=float(np.linalg.norm(pred[0,:3]-actual[0,:3])),
                        xyz_prefix16_mean_error_m=float(np.linalg.norm(pred[:16,:3]-actual[:16,:3],axis=1).mean()),
                        grip_first_absolute_error=float(abs(pred[0,6]-actual[0,6])),
                        prediction_prefix_xyz=pred[[0,15,31],:3].tolist(),
                        expected_prefix_xyz=actual[[0,15,31],:3].tolist())
                    if frame==0:
                        distances={sku:float(np.linalg.norm(pred[:32,:3]-value,axis=1).mean()) for sku,value in targets.items()}
                        item.update(initial_grounding_distances_m=distances,
                                    closest_expert_target=min(distances,key=distances.get))
                    records.append(item)
    summary={}
    for split in ('train','validation'):
        selected=[r for r in records if r['split']==split]
        initial=[r for r in selected if r['frame']==0]
        summary[split]=dict(cases=len(selected),
            initial_instruction_grounding_correct=sum(r['closest_expert_target']==r['target_sku'] for r in initial),
            initial_instruction_grounding_trials=len(initial),
            xyz_first_mean_error_m=float(np.mean([r['xyz_first_error_m'] for r in selected])),
            xyz_prefix16_mean_error_m=float(np.mean([r['xyz_prefix16_mean_error_m'] for r in selected])))
    proof=dict(kind='teacher_forced_prediction_diagnostic_not_closed_loop_success',
               normalization_stats_sha256=digest(prepared/'dataset_stats.json'),summary=summary,records=records)
    write(out,proof)
    print('[SKU PREDICTION DIAGNOSTIC]',summary,flush=True)
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--groups',type=int,default=3)
    a=p.parse_args()
    metadata=checkpoint_metadata(a.checkpoint)
    audit_predictions(load_model(a.checkpoint),Path(metadata['prepared']),a.out,a.groups)
