#!/usr/bin/env python3
"""Paired physical control diagnostic of normalized expert-label BF16 rounding.

This executes supplied expert targets, not a learned policy. It retains the
same IK, workspace/collision checks and initial states in both branches.
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from verify_fastwam_target_contract import verify
from autoarm.fastwam_action_contract import read_target_actions


def bf16_round(values):
    """IEEE round-to-nearest-even for finite float32, without a Torch dependency."""
    values=np.asarray(values,dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Expected finite normalized labels')
    bits=values.view(np.uint32)
    rounded=(bits+np.uint32(0x7fff)+((bits>>16)&np.uint32(1)))&np.uint32(0xffff0000)
    return rounded.view(np.float32)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--normalization-audit',type=Path,required=True)
    parser.add_argument('--source-export',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=20)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.episodes<1 or args.out.exists():
        raise ValueError('Need positive episode count and a new report path')
    audit=json.loads(args.normalization_audit.read_text())
    scale=np.asarray(audit['normalization_scale'],dtype=np.float32)
    offset=np.asarray(audit['normalization_offset'],dtype=np.float32)
    if (scale.shape!=(7,) or offset.shape!=(7,) or not np.isfinite(scale).all()
            or not np.isfinite(offset).all() or np.any(scale==0)):
        raise ValueError('Expected the audited 7D training action normalizer')
    sources=json.loads((args.source_export/'fastwam_export_report.json').read_text())['episodes']
    if args.episodes>len(sources):
        raise ValueError('Requested more episodes than available')
    indices=np.linspace(0,len(sources)-1,args.episodes,dtype=int)
    rows=[]
    for index in indices:
        source=Path(sources[index]['source'])
        with h5py.File(source) as h:
            commands=read_target_actions(h).astype(np.float32)
        normalized=commands*scale+offset
        branches={}
        for name,labels in [('float32',normalized),('bfloat16',bf16_round(normalized))]:
            restored=(labels-offset)/scale
            result=verify(source,commands_override=restored)
            result['max_command_xyz_roundtrip_error_m']=float(np.linalg.norm(
                restored[:,:3]-commands[:,:3],axis=1).max())
            branches[name]=result
        rows.append(dict(source=str(source),branches=branches))
        report=dict(kind='paired_expert_label_precision_control_not_model_evaluation',
                    normalization_audit=str(args.normalization_audit.resolve()),
                    source_export=str(args.source_export.resolve()),episodes=len(rows),
                    episodes_planned=len(indices),results=rows,
                    task_successes={name:sum(row['branches'][name]['task_success'] and
                        not row['branches'][name]['collision'] for row in rows)
                        for name in branches},
                    collisions={name:sum(row['branches'][name]['collision'] for row in rows)
                                for name in branches},
                    trajectory_regression_passes={name:sum(row['branches'][name]['passed']
                        for row in rows) for name in branches})
        args.out.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(episode=source.name,task_successes=report['task_successes'],
                              collisions=report['collisions'])),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
