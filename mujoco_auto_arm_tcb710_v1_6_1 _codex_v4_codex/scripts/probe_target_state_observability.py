#!/usr/bin/env python3
"""Diagnostic supervised state probe, separate from the deployed Fast-WAM model."""
import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from autoarm.fastwam_action_contract import (read_target_actions,encode_target,read_policy_states,
                                             EEF_STATE_SPACE,read_reference_observations)


def main():
    import torch
    from torch import nn
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--with-reference',action='store_true')
    p.add_argument('--with-velocity',action='store_true')
    p.add_argument('--eef-state',action='store_true')
    p.add_argument('--history-length',type=int,default=0)
    p.add_argument('--with-step',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261102)
    def load(label):
        states,actions,previous=[],[],[]
        for line in (args.batch/f'{label}_episodes.txt').read_text().splitlines():
            with h5py.File(args.batch/Path(line).name) as h:
                target=read_target_actions(h).astype(np.float32)
                state=(read_policy_states(h,EEF_STATE_SPACE)[:-1] if args.eef_state
                       else np.asarray(h['joint'][:-1],dtype=np.float32))
                if args.with_velocity:
                    state=np.concatenate([state,np.asarray(h['joint_velocity'][:-1],dtype=np.float32)],axis=1)
                if args.history_length:
                    indices=np.maximum(0,np.arange(len(state))[:,None]+
                                       np.arange(1-args.history_length,1)[None,:])
                    state=state[indices].reshape(len(state),-1)
                if args.with_step:
                    time=np.arange(len(state),dtype=np.float32)[:,None]/300.
                    angle=time*np.array([[1.,2.,4.,8.]],dtype=np.float32)*np.pi
                    state=np.concatenate([state,time,np.sin(angle),np.cos(angle)],axis=1)
                states.append(state)
                actions.append(target)
                # Only diagnostic: does exposing the previous reference resolve ambiguity?
                ref=encode_target(h['state'].attrs['initial_reference_target_pos'],
                                  h['state'].attrs['initial_reference_target_quat'],-1).astype(np.float32)
                previous.append(read_reference_observations(h))
        return tuple(torch.from_numpy(np.concatenate(v)) for v in (states,actions,previous))
    sx,sy,sp=load('train')
    vx,vy,vp=load('val')
    if args.with_reference:
        sx=torch.cat([sx,sp],dim=1)
        vx=torch.cat([vx,vp],dim=1)
    scale=(sx.max(0).values-sx.min(0).values).clamp_min(.01)
    center=sx.mean(0)
    target_center=sy.mean(0)
    target_scale=(sy.max(0).values-sy.min(0).values).clamp_min(.02)
    model=nn.Sequential(nn.Linear(sx.shape[1],256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,7))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
    for step in range(1,args.steps+1):
        idx=torch.randint(len(sx),(256,))
        pred=model((sx[idx]-center)/scale)
        loss=(pred-(sy[idx]-target_center)/target_scale).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%1000==0:
            print(step,float(loss),flush=True)
    with torch.no_grad():
        pred=model((vx-center)/scale)*target_scale+target_center
        error=(pred-vy).numpy()
    result=dict(kind='state_only_diagnostic_not_deployed',with_reference=args.with_reference,
                with_velocity=args.with_velocity,
                eef_state=args.eef_state,history_length=args.history_length,
                with_step=args.with_step,
                train_frames=len(sx),val_frames=len(vx),
                xyz_mae_m=float(np.abs(error[:,:3]).mean()),
                xyz_distance_mean_m=float(np.linalg.norm(error[:,:3],axis=1).mean()),
                gripper_mae=float(np.abs(error[:,6]).mean()),
                per_dimension_mae=np.abs(error).mean(0).tolist())
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    torch.save(dict(model_state=model.state_dict(),state_center=center,state_scale=scale,
                    target_center=target_center,target_scale=target_scale),args.out.with_suffix('.pt'))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
