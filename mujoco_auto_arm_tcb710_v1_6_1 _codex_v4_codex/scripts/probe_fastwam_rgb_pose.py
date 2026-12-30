#!/usr/bin/env python3
"""Measure image-only object localization on the immutable episode split.

This is an offline diagnostic, not an online controller. Simulator object poses
are supervised targets only. Its model inputs contain the two current RGB
images, with no object truth, future frames, action labels or expert phases.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import h5py
import numpy as np
import cv2
import torch
from torch import nn


class RGBPoseProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(6,32,5,2,2),nn.ReLU(),
            nn.Conv2d(32,32,3,2,1),nn.ReLU(),nn.Conv2d(32,32,3,1,1))
        self.head=nn.Sequential(nn.Linear(96,128),nn.SiLU(),nn.Linear(128,128),
                                nn.SiLU(),nn.Linear(128,3))

    def forward(self,images):
        features=self.encoder(images.float()/127.5-1.)
        height,width=features.shape[-2:]
        x=torch.linspace(-1,1,width,device=features.device)
        y=torch.linspace(-1,1,height,device=features.device)
        yy,xx=torch.meshgrid(y,x,indexing='ij')
        weights=features.flatten(2).softmax(-1)
        coordinates=torch.cat([(weights*xx.flatten()).sum(-1),
                               (weights*yy.flatten()).sum(-1),features.mean((2,3))],-1)
        return self.head(coordinates)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--recovery-export',type=Path)
    p.add_argument('--additional-recovery-export',type=Path,nargs='+',default=[])
    p.add_argument('--init-probe',type=Path,
                   help='Continue an RGB encoder while preserving its physical feature coordinates')
    p.add_argument('--early-probability',type=float,default=0.,
                   help='Additional training-only sampling of observations before control step 64')
    p.add_argument('--extra-batch',type=Path)
    p.add_argument('--external-crop',nargs=4,type=int)
    p.add_argument('--max-frame',type=int,default=0,
                   help='Restrict this diagnostic to a causal early observation interval')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--stride',type=int,default=16)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=20261130)
    args=p.parse_args()
    if min(args.steps,args.batch_size,args.stride,args.threads)<1:
        p.error('Counts must be positive')
    if not 0<=args.early_probability<=1:
        p.error('Early sampling probability must be in [0,1]')
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    sources={label:[(args.batch/Path(line).name).resolve() for line in
                   (args.batch/f'{label}_episodes.txt').read_text().splitlines() if line]
             for label in ['train','val']}
    for export in ([args.recovery_export] if args.recovery_export else [])+args.additional_recovery_export:
        report=json.loads((export/'fastwam_export_report.json').read_text())
        sources['train'] += [Path(row['source']).resolve() for row in report['episodes']]
    if args.extra_batch:
        extra=json.loads((args.extra_batch/'batch_totals.json').read_text())
        if not extra['completed']:
            raise ValueError('Additional expert batch is incomplete')
        sources['train'] += [(args.extra_batch/Path(line).name).resolve() for line in
                            (args.extra_batch/'train_episodes.txt').read_text().splitlines() if line]
    if set(sources['train'])&set(sources['val']):
        raise ValueError('Episode split overlap')
    if {x.name for x in sources['train']}&{x.name for x in sources['val']}:
        raise ValueError('Episode name split overlap')
    provenance={label:[str(path) for path in paths] for label,paths in sources.items()}
    provenance.update(kind='image_only_pose_diagnostic_not_policy_success',
                      input='current_external_and_wrist_RGB_only',
                      target='current_simulator_object_XYZ_training_supervision_only',
                      stride=args.stride,seed=args.seed,image_size=224,resize_interpolation='cv2.INTER_AREA',
                      external_crop=args.external_crop,max_frame=args.max_frame,
                      init_probe=str(args.init_probe) if args.init_probe else None,
                      early_probability=args.early_probability,
                      split_sha256=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest())
    (args.out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    def load(paths):
        images,poses,episode_frame=[],[],[]
        for episode,path in enumerate(paths):
            with h5py.File(path) as h:
                n=int(h.attrs['action_count'])
                if args.max_frame:
                    n=min(n,args.max_frame)
                for frame in range(0,n,args.stride):
                    views=[]
                    for camera in ['external','wrist']:
                        rgb=np.asarray(h[f'cameraColor/{camera}'][frame])
                        if camera=='external' and args.external_crop is not None:
                            x0,y0,x1,y1=args.external_crop
                            if not (0<=x0<x1<=rgb.shape[1] and 0<=y0<y1<=rgb.shape[0]):
                                raise ValueError('Diagnostic crop outside the native RGB frame')
                            rgb=rgb[y0:y1,x0:x1]
                        if rgb.shape!=(224,224,3):
                            rgb=cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA)
                        views.append(rgb.transpose(2,0,1))
                    images.append(np.concatenate(views))
                    poses.append(np.asarray(h['object/can_pose'][frame,:3],dtype=np.float32))
                    episode_frame.append((episode,frame))
        return torch.from_numpy(np.stack(images)),torch.from_numpy(np.stack(poses)),episode_frame
    print('Loading current RGB observations...',flush=True)
    train_x,train_y,train_frames=load(sources['train'])
    val_x,val_y,val_frames=load(sources['val'])
    center=train_y.mean(0)
    scale=torch.full((3,),.1)
    print('Samples:',len(train_x),'train;',len(val_x),'held out',flush=True)
    model=RGBPoseProbe()
    if args.init_probe:
        initial=torch.load(args.init_probe,map_location='cpu',weights_only=True)
        if initial['provenance'].get('external_crop')!=args.external_crop:
            raise ValueError('Initial RGB encoder uses a different input crop')
        if {Path(p).name for p in initial['provenance']['train']}&{p.name for p in sources['val']}:
            raise ValueError('Initial RGB encoder trained on validation episodes')
        model.load_state_dict(initial['model_state'],strict=True)
        center,scale=initial['center'].clone(),initial['scale'].clone()
    early_indices=torch.tensor([i for i,(_,frame) in enumerate(train_frames) if frame<64],dtype=torch.long)
    if args.early_probability and not len(early_indices):
        raise ValueError('No early training observations')
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    started=time.monotonic()
    best=float('inf')
    def evaluate(indices):
        outputs=[]
        with torch.inference_mode():
            for indices_batch in indices.split(args.batch_size):
                outputs.append(model(val_x[indices_batch])*scale+center)
        predicted=torch.cat(outputs)
        return predicted,(predicted-val_y[indices]).norm(dim=-1).mean().item()
    val_indices=torch.linspace(0,len(val_x)-1,min(200,len(val_x))).long()
    history=[]
    for step in range(1,args.steps+1):
        indices=torch.randint(len(train_x),(args.batch_size,))
        if args.early_probability:
            early_mask=torch.rand(args.batch_size)<args.early_probability
            indices[early_mask]=early_indices[torch.randint(len(early_indices),(int(early_mask.sum()),))]
        for group in optimizer.param_groups:
            group['lr']=.001*(.1+.9*(1+math.cos(math.pi*(step-1)/args.steps))/2)
        predicted=model(train_x[indices])
        loss=(predicted-(train_y[indices]-center)/scale).square().mean()
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite RGB pose loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step==1 or step%200==0 or step==args.steps:
            _,distance=evaluate(val_indices)
            row=dict(step=step,loss=float(loss),val_xyz_distance_mean_m=distance,
                     elapsed_s=round(time.monotonic()-started,2))
            history.append(row)
            print(json.dumps(row),flush=True)
            if distance<best:
                best=distance
                torch.save(dict(model_state=model.state_dict(),center=center,scale=scale,
                                step=step,provenance=provenance),args.out/'best_probe.pt')
    saved=torch.load(args.out/'best_probe.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['model_state'])
    predicted,distance=evaluate(torch.arange(len(val_x)))
    error=(predicted-val_y).numpy()
    initial=np.array([frame==0 for _,frame in val_frames])
    result=dict(kind=provenance['kind'],train_frames=len(train_x),val_frames=len(val_x),
        best_step=saved['step'],xyz_distance_mean_m=distance,
        per_dimension_mae_m=np.abs(error).mean(0).tolist(),
        initial_xyz_distance_mean_m=float(np.linalg.norm(error[initial],axis=1).mean()),
        initial_per_dimension_mae_m=np.abs(error[initial]).mean(0).tolist(),history=history)
    result['by_observed_frame']={}
    for lo,hi in [(0,1),(1,64),(64,128),(128,100000)]:
        selected=np.array([lo<=frame<hi for _,frame in val_frames])
        if selected.any():
            result['by_observed_frame'][f'{lo}:{hi}']=dict(samples=int(selected.sum()),
                xyz_distance_mean_m=float(np.linalg.norm(error[selected],axis=1).mean()),
                xyz_distance_max_m=float(np.linalg.norm(error[selected],axis=1).max()))
    (args.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
