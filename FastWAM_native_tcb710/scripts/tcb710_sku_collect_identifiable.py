#!/usr/bin/env python3
"""Collect prompt branches from exact existing expert train states, then audit."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np
from tcb710_native_data import ROOT,SIM,read,write,digest,read_native_episode,image_from_raw,normalizers

sys.path.insert(0,str(SIM));sys.path.insert(0,str(SIM/'scripts'))


def collect(a):
    from autoarm.config import load
    from autoarm.executor import configure_world
    from autoarm.hdf5_episode import HDF5PhysicsTrace
    from autoarm.recovery_snapshot import save_snapshot
    from fastwam_online_sim_endpoint import environment
    from tcb710_sku_expert_worker import activate_target
    from tcb710_sku_sim_endpoint import telemetry
    original=read(a.plan);manifest=read(a.prepared/'data_manifest.json')
    assert digest(a.prepared/'data_manifest.json')==original['source_manifest_sha256']
    train_sources={r['source']:r for r in manifest['train']}
    forbidden={r['layout_fingerprint'] for r in manifest['val']}
    assert shutil.disk_usage(a.out.parent).free/2**30>=12+.65*original['maximum_episodes']
    a.out.mkdir(exist_ok=False)
    for d in ('episodes','logs','requests','snapshots'):(a.out/d).mkdir()
    rows=[]
    for source in original['groups']:
        path=Path(source['source_expert_episode']);frame=source['source_expert_frame']
        assert str(path) in train_sources and source['layout_fingerprint'] not in forbidden
        assert digest(path)==source['source_sha256']
        with h5py.File(path) as h:req=json.loads(h.attrs['collection_request_json'])
        assert req['split']=='train'
        cfg=load(ROOT/'configs/tcb710_native_smallstep_expert.json')
        cfg['task'].update(source_xy_world=req['initial_positions_xy_m'][req['target_sku']],target_xy_world=req['target_xy_world'])
        env=activate_target(environment(cfg),req['target_sku'])
        try:
            env.reset();configure_world(env,cfg)
            with h5py.File(path) as h:
                trace=HDF5PhysicsTrace(h['state/simulation'],h['motion_timestamp'][:]);trace.check_model(env.sim)
                trace.restore(env.sim,frame)
                errors={k:float(np.abs(np.asarray(getattr(env.data,k))-trace.data[k][frame]).max())
                        for k in ('qpos','qvel','ctrl','qacc_warmstart')}
            assert max(errors.values())==0
            objects=telemetry(env)
            assert not any(v['grasped'] for v in objects.values())
            env.robots[0].controller.reset_goal()
            provenance=dict(purpose='training_only_identifiable_three_prompt_branch',scene_request=req,
                source_expert_episode=str(path),source_expert_episode_sha256=source['source_sha256'],
                source_expert_frame=frame,restored_physics_max_errors=errors,objects=objects)
            snapshot=save_snapshot(env,a.out/'snapshots'/f'group_{source["group"]:02d}.npz',provenance)
        finally:env.close()
        for branch in source['branches']:
            sku=branch['target_sku'];name=f'branch_g{source["group"]:02d}_{sku}'
            request=copy.deepcopy(req)
            request.update(episode_id=name,target_sku=sku,instruction=branch['instruction'],
                prompt="A video recorded from a robot's point of view executing the following instruction: "+branch['instruction'],
                initial_snapshot=snapshot['path'],offline_recovery_snapshot_sha256=snapshot['sha256'],
                source_expert_episode=str(path),source_expert_episode_sha256=source['source_sha256'],source_expert_frame=frame,
                counterfactual_snapshot_group_id=snapshot['sha256']+':'+digest(ROOT/'scripts/tcb710_sku_expert_worker.py'),
                expert_recovery_kind='identifiable_approach_branch',
                recovery_initial_positions_xy_m={s:v['xyz'][:2] for s,v in objects.items()},
                # High, open train state: no shared withdrawal is necessary.
                offline_branch_decision=dict(branch='ordinary_approach_from_high_open_training_state',
                    used_only_for_offline_expert_labels=True))
            qp=a.out/'requests'/f'{name}.json';write(qp,request)
            rows.append(dict(episode_id=name,request=request,request_path=str(qp),
                episode=str(a.out/'episodes'/f'{name}.hdf5'),log=str(a.out/'logs'/f'{name}.log')))
        print('[BRANCH SNAPSHOT]',source['group'],frame,flush=True)
    write(a.out/'collection_plan.json',dict(training_only=True,requests=rows,source_plan=str(a.plan),
        source_plan_sha256=digest(a.plan),generator_sha256=digest(Path(__file__)),
        worker_sha256=digest(ROOT/'scripts/tcb710_sku_expert_worker.py')))
    def one(row):
        try:
            with Path(row['log']).open('w') as log:
                proc=subprocess.run([sys.executable,str(ROOT/'scripts/tcb710_sku_expert_worker.py'),
                    '--request',row['request_path'],'--output',row['episode']],cwd=ROOT,
                    env=dict(os.environ,MUJOCO_GL='egl',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                    stdout=log,stderr=subprocess.STDOUT,timeout=1200)
            path=Path(row['episode']);audit=read(path.with_suffix('.audit.json')) if path.with_suffix('.audit.json').exists() else {}
            return dict(row,returncode=proc.returncode,audit=audit,
                quality_pass=bool(proc.returncode==0 and audit.get('quality_pass')),
                sha256=digest(path) if path.is_file() else None)
        except Exception as exc:return dict(row,quality_pass=False,error=f'{type(exc).__name__}: {exc}')
    results=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(one,row) for row in rows]):
            result=f.result();results.append(result)
            write(a.out/'collection_progress.json',dict(completed=False,planned=len(rows),results=results))
            print('[BRANCH]',len(results),'/',len(rows),result['episode_id'],result['quality_pass'],flush=True)
    write(a.out/'collection_result.json',dict(completed=True,training_only=True,planned=len(rows),
        successful=sum(r['quality_pass'] for r in results),failed=sum(not r['quality_pass'] for r in results),results=results))


def audit(a):
    import torch
    manifest=read(a.prepared/'data_manifest.json');result=read(a.out/'collection_result.json')
    state_norm,action_norm=normalizers(read(a.prepared/'dataset_stats.json'))
    groups={}
    for r in result['results']:groups.setdefault(r['request']['counterfactual_snapshot_group_id'],[]).append(r)
    audits=[]
    for key,rows in groups.items():
        row=dict(group=key,quality_pass=all(r['quality_pass'] for r in rows),sources=[r['episode'] for r in rows])
        if not row['quality_pass']:audits.append(row);continue
        episodes=[];physics=[]
        for r in rows:
            qa=r['audit'];req=r['request']
            ep=read_native_episode(dict(source=r['episode'],frames=qa['actions'],instruction=req['instruction'],target_sku=req['target_sku']))
            episodes.append(ep)
            with h5py.File(r['episode']) as h:
                physics.append(np.concatenate([h['state/simulation/qpos'][:],h['state/simulation/qvel'][:]],axis=1))
        limit=min(len(e['actions']) for e in episodes);same=np.ones(limit,bool)
        for p in physics[1:]:same&=np.all(np.abs(p[:limit]-physics[0][:limit])<=1e-10,axis=1)
        assert same[0]
        indices=np.flatnonzero(~same);frame=int(indices[0]-1) if len(indices) else 0
        prefix=[e['actions'][np.arange(frame,frame+32).clip(max=len(e['actions'])-1)] for e in episodes]
        sep=min(float(np.linalg.norm(x[:,:3]-y[:,:3],axis=1).mean()) for x,y in itertools.combinations(prefix,2))
        imgs=[image_from_raw(e['source'],frame,manifest['image_preprocessing']) for e in episodes]
        rgb=max(float((im-imgs[0]).abs().max()) for im in imgs)
        states=max(float(np.abs(e['states'][frame]-episodes[0]['states'][frame]).max()) for e in episodes)
        clipping={}
        for field,norm in [('states',state_norm),('actions',action_norm)]:
            clipping[field]=sum(int((torch.from_numpy(e[field])*norm.scale+norm.offset).abs().gt(5).any(1).sum()) for e in episodes)
        row.update(paired_frame=frame,minimum_branch_distance_m=sep,state_max_difference=states,
            image_max_difference=rgb,normalization_clipped_rows=clipping,
            eligible=bool(sep>=.005 and states<1e-5 and rgb<.025 and not any(clipping.values())))
        audits.append(row)
    write(a.out/'identifiability_audit.json',dict(completed=True,groups=len(audits),
        eligible_groups=sum(r.get('eligible',False) for r in audits),threshold_m=.005,records=audits))
    print(json.dumps(audits,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['collect','audit'])
    p.add_argument('--plan',type=Path,default=ROOT/'runs/three_sku_p2_20261108/next_training_branch_collection_plan.json')
    p.add_argument('--prepared',type=Path,default=ROOT/'runs/three_sku_source_v4_joint_20261106/targeted_r22/prepared_refined')
    p.add_argument('--out',type=Path,default=ROOT/'runs/three_sku_continuation_20261109/branches12')
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();a.out=a.out.resolve();assert 1<=a.workers<=3
    if a.operation=='collect':collect(a)
    else:audit(a)


if __name__=='__main__':main()
