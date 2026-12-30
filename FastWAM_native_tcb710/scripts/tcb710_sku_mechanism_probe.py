#!/usr/bin/env python3
"""Controlled, training-only probes. Results are not autonomous task acceptance."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import queue
import subprocess
import threading

import h5py
import numpy as np

from tcb710_native_data import (ROOT, read, write, digest, read_native_episode,
    image_from_raw, normalizers, prepared_stats, text_context, image_from_observation)
from tcb710_native_model import load_model, checkpoint_metadata
from tcb710_native_online import Simulator, SIM_PYTHON, infer

BASE = ROOT/'runs/three_sku_source_v4_joint_20261106'
PRIOR = BASE/'targeted_r22'
DEFAULT_OUT = BASE/'mechanism_probe_v1'


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    prepared = PRIOR/'prepared_refined'
    manifest = read(prepared/'data_manifest.json')
    forbidden = {r['layout_fingerprint'] for r in manifest['val']}
    ordinary, recovery = defaultdict(list), defaultdict(list)
    for row in manifest['train']:
        assert row['layout_fingerprint'] not in forbidden
        if not row.get('offline_recovery'):
            ordinary[row['layout_fingerprint']].append(row)
        elif row.get('counterfactual_snapshot_group_id') and 'paired_recovery_frame' in row:
            recovery[row['counterfactual_snapshot_group_id']].append(row)
    groups, permutations = [], set()
    for key, rows in ordinary.items():
        with h5py.File(rows[0]['source']) as h:
            req = json.loads(h.attrs['collection_request_json'])
        permutation = tuple(sorted(req['slot_by_sku'].items()))
        if permutation in permutations:
            continue
        permutations.add(permutation)
        groups.append(dict(kind='expert_initial', group=key, frame=0, rows=rows))
        if len(permutations) == 6:
            break
    for key, rows in list(recovery.items())[:6]:
        assert len({r['paired_recovery_frame'] for r in rows}) == 1
        groups.append(dict(kind='policy_recovery', group=key,
                           frame=rows[0]['paired_recovery_frame'], rows=rows))
    assert len(groups) == 12 and len(permutations) == 6
    for group in groups:
        assert len(group['rows']) == 3 and len({r['target_sku'] for r in group['rows']}) == 3
    # Existing exact physical states: 3 SKUs x 3 slots x 2 closure stages.
    controls = read(PRIOR/'closure18/collection_plan.json')['requests']
    assert len(controls) == 18
    for case in controls:
        req = case['request']
        assert req['split'] == 'train' and req['layout_fingerprint'] not in forbidden
        assert digest(req['initial_snapshot']) == req['offline_recovery_snapshot_sha256']
        assert req['source_expert_episode'] in {r['source'] for r in manifest['train']}
    checkpoints = dict(r21=str(BASE/'train_r21_original_fm/step_001000.pt'),
                       r25=str(PRIOR/'train_r25_transitions/step_000400.pt'))
    plan = dict(kind='mechanism_diagnostic_training_only_not_acceptance',
        prepared=str(prepared), manifest_sha256=digest(prepared/'data_manifest.json'),
        stats_sha256=manifest['stats_sha256'], checkpoints=checkpoints,
        checkpoint_sha256={k:digest(v) for k,v in checkpoints.items()},
        prompt_groups=groups, noise_seeds=[20261106071, 20261106072],
        control_cases=controls, control_steps=192, model_chunk_steps=16,
        denoise_steps=20, new_training=False, new_demonstration_collection=False,
        source_hashes={p.name:digest(p) for p in (Path(__file__),ROOT/'scripts/tcb710_sku_mechanism_sim.py')})
    write(out/'plan.json', plan)
    print('Prepared 12 paired prompt states and 18 physical control states.', flush=True)


def prompts(out, tag):
    plan = read(out/'plan.json')
    prepared = Path(plan['prepared'])
    assert digest(prepared/'data_manifest.json') == plan['manifest_sha256']
    assert digest(plan['checkpoints'][tag]) == plan['checkpoint_sha256'][tag]
    model = load_model(Path(plan['checkpoints'][tag]))
    stats = prepared_stats(prepared)
    state_norm, action_norm = normalizers(stats)
    records = []
    for number, group in enumerate(plan['prompt_groups']):
        rows = [read_native_episode(r) for r in group['rows']]
        frame = group['frame']
        anchor = rows[0]
        image = image_from_raw(anchor['source'], frame, stats.get('image_preprocessing'))
        state = anchor['states'][frame]
        # Pass the SAME tensor/state to all prompts, while verifying paired labels.
        state_diff, rgb_diff = 0., 0.
        for row in rows[1:]:
            state_diff = max(state_diff,float(np.max(np.abs(row['states'][frame]-state))))
            alt = image_from_raw(row['source'], frame, stats.get('image_preprocessing'))
            rgb_diff = max(rgb_diff,float((alt-image).abs().max()))
        assert state_diff < 1e-5 and rgb_diff < .025, (state_diff, rgb_diff)
        targets = {r['target_sku']:r['actions'][np.arange(frame,frame+32).clip(max=len(r['actions'])-1)] for r in rows}
        predictions = {}
        for row in rows:
            for seed in plan['noise_seeds']:
                predictions[row['target_sku'],seed] = infer(model,image,state,state_norm,action_norm,
                    text_context(row['instruction']),seed,plan['denoise_steps'],True)
        prompt_dist = [float(np.linalg.norm(predictions[a,s][:,:3]-predictions[b,s][:,:3],axis=1).mean())
                       for a,b in itertools.combinations(targets,2) for s in plan['noise_seeds']]
        noise_dist = [float(np.linalg.norm(predictions[a,plan['noise_seeds'][0]][:,:3]-
                       predictions[a,plan['noise_seeds'][1]][:,:3],axis=1).mean()) for a in targets]
        for (sku,seed), pred in predictions.items():
            distances = {k:float(np.linalg.norm(pred[:,:3]-v[:,:3],axis=1).mean()) for k,v in targets.items()}
            records.append(dict(group_index=number,group=group['group'],kind=group['kind'],target_sku=sku,seed=seed,
                closest_expert=min(distances,key=distances.get), distances_m=distances,
                prediction=pred.tolist(), expert_action=targets[sku].tolist(), state8=state.tolist(),
                input_image_sha256=hashlib.sha256(image.numpy().tobytes()).hexdigest(),
                paired_state_max_difference=state_diff,paired_image_max_difference=rgb_diff,
                prompt_distance_mean_m=float(np.mean(prompt_dist)),noise_distance_mean_m=float(np.mean(noise_dist))))
        write(out/f'prompts_{tag}.json',dict(completed=False,records=records))
        print('[PROMPT]',tag,number+1,group['kind'],sum(r['target_sku']==r['closest_expert'] for r in records[-6:]),'/6',flush=True)
    summary = {}
    for kind in ('expert_initial','policy_recovery'):
        selected=[r for r in records if r['kind']==kind]
        summary[kind]=dict(trials=len(selected),correct=sum(r['target_sku']==r['closest_expert'] for r in selected),
            by_sku={s:dict(trials=sum(r['target_sku']==s for r in selected),
                correct=sum(r['target_sku']==s and r['closest_expert']==s for r in selected)) for s in targets},
            prompt_distance_mean_m=float(np.mean([r['prompt_distance_mean_m'] for r in selected])),
            noise_distance_mean_m=float(np.mean([r['noise_distance_mean_m'] for r in selected])))
    write(out/f'prompts_{tag}.json',dict(completed=True,kind='paired_full_denoising_not_closed_loop',
        checkpoint=plan['checkpoints'][tag],checkpoint_sha256=plan['checkpoint_sha256'][tag],summary=summary,records=records))
    print(json.dumps(summary),flush=True)


class ProbeSimulator(Simulator):
    def __init__(self,out,case,steps):
        out.mkdir(parents=True,exist_ok=False)
        self.log=(out/'simulator_stdout.log').open('w')
        self.errors=(out/'simulator_stderr.log').open('w')
        write(out/'case.json',case)
        import os
        self.proc=subprocess.Popen([str(SIM_PYTHON),str(ROOT/'scripts/tcb710_sku_mechanism_sim.py'),
            '--case',str(out/'case.json'),'--out',str(out/'frames'),'--max-steps',str(steps)],
            cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.errors,text=True,bufsize=1,
            env=dict(os.environ,MUJOCO_GL='egl',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        self.responses=queue.Queue()
        self.reader=threading.Thread(target=self._read,daemon=True)
        self.reader.start()

    def observe(self):
        self.proc.stdin.write('{"op":"observe"}\n')
        self.proc.stdin.flush()
        return self.receive()['observation']


def controls(out,mode,limit):
    plan=read(out/'plan.json')
    model=None
    checkpoint_tag=plan.get('control_checkpoint_tag','r25')
    if mode=='model':
        assert digest(plan['checkpoints'][checkpoint_tag])==plan['checkpoint_sha256'][checkpoint_tag]
        model=load_model(Path(plan['checkpoints'][checkpoint_tag]))
        state_norm,action_norm=normalizers(prepared_stats(Path(plan['prepared'])))
    results=[]
    directory=out/f'controls_{mode}'
    directory.mkdir(exist_ok=False)
    for number,case in enumerate(plan['control_cases'][:limit]):
        req=case['request'];sku=req['target_sku'];path=directory/case['episode_id']
        sim=ProbeSimulator(path,case,plan['control_steps'])
        observations=[];collision=False;error=None
        try:
            initial=sim.receive();obs=initial['initial'];restore=initial['restore']
            z0={k:v['xyz'][2] for k,v in obs['objects'].items()}
            anchor=np.array(obs['ik_reference7'],float)
            with h5py.File(req['source_expert_episode']) as h:
                import sys
                from tcb710_native_data import SIM
                sys.path.insert(0,str(SIM))
                from autoarm.fastwam_action_contract import read_target_actions
                expert=read_target_actions(h)
            rng=np.random.default_rng(20261106073)
            pred=None
            with (path/'actions.jsonl').open('w') as log:
                for step in range(plan['control_steps']):
                    if mode=='expert':
                        action=np.asarray(expert[min(req['source_expert_frame']+step,len(expert)-1)],float)
                    elif mode=='mechanical':
                        # DIAGNOSTIC ONLY: hold measured pose, close slowly, lift 64mm.
                        action=anchor.copy()
                        action[:6]=initial['initial']['eef_state8'][:6]
                        action[6]=min(1.,anchor[6]+(1.-anchor[6])*min((step+1)/64.,1.))
                        action[2]+=min(max(step-95,0),64)*.001
                    else:
                        if step%plan['model_chunk_steps']==0:
                            if step:obs=sim.observe()
                            pred=infer(model,image_from_observation(obs['images']),obs['eef_state8'],state_norm,
                                action_norm,text_context(req['instruction']),int(rng.integers(0,2**31-1)),20,True)
                        action=pred[step%plan['model_chunk_steps']].astype(float)
                    action[6]=np.clip(action[6],-1,1)
                    response=sim.step(action);obs=response['observation']
                    collision|=bool(response['collision'])
                    record=dict(step=step+1,action_sent=action.tolist(),adapter=response['adapter'],
                        measured_state8=obs['eef_state8'],objects=obs['objects'],collision=collision)
                    observations.append(record);log.write(json.dumps(record)+'\n')
                    if collision:break
            objects=[r['objects'][sku] for r in observations]
            lift=[r['xyz'][2]-z0[sku] for r in objects]
            grasp=[bool(r['grasped']) for r in objects]
            longest=current=0
            for contact in grasp:
                current=current+1 if contact else 0;longest=max(longest,current)
            wrong=any(obj['grasped'] and obj['xyz'][2]-z0[k]>=.01
                      for r in observations for k,obj in r['objects'].items() if k!=sku)
            sustained=any(all(grasp[i:i+20]) and min(lift[i:i+20])>=.04 for i in range(max(0,len(grasp)-19)))
            result=dict(case=case['episode_id'],target_sku=sku,stage=req['grasp_continuation_provenance']['stage'],
                slot=req['slot_by_sku'][sku],steps=len(observations),restore=restore,collision=collision,wrong_pickup=wrong,
                max_lift_m=max(lift,default=0.),grasp_frames=sum(grasp),longest_contact_run=longest,
                sustained_lift=bool(sustained and not collision and not wrong),
                final_gripper_angle_rad=obs['eef_state8'][6])
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}'
            result=dict(case=case['episode_id'],target_sku=sku,error=error,sustained_lift=False)
        finally:
            sim.close()
        results.append(result)
        write(directory/'summary.json',dict(completed=False,mode=mode,results=results))
        print('[CONTROL]',mode,number+1,sku,result.get('max_lift_m'),result.get('sustained_lift'),error,flush=True)
        if error:raise RuntimeError(error+'; see '+str(path/'simulator_stderr.log'))
    summary={s:dict(trials=sum(r['target_sku']==s for r in results),
        sustained_lifts=sum(r['target_sku']==s and r['sustained_lift'] for r in results),
        collisions=sum(r['target_sku']==s and r['collision'] for r in results)) for s in sorted({r['target_sku'] for r in results})}
    write(directory/'summary.json',dict(completed=True,kind='restored_training_state_diagnostic_not_task_acceptance',
        mode=mode,checkpoint=plan['checkpoints'][checkpoint_tag] if model is not None else None,
        summary=summary,results=results))
    print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['prepare','prompts','controls'])
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--checkpoint-tag',choices=['r21','r25','m0'],default='r25')
    p.add_argument('--mode',choices=['expert','model','mechanical'],default='expert')
    p.add_argument('--limit',type=int,default=18)
    args=p.parse_args();out=args.out.resolve()
    if args.operation=='prepare':prepare(out)
    elif args.operation=='prompts':prompts(out,args.checkpoint_tag)
    else:controls(out,args.mode,args.limit)


if __name__=='__main__':
    main()
