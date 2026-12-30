#!/usr/bin/env python3
"""Collect training-only expert continuations from actual multi-SKU policy states."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

from tcb710_native_data import ROOT,digest,read,write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rollouts',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--spec',type=Path,default=ROOT/'configs/experiments/tcb710_three_sku_source_v4.json')
    p.add_argument('--max-per-trial',type=int,default=2)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--kind',choices=('pregrasp','carry'),default='pregrasp')
    p.add_argument('--allow-target-motion',action='store_true',
                   help='For pregrasp corrections, permit a displaced target while keeping all distractors stationary')
    p.add_argument('--selection',choices=('default','spread','near-grasp','local-target'),default='default',
                   help='local-target retains only near-target states eligible for the existing local expert branch')
    p.add_argument('--failed-only',action='store_true',
                   help='Collect only completed unsuccessful training trials; all trials remain in evaluation records')
    p.add_argument('--state-aware-branches',action='store_true',
                   help='Offline only: continue local alignment near the instructed target; withdraw for a different target')
    p.add_argument('--counterfactual-prompts',action='store_true',
                   help='Branch every unchanged, ungrasped physical state into all three target instructions')
    p.add_argument('--max-state-groups',type=int)
    p.add_argument('--snapshot-selection-plan',type=Path,
                   help='Optional audited whitelist of training snapshot SHA256s; does not change expert or QA')
    p.add_argument('--reserve-gib',type=float,default=30.,help='Free-space reserve after conservative collection size estimate')
    a=p.parse_args()
    assert a.max_per_trial>0 and 1<=a.workers<=4
    assert not a.counterfactual_prompts or (a.kind=='pregrasp' and not a.allow_target_motion)
    assert a.max_state_groups is None or (a.counterfactual_prompts and a.max_state_groups>0)
    spec=read(a.spec)
    selected_hashes=None
    if a.snapshot_selection_plan:
        selection=read(a.snapshot_selection_plan)
        assert selection['training_only'] and selection['format']=='training_snapshot_whitelist_v1'
        assert Path(selection['rollouts']).resolve()==a.rollouts.resolve()
        selected_hashes={r['snapshot_sha256'] for r in selection['entries']}
        assert len(selected_hashes)==len(selection['entries'])>0
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'episodes').mkdir();(a.out/'logs').mkdir();(a.out/'requests').mkdir()
    plan=[];skipped=[]
    for path in sorted(a.rollouts.glob('case_*/recovery_snapshots.json')):
        request=read(path.parent/'scene_request.json')
        assert request['split']=='train'
        if a.failed_only:
            summary=read(path.parent/'rollout_summary.json')
            assert summary['status']!='running'
            if summary['grasp_and_place_verified']:
                skipped.append(str(path.parent))
                continue
        action_rows=[json.loads(line) for line in (path.parent/'actions.jsonl').read_text().splitlines()]
        candidates=[]
        for snapshot in read(path):
            if selected_hashes is not None and snapshot['sha256'] not in selected_hashes:continue
            assert digest(snapshot['path'])==snapshot['sha256']
            provenance=snapshot['provenance']
            assert provenance['scene_request']['split']=='train'
            assert request['layout_version']==spec['scene_design']['layout_version']
            assert request['instruction']==spec['instruction_by_sku'][request['target_sku']]
            objects=provenance['objects']
            target=request['target_sku']
            if a.kind=='carry':
                if not objects[target]['grasped']:continue
                if any(r['grasped'] for sku,r in objects.items() if sku!=target):continue
            elif any(r['grasped'] for r in objects.values()):continue
            if objects[target]['in_basket']:continue
            if any(np.linalg.norm(np.asarray(r['xyz'][:2])-request['initial_positions_xy_m'][sku])>.0008
                   for sku,r in objects.items()
                   if sku!=target or not (a.kind=='carry' or a.allow_target_motion)):continue
            state=np.asarray(action_rows[provenance['policy_control_step']-1]['measured_state8'])
            if a.selection=='near-grasp' and (state[2]>.90 or
                    min(np.linalg.norm(state[:2]-r['xyz'][:2]) for r in objects.values())>.035):
                continue
            if a.selection=='local-target':
                xyz=np.asarray(objects[target]['xyz'])
                half_z=float(spec['scene_design']['object_sizes_xyz_m'][target][2])/2
                grasp_z=float(xyz[2])+max(0.,half_z+.010-(.143-.097))
                if (np.linalg.norm(state[:2]-xyz[:2])>.025
                        or not grasp_z-.004<=state[2]<=grasp_z+.070):
                    continue
            candidates.append(snapshot)
        # Later off-trajectory states are preferred, but each physical state
        # belongs to its original training group and never enters validation.
        selected = candidates[:a.max_per_trial] if a.kind=='carry' else candidates[-a.max_per_trial:]
        if a.selection=='spread' and len(candidates)>a.max_per_trial:
            selected=[candidates[i] for i in np.linspace(0,len(candidates)-1,a.max_per_trial,dtype=int)]
        for snapshot in selected:
            step=snapshot['provenance']['policy_control_step']
            name=f'{path.parent.name}_recovery_{step:04d}'
            req=dict(request,episode_id=name,initial_snapshot=snapshot['path'],
                     source_policy_rollout=str(path.parent.resolve()),source_policy_action_sha256=digest(path.parent/'actions.jsonl'),
                     offline_recovery_snapshot_sha256=snapshot['sha256'])
            if a.kind=='carry' or a.allow_target_motion:
                if action_rows is None:
                    action_rows=[json.loads(line) for line in (path.parent/'actions.jsonl').read_text().splitlines()]
                assert action_rows[step-1]['frame']==step
                req.update(original_target_z_m=action_rows[0]['objects'][target]['xyz'][2],
                    recovery_initial_positions_xy_m={sku:r['xyz'][:2] for sku,r in snapshot['provenance']['objects'].items()})
            if a.kind=='carry':
                req.update(expert_recovery_kind='carry',initial_policy_context=dict(recovery_kind='carry',
                        measured_history8=[action_rows[step-1]['measured_state8']],
                        controller_reference=snapshot['controller_reference']))
            req.pop('save_recovery_snapshots',None)
            req.pop('record_native',None)
            for intended in spec['skus'] if a.counterfactual_prompts else [target]:
                branch=dict(req)
                branch_name=name
                if a.counterfactual_prompts:
                    branch_name=f'{name}_as_{intended}'
                    instruction=spec['instruction_by_sku'][intended]
                    branch.update(episode_id=branch_name,target_sku=intended,instruction=instruction,
                        prompt=spec['text_template'].format(instruction=instruction),
                        source_policy_target_sku=target,
                        source_policy_instruction=request.get('policy_instruction',request['instruction']),
                        counterfactual_snapshot_group_id=snapshot['sha256']+':'+digest(ROOT/'scripts/tcb710_sku_expert_worker.py'))
                    branch.pop('policy_instruction',None)
                if a.state_aware_branches and a.kind=='pregrasp':
                    state=np.asarray(action_rows[step-1]['measured_state8'])
                    xyz=np.asarray(snapshot['provenance']['objects'][intended]['xyz'])
                    half_z=float(spec['scene_design']['object_sizes_xyz_m'][intended][2])/2
                    grasp_z=float(xyz[2])+max(0.,half_z+.010-(.143-.097))
                    xy_distance=float(np.linalg.norm(state[:2]-xyz[:2]))
                    local=xy_distance<=.025 and grasp_z-.004<=state[2]<=grasp_z+.070
                    branch.update(expert_start_at_grasp=bool(local),
                        expert_local_grasp_continuation=bool(local),
                        expert_clearance_before_approach=bool(not local and state[2]<.93),
                        offline_branch_decision=dict(measured_state8=state.tolist(),target_xyz=xyz.tolist(),
                            target_grasp_z_m=grasp_z,xy_distance_m=xy_distance,
                            branch='local_align_close_lift' if local else 'withdraw_and_approach' if state[2]<.93 else 'approach',
                            used_only_for_offline_expert_labels=True))
                request_path=a.out/'requests'/f'{branch_name}.json'
                write(request_path,branch)
                plan.append(dict(episode_id=branch_name,request=branch,request_path=str(request_path),
                    episode=str(a.out/'episodes'/f'{branch_name}.hdf5'),log=str(a.out/'logs'/f'{branch_name}.log')))
        if not candidates:skipped.append(str(path.parent))
    assert plan,'No valid training snapshots'
    if selected_hashes is not None:
        assert {r['request']['offline_recovery_snapshot_sha256'] for r in plan}==selected_hashes
    if a.max_state_groups:
        groups={}
        for row in plan:
            groups.setdefault(row['request']['counterfactual_snapshot_group_id'],[]).append(row)
        keys=list(groups)
        if len(keys)>a.max_state_groups:
            keys=[keys[i] for i in np.linspace(0,len(keys)-1,a.max_state_groups,dtype=int)]
        plan=[row for key in keys for row in groups[key]]
    assert a.reserve_gib>=12
    assert shutil.disk_usage(a.out).free/2**30 > a.reserve_gib+.6*len(plan)
    write(a.out/'collection_plan.json',dict(training_only=True,recovery_kind=a.kind,
          counterfactual_prompts=a.counterfactual_prompts,validation_added=0,requests=plan,
          skipped_trials=skipped,source_rollout_plan_sha256=digest(a.rollouts/'benchmark_plan.json'),
          spec=str(a.spec.resolve()),spec_sha256=digest(a.spec),state_aware_branches=a.state_aware_branches,
          failed_only=a.failed_only,
          worker_sha256=digest(ROOT/'scripts/tcb710_sku_expert_worker.py')))
    if a.snapshot_selection_plan:
        registered=read(a.out/'collection_plan.json')
        registered.update(snapshot_selection_plan=str(a.snapshot_selection_plan.resolve()),
            snapshot_selection_plan_sha256=digest(a.snapshot_selection_plan),
            only_whitelisted_training_snapshots=True)
        write(a.out/'collection_plan.json',registered)

    def one(row):
        with Path(row['log']).open('w') as log:
            result=subprocess.run([sys.executable,str(ROOT/'scripts/tcb710_sku_expert_worker.py'),
                '--request',row['request_path'],'--output',row['episode']],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        audit_path=Path(row['episode']).with_suffix('.audit.json')
        audit=read(audit_path) if audit_path.exists() else {}
        return dict(row,returncode=result.returncode,quality_pass=bool(result.returncode==0 and audit.get('quality_pass')),
                    audit=audit,sha256=digest(row['episode']) if Path(row['episode']).is_file() else None)
    results=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        pending=[pool.submit(one,r) for r in plan]
        for future in as_completed(pending):
            row=future.result();results.append(row)
            write(a.out/'collection_progress.json',dict(completed=False,planned=len(plan),results=results))
            print('[SKU RECOVERY]',len(results),'/',len(plan),row['episode_id'],row['quality_pass'],flush=True)
    proof=dict(completed=True,training_only=True,planned=len(plan),successful=sum(r['quality_pass'] for r in results),
               failed=sum(not r['quality_pass'] for r in results),results=results)
    write(a.out/'collection_result.json',proof)
    print('[RECOVERIES DONE]',proof['successful'],'/',len(plan),flush=True)


if __name__=='__main__':
    main()
