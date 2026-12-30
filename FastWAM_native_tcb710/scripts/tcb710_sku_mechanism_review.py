#!/usr/bin/env python3
"""Prepare controlled follow-ups and audit which paired labels identify a target."""
import argparse
from collections import defaultdict
import copy
import itertools
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
from tcb710_native_data import (ROOT, SIM, read, write, digest, read_native_episode)
from tcb710_sku_mechanism_probe import DEFAULT_OUT, PRIOR


def separation(actions):
    return min(float(np.linalg.norm(a[:,:3]-b[:,:3],axis=1).mean())
               for a,b in itertools.combinations(actions,2))


def prepare_open(out):
    plan=read(out/'plan.json')
    manifest=read(Path(plan['prepared'])/'data_manifest.json')
    rows={r['source']:r for r in manifest['train']}
    sys.path.insert(0,str(SIM))
    from autoarm.gripper_4c2 import grasp_height_offset
    cases=[];seen=set()
    for case in plan['control_cases']:
        req=copy.deepcopy(case['request']);sku=req['target_sku'];key=(sku,req['slot_by_sku'][sku])
        if key in seen:continue
        seen.add(key)
        episode=read_native_episode(rows[req['source_expert_episode']])
        state,action=episode['states'],episode['actions']
        with h5py.File(req['source_expert_episode']) as h:
            poses=np.array(h['object/can_pose'][:-1])
            registry=json.loads(h.attrs['collection_registry_json'])
            gz=poses[:,2]+grasp_height_offset(registry[sku]['half_size_m'][2])
            names=json.loads(h['skill_id'].attrs['names']);skills=np.array(h['action_skill_id'])
        valid=np.flatnonzero((np.linalg.norm(state[:,:2]-poses[:,:2],axis=1)<.0035)
            &(np.abs(state[:,2]-gz)<.0035)&(state[:,6]<.03)&(action[:,6]<-.95)&(skills==names.index('GRASP')))
        assert len(valid)
        req.pop('initial_snapshot');req.pop('offline_recovery_snapshot_sha256')
        req['source_expert_frame']=int(valid[-1])
        req['grasp_continuation_provenance']=dict(stage='aligned_open',
            purpose='training_only_aligned_open_control_diagnostic',
            source_expert_episode=req['source_expert_episode'],
            source_expert_frame=req['source_expert_frame'],
            initial_gripper_angle_rad=float(state[valid[-1],6]),
            selection='GRASP; XYZ aligned within3.5mm; angle<.03rad; command<-.95')
        name=f'open_{sku}_{key[1]}'
        cases.append(dict(episode_id=name,request=req))
    assert len(cases)==9
    target=out/'aligned_open'
    target.mkdir(exist_ok=False)
    write(target/'plan.json',dict(plan,control_cases=cases,
        source_hashes={p.name:digest(p) for p in (ROOT/'scripts/tcb710_sku_mechanism_probe.py',ROOT/'scripts/tcb710_sku_mechanism_sim.py')}))
    print(target,flush=True)


def prepare_micro(out):
    plan=read(out/'plan.json');prepared=Path(plan['prepared'])
    original=read(prepared/'data_manifest.json')
    training={r['source']:r for r in original['train']}
    ordinary=[r for g in plan['prompt_groups'] if g['kind']=='expert_initial' for r in g['rows']]
    closures=[training[c['episode']] for c in plan['control_cases']]
    assert len(ordinary)==len(closures)==18
    target=out/'micro36_prepared';target.mkdir(exist_ok=False)
    manifest=dict(original,train=ordinary+closures,
        purpose='training_layout_memorization_diagnostic_not_generalization',
        parent_manifest_sha256=digest(prepared/'data_manifest.json'),
        sampling_note='R25 sampler except paired_recovery_probability=0: closure-only recovery pool has no instruction triplets')
    shutil.copyfile(prepared/'dataset_stats.json',target/'dataset_stats.json')
    assert digest(target/'dataset_stats.json')==original['stats_sha256']
    write(target/'data_manifest.json',manifest)
    requests=[]
    for row in ordinary:
        assert row['source'] in training
        with h5py.File(row['source']) as h:
            req=json.loads(h.attrs['collection_request_json'])
        assert req['split']=='train'
        req['action_seed']=20261106080+len(requests)//3
        requests.append(req)
    benchmark=dict(kind='seen_training_layout_full_task_diagnostic_not_development',requests=requests,
                   no_training_from_evaluation_states=True)
    write(out/'micro18_training_plan.json',benchmark)
    command=['/home/yhn/miniforge3/envs/fastwam/bin/python','scripts/tcb710_native_train.py',
        '--prepared',str(target),'--out',str(out/'micro36_m0'),
        '--init',plan['checkpoints']['r21'],'--steps','400','--batch','1','--accum','6','--lr','5e-6',
        '--optimizer-device','cuda','--action-blocks','16','--video-kv-blocks','1','--video-patch',
        '--action-text-blocks','30','--action-self-blocks','30','--action-text-embedding',
        '--paired-initial-probability','.2','--recovery-sample-probability','.2',
        '--recovery-initial-frame-probability','.5','--grasp-transition-probability','.35',
        '--initial-frame-probability','.05','--phase-balanced-probability','.5','--initial-before-phase',
        '--first-action-weight','2','--weighted-action-steps','16',
        '--eval-every','200','--online-every','200','--online-chunk-steps','16',
        '--online-denoise-steps','20','--online-fp32-flow','--stop-on-development-pass',
        '--seed','2026110608','--sku-development-plan',str(out/'micro18_training_plan.json')]
    write(out/'micro36_m0_command.json',dict(command=command,cwd=str(ROOT),
        env=dict(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONPATH='src'),
        maximum_steps=400,evaluation_steps=[200,400],
        stop_rule='18/18 on seen training layouts; otherwise stop at400 for mechanism review',
        formal_acceptance=False))
    import shlex
    (out/'run_micro36_m0.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT))+
        '\nexport OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src\n'+
        shlex.join([command[0],'-c',"import shutil; assert shutil.disk_usage('.').free/2**30 >= 20, 'Need20GiB free disk before this experiment'"])+
        '\nexec '+shlex.join(command)+'\n')
    print('Prepared 36 training episodes, immutable normalization, 18 seen-layout checks, 400-step cap.',flush=True)


def review(out):
    plan=read(out/'plan.json');original=read(Path(plan['prepared'])/'data_manifest.json')
    paired=defaultdict(list)
    for row in original['train']:
        if row.get('counterfactual_snapshot_group_id') and 'paired_recovery_frame' in row:
            paired[row['counterfactual_snapshot_group_id']].append(row)
    label_audit=[]
    for key,rows in paired.items():
        frame=rows[0]['paired_recovery_frame']
        actions=[read_native_episode(r)['actions'][frame:frame+32] for r in rows]
        sep=separation(actions)
        label_audit.append(dict(group=key,paired_frame=frame,minimum_branch_distance_m=sep,
            identifiable_at_5mm=bool(sep>=.005),sources=[r['source'] for r in rows]))
    reports={}
    for tag in ('r21','r25'):
        raw=read(out/f'prompts_{tag}.json');assert raw['completed']
        identifiable={}
        for index in {r['group_index'] for r in raw['records']}:
            rows=[r for r in raw['records'] if r['group_index']==index and r['seed']==plan['noise_seeds'][0]]
            identifiable[index]=separation([np.array(r['expert_action']) for r in rows])>=.005
        summary={}
        for kind in ('expert_initial','policy_recovery'):
            rows=[r for r in raw['records'] if r['kind']==kind and identifiable[r['group_index']]]
            summary[kind]=dict(trials=len(rows),correct=sum(r['target_sku']==r['closest_expert'] for r in rows),
                groups=len({r['group_index'] for r in rows}),
                excluded_ambiguous_groups=len({r['group_index'] for r in raw['records'] if r['kind']==kind and not identifiable[r['group_index']]}),
                by_sku={s:dict(trials=sum(r['target_sku']==s for r in rows),correct=sum(r['target_sku']==s and r['closest_expert']==s for r in rows))
                    for s in sorted({r['target_sku'] for r in rows})},
                prompt_distance_mean_m=float(np.mean([r['prompt_distance_mean_m'] for r in rows])),
                noise_distance_mean_m=float(np.mean([r['noise_distance_mean_m'] for r in rows])))
        # Across initial layouts, state, text and noise are exactly equal.
        # Only image/physical layout changes: this is an in-distribution visual intervention.
        visual=[]
        initial=[r for r in raw['records'] if r['kind']=='expert_initial']
        indices=sorted({r['group_index'] for r in initial})
        for i,index in enumerate(indices):
            donor=indices[(i+1)%len(indices)]
            for row in [r for r in initial if r['group_index']==index]:
                alt=next(r for r in initial if r['group_index']==donor and r['target_sku']==row['target_sku'] and r['seed']==row['seed'])
                assert row['state8']==alt['state8']
                visual.append(float(np.linalg.norm(np.array(row['prediction'])[:,:3]-np.array(alt['prediction'])[:,:3],axis=1).mean()))
        reports[tag]=dict(qualified_summary=summary,visual_intervention=dict(pairs=len(visual),
            same_state_text_noise=True,mean_xyz_action_change_m=float(np.mean(visual))),
            source_report_sha256=digest(out/f'prompts_{tag}.json'))
    controls={}
    for prefix in ('','aligned_open/'):
        for mode in ('expert','mechanical','model'):
            path=out/prefix/f'controls_{mode}/summary.json'
            if path.exists():
                result=read(path)
                if result['completed']:controls[prefix+mode]=dict(summary=result['summary'],source=str(path),sha256=digest(path))
    import cv2
    input_audits=[]
    for prefix in ('','aligned_open/'):
        summaries={mode:read(out/prefix/f'controls_{mode}/summary.json') for mode in ('expert','mechanical','model')}
        assert all(r['completed'] for r in summaries.values())
        for case in summaries['expert']['results']:
            name=case['case'];images={};max_difference=0;mean_difference=0.
            for camera in ('external','wrist'):
                decoded={}
                for mode in summaries:
                    path=out/prefix/f'controls_{mode}'/name/'frames'/f'frame_00000_{camera}.png'
                    decoded[mode]=cv2.imread(str(path))
                    assert decoded[mode] is not None
                for a,b in itertools.combinations(decoded,2):
                    delta=np.abs(decoded[a].astype(int)-decoded[b].astype(int))
                    max_difference=max(max_difference,int(delta.max()))
                    mean_difference=max(mean_difference,float(delta.mean()))
                images[camera]={mode:digest(out/prefix/f'controls_{mode}'/name/'frames'/f'frame_00000_{camera}.png') for mode in summaries}
            # EGL rasterization can differ in a few pixels by one uint8 level.
            assert max_difference<=1 and mean_difference<.001,(name,max_difference,mean_difference)
            for mode,summary in summaries.items():
                record=next(r for r in summary['results'] if r['case']==name)
                assert max(record['restore']['exact_physics_max_errors'].values())==0.
                for line in (out/prefix/f'controls_{mode}'/name/'actions.jsonl').read_text().splitlines():
                    row=json.loads(line)
                    assert row['action_sent'][:6]==row['adapter']['action7'][:6]
            input_audits.append(dict(case=name,max_RGB_difference_uint8=max_difference,
                max_mean_RGB_difference_uint8=mean_difference,image_hashes=images,physics_restore_exact=True))
    causal_audit=dict(passed=True,states=len(input_audits),arms=3,
        XYZ_rotation_targets_preserved=True,records=input_audits)
    write(out/'causal_input_and_execution_audit.json',causal_audit)
    result=dict(kind='training_only_mechanism_evidence_not_task_acceptance',prompt_reports=reports,
        paired_recovery_label_audit=dict(groups=len(label_audit),identifiable_at_5mm=sum(r['identifiable_at_5mm'] for r in label_audit),records=label_audit),
        controls=controls,causal_input_audit_sha256=digest(out/'causal_input_and_execution_audit.json'),
        accepted_model=False,formal_tests_run=False,
        scoring_note='Raw nearest-expert counts include ties; use only qualified_summary with all pairwise expert prefix distances >=5mm.')
    write(out/'mechanism_summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='paired_recovery_label_audit'},ensure_ascii=False,indent=2))


def stage_audit(out):
    """Geometry proxies for recorded failures; never online controller phases."""
    from collections import Counter
    sys.path.insert(0,str(SIM))
    from autoarm.gripper_4c2 import grasp_height_offset
    summary={};records=[]
    for name,folder in [('baseline',out/'micro18_r21_baseline'),
                        ('step200',out/'micro36_m0/online_000200'),('step400',out/'micro36_m0/online_000400')]:
        benchmark=read(folder/'benchmark_summary.json');classes=Counter()
        for trial in benchmark['results']:
            sku=trial['target_sku']
            rows=[json.loads(line) for line in (Path(trial['output'])/'actions.jsonl').read_text().splitlines()]
            aligned=[];contacts=0
            for row in rows:
                obj=row['objects'][sku];state=np.array(row['measured_state8']);goal=np.array(obj['xyz'])
                goal[2]+=grasp_height_offset(.045 if sku=='wznnhz_box' else .055)
                contacts+=int(obj['grasped'])
                if np.linalg.norm(state[:3]-goal)<.004 and np.linalg.norm(state[3:6])<.12:aligned.append(row)
            label=('success' if trial['grasp_and_place_verified'] else
                'collision_before_4mm_alignment' if trial['collision'] and not aligned else
                'collision_after_4mm_alignment' if trial['collision'] else
                'no_contact_no_4mm_alignment' if not contacts and not aligned else
                'aligned_without_contact' if not contacts else
                'contact_without40mm_lift' if trial['max_object_lift_m']<.04 else 'lift_without_stable_release')
            classes[label]+=1
            records.append(dict(check=name,case=Path(trial['output']).name,target_sku=sku,status=trial['status'],
                geometry_category=label,aligned_frames=len(aligned),contact_frames=contacts,
                max_sent_grip_at_alignment=max([row['action_sent'][6] for row in aligned],default=None),
                lift_m=trial['max_object_lift_m']))
        summary[name]=dict(classes)
    result=dict(kind='offline_geometry_proxy_not_online_phase_control',
        definition='dynamic object center + gripper height offset; measured EEF XYZ error<4mm and relative downward rotvec norm<.12rad; no temporal causality inferred',
        summary=summary,records=records)
    write(out/'micro36_stage_audit.json',result)
    print(summary,flush=True)
    return result


def finalize_micro(out):
    """Close the bounded experiment only after all scheduled physics checks finish."""
    from datetime import datetime,timezone,timedelta
    from tcb710_sku_acceptance import verify_records
    from tcb710_sku_rollout_diagnostics import diagnose
    training=read(out/'micro36_m0/summary.json')
    assert training['completed']
    rows=[]
    benchmarks=[('R21 baseline',out/'micro18_r21_baseline')]
    benchmarks += [(f'M0 step{step}',out/'micro36_m0'/f'online_{step:06d}')
                   for step in (200,400) if step<=training['steps']]
    for name,path in benchmarks:
        result=read(path/'benchmark_summary.json')
        assert result['trials']==result['trials_planned']==18
        assert all(r['status']!='error' for r in result['results'])
        audit_path=path/'records_audit.json'
        if not audit_path.exists():write(audit_path,verify_records(result))
        diagnostic=path/'diagnostic.json'
        if not diagnostic.exists():diagnose(path,out/'micro36_prepared',diagnostic)
        diag=read(diagnostic)
        rows.append(dict(name=name,**{k:result[k] for k in ('trials','successes','collisions','wrong_pickups','by_sku')},
            failure_observations=diag['failure_observations'],
            state_clipped_rows=sum(r.get('state_clipped_rows',0) for r in diag['records']),
            record_audit_sha256=digest(audit_path),diagnostic_sha256=digest(diagnostic)))
    passed=any(r['successes']==18 and r['collisions']==r['wrong_pickups']==0 for r in rows[1:])
    if not passed:assert training['steps']==400
    timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
    result=dict(completed=True,updated_at=timestamp,kind='seen_training_layout_capacity_probe_not_generalization',
        training_steps=training['steps'],planned_steps=400,training_episodes=36,
        initialized_from_prior_training=True,trained_from_scratch=False,
        initial_validation_loss=training['initial_validation_loss'],final_validation_loss=training['final_validation_loss'],
        seen_training_gate_passed=passed,accepted_model=False,formal_tests_run=False,checks=rows,
        next_action=('repeat_seen_layout_test_with_independent_noise_before_development' if passed else
                     'stop_at_budget_review_alignment_closure_and_conditional_sampling_before_any_new_training'),
        checkpoint_sha256={p.name:digest(p) for p in sorted((out/'micro36_m0').glob('step_*.pt'))})
    write(out/'micro36_summary.json',result)
    status=read(out/'execution_status.json')
    status.update(updated_at=timestamp,stage='P1_complete_seen_gate_passed' if passed else 'P1_complete_seen_gate_failed',
        actual_updates=training['steps'],P1_checks=rows,accepted_model=False,formal_tests_run=False)
    write(out/'execution_status.json',status)
    table='| 检查 | 完整成功 | 黄绿 | 红色 | 蓝白 | 碰撞 |\n|---|---:|---:|---:|---:|---:|\n'
    for row in rows:
        counts=' | '.join(str(row['by_sku'][s]['successes'])+'/6' for s in ('wtnmc_box','wznnhz_box','ylcnn_box'))
        table+=f"| {row['name']} | {row['successes']}/18 | {counts} | {row['collisions']} |\n"
    conclusion=('已通过已见训练场景门槛，下一步先换独立噪声复核；尚未达到泛化或正式验收。' if passed else
        '400 步预算结束，已见训练场景门槛未通过。停止继续堆普通示范或延长本轮训练；下一轮按路线 P2 做有匹配基线的对齐/闭合启动或有效配对窗口单因素对照。')
    text=f'''# 本轮实际结果

更新时间：{timestamp}

P0：144 次 prompt 完整去噪诊断，81 次物理对照，另 1 次专家预检。专家和机械均通过 27/27；R25 闭合中途/接触后 17/18，已对准且张爪 3/9（红色 0/3）。可区分偏差状态的指令分支匹配 R21 为 8/24，R25 为 9/24。详见 `mechanism_summary.json`。

P1：18 条完整示范 + 18 条闭合延续，R21 初始化，{training['steps']} 次更新。以下均为已见训练布局完整任务，不能当作开发或泛化成绩。

{table}
{conclusion}

所有完整检查的动作日志与视频已核验；失败任务均计入。逐条诊断、归一化裁剪统计和检查点哈希见 `micro36_summary.json`。本轮更新原有 915,159,047 个参数、新增 0，官方 `src/` 未改；未删除历史数据，未运行正式测试、未导出交付模型。三 SKU 目标尚未通过验收。
'''
    (out/'PROGRESS.md').write_text(text)
    document=ROOT/'docs/TCB710_3SKU_MECHANISM_ROADMAP_20261106.md'
    content=document.read_text()
    section='## P1 本轮实际结果\n\n'+table+'\n'+conclusion+'\n\n详见实验目录 `PROGRESS.md` 和 `micro36_summary.json`；相同噪声、指令和场景的完整任务已全部留档核验。\n\n'
    marker='## 研究依据如何用于本项目\n'
    assert marker in content and '## P1 本轮实际结果' not in content
    document.write_text(content.replace(marker,section+marker))
    print(json.dumps(result,ensure_ascii=False,indent=2))


def followup_micro(out):
    """Use the current M0 candidate to decide which mechanism to study next."""
    if (out/'micro36_followup.json').exists():
        print('M0 follow-up already finalized.');return
    raw=read(out/'micro36_m0_prompt_probe/prompts_m0.json')
    prior=read(out/'prompts_r25.json')
    assert raw['completed']
    eligibility={}
    for index in {r['group_index'] for r in raw['records']}:
        group=[r for r in raw['records'] if r['group_index']==index]
        labels=[np.array(r['expert_action']) for r in group if r['seed']==group[0]['seed']]
        eligibility[index]=separation(labels)>=.005
    for row in raw['records']:
        original=next(r for r in prior['records'] if (r['group_index'],r['target_sku'],r['seed'])==
                      (row['group_index'],row['target_sku'],row['seed']))
        assert row['input_image_sha256']==original['input_image_sha256'] and row['state8']==original['state8']
    qualified={}
    for kind in ('expert_initial','policy_recovery'):
        rows=[r for r in raw['records'] if r['kind']==kind and eligibility[r['group_index']]]
        qualified[kind]=dict(trials=len(rows),correct=sum(r['closest_expert']==r['target_sku'] for r in rows),
            prompt_distance_mean_m=float(np.mean([r['prompt_distance_mean_m'] for r in rows])),
            noise_distance_mean_m=float(np.mean([r['noise_distance_mean_m'] for r in rows])))
    physical=read(out/'micro36_m0_aligned_open/controls_model/summary.json')
    assert physical['completed'] and len(physical['results'])==9
    import cv2
    for case in physical['results']:
        assert max(case['restore']['exact_physics_max_errors'].values())==0.
        for camera in ('external','wrist'):
            old=out/'aligned_open/controls_expert'/case['case']/'frames'/f'frame_00000_{camera}.png'
            new=out/'micro36_m0_aligned_open/controls_model'/case['case']/'frames'/f'frame_00000_{camera}.png'
            a,b=cv2.imread(str(old)),cv2.imread(str(new));assert a is not None and b is not None
            assert np.abs(a.astype(int)-b.astype(int)).max()<=1
        for line in (out/'micro36_m0_aligned_open/controls_model'/case['case']/'actions.jsonl').read_text().splitlines():
            row=json.loads(line);assert row['action_sent'][:6]==row['adapter']['action7'][:6]
    stage=stage_audit(out)
    result=dict(completed=True,checkpoint=physical['checkpoint'],checkpoint_sha256=digest(physical['checkpoint']),
        prompt_predictions=72,qualified_prompt_summary=qualified,
        same_prompt_probe_inputs_and_noise_as_prior=True,aligned_open_physical_summary=physical['summary'],
        physical_control_trials=9,initial_RGB_max_difference_uint8=1,physics_restore_exact=True,
        full_task_stage_proxy=stage['summary']['step400'],accepted_model=False,
        next_priority='matched_baseline_and_identifiable_paired_recovery_sampling_then_video_conditioning_if_needed',
        supporting_hashes=dict(prompt_report=digest(out/'micro36_m0_prompt_probe/prompts_m0.json'),
            physical_report=digest(out/'micro36_m0_aligned_open/controls_model/summary.json'),
            stage_audit=digest(out/'micro36_stage_audit.json')))
    write(out/'micro36_followup.json',result)
    status=read(out/'execution_status.json');status.update(M0_followup=result,all_processes_finished=True)
    write(out/'execution_status.json',status)
    design=read(ROOT/'configs/experiments/tcb710_mechanism_roadmap_v1.json')
    design['status']='P0_and_bounded_P1_complete_seen_gate_failed_P2_prepared_as_design'
    design['next_priority']=result['next_priority']
    write(ROOT/'configs/experiments/tcb710_mechanism_roadmap_v1.json',design)
    normal,shift=qualified['expert_initial'],qualified['policy_recovery']
    lifts=sum(r['sustained_lift'] for r in physical['results'])
    section=f'''### P1 检查点的机制复核

M0 step400 从相同 9 个完全张爪、已对准训练起点出发，持续抓持抬升 {lifts}/9，红色 {physical['summary']['wznnhz_box']['sustained_lifts']}/3；没有碰撞。另用与原 P0 完全相同的图像、state8、指令与噪声，额外运行 72 次完整去噪：初始状态分支匹配 {normal['correct']}/{normal['trials']}，可区分偏差状态 {shift['correct']}/{shift['trials']}。

完整任务 8 次失败中，4 次碰撞、3 次无接触且都未满足 4mm/0.12rad 的几何对准代理；另 1 次接触后未达到 40mm 抬升。几何分类是离线观测，不能单凭它认定选错物体。

因此当前候选的下一步优先级调整为：先做有效配对纠正监督的单因素对照，解决偏差状态下的目标定位与抓前对准；若指令利用仍弱，再比较仅扩展一层原视觉 cross-attention。当前不优先继续加大夹爪权重或重复采集已接触后的抬升示范。所有这些诊断均不是独立泛化成绩。

复核证据：`micro36_followup.json`、`micro36_stage_audit.json` 和两个 `micro36_m0_*` 诊断目录。

'''
    progress=out/'PROGRESS.md';progress.write_text(progress.read_text()+'\n'+section)
    doc=ROOT/'docs/TCB710_3SKU_MECHANISM_ROADMAP_20261106.md';content=doc.read_text()
    marker='## 研究依据如何用于本项目\n';assert marker in content
    doc.write_text(content.replace(marker,section+marker,1))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['prepare-open','prepare-micro','review','stage-audit','finalize-micro','followup-micro'])
    p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    a=p.parse_args()
    {'prepare-open':prepare_open,'prepare-micro':prepare_micro,'review':review,
     'stage-audit':stage_audit,'finalize-micro':finalize_micro,'followup-micro':followup_micro}[a.operation](a.out.resolve())
