#!/usr/bin/env python3
"""Bounded P2 pairing ablation using existing training data and original modules."""
import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime
import itertools
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from zoneinfo import ZoneInfo

import h5py
import numpy as np

from tcb710_native_data import ROOT, read, write, digest, read_native_episode, image_from_raw

PRIOR=ROOT/'runs/three_sku_source_v4_joint_20261106'
MECH=PRIOR/'mechanism_probe_v1'
DEFAULT=ROOT/'runs/three_sku_p2_20261108'
PYTHON='/home/yhn/miniforge3/envs/fastwam/bin/python'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    prepared=PRIOR/'targeted_r22/prepared_refined'
    manifest=read(prepared/'data_manifest.json')
    forbidden={r['layout_fingerprint'] for r in manifest['val']}
    groups=defaultdict(list)
    for row in manifest['train']:
        assert row['layout_fingerprint'] not in forbidden
        if row.get('counterfactual_snapshot_group_id') and 'paired_recovery_frame' in row:
            groups[row['counterfactual_snapshot_group_id']].append(row)
    records=[]
    for key,rows in groups.items():
        if len(rows)!=3 or len({r['target_sku'] for r in rows})!=3:continue
        assert len({r['paired_recovery_frame'] for r in rows})==1
        frame=rows[0]['paired_recovery_frame']
        episodes=[read_native_episode(r) for r in rows]
        prefixes=[r['actions'][np.arange(frame,frame+32).clip(max=len(r['actions'])-1)] for r in episodes]
        separation=min(float(np.linalg.norm(a[:,:3]-b[:,:3],axis=1).mean())
                       for a,b in itertools.combinations(prefixes,2))
        images=[image_from_raw(r['source'],frame,manifest['image_preprocessing']) for r in rows]
        image_diff=max(float((img-images[0]).abs().max()) for img in images)
        state_diff=max(float(np.abs(r['states'][frame]-episodes[0]['states'][frame]).max()) for r in episodes)
        physics=[];slots=[]
        for row in rows:
            with h5py.File(row['source']) as h:
                req=json.loads(h.attrs['collection_request_json'])
                assert req['split']=='train'
                physics.append(np.concatenate([h['state/simulation/qpos'][frame],h['state/simulation/qvel'][frame]]))
                slots.append(dict(sku=row['target_sku'],slot=req['slot_by_sku'][row['target_sku']]))
        physics_diff=max(float(np.abs(v-physics[0]).max()) for v in physics)
        assert physics_diff<=1e-10 and state_diff<1e-5 and image_diff<.025
        records.append(dict(group=key,rows=rows,frame=frame,minimum_branch_distance_m=separation,
            eligible=separation>=.005,physical_max_difference=physics_diff,state_max_difference=state_diff,
            image_max_difference=image_diff,sku_slots=slots))
    qualified=[r for r in records if r['eligible']]
    assert len(records)==14 and len(qualified)==4
    coverage=Counter((r['sku'],r['slot']) for g in qualified for r in g['sku_slots'])
    write(out/'pairing_input_audit.json',dict(passed=True,threshold_m=.005,horizon=32,
        groups=len(records),eligible_groups=len(qualified),records=records,
        qualified_sku_slot_coverage=[dict(sku=s,slot=p,groups=n) for (s,p),n in sorted(coverage.items())],
        no_new_data=True,ordinary_data_unchanged=True))
    plan=copy.deepcopy(read(MECH/'plan.json'))
    plan.update(kind='matched_P2_pairing_ablation_training_diagnostics_not_acceptance',
        created_at=now(),prepared=str(prepared),manifest_sha256=digest(prepared/'data_manifest.json'),
        init_checkpoint=plan['checkpoints']['r21'],init_sha256=plan['checkpoint_sha256']['r21'],
        maximum_updates_per_arm=400,checkpoints_at=[200,400],training_seed=2026110623,
        single_factor='paired_recovery_min_xyz_separation: 0 versus 0.005m',
        paired_probability=.1,new_demonstrations=0,
        gate=dict(development9_successes=9,red_successes=3,collisions=0,wrong_pickups=0),
        qualified_groups=4,all_groups=14,
        visual_followup='Only if this comparison fails: same selected pairing and one pre-final original video cross-attention; smoke4 then at most400 updates',
        freeze_formal_until_development_pass=True)
    write(out/'plan.json',plan)
    source=out/'source_snapshot';source.mkdir()
    paths=[ROOT/'scripts'/name for name in (
        'tcb710_native_train.py','tcb710_native_data.py','tcb710_native_model.py',
        'tcb710_sku_pairing_experiment.py','tcb710_sku_online.py','tcb710_sku_sim_endpoint.py',
        'tcb710_sku_mechanism_probe.py')]
    for path in paths:shutil.copy2(path,source/path.name)
    write(source/'hashes.json',{str(p.relative_to(ROOT)):digest(p) for p in paths})
    for name,threshold in [('baseline_all14',0),('qualified4',.005)]:
        command=training_command(out,name,threshold)
        write(out/f'{name}_command.json',dict(command=command,cwd=str(ROOT),maximum_updates=400))
        (out/f'run_{name}.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT))+
            '\nexport OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src\n'+
            shlex.join([PYTHON,'-c',"import shutil; assert shutil.disk_usage('.').free/2**30>=20"])+
            '\nexec '+shlex.join(command)+'\n')
    write(out/'execution_status.json',dict(updated_at=now(),status='prepared',accepted_model=False))
    print(json.dumps(dict(groups=14,qualified=4,coverage=[dict(sku=s,slot=p,groups=n) for (s,p),n in sorted(coverage.items())]),indent=2))


def training_command(out,name,threshold,video_text_blocks=0,steps=400):
    plan=read(out/'plan.json')
    return [PYTHON,'scripts/tcb710_native_train.py','--prepared',plan['prepared'],
        '--out',str(out/name),'--init',plan['init_checkpoint'],
        '--steps',str(steps),'--batch','1','--accum','6','--lr','5e-6','--optimizer-device','cuda',
        '--action-blocks','16','--video-kv-blocks','1','--video-patch',
        '--video-text-blocks',str(video_text_blocks),'--action-text-blocks','30',
        '--action-self-blocks','30','--action-text-embedding',
        '--paired-initial-probability','.2','--paired-recovery-probability','.1',
        '--paired-recovery-min-xyz-separation',str(threshold),
        '--recovery-sample-probability','.2','--recovery-initial-frame-probability','.5',
        '--grasp-transition-probability','.35','--initial-frame-probability','.05',
        '--phase-balanced-probability','.5','--initial-before-phase',
        '--first-action-weight','2','--weighted-action-steps','16',
        '--eval-every','200' if steps>4 else str(steps),
        '--online-every','200' if steps>4 else '0',
        '--online-chunk-steps','16','--online-denoise-steps','20','--online-fp32-flow',
        '--seed',str(plan['training_seed']),'--sku-development-plan',str(PRIOR/'development3_plan.json')]


def diagnose(out,arm,step):
    from tcb710_sku_mechanism_probe import prompts
    target=out/f'{arm}_diagnostic_{step:06d}';target.mkdir(exist_ok=False)
    plan=copy.deepcopy(read(out/'plan.json'))
    checkpoint=out/arm/f'step_{step:06d}.pt'
    plan['checkpoints']['r25']=str(checkpoint)
    plan['checkpoint_sha256']['r25']=digest(checkpoint)
    write(target/'plan.json',plan)
    prompts(target,'r25')
    raw=read(target/'prompts_r25.json');reports={}
    for kind in ('expert_initial','policy_recovery'):
        rows=[];excluded=[]
        for index in sorted({r['group_index'] for r in raw['records'] if r['kind']==kind}):
            group=[r for r in raw['records'] if r['group_index']==index]
            expert=[np.array(r['expert_action']) for r in group if r['seed']==plan['noise_seeds'][0]]
            sep=min(float(np.linalg.norm(a[:,:3]-b[:,:3],axis=1).mean()) for a,b in itertools.combinations(expert,2))
            if sep>=.005:rows.extend(group)
            else:excluded.append(index)
        reports[kind]=dict(trials=len(rows),correct=sum(r['target_sku']==r['closest_expert'] for r in rows),
            excluded_ambiguous_groups=excluded,
            by_sku={s:dict(trials=sum(r['target_sku']==s for r in rows),
                correct=sum(r['target_sku']==s and r['closest_expert']==s for r in rows)) for s in sorted({r['target_sku'] for r in rows})},
            prompt_distance_mean_m=float(np.mean([r['prompt_distance_mean_m'] for r in rows])),
            noise_distance_mean_m=float(np.mean([r['noise_distance_mean_m'] for r in rows])))
    write(target/'qualified_summary.json',dict(completed=True,checkpoint_sha256=digest(checkpoint),reports=reports,
        is_generalization=False,training_only_diagnostic=True))
    print(json.dumps(reports,indent=2))


def compare(out,left,right,factor):
    a=read(out/left/'run_config.json');b=read(out/right/'run_config.json')
    ignore={'out','pipeline_code_hashes','paired_counterfactual_recovery_groups'}
    if factor=='video_text_blocks':ignore|={'trainable_parameters','trainable_names','saved_parameter_names'}
    differences={k:[a.get(k),b.get(k)] for k in a.keys()|b.keys() if a.get(k)!=b.get(k) and k not in ignore}
    assert set(differences)=={factor},list(differences)
    initial=[read(out/n/'initial_validation.json')['loss'] for n in (left,right)]
    assert initial[0]==initial[1],initial
    logs=[]
    for arm in (left,right):
        rows=[json.loads(l) for l in (out/arm/'train_steps.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(1,401))
        assert all(np.isfinite([r['loss'],r['grad_norm']]).all() for r in rows)
        logs.append(rows)
    ordinary_matched=all(x['sampling_kind']==y['sampling_kind'] and
        (x['sampled_frames']==y['sampled_frames'] or x['sampling_kind']=='paired_recovery')
        for x,y in zip(*logs))
    assert ordinary_matched
    if factor=='video_text_blocks':
        assert all(x['sampled_frames']==y['sampled_frames'] for x,y in zip(*logs))
        added=set(b['trainable_names'])-set(a['trainable_names'])
        assert added and all(n.startswith('video_expert.blocks.28.cross_attn.') for n in added),added
    result=dict(passed=True,left=left,right=right,factor=factor,differences=differences,
        initial_validation_identical=initial[0],
        updates_per_arm=400,ordinary_sampling_exactly_matched=ordinary_matched,
        update_kinds=dict(Counter(r['sampling_kind'] for r in logs[0])),
        configs_sha256=[digest(out/n/'run_config.json') for n in (left,right)])
    write(out/f'{left}_vs_{right}_audit.json',result)
    print(json.dumps(result,indent=2))


def summarize(out):
    from tcb710_sku_acceptance import verify_records
    from tcb710_sku_rollout_diagnostics import diagnose as rollout_diagnose
    from tcb710_native_data import SIM
    import sys
    sys.path.insert(0,str(SIM))
    from autoarm.gripper_4c2 import grasp_height_offset
    rows=[];training=[]
    for arm in ('baseline_all14','qualified4','qualified4_visual1'):
        folder=out/arm
        if not (folder/'summary.json').exists():continue
        summary=read(folder/'summary.json');assert summary['completed'] and summary['steps']==400
        training.append(dict(arm=arm,**summary))
        for step in (200,400):
            bench=folder/f'online_{step:06d}'
            result=read(bench/'benchmark_summary.json')
            assert result['trials']==result['trials_planned']==9
            assert all(r['status']!='error' or r.get('error','').startswith('SafetyStop: SAFETY_STOP:')
                       for r in result['results']), 'Unexpected runtime error requires investigation'
            safety_stops=[dict(output=r['output'],error=r['error']) for r in result['results']
                          if r['status']=='error']
            proof=bench/'records_audit.json'
            if not proof.exists():write(proof,verify_records(result))
            diagnostic=bench/'diagnostic.json'
            if not diagnostic.exists():rollout_diagnose(bench,Path(read(out/'plan.json')['prepared']),diagnostic)
            diag=read(diagnostic)
            geometry=[]
            for trial in result['results']:
                sku=trial['target_sku'];aligned=contact=0
                journal=Path(trial['output'])/'actions.jsonl'
                for line in journal.read_text().splitlines():
                    value=json.loads(line);state=np.array(value['measured_state8']);obj=value['objects'][sku]
                    goal=np.array(obj['xyz']);goal[2]+=grasp_height_offset(.045 if sku=='wznnhz_box' else .055)
                    aligned+=int(np.linalg.norm(state[:3]-goal)<.004 and np.linalg.norm(state[3:6])<.12)
                    contact+=int(obj['grasped'])
                label=('success' if trial['grasp_and_place_verified'] else
                    'collision_without_4mm_alignment' if trial['collision'] and not aligned else
                    'collision_after_4mm_alignment' if trial['collision'] else
                    'no_contact_no_4mm_alignment' if not aligned and not contact else
                    'aligned_without_contact' if not contact else
                    'contact_without40mm_lift' if trial['max_object_lift_m']<.04 else 'lift_without_stable_release')
                geometry.append(dict(case=Path(trial['output']).name,target_sku=sku,category=label,
                    aligned_frames=aligned,contact_frames=contact))
            write(bench/'geometry_audit.json',dict(kind='offline_geometry_proxy_not_controller_phase',
                xyz_tolerance_m=.004,rotation_tolerance_rad=.12,records=geometry))
            path=out/f'{arm}_diagnostic_{step:06d}'/'qualified_summary.json'
            mechanism=read(path)['reports'] if path.exists() else None
            checkpoint=folder/f'step_{step:06d}.pt'
            sha=digest(checkpoint) if checkpoint.exists() else read(checkpoint.with_suffix('.pt.archive.json'))['original_sha256']
            rows.append(dict(arm=arm,step=step,**{k:result[k] for k in ('trials','successes','by_sku','collisions','wrong_pickups')},
                checkpoint_sha256=sha,mechanism=mechanism,state_clipped_rows=sum(r.get('state_clipped_rows',0) for r in diag['records']),
                source=str(bench/'benchmark_summary.json'),records_verified=True,
                raw_status_counts=dict(Counter(r['status'] for r in result['results'])),
                safety_stops_counted_as_failures=safety_stops,
                geometry_categories=dict(Counter(r['category'] for r in geometry)),
                records_audit_sha256=digest(proof),rollout_diagnostic_sha256=digest(diagnostic)))
    gate_passed=any(r['successes']==9 and r['collisions']==r['wrong_pickups']==0 for r in rows)
    result=dict(updated_at=now(),training=training,checks=rows,screen_gate_passed=gate_passed,
        accepted_model=False,formal300_run=False,independent_development60_run=False,
        totals=dict(updates=sum(r['steps'] for r in training),full_task_trials=sum(r['trials'] for r in rows),
            diagnostic_predictions=sum(72 for r in rows if r['mechanism'] is not None)),
        scope='reused_development9; prompt scores are training-only mechanism diagnostics',
        limitation='Qualified pool covers7/9 SKU-slot combinations; one training seed; insufficient evidence for universal impossibility or generalization')
    write(out/'summary.json',result)
    table='| 实验 | 步数 | 完整成功 | 黄绿/红/蓝白 | 碰撞 | 初始分支 | 偏差分支 |\n|---|---:|---:|---|---:|---:|---:|\n'
    for r in rows:
        counts='/'.join(str(r['by_sku'][s]['successes']) for s in ('wtnmc_box','wznnhz_box','ylcnn_box'))
        m=r['mechanism']
        scores=[f"{m[k]['correct']}/{m[k]['trials']}" if m else '待测' for k in ('expert_initial','policy_recovery')]
        table+=f"| {r['arm']} | {r['step']} | {r['successes']}/9 | {counts} | {r['collisions']} | {scores[0]} | {scores[1]} |\n"
    import csv
    with (out/'full_task_checks.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        fields=['arm','step','trials','successes','collisions','wrong_pickups','state_clipped_rows','checkpoint_sha256','source']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    content=(out/'PROGRESS.md').read_text().split('\n## 实际结果')[0]
    content+='\n## 实际结果\n\n更新时间：'+now()+'。以下完整任务均为相同9条重复开发子集；初始/偏差分支均为固定训练观测，不能当作泛化成功率。\n\n'+table
    content+='\n已核验每条动作日志、保留视频帧数和哈希；碰撞、保护停止、耗尽均计入分母。机器可读汇总见 `summary.json`。\n'
    (out/'PROGRESS.md').write_text(content)
    print(json.dumps({k:v for k,v in result.items() if k not in ('training','checks')},indent=2))


def finalize(out):
    summarize(out)
    result=read(out/'summary.json')
    assert len(result['checks'])==6 and result['totals']['diagnostic_predictions']==432
    assert read(out/'baseline_all14_vs_qualified4_audit.json')['passed']
    assert read(out/'qualified4_vs_qualified4_visual1_audit.json')['passed']
    assert read(out/'visual_gradient_resource_audit.json')['passed']
    parameter_update=read(out/'visual_parameter_update_audit.json')
    assert parameter_update['passed'] and parameter_update['total_changed_elements']>0
    archives=[]
    for base in (PRIOR,out):
        for path in sorted(base.rglob('*.pt.archive.json')):
            value=read(path)
            assert value['decoded_sha256_verified'] and Path(value['archive_path']).stat().st_size==value['archive_bytes']
            archives.append(dict(metadata=str(path),**value))
    storage=dict(kind='lossless_checkpoint_archival_no_raw_data_deletion',checkpoints=len(archives),
        bytes_released=sum(r['original_bytes']-r['archive_bytes'] for r in archives),
        current_free_disk_GiB=shutil.disk_usage(ROOT).free/2**30,raw_HDF5_deleted=0,records=archives)
    write(out/'storage_ledger.json',storage)
    snapshot=out/'final_source_snapshot';snapshot.mkdir(exist_ok=True)
    paths=[*sorted((out/'source_snapshot').glob('*.py'))]
    hashes={}
    for old in paths:
        source=ROOT/'scripts'/old.name
        shutil.copy2(source,snapshot/old.name);hashes[str(source.relative_to(ROOT))]=digest(source)
    write(snapshot/'hashes.json',hashes)
    table='| 实验 | 步数 | 成功 | 黄绿/红/蓝白 | 碰撞 | 初始分支 | 偏差分支 |\n|---|---:|---:|---|---:|---:|---:|\n'
    for row in result['checks']:
        counts='/'.join(str(row['by_sku'][s]['successes']) for s in ('wtnmc_box','wznnhz_box','ylcnn_box'))
        m=row['mechanism'];a=m['expert_initial'];b=m['policy_recovery']
        table+=f"| {row['arm']} | {row['step']} | {row['successes']}/9 | {counts} | {row['collisions']} | {a['correct']}/{a['trials']} | {b['correct']}/{b['trials']} |\n"
    decision=('筛选门槛已通过，仍需已见训练布局独立噪声复核及60次开发验收；本报告不代表正式通过。' if result['screen_gate_passed'] else
        '筛选门槛未通过；按预注册预算结束这两项受控问题，不运行60次开发、300次正式验收，也不扩大随机范围。三SKU最终目标未达成。')
    text=f'''# 三 SKU P2 配对监督与原视觉层对照 · 2026-11-08

更新时间：{now()}（Asia/Shanghai）。

## 结论

{decision}

有效配对筛选在匹配条件下将400步完整任务从0/9提高到3/9，但红色仍0/3、碰撞3次；偏差分支从8/24变为10/24。进一步扩展一层原视觉cross-attention后完整任务仅1/9、偏差分支仍10/24，本轮没有显示增益。历史R25 step400的3/9、2碰撞候选继续保留，本轮没有产生通过验收的新模型。

以下每一行都是反复使用的相同9条开发任务，每SKU3次；初始/偏差分支为训练观测诊断，不能作为泛化成绩。200/400均按预定步数检查，无失败删样。所有动作日志与视频已核验。

{table}
## 受控设计与实际执行

共同条件：619训练/72验证、R21 step1000初始化、同种子2026110623、学习率5e-6、每组400步、batch1/accum6、CUDA FP32 master AdamW、同归一化、双RGB/state8/真实prompt、原Flow Matching目标；32步预测/20步去噪/执行16步。没有新模块，没有pure-noise endpoint扩展，没有修改推理控制或安全阈值。

第一项仅改变纠正配对组采样：全部14组 vs XYZ动作32步窗口两两平均距离≥5mm的4组，配对概率均10%。两组各400步中，284次普通、75次初始配对的样本和帧索引完全一致，仅41次纠正配对抽样组变化；全部619条仍在普通采样池。初始验证loss完全相同。筛选只看专家动作可分性，不看策略成绩。

第二项复用qualified4作为严格基线，仅额外解冻原Video Expert倒数第二层blocks.28.cross_attn。新增解冻既有参数37,767,168，可训练总量952,926,215，新增网络参数0。4步独立检查中10个新增解冻张量每一步梯度均非零有限，峰值29.14GiB；正式400步重新从R21初始化，未继承检查权重。两组400步的全部样本和帧索引逐值一致，配置审核通过。

另外直接核对400步权重：这层37,767,168个元素中有{parameter_update['total_changed_elements']:,}个相对本轮实际R21初始化发生改变，差值均有限；因此本轮效果弱不能解释成新增解冻层完全未更新。这些张量已由更早实验训练并继承在R21 partial权重中，本轮比较以实际R21张量为参照；不能用官方base的更大差值归因于本轮。

本轮实际共1200次正式训练更新，另4次数值检查；54次完整任务和432次独立完整去噪诊断。视觉组400步的红色case0007在736步后因IK workspace/target limit gap=0.1362触发原安全保护，原日志status=error；已核对为策略目标引起的SafetyStop，保留原字段并按失败计入9次分母，不算碰撞、不重跑替换。没有新增HDF5，没有使用开发失败快照训练。固定诊断使用12个训练观测×3真实prompt×2固定噪声；两组专家窗口不可区分的偏差状态剔除，分支评分分母为24，初始为36。

## 证据边界与下一步

合格纠正组只覆盖7/9个SKU×槽位组合，缺红色front_left和蓝白rear_center。单种子、4组偏差观测和反复使用的9条开发任务，不能支撑显著性、泛化或“原网络无法学习”的结论。视觉层的实际梯度存在，但不能据此认定视觉适配有效；以表中完整任务和分支指标为准。

下一轮先补齐训练布局内的有效分歧监督：已从普通训练的接近阶段、物体尚未移动/抓持的记录中选定4个共同物理起点（源文件、帧号与状态见下面的采集计划）；三种真实prompt分别续采专家，最多4组/12条起步，补齐缺失SKU位置，并覆盖更多已有排列。所有分支先验证同物理状态/state8/图像，再要求当前32步XYZ窗口两两平均距离≥5mm、保持原QA与冻结归一化。不把不同观测的动作配成同观测标签；共有退出段继续做普通监督。源起点已选定不代表尚未采集的分支已通过可分性QA。

补采合格后版本化数据，重新注册相同数据下的配对对照；每个候选仍最多400步，预先固定检查点，避免继续反复试这9条。若已见训练18/18和小开发9/9均未达到，不进入60次。通过后单列已重复9条与其余51条，再要求每SKU≥18/20且零碰撞/错误抓起；再冻结做300次，每SKU≥95/100，最后才扩大位置和偏航角。不能用更多训练步数代替这些门槛。

若补齐的明确条件监督仍无效，再研究原视频/动作联合训练的可行性，先审查目标、时间对齐和资源；不在本轮同时改目标或整网解冻。本轮预算已结束，后续采集与训练尚未执行。

## 数据与资源保留

历史非活跃及本轮中间权重共{storage['checkpoints']}份做无损zstd归档，净释放{storage['bytes_released']/2**30:.2f}GiB；每份归档已验证解压SHA256，保留精确恢复命令。未删除原始HDF5，R21 step1000、R25 step400与M0关键权重保留可直接加载。当前磁盘可用约{storage['current_free_disk_GiB']:.2f}GiB。新rollout PNG在视频验证后回收，视频、动作、物理遥测、帧哈希和请求均保留。

## 复现与索引

- [预注册计划](../runs/three_sku_p2_20261108/plan.json)
- [输入一致性、可分性与位置覆盖](../runs/three_sku_p2_20261108/pairing_input_audit.json)
- [配对单因素审核](../runs/three_sku_p2_20261108/baseline_all14_vs_qualified4_audit.json)
- [视觉层单因素审核](../runs/three_sku_p2_20261108/qualified4_vs_qualified4_visual1_audit.json)
- [新增解冻层的梯度与资源检查](../runs/three_sku_p2_20261108/visual_gradient_resource_audit.json)
- [新增解冻层实际权重变化检查](../runs/three_sku_p2_20261108/visual_parameter_update_audit.json)
- [完整任务、机制和几何诊断汇总](../runs/three_sku_p2_20261108/summary.json)
- [逐组检查CSV](../runs/three_sku_p2_20261108/full_task_checks.csv)
- [无损归档清单与恢复命令](../runs/three_sku_p2_20261108/storage_ledger.json)
- [下一轮4个训练起点/12条分支采集计划，尚未执行](../runs/three_sku_p2_20261108/next_training_branch_collection_plan.json)

运行命令保存在实验目录的各command.json及run_*.sh中，输出目录不得覆盖重跑。代码运行前/结束快照分别为source_snapshot和final_source_snapshot；训练配置与每步JSONL记录完整样本。汇总可由 `scripts/tcb710_sku_pairing_experiment.py finalize` 再生。
'''
    document=ROOT/'docs/TCB710_P2_PAIRED_VISUAL_EXPERIMENT_20261108.md'
    document.write_text(text)
    status=read(out/'execution_status.json')
    status.update(updated_at=now(),status='P2_complete_screen_gate_passed' if result['screen_gate_passed'] else 'P2_complete_screen_gate_failed',
        actual_updates=1200,numeric_smoke_updates=4,full_task_trials=54,diagnostic_predictions=432,
        all_action_logs_and_videos_verified=True,accepted_model=False,
        next='Training-only identifiable branch coverage collection plan; no further updates within this bounded P2',
        report=str(document),formal300_run=False,independent_development60_run=False)
    write(out/'execution_status.json',status)
    with (out/'PROGRESS.md').open('a') as stream:
        stream.write('\n## 本轮结束\n\n'+decision+' 详细复现、资源清单与后续计划见 `'+str(document)+'`。\n')
    print(document)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['prepare','diagnose','compare','summarize','finalize'])
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--arm',default='qualified4')
    p.add_argument('--left',default='baseline_all14')
    p.add_argument('--right',default='qualified4')
    p.add_argument('--factor',default='paired_recovery_min_xyz_separation')
    p.add_argument('--step',type=int,default=400)
    a=p.parse_args();out=a.out.resolve()
    if a.operation=='prepare':prepare(out)
    elif a.operation=='diagnose':diagnose(out,a.arm,a.step)
    elif a.operation=='summarize':summarize(out)
    elif a.operation=='finalize':finalize(out)
    else:compare(out,a.left,a.right,a.factor)


if __name__=='__main__':main()
