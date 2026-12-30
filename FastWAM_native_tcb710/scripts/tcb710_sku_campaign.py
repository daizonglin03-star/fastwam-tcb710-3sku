#!/usr/bin/env python3
"""Auditable helpers for continued three-SKU training and validation."""
import argparse
from collections import Counter
import copy
from datetime import datetime
import json
from pathlib import Path
import shlex
import shutil
import itertools
from zoneinfo import ZoneInfo

from tcb710_native_data import ROOT,read,write,digest

OUT=ROOT/'runs/three_sku_continuation_20261109'
PYTHON='/home/yhn/miniforge3/envs/fastwam/bin/python'
PRIOR=ROOT/'runs/three_sku_source_v4_joint_20261106'


def timestamp():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def prepare_capacity(out):
    previous=read(PRIOR/'mechanism_probe_v1/micro36_prepared/data_manifest.json')
    active=read(out/'prepared_effective631/data_manifest.json')
    sources={r['episode'] for r in read(out/'accepted_branches12/collection_result.json')['results']}
    added=[r for r in active['train'] if r['source'] in sources]
    assert len(added)==12
    rows=previous['train']+added
    assert len(rows)==len({r['source'] for r in rows})==48
    target=out/'capacity48_prepared';target.mkdir(exist_ok=False)
    manifest=dict(active,train=rows,purpose='seen_training_capacity_and_conditional_branch_curriculum_not_generalization',
        parent_manifest_sha256=digest(out/'prepared_effective631/data_manifest.json'))
    write(target/'data_manifest.json',manifest)
    shutil.copy2(out/'prepared_effective631/dataset_stats.json',target/'dataset_stats.json')
    plan=read(PRIOR/'mechanism_probe_v1/micro18_training_plan.json')
    # Fixed train-only full-task trials and noise, matching the earlier M0 probe.
    write(out/'capacity18_training_plan.json',plan)
    command=[PYTHON,'scripts/tcb710_native_train.py','--prepared',str(target),
        '--out',str(out/'capacity48_m1'),'--init',str(PRIOR/'mechanism_probe_v1/micro36_m0/step_000400.pt'),
        '--steps','2000','--batch','1','--accum','6','--lr','5e-6','--optimizer-device','cuda',
        '--action-blocks','16','--video-kv-blocks','1','--video-patch',
        '--action-text-blocks','30','--action-self-blocks','30','--action-text-embedding',
        '--paired-initial-probability','.2','--paired-recovery-probability','.3',
        '--paired-recovery-min-xyz-separation','.005',
        '--recovery-sample-probability','.2','--recovery-initial-frame-probability','.5',
        '--grasp-transition-probability','.35','--initial-frame-probability','.05',
        '--phase-balanced-probability','.5','--initial-before-phase',
        '--first-action-weight','2','--weighted-action-steps','16',
        '--eval-every','400','--online-every','400','--online-chunk-steps','16',
        '--online-denoise-steps','20','--online-fp32-flow','--stop-on-development-pass',
        '--seed','2026110902','--sku-development-plan',str(out/'capacity18_training_plan.json')]
    write(out/'capacity48_m1_command.json',dict(command=command,cwd=str(ROOT),
        hypothesis='The prior400-step capacity probe sampled too little of the valid conditional-state supervision; train longer on the48 audited episodes before interpreting closed-loop failure',
        maximum_updates=2000,evaluation_updates=[400,800,1200,1600,2000],
        initialization='M0 step400, already trained on more historical data; not trained from scratch',
        is_single_factor=False,gate='18/18 seen training tasks, zero collision/wrong pickup; independent-noise repeat then development screen',
        subsequent_action='If still below gate, diagnose training-visited states and investigate objective or action precision; this budget is not authorization to stop the overall campaign'))
    (out/'run_capacity48_m1.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT))+
        '\nexport OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src\nexec '+shlex.join(command)+'\n')
    print('Prepared48 audited train episodes and bounded2000-update curriculum; not started')


def geometry_audit(bench, result):
    """Offline geometric observations, never used to choose policy actions."""
    import sys
    import numpy as np
    from tcb710_native_data import SIM
    sys.path.insert(0,str(SIM))
    from autoarm.gripper_4c2 import grasp_height_offset
    records=[]
    for trial in result['results']:
        sku=trial['target_sku'];aligned=contact=0;errors=[]
        journal=Path(trial['output'])/'actions.jsonl'
        for line in journal.read_text().splitlines():
            row=json.loads(line);state=np.asarray(row['measured_state8']);obj=row['objects'][sku]
            goal=np.asarray(obj['xyz'],dtype=float).copy()
            goal[2]+=grasp_height_offset(.045 if sku=='wznnhz_box' else .055)
            error=state[:3]-goal
            # Once grasped, target and gripper move together. Keep a separate
            # pre-contact minimum so those frames do not imply prior alignment.
            if not contact and not obj['grasped']:errors.append(error)
            aligned+=int(np.linalg.norm(error)<.004 and np.linalg.norm(state[3:6])<.12)
            contact+=int(obj['grasped'])
        label=('success' if trial.get('grasp_and_place_verified') else
            'safety_stop' if trial['status']=='error' else
            'wrong_pickup' if trial['wrong_pickup'] else
            'collision_without_4mm_alignment' if trial['collision'] and not aligned else
            'collision_after_4mm_alignment' if trial['collision'] else
            'no_contact_no_4mm_alignment' if not aligned and not contact else
            'aligned_without_contact' if not contact else
            'contact_without40mm_lift' if trial['max_object_lift_m']<.04 else
            'lift_without_stable_release')
        closest=min(errors,key=np.linalg.norm) if errors else None
        records.append(dict(case=Path(trial['output']).name,target_sku=sku,category=label,
            aligned_frames=aligned,contact_frames=contact,
            closest_precontact_xyz_error_m=closest.tolist() if closest is not None else None,
            action_log_sha256=digest(journal)))
    audit=dict(kind='offline_geometry_proxy_not_controller_phase',xyz_tolerance_m=.004,
        rotation_tolerance_rad=.12,records=records,categories=dict(Counter(r['category'] for r in records)))
    write(bench/'geometry_audit.json',audit)
    return audit


def prepare_dagger(out):
    """Register a matched comparison of the audited policy-state additions."""
    folder=out/'capacity48_m1'
    assert read(folder/'summary.json')['completed'], 'Finish M1 before selecting an initialization'
    available=[]
    for path in folder.glob('online_*/benchmark_summary.json'):
        result=read(path)
        assert result['trials']==result['trials_planned']==18
        step=int(path.parent.name.split('_')[-1])
        available.append((result['successes'],-result['collisions'],-result['wrong_pickups'],step,path))
    selected=max(available);step=selected[3];checkpoint=folder/f'step_{step:06d}.pt'
    audit=read(out/'capacity59_prepared/recovery_augmentation_audit.json')
    assert audit['episodes_added']==11 and not any(audit['normalization_clipped_rows'].values())
    old=read(out/'capacity48_prepared/data_manifest.json')
    new=read(out/'capacity59_prepared/data_manifest.json')
    assert new['train'][:48]==old['train'] and new['val']==old['val']
    assert new['stats_sha256']==old['stats_sha256']
    snapshot=out/'dagger_source_snapshot';snapshot.mkdir(exist_ok=False)
    paths=[*sorted((ROOT/'scripts').glob('tcb710_native_*.py')),
        *[ROOT/'scripts'/n for n in ('tcb710_sku_campaign.py','tcb710_sku_collect_recoveries.py',
        'tcb710_sku_add_recoveries.py','tcb710_sku_online.py','tcb710_sku_sim_endpoint.py',
        'tcb710_sku_expert_worker.py','tcb710_sku_rollout_diagnostics.py','tcb710_sku_acceptance.py')]]
    for path in paths:shutil.copy2(path,snapshot/path.name)
    write(snapshot/'source_hashes.json',{str(p.relative_to(ROOT)):digest(p) for p in paths})
    original=read(out/'capacity48_m1_command.json')['command']
    registrations=[]
    for name,data in [('dagger_baseline48','capacity48_prepared'),('dagger_augmented59','capacity59_prepared')]:
        command=list(original)
        for key,value in {'--prepared':out/data,'--out':out/name,'--init':checkpoint,
                '--steps':800,'--lr':'3e-6','--seed':2026110904,
                '--paired-recovery-probability':'.1','--recovery-sample-probability':'.5'}.items():
            command[command.index(key)+1]=str(value)
        # Both runs use the full preregistered budget so all checkpoints can
        # be matched even if one happens to meet the training gate earlier.
        command.remove('--stop-on-development-pass')
        item=dict(command=command,cwd=str(ROOT),factor='audited_training_policy_state_demonstrations',
            maximum_updates=800,evaluation_updates=[400,800],
            initialization=str(checkpoint),initialization_sha256=digest(checkpoint),
            scope='seen_training18_not_generalization',
            initialization_selection='highest seen-training successes, then fewest collisions, then fewest wrong pickups, then latest step',
            source_benchmark_sha256=digest(selected[4]),
            note='Shared curriculum differs from M1; only the added11 episodes differ between these two arms')
        write(out/f'{name}_command.json',item)
        (out/f'run_{name}.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT))+
            '\nexport OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src\nexec '+shlex.join(command)+'\n')
        registrations.append(item)
    write(out/'dagger_comparison_plan.json',dict(created_at=timestamp(),arms=registrations,
        training_only=True,active_added_episodes=11,validation_and_normalization_unchanged=True,
        source_snapshot_hashes_sha256=digest(snapshot/'source_hashes.json'),
        gate='18/18 training tasks with zero collision/wrong pickup, then independent noise repeat before any development screen'))
    print('Prepared matched48-vs59 comparison; selected M1 step',step)


def audit_dagger(out):
    import numpy as np
    names=['dagger_baseline48','dagger_augmented59']
    configs=[read(out/n/'run_config.json') for n in names]
    derived={'out','prepared','train_episodes','train_actions','low_source_eligible_frames',
        'grasp_transition_frames','phase_sampling_frames','data_manifest_sha256','instruction_counts'}
    differences={k:[a.get(k) for a in configs] for k in configs[0].keys()|configs[1].keys()
        if configs[0].get(k)!=configs[1].get(k)}
    assert not differences.keys()-derived,differences.keys()-derived
    assert differences['train_episodes']==[48,59]
    initial=[read(out/n/'initial_validation.json')['loss'] for n in names]
    assert initial[0]==initial[1]
    logs=[]
    for name in names:
        rows=[json.loads(l) for l in (out/name/'train_steps.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==list(range(1,801))
        assert all(np.isfinite([r['loss'],r['grad_norm']]).all() for r in rows)
        logs.append(rows)
    appended=[s for r in logs[1] for s in r['sampled_frames'] if s['episode']>=48]
    assert appended
    audit=dict(passed=True,factor='eleven_audited_training_policy_state_demonstrations',
        config_differences=differences,initial_validation_identical=initial[0],updates_per_arm=800,
        added_episode_draws=len(appended),unique_added_episode_frame_pairs=len({(s['episode'],s['frame']) for s in appended}),
        sampling_kind_sequence_matched=all(a['sampling_kind']==b['sampling_kind'] for a,b in zip(*logs)),
        configurations_sha256=[digest(out/n/'run_config.json') for n in names],
        note='Adding data changes the recovery episode pool; exact identical sampled frames are not claimed')
    write(out/'dagger_comparison_audit.json',audit)
    print(json.dumps(audit,indent=2))


def prepare_local_curriculum(out):
    """Focus on audited local alignments after the broad recovery comparison."""
    assert read(out/'dagger_augmented59/summary.json')['completed']
    assert read(out/'dagger_comparison_audit.json')['passed']
    current=read(out/'capacity59_prepared/data_manifest.json')
    collection=read(out/'policy800_recoveries/collection_result.json')
    wanted={r['episode'] for r in collection['results']
        if r['quality_pass'] and r['request']['offline_branch_decision']['branch']=='local_align_close_lift'}
    added=[r for r in current['train'][48:] if r['source'] in wanted]
    assert len(added)==4 and all(r['target_sku']=='wznnhz_box' for r in added)
    old=read(out/'capacity48_prepared/data_manifest.json')
    target=out/'capacity52_local_prepared';target.mkdir(exist_ok=False)
    manifest=copy.deepcopy(old);manifest['train']=old['train']+added
    manifest['extra_exports']=sorted({r['export'] for r in added})
    assert [r['source'] for r in manifest['train'] if r['export'] in manifest['extra_exports']]==[r['source'] for r in added]
    manifest['purpose']='seen_training_local_alignment_focused_curriculum_not_single_factor'
    manifest['recovery_augmentation']=dict(episodes_added=4,training_only=True,
        selection='audited local_align_close_lift only; seven withdrawal entries omitted from this curriculum',
        base_prepared=str(out/'capacity48_prepared'),base_manifest_sha256=digest(out/'capacity48_prepared/data_manifest.json'),
        audited_parent_prepared=str(out/'capacity59_prepared'),
        parent_audit_sha256=digest(out/'capacity59_prepared/recovery_augmentation_audit.json'),
        validation_and_normalization_unchanged=True)
    write(target/'data_manifest.json',manifest)
    shutil.copy2(out/'capacity48_prepared/dataset_stats.json',target/'dataset_stats.json')
    assert digest(target/'dataset_stats.json')==manifest['stats_sha256']
    command=list(read(out/'dagger_augmented59_command.json')['command'])
    checkpoint=out/'capacity48_m1/step_001600.pt'
    for key,value in {'--prepared':target,'--out':out/'local52_focused',
            '--init':checkpoint,'--steps':1200,'--lr':'2e-6','--seed':2026110905,
            '--recovery-sample-probability':0,'--extra-sample-probability':'.4',
            '--recovery-initial-frame-probability':'.3'}.items():
        if key in command:command[command.index(key)+1]=str(value)
        else:command.extend([key,str(value)])
    command.append('--stop-on-development-pass')
    evidence={}
    for arm,step in [('capacity48_m1',1600),('dagger_augmented59',800)]:
        for kind,filename in [('corrections','summary.json'),('aligned_open','controls_model/summary.json'),('diagnostic','qualified_summary.json')]:
            path=out/f'{arm}_{kind}_{step:06d}'/filename
            assert read(path)['completed']
            evidence[str(path.relative_to(out))]=digest(path)
    item=dict(command=command,cwd=str(ROOT),maximum_updates=1200,evaluation_updates=[400,800,1200],
        initialization_sha256=digest(checkpoint),is_single_factor=False,
        rationale='The broad comparison improved withdrawal Z prediction while local Y/Z errors increased; aligned-open8/9 and initial36/36 were retained. Prioritize the four actual local misalignments and preserve the48 prior episodes.',
        evidence_sha256=evidence,training_only=True,
        expected_sampling_masses=dict(initial_pairs=.2,recovery_pairs=.1,ordinary_local_corrections=.28,ordinary_previous48=.42),
        effective_offline_recovery_initial_probability=.3,
        gate='18/18 seen training with zero collision/wrong pickup, then independent action-noise repeat; not acceptance')
    write(out/'local52_focused_command.json',item)
    (out/'run_local52_focused.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT))+
        '\nexport OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src\nexec '+shlex.join(command)+'\n')
    snapshot=out/'local52_source_snapshot';snapshot.mkdir(exist_ok=False)
    for path in [*sorted((ROOT/'scripts').glob('tcb710_native_*.py')),Path(__file__)]:
        shutil.copy2(path,snapshot/path.name)
    print('Prepared52 episodes, including4 local red corrections; no new raw data; at most1200 updates')


def summarize(out):
    from tcb710_sku_acceptance import verify_records
    from tcb710_sku_rollout_diagnostics import diagnose
    checks=[];training=[]
    for config in sorted(out.glob('*/run_config.json')):
        folder=config.parent;cfg=read(config)
        journal=folder/'train_steps.jsonl'
        if not journal.exists():continue
        updates=[json.loads(l) for l in journal.read_text().splitlines()]
        run_summary=read(folder/'summary.json') if (folder/'summary.json').exists() else {}
        training.append(dict(name=folder.name,completed=bool(run_summary.get('completed',False)),
            stopped_early=bool(run_summary.get('stopped_early',False)),updates=len(updates),
            planned_updates=cfg['steps'],train_episodes=cfg['train_episodes'],val_episodes=cfg['val_episodes'],
            trainable_parameters=cfg['trainable_parameters'],config_sha256=digest(config)))
        for path in sorted(folder.glob('online_*/benchmark_summary.json')):
            r=read(path)
            if r['trials']!=r['trials_planned']:continue
            bench=path.parent
            assert all(t['status']!='error' or t.get('error','').startswith('SafetyStop: SAFETY_STOP:') for t in r['results'])
            proof=bench/'records_audit.json'
            if not proof.exists():write(proof,verify_records(r))
            diagnostic=bench/'diagnostic.json'
            if not diagnostic.exists():diagnose(bench,Path(cfg['prepared']),diagnostic)
            diag=read(diagnostic)
            geometry=geometry_audit(bench,r)
            scope='seen_training18' if cfg.get('sku_development_plan','').endswith('capacity18_training_plan.json') else 'reused_development9'
            checks.append(dict(name=folder.name,step=int(bench.name.split('_')[-1]),scope=scope,
                **{k:r[k] for k in ('trials','successes','collisions','wrong_pickups','by_sku')},
                safety_stops=sum(t['status']=='error' for t in r['results']),
                geometry_categories=geometry['categories'],
                state_clipped_rows=sum(t.get('state_clipped_rows',0) for t in diag['records']),
                benchmark=str(path),benchmark_sha256=digest(path),records_audit_sha256=digest(proof)))
    result=dict(updated_at=timestamp(),training=training,checks=checks,accepted_model=False,
        totals=dict(training_updates=sum(t['updates'] for t in training),completed_full_task_trials=sum(r['trials'] for r in checks)),
        note='Training-layout scores and reused development scores must remain separate; no formal acceptance yet')
    write(out/'campaign_summary.json',result)
    text='| 实验 | 步数 | 范围 | 成功 | 黄绿/红/蓝白 | 碰撞 | IK保护 |\n|---|---:|---|---:|---|---:|---:|\n'
    for r in checks:
        counts='/'.join(str(r['by_sku'][s]['successes']) for s in ('wtnmc_box','wznnhz_box','ylcnn_box'))
        text+=f"| {r['name']} | {r['step']} | {r['scope']} | {r['successes']}/{r['trials']} | {counts} | {r['collisions']} | {r['safety_stops']} |\n"
    document=out/'PROGRESS.md';content=document.read_text().split('\n## 实际检查结果')[0]
    document.write_text(content+'\n## 实际检查结果\n\n更新时间：'+timestamp()+'。所有已完成检查的动作日志/视频已核验，失败计入分母。\n\n'+text)
    print(json.dumps(result['totals']))


def prompt_diagnose(out,arm,step):
    import numpy as np
    from tcb710_sku_mechanism_probe import prompts
    prepared=out/'prepared_effective631';manifest=read(prepared/'data_manifest.json')
    plan=copy.deepcopy(read(out/'plan.json'));plan['prepared']=str(prepared)
    plan['manifest_sha256']=digest(prepared/'data_manifest.json')
    active={r['episode'] for r in read(out/'accepted_branches12/collection_result.json')['results']}
    groups={}
    for r in manifest['train']:
        if r['source'] in active:groups.setdefault(r['counterfactual_snapshot_group_id'],[]).append(r)
    for key,rows in groups.items():
        assert len(rows)==3 and len({r['paired_recovery_frame'] for r in rows})==1
        plan['prompt_groups'].append(dict(kind='policy_recovery',group=key,frame=rows[0]['paired_recovery_frame'],rows=rows))
    assert len(plan['prompt_groups'])==16
    checkpoint=out/arm/f'step_{step:06d}.pt'
    plan['checkpoints']['r25']=str(checkpoint);plan['checkpoint_sha256']['r25']=digest(checkpoint)
    target=out/f'{arm}_diagnostic_{step:06d}';target.mkdir(exist_ok=False)
    write(target/'plan.json',plan);prompts(target,'r25')
    raw=read(target/'prompts_r25.json');eligible={}
    for index in range(16):
        records=[r for r in raw['records'] if r['group_index']==index and r['seed']==plan['noise_seeds'][0]]
        labels=[np.asarray(r['expert_action']) for r in records]
        eligible[index]=min(float(np.linalg.norm(a[:,:3]-b[:,:3],axis=1).mean()) for a,b in itertools.combinations(labels,2))>=.005
    report={}
    for label,indices in [('initial',range(6)),('old_recovery',range(6,12)),('new_recovery',range(12,16))]:
        records=[r for r in raw['records'] if r['group_index'] in indices and eligible[r['group_index']]]
        errors=np.concatenate([np.abs(np.asarray(r['prediction'])[:16,:3]-np.asarray(r['expert_action'])[:16,:3]) for r in records])
        report[label]=dict(trials=len(records),correct=sum(r['closest_expert']==r['target_sku'] for r in records),
            mean_absolute_xyz_error_first16_m=errors.mean(0).tolist(),
            prompt_distance_mean_m=float(np.mean([r['prompt_distance_mean_m'] for r in records])),
            noise_distance_mean_m=float(np.mean([r['noise_distance_mean_m'] for r in records])),
            by_sku={s:dict(trials=sum(r['target_sku']==s for r in records),correct=sum(r['target_sku']==s and r['closest_expert']==s for r in records)) for s in manifest['instruction_by_sku']})
    write(target/'qualified_summary.json',dict(completed=True,checkpoint_sha256=digest(checkpoint),
        total_full_denoising_predictions=len(raw['records']),reports=report,training_only_not_generalization=True))
    print(json.dumps(report,indent=2))


def correction_diagnose(out,arm,step):
    """Fixed train-state predictions against the11 added expert continuations."""
    import numpy as np
    from tcb710_native_data import read_native_episode,image_from_raw,normalizers,prepared_stats,text_context
    from tcb710_native_model import load_model
    from tcb710_native_online import infer
    prepared=out/'capacity59_prepared';manifest=read(prepared/'data_manifest.json')
    sources=manifest['train'][48:];assert len(sources)==11
    checkpoint=out/arm/f'step_{step:06d}.pt'
    target=out/f'{arm}_corrections_{step:06d}';target.mkdir(exist_ok=False)
    seeds=[20261106071,20261106072]
    write(target/'plan.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
        manifest_sha256=digest(prepared/'data_manifest.json'),noise_seeds=seeds,frame=0,
        denoise_steps=20,source_rows=sources,script_sha256=digest(Path(__file__)),
        training_only_not_generalization=True,score='physical prefix16 errors, no branch-selection score from a single expert label'))
    model=load_model(checkpoint);stats=prepared_stats(prepared);sn,an=normalizers(stats)
    records=[]
    for row in sources:
        episode=read_native_episode(row);state=episode['states'][0]
        image=image_from_raw(row['source'],0,manifest['image_preprocessing'])
        expert=episode['actions'][:32];assert len(expert)==32
        for seed in seeds:
            prediction=infer(model,image,state,sn,an,text_context(row['instruction']),seed,20,True)
            error=prediction[:16]-expert[:16]
            records.append(dict(source=row['source'],source_sha256=row['sha256'],target_sku=row['target_sku'],
                seed=seed,prediction=prediction.tolist(),expert_action=expert.tolist(),
                xyz_mae_m=np.abs(error[:,:3]).mean(0).tolist(),
                xyz_euclidean_mean_m=float(np.linalg.norm(error[:,:3],axis=1).mean()),
                rotation_euclidean_mean_rad=float(np.linalg.norm(error[:,3:6],axis=1).mean()),
                gripper_mae=float(np.abs(error[:,6]).mean())))
        print('[CORRECTION]',arm,len(records)//2,'/11',row['target_sku'],flush=True)
    report={}
    for sku in ['all',*manifest['instruction_by_sku']]:
        selected=[r for r in records if sku=='all' or r['target_sku']==sku]
        report[sku]=dict(predictions=len(selected),
            xyz_mae_m=np.mean([r['xyz_mae_m'] for r in selected],axis=0).tolist(),
            xyz_euclidean_mean_m=float(np.mean([r['xyz_euclidean_mean_m'] for r in selected])),
            rotation_euclidean_mean_rad=float(np.mean([r['rotation_euclidean_mean_rad'] for r in selected])),
            gripper_mae=float(np.mean([r['gripper_mae'] for r in selected])))
    write(target/'summary.json',dict(completed=True,training_only_not_generalization=True,reports=report,records=records))
    print(json.dumps(report,indent=2))


def aligned_open_diagnose(out,arm,step):
    from tcb710_sku_mechanism_probe import controls
    from tcb710_native_model import checkpoint_metadata
    checkpoint=out/arm/f'step_{step:06d}.pt'
    plan=copy.deepcopy(read(PRIOR/'mechanism_probe_v1/aligned_open/plan.json'))
    assert len(plan['control_cases'])==9
    plan['checkpoints']['r25']=str(checkpoint);plan['checkpoint_sha256']['r25']=digest(checkpoint)
    plan['control_checkpoint_tag']='r25'
    plan['prepared']=checkpoint_metadata(checkpoint)['prepared']
    plan['actual_model']=dict(arm=arm,step=step)
    plan['purpose']='same9 aligned_open train states, closure_and_lift_diagnostic_not_full_task_acceptance'
    target=out/f'{arm}_aligned_open_{step:06d}';target.mkdir(exist_ok=False)
    write(target/'plan.json',plan);controls(target,'model',9)


def noise_diagnose(out,arm,step):
    """Probe original flow reconstruction across noise levels, without updates."""
    import numpy as np
    import torch
    from tcb710_native_data import Samples,episodes_from_manifest,prepared_stats,normalizers
    from tcb710_native_model import load_model,condition
    prepared=out/'capacity52_local_prepared';manifest=read(prepared/'data_manifest.json')
    rows,_=episodes_from_manifest(manifest);samples=Samples(rows,prepared_stats(prepared))
    _,action_norm=normalizers(prepared_stats(prepared))
    checkpoint=out/arm/f'step_{step:06d}.pt';target=out/f'{arm}_noise_{step:06d}'
    target.mkdir(exist_ok=False);seeds=[20261106071,20261106072];levels=[.25,.5,.75,.9,1.]
    write(target/'plan.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),
        data_manifest_sha256=digest(prepared/'data_manifest.json'),frame=0,noise_seeds=seeds,
        requested_sigmas=levels,training_only=True,new_training=False,
        metric='single_timestep_clean_reconstruction_from_corrupted_expert_actions_not_full_denoising_or_success',
        source_script_sha256=digest(Path(__file__))))
    model=load_model(checkpoint);scheduler=model.train_action_scheduler;records=[]
    with torch.no_grad():
        for index in [*range(18),*range(36,52)]:
            sample=samples.get(index,0);conditioned=condition(model,sample)
            actions=sample['action'].to(model.device,model.torch_dtype)
            scale=action_norm.scale.to(model.device,torch.float32)
            kind='initial' if index<18 else 'high_branch' if index<48 else 'local_alignment'
            for seed in seeds:
                torch.manual_seed(seed);noise=torch.randn_like(actions)
                for level in levels:
                    timestep=torch.full((1,),level*scheduler.num_train_timesteps,device=model.device,dtype=model.torch_dtype)
                    noisy=scheduler.add_noise(actions,noise,timestep)
                    velocity=model._denoise_action_with_video_cache(latents_action=noisy,timestep_action=timestep,**conditioned)
                    ideal=scheduler.training_target(actions,noise,timestep)
                    effective_sigma=(timestep/scheduler.num_train_timesteps).to(actions.dtype).float()
                    clean=noisy.float()-effective_sigma.reshape(1,1,1)*velocity.float()
                    error=(clean-actions.float())/scale
                    records.append(dict(kind=kind,episode=index,source=rows[index]['source'],target_sku=rows[index]['target_sku'],
                        noise_seed=seed,requested_sigma=level,effective_sigma=float(effective_sigma.item()),
                        original_scheduler_weight=float(scheduler.training_weight(timestep)),
                        normalized_velocity_mse=float((velocity.float()-ideal.float()).square().mean()),
                        clean_xyz_mae_first16_m=error[0,:16,:3].abs().mean(0).cpu().tolist()))
            print('[NOISE]',arm,index,kind,flush=True)
    report=[]
    for kind in ['initial','high_branch','local_alignment']:
        for level in levels:
            selected=[r for r in records if r['kind']==kind and r['requested_sigma']==level]
            report.append(dict(kind=kind,sigma=level,predictions=len(selected),
                xyz_mae_m=np.mean([r['clean_xyz_mae_first16_m'] for r in selected],axis=0).tolist(),
                normalized_velocity_mse=float(np.mean([r['normalized_velocity_mse'] for r in selected]))))
    write(target/'summary.json',dict(completed=True,single_timestep_diagnostic_not_acceptance=True,reports=report,records=records))
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['prepare-capacity','prepare-dagger','audit-dagger','prepare-local','summarize','diagnose','corrections','aligned-open','noise'])
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--arm',default='qualified8');p.add_argument('--step',type=int,default=400)
    a=p.parse_args()
    if a.operation=='prepare-capacity':prepare_capacity(a.out.resolve())
    elif a.operation=='prepare-dagger':prepare_dagger(a.out.resolve())
    elif a.operation=='audit-dagger':audit_dagger(a.out.resolve())
    elif a.operation=='prepare-local':prepare_local_curriculum(a.out.resolve())
    elif a.operation=='summarize':summarize(a.out.resolve())
    elif a.operation=='corrections':correction_diagnose(a.out.resolve(),a.arm,a.step)
    elif a.operation=='aligned-open':aligned_open_diagnose(a.out.resolve(),a.arm,a.step)
    elif a.operation=='noise':noise_diagnose(a.out.resolve(),a.arm,a.step)
    else:prompt_diagnose(a.out.resolve(),a.arm,a.step)


if __name__=='__main__':main()
