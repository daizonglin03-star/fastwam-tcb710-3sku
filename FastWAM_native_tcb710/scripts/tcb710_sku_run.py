#!/usr/bin/env python3
"""Run one user-selected SKU in a freshly permuted and jittered scene."""
import argparse
from pathlib import Path

from tcb710_native_data import ROOT, read, prepared_stats
from tcb710_native_model import checkpoint_metadata, load_model
from tcb710_three_sku_plan import DEFAULT_SPEC, build_plan, validate_layout
from tcb710_sku_online import rollout_sku


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sku',choices=['wtnmc_box','wznnhz_box','ylcnn_box'])
    p.add_argument('--prompt',help='Registered task instruction; passed as the actual model text condition')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,
                   default=ROOT/'checkpoints/tcb710_three_sku/fastwam_tcb710_three_sku.pt')
    p.add_argument('--scene-seed',type=int,help='Omit to draw a new random scene on each run')
    p.add_argument('--spec',type=Path,default=DEFAULT_SPEC,
                   help='Versioned source layout and registered prompts')
    p.add_argument('--action-seed',type=int,default=2026110500)
    p.add_argument('--chunk-steps',type=int,default=16)
    p.add_argument('--denoise-steps',type=int,default=20)
    p.add_argument('--fixed-noise',action='store_true',
                   help='Reuse the same Gaussian at every replan, matching the accepted configuration')
    p.add_argument('--layout',type=Path,
                   help='Optional JSON mapping every SKU to a source XY; all must lie within the supported three slots')
    p.add_argument('--record-native',action='store_true',help='Record both original 640x480 cameras with the actual prompt')
    a=p.parse_args()
    if not 1 <= a.chunk_steps <= 32 or a.denoise_steps <= 0:
        p.error('Use 1 <= --chunk-steps <= 32 and --denoise-steps > 0')
    if a.out.exists():
        p.error('Choose a fresh output directory')
    if not a.checkpoint.is_file():
        p.error(f'Checkpoint does not exist: {a.checkpoint}')
    if a.scene_seed is None:
        import secrets
        a.scene_seed=secrets.randbelow(2**31-1)
    spec=read(a.spec)
    spec['single_dataset']['development'].update(seed=a.scene_seed,layout_groups=1)
    plan=build_plan(spec,'single','development')
    layout=plan['layouts'][0]
    metadata=checkpoint_metadata(a.checkpoint)
    stats=prepared_stats(Path(metadata['prepared']))
    if not (a.sku or a.prompt):
        p.error('Provide --prompt or --sku')
    if a.prompt:
        registered={text:sku for sku,text in spec['instruction_by_sku'].items()}
        registered.update({text:sku for sku,text in stats.get('instruction_by_sku',{}).items()})
        if a.prompt not in registered:
            p.error('Use a registered instruction: '+ ' | '.join(registered))
        selected=registered[a.prompt]
        if a.sku and a.sku != selected:
            p.error('The supplied SKU and prompt identify different targets')
        a.sku=selected
    task=next(r for r in plan['records'] if r['target_sku']==a.sku)
    request=dict(layout,**{k:v for k,v in task.items() if k not in layout},seed=a.scene_seed,action_seed=a.action_seed)
    if a.layout:
        import hashlib,json
        request['initial_positions_xy_m']=read(a.layout)
        validate_layout(request['initial_positions_xy_m'],spec['scene_design'])
        request['layout_fingerprint']=hashlib.sha256(json.dumps(request['initial_positions_xy_m'],sort_keys=True).encode()).hexdigest()
    if a.prompt:
        request['policy_instruction']=a.prompt
    request['record_native']=a.record_native
    print('Scene seed:',a.scene_seed,'target:',a.sku,flush=True)
    result=rollout_sku(load_model(a.checkpoint),stats,a.out,request,a.action_seed,
                       denoise_steps=a.denoise_steps,chunk_steps=a.chunk_steps,
                       resample_noise=not a.fixed_noise)
    raise SystemExit(0 if result['grasp_and_place_verified'] else 1)


if __name__=='__main__':
    main()
