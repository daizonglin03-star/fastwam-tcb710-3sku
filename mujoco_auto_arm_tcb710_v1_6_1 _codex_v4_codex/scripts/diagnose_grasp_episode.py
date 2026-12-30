#!/usr/bin/env python3
"""Diagnose 4C2/TCB710 grasp using one SAVED MuJoCo physics trace.

Read-only: this tool never modifies the original Episode and does not need a
renderer. It recompiles the currently installed robot scene and reconstructs
contact geometry from the stored qpos/qvel at each 20 Hz observation.

Usage:
  python scripts/diagnose_grasp_episode.py outputs/tcb710_pickplace_test001 \
      --out outputs/grasp_diagnosis_test001
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

# Run directly with `python scripts/diagnose_grasp_episode.py` from the project.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoarm.tcb710_model import build_xml
from autoarm.gripper_4c2 import FINGER_CONTACT_NAMES


def tilt_degrees(z_axis):
    z = np.asarray(z_axis, dtype=float)
    norm = float(np.linalg.norm(z))
    if norm < 1e-10:
        raise ValueError('Invalid object axis')
    return float(np.degrees(np.arccos(np.clip(z[2] / norm, -1.0, 1.0))))


def first_step(rows, predicate, *, start, end):
    for r in rows:
        if start <= r['step'] <= end and predicate(r):
            return int(r['step'])
    return None


def _id(mj, model, obj, name):
    val = int(mj.mj_name2id(model, obj, name))
    if val < 0:
        raise RuntimeError('Required MuJoCo object missing: '+name)
    return val


def _phase(s, spans):
    for name, start, end in spans:
        if start <= s < end:
            return name
    return 'outside_task'


def _load_spans(episode_dir):
    path = episode_dir / 'episode_summary.json'
    if not path.is_file():
        return [], {}
    summary = json.loads(path.read_text(encoding='utf-8'))
    spans = []
    for item in summary.get('skill_results', []):
        try:
            spans.append((str(item['name']), int(item['start_step']), int(item['end_step'])))
        except (KeyError, TypeError, ValueError):
            continue
    return spans, summary


def _compact(r):
    return {
        'step':r['step'], 'time_s':r['time_s'], 'phase':r['phase'],
        'can_xyz_m':[r['can_x'],r['can_y'],r['can_z']],
        'can_xy_shift_from_step0_m':r['can_xy_shift_from_step0_m'],
        'can_tilt_deg':r['can_tilt_deg'],
        'eef_xyz_m':[r['eef_x'],r['eef_y'],r['eef_z']],
        'pad_gap_m':r['pad_gap_m'],
        'pad_center_to_can_xy_m':r['pad_mid_xy_offset_m'],
        'pad_center_minus_can_z_m':r['pad_mid_dz_m'],
        'finger_contacts':r['finger_contacts'],
        'can_contact_total':r['can_contact_total'],
    }


def diagnose(episode_dir, output_dir, *, tilt_threshold=20.0, shift_threshold=0.03):
    import mujoco as mj
    episode_dir = Path(episode_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not (episode_dir / 'physics_states.npz').is_file():
        raise FileNotFoundError('No physics_states.npz at '+str(episode_dir))
    if output_dir == episode_dir or episode_dir in output_dir.parents:
        raise ValueError('Output directory must be outside the source Episode')
    output_dir.mkdir(parents=True, exist_ok=True)
    spans, summary = _load_spans(episode_dir)
    from autoarm.tcb710_model import scene_kwargs_from_episode
    model = mj.MjModel.from_xml_string(build_xml(**scene_kwargs_from_episode(episode_dir)))
    data = mj.MjData(model)
    objid = _id(mj,model,mj.mjtObj.mjOBJ_BODY,'Can')
    can_geom = _id(mj,model,mj.mjtObj.mjOBJ_GEOM,'can_geom')
    eef_id = _id(mj,model,mj.mjtObj.mjOBJ_SITE,'eef_site')
    pad_ids = [_id(mj,model,mj.mjtObj.mjOBJ_GEOM,n) for n in FINGER_CONTACT_NAMES]
    with np.load(episode_dir / 'physics_states.npz', allow_pickle=False) as src:
        required = ('qpos','qvel','sim_time_s','control_step')
        missing = sorted(set(required)-set(src.files))
        if missing:
            raise KeyError('Missing physics trace fields: '+str(missing))
        states = {name:np.asarray(src[name]).copy() for name in required}
        for name in ('ctrl','qacc_warmstart'):
            if name in src.files:
                states[name] = np.asarray(src[name]).copy()
    n = len(states['control_step'])
    if states['qpos'].shape != (n, model.nq) or states['qvel'].shape != (n,model.nv):
        raise RuntimeError('Episode physics state shape does not match compiled TCB710+4C2 model. '
                           'Use matching source revision for diagnosis.')
    if not np.array_equal(states['control_step'],np.arange(n)):
        raise ValueError('Nonconsecutive recorded control steps')
    rows=[]
    initial_can_xy=None
    for step in range(n):
        data.qpos[:] = states['qpos'][step]
        data.qvel[:] = states['qvel'][step]
        data.time=float(states['sim_time_s'][step])
        if 'ctrl' in states and states['ctrl'].shape[1:] == data.ctrl.shape:
            data.ctrl[:] = states['ctrl'][step]
        if 'qacc_warmstart' in states and states['qacc_warmstart'].shape[1:] == data.qacc_warmstart.shape:
            data.qacc_warmstart[:] = states['qacc_warmstart'][step]
        mj.mj_forward(model,data)
        can = np.asarray(data.xpos[objid],float).copy()
        eef = np.asarray(data.site_xpos[eef_id],float).copy()
        right = np.asarray(data.geom_xpos[pad_ids[0]],float).copy()
        left = np.asarray(data.geom_xpos[pad_ids[1]],float).copy()
        mid=0.5*(right+left)
        if initial_can_xy is None: initial_can_xy=can[:2].copy()
        can_up = np.asarray(data.xmat[objid],float).reshape(3,3)[:,2]
        fingers = set()
        touching_total = 0
        touching_names=[]
        for j in range(int(data.ncon)):
            contact=data.contact[j]
            pair={int(contact.geom1),int(contact.geom2)}
            if can_geom in pair:
                touching_total+=1
                touching_names.append(mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,
                    int(contact.geom2) if int(contact.geom1)==can_geom else int(contact.geom1)))
                fingers |= pair.intersection(pad_ids)
        r={
            'step':step, 'time_s':float(data.time), 'phase':_phase(step,spans),
            'can_x':float(can[0]),'can_y':float(can[1]),'can_z':float(can[2]),
            'eef_x':float(eef[0]),'eef_y':float(eef[1]),'eef_z':float(eef[2]),
            'can_xy_shift_from_step0_m':float(np.linalg.norm(can[:2]-initial_can_xy)),
            'can_tilt_deg':tilt_degrees(can_up),
            'pad_gap_m':float(np.linalg.norm(right-left)),
            'pad_mid_xy_offset_m':float(np.linalg.norm(mid[:2]-can[:2])),
            'pad_mid_dz_m':float(mid[2]-can[2]),
            'finger_contacts':len(fingers), 'can_contact_total':touching_total,
            'can_contact_geom_names':','.join(sorted({x or '?' for x in touching_names})),
        }
        rows.append(r)
    grasp = next(((a,b) for name,a,b in spans if name=='GRASP'), None)
    lift = next(((a,b) for name,a,b in spans if name=='LIFT'), None)
    begin,end = grasp if grasp is not None else (0,n-1)
    end = min(end,n-1)
    sample_steps = {0, n-1, begin, end}
    if lift is not None:
        sample_steps.update((lift[0],min(lift[1],n-1)))
    events = {
        'first_can_contact_during_grasp_step':first_step(rows,lambda r:r['can_contact_total']>0,start=begin,end=end),
        'first_both_pad_contact_during_grasp_step':first_step(rows,lambda r:r['finger_contacts']==2,start=begin,end=end),
        'first_can_tilt_over_threshold_during_grasp_step':first_step(rows,lambda r:r['can_tilt_deg']>tilt_threshold,start=begin,end=end),
        'first_can_shift_over_threshold_during_grasp_step':first_step(rows,lambda r:r['can_xy_shift_from_step0_m']>shift_threshold,start=begin,end=end),
    }
    sample_steps.update(s for s in events.values() if s is not None)
    result={
        'episode':str(episode_dir),
        'sample_count':n,'sample_rate_hz_estimate':float(1/np.median(np.diff(states['sim_time_s']))) if n>1 else None,
        'source_episode_status':summary.get('status'),
        'source_episode_success':summary.get('success'),
        'grasp_control_step_range':list(grasp) if grasp else None,
        'lift_control_step_range':list(lift) if lift else None,
        'thresholds':{'can_tilt_deg':tilt_threshold,'can_xy_shift_m':shift_threshold},
        'events':events,
        'checkpoints':[_compact(rows[s]) for s in sorted(sample_steps)],
        'max_grasp_tilt_deg':max((r['can_tilt_deg'] for r in rows[begin:end+1]),default=0),
        'max_grasp_xy_shift_m':max((r['can_xy_shift_from_step0_m'] for r in rows[begin:end+1]),default=0),
        'notes':[
            'Contacts are recomputed via mj_forward from saved 20Hz states; not exact substep force traces.',
            'Pad centers are the MuJoCo collision proxies, not laser-measured hardware fingertip surfaces.',
            'Changing robot geometry/model after recording invalidates this reconstruction.',
            'The report does not treat momentary double contact as a stable grasp.',
        ],
    }
    if lift is not None:
        a,b=lift
        a=min(a,n-1);b=min(b,n-1)
        result['lift_tracking']={
            'eef_delta_z_m':rows[b]['eef_z']-rows[a]['eef_z'],
            'can_delta_z_m':rows[b]['can_z']-rows[a]['can_z'],
            'can_delta_z_vs_eef':None if abs(rows[b]['eef_z']-rows[a]['eef_z'])<1e-6 else
                    (rows[b]['can_z']-rows[a]['can_z'])/(rows[b]['eef_z']-rows[a]['eef_z']),
        }
    (output_dir/'grasp_diagnosis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (output_dir/'grasp_timeline.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print('\n[GRASP DIAGNOSIS] Episode:',episode_dir)
    print('[MODEL] TCB710+4C2; no renderer; reconstructed contacts from saved state')
    print('[PHASE] GRASP:',grasp,'LIFT:',lift)
    for key,val in events.items():
        print('[EVENT] %-58s %s'%(key,str(val)))
    print('[GRASP] Max tilt %.2f deg | max XY displacement %.1f mm'%(
        result['max_grasp_tilt_deg'],result['max_grasp_xy_shift_m']*1000))
    for s in sorted(sample_steps):
        r=rows[s]
        print('[STEP %4d] t=%6.2fs %-10s can_tilt=%5.1fdeg shift=%6.1fmm '
              'pads=%d gap=%5.1fmm mid_xy_err=%5.1fmm pad_dz=%+6.1fmm'%(
            s,r['time_s'],r['phase'],r['can_tilt_deg'],
            1000*r['can_xy_shift_from_step0_m'],r['finger_contacts'],
            1000*r['pad_gap_m'],1000*r['pad_mid_xy_offset_m'],1000*r['pad_mid_dz_m']))
    if 'lift_tracking' in result:
        tr=result['lift_tracking']
        print('[LIFT] EEF moved %+6.1fmm, can moved %+6.1fmm'%(
            tr['eef_delta_z_m']*1000,tr['can_delta_z_m']*1000))
    print('[OUTPUT]',output_dir/'grasp_diagnosis.json')
    print('[OUTPUT]',output_dir/'grasp_timeline.csv')
    return result


def main():
    p=argparse.ArgumentParser(description='TCB710/4C2 GRASP geometry diagnostic on saved Episode')
    p.add_argument('episode',help='Directory containing physics_states.npz')
    p.add_argument('--out',required=True,help='Independent output directory (not inside source Episode)')
    p.add_argument('--tilt-threshold-deg',type=float,default=20)
    p.add_argument('--shift-threshold-m',type=float,default=0.03)
    args=p.parse_args()
    diagnose(args.episode,args.out,tilt_threshold=args.tilt_threshold_deg,
             shift_threshold=args.shift_threshold_m)

if __name__=='__main__':
    main()
