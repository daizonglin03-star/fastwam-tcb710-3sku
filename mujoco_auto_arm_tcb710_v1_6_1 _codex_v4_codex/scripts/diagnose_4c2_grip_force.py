#!/usr/bin/env python3
"""Read-only MuJoCo 3.16 contact-force audit for a recorded TCB710+4C2 Episode.

Uses reconstructed, not actual recorded, 20 Hz physics solver contact forces.
Do not use its force magnitudes as exact substep peaks or as hardware calibration.

Typical usage:
    python scripts/diagnose_4c2_grip_force.py outputs/tcb710_grasp_guard_test002 \
      --out outputs/grasp_guard_force_analysis
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def aggregate_forces(mj, model, data, can_geom, pad_ids):
    """Compute solver forces on each pad/can pair in the contact frame.

    Only magnitudes of normal/tangential forces are used here, deliberately
    avoiding claims about signed forces on geom1/geom2.  Contact friction is
    supplied by the MuJoCo solver's *combined* contact parameters.
    """
    forces = {name: {"normal_n": 0.0, "tangential_n": 0.0,
                     "friction_capacity_n": 0.0, "contact_count": 0,
                     "vertical_contact_force_magnitude_n": 0.0,
                     "contact_z_values_m": [], "normal_z_absolute": []}
              for name in pad_ids}
    table_contacts = 0
    for k in range(int(data.ncon)):
        c = data.contact[k]
        a, b = int(c.geom1), int(c.geom2)
        if can_geom not in (a, b):
            continue
        pad_name = next((name for name, gid in pad_ids.items() if gid in (a,b)), None)
        if pad_name is None:
            table_contacts += 1
            continue
        contact_force = np.zeros(6, dtype=np.float64)
        mj.mj_contactForce(model, data, k, contact_force)
        normal = max(0.0, float(contact_force[0]))
        tangential = float(np.linalg.norm(contact_force[1:3]))
        mu = max(0.0, float(np.asarray(c.friction)[0]))
        frame = np.asarray(c.frame, dtype=float).reshape(3,3)
        force_world = frame.T @ contact_force[:3]
        rec = forces[pad_name]
        rec['contact_count'] += 1
        rec['normal_n'] += normal
        rec['tangential_n'] += tangential
        rec['friction_capacity_n'] += mu*normal
        rec['vertical_contact_force_magnitude_n'] += abs(float(force_world[2]))
        rec['contact_z_values_m'].append(float(np.asarray(c.pos)[2]))
        rec['normal_z_absolute'].append(abs(float(frame[0,2])))
    return forces, table_contacts


def first_step(rows, predicate):
    return next((r['step'] for r in rows if predicate(r)), None)


def phase_ranges(episode):
    src = episode/'episode_summary.json'
    if not src.is_file():
        return [], {}
    summary = json.loads(src.read_text(encoding='utf-8'))
    ranges = []
    for item in summary.get('skill_results', []):
        if all(k in item for k in ('name','start_step','end_step')):
            ranges.append((str(item['name']),int(item['start_step']),int(item['end_step'])))
    return ranges, summary


def phase(step, ranges):
    for name,a,b in ranges:
        if a <= step < b:
            return name
    return 'other'


def diagnose(episode, output, *, closing_only=False):
    import mujoco as mj
    from autoarm.tcb710_model import build_xml
    from autoarm.gripper_4c2 import FINGER_CONTACT_NAMES, MASTER_JOINT, GRIPPER_ACTUATOR

    episode = Path(episode).resolve()
    output = Path(output).resolve()
    src = episode/'physics_states.npz'
    if not src.is_file():
        raise FileNotFoundError(f'Missing physics trace: {src}')
    if output == episode or episode in output.parents:
        raise ValueError('Analysis output directory must be outside original Episode')
    from autoarm.tcb710_model import scene_kwargs_from_episode
    model = mj.MjModel.from_xml_string(build_xml(**scene_kwargs_from_episode(episode)))
    data = mj.MjData(model)
    obj = mj.mjtObj
    def objid(kind, name):
        v = int(mj.mj_name2id(model,kind,name))
        if v < 0:
            raise ValueError(f'Robot model missing {name}')
        return v
    can_geom = objid(obj.mjOBJ_GEOM,'can_geom')
    can_body = objid(obj.mjOBJ_BODY,'Can')
    pads = {name:objid(obj.mjOBJ_GEOM,name) for name in FINGER_CONTACT_NAMES}
    master = objid(obj.mjOBJ_JOINT,MASTER_JOINT)
    motor = objid(obj.mjOBJ_ACTUATOR,GRIPPER_ACTUATOR)
    eef_site = objid(obj.mjOBJ_SITE,'eef_site')
    master_qpos=int(model.jnt_qposadr[master])
    mass=float(model.body_mass[can_body]); weight_n=mass*abs(float(model.opt.gravity[2]))
    spans, summary = phase_ranges(episode)
    with np.load(src,allow_pickle=False) as saved:
        required=('qpos','qvel','ctrl','sim_time_s','control_step')
        missing=set(required)-set(saved.files)
        if missing: raise ValueError(f'Physics trace missing fields: {sorted(missing)}')
        states={key:np.asarray(saved[key]).copy() for key in required}
        if 'qacc_warmstart' in saved.files:
            states['qacc_warmstart']=np.asarray(saved['qacc_warmstart']).copy()
    n=len(states['control_step'])
    if (states['qpos'].shape!=(n,model.nq) or
        states['qvel'].shape!=(n,model.nv) or
        states['ctrl'].shape!=(n,model.nu)):
        raise ValueError('Saved physics state incompatible with compiled TCB710+4C2 model')
    if not np.array_equal(states['control_step'],np.arange(n)):
        raise ValueError('Expected consecutive control-step indices starting at zero')
    rows=[]
    initial_can_xy=None
    for i in range(n):
        label=phase(i,spans)
        if closing_only and label!='GRASP':
            continue
        data.qpos[:]=states['qpos'][i]
        data.qvel[:]=states['qvel'][i]
        data.ctrl[:]=states['ctrl'][i]
        data.time=float(states['sim_time_s'][i])
        if 'qacc_warmstart' in states:
            data.qacc_warmstart[:]=states['qacc_warmstart'][i]
        mj.mj_forward(model,data)
        can=np.asarray(data.xpos[can_body],dtype=float).copy()
        if initial_can_xy is None: initial_can_xy=can[:2].copy()
        eef=np.asarray(data.site_xpos[eef_site],dtype=float)
        body_z = np.asarray(data.xmat[can_body]).reshape(3,3)[:,2]
        tilt=float(np.degrees(np.arccos(np.clip(body_z[2],-1,1))))
        per_pad,table_contacts=aggregate_forces(mj,model,data,can_geom,pads)
        left,right=(per_pad[name] for name in FINGER_CONTACT_NAMES)
        center_positions=[np.asarray(data.geom_xpos[pads[k]],dtype=float)
                          for k in FINGER_CONTACT_NAMES]
        target=float(data.ctrl[motor]); actual=float(data.qpos[master_qpos])
        cap=left['friction_capacity_n']+right['friction_capacity_n']
        rows.append({
            'step':i,'time_s':float(data.time),'phase':label,
            'can_z_m':float(can[2]),'eef_z_m':float(eef[2]),
            'eef_minus_can_z_m':float(eef[2]-can[2]),
            'can_tilt_deg':tilt,
            'can_xy_shift_m':float(np.linalg.norm(can[:2]-initial_can_xy)),
            'left_pad_normal_n':left['normal_n'],
            'right_pad_normal_n':right['normal_n'],
            'min_pad_normal_n':min(left['normal_n'],right['normal_n']),
            'sum_pad_normal_n':left['normal_n']+right['normal_n'],
            'left_pad_tangent_n':left['tangential_n'],
            'right_pad_tangent_n':right['tangential_n'],
            'friction_capacity_upperbound_n':cap,
            'friction_capacity_to_weight_upperbound':cap/max(weight_n,1e-10),
            'both_pads_active':int(left['normal_n']>1e-6 and right['normal_n']>1e-6),
            'left_pad_contact_count':left['contact_count'],
            'right_pad_contact_count':right['contact_count'],
            'other_can_contacts':table_contacts,
            'contact_z_mean_m':float(np.mean(left['contact_z_values_m']+right['contact_z_values_m']))
                 if left['contact_z_values_m']+right['contact_z_values_m'] else float('nan'),
            'pad_centers_gap_m':float(np.linalg.norm(center_positions[0]-center_positions[1])),
            'pad_mid_xy_error_m':float(np.linalg.norm((center_positions[0]+center_positions[1])[:2]/2-can[:2])),
            'pad_mid_minus_can_z_m':float((center_positions[0][2]+center_positions[1][2])/2-can[2]),
            'motor_target_angle_rad':target,
            'motor_actual_angle_rad':actual,
            'motor_target_minus_actual_rad':target-actual,
            'motor_actuator_force_n_m':float(data.actuator_force[motor]),
        })
    if not rows: raise RuntimeError('No analysis steps found in Episode')
    active=[r for r in rows if r['both_pads_active']]
    grasp=[r for r in rows if r['phase']=='GRASP']
    active_grasp=[r for r in grasp if r['both_pads_active']]
    result={
        'episode':str(episode),'recorded_status':summary.get('status'),
        'control_samples':len(rows),'grasp_samples':len(grasp),
        'model_mass_can_kg':mass,'gravity_m_s2':abs(float(model.opt.gravity[2])),
        'can_weight_newton':weight_n,
        'gripper_actuator_force_limit_n_m':[float(x) for x in model.actuator_forcerange[motor]],
        'first_both_pads_active_step':first_step(grasp,lambda r: bool(r['both_pads_active'])),
        'max_min_normal_grasp_n':max((r['min_pad_normal_n'] for r in grasp),default=0),
        'median_min_normal_when_both_n':float(np.median([r['min_pad_normal_n'] for r in active_grasp])) if active_grasp else None,
        'max_friction_capacity_to_weight_upperbound_grasp':max((r['friction_capacity_to_weight_upperbound'] for r in grasp),default=0),
        'last_grasp_sample':grasp[-1] if grasp else None,
        'last_sample':rows[-1],
        'notes':[
            'Read-only reconstruction from 20 Hz qpos/qvel/ctrl snapshots using mj_forward.',
            'Contact normal forces can differ from original MuJoCo substep forces and omit short peaks.',
            'Friction capacity is an approximate UPPER BOUND (mu * normal); it is not verified lifting force.',
            'Two pad contacts do not guarantee stable force closure or upward support.',
            'Do not change geometry, friction, motor force limit or action semantics before reviewing these values.',
        ],
    }
    output.mkdir(parents=True,exist_ok=True)
    with (output/'grip_force_timeline.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (output/'grip_force_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('[4C2 FORCE] samples=',len(rows),'grasp=',len(grasp),'can_weight_N=',round(weight_n,3))
    print('[4C2 FORCE] first_both_pad_forces_step=',result['first_both_pads_active_step'])
    print('[4C2 FORCE] max_min_normal_N=',round(result['max_min_normal_grasp_n'],4),
          'median_when_both_N=',round(result['median_min_normal_when_both_n'] or 0,4))
    print('[4C2 FORCE] max_muN/weight_upperbound=',round(result['max_friction_capacity_to_weight_upperbound_grasp'],3))
    for name,r in [('end_grasp',result['last_grasp_sample']),('last',result['last_sample'])]:
        if r:
            print('[4C2 FORCE]',name,'step=',r['step'],'normal_left/right_N=',
                  round(r['left_pad_normal_n'],4),round(r['right_pad_normal_n'],4),
                  'target/actual_rad=',round(r['motor_target_angle_rad'],4),
                  round(r['motor_actual_angle_rad'],4),
                  'pad_contact=',r['both_pads_active'])
    print('[4C2 FORCE] saved:',output/'grip_force_summary.json',output/'grip_force_timeline.csv')
    return result


def main():
    p=argparse.ArgumentParser(description='Read-only grip contact normal-force audit')
    p.add_argument('episode',help='Existing Episode directory with physics_states.npz')
    p.add_argument('--out',required=True,help='Output directory separate from Episode')
    p.add_argument('--grasp-only',action='store_true',help='Limit reconstructed rows to GRASP phase')
    a=p.parse_args()
    diagnose(a.episode,a.out,closing_only=a.grasp_only)


if __name__=='__main__': main()
