#!/usr/bin/env python3
"""Read-only MuJoCo joint stall analysis for TCB710 v1.6 Episode data.

Run this script from the project root after copying it to scripts/:
  python scripts/diagnose_joint_stall.py outputs/tcb710_4c2_test001

It requires the current project's autoarm assets, numpy and mujoco. It does
NOT run env.step(), record frames, change the robot model, or overwrite data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


def setup_root():
    here = Path(__file__).resolve()
    for p in (here.parent, here.parent.parent, Path.cwd()):
        if (p / 'autoarm' / 'tcb710_model.py').exists():
            sys.path.insert(0, str(p))
            return p
    raise SystemExit('Cannot find project root with autoarm/tcb710_model.py')


def fmt(values, digits=3):
    return [round(float(x), digits) for x in values]


def describe(values):
    values = np.asarray(values, dtype=float)
    return {
        'median_abs': fmt(np.median(np.abs(values), axis=0)),
        'max_abs': fmt(np.max(np.abs(values), axis=0)),
    }


def inspect(episode_dir, sample_count=30):
    root = setup_root()
    import mujoco as mj
    from autoarm.tcb710_model import build_xml, MODEL_ROOT, JOINT_NAMES

    path = Path(episode_dir).expanduser().resolve() / 'physics_states.npz'
    if not path.is_file():
        raise FileNotFoundError('Missing saved physics states: ' + str(path))
    with np.load(path, allow_pickle=False) as inp:
        for key in ('qpos', 'qvel', 'ctrl', 'sim_time_s'):
            if key not in inp.files:
                raise ValueError('Episode physics states missing field: ' + key)
        snapshots = {k: np.asarray(inp[k]).copy() for k in inp.files}
    total = len(snapshots['sim_time_s'])
    if total < 2:
        raise ValueError('Episode needs more than one observation')
    arm_ctrl = snapshots['ctrl'][:, :7]
    print('[INFO] Physics snapshots:', total, '| interval: ',
          round(float(np.median(np.diff(snapshots['sim_time_s']))), 6), 's')
    print('[INFO] Rebuilding the existing MuJoCo model without starting a renderer...')
    from autoarm.tcb710_model import scene_kwargs_from_episode
    model = mj.MjModel.from_xml_string(build_xml(**scene_kwargs_from_episode(path.parent)))
    data = mj.MjData(model)
    if (snapshots['qpos'].shape[1] != model.nq or
        snapshots['qvel'].shape[1] != model.nv or
        snapshots['ctrl'].shape[1] != model.nu):
        raise ValueError('Episode state does not match current model (nq/nv/nu)! '
                         'Run with the same v1.6 project used for capture.')
    arm_joint_ids=[]
    for name in JOINT_NAMES:
        i = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name)
        if i < 0:
            raise ValueError('Joint not found: ' + name)
        arm_joint_ids.append(i)
    qpos_idx = np.asarray(model.jnt_qposadr[arm_joint_ids], dtype=int)
    qvel_idx = np.asarray(model.jnt_dofadr[arm_joint_ids], dtype=int)
    qpos = snapshots['qpos'][:, qpos_idx]
    qvel = snapshots['qvel'][:, qvel_idx]
    window = min(100, total - 1)
    last = slice(total - window, total)
    jreport = []
    for j, name in enumerate(JOINT_NAMES):
        u=arm_ctrl[last, j]
        signs = {'positive': int(np.count_nonzero(u>=39.9)),
                 'negative': int(np.count_nonzero(u<=-39.9))}
        jreport.append({
            'name': name, 'initial_rad': float(qpos[0,j]),
            'end_rad': float(qpos[-1,j]),
            'range_rad': float(np.ptp(qpos[:,j])),
            'end_100_mean_ctrl': float(np.mean(u)),
            'end_100_saturated_fraction': float(np.mean(np.abs(u)>=39.9)),
            'end_100_positive_saturation_steps': signs['positive'],
            'end_100_negative_saturation_steps': signs['negative'],
            'end_100_max_abs_velocity_rad_s': float(np.max(np.abs(qvel[last,j]))),
            'end_100_rms_velocity_rad_s': float(np.sqrt(np.mean(qvel[last,j]**2))),
        })

    # Repopulate physics state without ever taking new simulator steps.
    sample_ids = sorted(set([0, 1, total-1] +
        np.linspace(max(0,total-window),total-1,min(window,sample_count),dtype=int).tolist()))
    bias=[]; constraint=[]; passive=[]; actuator=[]; singular_position=[]
    max_contact_force=[]; num_contacts=[]; contacts=Counter()
    full_svals=[]
    site_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, 'eef_site')
    if site_id < 0:
        raise ValueError('Missing eef_site')
    for k in sample_ids:
        data.qpos[:] = snapshots['qpos'][k]
        data.qvel[:] = snapshots['qvel'][k]
        data.ctrl[:] = snapshots['ctrl'][k]
        data.time = float(snapshots['sim_time_s'][k])
        for field in ('act','qacc_warmstart','qfrc_applied','xfrc_applied'):
            if field in snapshots:
                target = getattr(data, field, None)
                if target is not None and np.asarray(target).shape == snapshots[field][k].shape:
                    target[:] = snapshots[field][k]
        mj.mj_forward(model, data)
        bias.append(data.qfrc_bias[qvel_idx].copy())
        constraint.append(data.qfrc_constraint[qvel_idx].copy())
        passive.append(data.qfrc_passive[qvel_idx].copy())
        actuator.append(data.qfrc_actuator[qvel_idx].copy())
        jp = np.zeros((3,model.nv)); jr = np.zeros_like(jp)
        mj.mj_jacSite(model,data,jp,jr,site_id)
        singular_position.append(np.linalg.svd(jp[:,qvel_idx],compute_uv=False))
        full_svals.append(np.linalg.svd(np.vstack((jp[:,qvel_idx],jr[:,qvel_idx])),compute_uv=False))
        num_contacts.append(int(data.ncon))
        fs=[]
        for i in range(int(data.ncon)):
            con=data.contact[i]
            g1=mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,int(con.geom1)) or str(con.geom1)
            g2=mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,int(con.geom2)) or str(con.geom2)
            contacts[' | '.join(sorted((g1,g2)))] += 1
            force = np.zeros(6)
            mj.mj_contactForce(model,data,i,force)
            fs.append(float(abs(force[0])))
        max_contact_force.append(max(fs,default=0.0))
    bias=np.asarray(bias)
    constraint=np.asarray(constraint)
    passive=np.asarray(passive)
    actuator=np.asarray(actuator)
    singular_position=np.asarray(singular_position)
    full_svals=np.asarray(full_svals)
    report={
        'note':'Read-only reconstruction from saved MuJoCo physical snapshots; '
               'qfrc_bias and constraints are recomputed with mj_forward at sampled states.',
        'episode':str(path.parent), 'sample_count':len(sample_ids),
        'control_steps':total-1,
        'joints':jreport,
        'physics_forces':{
            'bias':describe(bias),
            'constraint':describe(constraint),
            'passive':describe(passive),
            'actuator':describe(actuator),
        },
        'jacobian':{
            'minimum_position_singular_value':float(np.min(singular_position[:,-1])),
            'minimum_6d_singular_value':float(np.min(full_svals[:,-1])),
            'last_position_singular_values':fmt(singular_position[-1],5),
            'last_6d_singular_values':fmt(full_svals[-1],5),
        },
        'contacts':{
            'max_contacts_at_sample':max(num_contacts),
            'max_normal_force_N':float(max(max_contact_force)),
            'frequent_pairs':contacts.most_common(12),
        },
        'inertial_warning':'The original link7 URDF reports COM z=-0.5257m (far from STL). '
                           'Do not arbitrarily change this without verifying its physical units.'
    }
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',help='Existing Episode directory containing physics_states.npz')
    parser.add_argument('--samples',type=int,default=30,
                        help='Sample up to this many steps from final 100 control steps')
    parser.add_argument('--out',type=Path,default=None,
                        help='Optional separate JSON report file; never overwrite original data')
    args=parser.parse_args()
    if not 3<=args.samples<=100:
        parser.error('--samples must be between 3 and 100')
    result=inspect(args.episode,args.samples)
    print('\nJOINTS (last 100 steps):')
    for j in result['joints']:
        print('%s: end=%.5f rad, span=%.5f rad, sat=%.0f%% (+%d/-%d), '
              'v_rms=%.3f rad/s, |v|max=%.3f rad/s' %
              (j['name'],j['end_rad'],j['range_rad'],
               j['end_100_saturated_fraction']*100,
               j['end_100_positive_saturation_steps'],
               j['end_100_negative_saturation_steps'],
               j['end_100_rms_velocity_rad_s'],j['end_100_max_abs_velocity_rad_s']))
    print('\nRECONSTRUCTED FORCES (per joint 1..7, sampled states):')
    for k,x in result['physics_forces'].items():
        print(k, 'median_abs=', x['median_abs'], 'max_abs=',x['max_abs'])
    print('\nJACOBIAN:',result['jacobian'])
    print('CONTACTS:',result['contacts'])
    if args.out:
        if args.out.resolve().exists():
            raise FileExistsError('Output already exists; refusing to overwrite: '+str(args.out))
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
        print('\nREPORT:',args.out)
    print('\nINTERPRETATION:')
    print('- If saturation repeatedly flips between +40 and -40 and qvel is large: suspect PD instability / fast oscillation.')
    print('- If |qfrc_bias| is near/above 40: suspect dynamic bias or original URDF inertial parameters.')
    print('- If constraints/contact forces are huge: suspect collisions, initial penetration, or gripper mimic linkage.')
    print('- If the smallest position Jacobian singular value is near zero: suspect an initial IK singularity.')
    print('- Do NOT increase the torque limit or relax the position tolerance until the cause is confirmed.')


if __name__ == '__main__':
    main()
