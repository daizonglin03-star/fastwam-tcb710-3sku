#!/usr/bin/env python3
"""Quick post-capture guard for TCB710: joint stall/saturation at 20Hz.

This deliberately does not replace substep-rate logging. High-frequency
oscillation can alias at 20 Hz, and this check may miss a substep transient.
It is a warning tool, not proof of stable physical control.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def inspect(episode, last=100):
    import mujoco as mj
    from autoarm.tcb710_model import build_xml, MODEL_ROOT, JOINT_NAMES
    ep=Path(episode)
    with np.load(ep/'physics_states.npz',allow_pickle=False) as z:
        qpos=z['qpos'].copy(); qvel=z['qvel'].copy(); ctrl=z['ctrl'].copy()
    from autoarm.tcb710_model import scene_kwargs_from_episode
    model=mj.MjModel.from_xml_string(build_xml(**scene_kwargs_from_episode(ep)))
    ids=[mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,name) for name in JOINT_NAMES]
    ixq=np.asarray(model.jnt_qposadr[ids],dtype=int)
    ixv=np.asarray(model.jnt_dofadr[ids],dtype=int)
    if qpos.shape[1]!=model.nq or qvel.shape[1]!=model.nv or ctrl.shape[1]!=model.nu:
        raise RuntimeError('This Episode does not match the active MJCF model')
    n=min(int(last),len(ctrl)-1)
    if n<1: raise ValueError('Episode needs >=1 control step')
    q=qpos[-n:,ixq]; v=qvel[-n:,ixv]; u=ctrl[-n:,:7]
    results=[]
    for j,name in enumerate(JOINT_NAMES):
        sat=float(np.mean(np.abs(u[:,j])>=39.9))
        rms=float(np.sqrt(np.mean(v[:,j]**2)))
        maxv=float(np.max(np.abs(v[:,j])))
        travel=float(np.ptp(q[:,j]))
        warning=(sat>0.1 or rms>1.0 or maxv>1.5)
        results.append({'name':name,'saturation_fraction':sat,
                        'velocity_rms_rad_s':rms, 'velocity_max_rad_s':maxv,
                        'q_range_rad':travel,'warning':warning})
    return {'samples':n,'joint_results':results,
            'any_warning':any(x['warning'] for x in results),
            'notes':['Control steps are at 20Hz; they cannot certify substep stability.',
                     'Mechanical effectiveness must be checked with WAYPOINT success and EEF errors.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode',help='Saved Episode directory')
    p.add_argument('--last',type=int,default=100)
    p.add_argument('--strict',action='store_true',help='Return exit code 2 if suspect control found')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    d=inspect(args.episode,args.last)
    print(json.dumps(d,ensure_ascii=False,indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.strict and d['any_warning']:
        sys.exit(2)

if __name__=='__main__':
    main()
