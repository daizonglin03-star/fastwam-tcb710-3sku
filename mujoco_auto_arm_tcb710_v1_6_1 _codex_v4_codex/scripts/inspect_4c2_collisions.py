#!/usr/bin/env python3
"""Read-only audit of 4C2 CAD visual geoms vs MuJoCo contact proxies.

Visual meshes have separate collision envelopes: one convex hull per CAD link
in cad_hulls, or two finger-pad boxes in historical legacy_pads Episodes.
This script does not step dynamics or change recorded Episode physics.

Offline model only:
  python scripts/inspect_4c2_collisions.py --out outputs/geom_audit_001
Episode sample contacts (20 Hz reconstruction, not substep ground truth):
  python scripts/inspect_4c2_collisions.py --episode outputs/EPISODE --out outputs/geom_audit_ep
"""
from __future__ import annotations
import argparse,csv,json,sys
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from autoarm.tcb710_model import build_xml, scene_kwargs_from_episode


def inventory(scene_xml):
    root=ET.fromstring(scene_xml)
    geoms=root.findall('.//geom')
    visual=[g for g in geoms if g.get('name','').startswith('visual_gripper_4c2_')]
    pads=[g for g in geoms if g.get('name','') in ('gripper_4c2_l_contact','gripper_4c2_r_contact')]
    other_gripper=[g for g in geoms if 'gripper_4c2_' in g.get('name','') and g not in visual and g not in pads]
    return {
        'visual_4c2_mesh_count':len(visual),
        'visual_4c2_mesh_names':[g.get('name') for g in visual],
        'visual_geoms_disable_collision':all(g.get('contype')=='0' and g.get('conaffinity')=='0' for g in visual),
        'active_pad_proxy_count':len(pads),
        'active_pad_proxy_names':[g.get('name') for g in pads],
        'active_pad_proxy_sizes':[g.get('size') for g in pads],
        'active_pad_proxy_types':[g.get('type') for g in pads],
        'other_4c2_collision_geoms':[g.get('name') for g in other_gripper],
        'note':('Separate per-link CAD convex hulls block the can at the palm and linkage; '
                'concave recesses are conservatively filled.' if other_gripper else
                'Historical two-box collision model: the palm and linkage have no collision response.'),
    }


def episode_contacts(ep_path, *, every=1, steps=None):
    import mujoco as mj
    ep_path=Path(ep_path).expanduser().resolve()
    xml=build_xml(**scene_kwargs_from_episode(ep_path))
    model=mj.MjModel.from_xml_string(xml)
    data=mj.MjData(model)
    with np.load(ep_path/'physics_states.npz',allow_pickle=False) as f:
        qpos=np.asarray(f['qpos']);qvel=np.asarray(f['qvel']); times=np.asarray(f['sim_time_s'])
    if qpos.ndim != 2 or qpos.shape[1] != model.nq or qvel.shape[1] != model.nv:
        raise ValueError('Saved qpos/qvel dimensions do not match stored Episode model')
    indices=(list(range(0,len(qpos),every)) if steps is None else steps)
    if not indices: raise ValueError('No sampled steps')
    if indices[-1] != len(qpos)-1 and steps is None: indices.append(len(qpos)-1)
    rows=[]; pairs=Counter()
    geomnames=[mj.mj_id2name(model,mj.mjtObj.mjOBJ_GEOM,i) or 'unnamed_'+str(i)
               for i in range(model.ngeom)]
    can_id=geomnames.index('can_geom')
    palm_id=geomnames.index('visual_gripper_4c2_base_link')
    visual_ids=[i for i,n in enumerate(geomnames) if n.startswith('visual_gripper_4c2_')]
    for step in indices:
        if step<0 or step>=len(qpos):raise ValueError('Sample step outside trace')
        data.qpos[:]=qpos[step]; data.qvel[:]=qvel[step];data.time=float(times[step]);mj.mj_forward(model,data)
        can_contacts=[];pad_contacts=[]
        for i in range(int(data.ncon)):
            c=data.contact[i];a=geomnames[int(c.geom1)];b=geomnames[int(c.geom2)]
            if a!='can_geom' and b!='can_geom':continue
            other=b if a=='can_geom' else a
            contact={'with':other,'dist_mm':round(1000*float(c.dist),4)}
            can_contacts.append(contact); pairs[other]+=1
            if other in ('gripper_4c2_l_contact','gripper_4c2_r_contact'):
                pad_contacts.append(contact)
        def min_dist(cs):return round(min(x['dist_mm'] for x in cs),4) if cs else None
        def hull_gap(gid):
            if not hasattr(mj, 'mj_geomDistance'):
                return None
            return round(1000*float(mj.mj_geomDistance(model,data,can_id,gid,2.0,None)),4)
        gaps=[hull_gap(i) for i in visual_ids]
        rows.append({'step':step,'sim_time_s':round(float(data.time),5),
                     'can_contact_count':len(can_contacts),'pad_contact_count':len(pad_contacts),
                     'can_min_signed_distance_mm':min_dist(can_contacts),
                     'pad_min_signed_distance_mm':min_dist(pad_contacts),
                     'can_palm_hull_signed_gap_mm':hull_gap(palm_id),
                     'can_gripper_hull_min_signed_gap_mm':min((g for g in gaps if g is not None),default=None),
                     'other_can_contacts':';'.join(sorted(set(x['with'] for x in can_contacts if x['with'] not in ('gripper_4c2_l_contact','gripper_4c2_r_contact')))),
                     'pad_pairs':';'.join(sorted(set(x['with'] for x in pad_contacts))),
                     'contacts':can_contacts})
    return rows,pairs


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode',help='Existing physics-state Episode. Omit to inspect static MJCF only.')
    p.add_argument('--out',required=True,help='Output directory, must not already exist')
    p.add_argument('--every',type=int,default=5,help='Sample period in recorded 20Hz control steps')
    p.add_argument('--steps',help='Explicit comma separated control-step indices')
    args=p.parse_args(argv)
    if args.every<=0:p.error('--every must be positive')
    out=Path(args.out).expanduser().resolve()
    if out.exists():p.error('Output exists; refusing overwrite: '+str(out))
    scene_kwargs=(scene_kwargs_from_episode(args.episode) if args.episode else {})
    profile=scene_kwargs.get('contact_profile','baseline')
    cam=scene_kwargs.get('wrist_camera_profile','legacy')
    inv=inventory(build_xml(**scene_kwargs))
    report={'episode':str(Path(args.episode).expanduser().resolve()) if args.episode else None,
            'contact_profile':profile,'wrist_camera_profile':cam,'model_inventory':inv,
            'gripper_collision_profile':scene_kwargs.get('gripper_collision_profile','cad_hulls'),
            'sampling_warning':'mj_forward reconstruction at control samples; not the original 2.5ms contact waveform'}
    rows=[]
    if args.episode:
        steps=[int(s) for s in args.steps.split(',')] if args.steps else None
        rows,pairs=episode_contacts(args.episode,every=args.every,steps=steps)
        report['sampled_control_steps']=len(rows)
        report['most_common_can_contact_geom_pairs']=pairs.most_common(20)
        report['deepest_reported_signed_can_gap_mm']=min((r['can_min_signed_distance_mm'] for r in rows
            if r['can_min_signed_distance_mm'] is not None),default=None)
        report['warning']='Contact geom signed distance is NOT CAD visual-mesh intersection depth.'
        for key in ('can_palm_hull_signed_gap_mm','can_gripper_hull_min_signed_gap_mm'):
            report['minimum_'+key]=min((r[key] for r in rows if r[key] is not None),default=None)
    out.mkdir(parents=True,exist_ok=False)
    (out/'collision_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    if rows:
        with (out/'can_contact_timeline.csv').open('w',newline='',encoding='utf-8') as f:
            keys=[k for k in rows[0] if k!='contacts']
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows({k:r[k] for k in keys} for r in rows)
    print('[COLLISION AUDIT] visual_only=%d active_pad_geoms=%d other_4c2_collision_geoms=%d'%
          (inv['visual_4c2_mesh_count'],inv['active_pad_proxy_count'],len(inv['other_4c2_collision_geoms'])))
    if rows:print('[COLLISION AUDIT] sampled=%d deepest_can_contact_geom_gap_mm=%s'%
                  (len(rows),report['deepest_reported_signed_can_gap_mm']))
    print('[COLLISION AUDIT] report:',out/'collision_audit.json')
    return 0

if __name__=='__main__':raise SystemExit(main())
