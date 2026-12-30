#!/usr/bin/env python3
"""Offline training-only closure/preload/lift continuations from real expert states."""
import argparse,json,sys,subprocess,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,h5py
from tcb710_native_data import ROOT,SIM,STATE_SPACE,read,write,digest
sys.path.insert(0,str(SIM));sys.path.insert(0,str(SIM/'scripts'))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
 assert 1<=a.workers<=3 and shutil.disk_usage(a.out.parent).free/2**30>30
 from autoarm.fastwam_action_contract import read_policy_states,read_target_actions
 from autoarm.gripper_4c2 import grasp_height_offset
 from autoarm.config import load
 from autoarm.executor import configure_world
 from autoarm.hdf5_episode import HDF5PhysicsTrace
 from autoarm.recovery_snapshot import save_snapshot
 from fastwam_online_sim_endpoint import environment
 from tcb710_sku_expert_worker import activate_target
 from tcb710_sku_sim_endpoint import telemetry
 manifest=read(a.prepared/'data_manifest.json');val_layouts={r['layout_fingerprint'] for r in manifest['val']};selected={}
 for row in manifest['train']:
  if row.get('offline_recovery'):continue
  assert row['layout_fingerprint'] not in val_layouts
  with h5py.File(row['source']) as h:
   req=json.loads(h.attrs['collection_request_json']);sku=row['target_sku'];slot=req['slot_by_sku'][sku]
   if (sku,slot,'mid_close') in selected and (sku,slot,'first_contact') in selected:continue
   s=read_policy_states(h,STATE_SPACE)[:-1];act=read_target_actions(h);pose=np.asarray(h['object/can_pose'][:-1]);grasp=np.asarray(h['contact/grasped'][:-1],bool);names=json.loads(h['skill_id'].attrs['names']);skill=np.asarray(h['action_skill_id']);registry=json.loads(h.attrs['collection_registry_json']);gz=pose[:,2]+grasp_height_offset(registry[sku]['half_size_m'][2]);aligned=(np.linalg.norm(s[:,:2]-pose[:,:2],axis=1)<.0035)&(np.abs(s[:,2]-gz)<.0035)&(skill==names.index('GRASP'))
   frames={'mid_close':np.flatnonzero(aligned&~grasp&(s[:,6]>.10)&(s[:,6]<.25)&(act[:,6]>-.75)), 'first_contact':np.flatnonzero(aligned&grasp&(pose[:,2]-pose[0,2]<.003))}
   for phase,idx in frames.items():
    key=(sku,slot,phase)
    if key not in selected and len(idx):selected[key]=dict(row=row,request=req,frame=int(idx[0]),phase=phase,original_target_z_m=float(pose[0,2]))
  if len(selected)==18:break
 assert len(selected)==18,list(selected)
 a.out=a.out.resolve();a.out.mkdir(exist_ok=False)
 for d in ('snapshots','requests','episodes','logs'):(a.out/d).mkdir()
 plan=[]
 for (sku,slot,phase),source in sorted(selected.items()):
  req=source['request'];name=f'closure_{sku}_{slot}_{phase}';cfg=load(ROOT/'configs/tcb710_native_smallstep_expert.json');cfg['task'].update(source_xy_world=req['initial_positions_xy_m'][sku],target_xy_world=req['target_xy_world']);env=activate_target(environment(cfg),sku)
  try:
   env.reset();configure_world(env,cfg)
   with h5py.File(source['row']['source']) as h:
    trace=HDF5PhysicsTrace(h['state/simulation'],h['motion_timestamp'][:]);trace.check_model(env.sim);trace.restore(env.sim,source['frame']);assert np.array_equal(env.data.qpos,trace.data['qpos'][source['frame']]);assert np.array_equal(env.data.qvel,trace.data['qvel'][source['frame']])
   pos=np.asarray(env._eef_pose()[0]);objects=telemetry(env);goal=np.asarray(objects[sku]['xyz']);half=env.collection_registry[sku]['obj'].get_bounding_box_half_size();goal[2]+=grasp_height_offset(half[2]);assert np.linalg.norm(pos[:2]-goal[:2])<.004 and abs(pos[2]-goal[2])<.004
   provenance=dict(purpose='offline_train_continuous_closure_and_lift',scene_request=req,source_expert_episode=source['row']['source'],source_expert_episode_sha256=digest(source['row']['source']),source_expert_frame=source['frame'],stage=phase,restored_qpos_qvel_exact=True,initial_gripper_angle_rad=float(env.get_4c2_grasp_state()['gripper_joint_rad']),objects=objects)
   snap=save_snapshot(env,a.out/'snapshots'/f'{name}.npz',provenance)
  finally:env.close()
  q=dict(req,episode_id=name,initial_snapshot=snap['path'],offline_recovery_snapshot_sha256=snap['sha256'],expert_start_at_grasp=True,expert_local_grasp_continuation=True,expert_recovery_kind='grasp_continuation',source_expert_episode=source['row']['source'],source_expert_episode_sha256=provenance['source_expert_episode_sha256'],source_expert_frame=source['frame'],grasp_continuation_provenance=provenance,recovery_initial_positions_xy_m={k:r['xyz'][:2] for k,r in objects.items()},original_target_z_m=source['original_target_z_m'])
  qp=a.out/'requests'/f'{name}.json';write(qp,q);plan.append(dict(episode_id=name,request=q,request_path=str(qp),episode=str(a.out/'episodes'/f'{name}.hdf5'),log=str(a.out/'logs'/f'{name}.log')));print('[CLOSURE SNAPSHOT]',name,flush=True)
 write(a.out/'collection_plan.json',dict(training_only=True,requests=plan,worker_sha256=digest(ROOT/'scripts/tcb710_sku_expert_worker.py'),generator_sha256=digest(Path(__file__))))
 def collect(r):
  with open(r['log'],'w') as log:proc=subprocess.run([sys.executable,str(ROOT/'scripts/tcb710_sku_expert_worker.py'),'--request',r['request_path'],'--output',r['episode']],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,timeout=1200)
  path=Path(r['episode']);ap=path.with_suffix('.audit.json');qa=read(ap) if ap.exists() else {};return dict(r,returncode=proc.returncode,audit=qa,quality_pass=bool(proc.returncode==0 and qa.get('quality_pass')),sha256=digest(path) if path.exists() else None)
 results=[]
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures=[pool.submit(collect,r) for r in plan]
  for f in as_completed(futures):
   r=f.result();results.append(r);write(a.out/'collection_progress.json',dict(completed=False,planned=18,results=results));print('[CLOSURE]',len(results),r['episode_id'],r['quality_pass'],flush=True)
 write(a.out/'collection_result.json',dict(completed=True,training_only=True,planned=18,successful=sum(r['quality_pass'] for r in results),failed=sum(not r['quality_pass'] for r in results),results=results))
if __name__=='__main__':main()
