#!/usr/bin/env python3
"""Isolated training-state diagnostic endpoint. Never used for deployment."""
import argparse
from pathlib import Path
import sys

import numpy as np
from tcb710_native_data import SIM, STATE_SPACE, ACTION_SPACE, CROP, read, digest
sys.path.insert(0,str(SIM))
sys.path.insert(0,str(SIM/'scripts'))
from autoarm.config import load
from autoarm.executor import configure_world
from autoarm.recovery_snapshot import restore_snapshot
from autoarm.fastwam_action_contract import encode_target
from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter
from fastwam_online_sim_endpoint import environment, observation, emit
from tcb710_sku_expert_worker import activate_target
from tcb710_sku_sim_endpoint import telemetry, validate_scene_request


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--max-steps',type=int,required=True)
    a=p.parse_args();req=read(a.case)['request'];sku=req['target_sku']
    assert req['split']=='train'
    validate_scene_request(req)
    if req.get('initial_snapshot'):
        assert digest(req['initial_snapshot'])==req['offline_recovery_snapshot_sha256']
    cfg=load(SIM/'configs/tcb710_realsense_fast.json')
    cfg['task'].update(source_xy_world=req['initial_positions_xy_m'][sku],target_xy_world=req['target_xy_world'])
    a.out.mkdir(parents=True,exist_ok=False)
    env=activate_target(environment(cfg),sku)
    step=0

    def observe(render=False):
        if render:
            result=observation(env,a.out,step,CROP)
        else:
            pos,quat=env._eef_pose()
            joints=env.get_ground_truth()['joint_velocity']
            state=np.r_[encode_target(pos,quat,float(env.data.qpos[env._gripper_joint_qpos])),joints[-1]]
            result=dict(frame=step,eef_state8=state.tolist())
        result['objects']=telemetry(env)
        return result

    try:
        env.reset();configure_world(env,cfg)
        errors={}
        if req.get('initial_snapshot'):
            restore_snapshot(env,req['initial_snapshot'])
            with np.load(req['initial_snapshot'],allow_pickle=False) as snap:
                for name in ('qpos','qvel','ctrl','qacc_warmstart'):
                    errors[name]=float(np.max(np.abs(np.asarray(getattr(env.data,name))-snap[name])))
        else:
            import h5py
            from autoarm.hdf5_episode import HDF5PhysicsTrace
            with h5py.File(req['source_expert_episode']) as h:
                trace=HDF5PhysicsTrace(h['state/simulation'],h['motion_timestamp'][:])
                trace.check_model(env.sim)
                trace.restore(env.sim,req['source_expert_frame'])
                for name in ('qpos','qvel','ctrl','qacc_warmstart'):
                    errors[name]=float(np.max(np.abs(np.asarray(getattr(env.data,name))-
                        trace.data[name][req['source_expert_frame']])))
            env.robots[0].controller.reset_goal()
        assert max(errors.values())==0.,errors
        adapter=FastWAMTargetAdapter(env)
        # Reconstruct gate memory from the actual restored actuator, equally in
        # all arms. It is not a hidden teacher or a policy state input.
        adapter.last_gripper=float(env.gripper_action_from_target(env.data.ctrl[env._gripper_motor]))
        emit(dict(ok=True,initial=observe(True),action_space=ACTION_SPACE,state_space=STATE_SPACE,
            restore=dict(exact_physics_max_errors=errors,adapter_initial_grip=adapter.last_gripper)))
        import json
        for line in sys.stdin:
            cmd=json.loads(line)
            if cmd['op']=='close':emit(dict(ok=True));break
            if cmd['op']=='observe':emit(dict(ok=True,observation=observe(True)));continue
            assert cmd['op']=='step' and cmd['action_space']==ACTION_SPACE and step<a.max_steps
            raw=np.asarray(cmd['action7'],float)
            eef=np.asarray(env._eef_pose()[0])
            near=any(np.linalg.norm(eef-env.data.xpos[r['body_id']])<=.085 for r in env.collection_registry.values())
            info,report=adapter.step(raw,gripper_authorized=near,grip_distance_m=2.)
            step+=1
            emit(dict(ok=True,observation=observe(),adapter=report,collision=bool(report['collision'])))
            if report['collision']:break
    except Exception as exc:
        emit(dict(ok=False,error=f'{type(exc).__name__}: {exc}',executed_steps=step))
        raise
    finally:
        env.close()


if __name__=='__main__':main()
