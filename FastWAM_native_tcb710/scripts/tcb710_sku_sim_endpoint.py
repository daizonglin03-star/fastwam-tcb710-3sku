#!/usr/bin/env python3
"""Three-SKU RPC endpoint: initial layout setup and physical evaluation only.

All arm targets come from the policy. The closure safety gate accepts proximity
to ANY object, independent of the instruction, so it cannot select the target.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys
import numpy as np

from tcb710_native_data import ROOT, SIM, ACTION_SPACE, STATE_SPACE, CROP, read, preprocess_camera_rgb
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / 'scripts'))
from fastwam_online_sim_endpoint import environment, observation, emit
from tcb710_sku_expert_worker import activate_target
from tcb710_three_sku_plan import DEFAULT_SPEC, validate_layout


def validate_scene_request(request):
    # Retain explicit legacy replay support; new collection/demo requests carry
    # their layout version and share the same physical constraints as sampling.
    version = request.get('layout_version', 'side_by_side_v3_reachable')
    specs = {
        'side_by_side_v3_reachable': ROOT / 'configs/experiments/tcb710_sku_collection_extension90.json',
        'source_marker_triangle_v4': DEFAULT_SPEC,
    }
    if version not in specs:
        raise ValueError(f'Unknown source layout version: {version}')
    spec = read(specs[version])
    target = request['target_sku']
    if target not in spec['skus'] or request['instruction'] != spec['instruction_by_sku'][target]:
        raise ValueError('Scene target/instruction does not match its versioned contract')
    if abs(request.get('initial_yaw_rad', 0.) - spec['scene_design']['initial_yaw_rad']) > 1e-9:
        raise ValueError('Initial yaw differs from the versioned source contract')
    return validate_layout(request['initial_positions_xy_m'], spec['scene_design'])


def telemetry(env):
    objects = {}
    for sku, entry in env.collection_registry.items():
        body = entry['body_id']
        xyz = np.asarray(env.data.xpos[body], dtype=float)
        matrix = np.asarray(env.data.xmat[body]).reshape(3,3)
        half = np.asarray(entry['obj'].get_bounding_box_half_size())
        corners = np.array(list(itertools.product((-1,1), repeat=3))) * half
        corners = corners @ matrix.T + xyz
        touching = set()
        geom = env.model.geom(entry['geom']).id
        for i in range(env.data.ncon):
            pair = {int(env.data.contact[i].geom1), int(env.data.contact[i].geom2)}
            if geom in pair:
                touching |= pair & env._finger_geoms
        velocity = np.empty(6, dtype=float)
        env.mj.mj_objectVelocity(env.model, env.data, env.mj.mjtObj.mjOBJ_BODY, body, velocity, 0)
        in_basket = (np.all(corners[:,:2] >= np.array([.005,.135]))
                     and np.all(corners[:,:2] <= np.array([.335,.405]))
                     and abs(float(corners[:,2].min() - env.bin2_pos[2])) < .015)
        objects[sku] = dict(xyz=xyz.tolist(), grasped=len(touching)==2,
                            linear_velocity=velocity[3:].tolist(), angular_velocity=velocity[:3].tolist(),
                            in_basket=bool(in_basket))
    return objects


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-steps', type=int, default=800)
    a = p.parse_args()
    request = read(a.request)
    positions = request['initial_positions_xy_m']
    target = request['target_sku']
    layout_validation = validate_scene_request(request)
    a.out.mkdir(parents=True, exist_ok=False)
    from autoarm.config import load
    from autoarm.executor import configure_world
    from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter, SafetyStop
    cfg = load(SIM / 'configs/tcb710_realsense_fast.json')
    cfg['task'].update(source_xy_world=positions[target], target_xy_world=[.17,.27])
    np.random.seed(request.get('seed', 20261104))
    env = activate_target(environment(cfg), target)
    step = 0
    native_writer = None
    if request.get('record_native'):
        import cv2
        native_writer=cv2.VideoWriter(str(a.out/'native_dual_camera.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20,(1280,540))
        if not native_writer.isOpened():
            raise RuntimeError('Cannot create native camera demo video')

    def observe():
        obs = observation(env, a.out, step, CROP)
        preprocessing = request.get('image_preprocessing', {})
        assert preprocessing.get('external_crop_xyxy', CROP) == CROP
        if preprocessing.get('wrist_crop_xyxy') is not None:
            import cv2
            from autoarm.sim_env import get_rgb
            raw = env._get_observations(force_update=True)
            wrist = preprocess_camera_rgb(get_rgb(raw, 'robot0_eye_in_hand'), 'wrist', preprocessing)
            if not cv2.imwrite(obs['images']['wrist'], cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR)):
                raise RuntimeError('Failed to save the declared wrist camera crop')
        obs['objects'] = telemetry(env)
        if native_writer is not None:
            import cv2
            from autoarm.sim_env import get_rgb
            raw=env._get_observations(force_update=True)
            cameras=[get_rgb(raw,c) for c in ('agentview','robot0_eye_in_hand')]
            assert all(im.shape==(480,640,3) for im in cameras)
            canvas=np.zeros((540,1280,3),dtype=np.uint8)
            canvas[60:]=cv2.cvtColor(np.concatenate(cameras,axis=1),cv2.COLOR_RGB2BGR)
            cv2.putText(canvas,request.get('policy_instruction',request['instruction']),(12,24),
                        cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv2.LINE_AA)
            cv2.putText(canvas,f'Target: {target}    Simulated time: {step/20:.2f} s',(12,49),
                        cv2.FONT_HERSHEY_SIMPLEX,.5,(215,215,215),1,cv2.LINE_AA)
            native_writer.write(canvas)
        return obs

    try:
        env.reset()
        for sku, xy in positions.items():
            joint = env.collection_registry[sku]['joint']
            pose = env.sim.data.get_joint_qpos(joint)
            pose[:2] = xy
            env.sim.data.set_joint_qpos(joint, pose)
        env.sim.forward()
        configure_world(env, cfg)
        env.robots[0].controller.reset_goal()
        adapter = FastWAMTargetAdapter(env)
        emit(dict(ok=True, initial=observe(), action_space=ACTION_SPACE, state_space=STATE_SPACE,
                  execute_enabled=True, expert_trajectory_used=False,
                  layout_validation=layout_validation,
                  closure_gate='any_object_proximity_independent_of_prompt'))
        for line in sys.stdin:
            try:
                cmd = json.loads(line)
                if cmd.get('op') == 'close':
                    emit(dict(ok=True, closed=True))
                    break
                if cmd.get('op') == 'snapshot':
                    assert request['split']=='train' and request.get('save_recovery_snapshots')
                    from autoarm.recovery_snapshot import save_snapshot
                    snapshot=save_snapshot(env,a.out/f'recovery_{step:05d}.npz',dict(
                        target_sku=target,policy_control_step=step,scene_request=request,
                        objects=telemetry(env),purpose='offline_training_only_expert_correction'))
                    emit(dict(ok=True,snapshot=snapshot))
                    continue
                assert cmd.get('op') == 'step' and cmd.get('action_space') == ACTION_SPACE
                assert step < a.max_steps
                raw = np.asarray(cmd['action7'], dtype=float)
                eef = np.asarray(env._eef_pose()[0])
                near_any = any(np.linalg.norm(eef-env.data.xpos[r['body_id']]) <= .085
                               for r in env.collection_registry.values())
                # The original adapter's target-distance test is made neutral;
                # permission above keeps the original distance threshold for any SKU.
                info, report = adapter.step(raw, gripper_authorized=near_any, grip_distance_m=2.)
                step += 1
                emit(dict(ok=True, observation=observe(), adapter=report,
                          collision=bool(info.get('collision_guard',{}).get('blocked',False))))
                if report['collision']:
                    break
            except (ValueError, RuntimeError, SafetyStop, AssertionError) as exc:
                emit(dict(ok=False, error=f'{type(exc).__name__}: {exc}', executed_steps=step))
                break
    finally:
        if native_writer is not None:
            native_writer.release()
        env.close()


if __name__ == '__main__':
    main()
