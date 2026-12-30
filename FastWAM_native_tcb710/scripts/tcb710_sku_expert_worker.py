#!/usr/bin/env python3
"""Record one real expert episode for a selected SKU using the native schema.

The original executor/recorder use the compatibility name ``Can``. This worker
maps that role explicitly to the selected existing physical body; meshes, body
names, collision geometry and physics stay intact. This adapter is collection
only and does not implement multi-target learned-policy inference.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

from tcb710_native_data import ROOT, SIM, digest

sys.path.insert(0, str(SIM))


def activate_target(env, sku):
    registry = {}
    for obj in env.objects:
        registry[obj.asset_name] = dict(obj=obj, body_id=env.obj_body_id[obj.name],
                                       body_name=obj.name, joint=obj.joints[0],
                                       geom=obj.contact_geoms[0])
    if sku not in registry:
        raise ValueError(f'Unknown target SKU: {sku}')
    order = [sku] + [name for name in registry if name != sku]
    objects = []
    for index, name in enumerate(order):
        obj = copy.copy(registry[name]['obj'])
        obj.name = 'Can' if index == 0 else name
        objects.append(obj)
    env.objects = objects
    env.obj_body_id = {name: row['body_id'] for name, row in registry.items()}
    env.obj_body_id['Can'] = registry[sku]['body_id']
    env.object_to_id = {name: i for i, name in enumerate(order)}
    env.object_to_id['can'] = 0
    env._can_body = registry[sku]['body_id']
    env._can_geom = env.model.geom(registry[sku]['geom']).id
    env.collection_target_sku = sku
    env.collection_registry = registry
    return env


def run_episode(request, output, config, reference_step_cap=.0072):
    import h5py
    import numpy as np
    from autoarm import runner
    from autoarm.config import load
    from autoarm.executor import AutoExecutor
    from autoarm.sim_env import can_in_bin, get_can_pos

    target = request['target_sku']
    positions = request['initial_positions_xy_m']
    cfg = load(config)
    cfg['simulation'].update(seed=request['seed'], gui=False, playback_rate=0.)
    cfg['task'].update(instruction=request['instruction'], language='en',
                       source_xy_world=positions[target],
                       target_xy_world=request.get('target_xy_world', [.17, .27]))
    policy_context = None
    if request.get('expert_start_at_grasp'):
        assert request['split'] == 'train' and request.get('initial_snapshot')
        skills = ['GRASP', 'LIFT', 'TRANSFER', 'LOWER', 'RELEASE']
        if request.get('expert_clearance_before_approach'):
            skills.insert(0, 'APPROACH')
        cfg['task'].update(type='command_sequence', commands=[
            dict(action='skill', name=name) for name in skills])
    if request.get('expert_recovery_kind') == 'carry':
        assert request['split'] == 'train' and request.get('initial_snapshot')
        cfg['task'].update(type='command_sequence', commands=[
            dict(action='skill', name=name) for name in ('LIFT','TRANSFER','LOWER','RELEASE')])
        policy_context = request['initial_policy_context']
        assert policy_context['recovery_kind'] == 'carry'
    if cfg['motion']['pos_tol'] != .003 or cfg['motion']['speed_scale'] != .1:
        raise ValueError('Expected the proven 3 mm / speed_scale=0.1 collection recipe')
    if cfg['recording']['save_depth'] or not cfg['recording']['save_physics_states']:
        raise ValueError('Expected RGB + full physics, without depth, matching native data')
    if not 0 < reference_step_cap <= .024:
        raise ValueError('Invalid expert reference step cap')
    registry_metadata = {}
    original_make_env, original_setup, original_executor = runner.make_env, runner.configure_world, runner.AutoExecutor

    def make_env(*args, **kwargs):
        env = activate_target(original_make_env(*args, **kwargs), target)
        for name, row in env.collection_registry.items():
            joint = env.model.joint(row['joint'])
            registry_metadata[name] = dict(body_name=row['body_name'], body_id=row['body_id'],
                                           joint=row['joint'], qpos_address=int(joint.qposadr[0]),
                                           geom=row['geom'], half_size_m=row['obj'].get_bounding_box_half_size().tolist())
        return env

    def setup(env, settings):
        for name, xy in positions.items():
            joint = env.collection_registry[name]['joint']
            pose = env.sim.data.get_joint_qpos(joint)
            pose[:2] = xy
            env.sim.data.set_joint_qpos(joint, pose)
        env.sim.forward()
        info = original_setup(env, settings)
        info.update(target_sku=target, initial_positions_xy_m=positions,
                    physical_target_body=registry_metadata[target]['body_name'],
                    collection_target_role='selected_existing_body_exposed_as_legacy_Can_role')
        return info

    class SkuSmallStepExpert(AutoExecutor):
        def move_to_pose(self, *args, **kwargs):
            cap = kwargs.get('max_reference_step_override')
            kwargs['max_reference_step_override'] = min(reference_step_cap, cap if cap is not None else reference_step_cap)
            return super().move_to_pose(*args, **kwargs)

        def approach(self):
            if ((request.get('counterfactual_snapshot_group_id') and not request.get('offline_branch_decision'))
                    or request.get('expert_clearance_before_approach')):
                # A changed instruction can require leaving a neighbouring
                # object. Record a vertical withdrawal before moving sideways.
                from autoarm.sim_env import get_eef_pose
                self.env.robots[0].controller.reset_goal()
                if self.recorder is not None:
                    self.recorder.controller_reset_goal(self.steps)
                self.open_gripper(4)
                position, _ = get_eef_pose(self.obs)
                clearance = np.asarray(position).copy()
                clearance[2] = max(float(clearance[2]), .95)
                reached, _, _ = self.move_to_pose(clearance,None,max_steps=80)
                if not reached:
                    return False
            return super().approach()

        def grasp(self, inject_failure=False):
            if not request.get('expert_local_grasp_continuation'):
                return super().grasp(inject_failure=inject_failure)
            # This branch generates offline labels from a recorded train state.
            # Keep a near-target correction local rather than replaying a full
            # high pregrasp approach before every closure.
            from autoarm.sim_env import get_can_pose, get_can_half_size, get_eef_pose
            from autoarm.gripper_4c2 import grasp_height_offset
            assert request['split']=='train' and request.get('initial_snapshot') and not inject_failure
            obj, _ = get_can_pose(self.env)
            goal=np.asarray(obj).copy()
            goal[2]+=grasp_height_offset(get_can_half_size(self.env)[2])
            position, _ = get_eef_pose(self.obs)
            assert np.linalg.norm(np.asarray(position)[:2]-goal[:2])<=.025
            assert goal[2]-.004<=position[2]<=goal[2]+.070
            baseline=np.asarray(obj[:2]).copy()
            self.env.robots[0].controller.reset_goal()
            if self.recorder is not None:
                self.recorder.controller_reset_goal(self.steps)
            ready_to_close=(np.linalg.norm(np.asarray(position)[:2]-goal[:2])<=.004
                            and abs(float(position[2]-goal[2]))<=.004)
            if not ready_to_close:
                if not self._4c2_open_until_ready():
                    return False
                # An offset hand opens and aligns before its final descent.
                aligned=goal.copy();aligned[2]=max(float(position[2]),float(goal[2]))
                reached, _, _=self.move_to_pose(aligned,None,max_steps=80)
                if not reached:
                    return False
                reached, _, _=self.move_to_pose(goal,None,max_steps=80)
                safe, _, _=self._4c2_object_safe(baseline)
                if not reached or not safe:
                    return False
            # An already aligned, partially closing hand continues closure.
            # Reopening here would contradict the ordinary grasp trajectory.
            print('[LOCAL GRASP ENTRY]', 'continue_closure' if ready_to_close else 'open_align_close', flush=True)
            if not self._4c2_close_with_contact_guard(baseline):
                return False
            if not self._4c2_test_lift(baseline):
                return False
            self._capture_grasp_transform()
            return True

        def lift(self):
            if request.get('expert_recovery_kind') != 'carry':
                return super().lift()
            # A restored grasp can already be at carry height. Lift only to
            # the demonstrated clearance instead of adding another 120 mm.
            from autoarm.sim_env import can_is_grasped, get_eef_pose
            if not can_is_grasped(self.env):
                return False
            position, _ = get_eef_pose(self.obs)
            goal = np.asarray(position).copy()
            goal[2] = max(float(goal[2]), .95)
            reached, _, _ = self.move_to_pose(goal, None, max_steps=80)
            self.settle(5)
            return bool(reached and can_is_grasped(self.env))

        def release(self, inject_failure=False):
            if inject_failure or self.env.arm_motion_profile != 'fast':
                return super().release(inject_failure=inject_failure)
            if not self._4c2_open_until_ready():
                return False
            stable = 0
            start = int(self.env.model.joint(self.env.objects[0].joints[0]).dofadr[0])
            for _ in range(30):
                self._step(self._action())
                velocity = self.env.data.qvel[start:start+6]
                settled = (np.linalg.norm(velocity[:3]) < .012
                           and np.linalg.norm(velocity[3:]) < .20 and can_in_bin(self.env))
                stable = stable + 1 if settled else 0
                if stable >= 4:
                    break
            success = can_in_bin(self.env)
            print('[RELEASE SKU]', target, 'xyz=', np.round(get_can_pos(self.env), 4),
                  'in_bin=', success, flush=True)
            self._retreat_after_release()
            return bool(success)

    runner.make_env, runner.configure_world, runner.AutoExecutor = make_env, setup, SkuSmallStepExpert
    try:
        result = runner.run(cfg, output, initial_snapshot=request.get('initial_snapshot'),
                            initial_policy_context=policy_context)
    finally:
        runner.make_env, runner.configure_world, runner.AutoExecutor = original_make_env, original_setup, original_executor
    if output.is_file():
        with h5py.File(output, 'r+') as h:
            h.attrs.update(target_sku=target, intended_split=request['split'],
                           layout_group_id=request['layout_group_id'],
                           initial_layout_fingerprint=request['layout_fingerprint'],
                           collection_request_json=json.dumps(request, sort_keys=True),
                           collection_registry_json=json.dumps(registry_metadata, sort_keys=True),
                           collection_worker_sha256=digest(Path(__file__)),
                           offline_expert_reference_step_cap_m=reference_step_cap,
                           learned_policy_inference=False)
            if request.get('initial_snapshot'):
                assert request['split']=='train'
                h.attrs['offline_recovery_snapshot']=request['initial_snapshot']
            h['task'].attrs.update(target_sku=target, prompt=request['prompt'],
                                   placement_goal=request['placement_goal'])
            qpos = h['state/simulation/qpos'][:]
            for name, row in registry_metadata.items():
                adr = row['qpos_address']
                pose = qpos[:, adr:adr+7][:, [0, 1, 2, 4, 5, 6, 3]].astype('float32')
                ds = h.create_dataset(f'objects/{name}/pose', data=pose, compression='gzip', compression_opts=1)
                ds.attrs.update(columns='x,y,z,qx,qy,qz,qw', physical_body_name=row['body_name'],
                                source='recorded_full_physics_qpos', alignment='observation')
            # The original backend reports cached post-step body transforms;
            # full qpos stores the integration state. Preserve both streams
            # rather than silently replacing the original recorded telemetry.
            derived = h[f'objects/{target}/pose'][:]
            recorded = h['object/can_pose'][:]
            pos_gap = float(np.max(np.linalg.norm(derived[:, :3] - recorded[:, :3], axis=1)))
            quat_gap = float(np.max(np.minimum(np.linalg.norm(derived[:, 3:] - recorded[:, 3:], axis=1),
                                               np.linalg.norm(derived[:, 3:] + recorded[:, 3:], axis=1))))
            h.attrs.update(qpos_vs_cached_target_position_gap_max_m=pos_gap,
                           qpos_vs_cached_target_quaternion_gap_max=quat_gap)
            if pos_gap > .001 or quat_gap > .01:
                raise ValueError(f'Unexpected target role/physics telemetry mismatch: {pos_gap=}, {quat_gap=}')
    return result


def audit_episode(output, request):
    """Apply original native validation plus target identity and placement checks."""
    import h5py
    import numpy as np
    from autoarm.fastwam_adapter import audit_hdf5
    from autoarm.hdf5_episode import validate_episode
    from autoarm.fastwam_action_contract import read_target_actions, read_policy_states, EEF_STATE_SPACE

    original = audit_hdf5(output, reject_static=True)
    full = validate_episode(output)
    target = request['target_sku']
    with h5py.File(output) as h:
        if original.actions < 64 or not full['verified'] or not full['time_alignment']:
            raise ValueError('Original native shape/time/physics validation failed')
        if h.attrs['target_sku'] != target or original.instruction != request['instruction']:
            raise ValueError('Recorded target/instruction mismatch')
        if h['task'].attrs['prompt'] != request['prompt']:
            raise ValueError('Recorded full prompt mismatch')
        pose = np.asarray(h['object/can_pose'], dtype=float)
        actual = pose[0, :2]
        initial_positions = request.get('recovery_initial_positions_xy_m', request['initial_positions_xy_m'])
        if not np.allclose(actual, initial_positions[target], atol=.001, rtol=0):
            raise ValueError('Recorded target initial position mismatch')
        velocity = np.asarray(h['object/can_velocity'], dtype=float)
        grasped = np.asarray(h['contact/grasped'], dtype=bool)
        inside = np.asarray(h['contact/in_target'], dtype=bool)
        stable = inside & ~grasped & (np.linalg.norm(velocity[:, :3], axis=1) < .02)
        failed = np.flatnonzero(~stable)
        tail = len(stable) if not len(failed) else len(stable) - 1 - int(failed[-1])
        lift = float(pose[:, 2].max() - request.get('original_target_z_m', pose[0, 2]))
        others = {}
        for sku in request['initial_positions_xy_m']:
            derived = np.asarray(h[f'objects/{sku}/pose'], dtype=float)
            if not np.allclose(derived[0, :2], initial_positions[sku], atol=.001, rtol=0):
                raise ValueError(f'Initial distractor layout mismatch: {sku}')
            if sku != target:
                others[sku] = dict(max_lift_m=float(derived[:, 2].max() - derived[0, 2]),
                                   max_xy_displacement_m=float(np.linalg.norm(derived[:, :2]-derived[0, :2], axis=1).max()))
        targets, states = read_target_actions(h), read_policy_states(h, EEF_STATE_SPACE)
        if targets.shape != (original.actions, 7) or states.shape != (original.actions+1, 8):
            raise ValueError('Original action/state contract dimensions changed')
        tracking_gap = float(np.linalg.norm(targets[:, :3]-states[:-1, :3], axis=1).max())
        # Preserve the original recorder's cached body transforms. Their small
        # difference from integrated qpos is diagnostic, not rewritten labels.
        derived = np.asarray(h[f'objects/{target}/pose'])
        cached_gap = float(np.linalg.norm(derived[:, :3] - pose[:, :3], axis=1).max())
        skills = json.loads(h.attrs['skill_results_json'])
        physical_success = (original.episode_result == 'success' and original.success
                            and bool(grasped.any()) and lift >= .04 and tail >= 20
                            and all(row['max_lift_m'] < .01 for row in others.values())
                            and all(row['success'] for row in skills)
                            and tracking_gap < .025 and cached_gap < .001)
        return dict(target_sku=target, split=request['split'], layout_group_id=request['layout_group_id'],
                    episode=str(output), instruction=original.instruction, prompt=request['prompt'],
                    actions=original.actions, observations=original.observations,
                    episode_result=original.episode_result, status=str(h.attrs['status']),
                    original_full_validation=True, time_alignment=True,
                    actual_grasp=bool(grasped.any()), max_lift_m=lift,
                    placement_stable_tail_steps=tail, non_target_motion=others,
                    max_command_to_measured_eef_gap_m=tracking_gap,
                    qpos_vs_cached_target_position_gap_max_m=cached_gap,
                    cameras_dynamic=original.cameras_dynamic,
                    source_xy_m=actual.tolist(), byte_size=output.stat().st_size,
                    quality_pass=bool(physical_success), training_eligible=bool(physical_success),
                    learned_policy_inference=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tcb710_native_smallstep_expert.json')
    parser.add_argument('--reference-step-cap', type=float, default=.0072)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    if not args.audit_only:
        result = run_episode(request, args.output.resolve(), args.config, args.reference_step_cap)
        args.output.with_suffix('.result.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
    audit = audit_episode(args.output.resolve(), request)
    args.output.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print('[SKU AUDIT]', json.dumps(audit), flush=True)
    raise SystemExit(0 if audit['quality_pass'] else 1)


if __name__ == '__main__':
    main()
