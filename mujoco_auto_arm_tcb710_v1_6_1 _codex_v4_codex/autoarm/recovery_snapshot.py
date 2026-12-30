"""Offline expert recovery from states visited by a learned policy.

Snapshots are collection inputs only. Deployment never restores these files.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .physics_trace import PhysicsTraceRecorder, model_signature, file_sha256


def save_snapshot(env, path, provenance):
    path = Path(path)
    metadata = dict(format='tcb710_offline_recovery_snapshot_v1',
                    model_signature=model_signature(env.sim), provenance=provenance)
    controller=env.robots[0].controller
    if hasattr(controller,'reference_target_pos'):
        metadata['controller_reference']=dict(position=np.asarray(controller.reference_target_pos).tolist(),
            quaternion=np.asarray(controller.reference_target_quat).tolist())
    arrays = {}
    for name in PhysicsTraceRecorder.FIELDS:
        value = np.asarray(getattr(env.sim.data, name, np.zeros(0)), dtype=np.float64).copy()
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite recovery snapshot field: ' + name)
        arrays[name] = value
    arrays['sim_time_s'] = np.array(float(env.sim.data.time))
    arrays['metadata_json'] = np.array(json.dumps(metadata, allow_nan=False))
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    return dict(path=str(path.resolve()), sha256=file_sha256(path), **metadata)


def restore_snapshot(env, path, *, policy_context=None):
    """Restore visited physics and its causal reference before recording starts."""
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata_json']))
        if metadata.get('format') != 'tcb710_offline_recovery_snapshot_v1':
            raise ValueError('Unknown recovery snapshot format')
        if metadata['model_signature'] != model_signature(env.sim):
            raise ValueError('Recovery snapshot model signature mismatch')
        arrays = {name: archive[name].copy() for name in PhysicsTraceRecorder.FIELDS}
        stamp = float(archive['sim_time_s'])
    if not np.isfinite(stamp) or stamp < 0:
        raise ValueError('Invalid recovery simulation time')
    for name, saved in arrays.items():
        current = np.asarray(getattr(env.sim.data, name, np.zeros(0)))
        if saved.shape != current.shape or not np.isfinite(saved).all():
            raise ValueError('Invalid recovery snapshot field: ' + name)
    reference=(policy_context or {}).get('controller_reference',metadata.get('controller_reference'))
    if reference is not None:
        pos=np.asarray(reference['position'],dtype=float)
        quat=np.asarray(reference['quaternion'],dtype=float)
        if (pos.shape!=(3,) or quat.shape!=(4,) or not np.isfinite(pos).all()
                or not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat),1.,atol=1e-6)):
            raise ValueError('Invalid recovery controller reference')
    if policy_context is not None:
        history=np.asarray(policy_context['measured_history8'],dtype=float)
        if history.ndim!=2 or history.shape[1]!=8 or not 1<=len(history)<=128 or not np.isfinite(history).all():
            raise ValueError('Invalid recovery measured history')
    for name, saved in arrays.items():
        current = getattr(env.sim.data, name, None)
        if current is not None:
            current[:] = saved
    env.sim.data.time = stamp
    env.sim.forward()
    env.robots[0].controller.reset_goal()
    if reference is not None:
        controller=env.robots[0].controller
        controller.reference_target_pos=pos.copy()
        controller.reference_target_quat=quat.copy()
    return dict(path=str(Path(path).resolve()), sha256=file_sha256(path), **metadata)


def context_from_policy_rollout(rollout,step):
    """Recover past measurements and actual reference from immutable policy logs."""
    from .fastwam_action_contract import EEF_STATE_SPACE,target_quat
    root=Path(rollout)
    summary=json.loads((root/'rollout_summary.json').read_text())
    if summary['state_space']!=EEF_STATE_SPACE:
        raise ValueError('Recovery history currently requires measured Cartesian policy state')
    rows=[json.loads(line) for line in (root/'actions.jsonl').read_text().splitlines()]
    if step<1 or len(rows)<step or [row['frame'] for row in rows[:step]]!=list(range(1,step+1)):
        raise ValueError('Policy history is missing consecutive executed observations')
    row=rows[step-1]
    if row.get('collision'):
        raise ValueError('Cannot recover from a collision-blocked policy command')
    target=np.asarray(row['action_sent'],dtype=float)
    history=[summary['initial_measured_state8']]+[r['model_state8'] for r in rows[:step]]
    result=dict(state_space=EEF_STATE_SPACE,measured_history8=history[-128:],
                measured_joint8=row['state8'],
                controller_reference=dict(position=target[:3].tolist(),
                                          quaternion=target_quat(target[3:6]).tolist()),
                source_rollout=str(root.resolve()),policy_control_step=step,
                policy_checkpoint=summary['head_checkpoint'] if 'head_checkpoint' in summary else None)
    if 'initial_observed_rgb_feature3' in summary:
        feature=np.asarray(summary['initial_observed_rgb_feature3'],dtype=float)
        if feature.shape!=(3,) or not np.isfinite(feature).all() or not result['policy_checkpoint']:
            raise ValueError('Invalid logged initial RGB memory provenance')
        result['initial_observed_rgb_feature3']=feature.tolist()
    return result


def prepare_expert_carry_recovery(executor):
    """Recorded expert preload and trial lift from an actual policy grasp.

    This is offline supervision, using the existing expert's measured contact
    and slip guards. It never changes friction, actuator limits or physics.
    """
    from .sim_env import can_is_grasped, get_can_pos
    env=executor.env
    if not can_is_grasped(env):
        return False
    # Preserve the real actuator command before issuing recorded corrections.
    angle=float(env.data.ctrl[env._gripper_motor])
    if not np.isfinite(angle):
        raise ValueError('Invalid restored gripper actuator target')
    executor.gripper_cmd=env.gripper_action_from_target(angle)
    baseline=np.asarray(get_can_pos(env),dtype=float)[:2].copy()
    # Stop the previous forecast's pending arm motion while building preload.
    # This expert boundary reset is recorded and folded into absolute labels.
    env.robots[0].controller.reset_goal()
    if executor.recorder is not None:
        executor.recorder.controller_reset_goal(executor.steps)
    if not executor._4c2_close_with_contact_guard(baseline):
        return False
    if not executor._4c2_test_lift(baseline):
        return False
    executor._capture_grasp_transform()
    return True


def prepare_expert_recovery(executor):
    """Recorded expert-only withdrawal and wrist alignment before a new grasp.

    Ordinary APPROACH/GRASP preserve the initial wrist orientation. A policy
    snapshot can have a tilted wrist, so reproducing that assumption is unsafe.
    All correction goes through the ordinary recorded 7D actuation path.
    """
    from .sim_env import get_eef_pose, get_can_pos, get_can_half_size
    from .pose_utils import quat_local_error
    from .fastwam_action_contract import DOWNWARD_QUAT
    pos, quat = get_eef_pose(executor.obs)
    angle = float(np.linalg.norm(quat_local_error(DOWNWARD_QUAT, quat)))
    if angle <= .06:
        return True
    controller = executor.env.robots[0].controller
    controller.reset_goal()
    if executor.recorder is not None:
        executor.recorder.controller_reset_goal(executor.steps)
    executor.open_gripper(4)
    clearance = np.asarray(pos, dtype=float).copy()
    clearance[2] = max(clearance[2], float(get_can_pos(executor.env)[2])
                       + float(get_can_half_size(executor.env)[2]) + .18)
    if clearance[2] > 1.10:
        return False
    reached, _, _ = executor.move_to_pose(clearance, None, max_steps=80,
                                          pos_tol_override=.003)
    if not reached:
        return False
    controller = executor.env.robots[0].controller
    controller.reset_goal()
    if executor.recorder is not None:
        executor.recorder.controller_reset_goal(executor.steps)
    for _ in range(50):
        ref_error = quat_local_error(DOWNWARD_QUAT, controller.reference_target_quat)
        length = float(np.linalg.norm(ref_error))
        drot = ref_error * (min(1., .12/max(length, 1e-12))/.12)
        executor._step(executor._action(drotvec=drot))
        pos_now, quat_now = get_eef_pose(executor.obs)
        if (np.linalg.norm(quat_local_error(DOWNWARD_QUAT, quat_now)) < .025
                and np.linalg.norm(np.asarray(pos_now)-clearance) < .015):
            print('[RECOVERY CLEARANCE] wrist aligned after recorded withdrawal', flush=True)
            return True
    return False
