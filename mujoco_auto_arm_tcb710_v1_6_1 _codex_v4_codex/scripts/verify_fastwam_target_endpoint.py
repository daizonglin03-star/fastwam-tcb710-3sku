#!/usr/bin/env python3
"""Full target-command RPC regression in a freshly configured simulator.

This verifies the control transport, NOT model predictions. No physics states
or reset events are sent to the endpoint; only initial XY and versioned targets.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from autoarm.fastwam_action_contract import (read_target_actions, TARGET_ACTION_SPACE,
    read_policy_states,EEF_STATE_SPACE,EEF_OFFSET_ACTION_SPACE,read_eef_offset_actions,
    eef_offset_to_target,target_quat)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model-action-space',choices=(TARGET_ACTION_SPACE,EEF_OFFSET_ACTION_SPACE),default=TARGET_ACTION_SPACE)
    p.add_argument('--policy-bridge',type=Path,
                   help='Optionally test the exact FastWAM frontend offset conversion implementation')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    bridge=None
    if args.policy_bridge:
        import importlib.util
        spec=importlib.util.spec_from_file_location('fastwam_frontend_check',args.policy_bridge)
        bridge=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
    with h5py.File(args.episode) as h:
        actions = (read_eef_offset_actions(h) if args.model_action_space==EEF_OFFSET_ACTION_SPACE
                   else read_target_actions(h)).astype(np.float32)
        expected = np.asarray(h['eef_pose'])
        expected_state=read_policy_states(h,EEF_STATE_SPACE)
        xy = json.loads(h.attrs['config_json'])['task']['source_xy_world']
    np.save(args.out/'commands.npy', actions)
    prefix = 'FASTWAM_RPC:'
    stderr = (args.out/'simulator_stderr.log').open('w')
    proc = subprocess.Popen([
        sys.executable, str(ROOT/'scripts/fastwam_online_sim_endpoint.py'),
        '--source-xy', *map(str, xy), '--out', str(args.out/'frames'), '--execute',
        '--max-steps', str(len(actions)), '--action-space', TARGET_ACTION_SPACE,
        '--state-space',EEF_STATE_SPACE,
    ], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
       text=True, env=dict(os.environ, MUJOCO_GL=os.environ.get('MUJOCO_GL', 'egl')))
    def receive():
        for line in proc.stdout:
            if line.startswith(prefix):
                obj = json.loads(line[len(prefix):])
                if not obj.get('ok'):
                    raise RuntimeError(obj)
                return obj
        raise RuntimeError(f'Endpoint exited: {proc.poll()}')
    errors = []
    state_errors=[]
    rows = []
    try:
        init = receive()
        assert init['action_space'] == TARGET_ACTION_SPACE
        assert init['state_space']==EEF_STATE_SPACE
        current=init['initial']
        state_errors.append(float(np.max(np.abs(np.asarray(init['initial']['eef_state8'])-expected_state[0]))))
        with (args.out/'actions.jsonl').open('w') as log:
            for i, command in enumerate(actions):
                if args.model_action_space==EEF_OFFSET_ACTION_SPACE:
                    state=current['eef_state8']
                    command=(bridge.offset_to_world_target(command,state) if bridge is not None
                             else eef_offset_to_target(command,np.r_[state[:3],target_quat(state[3:6])]))
                proc.stdin.write(json.dumps(dict(op='step', action7=command.tolist(),
                                                 action_space=TARGET_ACTION_SPACE))+'\n')
                proc.stdin.flush()
                reply = receive()
                rows.append(reply)
                current=reply['observation']
                state_errors.append(float(np.max(np.abs(np.asarray(reply['observation']['eef_state8'])-expected_state[i+1]))))
                errors.append(float(np.linalg.norm(np.asarray(reply['observation']['eef_xyz'])
                                                   - expected[i+1,:3])))
                log.write(json.dumps(reply)+'\n')
        last = rows[-1]['observation']
        summary = dict(test='fresh_simulator_rpc_control_regression_not_model_inference',
                       action_space=TARGET_ACTION_SPACE, executed_steps=len(rows),
                       physics_states_restored=0, expert_reset_events_at_runtime=0,
                       mean_eef_error_m=float(np.mean(errors)), max_eef_error_m=max(errors),
                       state_space=EEF_STATE_SPACE,max_measured_state_error=max(state_errors),
                       model_action_space=args.model_action_space,
                       frontend_bridge=str(args.policy_bridge) if args.policy_bridge else None,
                       task_success=last['task_success'], grasped_at_end=last['grasped'],
                       collision=any(r['collision'] for r in rows))
        summary['passed'] = bool(summary['task_success'] and not summary['collision']
                                 and not summary['grasped_at_end'] and max(errors)<.002)
        summary['passed']=bool(summary['passed'] and max(state_errors)<1e-4)
        (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(json.dumps(summary, indent=2))
        return 0 if summary['passed'] else 1
    finally:
        if proc.poll() is None:
            proc.stdin.write('{"op":"close"}\n')
            proc.stdin.flush()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        stderr.close()


if __name__ == '__main__':
    raise SystemExit(main())
