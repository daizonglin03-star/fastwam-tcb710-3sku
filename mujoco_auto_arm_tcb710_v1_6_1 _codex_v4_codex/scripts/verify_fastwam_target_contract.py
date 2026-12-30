#!/usr/bin/env python3
"""Real MuJoCo regression of self-contained labels, with no runtime reset oracle."""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autoarm.fastwam_action_contract import (read_target_actions, TARGET_ACTION_SPACE,
    EEF_OFFSET_ACTION_SPACE,read_eef_offset_actions,eef_offset_to_target)
from autoarm.fastwam_ik_adapter import FastWAMTargetAdapter
from autoarm.replay import EpisodeReplayData, ReplaySession
from autoarm.sim_env import get_can_pos
from scripts.compare_fastwam_ik_control import make_recorded_env


def verify(path,model_action_space=TARGET_ACTION_SPACE,*,commands_override=None):
    # Conversion and execution are separate: runtime only receives the 7D array.
    with h5py.File(path) as h:
        commands = (read_eef_offset_actions(h) if model_action_space==EEF_OFFSET_ACTION_SPACE
                    else read_target_actions(h)).astype(np.float32)
    if commands_override is not None:
        supplied=np.asarray(commands_override,dtype=np.float32)
        if supplied.shape!=commands.shape or not np.isfinite(supplied).all():
            raise ValueError('Precision diagnostic must preserve all finite 7D commands')
        commands=supplied
    ep = EpisodeReplayData(path)
    env = make_recorded_env(ep, False)
    errors, object_errors, rows = [], [], []
    reason = None
    try:
        ReplaySession(ep, env, mode="actions", tolerance_m=0.002)  # initial state ONLY
        adapter = FastWAMTargetAdapter(env)
        for i, command in enumerate(commands):
            try:
                if model_action_space==EEF_OFFSET_ACTION_SPACE:
                    pos,quat=env._eef_pose()
                    command=eef_offset_to_target(command,np.r_[pos,quat])
                info, diag = adapter.step(command)
            except RuntimeError as exc:
                reason = str(exc)
                break
            errors.append(float(np.linalg.norm(env._eef_pose()[0]-ep.poses[i+1, :3])))
            object_errors.append(float(np.linalg.norm(get_can_pos(env)-ep.can_xyz[i+1])))
            rows.append(diag)
            if diag["collision"]:
                reason = "collision_guard"
                break
        success = bool(env._check_success())
        truth = env.get_ground_truth()
        result = dict(source=str(Path(path).resolve()), action_space=TARGET_ACTION_SPACE,
                      model_action_space=model_action_space,
                      planned_steps=len(commands), executed_steps=len(rows), stop_reason=reason,
                      expert_reset_events_at_runtime=0, tracking_hold_steps=0,
                      mean_eef_error_m=float(np.mean(errors)) if errors else None,
                      max_eef_error_m=max(errors, default=None),
                      max_object_error_m=max(object_errors, default=None),
                      task_success=success, grasped_at_end=bool(truth["contact/grasped"]),
                      collision=any(r["collision"] for r in rows),
                      passed=bool(reason is None and len(rows)==len(commands) and success
                                  and max(errors, default=float("inf")) < 0.002
                                  and max(object_errors, default=float("inf")) < 0.002))
        return result
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument('--model-action-space',choices=(TARGET_ACTION_SPACE,EEF_OFFSET_ACTION_SPACE),default=TARGET_ACTION_SPACE)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for path in args.episodes:
        result = verify(path,args.model_action_space)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        args.out.write_text(json.dumps(dict(passed=all(r["passed"] for r in results),
                                           episodes=results), indent=2)+"\n")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
