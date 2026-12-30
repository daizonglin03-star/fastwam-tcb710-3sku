"""Independent Panda auto-task runner for MuJoCo / robosuite."""
from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import time
import traceback

import numpy as np

from .config import SKILLS, validate
from .commands import CommandRejected, execute_command, live_command_generator
from .executor import AutoExecutor, EpisodeLimit, CommandCancelled, configure_world
from .collision import CollisionBlocked
from .recorder import EpisodeRecorder, atomic_json
from .sim_env import make_env, get_can_pos, get_bin_target, can_in_bin


def _write_skill_timeline(path, rows):
    columns = ["name", "start_step", "end_step", "steps", "sim_start_s", "sim_end_s",
               "sim_duration_s", "wall_duration_s", "success", "pos_error_m"]
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def _default_run_dir():
    project = Path(__file__).resolve().parents[1]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return project / "outputs" / ("run_%s" % stamp)


def run(config, output=None, *, initial_snapshot=None, initial_policy_context=None):
    """Execute a real MuJoCo task. No local training/data project imports."""
    cfg = validate(config)
    sim_cfg, task = cfg["simulation"], cfg["task"]
    if cfg["recording"]["mode"] in ("skillwm", "episode"):
        # Check codec before allocating a MuJoCo scene or starting episode.
        from .capture import probe_hevc_tools
        probe_hevc_tools()
    output_dir = Path(output).expanduser().resolve() if output else _default_run_dir()
    hdf5_mode = cfg['recording']['mode'] == 'hdf5'
    if hdf5_mode:
        from .hdf5_episode import HDF5EpisodeRecorder, output_path
        output_dir = output_path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Output already exists (never overwrite): %s" % output_dir)
    started = time.perf_counter()
    env = None
    recorder = None
    ex = None
    summary = {"schema": "mujoco_auto_arm_standalone_v1", "task": task["type"],
               "seed": sim_cfg["seed"], "robot": sim_cfg["robot"], "status": "not_started", "success": False,
               "independent_of_legacy_projects": True, "run_dir": str(output_dir),
               "skill_results": [], "config": cfg}
    # Make the scripted GRASP policy auditable across Episode datasets.
    # State replay restores saved physics independently of this optional field.
    if sim_cfg['robot'] == 'TCB710':
        from .skills import TCB710_GRASP_POLICY_VERSION
        summary['grasp_policy_version'] = TCB710_GRASP_POLICY_VERSION
        summary['grasp_speed_profile'] = cfg['motion']['grasp_speed_profile']
    init_ok = False
    failure_reason = None
    try:
        np.random.seed(sim_cfg["seed"])
        print("[SIM] Create MuJoCo %s PickPlaceCan, gui=%s, video=%s" %
              (sim_cfg["robot"], sim_cfg["gui"], sim_cfg["video"]), flush=True)
        if sim_cfg['robot'] == 'TCB710':
            print('[CONTACT PROFILE]', sim_cfg['contact_profile'],flush=True)
        env = make_env(render=sim_cfg["gui"], image_size=sim_cfg["camera_size"],
                       hard_reset=False, controller=sim_cfg["controller"],
                       camera_width=sim_cfg["camera_width"],
                       camera_height=sim_cfg["camera_height"], robot=sim_cfg["robot"],
                       contact_profile=sim_cfg["contact_profile"],
                       gripper_collision_profile=sim_cfg['gripper_collision_profile'],
                       arm_motion_profile=sim_cfg['arm_motion_profile'],
                       collision_guard=sim_cfg['collision_guard'],
                       object_scene=sim_cfg['object_scene'],
                       **({'environment_profile': sim_cfg['environment_profile']}
                          if sim_cfg['environment_profile'] != 'legacy' else {}),
                       **({'external_camera_profile': sim_cfg['external_camera_profile']}
                          if sim_cfg.get('external_camera_profile', 'legacy') != 'legacy' else {}),
                       **({'wrist_camera_profile': sim_cfg['wrist_camera_profile']}
                          if sim_cfg.get('wrist_camera_profile', 'legacy') != 'legacy' else {}))
        ex = AutoExecutor(env, render=sim_cfg["gui"], clip_len=8,
                          max_control_steps=sim_cfg["max_control_steps"],
                          max_wall_seconds=sim_cfg["max_wall_seconds"],
                          playback_rate=sim_cfg["playback_rate"], **cfg["motion"])
        ex.reset()
        world = configure_world(env, cfg)
        if initial_snapshot is not None:
            from .recovery_snapshot import restore_snapshot
            summary['offline_recovery_initialization'] = restore_snapshot(env, initial_snapshot,
                policy_context=initial_policy_context)
            # Recompute task metadata from the restored object before recording.
            world['source_xyz_actual'] = get_can_pos(env).astype(float).tolist()
        ex.refresh_obs()
        summary["world_setup"] = world
        print("[WORLD] %s" % json.dumps(world), flush=True)
        recorder_class = HDF5EpisodeRecorder if hdf5_mode else EpisodeRecorder
        recorder = recorder_class(output_dir, fps=sim_cfg["control_hz"],
                                   enabled=sim_cfg["video"],
                                   hold_frames=sim_cfg["terminal_hold_frames"],
                                   recording=cfg["recording"],
                                   camera_width=sim_cfg["camera_width"] or sim_cfg["camera_size"],
                                   camera_height=sim_cfg["camera_height"] or sim_cfg["camera_size"],
                                   robot=sim_cfg["robot"])
        ex.recorder = recorder
        if hdf5_mode:
            recorder.set_task(task, world, env)
        ex.begin()
        if initial_policy_context is not None:
            if not hdf5_mode or initial_snapshot is None:
                raise ValueError('Policy context is only supported for HDF5 offline recoveries')
            recorder.file.attrs['initial_policy_context_json']=json.dumps(initial_policy_context,allow_nan=False)
        init_ok = True
        summary["status"] = "running"
        summary["start_sim_time_s"] = ex.sim_started
        if task["type"] == "pick_place_can":
            items = [(name, None) for name in task["skills"]]
            if initial_snapshot is not None:
                recovery_kind=(initial_policy_context or {}).get('recovery_kind')
                items.insert(0, ('RECOVERY_GRIP_HOLD' if recovery_kind=='carry'
                                 else 'RECOVERY_CLEARANCE', None))
        elif task["type"] == "move_to_pose":
            items = [("MOVE_EEF", task["eef_target_xyz"])]
        elif task["type"] == "waypoints":
            items = [("WAYPOINT_%02d" % (i+1), xyz) for i, xyz in enumerate(task["waypoints_xyz"])]
        elif task["type"] == "command_sequence":
            items = [("CMD_%03d_%s" % (i+1, cmd["action"].upper()), cmd)
                     for i, cmd in enumerate(task["commands"])]
            summary["command_count_planned"] = len(items)
            if (initial_snapshot is not None
                    and (initial_policy_context or {}).get('recovery_kind')=='carry'):
                items.insert(0,('RECOVERY_GRIP_HOLD',None))
        elif task["type"] == "live_control":
            items = live_command_generator(ex)
            summary["live_control"] = True
        else:
            raise ValueError("Unexpected task type: %s" % task["type"])
        has_failed_command = False
        for name, goal in items:
            recorder.set_skill(name)
            start_steps = ex.steps
            start_sim = float(env.sim.data.time)
            start_wall = time.perf_counter()
            if cfg["recording"]["mode"] == "skillwm":
                recorder.capture_boundary(name, "before", start_steps, start_sim)
            recorder.event("task_step_start", name=name,
                           command=goal if isinstance(goal, dict) else None,
                           target_xyz=goal if not isinstance(goal, dict) else None,
                           control_step=start_steps)
            print("[START] %s | step=%d | sim=%.2fs" % (name, ex.steps, start_sim), flush=True)
            error = None
            cancelled = False
            command_error = None
            try:
                if isinstance(goal, dict):
                    ok, error = execute_command(ex, goal)
                elif goal is None:
                    if name == 'RECOVERY_CLEARANCE' and initial_snapshot is not None:
                        from .recovery_snapshot import prepare_expert_recovery
                        ok = prepare_expert_recovery(ex)
                    elif name == 'RECOVERY_GRIP_HOLD' and initial_snapshot is not None:
                        from .recovery_snapshot import prepare_expert_carry_recovery
                        ok = prepare_expert_carry_recovery(ex)
                    else:
                        ok = ex.execute(name)
                elif name == "MOVE_EEF":
                    ok, error = ex.move_eef(goal)
                else:
                    ok = ex.move_cartesian_path(goal, waypoint_step=0.04, max_steps_per_waypoint=60)
                    if ok:
                        error = float(np.linalg.norm(np.asarray(ex.obs["robot0_eef_pos"]) - np.asarray(goal)))
            except CommandRejected as exc:
                ok = False
                error = None
                command_error = str(exc)
                recorder.event("command_rejected", name=name, reason=command_error)
                print("[COMMAND REJECTED] %s: %s" % (name, command_error), flush=True)
            except CommandCancelled as exc:
                if task["type"] != "live_control":
                    raise
                cancelled = True
                ok = False
                error = None
                ex.cancel_event.clear()
                recorder.event("operator_cancelled_current_motion", name=name, detail=str(exc))
                print("[LIVE HALTED] %s" % name, flush=True)
            finally:
                if cfg["recording"]["mode"] == "skillwm":
                    recorder.capture_boundary(name, "after", ex.steps, float(env.sim.data.time))
            row = {
                "name": name, "start_step": int(start_steps), "end_step": int(ex.steps),
                "steps": int(ex.steps - start_steps), "sim_start_s": start_sim,
                "sim_end_s": float(env.sim.data.time),
                "sim_duration_s": float(env.sim.data.time) - start_sim,
                "wall_duration_s": time.perf_counter() - start_wall,
                "success": bool(ok), "pos_error_m": error,
                "cancelled_by_operator": bool(cancelled), "command_error": command_error,
                "eef_xyz_after": np.asarray(ex.obs["robot0_eef_pos"]).astype(float).tolist(),
            }
            summary["skill_results"].append(row)
            if isinstance(goal, dict):
                summary.setdefault("command_history", []).append({
                    "name": name, "command": goal, "control_steps": row["steps"],
                    "success": bool(ok), "cancelled": bool(cancelled), "error": command_error,
                    "eef_xyz_after": row["eef_xyz_after"],
                })
            recorder.event("task_step_finish", name=name, result=row)
            print("[STEP] %-13s success=%s control_steps=%d" %
                  (name, bool(ok), row["steps"]), flush=True)
            if not ok:
                has_failed_command = True
                failure_reason = "Task step returned false: %s" % name
                summary["status"] = "command_failed" if isinstance(goal, dict) else "skill_failed"
                if not (isinstance(goal, dict) and goal.get("on_failure") == "continue"):
                    break
        else:
            summary["status"] = "command_failures" if has_failed_command else "success"
            if task["type"] == "pick_place_can":
                if task["skills"] == list(SKILLS):
                    final = get_can_pos(env)
                    expected = np.asarray(world["target_xy_world"], dtype=float)
                    xy_err = float(np.linalg.norm(final[:2] - expected))
                    summary["target_xy_error_m"] = xy_err
                    summary["task_success"] = bool(can_in_bin(env) and xy_err <= task["target_xy_tolerance_m"])
                    if not summary["task_success"]:
                        summary["status"] = "target_not_satisfied"
                else:
                    summary["status"] = "partial_sequence_completed"
                    summary["task_success"] = False
            elif task["type"] in ("command_sequence", "live_control"):
                summary["task_success"] = bool(summary["skill_results"] and not has_failed_command)
                summary["command_count_executed"] = len(summary["skill_results"])
                summary["completion_meaning"] = "All supplied control commands completed; not a generic task-planning or collision-safety claim"
                if not summary["skill_results"]:
                    summary["status"] = "empty_live_session"
            else:
                summary["task_success"] = True
            summary["success"] = bool(summary["task_success"])
        if summary["status"] != "success":
            summary["success"] = False
            summary["task_success"] = False
    except CollisionBlocked as exc:
        failure_reason = str(exc)
        summary['status'] = 'collision_blocked'
        summary['success'] = False
        summary['task_success'] = False
        summary['collision_contacts'] = exc.contacts
        print('[COLLISION STOP] %s' % failure_reason, flush=True)
    except (EpisodeLimit, KeyboardInterrupt) as exc:
        failure_reason = "%s: %s" % (type(exc).__name__, exc)
        summary["status"] = "censored_limit" if isinstance(exc, EpisodeLimit) else "interrupted"
        summary["success"] = False
        summary["task_success"] = False
        print("[STOP] %s" % failure_reason, flush=True)
    except Exception as exc:
        failure_reason = "%s: %s" % (type(exc).__name__, exc)
        summary["status"] = "exception"
        summary["success"] = False
        summary["task_success"] = False
        summary["exception_traceback"] = traceback.format_exc()
        print("[ERROR] %s\n%s" % (failure_reason, traceback.format_exc()), flush=True)
        if not init_ok:
            # Construction/preflight errors should propagate; do not claim an experiment ran.
            raise
    finally:
        if ex is not None and ex.obs is not None and env is not None:
            summary["control_steps"] = int(ex.steps)
            summary["sim_elapsed_s"] = (float(env.sim.data.time) - float(ex.sim_started)
                                        if ex.sim_started is not None else 0.0)
            summary["final_can_xyz"] = get_can_pos(env).tolist()
        if failure_reason:
            summary["failure_reason"] = failure_reason
        summary["wall_elapsed_s"] = time.perf_counter() - started
        if recorder is not None:
            try:
                if not hdf5_mode and (cfg["recording"]["mode"] != "episode" or
                        cfg["recording"].get("save_skill_metadata", True)):
                    _write_skill_timeline(output_dir / "skill_timeline.csv", summary["skill_results"])
                recorder.event("end", status=summary["status"], failure_reason=failure_reason)
                if ex is not None:
                    recorder.set_skill("FINISHED")
                info = recorder.finish(result=summary)
                if info and not all(v["verified"] for v in info.values()):
                    summary["status"] = "video_verify_failed"
                    summary["success"] = False
                    atomic_json(output_dir / "episode_summary.json", summary)
                print("[OUTPUT] %s" % output_dir, flush=True)
            except Exception as exc:
                print("[RECORD ERROR] %s: %s" % (type(exc).__name__, exc), flush=True)
                summary["recording_exception"] = "%s: %s" % (type(exc).__name__, exc)
                summary["success"] = False
                if hdf5_mode:
                    recorder.finish(result=summary)
                else:
                    atomic_json(output_dir / "episode_summary.json", summary)
        if env is not None:
            if sim_cfg["gui"] and ex is not None and ex.obs is not None:
                hold = float(sim_cfg["gui_hold_seconds"])
                until = time.perf_counter() + hold
                while time.perf_counter() < until:
                    try:
                        env.render()
                    except Exception:
                        break
                    time.sleep(0.05)
            try:
                env.close()
            except Exception as exc:
                print("[CLOSE WARN] %s" % exc, flush=True)
    print("[DONE] status=%s success=%s steps=%d sim_time=%.2fs" %
          (summary["status"], bool(summary["success"]),
           summary.get("control_steps", 0), summary.get("sim_elapsed_s", 0.0)), flush=True)
    return summary
