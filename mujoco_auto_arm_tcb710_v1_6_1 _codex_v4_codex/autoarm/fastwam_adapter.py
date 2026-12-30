"""TCB710 HDF5 v3 -> Fast-WAM LeRobot v3 training dataset export.

This adapter never modifies the original HDF5. It supports historical raw
controller commands and versioned self-contained IK targets. Min-Max storage
is decoded before conversion and Fast-WAM train-only normalization.
"""
from __future__ import annotations

import json
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import h5py
import numpy as np

from .action_normalization import (CONTROLLER_ACTION_SPACE, MINMAX_ACTION_SPACE,
                                   read_controller_actions)
from .fastwam_action_contract import (TARGET_ACTION_SPACE, TARGET_COLUMNS, read_target_actions,
                                      EEF_OFFSET_ACTION_SPACE,read_eef_offset_actions,target_to_eef_offset,
                                      read_reference_observations,read_policy_states,
                                      JOINT_STATE_SPACE,EEF_STATE_SPACE,EEF_STATE_COLUMNS)

SCHEMA = "autoarm_hdf5_episode_v3"
CAMERA_KEYS = ("external", "wrist")
ACTION_COLUMNS = ("dx", "dy", "dz", "dRx", "dRy", "dRz", "gripper")
STATE_COLUMNS = ("j1", "j2", "j3", "j4", "j5", "j6", "j7", "gripper_joint")
VIDEO_INTERVAL = 4
ACTION_HORIZON = 32
VIDEO_FRAMES = ACTION_HORIZON // VIDEO_INTERVAL + 1


@dataclass
class Audit:
    source: str
    schema: str
    complete: bool
    robot: str
    episode_result: str
    failure_reason: str
    success: bool
    instruction: str
    instruction_valid: bool
    control_fps: float
    observations: int
    actions: int
    image_shape: tuple[int, int, int]
    raw_complete_windows: int
    lerobot_complete_windows: int
    cameras_dynamic: dict[str, bool]
    static_warnings: list[str]
    notes: list[str]


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _required(h: h5py.File, name: str):
    if name not in h:
        raise ValueError(f"Missing HDF5 field: {name}")
    return h[name]


def audit_hdf5(path: str | Path, *, reject_static: bool = False) -> Audit:
    path = Path(path).expanduser().resolve()
    with h5py.File(path, "r") as h:
        schema = _text(h.attrs.get("schema", ""))
        if schema != SCHEMA:
            raise ValueError(f"Expected {SCHEMA}, got {schema}")
        complete = bool(h.attrs.get("complete", False))
        if not complete:
            raise ValueError("Incomplete HDF5 episode")
        robot = _text(h.attrs.get("robot", ""))
        if robot != "TCB710":
            raise ValueError(f"Expected TCB710 robot, got {robot}")
        action_space = _text(h.attrs.get("action_space", ""))
        if action_space not in (CONTROLLER_ACTION_SPACE, MINMAX_ACTION_SPACE):
            raise ValueError(f"Unexpected action_space: {action_space}")

        observation = _required(h, "eef_pose")
        joint = _required(h, "joint")
        action = _required(h, "action")
        times = np.asarray(_required(h, "motion_timestamp")[:], dtype=np.float64)
        image_times = np.asarray(_required(h, "image_timestamp")[:], dtype=np.float64)
        action_times = np.asarray(_required(h, "action_timestamp")[:], dtype=np.float64)
        f, n = len(observation), len(action)
        if f != n + 1 or n < ACTION_HORIZON:
            raise ValueError(f"Need F=N+1 and N>={ACTION_HORIZON}; got F={f}, N={n}")
        if observation.shape != (f, 7) or joint.shape != (f, 8) or action.shape != (n, 7):
            raise ValueError("Invalid EEF/joint/action tensor shapes")
        if times.shape != (f,) or image_times.shape != (f,) or action_times.shape != (n, 2):
            raise ValueError("Invalid timestamp tensor shapes")
        if not np.isfinite(times).all() or not np.isfinite(action_times).all():
            raise ValueError("Timestamp contains NaN/Inf")
        if not np.all(np.diff(times) > 0):
            raise ValueError("Observation timestamps must be increasing")
        fps = float(h.attrs.get("control_hz", 0))
        if fps <= 0 or not np.isclose(fps, 20, atol=1e-4):
            raise ValueError(f"FastWAM TCB710 adapter expects 20 Hz, got {fps}")
        if not np.allclose(np.diff(times), 1.0 / fps, atol=1e-5, rtol=0):
            raise ValueError("Unexpected time gaps or variable FPS")
        if not np.allclose(image_times, times, atol=1e-6, rtol=0):
            raise ValueError("RGB timestamps do not align with robot state")
        if not np.allclose(action_times[:, 0], times[:-1], atol=1e-6, rtol=0) or not np.allclose(
            action_times[:, 1], times[1:], atol=1e-6, rtol=0
        ):
            raise ValueError("Action transition timestamps do not align with observations")
        if not np.isfinite(action[:]).all() or not np.isfinite(joint[:]).all():
            raise ValueError("Nonfinite action/robot state")
        read_controller_actions(h)
        if not np.isfinite(observation[:]).all():
            raise ValueError("Nonfinite EEF pose")
        if not np.allclose(np.linalg.norm(observation[:, 3:7], axis=1), 1.0, atol=1e-4):
            raise ValueError("EEF quaternion is not unit normalized")
        cameras_dynamic: dict[str, bool] = {}
        warnings: list[str] = []
        shape: tuple[int, int, int] | None = None
        for cam in CAMERA_KEYS:
            ds = _required(h, f"cameraColor/{cam}")
            if ds.ndim != 4 or ds.shape[0] != f or ds.shape[-1] != 3 or ds.dtype != np.uint8:
                raise ValueError(f"cameraColor/{cam} must be RGB uint8 [F,H,W,3]")
            if shape is None:
                shape = tuple(ds.shape[1:])
            elif shape != tuple(ds.shape[1:]):
                raise ValueError("Camera frame dimensions differ")
            indices = sorted(set(np.linspace(0, f - 1, min(12, f), dtype=int).tolist()))
            samples = [ds[i].astype(np.int16) for i in indices]
            dynamic = any(float(np.mean(np.abs(samples[i + 1] - samples[i]))) >= 0.2
                          for i in range(len(samples) - 1))
            cameras_dynamic[cam] = dynamic
            if not dynamic:
                warnings.append(f"cameraColor/{cam} has very low sampled motion; inspect manually")
        if reject_static and warnings:
            raise ValueError("; ".join(warnings))
        task = _required(h, "task")
        instruction = _text(task.attrs.get("instruction", "")).strip()
        instruction_valid = bool(task.attrs.get("instruction_valid", False))
        if not instruction_valid or not instruction:
            raise ValueError("Missing or invalid task instruction (Fast-WAM needs text conditioning)")
        outcome = _text(h.attrs.get("episode_result", "unknown"))
        if outcome not in ("success", "observed_failure", "truncated", "technical_error"):
            raise ValueError(f"Unexpected episode_result: {outcome}")
        if int(h.attrs.get("action_count", n)) != n:
            raise ValueError("action_count attribute mismatch")
        notes = [
            "Raw HDF5 terminal observation is preserved but the LeRobot export omits it:",
            "LeRobot rows contain exactly one real observation and one real controller action.",
            "Fast-WAM actions retain normalized_relative_ik_pose semantics, NOT LIBERO metric deltas.",
        ]
        if outcome == "observed_failure":
            notes.append("Valid failed trajectory; excluded from successful demonstrations by default.")
        return Audit(
            source=str(path), schema=schema, complete=complete, robot=robot,
            episode_result=outcome, failure_reason=_text(h.attrs.get("failure_reason", "")),
            success=bool(h.attrs.get("success", False)),
            instruction=instruction, instruction_valid=instruction_valid, control_fps=fps,
            observations=f, actions=n, image_shape=shape or (0, 0, 0),
            raw_complete_windows=max(0, f - (ACTION_HORIZON + 1) + 1),
            lerobot_complete_windows=max(0, n - (ACTION_HORIZON + 1) + 1),
            cameras_dynamic=cameras_dynamic, static_warnings=warnings, notes=notes,
        )


def _get_lerobot_class():
    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as e:
            raise RuntimeError(
                "LeRobot dataset writer is unavailable. Install the official 'lerobot' "
                "package in a separate export environment."
            ) from e
    return LeRobotDataset


def _resize_rgb(image: np.ndarray, height: int, width: int) -> np.ndarray:
    if image.shape[:2] == (height, width):
        return np.ascontiguousarray(image)
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is needed for the RGB resize. pip install opencv-python-headless") from exc
    # cv2.resize preserves the RGB channel order of this already-RGB input.
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _features(height: int, width: int, action_space=CONTROLLER_ACTION_SPACE,
              state_space=JOINT_STATE_SPACE) -> dict:
    video = {"dtype": "video", "shape": (height, width, 3),
             "names": ["height", "width", "channels"]}
    return {
        "observation.images.image": dict(video),
        "observation.images.wrist_image": dict(video),
        "observation.state": {"dtype": "float32", "shape": (8,), "names": list(
            EEF_STATE_COLUMNS if state_space==EEF_STATE_SPACE else STATE_COLUMNS)},
        "action": {"dtype": "float32", "shape": (7,), "names": list(
            TARGET_COLUMNS if action_space == TARGET_ACTION_SPACE else ACTION_COLUMNS)},
    }


def export_lerobot_v3(
    sources: list[str | Path], output: str | Path, *,
    include_failures: bool = False, image_size: int = 224,
    repo_id: str = "local/tcb710_fastwam", reject_static: bool = False,
    writer_cls: Optional[type] = None,
    action_space: str = CONTROLLER_ACTION_SPACE,
    state_space: str = JOINT_STATE_SPACE,
) -> dict:
    """Write a fresh LeRobot v3 local dataset using the official LeRobot writer.

    The terminal state has no real action. It is *not* exported as a synthetic
    trainable action. This loses one potential full 32-step image window but
    guarantees every LeRobot row corresponds to a real executed command.
    """
    if image_size < 32 or image_size % 2:
        raise ValueError("image_size must be an even integer >=32")
    if action_space not in (CONTROLLER_ACTION_SPACE, TARGET_ACTION_SPACE,EEF_OFFSET_ACTION_SPACE):
        raise ValueError(f"Unsupported export action space: {action_space}")
    if state_space not in (JOINT_STATE_SPACE,EEF_STATE_SPACE):
        raise ValueError(f"Unsupported export state space: {state_space}")
    if action_space==EEF_OFFSET_ACTION_SPACE and state_space!=EEF_STATE_SPACE:
        raise ValueError('Measured EEF offsets require measured Cartesian state')
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; choose a fresh directory")
    if not sources:
        raise ValueError("No .hdf5 input files supplied")
    audits = []
    rejected = []
    for source in sources:
        try:
            audit = audit_hdf5(source, reject_static=reject_static)
        except (OSError, ValueError) as exc:
            rejected.append({"source": str(source), "reason": str(exc)})
            continue
        if audit.episode_result != "success" and not (
            include_failures and audit.episode_result == "observed_failure"
        ):
            rejected.append({"source": audit.source, "reason": "not a successful expert demonstration"})
            continue
        audits.append(audit)
        if state_space==EEF_STATE_SPACE:
            with h5py.File(audit.source) as h:
                read_policy_states(h,state_space)
        if action_space in (TARGET_ACTION_SPACE,EEF_OFFSET_ACTION_SPACE):
            with h5py.File(audit.source) as h:
                read_target_actions(h)
    if not audits:
        raise ValueError(f"No eligible Episode for export. Rejections: {rejected}")
    writer_cls = writer_cls or _get_lerobot_class()
    # Do not create output manually: the official writer owns directory creation.
    writer = writer_cls.create(
        repo_id=repo_id, root=output, fps=20, robot_type="tcb710",
        features=_features(image_size, image_size, action_space,state_space), use_videos=True,
        image_writer_threads=2, image_writer_processes=0,
    )
    manifest = []
    try:
        for audit in audits:
            with h5py.File(audit.source, "r") as h:
                n = audit.actions
                policy_states=read_policy_states(h,state_space)
                controller_actions = (read_target_actions(h) if action_space == TARGET_ACTION_SPACE
                                      else read_eef_offset_actions(h) if action_space==EEF_OFFSET_ACTION_SPACE
                                      else read_controller_actions(h))
                # Only true actions at t=0..N-1 are written; final obs F-1 has no action.
                for t in range(n):
                    frame = {
                        "observation.images.image": _resize_rgb(
                            np.asarray(h["cameraColor/external"][t]), image_size, image_size
                        ),
                        "observation.images.wrist_image": _resize_rgb(
                            np.asarray(h["cameraColor/wrist"][t]), image_size, image_size
                        ),
                        "observation.state": policy_states[t],
                        "action": np.asarray(controller_actions[t], dtype=np.float32),
                        "task": audit.instruction,
                    }
                    writer.add_frame(frame)
                writer.save_episode()
            manifest.append(asdict(audit))
    finally:
        # Mandatory for LeRobot v3: flushes Parquet writers and metadata footer.
        writer.finalize()
    report = {
        "format": "LeRobot 3.0 via official LeRobot writer",
        "repo_id": repo_id,
        "dataset_dir": str(output),
        "episodes_exported": len(manifest),
        "frames_exported": sum(item["actions"] for item in manifest),
        "episodes_skipped": rejected,
        "state_semantics": "7 measured arm joint angles (rad) + gripper joint angle (rad)",
        "state_space": state_space,
        "action_semantics": "7 raw TCB710 normalized_relative_ik_pose controller commands",
        "action_space": action_space,
        "source_video_fps": 20,
        "video_sample_stride_for_fastwam": VIDEO_INTERVAL,
        "action_horizon_for_fastwam": ACTION_HORIZON,
        "image_shape": [image_size, image_size, 3],
        "terminal_observation_omitted_to_avoid_fabricated_action": True,
        "warning": "Train normalization stats on TCB710 data; do not reuse LIBERO dataset_stats.json.",
        "episodes": manifest,
    }
    if state_space==EEF_STATE_SPACE:
        report['state_semantics']='Measured world EEF XYZ (m), downward-relative rotation vector (rad), gripper hinge angle (rad) and hinge velocity (rad/s)'
    if action_space == EEF_OFFSET_ACTION_SPACE:
        report['action_semantics']=('IK target offsets from the current measured EEF: world XYZ displacement (m), '
            'world rotation increment (rad), absolute continuous gripper command. Converted to complete '
            'world targets before execution, with no hidden IK reference or expert reset dependency.')
    if action_space == TARGET_ACTION_SPACE:
        report["action_semantics"] = (
            "World XYZ IK targets (m), world rotation vector relative to [0,1,0,0] "
            "downward xyzw quaternion (rad), continuous gripper [-1,1]. "
            "Complete IK reference replaced each step; no runtime expert reset events.")
    # Extra manifest is ignored by official LeRobot v3 read path.
    (output / "fastwam_export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if action_space in (TARGET_ACTION_SPACE,EEF_OFFSET_ACTION_SPACE):
        report = export_reference_observations(output)
    return report


def export_reference_observations(output):
    """Attach causal controller observations without re-encoding camera videos."""
    output = Path(output)
    path = output/'fastwam_export_report.json'
    report = json.loads(path.read_text())
    if report.get('action_space') not in (TARGET_ACTION_SPACE,EEF_OFFSET_ACTION_SPACE):
        raise ValueError('Controller observations require the target action contract')
    references, transitions, histories = [], [], []
    for episode in report['episodes']:
        with h5py.File(episode['source']) as h:
            ref = read_reference_observations(h)
            targets = read_target_actions(h)
            if len(ref) != episode['actions']:
                raise ValueError('Episode changed since export')
            transition = ((np.linalg.norm(targets[:,:3]-ref[:,:3],axis=1)>.015)
                          | (np.linalg.norm(targets[:,3:6]-ref[:,3:6],axis=1)>.1)
                          | (np.abs(targets[:,6]-ref[:,6])>.02))
            references.append(ref)
            if report['action_space']==EEF_OFFSET_ACTION_SPACE:
                poses=np.asarray(h['eef_pose'])[:-1]
                references[-1]=np.asarray([target_to_eef_offset(r,p) for r,p in zip(ref,poses)],dtype=np.float32)
            transitions.append(transition)
            first_state=read_policy_states(h,report.get('state_space',JOINT_STATE_SPACE))[0]
            if 'initial_policy_context_json' in h.attrs:
                context=json.loads(h.attrs['initial_policy_context_json'])
                history=np.asarray(context['measured_history8'],dtype=np.float32)
                if (context['state_space']!=report['state_space'] or history.ndim!=2
                        or history.shape[1]!=8 or not 1<=len(history)<=128
                        or not np.isfinite(history).all()):
                    raise ValueError('Recovery initial measured history/state mismatch')
                if not np.allclose(history[-1],first_state,rtol=0,atol=5e-6):
                    # mj_step leaves derived EEF kinematics at the last internal
                    # evaluation. Restoring qpos followed by mj_forward refreshes
                    # them. Prove physical joint identity instead of discarding
                    # the measured history or inventing a matching current pose.
                    if report['state_space']!=EEF_STATE_SPACE:
                        raise ValueError('Recovery initial measured history/state mismatch')
                    if 'measured_joint8' not in context:
                        from .recovery_snapshot import context_from_policy_rollout
                        logged=context_from_policy_rollout(context['source_rollout'],context['policy_control_step'])
                        if not np.allclose(history,logged['measured_history8'],rtol=0,atol=5e-6):
                            raise ValueError('Recovery history differs from executed policy log')
                        source_joints=np.asarray(logged['measured_joint8'])
                    else:
                        source_joints=np.asarray(context['measured_joint8'])
                    if (source_joints.shape!=(8,) or not np.isfinite(source_joints).all()
                            or not np.allclose(source_joints,h['joint'][0],rtol=0,atol=5e-6)
                            or not np.allclose(history[-1,6:],first_state[6:],rtol=0,atol=5e-6)):
                        raise ValueError('Recovery initial measured joint/state mismatch')
                    episode['initial_observation_refresh_delta8']=(first_state-history[-1]).tolist()
            else:
                history=first_state[None]
            prior=history[-128:-1]
            histories.append(np.concatenate([np.repeat(history[:1],127-len(prior),axis=0),prior]))
    sidecar = output/'controller_observations.npz'
    np.savez_compressed(sidecar, reference7=np.concatenate(references),
                        transition=np.concatenate(transitions),history_before8=np.stack(histories))
    report['controller_observations'] = dict(file=sidecar.name,
        sha256=hashlib.sha256(sidecar.read_bytes()).hexdigest(),
        coordinates=report['action_space'],
        semantics='Causal observed controller reference before the next action; no next-action reset event')
    report['controller_observations']['history_semantics']='Per-episode 127 preceding measured states; left-padded with earliest causal state. No future expert state.'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


def list_hdf5_sources(path: str | Path) -> list[Path]:
    p = Path(path).expanduser().resolve()
    if p.is_file() and p.suffix.lower() in (".hdf5", ".h5"):
        return [p]
    if p.is_dir():
        return sorted({*p.rglob("*.hdf5"), *p.rglob("*.h5")})
    raise FileNotFoundError(f"Not a HDF5 file or directory: {p}")
