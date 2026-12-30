"""Replay a recorded Episode *inside* robosuite/MuJoCo (not a video player).

Two deliberately different replay modes:
* state: restore every saved MuJoCo physics state, enabling exact rewind/seek,
  paused inspection, and faithful scene reconstruction; no physics integration
  occurs between stored samples.
* actions: use env.step(recorded_action) to actually re-simulate the Episode,
  including saved IK reference resets when available; reports divergence and
  is NOT guaranteed deterministic, even with a saved initial state.

HDF5 v3 episodes store both measured poses and original controller inputs.
Historical v2 supports state replay; v1 also supports action replay.

Older v1.3 Episodes have no physics snapshots and can only use the diagnostic
"actions" mode, initialized from a seeded environment reset.
"""
from __future__ import annotations

import copy
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np

from .config import DEFAULT, _merge_known, validate
from .executor import configure_world, _refresh_observation
from .physics_trace import PhysicsTraceReader, file_sha256
from .recorder import atomic_json
from .sim_env import get_eef_pose, get_can_pos, make_env


class ReplayError(RuntimeError):
    pass


class EpisodeReplayData:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.is_hdf5 = self.root.is_file() and self.root.suffix.lower() in ('.h5', '.hdf5')
        if self.is_hdf5:
            from .hdf5_episode import read_episode
            (self.summary, self.manifest, self.poses, self.actions, self.times,
             self.controller_reset_counts, self.trace) = read_episode(self.root)
            config = copy.deepcopy(DEFAULT)
            _merge_known(config, self.summary['config'])
            config['simulation']['object_scene'] = self.summary['config'].get(
                'simulation', {}).get('object_scene', 'can')
            self.config = validate(config)
            if self.summary['robot'] != self.config['simulation']['robot']:
                raise ReplayError('Robot identity mismatch between Episode and configuration')
            self.total = len(self.times) - 1
            self.can_xyz = None
            from .hdf5_episode import read_ground_truth
            labels = read_ground_truth(self.root)
            if 'object/can_pose' in labels:
                self.can_xyz = labels['object/can_pose'][:, :3]
            self.data = {'eef_pose_xyz_xyzw': self.poses,
                         'observation_sim_time_s': self.times}
            if self.actions is not None:
                self.data['action'] = self.actions
            if self.manifest['schema'] == 'autoarm_hdf5_episode_v3':
                import h5py
                with h5py.File(self.root) as f:
                    self.data['controller_reset_during_action'] = f['state/controller_reset_during_action'][:]
            return
        for filename in ('episode_summary.json', 'capture_manifest.json', 'episode_numeric.npz'):
            if not (self.root / filename).is_file():
                raise FileNotFoundError('Episode is missing %s: %s' % (filename, self.root))
        self.summary = json.loads((self.root / 'episode_summary.json').read_text(encoding='utf-8'))
        self.manifest = json.loads((self.root / 'capture_manifest.json').read_text(encoding='utf-8'))
        config = copy.deepcopy(DEFAULT)
        _merge_known(config, self.summary['config'])
        config['simulation']['object_scene'] = self.summary['config'].get(
            'simulation', {}).get('object_scene', 'can')
        # Episodes predating CAD collision envelopes used only two pad boxes.
        config['simulation']['gripper_collision_profile'] = self.summary['config'].get(
            'simulation', {}).get('gripper_collision_profile', 'legacy_pads')
        config['simulation']['collision_guard'] = self.summary['config'].get(
            'simulation', {}).get('collision_guard', False)
        self.config = validate(config)
        if self.summary.get('robot') not in (None, self.config['simulation']['robot']):
            raise ReplayError('Robot identity mismatch between Episode summary and configuration')
        numeric_info = self.manifest['episode_numeric']
        numeric_file = self.root / numeric_info['file']
        if file_sha256(numeric_file) != numeric_info['sha256']:
            raise ReplayError('Episode numeric checksum mismatch; cannot safely replay')
        with np.load(numeric_file, allow_pickle=False) as raw:
            self.data = {key: np.asarray(raw[key]).copy() for key in raw.files}
        self.poses = self.data['eef_pose_xyz_xyzw']
        self.actions = self.data['action']
        self.times = self.data['observation_sim_time_s']
        self.total = len(self.actions)
        if int(self.manifest['frames']) != self.total + 1:
            raise ReplayError('Episode frame count differs from recorded Action count')
        if self.poses.shape != (self.total + 1, 7) or self.times.shape != (self.total + 1,):
            raise ReplayError('Incomplete saved Motion/Action sequence')
        if not np.array_equal(self.data['action_control_step'], np.arange(1, self.total + 1)):
            raise ReplayError('Episode actions are not in control-step order')
        if not np.all(np.isfinite(self.poses)) or not np.all(np.isfinite(self.actions)):
            raise ReplayError('Episode has invalid pose/action values')
        if not np.all(np.diff(self.times) > 0):
            raise ReplayError('Episode time is not increasing')
        if not np.allclose(self.data['action_start_sim_time_s'], self.times[:-1], atol=1e-4):
            raise ReplayError('Action timestamps do not match image timeline')
        if not np.allclose(self.data['action_end_sim_time_s'], self.times[1:], atol=1e-4):
            raise ReplayError('Action end timestamps do not match image timeline')
        self.controller_reset_counts = self.data.get('controller_reset_before_action')
        if self.controller_reset_counts is not None and len(self.controller_reset_counts) != self.total:
            raise ReplayError('IK reset event counts do not match action count')
        self.trace = None
        if 'physics_replay' in self.manifest:
            self.trace = PhysicsTraceReader(self.root, self.manifest['physics_replay'],
                                            expected_count=self.total + 1)
            if not np.allclose(self.trace.data['sim_time_s'], self.times, atol=1e-6):
                raise ReplayError('Physics trace times differ from camera/action timeline')
        self.can_xyz = None
        timeline = self.root / 'frame_timeline.csv'
        if timeline.is_file():
            with timeline.open('r', newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) == self.total + 1 and all(
                    all(k in row for k in ('can_x', 'can_y', 'can_z')) for row in rows):
                self.can_xyz = np.asarray([[float(row['can_x']),float(row['can_y']),
                                            float(row['can_z'])] for row in rows], dtype=np.float64)


class ReplaySession:
    """An episode-bound simulator instance with measurable pose fidelity."""

    def __init__(self, episode, env, *, mode='state', tolerance_m=0.002,
                 allow_model_mismatch=False):
        if mode not in ('state', 'actions'):
            raise ValueError('Replay mode must be state or actions')
        if mode == 'state' and episode.trace is None:
            raise ReplayError('This Episode has no saved physics states. Record with '
                              'recording.save_physics_states=true for --mode state. '
                              'Historical episodes with saved controller actions can use --mode actions.')
        if mode == 'actions' and episode.actions is None:
            raise ReplayError('This Episode stores eef_pose as XYZ + XYZW quaternion, '
                              'without controller actions. Use --mode state for simreplay.')
        self.ep = episode
        self.env = env
        if mode == 'actions':
            if episode.manifest.get('schema') == 'autoarm_hdf5_episode_v3':
                from .physics_trace import model_signature
                meta = episode.manifest
                if (meta['robot'] != episode.config['simulation']['robot'] or
                        meta['action_space'] != 'normalized_relative_ik_pose' or
                        meta['controller'] != 'IK_POSE'):
                    raise ReplayError('v3 robot/controller/action space mismatch')
                # Native backend identity is independent of the saved config.
                live_robot = 'TCB710' if hasattr(env, '_arm_qpos') else getattr(env.robots[0], 'name', None)
                if live_robot is not None and live_robot != meta['robot']:
                    raise ReplayError('v3 robot identity mismatch')
                if not meta.get('controller_law_version'):
                    raise ReplayError('v3 controller version unavailable; use --mode state')
                if not meta['controller_reset_events_recorded']:
                    raise ReplayError('v3 controller reset events are incomplete; use --mode state')
                if model_signature(env.sim) != meta['model_signature']:
                    raise ReplayError('v3 Action Replay model mismatch; use --mode state')
                live_mujoco = getattr(getattr(env, 'mj', None), '__version__', '')
                if meta['mujoco_version'] != live_mujoco:
                    raise ReplayError('v3 Action Replay MuJoCo version mismatch; use --mode state')
            spec = getattr(env, 'action_spec', None)
            if spec is None or episode.actions.ndim != 2 or episode.actions.shape[1] != len(spec[0]):
                raise ReplayError('Saved Action dimension does not match current controller')
            # The MuJoCo scene hash does not cover Python controller code.
            # Old v1.6 TCB710 Actions must not be silently re-simulated with
            # this revised controller and mistaken for deterministic replay.
            live_law = getattr(env, 'controller_law_version', None)
            saved_law = episode.manifest.get('controller_law_version')
            if live_law is not None and saved_law != live_law:
                # The gripper action channel was upgraded from a binary sign
                # command to a continuous angle mapping. Its endpoints -1/+1
                # are IDENTICAL, so saved v1.6.2 trajectories using ONLY those
                # endpoints remain valid when the seven-joint law is unchanged.
                compatible_endpoint_only = (
                    saved_law == 'tcb710_mass_scaled_velocity_servo_v1'
                    and live_law == 'tcb710_mass_scaled_velocity_servo_v1_grip_linear_v2'
                    and np.all(np.isclose(np.abs(episode.actions[:, -1]), 1.0,
                                          rtol=0.0, atol=1e-6))
                )
                if not compatible_endpoint_only:
                    raise ReplayError(
                        'TCB710 Action Replay controller mismatch: recorded=%r, current=%r. '
                        'Use --mode state for saved historical physics; for Action Replay '
                        'record a new Episode with the current controller.' %
                        (saved_law or 'legacy_v1.6_unversioned',live_law))
                print('[REPLAY COMPAT] Historical gripper actions use only -1/+1; '
                      'these endpoint targets are unchanged in the upgraded decoder.',
                      flush=True)
        self.mode = mode
        self.tolerance_m = float(tolerance_m)
        self.step = 0
        self.rows = []
        self.max_position_error = 0.0
        self.max_object_error = 0.0
        self.max_quaternion_angle = 0.0
        self.position_squared_sum = 0.0
        self.fidelity_good = True
        self.controller_events_available = (episode.controller_reset_counts is not None and
            bool(episode.manifest.get('controller_reset_events_recorded',
                 episode.manifest.get('physics_replay', {}).get('controller_reset_events_recorded', False))))
        self.model_differences = {}
        if episode.trace is not None:
            self.model_differences = episode.trace.check_model(env.sim, allow_model_mismatch)
            if mode == 'state' and not episode.manifest['physics_replay'].get('full_qpos_qvel_available'):
                raise ReplayError('Saved Episode has incomplete qpos/qvel; not eligible for state Replay')
            episode.trace.restore(env.sim, 0)
        if mode == 'actions' and episode.manifest.get('schema') == 'autoarm_hdf5_episode_v3':
            for key, value in episode.manifest['initial_controller'].items():
                setattr(env.robots[0].controller, key[len('initial_'):], value.copy())
        # If no physics trace exists, the caller has already reset/seeded the world.
        self._record_error(0)

    def _record_error(self, step):
        obs = _refresh_observation(self.env)
        eef, quat = get_eef_pose(obs)
        actual = np.concatenate((eef, quat)).astype(np.float64)
        expected = self.ep.poses[step]
        err = float(np.linalg.norm(actual[:3] - expected[:3]))
        q1 = actual[3:] / max(np.linalg.norm(actual[3:]), 1e-12)
        q2 = expected[3:] / max(np.linalg.norm(expected[3:]), 1e-12)
        quat_angle = float(2 * np.arccos(min(1.0, abs(float(np.dot(q1, q2))))))
        can_err = None
        if self.ep.can_xyz is not None:
            can_err = float(np.linalg.norm(get_can_pos(self.env) - self.ep.can_xyz[step]))
            self.max_object_error = max(self.max_object_error, can_err)
        stamp = float(self.env.sim.data.time)
        time_error = abs(stamp - float(self.ep.times[step]))
        self.max_position_error = max(self.max_position_error, err)
        self.max_quaternion_angle = max(self.max_quaternion_angle, quat_angle)
        self.position_squared_sum += err * err
        if (err > self.tolerance_m or quat_angle > math.radians(2.0) or
                time_error > 1e-3 or (can_err is not None and can_err > self.tolerance_m)):
            self.fidelity_good = False
        self.rows.append({
            'control_step': step, 'sim_time_s': stamp,
            'recorded_sim_time_s': float(self.ep.times[step]),
            'time_error_s': time_error, 'eef_position_error_m': err,
            'eef_quaternion_angle_rad': quat_angle,
            'can_position_error_m': '' if can_err is None else can_err,
        })
        return self.rows[-1]

    def goto(self, target):
        target = int(target)
        if not 0 <= target <= self.ep.total:
            raise ReplayError('Step must be between 0 and %d' % self.ep.total)
        if self.mode == 'state':
            self.ep.trace.restore(self.env.sim, target)
            self.step = target
            return self._record_error(target)
        if target < self.step:
            raise ReplayError('Action re-simulation cannot seek backward; restart Replay '
                              'or use --mode state')
        while self.step < target:
            self.next()
        return self.rows[-1]

    def next(self):
        if self.step >= self.ep.total:
            return None
        target = self.step + 1
        if self.mode == 'state':
            self.ep.trace.restore(self.env.sim, target)
        else:
            reset_counts = self.ep.controller_reset_counts
            if reset_counts is not None:
                for _ in range(int(reset_counts[target - 1])):
                    self.env.robots[0].controller.reset_goal()
            if self.ep.manifest.get('schema') == 'autoarm_hdf5_episode_v3':
                controller = self.env.robots[0].controller
                original_reset, count = controller.reset_goal, [0]
                def count_reset(*args, **kwargs):
                    value = original_reset(*args, **kwargs)
                    count[0] += 1
                    return value
                controller.reset_goal = count_reset
                try:
                    self.env.step(self.ep.actions[target - 1].copy())
                finally:
                    controller.reset_goal = original_reset
                if count[0] != int(self.ep.data['controller_reset_during_action'][target - 1]):
                    raise ReplayError('Controller events during Action differ from recording')
            else:
                self.env.step(self.ep.actions[target - 1].copy())
        self.step = target
        return self._record_error(target)

    def report(self):
        n = len(self.rows)
        return {
            'replay_type': self.mode,
            'mode_explanation': ('restores saved MuJoCo states for every displayed frame; '
                                 'not a new forward physics integration' if self.mode == 'state'
                                 else 'new forward MuJoCo env.step integration using recorded actions'),
            'episode': str(self.ep.root),
            'episode_steps': self.ep.total,
            'last_step': self.step,
            'sampled_comparisons': n,
            'max_eef_position_error_m': self.max_position_error,
            'max_eef_quaternion_error_deg': math.degrees(self.max_quaternion_angle),
            'quaternion_tolerance_deg': 2.0,
            'rmse_eef_position_error_m': math.sqrt(self.position_squared_sum / n) if n else 0.0,
            'max_object_position_error_m': self.max_object_error if self.ep.can_xyz is not None else None,
            'position_tolerance_m': self.tolerance_m,
            'trajectory_within_tolerance': bool(self.fidelity_good),
            'reset_events_available': self.controller_events_available,
            'physics_state_available': self.ep.trace is not None,
            'scene_model_differences': self.model_differences,
        }


class ReplayControls:
    """Read stdin from a daemon thread; ONLY the replay loop may touch MuJoCo."""

    def __init__(self, stream=None):
        self.stream = sys.stdin if stream is None else stream
        self.commands = queue.Queue()

    def start(self):
        def reader():
            for line in self.stream:
                line = line.strip()
                if line:
                    self.commands.put(line)
        threading.Thread(target=reader, name='ReplayStdin', daemon=True).start()


def _parse_control(line):
    """Accept a bounded local keyboard/pipe protocol (no eval or sockets)."""
    parts = line.lower().split()
    if not parts:
        return None, None
    if parts[0] in ('pause', 'resume', 'next', 'prev', 'status', 'quit', 'help') and len(parts) == 1:
        return parts[0], None
    if parts[0] == 'seek' and len(parts) == 2:
        try:
            value = int(parts[1])
        except ValueError:
            raise ReplayError('seek needs integer control step')
        return 'seek', value
    if parts[0] == 'speed' and len(parts) == 2:
        try:
            value = float(parts[1])
        except ValueError:
            raise ReplayError('speed needs numeric playback rate')
        if not math.isfinite(value) or not 0.05 <= value <= 10.0:
            raise ReplayError('speed must be 0.05..10.0')
        return 'speed', value
    raise ReplayError('Unknown Replay control: %r (try help)' % line)


def replay(episode_dir, *, mode='state', gui=False, rate=1.0,
           start_paused=False, output=None, tolerance_mm=2.0,
           allow_model_mismatch=False, start_step=0, end_step=None,
           interactive=True, env_factory=None, hold_at_end=False):
    """Run physics Replay. Returns a JSON-serializable summary."""
    if not math.isfinite(rate) or not 0.05 <= rate <= 10:
        raise ValueError('Replay playback rate must be 0.05..10')
    if start_paused and not interactive:
        raise ValueError('Cannot start paused without interactive control input')
    if not math.isfinite(tolerance_mm) or not 0.001 <= tolerance_mm <= 100:
        raise ValueError('Replay tolerance must be 0.001..100 mm')
    ep = EpisodeReplayData(episode_dir)
    if end_step is None:
        end_step = ep.total
    if not 0 <= start_step <= end_step <= ep.total:
        raise ValueError('Invalid start/end step; expected 0 <= start <= end <= %d' % ep.total)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output_dir = (Path(output).expanduser().resolve() if output else None if ep.is_hdf5 else
                  ep.root.parent / ('replay_%s_%s' % (ep.root.name, stamp)))
    if output_dir is not None:
        if output_dir.exists():
            raise FileExistsError('Replay output exists; will not overwrite: %s' % output_dir)
        output_dir.mkdir(parents=True)
    sim_cfg = ep.config['simulation']
    env = None
    session = None
    report = None
    error = None
    ended_normally = False
    user_quit = False
    started = time.perf_counter()
    try:
        np.random.seed(sim_cfg['seed'])
        factory = make_env if env_factory is None else env_factory
        env = factory(render=bool(gui), image_size=sim_cfg['camera_size'],
                      hard_reset=False, controller=sim_cfg['controller'],
                      camera_width=sim_cfg['camera_width'],
                      camera_height=sim_cfg['camera_height'], robot=sim_cfg['robot'],
                      contact_profile=sim_cfg['contact_profile'],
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
        env.reset()
        configure_world(env, ep.config)
        session = ReplaySession(ep, env, mode=mode,
                                tolerance_m=tolerance_mm / 1000.0,
                                allow_model_mismatch=allow_model_mismatch)
        if ep.trace is None:
            print('[REPLAY WARN] Old Episode has no physics snapshot. '
                  'Recreating only from seed+config; exact replay cannot be guaranteed.', flush=True)
        elif mode == 'actions':
            print('[REPLAY] Action re-simulation: compares newly integrated physics to recorded states.', flush=True)
        if mode == 'actions' and not session.controller_events_available:
            print('[REPLAY WARN] Original IK reset_goal events were not recorded; '
                  'action-driven trajectory may drift significantly.', flush=True)
        if start_step:
            session.goto(start_step)
        if gui:
            env.render()
        print('[REPLAY] mode=%s episode=%s step=%d..%d gui=%s rate=%.2f' %
              (mode, ep.root, start_step, end_step, gui, rate), flush=True)
        print('[REPLAY] stdin: pause | resume | next | prev | seek N | speed RATE | status | quit', flush=True)
        controls = ReplayControls()
        if interactive:
            controls.start()
        paused = bool(start_paused)
        terminal_announced = False
        while True:
            while interactive:
                try:
                    cmd = controls.commands.get_nowait()
                except queue.Empty:
                    break
                try:
                    op, val = _parse_control(cmd)
                    if op == 'pause':
                        paused = True
                    elif op == 'resume':
                        paused = False
                    elif op == 'next':
                        paused = True
                        if session.step < end_step:
                            session.next()
                    elif op == 'prev':
                        paused = True
                        session.goto(session.step - 1)
                    elif op == 'seek':
                        paused = True
                        if val < start_step or val > end_step:
                            raise ReplayError('Seek step outside requested replay range')
                        session.goto(val)
                    elif op == 'speed':
                        rate = val
                    elif op == 'status':
                        print('[REPLAY STATUS] %s' % json.dumps(session.report()), flush=True)
                    elif op == 'help':
                        print('[REPLAY HELP] pause/resume, next/prev, seek N '
                              '(state-mode only backwards), speed 0.05..10, status, quit', flush=True)
                    elif op == 'quit':
                        user_quit = True
                    print('[REPLAY COMMAND] %s | step=%d paused=%s' %
                          (cmd, session.step, paused), flush=True)
                except (ReplayError, ValueError) as exc:
                    print('[REPLAY COMMAND ERROR] %s' % exc, flush=True)
            if gui:
                env.render()
            if user_quit:
                break
            if session.step >= end_step:
                ended_normally = True
                if not terminal_announced:
                    print('[REPLAY DONE] Reached end step %d' % session.step, flush=True)
                    terminal_announced = True
                if hold_at_end and interactive:
                    paused = True
                    time.sleep(0.05)
                    continue
                break
            terminal_announced = False
            if paused:
                time.sleep(0.05)
                continue
            next_time_interval = max(0.0, float(ep.times[session.step + 1] - ep.times[session.step]))
            session.next()
            if session.step % 100 == 0 or session.step == end_step:
                print('[REPLAY STEP] %d/%d, eef_error=%.4f mm' %
                      (session.step, end_step, session.rows[-1]['eef_position_error_m'] * 1000), flush=True)
            if gui and rate > 0:
                time.sleep(next_time_interval / rate)
        report = session.report()
    except Exception as exc:
        error = '%s: %s' % (type(exc).__name__, exc)
        print('[REPLAY ERROR] %s' % error, flush=True)
        if session is not None:
            report = session.report()
        else:
            report = {'episode': str(ep.root), 'replay_type': mode,
                      'trajectory_within_tolerance': False}
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                print('[REPLAY CLOSE WARN] %s' % exc, flush=True)
        if report is None:
            report = {'episode': str(ep.root), 'replay_type': mode,
                      'trajectory_within_tolerance': False}
        report.update({
            'schema': 'skillwm_episode_physics_replay_v1',
            'status': ('error' if error else 'complete' if ended_normally else
                       'stopped' if user_quit else 'incomplete'),
            'error': error,
            'start_step': start_step, 'end_step_requested': end_step,
            'wall_elapsed_s': time.perf_counter() - started,
            'output_dir': str(output_dir) if output_dir is not None else None,
        })
        if output_dir is not None:
            atomic_json(output_dir / 'replay_summary.json', report)
        if session is not None and output_dir is not None:
            with (output_dir / 'trajectory_comparison.csv').open('w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=list(session.rows[0]))
                writer.writeheader()
                writer.writerows(session.rows)
        print('[REPLAY REPORT] %s' % (output_dir / 'replay_summary.json' if output_dir is not None
                                      else json.dumps(report, ensure_ascii=False)), flush=True)
    return report
