"""Self-contained runtime executor: original atomic Skill logic + live IO."""
from __future__ import annotations

import time
import numpy as np
from .skills import AtomicSkillExecutor
from .collision import CollisionBlocked
from .sim_env import get_can_pos, get_rgb, get_eef_pose, get_can_object, get_can_half_size, get_bin_target


class EpisodeLimit(RuntimeError):
    pass


class CommandCancelled(RuntimeError):
    """Operator halted the current simulated motion; not a physical failure."""
    pass


def _refresh_observation(env):
    if not hasattr(env, "_get_observations"):
        raise RuntimeError("This robosuite release does not expose _get_observations")
    try:
        return env._get_observations(force_update=True)
    except TypeError:
        return env._get_observations()


def _object_joint(env):
    can = get_can_object(env)
    joints = getattr(can, "joints", [])
    if len(joints) != 1:
        raise RuntimeError("Expected one free joint for Can, found %s" % joints)
    return joints[0]


def place_can_xy(env, xy):
    """Set the MuJoCo free joint of Can before episode recording starts."""
    xy = np.asarray(xy, dtype=np.float64).reshape(2)
    joint = _object_joint(env)
    sim = env.sim
    if hasattr(sim.data, "get_joint_qpos") and hasattr(sim.data, "set_joint_qpos"):
        qpos = np.asarray(sim.data.get_joint_qpos(joint), dtype=np.float64).copy()
        if len(qpos) != 7:
            raise RuntimeError("Can joint %s is not free (expected 7 qpos)" % joint)
        qpos[:2] = xy
        sim.data.set_joint_qpos(joint, qpos)
    elif hasattr(sim.model, "joint_name2id"):
        jid = sim.model.joint_name2id(joint)
        start = int(sim.model.jnt_qposadr[jid])
        sim.data.qpos[start:start+2] = xy
    else:
        raise RuntimeError("Unsupported MuJoCo joint accessor; cannot place Can")
    sim.forward()


def _half_object(env):
    return get_can_half_size(env)[:2].astype(float)


def configure_world(env, cfg):
    task = cfg["task"]
    info = {"task_type": task["type"]}
    asset_name = getattr(get_can_object(env), 'asset_name', None)
    if asset_name:
        info['primary_object'] = asset_name
    source = task["source_xy_world"]
    if task["type"] == "pick_place_can":
        base_target = get_bin_target(env)
        target_xy = (np.asarray(task["target_xy_world"], dtype=np.float64)
                     if task["target_xy_world"] is not None else
                     base_target[:2] + np.asarray(task["target_offset_xy"], dtype=np.float64))
        # These are the actual quarter-bin limits used by can_above_bin.
        bsize = np.asarray(env.bin_size, dtype=np.float64)
        half = _half_object(env)
        max_d = bsize[:2] / 4.0 - half - 0.005
        if any(max_d <= 0) or np.any(np.abs(target_xy - base_target[:2]) > max_d):
            raise ValueError("Target XY is outside the supported PickPlaceCan target quarter: "
                             "requested=%s center=%s allowed_offset=%s" % (
                                 target_xy, base_target[:2], max_d))
        env.autoarm_target_xy = target_xy.tolist()
        info["target_xy_world"] = target_xy.tolist()
    else:
        env.autoarm_target_xy = None
    if source is not None:
        center = np.asarray(env.bin1_pos, dtype=np.float64)[:2]
        bsize = np.asarray(env.bin_size, dtype=np.float64)[:2]
        half = _half_object(env)
        source = np.asarray(source, dtype=np.float64)
        if np.any(np.abs(source - center) > bsize / 2.0 - half - 0.005):
            raise ValueError("source_xy_world outside source bin: %s (center=%s)" % (source, center))
        place_can_xy(env, source)
        info["source_xy_requested"] = source.tolist()
    else:
        info["source_xy_requested"] = None
    info["source_xyz_actual"] = get_can_pos(env).astype(float).tolist()
    return info


class AutoExecutor(AtomicSkillExecutor):
    def __init__(self, env, *, recorder=None, max_control_steps=3500, max_wall_seconds=300.0,
                 playback_rate=1.0, **kwargs):
        super().__init__(env, **kwargs)
        self.recorder = recorder
        self.max_control_steps = int(max_control_steps)
        self.max_wall_seconds = float(max_wall_seconds)
        self.playback_rate = float(playback_rate)
        self.steps = 0
        self.cancel_event = None  # interactive control only; no impact on scripted tasks
        self.wall_started = None
        self.sim_started = None

    def begin(self):
        self.steps = 0
        self.wall_started = time.perf_counter()
        self.sim_started = float(self.env.sim.data.time)
        if self.recorder is not None:
            self.recorder.start(self.obs, self.env)

    def _step(self, action):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise CommandCancelled("Operator halt: action stopped before next physics step")
        if self.steps >= self.max_control_steps:
            raise EpisodeLimit("Maximum control steps %s reached" % self.max_control_steps)
        if self.wall_started is not None and time.perf_counter() - self.wall_started >= self.max_wall_seconds:
            raise EpisodeLimit("Maximum wall time %s seconds reached" % self.max_wall_seconds)
        action_start_sim_time_s = float(self.env.sim.data.time)
        # Preserve the command before env.step can clip or mutate its input.
        recorded_action = np.asarray(action).copy()
        if self.recorder is not None and hasattr(self.recorder, 'before_action'):
            self.recorder.before_action(recorded_action, self.env)
        blocked = None
        try:
            obs = super()._step(action)
        except CollisionBlocked as exc:
            blocked = exc
            obs = self.obs
        self.steps += 1
        if self.recorder is not None:
            self.recorder.record(obs, self.env, self.steps,
                                 action=recorded_action, action_start_sim_time_s=action_start_sim_time_s)
            if blocked is not None:
                self.recorder.event('collision_blocked', control_step=self.steps,
                                    contacts=blocked.contacts)
        if blocked is not None:
            raise blocked
        if self.render and self.playback_rate > 0 and self.wall_started is not None:
            sim_elapsed = float(self.env.sim.data.time) - self.sim_started
            wait_until = self.wall_started + sim_elapsed / self.playback_rate
            delay = wait_until - time.perf_counter()
            if delay > 0:
                time.sleep(min(delay, 0.1))
        return obs

    def refresh_obs(self):
        self.obs = _refresh_observation(self.env)
        self.frames.clear()
        self.frames.append(get_rgb(self.obs))
        return self.obs

    def move_eef(self, xyz):
        reached, err, rot = self.move_to_pose(np.asarray(xyz, dtype=np.float32), None, max_steps=80)
        self.settle(4)
        return bool(reached), float(err)

    def execute(self, skill_name):
        handlers = {
            "APPROACH": self.approach,
            "GRASP": self.grasp,
            "LIFT": self.lift,
            "TRANSFER": self.transfer,
            "LOWER": self.lower,
            "RELEASE": self.release,
        }
        if skill_name not in handlers:
            raise ValueError("Unsupported skill: %s" % skill_name)
        return bool(handlers[skill_name]())
