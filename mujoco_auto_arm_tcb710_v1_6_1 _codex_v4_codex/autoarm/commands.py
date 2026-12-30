"""Parameter-driven Cartesian/gripper commands for standalone Panda.

All simulator calls stay on the runner's physics thread. This layer is a
bounded command interpreter, not a collision-aware motion planner.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np

from .sim_env import get_eef_pose, can_is_grasped, can_in_bin, get_can_pos

ACTIONS = ("move_xyz", "move_delta", "path", "gripper", "hold", "skill", "check")


class CommandRejected(ValueError):
    """A dynamic user-specified target is out of the bounded workspace."""
    pass
SKILLS = ("APPROACH", "GRASP", "LIFT", "TRANSFER", "LOWER", "RELEASE")
ALLOWED = {
    "move_xyz": {"action", "xyz", "speed", "tolerance_m", "max_steps", "settle_steps", "on_failure"},
    "move_delta": {"action", "delta_xyz", "speed", "tolerance_m", "max_steps", "settle_steps", "on_failure"},
    "path": {"action", "points", "speed", "tolerance_m", "waypoint_step_m", "max_steps_per_waypoint", "on_failure"},
    "gripper": {"action", "state", "steps", "on_failure"},
    "hold": {"action", "steps", "on_failure"},
    "skill": {"action", "name", "speed", "tolerance_m", "on_failure"},
    "check": {"action", "condition", "xyz", "tolerance_m", "on_failure"},
}


def _number(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("%s must be a number" % name)
    value = float(value)
    if not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError("%s must be finite and in [%.4g, %.4g]" % (name, lo, hi))
    return value


def _integer(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError("%s must be integer in [%d, %d]" % (name, lo, hi))
    return value


def _xyz(value, name, relative=False):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("%s must be [x,y,z]" % name)
    if relative:
        # A single relative jog is deliberately bounded; repeat for longer moves.
        return [_number(v, "%s[%d]" % (name, i), -0.25, 0.25) for i, v in enumerate(value)]
    return [
        _number(value[0], name + ".x", -0.90, 0.90),
        _number(value[1], name + ".y", -0.90, 0.90),
        _number(value[2], name + ".z", 0.60, 1.60),
    ]


def validate_command(command):
    if not isinstance(command, dict):
        raise ValueError("Each command must be a JSON object")
    action = command.get("action")
    if action not in ACTIONS:
        raise ValueError("Invalid action: %r; supported=%s" % (action, ACTIONS))
    unknown = set(command) - ALLOWED[action]
    if unknown:
        raise ValueError("Unknown fields for %s: %s" % (action, sorted(unknown)))
    out = dict(command)
    out["on_failure"] = out.get("on_failure", "abort")
    if out["on_failure"] not in ("abort", "continue"):
        raise ValueError("on_failure must be abort or continue")
    if "speed" in out:
        out["speed"] = _number(out["speed"], "speed", 0.1, 1.0)
    if "tolerance_m" in out:
        out["tolerance_m"] = _number(out["tolerance_m"], "tolerance_m", 0.003, 0.10)
    if action == "move_xyz":
        out["xyz"] = _xyz(out.get("xyz"), "xyz")
    elif action == "move_delta":
        out["delta_xyz"] = _xyz(out.get("delta_xyz"), "delta_xyz", relative=True)
    elif action == "path":
        points = out.get("points")
        if not isinstance(points, list) or not 1 <= len(points) <= 32:
            raise ValueError("path.points must contain 1..32 XYZ points")
        out["points"] = [_xyz(v, "points[%d]" % i) for i, v in enumerate(points)]
        if "waypoint_step_m" in out:
            out["waypoint_step_m"] = _number(out["waypoint_step_m"], "waypoint_step_m", .005, .10)
        if "max_steps_per_waypoint" in out:
            out["max_steps_per_waypoint"] = _integer(out["max_steps_per_waypoint"], "max_steps_per_waypoint", 5, 160)
    elif action in ("gripper", "hold"):
        if action == "gripper" and out.get("state") not in ("open", "close"):
            raise ValueError("gripper.state must be open or close")
        out["steps"] = _integer(out.get("steps", 20 if action == "gripper" else 10), "steps", 1, 2000)
    elif action == "skill":
        if out.get("name") not in SKILLS:
            raise ValueError("skill.name must be a supported atomic skill")
    elif action == "check":
        if out.get("condition") not in ("can_grasped", "can_in_bin", "eef_near"):
            raise ValueError("check.condition must be can_grasped/can_in_bin/eef_near")
        if out["condition"] == "eef_near":
            out["xyz"] = _xyz(out.get("xyz"), "check.xyz")
    if action in ("move_xyz", "move_delta"):
        out["max_steps"] = _integer(out.get("max_steps", 80), "max_steps", 1, 200)
        out["settle_steps"] = _integer(out.get("settle_steps", 4), "settle_steps", 0, 20)
    return out


def validate_commands(commands, allow_empty=False):
    if not isinstance(commands, list) or len(commands) > 128 or (not allow_empty and not commands):
        raise ValueError("commands must be a list with %s..128 elements" % (0 if allow_empty else 1))
    return [validate_command(cmd) for cmd in commands]


def read_commands_file(path):
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(str(p))
    value = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        if set(value) != {"commands"}:
            raise ValueError("Command file JSON object must contain only 'commands'")
        value = value["commands"]
    return validate_commands(value)


def execute_command(executor, command):
    """Execute a validated command, return (actual_success, eef_error_or_none)."""
    command = validate_command(command)
    action = command["action"]
    before_speed = executor.speed_scale
    before_tol = executor.pos_tol
    try:
        if "speed" in command:
            executor.speed_scale = command["speed"]
        if "tolerance_m" in command:
            executor.pos_tol = command["tolerance_m"]
        if action in ("move_xyz", "move_delta"):
            goal = np.asarray(command["xyz"] if action == "move_xyz" else
                              get_eef_pose(executor.obs)[0] + np.asarray(command["delta_xyz"]),
                              dtype=np.float32)
            # Bound the computed absolute world goal too, not just relative increments.
            try:
                _xyz(goal.tolist(), "computed_target_xyz")
            except ValueError as exc:
                raise CommandRejected(str(exc)) from exc
            reached, err, _ = executor.move_to_pose(goal, max_steps=command["max_steps"],
                                                     settle_steps=command["settle_steps"])
            return bool(reached), float(err)
        if action == "path":
            for target in command["points"]:
                ok = executor.move_cartesian_path(target,
                    waypoint_step=command.get("waypoint_step_m", 0.04),
                    max_steps_per_waypoint=command.get("max_steps_per_waypoint", 60))
                if not ok:
                    return False, float(np.linalg.norm(get_eef_pose(executor.obs)[0] - np.asarray(target)))
            return True, float(np.linalg.norm(get_eef_pose(executor.obs)[0] - np.asarray(command["points"][-1])))
        if action == "gripper":
            if command["state"] == "open":
                executor.open_gripper(command["steps"])
            else:
                executor.close_gripper(command["steps"])
            # Gripper has no direct user-demanded object grasp criterion.
            return True, None
        if action == "hold":
            executor.settle(command["steps"])
            return True, None
        if action == "skill":
            return bool(executor.execute(command["name"])), None
        if action == "check":
            if command["condition"] == "can_grasped":
                return bool(can_is_grasped(executor.env)), None
            if command["condition"] == "can_in_bin":
                return bool(can_in_bin(executor.env)), None
            eef = get_eef_pose(executor.obs)[0]
            error = float(np.linalg.norm(eef - np.asarray(command["xyz"])))
            return bool(error <= command.get("tolerance_m", executor.pos_tol)), error
        raise RuntimeError("Unexpected command")
    finally:
        executor.speed_scale = before_speed
        executor.pos_tol = before_tol


def parse_live_line(line):
    """Parse a human input line into (kind, payload); no eval or shell calls."""
    text = line.strip()
    if not text or text.startswith("#"):
        return "noop", None
    parts = text.split(None, 2)
    op = parts[0].lower()
    if op in ("help", "?", "status", "quit", "exit", "halt"):
        if len(parts) != 1:
            raise ValueError("%s takes no arguments" % op)
        return ("quit" if op == "exit" else "help" if op == "?" else op), None
    if op == "speed":
        if len(parts) != 2:
            raise ValueError("Usage: speed 0.5")
        return "speed", _number(float(parts[1]), "speed", 0.1, 1.0)
    if op in ("move", "delta", "path"):
        if len(parts) < 2:
            raise ValueError("Usage: %s x,y,z [speed]" % op)
        from .config import parse_numbers, parse_waypoints
        command = ({"action": "move_xyz", "xyz": parse_numbers(parts[1], 3, "move")}
                   if op == "move" else
                   {"action": "move_delta", "delta_xyz": parse_numbers(parts[1], 3, "delta")}
                   if op == "delta" else
                   {"action": "path", "points": parse_waypoints(parts[1])})
        if len(parts) == 3:
            command["speed"] = float(parts[2])
        return "command", validate_command(command)
    if op in ("open", "close", "hold"):
        if len(parts) > 2:
            raise ValueError("Usage: %s [steps]" % op)
        steps = int(parts[1]) if len(parts) == 2 else 20 if op in ("open", "close") else 10
        command = ({"action": "hold", "steps": steps} if op == "hold" else
                   {"action": "gripper", "state": op, "steps": steps})
        return "command", validate_command(command)
    if op == "skill":
        if len(parts) != 2:
            raise ValueError("Usage: skill GRASP")
        return "command", validate_command({"action": "skill", "name": parts[1].upper()})
    if op == "check":
        if len(parts) != 2:
            raise ValueError("Usage: check can_grasped")
        return "command", validate_command({"action": "check", "condition": parts[1]})
    raise ValueError("Unknown live command: %s (type help)" % op)


HELP = """[LIVE] Commands (world-frame XYZ, meters):
  move 0.0,-0.25,1.08 [speed]     absolute EEF XYZ
  delta 0.03,0,0 [speed]         EEF relative jog, max 0.25m per axis
  path 0,-0.3,1.1;0.1,-0.2,1.1 [speed]  Cartesian path
  open [steps] / close [steps]    gripper actions
  hold [steps]                   hold for simulated control steps
  speed 0.5                      persistent IK reference speed scale (0.1..1)
  skill APPROACH                 named primitive skill
  check can_grasped              inspect a physical condition
  status                         read current EEF, object and gripper
  halt                           interrupt current motion (simulation only)
  help / quit                    show this help / finish session
  NOTE: this is bounded Cartesian IK control, not obstacle-free motion planning.
"""


def live_command_generator(executor):
    """Read commands in a daemon reader while physics/render stays on main thread."""
    incoming = queue.Queue()

    def read_input():
        while True:
            try:
                line = sys.stdin.readline()
            except (EOFError, OSError):
                line = ""
            if line == "":
                incoming.put(("quit", None))
                break
            try:
                kind, payload = parse_live_line(line)
                if kind == "halt":
                    executor.cancel_event.set()  # out-of-band, not queued behind a long motion
                incoming.put((kind, payload))
            except (ValueError, TypeError) as exc:
                incoming.put(("error", "%s: %s" % (type(exc).__name__, exc)))
    executor.cancel_event = threading.Event()
    reader = threading.Thread(target=read_input, name="PandaCommandInput", daemon=True)
    reader.start()
    print(HELP, flush=True)
    command_id = 0
    while True:
        try:
            kind, payload = incoming.get(timeout=0.04)
        except queue.Empty:
            if executor.wall_started is not None and time.perf_counter() - executor.wall_started >= executor.max_wall_seconds:
                from .executor import EpisodeLimit
                raise EpisodeLimit("Live session wall time limit")
            if executor.render:
                executor.env.render()
            continue
        if kind == "quit":
            print("[LIVE] Operator finished session", flush=True)
            return
        if kind == "noop":
            continue
        if kind == "halt":
            executor.cancel_event.clear()
            print("[LIVE] Halt acknowledged; send another command to continue", flush=True)
            continue
        if kind == "error":
            print("[LIVE INPUT ERROR] %s" % payload, flush=True)
            continue
        if kind == "help":
            print(HELP, flush=True)
            continue
        if kind == "speed":
            executor.speed_scale = payload
            print("[LIVE] Persistent IK speed scale = %.3f" % payload, flush=True)
            if executor.recorder:
                executor.recorder.event("live_speed_change", speed_scale=payload)
            continue
        if kind == "status":
            eef = get_eef_pose(executor.obs)[0]
            can = get_can_pos(executor.env)
            print("[STATE] eef_xyz=%s can_xyz=%s grasped=%s grip_cmd=%.1f control_steps=%d speed=%.3f" %
                  (eef.round(4).tolist(), can.round(4).tolist(),
                   can_is_grasped(executor.env), executor.gripper_cmd,
                   executor.steps, executor.speed_scale), flush=True)
            continue
        if kind == "command":
            command_id += 1
            payload["on_failure"] = "continue"  # interactive failures should not close GUI
            yield "LIVE_%03d_%s" % (command_id, payload["action"].upper()), payload
        else:
            print("[LIVE] Unsupported message %s" % kind, flush=True)
