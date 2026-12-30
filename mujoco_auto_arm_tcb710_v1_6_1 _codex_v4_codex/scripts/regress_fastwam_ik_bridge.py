#!/usr/bin/env python3
"""Compare native expert IK replay with online-bridge execution rules."""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoarm.replay import EpisodeReplayData, ReplaySession
from autoarm.executor import configure_world
from autoarm.sim_env import make_env, get_can_pos
from autoarm.fastwam_ik_adapter import FastWAMIKAdapter, SafetyStop


def make_recorded_env(ep, gui):
    s = ep.config["simulation"]
    keys = (
        "robot", "controller", "camera_width", "camera_height",
        "object_scene", "environment_profile", "contact_profile",
        "gripper_collision_profile", "wrist_camera_profile",
        "external_camera_profile", "arm_motion_profile", "collision_guard",
    )
    env = make_env(render=gui, **{key: s[key] for key in keys})
    try:
        env.reset()
        configure_world(env, ep.config)
    except BaseException:
        env.close()
        raise
    return env


def limit_action(raw, sensitivity, near):
    a = np.clip(np.asarray(raw, dtype=float).copy(), -1, 1)

    distance = float(np.linalg.norm(sensitivity * a[:3]))
    if distance > 0.005:
        a[:3] *= 0.005 / distance

    angle = float(0.12 * np.linalg.norm(a[3:6]))
    if angle > 0.02:
        a[3:6] *= 0.02 / angle

    if not near:
        a[6] = -1.0

    return a


def run_branch(ep, mode, n, out, gui):
    env = make_recorded_env(ep, gui)
    rows = []
    reason = None
    resets = 0

    try:
        # Strictly check the recorded simulator, controller and initial state.
        replay = ReplaySession(
            ep, env, mode="actions", tolerance_m=0.002
        )
        adapter = (
            FastWAMIKAdapter(env, mode="expert")
            if mode.startswith("faithful_") else None
        )

        ctl = env.robots[0].controller
        start = np.asarray(env._eef_pose()[0], float).copy()
        obj0 = get_can_pos(env).astype(float)

        if np.linalg.norm(start - ep.poses[0, :3]) > 0.002:
            raise RuntimeError("Initial physics state differs from expert")

        for i in range(n):
            raw = np.asarray(ep.actions[i], float)
            ctl = env.robots[0].controller
            eef0 = np.asarray(env._eef_pose()[0], float)

            if mode == "native":
                # Native action replay restores recorded IK reset events.
                replay.next()
                a = raw.copy()
                resets += int(ep.controller_reset_counts[i])

            elif mode in ("faithful_auto", "faithful_recorded"):
                # Two explicit hypotheses for reset event semantics.
                saved = int(ep.controller_reset_counts[i])
                before = saved if mode == "faithful_recorded" else 0
                try:
                    info, meta = adapter.step(raw, reset_before=before)
                except (SafetyStop, RuntimeError, ValueError) as exc:
                    reason = f"ADAPTER_ERROR step={i+1}: {exc}"
                    break
                a = np.asarray(meta["action7"], dtype=float)
                reset_seen = int(meta["reset_before"]) + int(meta["reset_during"])
                resets += reset_seen
                if reset_seen != saved:
                    reason = (
                        f"RESET_MISMATCH step={i+1} "
                        f"saved={saved} seen={reset_seen} "
                        f"before={meta['reset_before']} "
                        f"during={meta['reset_during']}"
                    )
                if info.get("collision_guard", {}).get("blocked"):
                    reason = reason or f"COLLISION_GUARD action={i}"

            else:
                if mode == "capped_with_resets":
                    for _ in range(int(ep.controller_reset_counts[i])):
                        ctl.reset_goal()
                        resets += 1

                near = (
                    np.linalg.norm(eef0 - get_can_pos(env)) <= 0.085
                )

                a = limit_action(
                    raw, float(ctl.user_sensitivity), near
                )

                future = (
                    np.asarray(ctl.reference_target_pos)
                    + float(ctl.user_sensitivity) * a[:3]
                )

                gap = float(np.linalg.norm(future - eef0))

                if (
                    gap > 0.08
                    or np.linalg.norm(future - start) > 0.40
                    or future[2] < 0.81
                ):
                    reason = (
                        f"IK_GUARD action={i}, "
                        f"gap={gap:.5f}m, z={future[2]:.4f}m"
                    )
                    break

                _, _, _, info = env.step(a)

                if info.get("collision_guard", {}).get("blocked"):
                    reason = f"COLLISION_GUARD action={i}"

            if gui:
                env.render()

            eef = np.asarray(env._eef_pose()[0], float)
            ref = np.asarray(ctl.reference_target_pos, float)

            row = {
                "step": i + 1,
                "distance_to_object_m": float(
                    np.linalg.norm(eef - get_can_pos(env))
                ),
                "eef_vs_expert_m": float(
                    np.linalg.norm(eef - ep.poses[i + 1, :3])
                ),
                "ik_tracking_gap_m": float(np.linalg.norm(ref - eef)),
                "eef_x": float(eef[0]),
                "eef_y": float(eef[1]),
                "eef_z": float(eef[2]),
                "expert_dx": float(raw[0]),
                "expert_dy": float(raw[1]),
                "expert_dz": float(raw[2]),
                "executed_dx": float(a[0]),
                "executed_dy": float(a[1]),
                "executed_dz": float(a[2]),
                "clipped": int(
                    not np.allclose(a, raw, atol=1e-7, rtol=0)
                ),
                "saved_reset_count": int(
                    ep.controller_reset_counts[i]
                ),
            }

            rows.append(row)
            if (mode.startswith("faithful_") and reason is None
                    and row["eef_vs_expert_m"] > 0.002):
                reason = (
                    f"TRAJECTORY_MISMATCH step={i+1}, "
                    f"error={row['eef_vs_expert_m']:.6f}m"
                )

            if i % 10 == 0 or reason:
                print(
                    f"[{mode}] step={i+1} "
                    f"object={row['distance_to_object_m']:.3f}m "
                    f"IKgap={row['ik_tracking_gap_m']:.3f}m "
                    f"vsExpert={row['eef_vs_expert_m']:.3f}m",
                    flush=True,
                )

            if reason:
                break

        if rows:
            with (out / f"{mode}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

        return {
            "executed_steps": len(rows),
            "stopped": reason,
            "applied_resets": resets,
            "max_eef_vs_expert_m": max(
                (r["eef_vs_expert_m"] for r in rows), default=None
            ),
            "regression_pass": bool(
                mode.startswith("faithful_")
                and reason is None
                and len(rows) == n
                and all(not r["clipped"] for r in rows)
                and max(
                    (r["eef_vs_expert_m"] for r in rows),
                    default=float("inf")
                ) <= 0.002
            ),
            "clipped_steps": sum(r["clipped"] for r in rows),
            "initial_object_xyz": obj0.tolist(),
            "initial_eef_xyz": start.tolist(),
            "initial_object_distance_m": float(
                np.linalg.norm(start - obj0)
            ),
            "min_object_distance_m": min(
                (r["distance_to_object_m"] for r in rows),
                default=None,
            ),
            "max_ik_gap_m": max(
                (r["ik_tracking_gap_m"] for r in rows),
                default=None,
            ),
            "mean_eef_vs_expert_m": (
                float(np.mean([
                    r["eef_vs_expert_m"] for r in rows
                ])) if rows else None
            ),
            "replay_check": (
                replay.report() if mode == "native" else None
            ),
        }
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episode", type=Path, required=True)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    ep = EpisodeReplayData(args.episode)

    if (
        ep.manifest.get("schema") != "autoarm_hdf5_episode_v3"
        or not ep.manifest.get("controller_reset_events_recorded")
        or ep.trace is None
        or not ep.summary["success"]
    ):
        raise RuntimeError(
            "Requires successful HDF5 v3 with physics and IK reset events"
        )

    n = min(args.steps, ep.total)
    if not 1 <= n <= 300:
        raise ValueError("Expected 1..300 steps")

    out = (
        args.out
        or Path("outputs") / (
            "ik_compare_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
    ).resolve()

    out.mkdir(parents=True, exist_ok=False)

    report = {
        "source": str(ep.root),
        "steps": n,
        "branches": {},
    }

    modes = (
        "native",
        "faithful_auto",
        "faithful_recorded",
    )

    for mode in modes:
        print("[START]", mode, flush=True)

        report["branches"][mode] = run_branch(
            ep, mode, n, out, args.gui
        )

        (out / "comparison_summary.json").write_text(
            json.dumps(report, indent=2)
        )
        if mode.startswith("faithful_"):
            status = "PASS" if report["branches"][mode]["regression_pass"] else "FAIL"
            print(f"[REGRESSION {status}] {mode}: "
                  f"{report['branches'][mode]['stopped']}", flush=True)

        if mode == "native":
            check = report["branches"][mode]["replay_check"]

            if not check["trajectory_within_tolerance"]:
                print(
                    "[STOP] Native replay differs from HDF5; "
                    "do not interpret capped branches."
                )
                break

    print("[OUTPUT]", out)

    for name, result in report["branches"].items():
        print(
            name,
            "steps=", result["executed_steps"],
            "stop=", result["stopped"],
            "closest_m=", result["min_object_distance_m"],
            "mean_EEF_error_m=", result["mean_eef_vs_expert_m"],
        )


if __name__ == "__main__":
    main()
