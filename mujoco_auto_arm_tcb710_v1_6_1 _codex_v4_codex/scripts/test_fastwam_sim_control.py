import argparse
import csv
import json
from pathlib import Path

import numpy as np

from autoarm.sim_env import make_env
from autoarm.sim_env import get_can_pos
from autoarm.executor import place_can_xy

DIMS = ("dx", "dy", "dz", "dRx", "dRy", "dRz", "gripper")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--episode-slot", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--out", default="outputs/fastwam_control_test.json")
    args = parser.parse_args()

    if not 1 <= args.steps <= 10:
        raise ValueError("First test permits only 1..10 steps")

    with open(args.csv, newline="") as f:
        rows = [
            r for r in csv.DictReader(f)
            if int(r["episode_slot"]) == args.episode_slot
            and r["model"] == "tuned"
            and r["condition"] == "normal"
            and int(r["seed"]) == 2027
        ]

    rows.sort(key=lambda r: int(r["action_step"]))
    if len(rows) != 32:
        raise RuntimeError(f"Expected 32 predictions, got {len(rows)}")

    actions = np.array([
        [float(r["pred_raw_" + k]) for k in DIMS]
        for r in rows
    ], dtype=np.float64)

    if not np.isfinite(actions).all():
        raise RuntimeError("Non-finite model action")
    if np.any(np.abs(actions) > 1.0):
        raise RuntimeError("Model action exceeds environment limits")

    print("Loaded 32 actual Fast-WAM predicted actions")
    print("Source XY:", rows[0]["source_x"], rows[0]["source_y"])
    print("First predicted action:", actions[0].tolist())

    if not args.execute:
        print("DRY RUN ONLY: no action executed")
        return

    env = None
    history = []
    try:
        from autoarm.config import load
        sim_cfg = load(
            Path(__file__).resolve().parents[1]
            / "configs/tcb710_realsense_fast.json"
        )["simulation"]

        env = make_env(
            robot=sim_cfg["robot"],
            render=False,
            controller=sim_cfg["controller"],
            camera_width=sim_cfg["camera_width"],
            camera_height=sim_cfg["camera_height"],
            contact_profile=sim_cfg["contact_profile"],
            wrist_camera_profile=sim_cfg["wrist_camera_profile"],
            external_camera_profile=sim_cfg["external_camera_profile"],
            gripper_collision_profile=sim_cfg["gripper_collision_profile"],
            arm_motion_profile=sim_cfg["arm_motion_profile"],
            collision_guard=sim_cfg["collision_guard"],
            object_scene=sim_cfg["object_scene"],
            environment_profile=sim_cfg["environment_profile"],
        )

        print("PROFILE:", {k: sim_cfg[k] for k in (
            "environment_profile",
            "external_camera_profile",
            "wrist_camera_profile",
            "arm_motion_profile",
            "contact_profile",
        )})

        env.reset()
        source_xy = np.array([
            float(rows[0]["source_x"]),
            float(rows[0]["source_y"]),
        ])
        place_can_xy(env, source_xy)

        controller = env.robots[0].controller
        controller.reset_goal()

        start_pos = np.asarray(
            env._eef_pose()[0], dtype=float
        ).copy()

        for i in range(args.steps):
            raw = actions[i].copy()

            # Conservative first-pass safety limits.
            safe = np.zeros(7, dtype=float)
            safe[:3] = np.clip(raw[:3], -0.01, 0.01)
            safe[3:6] = np.clip(raw[3:6], -0.01, 0.01)

            # Keep gripper open during interface validation.
            safe[6] = -1.0

            obs, reward, done, info = env.step(safe)
            pos = np.asarray(env._eef_pose()[0], dtype=float)

            drift = float(np.linalg.norm(pos - start_pos))

            record = {
                "step": i,
                "predicted": raw.tolist(),
                "executed": safe.tolist(),
                "eef_xyz": pos.tolist(),
                "eef_drift_m": drift,
                "object_xyz": get_can_pos(env).tolist(),
            }
            history.append(record)

            print(
                f"step={i:02d} "
                f"eef={np.round(pos, 4)} "
                f"drift={drift:.4f}m"
            )

            if not np.isfinite(pos).all():
                raise RuntimeError("Non-finite EEF pose")

            if drift > 0.05:
                raise RuntimeError(
                    "Safety stop: EEF exceeded 50mm from start"
                )

    finally:
        if env is not None:
            env.close()

        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(history, indent=2)
        )
        print("Saved:", output)


if __name__ == "__main__":
    main()
