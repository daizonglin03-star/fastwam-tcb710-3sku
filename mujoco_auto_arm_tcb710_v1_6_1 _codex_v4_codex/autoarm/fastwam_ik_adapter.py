"""Shared TCB710 IK adapter for expert regression and Fast-WAM policy."""
import numpy as np

from autoarm.fastwam_action_contract import TARGET_ACTION_SPACE, target_quat


class SafetyStop(RuntimeError):
    pass


class FastWAMIKAdapter:
    def __init__(
        self, env, *, mode,
        max_gap_m=0.32,
        max_radius_m=0.65,
        z_bounds_m=(0.70, 1.50),
        hold_gap_m=0.06,
        max_hold_steps=80,
    ):
        if mode not in ("expert", "policy"):
            raise ValueError("Invalid mode")
        self.env = env
        self.mode = mode
        self.max_gap = float(max_gap_m)
        self.max_radius = float(max_radius_m)
        self.zmin, self.zmax = z_bounds_m
        self.hold_gap = float(hold_gap_m)
        self.max_hold_steps = int(max_hold_steps)
        self.origin = np.asarray(env._eef_pose()[0], dtype=float).copy()
        self.hold_streak = 0
        self.last_gripper = -1.0

    def step(
        self, raw, *, reset_before=0, expected_during=None,
        gripper_authorized=False, grip_distance_m=0.085,
    ):
        arr = np.asarray(raw, dtype=np.float64)

        if arr.shape != (7,) or not np.isfinite(arr).all():
            raise SafetyStop("SAFETY_STOP: invalid 7D action")

        low, high = self.env.action_spec
        low, high = np.asarray(low), np.asarray(high)

        if low.shape != (7,) or high.shape != (7,):
            raise RuntimeError("Expected 7D action_spec")

        ctl = self.env.robots[0].controller
        sens = float(ctl.user_sensitivity)

        if abs(sens - 0.3) > 1e-6:
            raise RuntimeError("Unexpected IK sensitivity")

        reset_before = int(reset_before)

        if self.mode == "policy" and (
            reset_before or expected_during is not None
        ):
            raise RuntimeError("Policy cannot use expert reset events")

        if not 0 <= reset_before <= 10:
            raise RuntimeError("Invalid reset count")

        eef = np.asarray(
            self.env._eef_pose()[0], dtype=float
        ).copy()

        obj = np.asarray(
            self.env.data.xpos[self.env._can_body], dtype=float
        ).copy()

        if not np.isfinite(eef).all() or not np.isfinite(obj).all():
            raise SafetyStop("SAFETY_STOP: invalid robot state")

        if self.mode == "expert":
            if np.any(arr < low - 1e-6) or np.any(arr > high + 1e-6):
                raise SafetyStop(
                    "SAFETY_STOP: expert action outside action_spec"
                )

            action = arr.copy()

            for _ in range(reset_before):
                ctl.reset_goal()

            state = "expert_exact"
            gate = True
            self.hold_streak = 0

        else:
            action = np.clip(arr, low, high)

            gap_before = float(np.linalg.norm(
                ctl.reference_target_pos - eef
            ))

            gate = bool(
                gripper_authorized
                and np.linalg.norm(eef - obj) <= grip_distance_m
            )

            if not gate:
                action[6] = -1.0

            if gap_before > self.hold_gap:
                self.hold_streak += 1

                if self.hold_streak > self.max_hold_steps:
                    raise SafetyStop(
                        "SAFETY_STOP: IK tracking hold timeout"
                    )

                # Wait for the existing IK target without moving it.
                action[:6] = 0.0
                action[6] = (
                    self.last_gripper if gate else -1.0
                )
                state = "tracking_hold"

            else:
                self.hold_streak = 0
                state = "policy_command"

        ref = np.asarray(
            ctl.reference_target_pos, dtype=float
        ).copy()

        future = ref + sens * action[:3]
        future_gap = float(np.linalg.norm(future - eef))

        if (
            not np.isfinite(future).all()
            or future_gap > self.max_gap
            or np.linalg.norm(future - self.origin) > self.max_radius
            or not self.zmin <= future[2] <= self.zmax
            or not self.zmin - 0.05 <= eef[2] <= self.zmax + 0.05
        ):
            raise SafetyStop(
                "SAFETY_STOP: IK workspace/reference limit "
                f"gap={future_gap:.4f}, target={future.tolist()}"
            )

        # Count controller resets generated inside env.step().
        original_reset = ctl.reset_goal
        during = [0]

        def observed_reset(*args, **kwargs):
            value = original_reset(*args, **kwargs)
            during[0] += 1
            return value

        ctl.reset_goal = observed_reset

        try:
            _, _, _, info = self.env.step(action.copy())
        finally:
            ctl.reset_goal = original_reset

        if (
            expected_during is not None
            and during[0] != int(expected_during)
        ):
            raise RuntimeError(
                "Controller reset events differ from HDF5"
            )

        self.last_gripper = float(action[6])

        report = {
            "state": state,
            "raw7": arr.tolist(),
            "action7": action.tolist(),
            "arm_action_unchanged": bool(
                np.array_equal(action[:6], arr[:6])
            ),
            "gripper_gate_enabled": gate,
            "reset_before": reset_before,
            "reset_during": during[0],
            "ik_gap_before_m": float(np.linalg.norm(ref - eef)),
            "ik_gap_command_m": future_gap,
            "ik_gap_after_m": float(np.linalg.norm(
                np.asarray(ctl.reference_target_pos)
                - np.asarray(self.env._eef_pose()[0])
            )),
            "ik_reference_xyz": np.asarray(
                ctl.reference_target_pos
            ).tolist(),
            "collision": bool(
                info.get("collision_guard", {}).get("blocked", False)
            ),
        }

        return info, report


class FastWAMTargetAdapter:
    """Execute self-contained 7D targets without hidden reference accumulation.

    Workspace checks reject a command before changing the controller. The servo,
    collision guard and workspace limits remain active; tracking lag does not
    consume a model command as a zero action. A stationary unreachable target
    still triggers a stall timeout.
    """
    action_space = TARGET_ACTION_SPACE

    def __init__(self, env, *, max_gap_m=0.32, max_radius_m=0.65,
                 z_bounds_m=(0.70, 1.50), stall_gap_m=0.06, max_stall_steps=80):
        self.env = env
        self.origin = np.asarray(env._eef_pose()[0], dtype=float).copy()
        self.max_gap = float(max_gap_m)
        self.max_radius = float(max_radius_m)
        self.zmin, self.zmax = z_bounds_m
        self.stall_gap = float(stall_gap_m)
        self.max_stall_steps = int(max_stall_steps)
        self.stall_steps = 0
        self.previous_target = None
        self.previous_gap = None
        self.last_gripper = -1.0

    def step(self, raw, *, gripper_authorized=True, grip_distance_m=0.085):
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape != (7,) or not np.isfinite(arr).all():
            raise SafetyStop("SAFETY_STOP: invalid 7D target action")
        eef = np.asarray(self.env._eef_pose()[0], dtype=float)
        gap = float(np.linalg.norm(arr[:3] - eef))
        if (not np.isfinite(eef).all() or gap > self.max_gap
                or np.linalg.norm(arr[:3] - self.origin) > self.max_radius
                or not self.zmin <= arr[2] <= self.zmax
                or not self.zmin-0.05 <= eef[2] <= self.zmax+0.05
                or np.linalg.norm(arr[3:6]) > np.pi + 1e-6
                or not -1.000001 <= arr[6] <= 1.000001):
            raise SafetyStop(f"SAFETY_STOP: IK workspace/target limit gap={gap:.4f}")

        # Gate only NEW closure: carrying an object away from its original
        # location must never open the fingers merely because proximity changed.
        closing = arr[6] > self.last_gripper + 1e-6
        obj = np.asarray(self.env.data.xpos[self.env._can_body], dtype=float)
        if not np.isfinite(obj).all():
            raise SafetyStop("SAFETY_STOP: invalid object state")
        near = np.linalg.norm(eef - obj) <= grip_distance_m
        closure_blocked = bool(closing and (not gripper_authorized or not near))
        executed_gripper = self.last_gripper if closure_blocked else float(arr[6])

        stationary = (self.previous_target is not None
                      and np.linalg.norm(arr[:3]-self.previous_target) < 1e-4)
        stalled = (stationary and gap > self.stall_gap
                   and gap >= self.previous_gap - 1e-4)
        self.stall_steps = self.stall_steps + 1 if stalled else 0
        if self.stall_steps > self.max_stall_steps:
            raise SafetyStop("SAFETY_STOP: IK target stall timeout")

        ctl = self.env.robots[0].controller
        # Set the COMPLETE reference, including orientation, on every step.
        # env.step(zeros) then uses exactly the same native IK and physics path.
        ctl.reference_target_pos = arr[:3].copy()
        ctl.reference_target_quat = target_quat(arr[3:6])
        servo_action = np.r_[np.zeros(6), executed_gripper]
        _, _, _, info = self.env.step(servo_action)
        self.previous_target = arr[:3].copy()
        self.previous_gap = gap
        self.last_gripper = executed_gripper
        executed = arr.copy()
        executed[6] = executed_gripper
        return info, {
            "state": "policy_target", "action_space": self.action_space,
            "raw7": arr.tolist(), "action7": executed.tolist(),
            "servo_action7": servo_action.tolist(), "arm_action_unchanged": True,
            "gripper_gate_enabled": bool(near and gripper_authorized),
            "gripper_closure_blocked": closure_blocked,
            "reset_before": 0, "expert_reset_events_used": False,
            "tracking_hold_steps": 0, "stall_steps": self.stall_steps,
            "ik_gap_before_m": gap, "ik_gap_command_m": gap,
            "ik_gap_after_m": float(np.linalg.norm(
                ctl.reference_target_pos - np.asarray(self.env._eef_pose()[0]))),
            "ik_reference_xyz": np.asarray(ctl.reference_target_pos).tolist(),
            "collision": bool(info.get("collision_guard", {}).get("blocked", False)),
            "collision_contacts": info.get("collision_guard", {}).get("contacts", []),
        }
