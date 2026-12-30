from collections import deque
import copy

import numpy as np

from .pose_utils import compose_pose, matrix_to_pose, pose_matrix, quat_local_error, relative_pose
# High-level GRASP policy only; low-level 7D Action semantics are unchanged.
TCB710_GRASP_POLICY_VERSION = 'grip_collision_guard_fast_v1.6.10'

from .sim_env import (
    can_above_bin,
    can_in_bin,
    can_is_grasped,
    can_near_bin_goal,
    get_alt_bin_object_goal_pose,
    get_bin_object_goal_pose,
    get_can_half_size,
    get_temp_object_goal_pose,
    get_can_pose,
    get_can_pos,
    get_eef_pose,
    get_rgb,
    can_near_object_goal,
)


class AtomicSkillExecutor:
    """Object-relative + IK + closed-loop atomic skill executor.

    Key design:
      1. Object-relative targets: targets are generated from the Can / bin pose,
         not hard-coded world XYZ coordinates.
      2. IK execution: robosuite IK_POSE converts relative Cartesian commands
         into robot joint motion.
      3. Closed-loop termination: each skill succeeds only when its physical
         state condition is satisfied (grasped, lifted, above bin, in bin, ...).

    The few remaining constants are generic clearances / tolerances, not
    per-scene absolute coordinates.
    """

    def __init__(
        self,
        env,
        clip_len=8,
        render=False,
        pos_tol=0.012,
        rot_tol=0.10,
        pregrasp_clearance=0.07,
        lift_clearance=0.12,
        transfer_clearance=0.08,
        retreat_clearance=0.08,
        speed_scale=1.0,
        grasp_speed_profile='proven',
    ):
        self.env = env
        self.clip_len = int(clip_len)
        self.render = bool(render)
        self.pos_tol = float(pos_tol)
        self.rot_tol = float(rot_tol)
        self.pregrasp_clearance = float(pregrasp_clearance)
        self.lift_clearance = float(lift_clearance)
        self.transfer_clearance = float(transfer_clearance)
        self.retreat_clearance = float(retreat_clearance)
        self.speed_scale = float(speed_scale)
        if grasp_speed_profile not in ('proven', 'adaptive'):
            raise ValueError("grasp_speed_profile must be proven or adaptive")
        # Proven reproduces the v1.6.7 GRASP stepping policy exactly.
        # Adaptive is explicitly opt-in and never weakens final lift acceptance.
        self.grasp_speed_profile = grasp_speed_profile
        if not 0.1 <= self.speed_scale <= 1.0:
            raise ValueError("speed_scale must be in [0.1, 1.0]")

        self.obs = None
        self.gripper_cmd = -1.0
        self.frames = deque(maxlen=max(self.clip_len, 96))

        # Captured after a successful grasp. It is the key to geometry-aware
        # placement: T_world_eef_goal = T_world_object_goal @ T_object_eef.
        self.T_object_eef = None
        self.object_quat_for_place = None
        self.nominal_eef_quat = None

    def reset(self):
        self.obs = self.env.reset()
        self.gripper_cmd = -1.0
        self.T_object_eef = None
        self.object_quat_for_place = None
        self.frames.clear()

        _, self.nominal_eef_quat = get_eef_pose(self.obs)

        rgb = get_rgb(self.obs)
        for _ in range(self.clip_len):
            self.frames.append(rgb.copy())
        if self.render:
            self.env.render()
        return self.obs

    def _action(self, dpos=None, drotvec=None, gripper=None):
        low, high = self.env.action_spec
        action = np.zeros_like(low, dtype=np.float32)

        if dpos is not None:
            action[:3] = np.clip(np.asarray(dpos, dtype=np.float32), low[:3], high[:3])
        if drotvec is not None and action.shape[0] >= 7:
            action[3:6] = np.clip(np.asarray(drotvec, dtype=np.float32), low[3:6], high[3:6])

        if gripper is None:
            gripper = self.gripper_cmd
        action[-1] = float(gripper)
        return action

    def _step(self, action):
        self.obs, reward, done, info = self.env.step(action)
        self.frames.append(get_rgb(self.obs))
        if self.render:
            self.env.render()
        collision=info.get('collision_guard', {})
        if collision.get('blocked'):
            from .collision import CollisionBlocked
            raise CollisionBlocked(collision['contacts'])
        return self.obs

    def current_clip(self):
        if not self.frames:
            raise RuntimeError("Executor has no frames. Call reset() first.")
        frames = list(self.frames)[-self.clip_len :]
        if len(frames) < self.clip_len:
            frames = [frames[0]] * (self.clip_len - len(frames)) + frames
        return np.stack(frames, axis=0).astype(np.uint8)

    def capture_snapshot(self):
        """Capture simulator + executor state for paired branching transitions.

        The restored branch starts from the exact same MuJoCo state and the
        same RGB history. This is what makes the multi-branch dataset a clean
        test of skill conditioning instead of merely comparing similar states.
        """
        sim = self.env.sim
        if hasattr(sim, "get_state"):
            sim_state = sim.get_state()
            if hasattr(sim_state, "flatten"):
                packed_state = ("flat", np.asarray(sim_state.flatten()).copy())
            else:
                packed_state = ("object", copy.deepcopy(sim_state))
        else:
            packed_state = (
                "arrays",
                {
                    "qpos": np.asarray(sim.data.qpos).copy(),
                    "qvel": np.asarray(sim.data.qvel).copy(),
                    "act": (
                        np.asarray(sim.data.act).copy()
                        if getattr(sim.data, "act", None) is not None
                        else None
                    ),
                    "time": float(getattr(sim.data, "time", 0.0)),
                },
            )

        return {
            "sim_state": packed_state,
            "gripper_cmd": float(self.gripper_cmd),
            "frames": [f.copy() for f in self.frames],
            "T_object_eef": None if self.T_object_eef is None else self.T_object_eef.copy(),
            "object_quat_for_place": (
                None if self.object_quat_for_place is None else self.object_quat_for_place.copy()
            ),
            "nominal_eef_quat": (
                None if self.nominal_eef_quat is None else self.nominal_eef_quat.copy()
            ),
        }

    def restore_snapshot(self, snapshot):
        """Restore a snapshot created by :meth:`capture_snapshot`."""
        sim = self.env.sim
        kind, state = snapshot["sim_state"]

        if kind == "flat":
            if not hasattr(sim, "set_state_from_flattened"):
                raise RuntimeError("Simulator cannot restore flattened state.")
            sim.set_state_from_flattened(np.asarray(state).copy())
        elif kind == "object":
            if not hasattr(sim, "set_state"):
                raise RuntimeError("Simulator cannot restore state object.")
            sim.set_state(copy.deepcopy(state))
        elif kind == "arrays":
            sim.data.qpos[:] = state["qpos"]
            sim.data.qvel[:] = state["qvel"]
            if state["act"] is not None and getattr(sim.data, "act", None) is not None:
                sim.data.act[:] = state["act"]
            if hasattr(sim.data, "time"):
                sim.data.time = state["time"]
        else:
            raise ValueError(f"Unknown snapshot kind: {kind}")

        sim.forward()

        # Relative IK controllers keep an internal reference target; reset it so
        # the restored physical pose becomes the new reference.
        controller = self.env.robots[0].controller
        if hasattr(controller, "reset_goal"):
            controller.reset_goal()

        if not hasattr(self.env, "_get_observations"):
            raise RuntimeError("robosuite env does not expose _get_observations().")
        try:
            self.obs = self.env._get_observations(force_update=True)
        except TypeError:
            self.obs = self.env._get_observations()

        self.gripper_cmd = float(snapshot["gripper_cmd"])
        self.T_object_eef = (
            None if snapshot["T_object_eef"] is None else snapshot["T_object_eef"].copy()
        )
        self.object_quat_for_place = (
            None
            if snapshot["object_quat_for_place"] is None
            else snapshot["object_quat_for_place"].copy()
        )
        self.nominal_eef_quat = (
            None
            if snapshot["nominal_eef_quat"] is None
            else snapshot["nominal_eef_quat"].copy()
        )
        self.frames = deque(
            [f.copy() for f in snapshot["frames"]],
            maxlen=max(self.clip_len, 96),
        )

        if self.render:
            self.env.render()
        return self.obs

    def settle(self, steps=6):
        for _ in range(int(steps)):
            self._step(self._action())

    def open_gripper(self, steps=18):
        self.gripper_cmd = -1.0
        for _ in range(int(steps)):
            self._step(self._action(gripper=self.gripper_cmd))

    def close_gripper(self, steps=28):
        self.gripper_cmd = 1.0
        for _ in range(int(steps)):
            self._step(self._action(gripper=self.gripper_cmd))

    def move_to_pose(
        self,
        target_pos,
        target_quat=None,
        max_steps=80,
        settle_steps=4,
        pos_tol_override=None,
        max_reference_step_override=None,
        step_hook=None,
        progress_probe=None,
    ):
        """Move the EEF to an absolute world pose using robosuite IK_POSE correctly.

        robosuite's legacy IK_POSE action is *relative*. Each action is clipped and
        accumulated into the controller's internal reference target with
        ``user_sensitivity``. Therefore we reset that reference once at the start
        of each atomic motion and advance it toward the absolute target in bounded
        increments. Physical EEF error is used only as the closed-loop termination
        condition.
        """
        target_pos = np.asarray(target_pos, dtype=np.float32)

        controller = self.env.robots[0].controller
        if not hasattr(controller, "reset_goal") or not hasattr(controller, "reference_target_pos"):
            raise RuntimeError(
                "This executor expects robosuite's legacy IK_POSE controller. "
                "Create the environment with controller='IK_POSE'."
            )

        # IMPORTANT: start this atomic motion from the robot's current real pose,
        # otherwise relative IK commands accumulate on an old reference.
        controller.reset_goal()
        recorder = getattr(self, 'recorder', None)
        if recorder is not None and hasattr(recorder, 'controller_reset_goal'):
            recorder.controller_reset_goal(getattr(self, 'steps', 0))

        sensitivity = float(getattr(controller, "user_sensitivity", 0.3))
        if sensitivity <= 0.0:
            sensitivity = 0.3

        low, high = self.env.action_spec
        input_limit = float(np.min(np.abs(np.asarray(high[:3], dtype=np.float32))))
        # Leave margin to avoid continuously hitting the controller clip limit.
        max_reference_step = max(1e-4, 0.8 * input_limit * sensitivity * self.speed_scale)
        # Micro-lift needs a tighter tolerance than the default 12 mm: with
        # 5 mm segments, the default would otherwise declare arrival at zero steps.
        pos_tol = self.pos_tol if pos_tol_override is None else float(pos_tol_override)
        if not np.isfinite(pos_tol) or pos_tol <= 0.0:
            raise ValueError('Motion position tolerance must be finite and positive')
        if max_reference_step_override is not None:
            cap = float(max_reference_step_override)
            if not np.isfinite(cap) or cap <= 0.0:
                raise ValueError('Reference step override must be finite and positive')
            max_reference_step = min(max_reference_step, cap)
        fast_arm = getattr(self.env, 'arm_motion_profile', 'legacy') == 'fast'
        if fast_arm and settle_steps == 4:
            settle_steps = 1

        def clip_norm(v, limit):
            v = np.asarray(v, dtype=np.float32)
            n = float(np.linalg.norm(v))
            if n <= limit or n < 1e-9:
                return v
            return v * (limit / n)

        final_pos_error = np.inf

        for _ in range(int(max_steps)):
            cur_pos, _ = get_eef_pose(self.obs)
            physical_error = target_pos - cur_pos
            final_pos_error = float(np.linalg.norm(physical_error))

            if final_pos_error <= pos_tol:
                return True, final_pos_error, 0.0

            ref_pos = np.asarray(controller.reference_target_pos, dtype=np.float32).copy()
            ref_error = target_pos - ref_pos
            delta_reference = clip_norm(ref_error, max_reference_step)

            # Controller internally applies: reference += dpos * user_sensitivity.
            dpos = delta_reference / sensitivity
            drot = np.zeros(3, dtype=np.float32)
            if fast_arm and target_quat is not None:
                # Encode orientation changes in saved Actions as well. Writing
                # reference_target_quat directly would break Action Replay.
                drot = clip_norm(quat_local_error(
                    target_quat, controller.reference_target_quat), 0.12) / 0.12

            self._step(
                self._action(
                    dpos=dpos,
                    drotvec=drot,
                )
            )
            if step_hook is not None and not bool(step_hook()):
                cur_pos, _ = get_eef_pose(self.obs)
                return False, float(np.linalg.norm(target_pos - cur_pos)), 0.0

            # Hold the newly updated reference for a few simulation steps so the
            # joint-velocity loop can physically catch up before advancing again.
            for _ in range(int(settle_steps)):
                self._step(
                    self._action(
                        dpos=np.zeros(3, dtype=np.float32),
                        drotvec=np.zeros(3, dtype=np.float32),
                    )
                )
                if step_hook is not None and not bool(step_hook()):
                    cur_pos, _ = get_eef_pose(self.obs)
                    return False, float(np.linalg.norm(target_pos - cur_pos)), 0.0

            # Fast, opt-in progress checkpoint AFTER all contact/slip vetoes.
            # This deliberately returns reached=False: reaching an intermediate
            # pose within a relaxed progress BAND is not exact IK convergence.
            # The GRASP caller must independently verify the full 25 mm trial.
            if progress_probe is not None:
                cur_pos, _ = get_eef_pose(self.obs)
                current_error = float(np.linalg.norm(target_pos - cur_pos))
                if current_error <= pos_tol:
                    return True, current_error, 0.0
                if bool(progress_probe(np.asarray(cur_pos, dtype=float), current_error)):
                    return False, current_error, 0.0

        cur_pos, _ = get_eef_pose(self.obs)
        final_pos_error = float(np.linalg.norm(target_pos - cur_pos))
        return bool(final_pos_error <= pos_tol), final_pos_error, 0.0

    def _capture_grasp_transform(self):
        obj_pos, obj_quat = get_can_pose(self.env)
        eef_pos, eef_quat = get_eef_pose(self.obs)
        T_world_obj = pose_matrix(obj_pos, obj_quat)
        T_world_eef = pose_matrix(eef_pos, eef_quat)
        self.T_object_eef = relative_pose(T_world_obj, T_world_eef)
        self.object_quat_for_place = obj_quat.copy()

    def _goal_eef_pose_for_object_goal(self, obj_goal_pos, obj_goal_quat=None):
        if self.T_object_eef is None:
            raise RuntimeError("No grasp transform captured. GRASP must succeed before placement.")
        if obj_goal_quat is None:
            if self.object_quat_for_place is None:
                _, obj_goal_quat = get_can_pose(self.env)
            else:
                obj_goal_quat = self.object_quat_for_place
        T_world_obj_goal = pose_matrix(obj_goal_pos, obj_goal_quat)
        T_world_eef_goal = compose_pose(T_world_obj_goal, self.T_object_eef)
        return matrix_to_pose(T_world_eef_goal)

    def _goal_eef_pose_for_bin(self):
        obj_goal_pos, obj_goal_quat = get_bin_object_goal_pose(
            self.env,
            object_quat=self.object_quat_for_place,
        )
        return self._goal_eef_pose_for_object_goal(obj_goal_pos, obj_goal_quat)

    # ---------------------------------------------------------------------
    # Atomic skills
    # ---------------------------------------------------------------------

    def approach(self):
        obj_pos, _ = get_can_pose(self.env)
        half = get_can_half_size(self.env)

        # Geometry-derived pre-grasp: above object top + generic clearance.
        target = obj_pos.copy()
        target[2] += float(half[2]) + self.pregrasp_clearance

        reached, pos_err, _ = self.move_to_pose(
            target,
            target_quat=None,
            max_steps=80,
        )
        self.settle(4)
        print("[APPROACH] target=", np.round(target, 4), "pos_error=", round(pos_err, 4))
        return bool(reached)

    def _4c2_move_gripper_angle(self, angle):
        # Encode intermediate angle into the recorded 7D Action. Never set
        # MuJoCo actuator ctrl directly: Action Replay must see every command.
        self.gripper_cmd = self.env.gripper_action_from_target(angle)
        self._step(self._action(gripper=self.gripper_cmd))

    def _4c2_object_safe(self, baseline_xy, *, max_tilt_deg=10.0,
                         max_shift_m=0.012):
        state = self.env.get_4c2_grasp_state()
        shift = float(np.linalg.norm(state['can_xyz_m'][:2] - baseline_xy))
        safe = (state['can_tilt_deg'] < max_tilt_deg and shift < max_shift_m)
        return safe, state, shift

    @staticmethod
    def _4c2_force_ready(state, *, total_ratio=1.5, per_pad_ratio=0.65):
        """Conservative *necessary*, not sufficient, grip force criterion.

        mu*N is only an upper bound on tangential support. We also demand
        persistent two-pad contact and an actual physical trial lift before
        declaring GRASP success. Both sides must carry a useful share.
        """
        w=float(state.get('can_weight_n',0.0))
        left=float(state.get('pad_friction_capacity_left_n',0.0))
        right=float(state.get('pad_friction_capacity_right_n',0.0))
        if not (np.isfinite(w) and np.isfinite(left) and np.isfinite(right)):
            return False
        return bool(state.get('both_pads') and w>0 and
                    left >= w*per_pad_ratio and right >= w*per_pad_ratio and
                    left+right >= w*total_ratio)

    def _4c2_close_with_contact_guard(self, baseline_xy):
        """Slew-close, then build measured grip preload without crushing can.

        MuJoCo contact NORMAL force is measured AFTER each control step.
        The last Action component always encodes the gripper target, so the
        operation is fully recorded and Action Replay does not need a hidden
        force controller state. Never fake a successful grasp using geometry.
        """
        from .gripper_4c2 import GRIPPER_CLOSED
        angular_step=0.012          # approach target angle ramp (rad/20Hz)
        max_target_lead=0.025       # target may lead actual finger hinge (rad)
        preload_initial=0.008       # first gentle squeeze after both pad contact
        preload_step=0.003         # extra target angle per 20Hz step
        preload_limit=0.065        # absolute added angle from first contact
        preload_steps=38           # up to 1.9 s, including stable hold
        stable_required=5          # force criterion must persist >=0.25 s
        contact_lost_limit=4       # max consecutive missing bilateral contact
        angle=max(0.0,float(self.env.get_4c2_grasp_state()['gripper_joint_rad']))
        first_contact=None
        for _ in range(100):
            state=self.env.get_4c2_grasp_state()
            actual=max(0.0,float(state['gripper_joint_rad']))
            angle=min(GRIPPER_CLOSED,angle+angular_step,actual+max_target_lead)
            self._4c2_move_gripper_angle(angle)
            safe,state,shift=self._4c2_object_safe(baseline_xy)
            if not safe:
                print('[GRASP GUARD] stop during approach',
                      'tilt_deg=',round(state['can_tilt_deg'],2),
                      'shift_mm=',round(shift*1000,2))
                return False
            if state['both_pads']:
                first_contact=state
                break
            if angle >= GRIPPER_CLOSED:
                break
        if first_contact is None:
            print('[GRASP GUARD] no simultaneous left/right contact')
            return False

        contact_angle=max(angle,float(first_contact['gripper_joint_rad']))
        angle=min(GRIPPER_CLOSED,contact_angle+preload_initial)
        stable=0
        lost=0
        peak_ratio=0.0
        state=first_contact
        for i in range(preload_steps):
            if i:
                actual=float(state['gripper_joint_rad'])
                angle=min(GRIPPER_CLOSED, contact_angle+preload_limit,
                          angle+preload_step, actual+max_target_lead)
            self._4c2_move_gripper_angle(angle)
            # Stricter disturbance bound while adding pinch pressure.
            safe,state,shift=self._4c2_object_safe(
                baseline_xy,max_tilt_deg=8.0,max_shift_m=0.008)
            if not safe:
                print('[GRASP FORCE] abort: can moved during preload',
                      'tilt_deg=',round(state['can_tilt_deg'],2),
                      'shift_mm=',round(shift*1000,2))
                return False
            ratio=float(state.get('friction_capacity_to_weight_upperbound',0.0))
            if np.isfinite(ratio):
                peak_ratio=max(peak_ratio,ratio)
            if state['both_pads']:
                lost=0
            else:
                lost+=1
            if lost >= contact_lost_limit:
                print('[GRASP FORCE] abort: bilateral contact lost')
                return False
            ready=self._4c2_force_ready(state)
            stable=stable+1 if ready else 0
            if i in (0,5,10,15,20,25,30,37) or stable==stable_required:
                print('[GRASP FORCE] step=',i,
                      'target/actual_rad=',round(angle,4),
                      round(float(state['gripper_joint_rad']),4),
                      'left/right_N=',round(float(state.get('pad_normal_left_n',0.0)),3),
                      round(float(state.get('pad_normal_right_n',0.0)),3),
                      'muN_weight_upper=',round(ratio,3),
                      'stable=',stable,'tilt_deg=',round(state['can_tilt_deg'],2),
                      'shift_mm=',round(shift*1000,2))
            if stable >= stable_required:
                print('[GRASP FORCE] preload pass (still requires trial lift)')
                return True
        print('[GRASP FORCE] insufficient sustained grip; no lift attempted',
              'peak_muN_weight_upper=',round(peak_ratio,3),
              'left/right_N=',round(float(state.get('pad_normal_left_n',0.0)),3),
              round(float(state.get('pad_normal_right_n',0.0)),3),
              'motor_nm=',round(float(state.get('gripper_motor_torque_nm',0.0)),3))
        return False

    @staticmethod
    def _4c2_micro_checkpoint_progress(*, segment, reached, position_error_m,
                                       eef_rise_m, can_rise_m, prior_eef_rise_m,
                                       both_pads, abort_reason):
        """Classify a micro-lift waypoint without disguising tracking error.

        A solver with strong no-slip contacts can transmit the lift perfectly
        while leaving ~2 mm of absolute IK pose error at each 5 mm waypoint.
        That is not a successful *exact* waypoint, but it can be safe to try
        the NEXT absolute target if the can has demonstrably followed it.

        This check never validates the grasp: the FINAL 25 mm trial still has
        independent absolute EEF rise, can rise, slip and safety conditions.
        """
        if reached:
            return 'exact'
        if abort_reason or not both_pads:
            return 'reject'
        vals = (position_error_m, eef_rise_m, can_rise_m, prior_eef_rise_m)
        if not all(np.isfinite(x) for x in vals):
            return 'reject'
        expected_rise = float(segment) * 0.005
        remaining = expected_rise - eef_rise_m
        progress = eef_rise_m - prior_eef_rise_m
        vertical_slip = eef_rise_m - can_rise_m
        # Intermediate progress admission is NOT the same as reaching a
        # waypoint: bounded <2.5 mm error, >=1 mm NEW upward progress,
        # >=90% object tracking, <=2.5 mm slip, continuous bilateral contact.
        if (0.0 <= remaining <= 0.0025 and
                0.0 <= position_error_m <= 0.0025 and
                progress >= 0.0010 and
                can_rise_m >= 0.90 * eef_rise_m and
                -0.00025 <= vertical_slip <= 0.0025):
            return 'partial_progress'
        return 'reject'

    @staticmethod
    def _4c2_fast_progress_safe(*, segment, pose_error_m, eef_rise_m,
                                can_rise_m, prior_eef_rise_m, both_pads,
                                abort_reason):
        """Opt-in *early exit*, not a successful intermediate waypoint.

        This stricter 2.2 mm band protects the >=22.5 mm FINAL trial-lift
        requirement even if each 5 mm checkpoint has repeatable loaded IK
        offset. The v1.6.7 check remains authoritative after the move returns.
        """
        if pose_error_m > 0.0022:
            return False
        return AtomicSkillExecutor._4c2_micro_checkpoint_progress(
            segment=segment, reached=False, position_error_m=pose_error_m,
            eef_rise_m=eef_rise_m, can_rise_m=can_rise_m,
            prior_eef_rise_m=prior_eef_rise_m, both_pads=both_pads,
            abort_reason=abort_reason) == 'partial_progress' and (
                eef_rise_m >= segment * 0.005 - 0.0022)

    def _4c2_test_lift(self, baseline_xy):
        """Five slow 5 mm increments with measured grip hold and slip veto.

        The recorded 7D Action remains the only actuation path. MuJoCo contact
        forces are used *after execution* for scripted GRASP verification, never
        as predicted SkillWM/PreCheck observations. This is an experimental
        v1.6.7 policy; hardware grip limits are NOT calibrated by this sim.
        """
        from .gripper_4c2 import GRIPPER_CLOSED

        before = self.env.get_4c2_grasp_state()
        eef_before, _ = get_eef_pose(self.obs)
        eef_before = np.asarray(eef_before, dtype=np.float64).copy()
        can_before = np.asarray(before['can_xyz_m'], dtype=np.float64).copy()
        current_angle = float(before.get('gripper_target_angle_rad',
                                         before.get('gripper_joint_rad', 0.0)))
        if not np.isfinite(current_angle):
            print('[GRASP LIFT HOLD] invalid gripper target before lift')
            return False
        starting_angle = current_angle
        # No geometry, friction, or actuator-force changes. Only a *small*
        # bounded corrective target is permitted while monitoring physical
        # motion. Preload safety restrictions still apply.
        max_hold_angle = min(float(GRIPPER_CLOSED), starting_angle + 0.018)
        lost_contacts = 0
        max_slip = 0.0
        unsafe_reason = None
        peak_angle = current_angle

        def observe_and_hold():
            nonlocal current_angle, lost_contacts, max_slip, unsafe_reason, peak_angle
            state = self.env.get_4c2_grasp_state()
            eef_now, _ = get_eef_pose(self.obs)
            eef_rise = float(eef_now[2] - eef_before[2])
            can_rise = float(state['can_xyz_m'][2] - can_before[2])
            slip = float(eef_rise - can_rise)
            max_slip = max(max_slip, slip)
            safe, _, shift = self._4c2_object_safe(
                baseline_xy, max_tilt_deg=8.0, max_shift_m=0.008)
            if not safe:
                unsafe_reason = 'tilt_or_xy_shift'
                return False
            if state['both_pads']:
                lost_contacts = 0
            else:
                lost_contacts += 1
            if lost_contacts >= 2:
                unsafe_reason = 'bilateral_contact_lost'
                return False
            # Early abort avoids lifting through multiple centimetres of
            # relative slip while still reporting a nominal robot pose.
            if slip > 0.0045:
                unsafe_reason = 'vertical_slip_over_4.5mm'
                return False
            ratio = float(state.get('friction_capacity_to_weight_upperbound', float('nan')))
            force_low = np.isfinite(ratio) and ratio < 1.65
            if slip > 0.00065 or force_low:
                actual = float(state.get('gripper_joint_rad', current_angle))
                if np.isfinite(actual):
                    new_angle = min(max_hold_angle, current_angle + 0.002,
                                    actual + 0.025)
                    if new_angle > current_angle + 1e-8:
                        # Only the recorded Action[6] changes. No hidden
                        # direct writes to MuJoCo ctrl or sensor internals.
                        current_angle = new_angle
                        peak_angle = max(peak_angle, current_angle)
                        self.gripper_cmd = self.env.gripper_action_from_target(current_angle)
            return True

        reached_all = True
        previous_eef_rise = 0.0
        adaptive = self.grasp_speed_profile == 'adaptive'
        continuous = getattr(self.env, 'arm_motion_profile', 'legacy') == 'fast'
        for segment in ((5,) if continuous else range(1, 6)):
            target = np.asarray(eef_before, dtype=np.float32).copy()
            target[2] += float(segment) * 0.005
            phase_start_steps = getattr(self, 'steps', None)
            progress_cycles = 0
            qualifying_cycles = 0
            def early_checkpoint(cur_pos, pose_error):
                nonlocal progress_cycles, qualifying_cycles
                progress_cycles += 1
                # A few control cycles are always required; do not instantly
                # accept a transient contact or a reference-only IK movement.
                if progress_cycles < 4:
                    return False
                state_now = self.env.get_4c2_grasp_state()
                eef_rise_now = float(cur_pos[2] - eef_before[2])
                can_rise_now = float(state_now['can_xyz_m'][2] - can_before[2])
                safe = self._4c2_fast_progress_safe(
                    segment=segment, pose_error_m=pose_error,
                    eef_rise_m=eef_rise_now, can_rise_m=can_rise_now,
                    prior_eef_rise_m=previous_eef_rise,
                    both_pads=bool(state_now['both_pads']),
                    abort_reason=unsafe_reason)
                qualifying_cycles = qualifying_cycles + 1 if safe else 0
                return qualifying_cycles >= 2
            move_kwargs = dict(max_steps=22,
                               settle_steps=1 if adaptive else 2,
                               pos_tol_override=0.0015,
                               max_reference_step_override=0.0025,
                               step_hook=observe_and_hold)
            if continuous:
                move_kwargs.update(max_steps=40, settle_steps=0,
                                   max_reference_step_override=0.004)
            if adaptive:
                move_kwargs['progress_probe'] = early_checkpoint
            reached, err, _ = self.move_to_pose(target, None, **move_kwargs)
            if adaptive and phase_start_steps is not None:
                print('[GRASP SPEED] segment=%d/5 motion_steps=%d progress_cycles=%d' % (
                    segment, self.steps-phase_start_steps, progress_cycles),
                    flush=True)
            state = self.env.get_4c2_grasp_state()
            eef_now, _ = get_eef_pose(self.obs)
            rise = float(eef_now[2] - eef_before[2])
            object_rise = float(state['can_xyz_m'][2] - can_before[2])
            checkpoint = self._4c2_micro_checkpoint_progress(
                segment=segment, reached=reached, position_error_m=err,
                eef_rise_m=rise, can_rise_m=object_rise,
                prior_eef_rise_m=previous_eef_rise,
                both_pads=bool(state['both_pads']), abort_reason=unsafe_reason)
            print('[GRASP LIFT HOLD] segment=%d/5' % segment,
                  'eef_dz_mm=',round(rise*1000,2),
                  'can_dz_mm=',round(object_rise*1000,2),
                  'slip_mm=',round((rise-object_rise)*1000,2),
                  'left/right_N=',round(float(state.get('pad_normal_left_n',0.0)),3),
                  round(float(state.get('pad_normal_right_n',0.0)),3),
                  'target_rad=',round(current_angle,4),
                  'both_pads=',state['both_pads'],
                  'reached=',reached,
                  'pose_error_mm=',round(float(err)*1000,2),
                  'checkpoint=',checkpoint)
            if checkpoint == 'partial_progress':
                print('[GRASP MICRO] target=%dmm' % (segment * 5),
                      'achieved_mm=',round(rise*1000,2),
                      'can_follows_mm=',round(object_rise*1000,2),
                      'continuing with NEXT absolute target; NOT yet a verified grasp')
            if checkpoint == 'reject':
                unsafe_reason = unsafe_reason or ('micro_lift_stall_error_%.4fm' % err)
                reached_all = False
                break
            previous_eef_rise = rise
            # Pause briefly at each checkpoint; catch delayed sliding before
            # advancing. These are ordinary held Action samples in Episode.
            for _ in range(2):
                self._step(self._action())
                if not observe_and_hold():
                    reached_all = False
                    break
            if not reached_all:
                break

        # Full physical verification after the final commanded displacement.
        if reached_all:
            for _ in range(5):
                self._step(self._action())
                if not observe_and_hold():
                    reached_all = False
                    break
        after = self.env.get_4c2_grasp_state()
        eef_after, _ = get_eef_pose(self.obs)
        eef_dz = float(eef_after[2] - eef_before[2])
        can_dz = float(after['can_xyz_m'][2] - can_before[2])
        final_slip = max(0.0, eef_dz-can_dz)
        safe, _, shift = self._4c2_object_safe(baseline_xy,
                                               max_tilt_deg=8.0,max_shift_m=0.008)
        # No intermediate progress criterion can fake a 25 mm trial result.
        # Require >=90% of commanded 25 mm travel (22.5 mm),
        # >=90% physical object following, <=2.5 mm absolute slip.
        tracked = (eef_dz >= 0.0225 and
                   can_dz >= 0.90*eef_dz and
                   final_slip <= 0.0025 and
                   max_slip <= 0.0045)
        success = bool(reached_all and safe and tracked and after['both_pads'])
        print('[GRASP TEST LIFT] eef_dz_mm=',round(eef_dz*1000,2),
              'can_dz_mm=',round(can_dz*1000,2),
              'slip_mm=',round(final_slip*1000,2),
              'max_slip_mm=',round(max_slip*1000,2),
              'tilt_deg=',round(after['can_tilt_deg'],2),
              'shift_mm=',round(shift*1000,2),
              'preload/peak_rad=',round(starting_angle,4),round(peak_angle,4),
              'both_pads=',after['both_pads'],
              'abort=',unsafe_reason, 'success=',success)
        return success

    def _grasp_4c2_guarded(self, inject_failure=False):
        """One cautious attempt; never retry blindly after the can falls."""
        obj_pos,_=get_can_pose(self.env)
        half=get_can_half_size(self.env)
        radius=float(max(half[0],half[1]))
        baseline=np.asarray(obj_pos[:2],dtype=np.float64).copy()
        initial=self.env.get_4c2_grasp_state()
        if initial['can_tilt_deg'] >= 10:
            print('[GRASP GUARD] rejected: can already tilted')
            return False
        grasp_pos=obj_pos.copy()
        if getattr(self.env, 'gripper_collision_profile', 'legacy_pads') == 'cad_hulls':
            from .gripper_4c2 import grasp_height_offset
            grasp_pos[2] += grasp_height_offset(half[2])
        if inject_failure:
            grasp_pos[0] += max(0.06,2.5*radius)
        pre=grasp_pos.copy()
        pre[2] += max(0.04,float(0.75*half[2]))
        started_steps = getattr(self, 'steps', None)
        if started_steps is not None:
            print('[GRASP SPEED] mode=',self.grasp_speed_profile, flush=True)
        if getattr(self.env, 'arm_motion_profile', 'legacy') == 'fast':
            if not self._4c2_open_until_ready():
                return False
        else:
            self.open_gripper(12)
        after_open = getattr(self, 'steps', None)
        pre_ok,pre_err,_=self.move_to_pose(pre,None,max_steps=80)
        after_pre = getattr(self, 'steps', None)
        if not pre_ok:
            print('[GRASP GUARD] pregrasp not reached',round(pre_err,4))
            return False
        reached,pos_err,_=self.move_to_pose(grasp_pos,None,max_steps=80)
        after_descent = getattr(self, 'steps', None)
        safe,state,shift=self._4c2_object_safe(baseline)
        if not reached or not safe:
            print('[GRASP GUARD] abort after approach: reached=',reached,
                  'tilt_deg=',round(state['can_tilt_deg'],2),
                  'shift_mm=',round(shift*1000,2),'pose_error=',round(pos_err,4))
            return False
        preload_ok = self._4c2_close_with_contact_guard(baseline)
        after_preload = getattr(self, 'steps', None)
        trial_ok = self._4c2_test_lift(baseline) if preload_ok else False
        after_trial = getattr(self, 'steps', None)
        if all(v is not None for v in (started_steps, after_open, after_pre,
                                        after_descent, after_preload, after_trial)):
            print('[GRASP PERF] open=%d pregrasp=%d descend=%d preload=%d trial=%d total=%d' % (
                after_open-started_steps, after_pre-after_open,
                after_descent-after_pre, after_preload-after_descent,
                after_trial-after_preload, after_trial-started_steps), flush=True)
        if not preload_ok or not trial_ok:
            return False
        self._capture_grasp_transform()
        print('[GRASP] 4C2 guarded=True, pos_error=',round(pos_err,4))
        return True

    def grasp(self, inject_failure=False):
        """Closed-loop side grasp with geometry-scaled vertical search.

        Instead of tuning one world-space grasp Z, try a small set of heights
        relative to the object bounding box and stop as soon as contact-based
        grasp verification succeeds.
        """
        if hasattr(self.env, 'get_4c2_grasp_state'):
            return self._grasp_4c2_guarded(inject_failure=inject_failure)

        obj_pos, _ = get_can_pose(self.env)
        half = get_can_half_size(self.env)
        radius = float(max(half[0], half[1]))

        # Search heights expressed as fractions of object half-height.
        z_fractions = [0.25, 0.0, -0.20]
        lateral_miss = max(0.06, 2.5 * radius) if inject_failure else 0.0

        for attempt, frac in enumerate(z_fractions):
            obj_pos, _ = get_can_pose(self.env)
            grasp_pos = obj_pos.copy()
            grasp_pos[0] += lateral_miss
            grasp_pos[2] += float(frac * half[2])

            pre = grasp_pos.copy()
            pre[2] += max(0.04, float(0.75 * half[2]))

            self.open_gripper(10)
            self.move_to_pose(pre, None, max_steps=80)
            reached, pos_err, _ = self.move_to_pose(grasp_pos, None, max_steps=80)
            if not reached:
                continue

            self.close_gripper(30)
            self.settle(6)
            grasped = can_is_grasped(self.env)

            print(
                f"[GRASP] attempt={attempt}",
                "target=", np.round(grasp_pos, 4),
                "eef=", np.round(self.obs["robot0_eef_pos"], 4),
                "pos_error=", round(pos_err, 4),
                "grasped=", grasped,
            )

            if grasped:
                self._capture_grasp_transform()
                return True

            self.open_gripper(12)
            self.move_to_pose(pre, None, max_steps=60)

        return False

    def lift(self):
        if not can_is_grasped(self.env):
            return False

        obj_before = get_can_pos(self.env)
        half = get_can_half_size(self.env)
        eef_pos, eef_quat = get_eef_pose(self.obs)

        # Scale lift distance with object size, with a general safety minimum.
        dz = max(self.lift_clearance, float(2.0 * half[2]))
        target = eef_pos.copy()
        target[2] += dz

        reached, pos_err, _ = self.move_to_pose(target, None, max_steps=80)
        self.settle(5)

        obj_after = get_can_pos(self.env)
        lifted = (obj_after[2] - obj_before[2]) > 0.08
        grasped = can_is_grasped(self.env)

        print(
            "[LIFT]",
            "start_z=", round(float(obj_before[2]), 4),
            "end_z=", round(float(obj_after[2]), 4),
            "object_dz=", round(float(obj_after[2] - obj_before[2]), 4),
            "eef_z=", round(float(self.obs["robot0_eef_pos"][2]), 4),
            "grasped=", can_is_grasped(self.env),
            "reached=", reached,
            "pos_error=", round(float(pos_err), 4),
        )

        return bool(lifted and grasped)
    
    def move_cartesian_path(
        self,
        target_pos,
        waypoint_step=0.04,
        max_steps_per_waypoint=60,
    ):
        """
        将长距离 Cartesian 运动自动切成短 waypoint。
        waypoint_step=0.04 表示每段约 4 cm。
        """
        start_pos, _ = get_eef_pose(self.obs)
        _, path_quat = get_eef_pose(self.obs)

        start_pos = np.asarray(start_pos, dtype=np.float32)
        target_pos = np.asarray(target_pos, dtype=np.float32)

        distance = float(
            np.linalg.norm(target_pos - start_pos)
        )

        num_waypoints = max(
            1,
            int(np.ceil(distance / waypoint_step))
        )

        for i in range(1, num_waypoints + 1):

            alpha = i / num_waypoints

            waypoint = (
                start_pos
                + alpha * (target_pos - start_pos)
            )

            reached, pos_err, _ = self.move_to_pose(
                waypoint,
                target_quat=(path_quat if getattr(self.env, 'arm_motion_profile', 'legacy') == 'fast' else None),
                max_steps=max_steps_per_waypoint,
            )

            if not reached:
                print(
                    "[PATH]",
                    f"waypoint {i}/{num_waypoints} failed",
                    "target=", np.round(waypoint, 4),
                    "eef=", np.round(
                        self.obs["robot0_eef_pos"], 4
                    ),
                    "error=", round(pos_err, 4),
                )
                return False

        return True
        
    def transfer_to_object_goal(self, obj_goal_pos, obj_goal_quat=None, label="TRANSFER"):
        """Horizontal transfer while preserving the captured object<->EEF grasp relation."""
        if not can_is_grasped(self.env) or self.T_object_eef is None:
            return False

        final_eef_pos, _ = self._goal_eef_pose_for_object_goal(
            np.asarray(obj_goal_pos, dtype=np.float32),
            obj_goal_quat,
        )
        current_pos, _ = get_eef_pose(self.obs)

        # Keep current safe Z and move only in XY.
        target = np.asarray(current_pos, dtype=np.float32).copy()
        target[0] = final_eef_pos[0]
        target[1] = final_eef_pos[1]

        path_ok = self.move_cartesian_path(
            target,
            waypoint_step=0.04,
        )
        self.settle(5)

        grasped = can_is_grasped(self.env)
        obj = get_can_pos(self.env)
        goal = np.asarray(obj_goal_pos, dtype=np.float32)
        xy_ok = float(np.linalg.norm(obj[:2] - goal[:2])) < 0.05

        print(
            f"[{label}]",
            "target=", np.round(target, 4),
            "eef=", np.round(self.obs["robot0_eef_pos"], 4),
            "path_ok=", path_ok,
            "xy_ok=", xy_ok,
            "grasped=", grasped,
        )
        return bool(path_ok and xy_ok and grasped)

    def transfer(self):
        obj_goal_pos, obj_goal_quat = get_bin_object_goal_pose(
            self.env,
            object_quat=self.object_quat_for_place,
        )
        ok = self.transfer_to_object_goal(
            obj_goal_pos,
            obj_goal_quat,
            label="TRANSFER",
        )
        return bool(ok and can_above_bin(self.env))

    def reposition_for_occupied_bin(self):
        """Alternative TRANSFER branch when the nominal bin location is occupied."""
        obj_goal_pos, obj_goal_quat = get_alt_bin_object_goal_pose(
            self.env,
            object_quat=self.object_quat_for_place,
        )
        return self.transfer_to_object_goal(
            obj_goal_pos,
            obj_goal_quat,
            label="TRANSFER_ALT_BIN",
        )

    def lower_to_object_goal(self, obj_goal_pos, obj_goal_quat=None, label="LOWER"):
        if not can_is_grasped(self.env) or self.T_object_eef is None:
            return False

        final_eef_pos, _ = self._goal_eef_pose_for_object_goal(
            np.asarray(obj_goal_pos, dtype=np.float32),
            obj_goal_quat,
        )
        reached, pos_err, rot_err = self.move_to_pose(
            final_eef_pos,
            None,
            max_steps=80,
        )
        self.settle(5)

        near_goal = can_near_object_goal(
            self.env,
            obj_goal_pos,
            xy_tol=0.05,
            z_tol=0.045,
        )
        grasped = can_is_grasped(self.env)
        print(
            f"[{label}]",
            "target=", np.round(final_eef_pos, 4),
            "eef=", np.round(self.obs["robot0_eef_pos"], 4),
            "pos_error=", round(pos_err, 4),
            "rot_error=", round(rot_err, 4),
            "near_goal=", near_goal,
            "grasped=", grasped,
        )
        return bool(grasped and near_goal and (reached or pos_err < 0.03))

    def lower(self):
        obj_goal_pos, obj_goal_quat = get_bin_object_goal_pose(
            self.env,
            object_quat=self.object_quat_for_place,
        )
        return self.lower_to_object_goal(
            obj_goal_pos,
            obj_goal_quat,
            label="LOWER",
        )

    def lower_to_temp(self):
        """Recovery LOWER branch: place the lifted item back in the local/source area."""
        obj_goal_pos, obj_goal_quat = get_temp_object_goal_pose(
            self.env,
            current_xy=get_can_pos(self.env)[:2],
            object_quat=self.object_quat_for_place,
        )
        return self.lower_to_object_goal(
            obj_goal_pos,
            obj_goal_quat,
            label="LOWER_TEMP",
        )

    def lower_to_alt_bin(self):
        """Lower to the alternate in-bin spot selected by occupied-bin recovery."""
        obj_goal_pos, obj_goal_quat = get_alt_bin_object_goal_pose(
            self.env,
            object_quat=self.object_quat_for_place,
        )
        return self.lower_to_object_goal(
            obj_goal_pos,
            obj_goal_quat,
            label="LOWER_ALT_BIN",
        )

    def _retreat_after_release(self):
        eef_pos, _ = get_eef_pose(self.obs)
        retreat = eef_pos.copy()
        retreat[2] += self.retreat_clearance
        self.move_to_pose(retreat, None, max_steps=60)
        self.settle(4)

    def release_for_regrasp(self):
        """Recovery RELEASE branch used when grasp quality is judged unstable."""
        self.open_gripper(24)
        self.settle(12)
        released = not can_is_grasped(self.env)
        print(
            "[RELEASE_REGRASP]",
            "can=", np.round(get_can_pos(self.env), 4),
            "released=", released,
        )
        self._retreat_after_release()
        return bool(released)

    def release_temp(self):
        """Release after LOWER_TEMP; success only requires the object to be let go."""
        self.open_gripper(24)
        self.settle(20)
        released = not can_is_grasped(self.env)
        print(
            "[RELEASE_TEMP]",
            "can=", np.round(get_can_pos(self.env), 4),
            "released=", released,
        )
        self._retreat_after_release()
        return bool(released)

    def release(self, inject_failure=False):
        if inject_failure:
            # Actuator failure: intentionally keep holding the object.
            self.close_gripper(16)
            self.settle(8)
            print("[RELEASE] injected_failure=True in_bin=False")
            return False

        if getattr(self.env, 'arm_motion_profile', 'legacy') == 'fast':
            if not self._4c2_open_until_ready():
                return False
            stable = 0
            for _ in range(30):
                self._step(self._action())
                joint = self.env.model.joint('can_free_joint')
                start = int(joint.dofadr[0])
                velocity = self.env.data.qvel[start:start+6]
                settled = (np.linalg.norm(velocity[:3]) < 0.012 and
                           np.linalg.norm(velocity[3:]) < 0.20 and can_in_bin(self.env))
                stable = stable + 1 if settled else 0
                if stable >= 4:
                    break
        else:
            self.open_gripper(30)
            self.settle(30)
        success = can_in_bin(self.env)

        print(
            "[RELEASE] can=", np.round(get_can_pos(self.env), 4),
            "in_bin=", success,
        )
        self._retreat_after_release()
        return bool(success)

    def _4c2_open_until_ready(self, max_steps=24):
        """Finish opening from measured joint motion and loss of grip contact."""
        stable = 0
        angle = float(self.env.get_4c2_grasp_state()['gripper_joint_rad'])
        for _ in range(max_steps):
            angle = max(0.0, angle - 0.025)
            self.gripper_cmd = self.env.gripper_action_from_target(angle)
            self._step(self._action())
            state = self.env.get_4c2_grasp_state()
            jid = self.env.model.joint('gripper_4c2_gripper_joint')
            velocity = abs(float(self.env.data.qvel[int(jid.dofadr[0])]))
            ready = (abs(state['gripper_joint_rad']) < 0.01 and velocity < 0.08
                     and not state['both_pads'])
            stable = stable + 1 if ready else 0
            if stable >= 3:
                return True
        return False

    # ------------------------------------------------------------------
    # Recovery macros. These are sequences of existing Atomic Skills.
    # The world model / planner decides *when* to call them.
    # ------------------------------------------------------------------

    def recover_unstable_grasp(self):
        """RELEASE -> APPROACH -> GRASP."""
        if not self.release_for_regrasp():
            return False
        return bool(self.approach() and self.grasp())

    def recover_route_conflict(self):
        """LOWER(local temp) -> RELEASE -> APPROACH -> GRASP -> LIFT."""
        if not self.lower_to_temp():
            return False
        if not self.release_temp():
            return False
        if not self.approach():
            return False
        if not self.grasp():
            return False
        return bool(self.lift())

    def recover_bin_occupied(self):
        """TRANSFER(alternate bin spot) -> LOWER -> RELEASE."""
        if not self.reposition_for_occupied_bin():
            return False
        if not self.lower_to_alt_bin():
            return False
        return bool(self.release())

