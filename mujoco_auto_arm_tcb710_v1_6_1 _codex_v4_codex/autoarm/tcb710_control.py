"""Numerically conservative TCB710 joint servo for the native MuJoCo model.

The earlier v1.6 fixed-gain torque PD repeatedly saturated joints 1 and 3 at
+/-40 Nm while the light robot links oscillated rapidly. This servo does not
pretend the URDF masses are verified hardware masses. Instead, it chooses a
bounded joint acceleration, maps it to force using MuJoCo's *current* joint
space inertia matrix, then adds MuJoCo's bias compensation. It preserves the
original 7D IK_POSE action and the 20 Hz Episode observation contract.

Note: only the TCB710 backend calls this function; Panda is unchanged.
"""
from __future__ import annotations

import numpy as np

CONTROL_LAW_VERSION = 'tcb710_mass_scaled_velocity_servo_v1_grip_linear_v2'
ARM_MOTION_PROFILES = ('legacy', 'fast')


def motion_settings(profile):
    if profile == 'legacy':
        return {'max_speed': 0.35, 'max_accel': 12.0, 'ik_joint_step': 0.045}
    if profile == 'fast':
        return {'max_speed': 0.8, 'max_accel': 12.0, 'ik_joint_step': 0.045}
    raise ValueError('Unknown arm motion profile: %r' % profile)


def controller_version(profile='legacy', collision_guard=False):
    motion_settings(profile)
    if profile == 'legacy' and not collision_guard:
        return CONTROL_LAW_VERSION
    return CONTROL_LAW_VERSION + '_%s_guard%d' % (profile, int(collision_guard))

# A deliberately conservative first-pass software limit. It does NOT claim
# to represent manufacturer joint limits. Do not increase without live tests.
MAX_SPEED_RAD_S = 0.35
MAX_ACCEL_RAD_S2 = 12.0
POSITION_TO_SPEED = 16.0
SPEED_TO_ACCEL = 20.0
MAX_TORQUE_NM = 40.0


def inverse_dynamics_servo(mass_matrix, bias, joint_position, joint_velocity,
                           goal_position, *, max_speed=MAX_SPEED_RAD_S,
                           max_accel=MAX_ACCEL_RAD_S2,
                           pos_gain=POSITION_TO_SPEED,
                           vel_gain=SPEED_TO_ACCEL,
                           max_torque=MAX_TORQUE_NM):
    """Return force-limited joint torques and a small diagnostic dictionary.

    The mass matrix is the arm 7x7 submatrix from `mujoco.mj_fullM`, and
    `bias` uses the same 7 DOF indices. The controller has no integration or
    hidden state, so saved physics snapshots remain self-contained. The outer
    Cartesian IK reference is still managed by TCB710Env.step().
    """
    M = np.asarray(mass_matrix, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    q = np.asarray(joint_position, dtype=np.float64)
    v = np.asarray(joint_velocity, dtype=np.float64)
    target = np.asarray(goal_position, dtype=np.float64)
    n = len(q)
    if (M.shape != (n, n) or b.shape != (n,) or v.shape != (n,) or
            target.shape != (n,) or n < 1):
        raise ValueError('Invalid arm mass matrix / joint state dimensions')
    if not all(np.isfinite(a).all() for a in (M, b, q, v, target)):
        raise ValueError('Nonfinite MuJoCo state: refusing to command torque')
    if min(max_speed, max_accel, pos_gain, vel_gain, max_torque) <= 0:
        raise ValueError('Controller gains / limits must be strictly positive')
    v_target = np.clip(pos_gain * (target - q), -max_speed, max_speed)
    acceleration = np.clip(vel_gain * (v_target - v), -max_accel, max_accel)
    raw_torque = M @ acceleration + b
    torque = np.clip(raw_torque, -max_torque, max_torque)
    if not np.isfinite(torque).all():
        raise ValueError('Controller produced invalid torque')
    diagnostic = {
        'requested_velocity_rad_s': v_target.copy(),
        'requested_accel_rad_s2': acceleration.copy(),
        'uncapped_torque_Nm': raw_torque.copy(),
        'saturated': np.abs(raw_torque) >= max_torque - 1e-9,
    }
    return torque, diagnostic
