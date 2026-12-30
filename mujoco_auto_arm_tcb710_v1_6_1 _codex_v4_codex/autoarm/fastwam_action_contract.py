"""Versioned, stateless 7D IK targets shared by export and online execution.

XYZ is the world-frame IK target (metres). Rotation is a world-frame rotation
vector (radians) relative to the fixed downward quaternion [0,1,0,0]. The last
component is the existing continuous gripper command. These are IK *targets*,
not next observed poses: servo lag and expert reference resets are preserved.
"""
import numpy as np

from .action_normalization import CONTROLLER_ACTION_SPACE, read_controller_actions

TARGET_ACTION_SPACE = "world_eef_target_downward_rotvec_v1"
EEF_OFFSET_ACTION_SPACE = 'measured_eef_offset_world_rotvec_v1'
LEGACY_ACTION_SPACE = CONTROLLER_ACTION_SPACE
JOINT_STATE_SPACE = 'measured_arm7_gripper_joint_v1'
EEF_STATE_SPACE = 'measured_eef_downward_rotvec_gripper_pos_vel_v1'
EEF_STATE_COLUMNS = ('eef_x_m','eef_y_m','eef_z_m','eef_rx_rad','eef_ry_rad','eef_rz_rad',
                     'gripper_joint_rad','gripper_joint_velocity_rad_s')
DOWNWARD_QUAT = np.array([0., 1., 0., 0.])  # xyzw
TARGET_COLUMNS = ("target_x_m", "target_y_m", "target_z_m",
                  "target_rx_rad", "target_ry_rad", "target_rz_rad", "gripper")


def multiply_quat(left, right):
    x, y, z, w = np.asarray(left, dtype=np.float64)
    a, b, c, d = np.asarray(right, dtype=np.float64)
    return np.array([w*a+x*d+y*c-z*b, w*b-x*c+y*d+z*a,
                     w*c+x*b-y*a+z*d, w*d-x*a-y*b-z*c])


def rotvec_to_quat(vector):
    v = np.asarray(vector, dtype=np.float64)
    angle = np.linalg.norm(v)
    # sinc also handles exactly zero without dividing by zero.
    return np.r_[v * (0.5 * np.sinc(angle / (2*np.pi))), np.cos(angle/2)]


def quat_to_rotvec(quat):
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q)
    if not np.isfinite(q).all() or norm < 1e-10:
        raise ValueError("Invalid target quaternion")
    q = q / norm
    if q[3] < 0:
        q = -q
    length = np.linalg.norm(q[:3])
    if length < 1e-12:
        return 2*q[:3]
    return q[:3] * (2*np.arctan2(length, q[3]) / length)


def target_quat(vector):
    return multiply_quat(rotvec_to_quat(vector), DOWNWARD_QUAT)


def encode_target(position, quat, gripper):
    inverse_down = DOWNWARD_QUAT * np.array([-1., -1., -1., 1.])
    relative = multiply_quat(quat, inverse_down)
    return np.r_[np.asarray(position, dtype=np.float64),
                 quat_to_rotvec(relative), float(gripper)]


def target_to_eef_offset(target, measured_pose):
    """Express a complete target relative to the current measured EEF pose.

    Translation and rotation increments are in world axes. The reference is
    the measured robot, never the controller's accumulated internal goal.
    """
    target=np.asarray(target,dtype=np.float64)
    pose=np.asarray(measured_pose,dtype=np.float64)
    inverse=pose[3:]*np.array([-1.,-1.,-1.,1.])
    delta=multiply_quat(target_quat(target[3:6]),inverse)
    return np.r_[target[:3]-pose[:3],quat_to_rotvec(delta),target[6]]


def eef_offset_to_target(offset, measured_pose):
    offset=np.asarray(offset,dtype=np.float64)
    pose=np.asarray(measured_pose,dtype=np.float64)
    quat=multiply_quat(rotvec_to_quat(offset[3:6]),pose[3:])
    return encode_target(pose[:3]+offset[:3],quat,offset[6])


def read_eef_offset_actions(h):
    targets=read_target_actions(h)
    return np.asarray([target_to_eef_offset(t,p) for t,p in zip(targets,np.asarray(h['eef_pose'])[:-1])])


def read_target_actions(h):
    """Convert recorded legacy actions, including BOTH reset event streams.

    Recorded reset events are used only during offline label conversion. Online
    execution receives self-contained targets and never reads an episode.
    Missing reset metadata is an error, since guessing silently corrupts labels.
    """
    if not h.attrs.get("controller_reset_events_recorded", False):
        raise ValueError("Target export requires complete controller reset events")
    raw = read_controller_actions(h).astype(np.float64)
    if raw.ndim != 2 or raw.shape[1] != 7 or not np.isfinite(raw).all():
        raise ValueError("Invalid recorded controller actions")
    raw = np.clip(raw, -1., 1.)  # matches native TCB710Env.step exactly
    n = len(raw)
    pose = np.asarray(h["eef_pose"], dtype=np.float64)
    before = np.asarray(h["state/controller_reset_before_action"])
    during = np.asarray(h["state/controller_reset_during_action"])
    if (pose.shape != (n+1, 7) or before.shape != (n,) or during.shape != (n,)
            or not np.isfinite(pose).all()
            or not np.allclose(np.linalg.norm(pose[:, 3:], axis=1), 1., atol=1e-4)
            or np.any(before < 0) or np.any(during < 0)
            or not np.issubdtype(before.dtype, np.integer)
            or not np.issubdtype(during.dtype, np.integer)):
        raise ValueError("Invalid pose/reset metadata")
    state = h["state"].attrs
    pos = np.asarray(state["initial_reference_target_pos"], dtype=np.float64).copy()
    quat = np.asarray(state["initial_reference_target_quat"], dtype=np.float64).copy()
    if (pos.shape != (3,) or quat.shape != (4,) or not np.isfinite(pos).all()
            or not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat), 1., atol=1e-4)):
        raise ValueError("Invalid initial IK reference")
    result = []
    for i, action in enumerate(raw):
        if before[i]:
            pos, quat = pose[i, :3].copy(), pose[i, 3:].copy()
        pos = pos + 0.3*action[:3]
        quat = multiply_quat(rotvec_to_quat(0.12*action[3:6]), quat)
        result.append(encode_target(pos, quat, action[6]))
        # Native TCB710 collision handling resets AFTER physics integration.
        if during[i]:
            pos, quat = pose[i+1, :3].copy(), pose[i+1, 3:].copy()
    result = np.asarray(result)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite converted IK targets")
    return result


def read_reference_observations(h):
    """Controller reference visible at observation time, before the next action.

    This is causal observation history, not the next expert target or reset bit.
    It is available identically on a live controller and helps disambiguate
    motion transitions with similar joint poses.
    """
    targets = read_target_actions(h)
    state = h['state'].attrs
    initial = encode_target(state['initial_reference_target_pos'],
                            state['initial_reference_target_quat'],state.get('initial_gripper_command',-1.))
    references = np.vstack([initial, targets[:-1]])
    during = np.asarray(h['state/controller_reset_during_action'])
    for i in np.flatnonzero(during[:-1]):
        pose = np.asarray(h['eef_pose'][i+1])
        references[i+1] = encode_target(pose[:3], pose[3:], targets[i,6])
    return references.astype(np.float32)


def read_policy_states(h, state_space=JOINT_STATE_SPACE):
    """Measured state at each observation; never uses future labels or task truth.

    4C2 has one independent gripper joint. The last two Cartesian-state channels
    are its measured angle and velocity, rather than invented second-finger data.
    """
    joints=np.asarray(h['joint'],dtype=np.float32)
    if joints.ndim!=2 or joints.shape[1]!=8 or not np.isfinite(joints).all():
        raise ValueError('Invalid measured joint observations')
    if state_space==JOINT_STATE_SPACE:
        return joints
    if state_space!=EEF_STATE_SPACE:
        raise ValueError('Unknown robot state contract: '+state_space)
    poses=np.asarray(h['eef_pose'],dtype=np.float64)
    velocity=np.asarray(h['joint_velocity'],dtype=np.float32)
    if poses.shape!=(len(joints),7) or joints.shape[1]!=8 or velocity.shape!=joints.shape:
        raise ValueError('Invalid measured EEF/gripper observations')
    states=np.asarray([np.r_[encode_target(p[:3],p[3:],q[7]),v[7]]
                       for p,q,v in zip(poses,joints,velocity)],dtype=np.float32)
    if not np.isfinite(states).all():
        raise ValueError('Nonfinite measured policy state')
    return states
