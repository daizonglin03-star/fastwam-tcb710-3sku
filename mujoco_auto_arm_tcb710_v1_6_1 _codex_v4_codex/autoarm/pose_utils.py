"""Self-contained rigid-body SE(3) helpers, xyzw quaternion convention."""
from __future__ import annotations

import numpy as np


def _normal_quat(q):
    a = np.asarray(q, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(a)
    if norm < 1e-10 or not np.isfinite(norm):
        raise ValueError("Invalid quaternion")
    return a / norm


def quat_to_matrix(q):
    x, y, z, w = _normal_quat(q)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)


def matrix_to_quat(R):
    M = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(np.trace(M))
    if tr > 0.0:
        s = np.sqrt(tr + 1) * 2
        q = [(M[2, 1] - M[1, 2])/s, (M[0, 2] - M[2, 0])/s,
             (M[1, 0] - M[0, 1])/s, 0.25*s]
    else:
        k = int(np.argmax(np.diag(M)))
        if k == 0:
            s = np.sqrt(max(1e-12, 1 + M[0, 0] - M[1, 1] - M[2, 2])) * 2
            q = [0.25*s, (M[0, 1] + M[1, 0])/s, (M[0, 2] + M[2, 0])/s,
                 (M[2, 1] - M[1, 2])/s]
        elif k == 1:
            s = np.sqrt(max(1e-12, 1 + M[1, 1] - M[0, 0] - M[2, 2])) * 2
            q = [(M[0, 1] + M[1, 0])/s, 0.25*s,
                 (M[1, 2] + M[2, 1])/s, (M[0, 2] - M[2, 0])/s]
        else:
            s = np.sqrt(max(1e-12, 1 + M[2, 2] - M[0, 0] - M[1, 1])) * 2
            q = [(M[0, 2] + M[2, 0])/s, (M[1, 2] + M[2, 1])/s,
                 0.25*s, (M[1, 0] - M[0, 1])/s]
    return _normal_quat(q)


def pose_matrix(pos, quat):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_matrix(quat)
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


def matrix_to_pose(T):
    t = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return t[:3, 3].astype(np.float32), matrix_to_quat(t[:3, :3]).astype(np.float32)


def compose_pose(a, b):
    return np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)


def relative_pose(reference, target):
    return np.linalg.inv(np.asarray(reference, dtype=np.float64)) @ np.asarray(target, dtype=np.float64)


def quat_local_error(target, current):
    """Rotation-vector error target relative to current (xyzw input)."""
    R = quat_to_matrix(target) @ quat_to_matrix(current).T
    angle = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-10:
        return np.zeros(3, dtype=np.float32)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return (v * (angle / (2.0 * np.sin(angle)))).astype(np.float32)
