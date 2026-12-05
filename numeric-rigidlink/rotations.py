"""Array quaternion operations; XYZW convention throughout."""

import numpy as np


def product(p, q):
    """Hamilton product for arrays of xyzw quaternions."""
    pv, pw = p[..., :3], p[..., 3:]
    qv, qw = q[..., :3], q[..., 3:]
    vector = pw * qv + qw * pv + np.cross(pv, qv)
    return np.concatenate(
        (vector, pw * qw - np.sum(pv * qv, axis=-1, keepdims=True)), axis=-1
    )


def inverse(q):
    return q * [-1, -1, -1, 1]


def rotate(q, v):
    vector = q[..., :3]
    cross = np.cross(vector, v)
    return v + 2 * (q[..., 3:] * cross + np.cross(vector, cross))


def rotation_exp(vector):
    angle = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.concatenate(
        (0.5 * np.sinc(angle / (2 * np.pi)) * vector, np.cos(angle / 2)), axis=-1
    )


def rotation_log(q):
    q = np.where(q[..., 3:] < 0, -q, q)
    vector = q[..., :3]
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    scale = np.full_like(length, 2.0)
    np.divide(
        2 * np.arctan2(length, q[..., 3:]), length, out=scale, where=length > 1e-12
    )
    return scale * vector
