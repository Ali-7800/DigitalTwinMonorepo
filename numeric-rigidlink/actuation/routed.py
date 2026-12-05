"""Routed cable length, spring tension and guide loads for Newton links."""

import numpy as np
import warp as wp


# Newton/Warp spatial vector convention: verify for your Newton version.
# True  -> spatial_top = linear, spatial_bottom = angular
# False -> spatial_top = angular, spatial_bottom = linear (old warp.sim style)
LINEAR_FIRST = wp.constant(True)


@wp.func
def point_velocity(qd: wp.spatial_vector, com_w: wp.vec3, p: wp.vec3):
    top = wp.spatial_top(qd)
    bot = wp.spatial_bottom(qd)
    v = top
    w = bot
    if not LINEAR_FIRST:
        v = bot
        w = top
    return v + wp.cross(w, p - com_w)


@wp.func
def make_wrench(f: wp.vec3, tau: wp.vec3):
    if LINEAR_FIRST:
        return wp.spatial_vector(f, tau)
    return wp.spatial_vector(tau, f)


@wp.func
def guide_world(body_q: wp.array(dtype=wp.transform),
                body_com: wp.array(dtype=wp.vec3),
                body: int, local: wp.vec3):
    X = body_q[body]
    p = wp.transform_point(X, local)
    com_w = wp.transform_point(X, body_com[body])
    return p, com_w


@wp.kernel
def tendon_length_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    guide_body: wp.array(dtype=int),                 # (n_guides,) body of guide k
    guide_local: wp.array2d(dtype=wp.vec3),          # (n_tendons, n_guides)
    n_spans: int,
    tendon_len: wp.array(dtype=float),
    tendon_ldot: wp.array(dtype=float),
):
    tid = wp.tid()
    i = tid // n_spans
    k = tid % n_spans

    b0 = guide_body[k]
    b1 = guide_body[k + 1]
    p0, c0 = guide_world(body_q, body_com, b0, guide_local[i, k])
    p1, c1 = guide_world(body_q, body_com, b1, guide_local[i, k + 1])

    d = p1 - p0
    l = wp.length(d)
    dirn = d / wp.max(l, 1.0e-9)

    v0 = point_velocity(body_qd[b0], c0, p0)
    v1 = point_velocity(body_qd[b1], c1, p1)

    wp.atomic_add(tendon_len, i, l)
    wp.atomic_add(tendon_ldot, i, wp.dot(v1 - v0, dirn))


@wp.kernel
def tendon_tension_kernel(
    tendon_len: wp.array(dtype=float),
    tendon_ldot: wp.array(dtype=float),
    L0: wp.array(dtype=float),
    pull: wp.array(dtype=float),                     # commanded shortening [m]
    k_len: float, c_len: float, t_max: float,
    tension: wp.array(dtype=float),
):
    i = wp.tid()
    C = tendon_len[i] - (L0[i] - pull[i])            # >0: too long -> pull
    T = k_len * C + c_len * tendon_ldot[i]
    tension[i] = wp.clamp(T, 0.0, t_max)             # tendons only pull


@wp.kernel
def tendon_force_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    guide_body: wp.array(dtype=int),
    guide_local: wp.array2d(dtype=wp.vec3),
    n_spans: int,
    tension: wp.array(dtype=float),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    tid = wp.tid()
    i = tid // n_spans
    k = tid % n_spans
    T = tension[i]

    b0 = guide_body[k]
    b1 = guide_body[k + 1]
    p0, c0 = guide_world(body_q, body_com, b0, guide_local[i, k])
    p1, c1 = guide_world(body_q, body_com, b1, guide_local[i, k + 1])

    d = p1 - p0
    dirn = d / wp.max(wp.length(d), 1.0e-9)

    f0 = T * dirn          # span pulls p0 toward p1
    f1 = -T * dirn         # and p1 toward p0

    wp.atomic_add(body_f, b0, make_wrench(f0, wp.cross(p0 - c0, f0)))
    wp.atomic_add(body_f, b1, make_wrench(f1, wp.cross(p1 - c1, f1)))


class RoutedTendons:
    def __init__(self, robot, k_len, c_len, max_tension, guide_radius_frac=0.8):
        self.model = robot.model
        self.k_len = k_len
        self.c_len = c_len
        self.max_tension = max_tension
        n_t = len(robot.tendon_angles)
        guide_local = np.zeros((n_t, robot.n, 3), dtype=np.float32)
        for k in range(robot.n):
            r = guide_radius_frac * robot.radii[k]
            guide_local[:, k, 0] = r * np.cos(robot.tendon_angles)
            guide_local[:, k, 1] = r * np.sin(robot.tendon_angles)
            # z = 0: guide at the link center. Replace with real hole positions.
        self.n_t, self.n_spans = n_t, robot.n - 1
        self.guide_body = wp.array(robot.body_indices.astype(np.int32), dtype=int)
        self.guide_local = wp.array(guide_local, dtype=wp.vec3)
        self.tendon_len = wp.zeros(n_t, dtype=float)
        self.tendon_ldot = wp.zeros(n_t, dtype=float)
        self.tension = wp.zeros(n_t, dtype=float)
        self.pull = wp.zeros(n_t, dtype=float)
        self.L0 = wp.zeros(n_t, dtype=float)
        self._measure_lengths(robot.state_0)
        wp.copy(self.L0, self.tendon_len)   # rest length from initial pose

    def _measure_lengths(self, state):
        self.tendon_len.zero_()
        self.tendon_ldot.zero_()
        wp.launch(tendon_length_kernel, dim=self.n_t * self.n_spans,
                  inputs=[state.body_q, state.body_qd, self.model.body_com,
                          self.guide_body, self.guide_local, self.n_spans,
                          self.tendon_len, self.tendon_ldot],
                  device=self.model.device)

    def apply(self, state):
        """Call after state_0.clear_forces(), before solver.step()."""
        self._measure_lengths(state)
        wp.launch(tendon_tension_kernel, dim=self.n_t,
                  inputs=[self.tendon_len, self.tendon_ldot, self.L0, self.pull,
                          self.k_len, self.c_len, self.max_tension, self.tension],
                  device=self.model.device)
        wp.launch(tendon_force_kernel, dim=self.n_t * self.n_spans,
                  inputs=[state.body_q, self.model.body_com, self.guide_body,
                          self.guide_local, self.n_spans, self.tension, state.body_f],
                  device=self.model.device)
