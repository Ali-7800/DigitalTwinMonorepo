"""Measured-link XPBD configuration and device-resident joint updates."""

import numpy as np
import newton
import warp as wp

from actuation.routed import RoutedTendons
from solvers.newton import SpiRob
from spirob.geometry import MAX_TENDON_FORCE_N


@wp.kernel
def soft_limit_targets(q: wp.array(dtype=float), coordinates: wp.array(dtype=int),
                      indices: wp.array(dtype=int), limit: float, targets: wp.array(dtype=float)):
    i = wp.tid()
    angle = q[coordinates[i]]
    t = wp.clamp((wp.abs(angle) - 0.65 * limit) / (0.35 * limit), 0.0, 1.0)
    targets[indices[i]] = -wp.sign(angle) * 0.2 * limit * t * t * (3.0 - 2.0 * t)


class RoutedSpiRob(SpiRob):
    measured_link_layout = True

    def __init__(self, *, material_factory, k_len=10.0, c_len=0.0, max_pull=0.06,
                 tip_shape="procedural", **options):
        if options.get("integration", "xpbd_legacy") != "xpbd_legacy":
            raise ValueError("Routed tendons require xpbd_legacy integration")
        if tip_shape not in ("procedural", "flat", "round"):
            raise ValueError("tip_shape must be procedural, flat or round")
        if not np.isfinite([k_len, c_len, max_pull]).all() or k_len <= 0 or c_len < 0 or max_pull <= 0:
            raise ValueError("Routed tendons require positive stiffness and maximum pull and nonnegative damping")
        self.tip_shape = tip_shape
        self.max_pull = max_pull
        self.plasticity = None
        super().__init__(apply_body_loads=self._apply_cable_loads, **options)
        self.cables = RoutedTendons(self, k_len, c_len, MAX_TENDON_FORCE_N)
        self.tension = self.cables.tension
        self.bend_q = wp.array(self.q_indices, dtype=int, device=self.model.device)
        self.bend_targets = wp.array(self.target_indices, dtype=int, device=self.model.device)
        self.bend_dofs = wp.array(self.dof_indices, dtype=int, device=self.model.device)
        self.material = material_factory((self.n - 1, 2), self.dt)

    def _make_solver(self):
        return newton.solvers.SolverXPBD(self.model, iterations=24, joint_angular_relaxation=0.2)

    def solver_settings(self):
        return dict(super().solver_settings(), joint_angular_relaxation=self.solver.joint_angular_relaxation)

    def _apply_cable_loads(self, robot, state, dt):
        self.cables.apply(state)

    def set_tendon_efforts(self):
        # Shared frame interpolation holds the command in millimeters for this actuator.
        self.cables.pull.assign((self.applied_tensions * 0.001).astype(np.float32))

    def reset(self):
        super().reset()
        self.cables.pull.zero_()
        self.tension.zero_()
        self.material.reset()
        self.control.joint_f.zero_()

    def update_soft_limits(self):
        """Smoothly bias each joint drive inward near the nominal limit."""
        newton.eval_ik(self.model, self.state_0, self.plot_q, self.plot_qd)
        wp.launch(soft_limit_targets, dim=len(self.q_indices),
                  inputs=[self.plot_q, self.bend_q, self.bend_targets,
                          self.joint_limit, self.control.joint_target_q], device=self.model.device)
        self.material.apply(self)
