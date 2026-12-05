"""Implicit joint drives on Newton's articulated rigid-body dynamics.

With mass and nonlinear bias evaluated at the current configuration, solve

  (M + h C + h² K) Δv = h (f - bias - K(q - target) - C v - h K v).

Featherstone supplies M, bias, and the ordinary joint forces. The extra diagonal
is a solver-owned armature, not a change to the model's physical inertia. This
is backward Euler for a linear joint and a first-order, linearly implicit step
for an articulated chain. Material-history torques remain explicit.
"""

import math

import newton
import numpy as np
import warp as wp


@wp.kernel
def prepare_drives(
    q: wp.array(dtype=float),
    velocity: wp.array(dtype=float),
    coordinates: wp.array(dtype=int),
    stiffness: wp.array(dtype=float),
    damping: wp.array(dtype=float),
    lower: wp.array(dtype=float),
    upper: wp.array(dtype=float),
    limit_stiffness: wp.array(dtype=float),
    limit_damping: wp.array(dtype=float),
    passive_stiffness: wp.array(dtype=float),
    passive_damping: wp.array(dtype=float),
    physical_armature: wp.array(dtype=float),
    force: wp.array(dtype=float),
    dt: float,
    effective_armature: wp.array(dtype=float),
    effective_force: wp.array(dtype=float),
):
    i = wp.tid()
    k = stiffness[i]
    c = damping[i]
    angle = q[coordinates[i]]
    # Match Newton's drive/limit switch, including its passive joint terms.
    if angle < lower[i] or angle > upper[i]:
        k = limit_stiffness[i]
        c = limit_damping[i]
    k += passive_stiffness[i]
    c += passive_damping[i]
    effective_armature[i] = physical_armature[i] + dt * c + dt * dt * k
    effective_force[i] = force[i] - dt * k * velocity[i]


class SolverImplicitDrive(newton.solvers.SolverFeatherstone):
    """Newton Featherstone with implicit scalar spring/damper drive tangents.

    Supports SpiRob's fixed/D6 joints and scalar revolute/prismatic validation
    models. Floating, ball, mimic, and particle systems need other integrators.
    No hidden angular damping or projection iterations are added.
    """

    def __init__(self, model):
        types = model.joint_type.numpy()
        supported = {
            newton.JointType.FIXED,
            newton.JointType.D6,
            newton.JointType.REVOLUTE,
            newton.JointType.PRISMATIC,
        }
        if any(kind not in supported for kind in types) or model.particle_count:
            raise ValueError("Implicit drives require fixed, D6, or scalar joints")
        if model.joint_mimic_joint is not None and np.any(
            model.joint_mimic_joint.numpy() >= 0
        ):
            raise ValueError("Implicit drives do not support mimic joints")
        coordinates = np.empty(model.joint_dof_count, dtype=np.int32)
        starts = model.joint_qd_start.numpy()
        q_starts = model.joint_q_start.numpy()
        for j in range(model.joint_count):
            count = starts[j + 1] - starts[j]
            coordinates[starts[j] : starts[j + 1]] = q_starts[j] + np.arange(count)
        super().__init__(model, angular_damping=0.0, update_mass_matrix_interval=1)
        self._coordinates = wp.array(coordinates, dtype=int, device=model.device)
        self._physical_armature = wp.clone(model.joint_armature)
        self.joint_armature_effective = wp.clone(model.joint_armature)
        self._implicit_control = model.control()

    def step(self, state_in, state_out, control, contacts, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Implicit timestep must be finite and positive")
        model = self.model
        wp.copy(self._implicit_control.joint_target_q, control.joint_target_q)
        wp.copy(self._implicit_control.joint_target_qd, control.joint_target_qd)
        wp.launch(
            prepare_drives,
            dim=model.joint_dof_count,
            inputs=[
                state_in.joint_q,
                state_in.joint_qd,
                self._coordinates,
                model.joint_target_ke,
                model.joint_target_kd,
                model.joint_limit_lower,
                model.joint_limit_upper,
                model.joint_limit_ke,
                model.joint_limit_kd,
                model.joint_stiffness,
                model.joint_damping,
                self._physical_armature,
                control.joint_f,
                dt,
            ],
            outputs=[self.joint_armature_effective, self._implicit_control.joint_f],
            device=model.device,
        )
        super().step(state_in, state_out, self._implicit_control, contacts, dt)
