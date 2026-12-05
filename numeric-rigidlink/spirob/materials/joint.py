"""Coupled rotational material; begin/commit each accepted solver substep once.

State and update order retain the fitted SLS/plastic formulation. No pose
integration occurs in begin_step or commit_step.
"""

import math
import numpy as np
from rotations import inverse, product, rotation_log
from .plastic import RotationalPlasticity
from .maxwell import relaxation_spectrum
from .elastic import rotational_response


class JointMaterial:
    def __init__(
        self,
        stiffness,
        dt,
        *,
        branch_ratio,
        relaxation_time_s,
        yield_angle_deg,
        plastic_rate_s_inv,
        damping_time_s,
        breakaway_history_ratio=1.0,
        bend_yield_spread=0.0,
        transient_yield_fraction=0.0,
        bend_reference_recovery_s_inv=0.0,
        large_bend_stiffness_ratio=1.0,
        yield_xy_ratio=1.0,
        isotropic_yield_growth=0.0,
        radial_bend_yield=False,
        bend_time_scale=None,
        bend_memory_scale=None,
        surface_strain_per_rad=None,
        softening_max=0.0,
        softening_strain=0.15,
        cumulative_plastic_softening=False,
        maxwell_total_bend=False,
        sliding_threshold_ratio=1.0,
        hardening_ratio=0.0,
        plastic_exponent=1.0,
        fractional_order=1.0,
        second_branch_ratio=0.0,
        second_relaxation_time_s=10.0,
    ):
        alpha, tau, rate = branch_ratio, relaxation_time_s, plastic_rate_s_inv
        self.yield_angle = np.radians(yield_angle_deg)
        if (
            not np.isfinite([dt, alpha, tau, rate, damping_time_s]).all()
            or dt <= 0
            or alpha < 0
            or tau <= 0
            or rate < 0
            or damping_time_s < 0
            or self.yield_angle.shape != (3,)
            or not np.isfinite(self.yield_angle).all()
            or np.any(self.yield_angle <= 0)
        ):
            raise ValueError(
                "Use three positive yield angles, positive relaxation times, "
                "and nonnegative damping time, branch ratio and plastic rate"
            )
        if not np.isfinite(plastic_exponent) or plastic_exponent <= 0:
            raise ValueError("Plastic exponent must be positive and finite")
        if (
            not np.isfinite(isotropic_yield_growth)
            or isotropic_yield_growth <= -1
            or (isotropic_yield_growth and not radial_bend_yield)
        ):
            raise ValueError(
                "Evolving yield requires radial bending flow and a positive limiting threshold"
            )
        self.isotropic_yield_growth = isotropic_yield_growth
        if not np.isfinite(breakaway_history_ratio) or breakaway_history_ratio <= 0:
            raise ValueError("Breakaway history ratio must be positive")
        self.breakaway_history_ratio = breakaway_history_ratio
        if isotropic_yield_growth or breakaway_history_ratio != 1:
            self.accumulated_bend_flow = np.zeros((len(stiffness), 1))
        if (
            not np.isfinite(yield_xy_ratio)
            or yield_xy_ratio <= 0
            or (yield_xy_ratio != 1 and not radial_bend_yield)
        ):
            raise ValueError(
                "Directional yield needs a positive ratio and radial bending flow"
            )
        root = np.sqrt(yield_xy_ratio)
        self.yield_metric = None if yield_xy_ratio == 1 else np.array([1 / root, root])
        if (
            not np.isfinite(large_bend_stiffness_ratio)
            or large_bend_stiffness_ratio <= 0
        ):
            raise ValueError("Large-bend stiffness ratio must be positive and finite")
        if (
            not np.isfinite(bend_reference_recovery_s_inv)
            or bend_reference_recovery_s_inv < 0
        ):
            raise ValueError(
                "Bending reference recovery rate must be nonnegative and finite"
            )
        self.reference_retention = np.exp(-dt * bend_reference_recovery_s_inv)
        self.large_bend_stiffness_ratio = large_bend_stiffness_ratio
        self.bend_transition_rad = np.radians(10.0)
        if not 0 <= bend_yield_spread < 1 or (
            bend_yield_spread and not radial_bend_yield
        ):
            raise ValueError(
                "Bending yield spread requires radial flow and a fraction in [0, 1)"
            )
        self.bend_yield_spread = bend_yield_spread
        self.radial_bend_yield = radial_bend_yield
        self.plastic_exponent = plastic_exponent
        self.bend_flow_exponent = plastic_exponent
        if not np.isfinite(hardening_ratio) or hardening_ratio < 0:
            raise ValueError("Hardening ratio must be finite and nonnegative")
        self.hardening_ratio = hardening_ratio
        self.back_angle = np.zeros_like(stiffness) if hardening_ratio else None
        self.stiffness = stiffness
        if (
            not np.isfinite(
                [fractional_order, second_branch_ratio, second_relaxation_time_s]
            ).all()
            or not 0 < fractional_order <= 1
            or second_branch_ratio < 0
            or second_relaxation_time_s <= 0
            or (fractional_order < 1 and second_branch_ratio)
        ):
            raise ValueError(
                "Choose a fractional order in (0, 1] or an additional Maxwell branch"
            )
        ratios, times = relaxation_spectrum(
            alpha, tau, fractional_order, second_branch_ratio, second_relaxation_time_s
        )
        self.ratios = np.asarray(ratios)
        scaled = dt / np.asarray(times)
        self.decay = np.exp(-scaled)[:, None, None]
        self.gain = (-np.expm1(-scaled) / scaled)[:, None, None]
        self.flow_scale = -math.expm1(-rate * dt)
        self.step_compliance = 1 / (
            stiffness
            * (damping_time_s / dt + 1 + np.dot(self.ratios, self.gain[:, 0, 0]))
        )
        if bend_memory_scale is not None and np.ndim(bend_memory_scale) == 1:
            bend_memory_scale = bend_memory_scale[:, None]
        self.bend_memory_scale = bend_memory_scale
        if bend_memory_scale is not None:
            transient = np.dot(self.ratios, self.gain[:, 0, 0]) * bend_memory_scale
            self.step_compliance[:, :2] = 1 / (
                stiffness[:, :2] * (damping_time_s / dt + 1 + transient)
            )
        if bend_time_scale is not None:
            local = np.broadcast_to(
                scaled[:, None, None], (len(times), *stiffness.shape)
            ).copy()
            local[:, :, :2] /= bend_time_scale[None, :, None]
            self.decay = np.exp(-local)
            self.gain = -np.expm1(-local) / local
            transient = np.einsum("b,bja->ja", self.ratios, self.gain)
            if bend_memory_scale is not None:
                transient[:, :2] *= bend_memory_scale
            self.step_compliance = 1 / (
                stiffness * (damping_time_s / dt + 1 + transient)
            )
        if (
            not 0 <= softening_max < 1
            or not np.isfinite(softening_strain)
            or softening_strain <= 0
        ):
            raise ValueError(
                "Softening requires a fraction in [0,1) and positive finite strain scale"
            )
        if not 0 < sliding_threshold_ratio <= 1:
            raise ValueError("Sliding to static threshold ratio must be in (0, 1]")
        self.sliding_threshold_ratio = sliding_threshold_ratio
        self.sliding_direction = (
            np.zeros_like(stiffness[:, :2]) if sliding_threshold_ratio < 1 else None
        )
        self.maxwell_total_bend = maxwell_total_bend
        self.cumulative_plastic_softening = cumulative_plastic_softening
        self.softening_max = softening_max
        if softening_max:
            aspect = np.asarray(surface_strain_per_rad, dtype=float)
            if aspect.shape != (len(stiffness),) or not np.all(
                np.isfinite(aspect) & (aspect > 0)
            ):
                raise ValueError(
                    "Softening needs a positive surface-strain factor per joint"
                )
            self.normalized_aspect = aspect / softening_strain
            self.softening_history = np.zeros_like(aspect)
        self.reference = np.tile([0.0, 0.0, 0.0, 1.0], (len(stiffness), 1))
        self.strain = np.zeros_like(stiffness)
        if (
            not np.isfinite(transient_yield_fraction)
            or not 0 <= transient_yield_fraction <= 1
        ):
            raise ValueError("Transient bending yield fraction must be in [0,1]")
        self.transient_yield_fraction = transient_yield_fraction
        self.z = np.zeros((len(self.ratios), *stiffness.shape))

        self.plasticity = RotationalPlasticity()

    def begin_step(self, rotation, preload_stiffness=None):
        increment = self.plasticity.advance(self)
        e0 = rotation_log(product(inverse(self.reference), rotation))
        reference_step = e0 - self.strain
        if self.maxwell_total_bend:
            # Parallel bending branches see physical joint bend, including permanent set.
            self._old_bend = rotation_log(rotation)[:, :2]
            reference_step[:, :2] = 0.0
        z0 = self.decay * self.z + self.gain * reference_step
        transient = np.einsum("b,bja->ja", self.ratios, z0)
        if self.bend_memory_scale is not None:
            transient[:, :2] *= self.bend_memory_scale
        return rotational_response(
            self, e0, transient, increment, rotation, preload_stiffness
        )

    def commit_step(self, rotation):
        strain = rotation_log(product(inverse(self.reference), rotation))
        strain_step = strain - self.strain
        if self.maxwell_total_bend:
            strain_step[:, :2] = rotation_log(rotation)[:, :2] - self._old_bend
        self.z = self.decay * self.z + self.gain * strain_step
        self.strain = strain

    def advance(self, rotation, moment, preload_stiffness=None, breakaway_moment=None):
        """Legacy entry point; integration belongs to the overdamped backend."""
        from solvers.overdamped import integrate_material

        return integrate_material(
            self, rotation, moment, preload_stiffness, breakaway_moment
        )


RotationalVEP = JointMaterial
