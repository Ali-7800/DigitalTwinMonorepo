"""Plastic reference evolution, independent of the motion integrator."""

import numpy as np
from rotations import product, rotation_exp, rotation_log


class RotationalPlasticity:
    @staticmethod
    def advance(state):
        drive = (
            state.strain
            if state.back_angle is None
            else state.strain - state.back_angle
        )
        if state.transient_yield_fraction:
            # Previous-step Maxwell bending moment normalized by the nominal joint stiffness.
            transient_bend = np.einsum("b,bja->ja", state.ratios, state.z[:, :, :2])
            if state.bend_memory_scale is not None:
                transient_bend *= state.bend_memory_scale
            drive = drive.copy()
            drive[:, :2] += state.transient_yield_fraction * transient_bend
        excess = np.sign(drive) * np.maximum(np.abs(drive) - state.yield_angle, 0)
        increment = state.flow_scale * excess
        if state.plastic_exponent != 1:
            magnitude = (
                state.yield_angle
                * (np.abs(excess) / state.yield_angle) ** state.plastic_exponent
            )
            increment = np.sign(excess) * np.minimum(
                np.abs(excess), state.flow_scale * magnitude
            )
        if state.radial_bend_yield:
            # Circular yield surface for isotropic bending; torsion keeps its own threshold.
            threshold = state.yield_angle[..., :1]
            if not np.array_equal(threshold, state.yield_angle[..., 1:2]):
                raise ValueError(
                    "Radial bending flow requires shared X/Y yield thresholds"
                )
            if state.isotropic_yield_growth:
                saturation = -np.expm1(-state.accumulated_bend_flow / threshold)
                threshold = threshold * (1 + state.isotropic_yield_growth * saturation)
            metric_drive = (
                drive[:, :2]
                if state.yield_metric is None
                else drive[:, :2] * state.yield_metric
            )
            radius = np.linalg.norm(metric_drive, axis=1, keepdims=True)
            beyond = np.maximum(radius - threshold, 0)
            scale = np.broadcast_to(state.flow_scale, drive.shape)[:, :1]
            if state.bend_yield_spread:
                # Equal-volume weak and strong regions share the joint strain and plastic reference.
                local_thresholds = threshold * np.array(
                    [1 - state.bend_yield_spread, 1 + state.bend_yield_spread]
                )
                local_excess = np.maximum(radius - local_thresholds, 0.0)
                local_flow = (
                    scale
                    * local_thresholds
                    * (local_excess / local_thresholds) ** state.bend_flow_exponent
                )
                step = np.minimum(
                    local_flow, local_excess / (1 + state.hardening_ratio)
                ).mean(axis=1, keepdims=True)
            else:
                step = np.minimum(
                    beyond,
                    scale
                    * threshold
                    * (beyond / threshold) ** state.bend_flow_exponent,
                )
                step = np.minimum(step, beyond / (1 + state.hardening_ratio))
            increment[:, :2] = drive[:, :2] * (step / np.maximum(radius, 1e-15))
        if state.back_angle is not None:
            # A plastic increment changes both elastic strain and the yield center.
            limit = np.abs(excess) / (1 + state.hardening_ratio)
            if state.radial_bend_yield:
                limit[:, :2] = (
                    np.inf
                )  # The bending increment was capped radially above.
            increment = np.clip(increment, -limit, limit)
            state.back_angle += state.hardening_ratio * increment
        if state.isotropic_yield_growth or state.breakaway_history_ratio != 1:
            state.accumulated_bend_flow += np.linalg.norm(
                increment[:, :2], axis=1, keepdims=True
            )
        if state.reference_retention < 1:
            residual = rotation_log(state.reference)
            residual[:, :2] *= state.reference_retention
            state.reference = rotation_exp(residual)
        state.reference = product(state.reference, rotation_exp(increment))
        return increment


class AngularPlasticity:
    """Rate-dependent yield in Newton D6 coordinates (a distinct angular law).

    The SO(3) fitted formulation remains JointMaterial + the overdamped solver.
    This adapter changes the XPBD equilibrium target, not its spring strength.
    """

    def __init__(
        self, shape, dt, yield_angle_deg=(2.5, 2.5, 8.0), plastic_rate_s_inv=6.0
    ):
        self.yield_angle = np.radians(yield_angle_deg)
        if (
            self.yield_angle.shape != (3,)
            or not np.isfinite(self.yield_angle).all()
            or np.any(self.yield_angle <= 0)
            or not np.isfinite(plastic_rate_s_inv)
            or plastic_rate_s_inv < 0
        ):
            raise ValueError(
                "Angular plasticity needs three positive yield angles and a nonnegative rate"
            )
        self.flow_scale = -np.expm1(-plastic_rate_s_inv * dt)
        self.reference = np.zeros(shape)

    def reset(self):
        self.reference.fill(0.0)

    def update(self, angles):
        strain = angles - self.reference
        excess = np.sign(strain) * np.maximum(np.abs(strain) - self.yield_angle, 0.0)
        self.reference += self.flow_scale * excess
        return angles - self.reference
