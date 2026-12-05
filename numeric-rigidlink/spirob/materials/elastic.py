"""Equilibrium elasticity and the historical local material tangent."""

import numpy as np
from rotations import rotation_log


class Linear:
    """The equilibrium spring is supplied by the XPBD joint drive."""

    def __init__(self, shape, dt):
        self.moment = np.zeros(shape)

    def reset(self):
        pass

    def update(self, angles):
        return self.moment


def rotational_response(state, e0, transient, increment, rotation, preload_stiffness):
    restoring = state.stiffness * (e0 + transient)

    compliance = state.step_compliance
    if state.softening_max:
        if state.cumulative_plastic_softening:
            state.softening_history += (
                np.linalg.norm(increment[:, :2], axis=1) * state.normalized_aspect
            )
        else:
            bend = np.linalg.norm(rotation_log(rotation)[:, :2], axis=1)
            np.maximum(
                state.softening_history,
                bend * state.normalized_aspect,
                out=state.softening_history,
            )
        loss = (-state.softening_max * np.expm1(-state.softening_history))[:, None]
        lost_stiffness = state.stiffness[:, :2] * loss
        restoring[:, :2] -= lost_stiffness * e0[:, :2]
        compliance = compliance.copy()
        compliance[:, :2] /= 1 - compliance[:, :2] * lost_stiffness

    if state.large_bend_stiffness_ratio != 1:
        # Smooth positive tangent from K near zero to ratio*K at large recoverable strain.
        e = e0[:, :2]
        u = e / state.bend_transition_rad
        k_eq = (
            state.stiffness[:, :2] - lost_stiffness
            if state.softening_max
            else state.stiffness[:, :2]
        )
        delta = k_eq * (state.large_bend_stiffness_ratio - 1)
        restoring[:, :2] += delta * (e - state.bend_transition_rad * np.arctan(u))
        compliance = compliance.copy()
        compliance[:, :2] /= 1 + compliance[:, :2] * delta * u**2 / (1 + u**2)

    if preload_stiffness is not None:
        restoring[:, :2] += preload_stiffness * e0[:, :2]
        compliance = compliance.copy()
        compliance[:, :2] /= 1 + compliance[:, :2] * preload_stiffness

    return restoring, compliance


def section_properties(lengths, inner, outer):
    second = np.pi / 4 * (outer**4 - inner**4)
    compliance = lengths / second
    return second, compliance[:-1] + compliance[1:]
