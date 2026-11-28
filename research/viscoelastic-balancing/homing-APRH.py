"""Adaptive Pulse–Release Homing on SpiRob using baseline-to-baseline tip motion."""

import time
from pathlib import Path

import click
import numpy as np
from scipy.spatial.transform import Rotation

from homing import BASE, DATA, HERE, INCREMENT_KGF_S, SettleTimeout, run_on_hardware

GREEN = (0, 1, 0)
FORCE_CUTOFF_KGF = 0.80
MAX_PEAK_KGF = 0.70
RETURN_RATE_KGF_S = 0.20
DEFAULT_BOUNDS_KGF = (0.30, 0.60)
MIN_PREDICTED_GAIN = 0.05


def make_library(bounds, levels):
    peaks = np.tile(np.linspace(*DEFAULT_BOUNDS_KGF, levels), (len(BASE), 1))
    seen = set()
    for motor, low, high in bounds:
        if motor in seen:
            raise click.UsageError(f"Specify --bounds once for motor {motor}.")
        if not np.isfinite([low, high]).all() or not BASE[motor] < low <= high <= MAX_PEAK_KGF:
            raise click.UsageError(f"Motor {motor} bounds must satisfy 0.10 < LOW <= HIGH <= 0.70 kgf.")
        peaks[motor] = np.linspace(low, high, levels)
        seen.add(motor)
    return [(motor, float(peak)) for motor, row in enumerate(peaks) for peak in np.unique(row)]


def pose_estimate(samples):
    """Fit the mean green axis without averaging opposite planar-marker signs."""
    samples = np.asarray(samples)
    normals = Rotation.from_quat(samples[:, 3:]).apply(GREEN)
    _, eigenvectors = np.linalg.eigh(normals.T @ normals)
    axis = eigenvectors[:, -1]
    if axis[1] < 0:
        axis = -axis
    return samples[:, :3].mean(axis=0), axis


def axial_angle(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), abs(a @ b)))


def errors(estimate):
    position, axial = estimate
    return float(np.linalg.norm(position[:2])), float(axial_angle(axial, np.array(GREEN)))


def state_vector(estimate, pos_tol, tilt_tol):
    position, axial = estimate
    tilt = axial[[0, 2]]
    length = np.linalg.norm(tilt)
    if length > 0:
        tilt = tilt * (axial_angle(axial, np.array(GREEN)) / length)
    return np.r_[position[:2] / pos_tol, tilt / tilt_tol]


def score(state):
    position, tilt = np.linalg.norm(state[..., :2], axis=-1), np.linalg.norm(state[..., 2:], axis=-1)
    return np.maximum(position, tilt) + 0.1 * np.hypot(position, tilt)


class PulsePolicy:
    """Fit one amplitude-dependent local response per pull direction."""

    def __init__(self, library):
        self.motors, self.peaks = map(np.asarray, zip(*library))
        self.slopes = np.zeros((len(BASE), 9, 4))
        self.covariance = np.tile(np.diag([2.0] + [0.12] * 8), (len(BASE), 1, 1))
        self.seen = np.zeros(len(library), dtype=int)
        self.cooldown = np.zeros(len(library), dtype=int)
        self.previous_change = np.zeros(4)

    def choose(self, state, feasible):
        context = np.r_[1.0, np.tanh(state / 2), np.tanh(self.previous_change / 2)]
        features = ((self.peaks - BASE[self.motors]) / 0.25)[:, None] * context
        prediction = np.einsum("ij,ijk->ik", features, self.slopes[self.motors])
        costs = score(state + prediction) + 0.04 * (self.peaks - BASE[self.motors]) / 0.25
        motor_samples = np.bincount(self.motors, weights=self.seen, minlength=len(BASE))

        # Try the calibrated floor first. Extrapolate at most one level beyond observed peaks.
        reachable = np.zeros(len(self.motors), dtype=bool)
        for motor in range(len(BASE)):
            indices = np.flatnonzero(self.motors == motor)
            tried = np.flatnonzero(self.seen[indices])
            last = tried[-1] + 1 if tried.size else 0
            reachable[indices[:last + 1]] = True
        available = feasible & reachable & (self.cooldown == 0)
        if not available.any():
            available = feasible & reachable
        candidates = np.flatnonzero(available)
        if not candidates.size:
            return None
        useful = candidates[costs[candidates] < score(state) - MIN_PREDICTED_GAIN]
        if useful.size:
            index = useful[np.argmin(costs[useful])]
        else:
            order = np.lexsort((costs[candidates], self.peaks[candidates],
                                motor_samples[self.motors[candidates]], self.seen[candidates]))
            index = candidates[order[0]]
        self.cooldown = np.maximum(0, self.cooldown - 1)
        return int(index), features[index], prediction[index]

    def update(self, index, features, before, after):
        motor = self.motors[index]
        self.seen[index] += 1
        self.previous_change = response = after - before
        covariance = self.covariance[motor]
        cross = covariance @ features
        denominator = 0.15 + features @ cross
        self.slopes[motor] += np.outer(cross / denominator, response - features @ self.slopes[motor])
        self.covariance[motor] += 0.004 * np.eye(len(features)) - np.outer(cross, cross) / denominator
        if score(after) >= score(before) or np.linalg.norm(response) < 0.05:
            weaker = (self.motors == motor) & (self.peaks <= self.peaks[index])
            self.cooldown[weaker] = 2


def settled_baseline(rig, *, deadline, dwell, drift_mm, drift_deg, pos_tol, tilt_tol):
    while True:
        window = []
        rig.hold(BASE, "return", duration=dwell, deadline=deadline, settle_timeout=60,
                 decrement_rate=RETURN_RATE_KGF_S, settle_gap=0.15,
                 axial_pose=True, local_normal=GREEN, window=window)
        if len(window) < 6:
            rig.report("Too few pose samples in the baseline window. Waiting for another window.")
            continue
        early, late = (pose_estimate(chunk) for chunk in np.array_split(window, 3)[::2])
        estimate = pose_estimate(window)
        drift = (float(np.linalg.norm(late[0] - early[0])), float(axial_angle(late[1], early[1])))
        rig.report(f"  Baseline drift {drift[0]:.2f} mm, {drift[1]:.2f}°")
        stable = drift[0] <= drift_mm and drift[1] <= drift_deg
        verified = stable and all(
            mm <= pos_tol and deg <= tilt_tol
            for mm, deg in map(errors, (early, estimate, late))
        )
        rig.log(dict(kind="aprh_window", cycle=rig.cycle, samples=len(window),
                     position_mm=estimate[0].tolist(), normal=estimate[1].tolist(),
                     drift_mm=drift[0], drift_deg=drift[1], stable=stable, verified=verified))
        if stable:
            return estimate, verified


def home(rig, *, library, max_seconds, max_pulses, pulse_hold, dwell, pos_tol, tilt_tol,
         drift_mm, drift_deg):
    policy = PulsePolicy(library)
    deadline = time.monotonic() + max_seconds
    baseline_confirmed = False
    rig.log(dict(kind="aprh_config", library=library, max_seconds=max_seconds, max_pulses=max_pulses,
                 pulse_hold_s=pulse_hold, dwell_s=dwell, pos_tol_mm=pos_tol, tilt_tol_deg=tilt_tol,
                 drift_mm=drift_mm, drift_deg=drift_deg, return_rate_kgf_s=RETURN_RATE_KGF_S))

    def release():
        nonlocal baseline_confirmed
        estimate, verified = settled_baseline(rig, deadline=deadline, dwell=dwell,
                                              drift_mm=drift_mm, drift_deg=drift_deg,
                                              pos_tol=pos_tol, tilt_tol=tilt_tol)
        baseline_confirmed = True
        mm, deg = errors(estimate)
        rig.report(f"Baseline | horizontal {mm:.2f} mm | green-axis tilt {deg:.2f}°")
        return estimate, verified

    try:
        estimate, verified = release()
        for pulse_count in range(max_pulses + 1):
            if verified:
                mm, deg = errors(estimate)
                rig.log(dict(kind="result", reason="Home verified at baseline", pulses=pulse_count,
                             position_mm=mm, tilt_deg=deg))
                rig.report(f"Home verified at 0.10 kgf after {pulse_count} pulse(s).")
                return
            if pulse_count == max_pulses:
                break
            state = state_vector(estimate, pos_tol, tilt_tol)
            offsets = policy.peaks - BASE[policy.motors]
            return_time = offsets / RETURN_RATE_KGF_S + dwell + 1.0
            pulse_time = offsets / INCREMENT_KGF_S + pulse_hold
            choice = policy.choose(state, time.monotonic() + return_time + pulse_time < deadline)
            if choice is None:
                break
            index, features, predicted = choice
            motor, peak = library[index]
            rig.cycle = pulse_count + 1
            target = BASE.copy()
            target[motor] = peak
            rig.report(f"Pulse {rig.cycle}/{max_pulses} | m{motor} to {peak:.2f} kgf | "
                       f"predicted score {score(state + predicted):.2f} from {score(state):.2f}")
            rig.log(dict(kind="aprh_pulse", cycle=rig.cycle, motor=motor, peak_kgf=peak,
                         state=state.tolist(), predicted_change=predicted.tolist()))
            baseline_confirmed = False
            try:
                loaded, _ = rig.hold(target, "pulse", duration=pulse_hold,
                                     deadline=deadline - return_time[index],
                                     settle_timeout=float(pulse_time[index] + 5), pose_timeout=2.0,
                                     settle_gap=0.15, axial_pose=True, local_normal=GREEN)
            except (SettleTimeout, TimeoutError) as error:
                rig.report(f"{error}. Releasing this pulse without updating the model.")
                rig.log(dict(kind="aprh_incomplete_pulse", cycle=rig.cycle, reason=str(error)))
                estimate, verified = release()
                policy.previous_change.fill(0)
                policy.cooldown[index] = 2
                continue
            estimate, verified = release()
            after = state_vector(estimate, pos_tol, tilt_tol)
            policy.update(index, features, state, after)
            rig.log(dict(kind="aprh_response", cycle=rig.cycle, motor=motor, peak_kgf=peak,
                         loaded_pose=loaded.tolist(), released_change=(after - state).tolist(),
                         before_score=float(score(state)), after_score=float(score(after))))
        mm, deg = errors(estimate)
        raise RuntimeError(f"APRH budget reached at baseline after {rig.cycle} pulses "
                           f"({mm:.2f} mm, {deg:.2f}°).")
    except TimeoutError as error:
        raise RuntimeError(str(error)) from error
    except KeyboardInterrupt:
        raise RuntimeError("Interrupted by operator") from None
    finally:
        if not baseline_confirmed:
            rig.report("Attempting baseline return before controller shutdown.")
            try:
                rig.hold(BASE, "return", duration=0.3, settle_timeout=10,
                         decrement_rate=RETURN_RATE_KGF_S, settle_gap=0.15)
                rig.report("Baseline restored at 0.10 kgf.")
            except (RuntimeError, TimeoutError, KeyboardInterrupt) as error:
                rig.report(f"Baseline return could not be verified: {error}. Shutting down controller.")
                rig.log(dict(kind="aprh_return_unverified", cycle=rig.cycle, reason=str(error)))


@click.command()
@click.option("--config", type=click.Path(path_type=Path, exists=True), default=HERE.parents[1] / "pins.json")
@click.option("--data", type=click.Path(path_type=Path), default=DATA)
@click.option("--bounds", type=(click.IntRange(0, 5), float, float), multiple=True,
              metavar="MOTOR LOW HIGH", help="Absolute peak bounds in kgf. Repeat per motor.")
@click.option("--levels", type=click.IntRange(2, 12), default=3, show_default=True)
@click.option("--max-pulses", type=click.IntRange(1), default=12, show_default=True)
@click.option("--max-seconds", type=click.FloatRange(min=0, min_open=True), default=60.0, show_default=True)
@click.option("--pulse-hold", type=click.FloatRange(min=0, min_open=True), default=0.6, show_default=True)
@click.option("--dwell", type=click.FloatRange(min=0, min_open=True), default=1.5, show_default=True)
@click.option("--pos-tol", type=click.FloatRange(min=0, min_open=True), default=5.0, show_default=True, help="mm")
@click.option("--tilt-tol", type=click.FloatRange(0, 90, min_open=True), default=8.0, show_default=True, help="degrees")
@click.option("--drift-mm", type=click.FloatRange(min=0, min_open=True), default=1.0, show_default=True)
@click.option("--drift-deg", type=click.FloatRange(min=0, min_open=True), default=1.0, show_default=True)
@click.option("--list-pulses", is_flag=True, help="Print the available peak tensions without opening hardware.")
def main(bounds, levels, config, data, list_pulses, **settings):
    """Home horizontal tip position and green-axis tilt with adaptive tendon pulses."""
    if not np.isfinite(list(settings.values())).all():
        raise click.UsageError("Timing and tolerance settings must be finite.")
    library = make_library(bounds, levels)
    for motor in range(len(BASE)):
        click.echo(f"m{motor}: " + ", ".join(f"{peak:.3f}" for i, peak in library if i == motor) + " kgf")
    if list_pulses:
        return
    actions = np.array([(peak - BASE[motor]) * np.eye(len(BASE))[motor] for motor, peak in library])
    data.mkdir(parents=True, exist_ok=True)
    run_on_hardware(lambda rig: home(rig, library=library, **settings), actions=actions, mode="aprh",
                    data=data, config=config, seed=0, world_translation=True, force_cap=FORCE_CUTOFF_KGF)


if __name__ == "__main__":
    main()
