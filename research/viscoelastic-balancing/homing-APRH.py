"""Adaptive Pulse–Release Homing on SpiRob using baseline-to-baseline tip motion."""

import json
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from zipfile import BadZipFile

import click
import numpy as np
from scipy.spatial.transform import Rotation

from homing import BASE, DATA, HERE, INCREMENT_KGF_S, SettleTimeout, run_on_hardware

LOCAL_AXIS = (0, 0, 1)
TARGET_AXIS = np.array([0.0, 0.0, 1.0])
# Assumes rig samples are tip-minus-base in world axes, in mm.
TARGET_POSITION_MM = np.array([0.0, 0.0, -300.0])
STATE_DIM = 5
FORCE_CUTOFF_KGF = 0.80
MAX_PEAK_KGF = 0.70
RETURN_RATE_KGF_S = 0.20
DEFAULT_BOUNDS_KGF = (0.30, 0.60)
MIN_PREDICTED_GAIN = 0.05
TRAIN_REPEATS = 2


PAGE = b"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpiRob APRH</title>
<script defer src="https://cdn.plot.ly/plotly-4.1.1.min.js"></script>
<style>
body { max-width: 960px; margin: 2rem auto; padding: 0 1rem; font: 16px system-ui; color: #18243b; }
h1 { font-size: 1.5rem; }
#status { min-height: 1.5em; }
.chart { height: 290px; }
</style>
<h1>SpiRob APRH</h1>
<p id="status" role="status">Waiting for baseline measurements</p>
<div class="chart" id="position"></div>
<div class="chart" id="distance"></div>
<div class="chart" id="tilt"></div>
<script>
async function refresh() {
  const status = document.getElementById('status');
  try {
    const response = await fetch('/samples', {cache: 'no-store'});
    if (!response.ok) throw new Error('Monitor disconnected');
    const samples = await response.json();
    const latest = samples.at(-1);
    if (latest) {
      status.textContent = 'Baseline after pulse ' + latest.cycle +
        ' | Drift ' + latest.drift_mm.toFixed(2) + ' mm / ' +
        latest.drift_deg.toFixed(2) + ' deg';
    }
    if (!window.Plotly) throw new Error('Plotly could not load from cdn.plot.ly');
    const cycles = samples.map(sample => sample.cycle);
    for (const [id, title, metric, tolerance] of [
      ['position', 'XY error (mm)', 'position_mm', 'pos_tol'],
      ['distance', 'Z separation error (mm)', 'distance_error_mm', 'pos_tol'],
      ['tilt', 'Z-axis tilt (deg)', 'tilt_deg', 'tilt_tol']
    ]) {
      await Plotly.react(id, [
        {x: cycles, y: samples.map(s => s[metric]), name: 'Measured', mode: 'lines+markers'},
        {x: cycles, y: samples.map(s => s[tolerance]), name: 'Tolerance',
         mode: 'lines', line: {dash: 'dash', color: '#687287'}}
      ], {
        xaxis: {title: {text: 'Completed pulse'}}, yaxis: {title: {text: title}, rangemode: 'tozero'},
        margin: {l: 66, r: 20, t: 15, b: 65}, uirevision: id,
        legend: {orientation: 'h'}
      }, {responsive: true, displaylogo: false});
    }
  } catch (error) {
    status.textContent = error.message;
  }
  setTimeout(refresh, 1000);
}
window.addEventListener('load', refresh);
</script>
</html>
"""


@contextmanager
def serve_monitor(port=8765):
    # The complete session is in the experiment log.
    samples = deque(maxlen=300)
    lock = Lock()

    def record(sample):
        with lock:
            samples.append(sample)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                content_type, body = "text/html; charset=utf-8", PAGE
            elif self.path == "/samples":
                with lock:
                    snapshot = list(samples)
                content_type, body = "application/json", json.dumps(snapshot).encode()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("0.0.0.0", port), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield record, server.server_port
        finally:
            server.shutdown()
            thread.join()


def make_library(bounds, levels):
    peaks = np.tile(np.linspace(*DEFAULT_BOUNDS_KGF, levels), (len(BASE), 1))
    seen = set()
    for motor, low, high in bounds:
        if motor in seen:
            raise click.UsageError(f"Specify --bounds once for motor {motor}.")
        if (
            not np.isfinite([low, high]).all()
            or not BASE[motor] < low <= high <= MAX_PEAK_KGF
        ):
            raise click.UsageError(
                f"Motor {motor} bounds must satisfy 0.10 < LOW <= HIGH <= 0.70 kgf."
            )
        peaks[motor] = np.linspace(low, high, levels)
        seen.add(motor)
    return [
        (motor, float(peak))
        for motor, row in enumerate(peaks)
        for peak in np.unique(row)
    ]


def pose_estimate(samples):
    """Fit the mean local Z-axis without averaging opposite planar-marker signs."""
    samples = np.asarray(samples)
    normals = Rotation.from_quat(samples[:, 3:]).apply(LOCAL_AXIS)
    _, eigenvectors = np.linalg.eigh(normals.T @ normals)
    axis = eigenvectors[:, -1]
    if axis[2] < 0:
        axis = -axis
    return samples[:, :3].mean(axis=0), axis


def axial_angle(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), abs(a @ b)))


def errors(estimate):
    position, axial = estimate
    offset = position - TARGET_POSITION_MM
    return (
        float(np.linalg.norm(offset[:2])),
        float(abs(offset[2])),
        float(axial_angle(axial, TARGET_AXIS)),
    )


def state_vector(estimate, pos_tol, tilt_tol):
    position, axial = estimate
    tilt = axial[:2].copy()
    length = np.linalg.norm(tilt)
    if length > 0:
        tilt = tilt * (axial_angle(axial, TARGET_AXIS) / length)
    # return np.r_[(position - TARGET_POSITION_MM) / pos_tol, tilt / tilt_tol]
    offset = position - TARGET_POSITION_MM
    offset[2] = 0.0
    return np.r_[offset / pos_tol, tilt / tilt_tol]


def score(state):
    position = np.linalg.norm(state[..., :2], axis=-1)
    tilt = np.linalg.norm(state[..., 3:], axis=-1)
    return np.maximum(position, tilt) + 0.1 * np.hypot(position, tilt)


class PulsePolicy:
    """Fit one amplitude-dependent local response per pull direction."""

    def __init__(self, library):
        self.motors, self.peaks = map(np.asarray, zip(*library))
        self.slopes = np.zeros((len(BASE), 1 + 2 * STATE_DIM, STATE_DIM))
        self.covariance = np.tile(
            np.diag([2.0] + [0.12] * (2 * STATE_DIM)), (len(BASE), 1, 1)
        )
        self.seen = np.zeros(len(library), dtype=int)
        self.cooldown = np.zeros(len(library), dtype=int)
        self.previous_change = np.zeros(STATE_DIM)

    def save(self, path, protocol):
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez(
                    stream,
                    version=2,
                    motors=self.motors,
                    peaks=self.peaks,
                    protocol=protocol,
                    slopes=self.slopes,
                    covariance=self.covariance,
                )
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def load(self, path, protocol):
        with np.load(path, allow_pickle=False) as model:
            if (
                not np.array_equal(model["version"], 2)
                or not np.array_equal(model["motors"], self.motors)
                or not np.array_equal(model["peaks"], self.peaks)
                or not np.array_equal(model["protocol"], protocol)
            ):
                raise ValueError(
                    "Model uses a different version, pulse library, or measurement protocol"
                )
            slopes, covariance = model["slopes"], model["covariance"]
        if (
            slopes.shape != self.slopes.shape
            or covariance.shape != self.covariance.shape
            or slopes.dtype.kind != "f"
            or covariance.dtype.kind != "f"
            or not np.isfinite(slopes).all()
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.swapaxes(-1, -2))
            or np.any(np.linalg.eigvalsh(covariance) <= 0)
        ):
            raise ValueError("Invalid model coefficients or covariance")
        self.slopes, self.covariance = slopes, covariance
        self.seen.fill(TRAIN_REPEATS)

    def choose(self, state, feasible, *, train=False):
        context = np.r_[1.0, np.tanh(state / 2), np.tanh(self.previous_change / 2)]
        features = ((self.peaks - BASE[self.motors]) / 0.25)[:, None] * context
        prediction = np.einsum("ij,ijk->ik", features, self.slopes[self.motors])
        costs = (
            score(state + prediction) + 0.04 * (self.peaks - BASE[self.motors]) / 0.25
        )
        motor_samples = np.bincount(self.motors, weights=self.seen, minlength=len(BASE))

        # Repeat each peak before using its response to open the next level.
        reachable = np.zeros(len(self.motors), dtype=bool)
        for motor in range(len(BASE)):
            indices = np.flatnonzero(self.motors == motor)
            repeated = np.flatnonzero(self.seen[indices] >= TRAIN_REPEATS)
            last = repeated[-1] + 1 if repeated.size else 0
            reachable[indices[: last + 1]] = True
        eligible = feasible & reachable
        if train:
            eligible &= self.seen < TRAIN_REPEATS
        available = eligible & (self.cooldown == 0)
        if not available.any():
            available = eligible
        candidates = np.flatnonzero(available)
        if not candidates.size:
            return None
        useful = candidates[costs[candidates] < score(state) - MIN_PREDICTED_GAIN]
        if useful.size and not train:
            index = useful[np.argmin(costs[useful])]
        else:
            order = np.lexsort(
                (
                    costs[candidates],
                    self.peaks[candidates],
                    motor_samples[self.motors[candidates]],
                    self.seen[candidates],
                )
            )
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
        self.slopes[motor] += np.outer(
            cross / denominator, response - features @ self.slopes[motor]
        )
        self.covariance[motor] += (
            0.004 * np.eye(len(features)) - np.outer(cross, cross) / denominator
        )
        if score(after) >= score(before) or np.linalg.norm(response) < 0.05:
            weaker = (self.motors == motor) & (self.peaks <= self.peaks[index])
            self.cooldown[weaker] = 2


def settled_baseline(
    rig, *, deadline, dwell, drift_mm, drift_deg, pos_tol, tilt_tol, publish=None
):
    while True:
        window = []
        rig.hold(
            BASE,
            "return",
            duration=dwell,
            deadline=deadline,
            settle_timeout=60,
            decrement_rate=RETURN_RATE_KGF_S,
            settle_gap=0.15,
            axial_pose=True,
            local_normal=LOCAL_AXIS,
            window=window,
        )
        if len(window) < 6:
            rig.report(
                "Too few pose samples in the baseline window. Waiting for another window."
            )
            continue
        early, late = (pose_estimate(chunk) for chunk in np.array_split(window, 3)[::2])
        estimate = pose_estimate(window)
        drift = (
            float(np.linalg.norm(late[0] - early[0])),
            float(axial_angle(late[1], early[1])),
        )
        rig.report(f"  Baseline drift {drift[0]:.2f} mm, {drift[1]:.2f}°")
        stable = drift[0] <= drift_mm and drift[1] <= drift_deg
        verified = stable and all(
            mm <= pos_tol and deg <= tilt_tol
            for mm, distance, deg in map(errors, (early, estimate, late))
        )
        rig.log(
            dict(
                kind="aprh_window",
                cycle=rig.cycle,
                samples=len(window),
                position_mm=estimate[0].tolist(),
                normal=estimate[1].tolist(),
                drift_mm=drift[0],
                drift_deg=drift[1],
                stable=stable,
                verified=verified,
            )
        )
        if stable:
            if publish is not None:
                mm, distance, deg = errors(estimate)
                publish(
                    dict(
                        cycle=rig.cycle,
                        position_mm=mm,
                        distance_error_mm=distance,
                        tilt_deg=deg,
                        pos_tol=pos_tol,
                        tilt_tol=tilt_tol,
                        drift_mm=drift[0],
                        drift_deg=drift[1],
                    )
                )
            return estimate, verified


def home(
    rig,
    *,
    library,
    max_seconds,
    max_pulses,
    pulse_hold,
    dwell,
    pos_tol,
    tilt_tol,
    drift_mm,
    drift_deg,
    policy=None,
    train=False,
    publish=None,
):
    if policy is None:
        policy = PulsePolicy(library)
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    baseline_confirmed = False
    rig.log(
        dict(
            kind="aprh_config",
            library=library,
            max_seconds=max_seconds,
            max_pulses=max_pulses,
            pulse_hold_s=pulse_hold,
            dwell_s=dwell,
            pos_tol_mm=pos_tol,
            tilt_tol_deg=tilt_tol,
            target_position_mm=TARGET_POSITION_MM.tolist(),
            drift_mm=drift_mm,
            drift_deg=drift_deg,
            return_rate_kgf_s=RETURN_RATE_KGF_S,
            train=train,
        )
    )

    def release():
        nonlocal baseline_confirmed
        estimate, verified = settled_baseline(
            rig,
            deadline=deadline,
            dwell=dwell,
            drift_mm=drift_mm,
            drift_deg=drift_deg,
            pos_tol=pos_tol,
            tilt_tol=tilt_tol,
            publish=publish,
        )
        baseline_confirmed = True
        mm, distance, deg = errors(estimate)
        rig.report(
            f"Baseline | XY {mm:.2f} mm | Z distance error {distance:.2f} mm | Z-axis tilt {deg:.2f}°"
        )
        return estimate, verified

    try:
        estimate, verified = release()
        for pulse_count in count():
            if train and np.all(policy.seen >= TRAIN_REPEATS):
                rig.log(
                    dict(
                        kind="result",
                        reason="Training coverage complete",
                        pulses=pulse_count,
                        samples=policy.seen.tolist(),
                    )
                )
                return
            if verified and not train:
                mm, distance, deg = errors(estimate)
                rig.log(
                    dict(
                        kind="result",
                        reason="Home verified at baseline",
                        pulses=pulse_count,
                        position_mm=mm,
                        distance_error_mm=distance,
                        tilt_deg=deg,
                    )
                )
                rig.report(f"Home verified at 0.10 kgf after {pulse_count} pulse(s).")
                return
            if pulse_count == max_pulses:
                break
            state = state_vector(estimate, pos_tol, tilt_tol)
            offsets = policy.peaks - BASE[policy.motors]
            return_time = offsets / RETURN_RATE_KGF_S + dwell + 1.0
            pulse_time = offsets / INCREMENT_KGF_S + pulse_hold
            feasible = (
                np.ones(len(library), dtype=bool)
                if deadline is None
                else time.monotonic() + return_time + pulse_time < deadline
            )
            choice = policy.choose(state, feasible, train=train)
            if choice is None:
                break
            index, features, predicted = choice
            motor, peak = library[index]
            rig.cycle = pulse_count + 1
            target = BASE.copy()
            target[motor] = peak
            progress = (
                str(rig.cycle) if max_pulses is None else f"{rig.cycle}/{max_pulses}"
            )
            rig.report(
                f"Pulse {progress} | m{motor} to {peak:.2f} kgf | "
                f"predicted score {score(state + predicted):.2f} from {score(state):.2f}"
            )
            rig.log(
                dict(
                    kind="aprh_pulse",
                    cycle=rig.cycle,
                    motor=motor,
                    peak_kgf=peak,
                    state=state.tolist(),
                    predicted_change=predicted.tolist(),
                )
            )
            baseline_confirmed = False
            try:
                loaded, _ = rig.hold(
                    target,
                    "pulse",
                    duration=pulse_hold,
                    deadline=None
                    if deadline is None
                    else deadline - return_time[index],
                    settle_timeout=float(pulse_time[index] + 5),
                    pose_timeout=2.0,
                    settle_gap=0.15,
                    axial_pose=True,
                    local_normal=LOCAL_AXIS,
                )
            except (SettleTimeout, TimeoutError) as error:
                rig.report(f"{error}. Releasing this pulse without updating the model.")
                rig.log(
                    dict(
                        kind="aprh_incomplete_pulse", cycle=rig.cycle, reason=str(error)
                    )
                )
                estimate, verified = release()
                policy.previous_change.fill(0)
                policy.cooldown[index] = 2
                continue
            estimate, verified = release()
            after = state_vector(estimate, pos_tol, tilt_tol)
            policy.update(index, features, state, after)
            rig.log(
                dict(
                    kind="aprh_response",
                    cycle=rig.cycle,
                    motor=motor,
                    peak_kgf=peak,
                    loaded_pose=loaded.tolist(),
                    released_change=(after - state).tolist(),
                    before_score=float(score(state)),
                    after_score=float(score(after)),
                )
            )
        mm, distance, deg = errors(estimate)
        if train:
            completed = np.count_nonzero(policy.seen >= TRAIN_REPEATS)
            raise RuntimeError(
                f"Training budget reached at baseline with {completed}/{len(library)} "
                "pulse settings fully sampled. Model not saved."
            )
        raise RuntimeError(
            f"APRH budget reached at baseline after {rig.cycle} pulses "
            f"(XY {mm:.2f} mm, Z distance error {distance:.2f} mm, tilt {deg:.2f}°)."
        )
    except TimeoutError as error:
        raise RuntimeError(str(error)) from error
    except KeyboardInterrupt:
        raise RuntimeError("Interrupted by operator") from None
    finally:
        if not baseline_confirmed:
            rig.report("Attempting baseline return before controller shutdown.")
            try:
                rig.hold(
                    BASE,
                    "return",
                    duration=0.3,
                    settle_timeout=10,
                    decrement_rate=RETURN_RATE_KGF_S,
                    settle_gap=0.15,
                )
                rig.report("Baseline restored at 0.10 kgf.")
            except (RuntimeError, TimeoutError, KeyboardInterrupt) as error:
                rig.report(
                    f"Baseline return could not be verified: {error}. Shutting down controller."
                )
                rig.log(
                    dict(
                        kind="aprh_return_unverified",
                        cycle=rig.cycle,
                        reason=str(error),
                    )
                )


@click.command()
@click.option(
    "--config",
    type=click.Path(path_type=Path, exists=True),
    default=HERE.parents[1] / "pins.json",
)
@click.option("--data", type=click.Path(path_type=Path), default=DATA)
@click.option(
    "--bounds",
    type=(click.IntRange(0, 5), float, float),
    multiple=True,
    metavar="MOTOR LOW HIGH",
    help="Absolute peak bounds in kgf. Repeat per motor.",
)
@click.option("--levels", type=click.IntRange(2, 12), default=3, show_default=True)
@click.option(
    "--max-pulses",
    type=click.IntRange(1),
    help="Pulse budget. Defaults to 40 for homing or twice the training sample target.",
)
@click.option(
    "--max-seconds",
    type=click.FloatRange(min=0, min_open=True),
    help="Time budget in seconds. Defaults to 360 for homing or 900 for training.",
)
@click.option(
    "--pulse-hold",
    type=click.FloatRange(min=0, min_open=True),
    default=0.6,
    show_default=True,
)
@click.option(
    "--dwell",
    type=click.FloatRange(min=0, min_open=True),
    default=1.5,
    show_default=True,
)
@click.option(
    "--pos-tol",
    type=click.FloatRange(min=0, min_open=True),
    default=5.0,
    show_default=True,
    help="mm",
)
@click.option(
    "--tilt-tol",
    type=click.FloatRange(0, 90, min_open=True),
    default=8.0,
    show_default=True,
    help="degrees",
)
@click.option(
    "--drift-mm",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
)
@click.option(
    "--drift-deg",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
)
@click.option(
    "--list-pulses",
    is_flag=True,
    help="Print the available peak tensions without opening hardware.",
)
@click.option(
    "--train",
    is_flag=True,
    help="Collect two released responses per pulse setting and save aprh_model_z_axis.npz.",
)
@click.option(
    "--monitor",
    is_flag=True,
    help="Home without a pulse or time budget and serve Plotly on loopback port 8765.",
)
def main(
    bounds,
    levels,
    config,
    data,
    list_pulses,
    train,
    monitor,
    max_pulses,
    max_seconds,
    **settings,
):
    """Home XY tip position, Z separation and Z-axis tilt with adaptive tendon pulses."""
    if not np.isfinite(list(settings.values())).all():
        raise click.UsageError("Timing and tolerance settings must be finite.")
    library = make_library(bounds, levels)
    for motor in range(len(BASE)):
        click.echo(
            f"m{motor}: "
            + ", ".join(f"{peak:.3f}" for i, peak in library if i == motor)
            + " kgf"
        )
    if list_pulses:
        return
    if monitor and (train or max_pulses is not None or max_seconds is not None):
        raise click.UsageError(
            "--monitor is for unbounded homing and cannot be combined with --train or budget options."
        )
    if max_seconds is not None and not np.isfinite(max_seconds):
        raise click.UsageError("Time budget must be finite.")
    samples = TRAIN_REPEATS * len(library)
    if train and max_pulses is not None and max_pulses < samples:
        raise click.UsageError(
            f"Training this pulse library requires at least {samples} pulses."
        )
    settings["max_pulses"] = (
        None if monitor else max_pulses or (2 * samples if train else 40)
    )
    settings["max_seconds"] = (
        None if monitor else max_seconds or (900.0 if train else 360.0)
    )
    model_path = data / "aprh_model_z_axis.npz"
    protocol = [
        settings[key]
        for key in (
            "pulse_hold",
            "dwell",
            "pos_tol",
            "tilt_tol",
            "drift_mm",
            "drift_deg",
        )
    ] + TARGET_POSITION_MM.tolist()
    policy = PulsePolicy(library)
    if not train and model_path.exists():
        try:
            policy.load(model_path, protocol)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
            raise click.ClickException(f"Cannot load {model_path}: {error}") from error
        click.echo(f"Loaded APRH model from {model_path}")
    elif not train:
        click.echo("No saved APRH model. Starting with zero predicted responses.")

    def run(rig):
        home(
            rig,
            library=library,
            policy=policy,
            train=train,
            publish=publish,
            **settings,
        )
        if train:
            try:
                policy.save(model_path, protocol)
            except OSError as error:
                raise RuntimeError(f"Could not save APRH model: {error}") from error
            rig.report(f"Saved APRH model to {model_path}")

    actions = np.array(
        [(peak - BASE[motor]) * np.eye(len(BASE))[motor] for motor, peak in library]
    )
    data.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        publish = None
        if monitor:
            try:
                publish, port = stack.enter_context(serve_monitor())
            except OSError as error:
                raise click.ClickException(
                    f"Cannot start APRH monitor: {error}"
                ) from error
            click.echo(
                f"Monitor on http://127.0.0.1:{port} (forward this port over SSH for remote access)."
            )
        run_on_hardware(
            run,
            actions=actions,
            mode="aprh-train" if train else "aprh",
            data=data,
            config=config,
            seed=0,
            world_translation=True,
            force_cap=FORCE_CUTOFF_KGF,
            preserve_sigint=monitor,
        )


if __name__ == "__main__":
    main()
