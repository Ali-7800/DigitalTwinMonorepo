# Rigid-link SpiRob

Force-controlled rigid-link simulation with modular equilibrium elasticity,
viscoelastic memory, and optional plasticity. Newton articulated and overdamped motion
remain separate backends. Existing fitted results in `output/` remain in place.

## Setup

```sh
source .venv/bin/activate
uv pip install --python .venv/bin/python -r requirements.txt
python run.py --help
```

The CLIs use **Click**. `--config` defaults to `configs/`, which loads
`configs/default.json`. Supply a JSON file or another directory containing
`default.json`. Explicit CLI options override that configuration. Relative paths
inside a configuration resolve against the JSON file's directory.

New Newton configurations use `solver.integration: "implicit"`: Newton
Featherstone dynamics with implicit spring and damping forces. This fixes the
strong timestep dependence of the previous XPBD joint drives without changing
the material parameters or adding damping. Use `--integration xpbd_legacy` or
`configs/newton-xpbd-legacy.json` for the original solver. Historical JSON files
without an integration setting, and legacy Python calls without that argument,
retain XPBD so fitted replay remains reproducible. Saved new runs and fits
record the selected integrator. An old XPBD calibration needs checking before
using its parameters with corrected dynamics.

## Simulate and replay

```sh
python run.py
python run.py --config configs/maxwell.json --duration 2
python run.py --config configs/fractional.json
python run.py --config configs/newton-plastic.json
python run.py --config configs/overdamped.json --cycles 3
python run.py -C maxwell --branch-stiffness 100000 200000 --relaxation-time .1 1
python run.py --input forces.csv
python run.py --config path/to/fit.json --output output/my-replay
```

A historical `fit.json`, `best.json`, `config.json`, or Newton fitter
`configuration.json` can be loaded directly. Its formulation, substeps, geometry,
and advanced mechanical parameters are retained. Legacy rotational fit files
also supply the recorded input path. The Newton fit format can contain many
trials, so select the replay input explicitly with `--input`.

A Newton run writes `<law>.csv`, `<law>.json`, and response/shape plots with the
historical column layout. An overdamped run writes `overdamped.csv`,
`overdamped.json`, and its hysteresis plot. Every run also writes the effective
versioned `<prefix>_config.json`, plus these diagnostic files by default:

- `<prefix>_states.npz`: full arrays for posture and internal histories.
- `<prefix>_joint_states.csv`: one explicit row per frame and moving joint.
- `<prefix>_branch_states.csv`: one row per frame, Maxwell branch, and joint.

Use `--no-states` to omit diagnostics. `--video` records them and renders a video.
The default measured geometry is [the asset CSV](assets/taper_arm_geometry_joint.csv).

## Material combinations

| Backend | Equilibrium response | Viscoelasticity | Plasticity |
| --- | --- | --- | --- |
| Newton | Joint drives from effective Young's modulus and geometry | None/linear, generalized Maxwell, truncated fractional Kelvin–Voigt | None or `angular` (D6 joint coordinates) |
| Overdamped | Rotational material response with the historical local tangent | None, Maxwell spectrum, fractional SLS spectrum | None or the fitted `rotational` law |

The new Newton angular plasticity adapter is a separate formulation; do not
transfer parameters calibrated for the overdamped SO(3) law into it. Unsupported
combinations fail explicitly. Fractional Kelvin–Voigt and fractional SLS are also
separate laws. Equilibrium stiffness is supplied once: Newton joint drives own
it in the Newton backend, while the overdamped material supplies it to the force
balance. Joint stops remain referenced to physical bend independently of the
plastic reference.

## Extra damping controls

The existing values remain the defaults. All three settings can be changed in
JSON under `solver`, or overridden through Click on `run.py` and `fit.py`:

| Backend | Configuration key / CLI flag | Default | Meaning |
| --- | --- | --- | --- |
| Newton | `velocity_annealing_rate_s_inv` / `--annealing-rate` | 10.0 | Applies `exp(-rate * dt)` to velocity each substep; articulated velocities are synchronized with body velocities |
| Newton | `joint_damping` / `--joint-damping` | 0.15 | Newton rotational joint-drive `target_kd` coefficient |
| Overdamped | `damping_time_s` / `--damping-time-s` | 0.08 s | Extra dashpot time; its nominal coefficient is joint stiffness times this time |

Values must be finite and nonnegative; **zero disables the specified extra
term**. The overdamped zero limit retains its local spring/history tangent and
does not restore inertia. Maxwell/plastic/frictional dissipation and numerical
solver effects can remain even when all extra terms are zero.

```sh
python run.py --config configs/maxwell.json --annealing-rate 0 --joint-damping 0
python run.py --config path/to/fit.json --damping-time-s 0.008 --output output/reduced-damping
python run.py --config configs/overdamped-no-extra-damping.json
python fit.py --config configs/overdamped.json --input path/to/run --damping-time-s 0
```

Saved run/fit metadata records the values actually applied; reloading a saved
zero preserves zero. Old fit files without the new keys retain the original
defaults. Older versioned files with `plasticity.damping_time_s` are normalized
to `solver.damping_time_s`. A legacy joint-material warm start cannot overwrite
the damping condition chosen for the new fit. Damping stays fixed within a
material-parameter fit unless a dedicated experiment varies it.

The reproducible sensitivity protocol is
`experiments/damping_sensitivity_plan.json`. It uses frozen-parameter replays,
finer timesteps, and equal-budget refits with separate validation data:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.damping_sensitivity \
  --output output/my-damping-study --workers 6
python -m experiments.analyze_damping_sensitivity output/my-damping-study
```

Use a new output directory. The study preserves original outputs, records all
candidate failures and optimizer histories, and emits CSVs, figures, fitted
configurations, and a report. See `docs/damping-sensitivity.md` for the current
study and interpretation.

The corrected Newton convergence/damping study adds a timestep ladder, analytic
spring–damper checks, longer zero-damping recovery, exact baseline replays, and
short refits against a corrected synthetic target:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.newton_convergence \
  --output output/my-newton-study --workers 6
python -m experiments.newton_convergence_report output/my-newton-study
```

See `docs/newton-integration.md` for the equations, compatibility behavior, and
scope of validation. The earlier XPBD sensitivity study remains the baseline.

## Calibrate

```sh
python fit.py --config configs/maxwell.json --input path/to/cycle_001.csv \
  --device cpu --workers 1 --generations 20
python fit.py --config configs/fractional.json --input path/to/run
python fit.py --config configs/overdamped.json --input path/to/run \
  --generations 12 --workers 4
```

Maxwell and fractional fitting share replay, optimization, device workers, and
reporting. The preserved Newton calibration fits one Maxwell branch or one
fractional Kelvin–Voigt springpot with a two-second history; unsupported search
configurations fail explicitly. Simulation still supports multiple Maxwell
branches. The rotational fitter retains its coupled rotational formulation. `fit.initial` and `fit.bounds` in a Newton configuration are expressed
in physical parameter units (not logarithms). Standard search options can be set
in the `fit` object or overridden on the CLI. The case-specific rotational
search flags remain in `solvers/fit_rotational.py` and are accepted by `fit.py`;
`python -m solvers.fit_rotational --help` lists those research options.
Fitting calls the shared simulation modules and carries material history across
cycle boundaries; independent trials reset it.

## Video

```sh
python animate.py --config path/to/fit.json --output output/my-video --speed 6
# Or simulate and render together:
python run.py --config configs/overdamped.json --video --speed 4
```

FFmpeg must be on `PATH`. The dashboard shows 3D posture, a side view, simulated
and registered measured tip frames, recoverable surface strain, total and
plastic-reference joint bend, Maxwell branch moments, softening, tendon loads,
and synchronized time histories. A PNG preview is written beside the MP4.
Measured pose uses one fixed yaw registration based on cycle 1.

Surface strain is the **beam estimate** `effective radius × recoverable
curvature`; it is not a directly measured TPU strain field. Rotational material
strain is stored in radians; curvature in rad/m; moments in N m. At finite
rotations the total, recoverable, and plastic-reference rotation vectors are not
additive. Diagnostic snapshots never advance material history. Newton memory
snapshots retain the last constitutive substep's stored state.

## Source layout

```text
simulation.py      configured Newton construction and continuous overdamped replay
spirob/            rod geometry, materials, mechanics and recording schemas
actuation/         prescribed tendon force transfer
solvers/           Newton and overdamped solvers and their calibration adapters
fitting/           injected candidate evaluation, objectives and observations
visualization/     live viewer, plots and recorded trajectory comparisons
scene.py           named builder callbacks for external scene elements
experiments/       named recordings, protocols and study scripts
configs/           reusable simulation configurations
assets/            measured geometry
```

The generic fitter takes an optimizer, a parameter decoder, and an evaluation
function. The solver adapters supply the prediction and the objective. For an
executable actuator-only example, see `tests/test_injection.py`.

For the measured migration comparison, see [Case 6](experiments/case6/README.md).
Newton integrations can pass named `scene_objects`, a `joint_loads(robot)`
function and an `apply_body_loads(robot, state, dt)` function to
`simulation.build_simulation`. Scene callbacks run before model finalization.
The body-load callback runs after force clearing on each substep. The default
uses the ideal tendon joint moments. Supplying a body-load provider replaces that
default. Supply both providers explicitly to combine them. Custom scene objects and load providers are Python dependencies. The routed
preset below assembles the built-in guide loads and optional post.

## Verification and data contracts

```sh
python -m unittest discover -s tests -v
```

Pre-refactor fixtures cover all 129 completed fitted configurations, three CPU
Newton constitutive trajectories, and a complete 9,541-frame experimental
replay. Comparisons use exact numerical equality, including material history;
the full replay is also checked with recording enabled. References and their
provenance are in `tests/fixtures/refactor/`. External experimental data are
required for the complete real replay test.

See `docs/csv-schema.md` for the one-to-one CSV contracts and
`docs/refactor-verification.md` for the final checks. Model notes are in
`docs/model-note/`.

## Interactive Newton viewer

From `numeric-rigidlink/`, install the optional browser viewer and start a live session:

```sh
python -m pip install 'viser>=1.1,<2'
python run.py --interactive
```

Open the local URL printed at startup. Use the tendon force sliders to bend the arm,
zoom or orbit around the tapered links, and follow the color-matched force and
estimated cable-pull plots. Pause holds the current pose. Release sets the targets
to zero using the configured ramp. Reset clears the robot state and plot history.
Use the usual Newton configuration options, for example
`python run.py --interactive -C maxwell --port 8090`. Ctrl-C ends the live session.

To export a camera-view video, use **Load actuation CSV** and let the simulation
reach the last CSV timestamp. Orbit or zoom to frame the arm, then select
**Download CSV replay (MP4)**. The viewer samples the full run at 15 fps and
uses your camera position, orientation, field of view, and aspect ratio for
the whole clip. The shared scene shows the recorded replay during export and
then resumes from its live state. Keep the browser connected. Video export was tested with Viser 1.1.1 and requires
FFmpeg with the H.264 encoder `libx264` on the simulator's PATH.

The [lockstep HTTP API](api/README.md) runs the configured Newton model for a remote MPC client.

## Routed cable pull and external contact

Use the routed XPBD preset for the measured taper, zero gravity, and cable loads
applied at the guides. Each spring uses its initial routed length as its rest
length. The preset uses 128 substeps, 24 solver iterations and 0.2 angular joint
relaxation. The existing force-controlled configurations retain their own settings.

```sh
python run.py --config configs/routed.json --fixture post --duration 1 --output output/post
python run.py --config configs/routed.json --interactive --tip-shape round
python run.py --config configs/routed.json --input pull.csv --usd --output output/replay
```

Routed CSV input uses `time_s,tendon_1,...,tendon_6` with commanded shortening
in **millimeters**. The default ramp pulls the first cable 60 mm over 0.5 s and
holds. Output separates `command_*_mm` from calculated `tension_*_N`. For
a historical normalized pull CSV, set
`actuation.input_units` to `legacy_normalized` in a copy of the preset. A value
of 1 then requests `max_pull` meters at the original default scale. Standalone
tendon-run JSONs select this legacy conversion automatically. New experimental load files in kgf belong to
force replay.

The routed scene defaults to free bending. The optional post is frictionless,
15 mm in radius and 100 mm long, centered at (36, 0, −230) mm along the Y axis.
The terminal visual supports `procedural` (default), `flat`, and `round`.
Collision uses cylinders for all three. The live viewer requires `viser>=1.1,<2`;
USD export requires `usd-core` and writes the animation in the run's output
directory. The routed workflow was tested with Newton 1.8.0.

### Interactive debug board

With `--interactive`, both servers bind to `0.0.0.0`. From the lab network, open the
Viser GUI at `http://<simulation-host>:8080` and the shared debug panel at
`http://<simulation-host>:8010`. Both use the same running twin.
Start Continuous interaction to take over tendon targets. Stop releases the
targets to zero and returns control to the viewer. The panel uses kgf and shows
simulated applied force. Motor channels follow the model's ring mapping.
CSV playback owns the inputs until cleared. The panel supports the six-tendon
force-driven model. Routed pull control, PID Multi, winding, and Xbox are disabled.

Use `--no-debug-board` for the viewer alone or `--debug-board-port PORT` to
change the panel port. Use `--debug-board-host` to override the panel bind address.
