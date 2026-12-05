# Damping controls and completed sensitivity study

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run
- Origin Date: 2026-12-04
- Verification Status: ANALYZED
- Version Label: damping_sensitivity_v1

The complete report, figures, protocol, raw tables, and 20 replay configs are in
`output/damping-sensitivity-20261204/`. Defaults and original fits remain unchanged.

## Practical findings

**Keep the existing fitted results as the production baseline.** This study
made the extra damping explicit; it did not automatically change defaults or
replace calibrations with the short-budget diagnostic refits.

1. **Recorded overdamped replay:** changing the extra damping time from 80 ms
   to zero left every tested replay finite. With the original fitted parameters
   frozen, the closed force–tip area changed by at most **1.39% across the six
   cycles**. Four-versus-eight-substep tip RMSE was **0.100 mm** at 80 ms and
   **0.094 mm** at zero. Removing this term changes fast transients but does not
   remove the bulk hysteresis of this recorded run. Material history, plasticity
   and friction remain active; zero here does not restore inertia.
2. **Fast synthetic Newton test:** damping is not a small neutral adjustment.
   The default Maxwell response differed by **33.45 mm** between 64 and 128
   substeps; the elastic control differed by **96.44 mm**. Removing joint damping
   while retaining annealing reduced first-cycle area from **235.7 to 2.65 N mm**
   and gave **6.15 mm** timestep disagreement. Even the zero-damping condition
   was not converged at these tested step counts. The long default trajectories
   matched the pre-change implementation exactly, so this issue predates the
   configurable settings. These synthetic fits are not physical material
   measurements; timestep/drive integration needs attention before calibration.
3. **Conditional parameter shifts:** at zero overdamped extra damping, relative
   to the matched nominal-damping refit, median modulus changed **−0.19%**, first
   branch ratio **+27.73%**, relaxation time **+130.4%**, and yield angle **−11.5%**.
   The relaxation-time seed range was **3.96–12.19 s**, and plastic rate stayed
   near its lower bound. In Newton, removing joint damping drove modulus to
   about **0.25 MPa**, the search lower bound, versus a **1 MPa** synthetic target.
   These changes demonstrate compensation/limited identifiability, not reliable
   new material constants.
4. **Do not promote the refits:** training on cycle 1 improved its objective but
   worsened later-cycle errors. With default overdamped damping, later-cycle
   position RMSE rose from **9.86 mm** for the original parameters to a median
   **21.52 mm** for the short refits; orientation RMSE rose from **9.49° to 44.00°**.
   The zero-damping refits were also worse. All refits remain clearly labeled
   diagnostic artifacts and have separate replay configs.

The recorded result covers one existing run; the Newton result covers a fast,
controlled synthetic load. Neither establishes a universal preferred damping
value. Baseline cycle 6 was used in historical calibration, so cycles 2–6 are
internal validation of the new search, not an independent external test; cycles
2–5 errors are reported separately.

## Controls

| Backend | Config under `solver` | Click override | Preserved default |
|---|---|---|---|
| Newton | `velocity_annealing_rate_s_inv` | `--annealing-rate` | 10/s |
| Newton | `joint_damping` | `--joint-damping` | 0.15 |
| Overdamped | `damping_time_s` | `--damping-time-s` | 0.08 s |

All three accept finite nonnegative values, including zero. They are accepted
by both `run.py` and `fit.py`. Saved fit/run metadata records the actual setting,
including zero. Legacy configs retain their old defaults, and a joint-material
warm start cannot overwrite an explicitly chosen damping condition.

```sh
python run.py --config configs/maxwell.json --annealing-rate 0 --joint-damping 0
python run.py --config configs/overdamped.json --damping-time-s 0
```

To compare the original production fit without recalibrating its material:

```sh
python run.py --config output/damping-sensitivity-20261204/baseline_fit.json \
  --damping-time-s 0 --output output/original-fit-zero-extra-damping
```

## Design and artifacts

- 32 frozen-parameter cases, including elastic and Maxwell Newton controls.
- 20 matched-budget refits: two seeds, eight generations, population six.
- 980 logged evaluations; no numerical failures.
- 40 full/original-step and finer-step validation replays; all finite.
- 27 automated tests passed; static checks and compilation passed.
- All 8,532 pre-existing output files preserved; JSON hashes were also checked.

Overdamped refits used recorded cycle 1 and replayed all six cycles for later
validation without resetting history. Newton refits used the first synthetic
cycle and validated the second cycle and unloaded recovery. Candidate selection
used training error only. The study compared 4/8 overdamped and 64/128 Newton
substeps at 60 Hz. The exact protocol was recorded before execution.

See `report.md`, `physical_pose_errors.csv`, `parameter_comparison.csv`,
`parameter_bound_contacts.csv`, `timestep_comparison.csv`, and `validation.json`
in the output directory. Force–tip area is a hysteresis descriptor, not work;
measured tendon travel is unavailable. Two seeds and a limited local search do
not certify optimizer convergence, uniqueness, or uncertainty intervals.

Reproduce into a new directory with:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.damping_sensitivity \
  --output output/new-damping-study --workers 6
python -m experiments.analyze_damping_sensitivity output/new-damping-study
```
