# Tendon 5, 26-step protocol

Case 12 in the hysteresis catalog is the six-cycle run
`6212e855c3854ebaad9273385cdcde92`.
`replay.json` carries the parameters from
`output/hysteresis/fit_case12/fit.json` with paths relative to this checkout.
Run it from `numeric-rigidlink/` with
`python run.py --config experiments/t5-steps26-mid/replay.json`.
The original fit used cycles 1–5 for training and held out cycle 6.

## Reproduce the archived best-fitted replay

From `numeric-rigidlink/`:

```sh
python run.py --config experiments/t5-steps26-mid/best-fitted.json --output output/case12-migration-check
python experiments/t5-steps26-mid/compare.py output/best-fitted-replay output/case12-migration-check
```

This configuration reproduces the archived tendon-gains sliding fit. It uses
the original six cycles continuously, 60 Hz output, four solver substeps, and
`solver.damping_time_s` of 0.08 seconds. To vary damping for a separate run,
pass `--damping-time-s` and choose a different output directory.
