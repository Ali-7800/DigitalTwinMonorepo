# Refactor verification

Reference trajectories were captured before source extraction on 2026-12-04.
Original source hashes are recorded in `tests/fixtures/refactor/provenance.json`.
The original source backup used during the work is `/tmp/spirob-pre-refactor`;
the permanent numerical references are in `tests/fixtures/refactor/`.

## Numerical comparisons

- **129 completed fit configurations:** exact equality for 25 frames containing
  loading and unloading. Comparisons include every link endpoint/orientation,
  plastic reference, recoverable rotational strain, and Maxwell internal state.
  Each fixture includes its parameter dictionary. The tendon-gain experiment
  was compared against its saved implementation because the original root
  simulator did not accept that feature.
- **Existing Newton laws:** exact equality for 19 CPU frames each of linear,
  Maxwell, and fractional Kelvin–Voigt behavior. Recording is enabled in the
  refactored replay, so this also checks that diagnostics do not perturb motion.
- **Consolidated fitting replay:** the Maxwell and fractional fit simulations
  match the original fitter source exactly, including sample times and tips.
- **Complete real replay:** all 9,541 frames of the six-cycle reference match
  exactly, including returned cycle poses and end-of-cycle plastic changes.
- **Newest fit and final video:** the new recorder's 9,541 posture/orientation
  frames match the newest experiment's untouched bundled implementation
  exactly. Its end-of-cycle plastic changes and count of 949 clipped load
  values also agree.

These checks preserve each formulation's arithmetic, update order, force
cleaning, substep sampling, and carryover of history across cycle boundaries.
They do not equate the Newton and overdamped formulations.

## CUDA numerical comparisons

All three original Newton laws were compared on both CUDA devices, with
13 frames per law/device and repeated runs of each implementation. The maximum
original-versus-refactor error was **0.00842 mm** in link position and
**0.01593°** in orientation, below the 0.1 mm / 0.1° comparison limits.
Repeated original CUDA runs also differ; these checks do not claim bitwise GPU
reproducibility. Detailed measurements are in
`output/refactor-final/gpu-verification.json`.

## Fitted result preservation

All **8,519 original output files** retain their sizes and modification times.
The original JSON files additionally match their pre-refactor SHA-256 hashes.
No existing fit, checkpoint, comparison, video, plot, or bundled source was
rewritten. The new video and diagnostics live in `output/refactor-final/`.

## Integration checks

All 17 distinct unittest cases pass (the complete 16-case suite plus the added
Newton metadata roundtrip test and targeted CLI/configuration reruns).
The unittest suite covers original tests, configuration-directory defaults and
CLI overrides, advanced legacy fit loading, unsupported settings, actual torsional stiffness/plasticity metadata roundtrips, optional
angular plasticity, raw CSV roundtripping (including exact integer ROS time),
legacy report exports/units, and all numerical comparisons above.

One-generation searches completed through Click for Maxwell, fractional, and
rotational viscoelastic–plastic fitting. The rotational smoke test also wrote
snapshots, reports, and held-out predictions. These verify execution, not
convergence or the quality of newly fitted parameters. Newton smoke fitting
used the original 64-substep timestep.

The new package passes compilation and Ruff's undefined-name/error checks.
All final diagnostic arrays are finite; the state CSV headers, widths, and
frame/joint/branch row counts were validated.

## Video artifact

`output/refactor-final/overdamped.mp4`: H.264, 1800 × 1000 pixels, 15 fps,
399 frames, 26.6 seconds at 6× playback. FFmpeg successfully decoded the entire
file. A PNG preview, reproducible configuration, pose CSV, state NPZ, joint CSV,
and branch CSV are beside it.

The estimated surface strain is effective radius times recoverable curvature,
not a measured strain field. New Newton angular plasticity is distinct from
calibrated overdamped rotational plasticity. No optimization convergence or
new timestep-convergence study was performed during this refactor.
