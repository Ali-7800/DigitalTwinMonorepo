# Reconstruct measured SpiRob postures

Use Python 3.11 and FFmpeg with the `libx264` encoder. Install the BR2
revision from [PR #29](https://github.com/skim0119/BR2-vision-based-smoothing/pull/29)
that supports nonuniform rest strains and base strain fitting.

```sh
python -m pip install 'br2-vision-based-smoothing @ git+https://github.com/skim0119/BR2-vision-based-smoothing.git@53ba3e3c38ff61451e25fd5a130e0723d868b90c'
# Use the solver checkout containing the nonuniform-grid correction.
python -m pip install --no-deps -e /Users/skim0119/github/BR2-vision-based-smoothing
python research/smoothing-measured-data/reconstruct.py
```

The default input is the adjacent `test.csv`. The script writes to
`results-solid-circle/`, alongside the earlier runs. Use
`--stride 100 --no-video` for a quick check. Input data and generated files
are local to this analysis.

## Calibration and fit

- Group synchronized poses by ROS timestamp. Drop later incomplete groups and
  require a complete first capture to define the base coordinates. Express the data in the
  first measured base frame so base tracking noise does not drive the fit.
- Map `arm_L1`–`arm_L4` to links 3, 7, 11, and 19. The measured centers are
  assumed to lie at the distal nodes of those links. Rotations are applied at
  the corresponding element centers. The nominal material axis points down
  the hanging rod, so the mocap-to-material alignment is a fixed 180° rotation
  about local X. The model does not include a measured marker-to-center offset.
- Apply a five-sample median filter to marker positions after the first capture.
  Treat quaternion sign changes as equivalent rotations. A relative turn of
  at least 150° between adjacent captures triggers a half-turn correction
  about the estimated local jump axis. This assumes the arm cannot turn that
  far between captures.
  For the star recording, use `--rest-seconds 0.1 --flip-marker-z arm_L3`
  to correct the persistent local-Z half-turn present from the first capture.
  For the curved-contact recording, use `--rest-seconds 0.1
  --end-at-marker arm_L3 --flip-marker-y arm_L2`. This fits links 3, 7, and 11,
  excludes the stale `arm_L4` pose, and ends the mesh at link 11.
- Use the same geometry CSV as the rigid-link simulation. Each successive
  measured distance defines one element length, including the final 0.4 mm
  tip element. Solid circular link stiffness uses the measured outer radii and the simulation's adjacent-link series compliance. The default
  Young's modulus is the simulation CLI value of 1 MPa and can be overridden.
- Fit a single static posture over the first 0.5 seconds (55 captures in
  `test.csv`). Set `--rest-seconds` to a verified stationary prefix for other
  recordings. The target is the mean position and chordal mean orientation
  of each marker. Weight residuals by observed scatter, using floors of
  0.1 mm per position component and 0.25 degrees per rotation component.
  The fit uses a straight nominal reference, dimensionless shear/shear/stretch
  scales of 0.10/0.10/0.05, a 5 rad/m curvature scale, and a 30 mm smoothing
  length. These are calibration priors, not measured material parameters.
  Integrate over actual sample spacings and normalize by measured rod length.
  Continue the last fitted curvature and twist over the center-to-center spacing
  to the tip director. Use that director and the last fitted material shear and
  stretch for the final 0.4 mm displacement.
  Store the resulting material strains as the reference for the dynamic fits.
- At frame zero, repeat the fit on the identical observation using an inner
  relative tolerance of 1e-9. Accept initialization when consecutive fits change
  the objective by at most 1e-4 relatively, each bend/twist component by at most
  0.001 rad/m, and each shear/stretch component by at most 1e-5. Report failure
  if 1000 fits do not suffice. Keep the calibrated rest strains fixed.
- For later frames, initialize the strain field from the previous fit. Estimate first-joint
  bend and twist and refit the interior curvature gradients. At fixed
  directors, solve for shear and axial stretch across all elements together.
  This linear least-squares block balances marker position mismatch, elastic
  energy, and spatial gradients of total strain, following Eq. (7) in the [BR2 paper](https://arxiv.org/pdf/2109.08372#page=3). The fit keeps axial
  stretch positive and recomputes the posture from the clamped base. The
  solver uses the individual element and joint reference lengths.
  The run keeps the free-base-strain extension. The stationary window defines the
  elastic reference, and its fitted posture may differ from that reference
  because the absolute strain-gradient penalty is already active.
- The outer loop stops after five passes or when the total cost improves
  by at most 0.1% in a pass. Set `--outer-iterations` and
  `--outer-relative-tolerance` to tune this separately from the inner solve.
  The four tracked sections constrain the fit, so the estimated first-joint
  strain and deformation between marker locations depend on the rod model.

## Outputs

- `reconstruction.mp4` shows the tapered rod, the observed centers, and all
  six strain components relative to rest. The video runs at constant frame
  rate and samples the reconstruction by elapsed capture time.
- `tip-top-down.mp4` shows the reconstructed tip's base-frame X–Y path with
  equal axis scales and the same playback timing as the main video.
  A truncated run writes `endpoint-top-down.mp4` for the last observed link.
  `--no-video` skips both renders.
- `reconstruction.npz` stores all fitted postures, material-to-base rotation
  matrices, measurements, geometry, rest strains, strain changes, marker
  residuals, base shear/stretch and bend/twist estimates, and solver stop reasons. The
  `outer_iterations` and `outer_stop_reason` fields describe the high-level
  solve. Load it with `numpy.load`.
- `strains.csv` contains the six strain components and their changes from rest.
  Shear/stretch is evaluated at element centers and expressed as dimensionless
  ratios. Bend/twist is expressed in radians per meter at the interior joints.
  The last row of each frame has no following joint, so its bend/twist fields
  are blank.

## Nonuniform-grid comparison

Both runs use the same 55-capture rest calibration, 4,271 dynamic frames,
solver weights and iteration limits. The baseline is `results-window-rest`.
Rescoring both sets of saved strains on the corrected grid gives mean objective
23.59763 before and 22.78495 after. Mean strain-gradient cost changes from
14.64051 to 13.83735 and mean stored energy from 0.24047 to 0.23700 J.
Marker RMS errors change from 0.03759 to 0.03893 mm and from 2.67476 to
2.67382 degrees. The corrected gradient penalty uses differences of adjacent
element shear divided by center spacing, and differences of adjacent joint
curvature divided by joint spacing, integrated over their respective intervals.

## Offline orientation smoothing

After marker half-turn review, use the orientation smoother on an aligned CSV
or CSV.GZ. The output path must be new.

```sh
python research/smoothing-measured-data/smooth_orientations.py \
  aligned_trial.csv.gz smoothed_trial.csv.gz --time-constant-s 0.04
```

Each body is processed independently. The smoother uses forward and backward
exponential passes on SO(3) and combines them at their geodesic midpoint.
Weights use actual time intervals. Positions, sample times and telemetry are
preserved. The time constant above is an example to test against actuation
transients. The default 0.1 s gap and 30° step thresholds split each body's
series and prevent averaging across a discontinuity. Samples on either side
are retained for review, including isolated spikes. The routine expects
persistent marker half-turns to be corrected upstream. This is an offline
mocap smoother. The Mahony complementary observer would require an independent
angular-rate measurement to fuse with the orientations.
