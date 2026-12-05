# Case 6 · tendon 5, cycle 1

This recording is the first cycle of the completed three-cycle run
`518a2fdba2494b429023dc018c5c535d`. The replay uses all six measured loads
with the standard overdamped Maxwell and rotational-plasticity parameters.
The parameters are held fixed for this migration check.

From `numeric-rigidlink/`, run:

```sh
python run.py --config experiments/case6/replay.json --output output/case6-migration/after
python -m visualization.compare_replays \
  output/case6-migration/before/overdamped_states.npz \
  output/case6-migration/after/overdamped_states.npz \
  ../output_postprocessed/tendon_5/exp1_20261121_002750_940384/518a2fdba2494b429023dc018c5c535d/cycle_001.csv \
  output/case6-migration/case6.mp4
```

The baseline was recorded before moving the code. Both panels use the same
time axis and horizontal projection. The measured trace is translated to the
initial simulated tip and yaw-registered once against the baseline. The
displacement plot uses distance from each trajectory's initial pose.
