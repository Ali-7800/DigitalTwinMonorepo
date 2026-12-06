# SpiRob experiment runner

The direct experiment scripts use this Python library to play actuation
tables, record load-cell and ROS 2 pose data, and generate diagnostics after
motion stops. Run the collectors from the Pi checkout or through an SSH shell.
See [Pi services](../deploy/README.md) for setup and
[the experiment commands](../experiment/README.md) for trial parameters.

Run `make install` from the repository root to install the runner in editable
mode alongside `control_core`, the experiment package, and the debug
dependencies. The Pi's ROS 2 workspace still needs to be sourced before
collection.

Each run stores `actuation.csv`, `run.json`, `poses.csv`, and `controls.csv`.
The runner buffers samples during motion and saves them after the controller
stops, including on handled faults. A process crash or power loss can lose
buffered samples. The metadata records the outcome and any error. Pose
positions are in meters and rotations use XYZW quaternion order. Use
`elapsed_s` to align the independently sampled pose and control streams.

Run the library tests with:

```sh
.venv/bin/python -m unittest experiment_runner.test_experiment
```

On the Pi, `make setup-pi` installs and starts `experiment-runner-server`.
The systemd service listens on TCP port 8000 and holds the hardware lock during each run. While a debug tool owns the motors, uploads receive HTTP 409. GET /status reports ready, running, or paused.
From a workstation on the lab LAN, replace `<pi-lan-ip>` with the Pi's LAN address.

`GET /observation` provides the latest base and tip pose, their Pi monotonic
receive times and ROS timestamps, the current trial's latest controls, and the
zero-based upload-to-motor mapping. The control fields use motor order. The
`server_time_s` field uses the same Pi monotonic clock as the receive times,
so clients can compute sample age without synchronizing clocks. Controls are
null outside a trial. Check pose timestamps and ages before using an observation.

Upload a table and save its result with:

    curl --fail-with-body --data-binary @spirob_force_actuation.csv 'http://<pi-lan-ip>:8000/run?unit=N' -o result.csv

To also record point clouds synchronized to the pose stream, add the
`all-points-clouds=1` query flag:

    curl --fail-with-body --data-binary @spirob_force_actuation.csv 'http://<pi-lan-ip>:8000/run?unit=N&all-points-clouds=1' -o result.csv

On a Pi with the patched bridge, install the receiver as
`lib/motion_capture_tracking/spirob_natnet_receiver` and put its ROS parameters
in `share/motion_capture_tracking/config/natnet.yaml` in the bridge's install
prefix. Use the `spirob_natnet` node name and set `type: optitrack`,
`hostname` to the Motive PC, and `interface_ip` to the Pi's mocap LAN address.
The flag starts this receiver for the trial, waits for a nonempty cloud before
starting motion, and stops the receiver afterward. The live VRPN bridge
supplies poses throughout. Without `natnet.yaml`, the runner records the
existing ROS `/pointCloud` topic.

Each recorded ROS pose message is paired with the latest unused, nonempty
cloud received on the Pi within the preceding 25 ms. Pose rows are always saved.
The cloud is saved once, with the same `pose_sample_id` as all the rigid-body
rows from that pose message. Join by that ID. `cloud_minus_pose_s` reports the
receive-time offset on the cloud row. A pose without a matching cloud still
has its ID. Clouds also have their own `elapsed_s`, `ros_stamp_ns`, `frame`,
and `point_cloud_count`. Coordinates in meters occupy columns such as
`point_1_x_m`, `point_1_y_m`, and `point_1_z_m`. The largest cloud in the run
sets the number of columns. Shorter frames leave unused cells blank, and
nonfinite coordinates leave their cells blank. Point numbers follow each
frame's order. Cloud rows have blank pose
fields and use the same latest-control-sample alignment as pose rows. The Pi
also saves `point_clouds.csv` with the cloud frames for that run.

For an entire run, omit a tendon column to leave its motor idle. Keep the remaining
columns in tendon order. An empty cell stops tension control for that tendon
until its next numeric entry. Zero commands zero tension. Load monitoring
continues and the result CSV leaves the inactive target blank.

For this service, one input unit commands one kgf, including when labeled N.
The normal controller tension limit applies. Each result row contains an arm
body pose and, for each tendon, the target, measured load, sample time, and
signed motor step count from the latest control sample at or before that pose.
The download appends `tendon_1_position_steps` through `tendon_6_position_steps`
in upload order. Counts track net step pulses since the server started.
Telemetry fields are blank before the first control sample.
The server retains the latest ten finished HTTP trials under `server-runs`,
including failures. It deletes older HTTP run directories on startup and
after each trial. Use `--keep-runs N` to change the limit or
`--keep-runs 0` to keep all runs.

To change wiring, copy the packaged
experiment_runner/config.ini and pass its path with --config. The six motor
IDs correspond to tendon_1 through tendon_6 in upload order.
