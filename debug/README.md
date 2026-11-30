# Debug tools

From the repository root, install the debug scripts' dependencies in the shared `.venv`:

```sh
make install
source .venv/bin/activate
```

The PID tuner also needs a Raspberry Pi with the HX711 streamer running.

## Xbox controller

On the Pi with an Xbox controller connected, run this from the repo root:

```sh
python3 debug/xbox_controller_6motors.py
```

This uses Pygame for input and the native controller for STEP/DIR output. To identify the controller's
button indices without driving the motors, append `--list-buttons`.

## PID tuning and single-motor jog

[pins.json](../pins.json) contains the BCM pin map, each motor's PID gains,
and the shared force deadband in grams. The PID controller and tuner use
these gains by default. The tuner's `--kp`, `--ki`, `--kd`, and `--deadband-g`
options override them for one trial.

With the Pi's HX711 streamer running, install the current native controller
in the active Python environment:

```sh
make install
```

**One-shot tuning trial.** Run a timed trial with the configured gains, or
supply overrides such as `--kp`. Set the target and verified limits for your
motor before running:

```sh
python3 debug/PID_tune_motor.py --motor 0 --target-kg "$TARGET_KG" --seconds 3 \
  --max-tension-kg "$MAX_TENSION_KG" --max-tightening-steps "$MAX_STEPS"
```

PID Multi and the one-shot tuner save timestamped CSVs, a force plot, and
`run.json` with the effective settings and limits under root `output/`.
The one-shot tuner also saves `all_sensors.csv`, containing all six raw HX711
loads, their sample ages, and the six commanded step counters on one timeline.
Missing or stale loads are blank. Only the selected motor is driven and
protected by the trial's force limit; the other step counters reflect commands
from this controller, not measured physical position.
The tuner tests the supplied gains and prints metrics and a copy-ready `"pid"`
entry. Gain selection and saving the entry in `pins.json` are manual. The run
starts with a 0.1 kg baseline hold before moving to the requested targets.
If the final test target is above 0.1 kg, the tuner returns to 0.1 kg for
one more hold before stopping. All holds use `--seconds`. Safety stops and
interruptions end the run immediately.

**Target-switch validation.** Repeat `--target-kg` to test a sequence with the
same gains in a single session. `--seconds` is the hold time for each target.
The report gives tracking RMSE, settling time, and overshoot or undershoot for
each hold.

```sh
python3 debug/PID_tune_motor.py --motor 0 \
  --target-kg "$LOW_KG" --target-kg "$MID_KG" --target-kg "$HIGH_KG" --target-kg "$LOW_KG" \
  --seconds 5 --max-tension-kg "$MAX_TENSION_KG" --max-tightening-steps "$MAX_STEPS"
```

**Live hand tuning.** Run from a desktop session on the Pi, or use X
forwarding with a graphical Matplotlib backend:

```sh
python3 debug/PID_live_tune.py --motor 0 --target-kg "$TARGET_KG" \
  --max-tension-kg "$MAX_TENSION_KG" --max-tightening-steps "$MAX_STEPS"
```

The plot shows the last 15 seconds of measured load and target. Press
**Start**, then edit the target or gains and click **Apply settings**.
Press **Stop** to end motion. Use `--help` on either script for all options.

Try a simulated 25-pulse jog before using hardware:

```sh
python3 debug/simple_cmdline_controller.py 0 forward --steps 25 --dry-run
```

The jog prints the motor number, BCM pins, requested speed, and pulse count.
It defaults to 100 pulses at 3 RPM. Remove `--dry-run` to send those pulses
to the selected motor on the Pi.

## Xbox recording

With the HX711 streamer and ROS 2 `/poses` publisher running on the Pi (and the
ROS workspace sourced), record while using the same Xbox controls:

```sh
python3 debug/xbox_controller_recording.py --output output/xbox_recording.csv
```

The output must be a new file in an existing directory. Press Ctrl+C to stop.
The CSV is flushed about every 0.1 seconds and has one row per sample, with
separate pose columns for `arm_base` and `arm_tip`. Each body's fields are
empty until its first pose arrives. Other bodies are not saved. Rows contain
UTC and elapsed timestamps, each source ROS pose timestamp and age,
six HX711 loads in kgf and their ages, and six motor step positions. Loads
older than one second are blank; pose age indicates when a pose is stale.
Motor indices are zero-based. The readings are latest available snapshots,
not hardware-synchronized measurements. Manual Xbox control does not enforce
load-cell force limits. On Linux, the terminal reports the recorder process's
current resident memory (RSS) and CSV file size every five seconds.
The same report shows when the latest `/poses` message arrived and the body
names it contained, or says it is waiting for messages.

## Motion capture delivery

On the Pi, with Motive streaming and the ROS 2 mocap bridge running:

```sh
source ~/ros2_spirob_ws/install/setup.bash
.venv/bin/python debug/check_mocap.py --duration 300
```

Run this during an experiment or with the rig idle. It uses the same ROS 2
subscriber and pose validation as the experiment recorder. It reports the
arrival rate, time to first pose, longest gap, dropout count, and final pose age
for `arm_base` and `arm_tip`. Gaps over one second are printed with timestamps.
The probe exits with status 1 for a missing body or a dropout after its first
pose, including a dropout that continues through the end of the capture.
Use `--bodies` or `--threshold` to override those defaults.

This measures the full path to ROS `/poses`, including the bridge. It uses
whichever Motive transport the bridge is configured for. Check that the bridge
is configured for NatNet multicast if that is the path you want to measure.
