# Debug board

On an idle Pi, run `make setup-pi` from the repository root. Open
`http://<pi-lan-ip>:8010/` on a device on the trusted lab network.
Anyone with network access can start and stop tools. Keep the port private.

The board runs one child at a time. Stop sends Ctrl-C so the tool can release
the motors and finish writing its logs. Closing the browser leaves the tool
running. Reopen the board from any device to see its state or stop it.
PID Multi writes its usual files under `output/`. For device or
startup errors, run `journalctl -u "spirob-debug-board@$USER.service" -e`.

The web server uses Python's standard library and serves one static page.

The experiment runner indicator reads its status on localhost port 8000.
An active experiment blocks debug launches. While a board tool owns the motors,
experiment uploads return HTTP 409 and can be retried after the tool exits.
The Pi releases the shared lock automatically on tool exit, including crashes.

**PID Multi** starts at 0.1 kgf on all six channels. Use the sliders arranged in a ring to
set targets from 0 to 5 kgf in 0.05 kgf increments. Each slider shows the
target and the filtered load-cell reading. The board displays motors in
physical order: 0, 1, 4, 5, 3, 2. Targets persist until adjusted or the tool stops.

**Visual winding** uses the Xbox tool's manual mode and step rate. Tap for one
104-step jog, or hold to renew motion. Each renewal has a bounded step target,
so losing the browser connection cannot sustain winding. Counts are relative
to launch. As with the gamepad, manual mode does not monitor tendon force.

**Continuous interaction** starts all six PID targets at zero. Touch near a
motor spoke to set force from the center outward. Multiple fingers can set
different motors at once. Releasing a finger lets its target decay toward
zero on the Pi, even if the browser disconnects. Maximum defaults to 1.5 kgf
with a 1–3 kgf slider. Decay defaults to 0.10 kgf/s and is adjustable from
0.01 to 1.00 kgf/s. Green shows target force and blue shows measured force.
Readings beyond the chart maximum reach the outer ring.

**Watch posture** lists live `arm_*` bodies from ROS 2 `/poses` below the
tool buttons. The list refreshes at most once per second. Each row shows position (x, y, z) in meters and quaternion
(x, y, z, w). Bodies disappear after two seconds without an update.
