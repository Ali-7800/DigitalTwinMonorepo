# Debug board

On an idle Pi, run `make setup-pi` from the repository root. Open
`http://<pi-lan-ip>:8010/` on a device on the trusted lab network.
Anyone with network access can start and stop tools. Keep the port private.

The board runs one child at a time. Stop sends Ctrl-C so the tool can release
the motors and finish writing its logs. Closing the browser leaves the tool
running. Reopen the board from any device to see its state or stop it.
PID and force trials write their usual files under `output/`. For device or
startup errors, run `journalctl -u "spirob-debug-board@$USER.service" -e`.

The single-tendon form uses the existing PID tuner. Choose the motor wired to
the axial tendon and supply the verified tension and tightening limits for
your setup. To add a launcher, register its script in `TOOLS` in `server.py`
and add its button and display name in `index.html`. The web server uses
Python's standard library and serves one static page.

The experiment runner indicator reads its status on localhost port 8000.
An active experiment blocks debug launches. While a board tool owns the motors,
experiment uploads return HTTP 409 and can be retried after the tool exits.
The Pi releases the shared lock automatically on tool exit, including crashes.

**PID Multi** starts at 0.1 kgf on all six channels. Drag a radial dial and
release to apply a target from 0 to 5 kgf in 0.05 kgf increments. Arrow keys
also adjust the focused dial. Each dial shows the target above its filtered
load-cell reading. T0–T5 follow the experiment runner's tendon order; M0–M5
identify the wired motors. The radial layout shows channel order, not measured
tendon positions. Targets persist until adjusted or the tool stops.

**Visual winding** uses the Xbox tool's manual mode and step rate. Tap for one
104-step jog, or hold to renew motion. Each renewal has a bounded step target,
so losing the browser connection cannot sustain winding. Counts are relative
to launch. As with the gamepad, manual mode does not monitor tendon force.
