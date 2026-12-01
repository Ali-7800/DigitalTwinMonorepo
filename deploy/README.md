# SpiRob Pi services

Systemd runs the GPIO streamer, ROS 2 mocap bridge, experiment HTTP server, and [debug board](../debug-board/README.md).
Use the Pi account that owns `~/spirob_py_code`. The mocap and experiment units
use `~/ros2_spirob_ws/install/setup.bash`, and the mocap source must be
configured to publish the arm's rigid bodies on `/poses`.

While the rig is idle, back up `~/.bashrc`, remove the blocks that launch the
GPIO streamer and mocap publisher, and stop the copies those blocks started.
Keep the ROS setup and `poses` alias if you use them interactively.
If upgrading an older HTTP deployment, review any systemd overrides for
`spirob-experiment@$USER.service` before setup. Existing overrides still apply.

```sh
cd ~/spirob_py_code
make setup-pi
systemctl status "spirob-gpio@$USER.service" "spirob-mocap@$USER.service" "spirob-experiment@$USER.service" "spirob-debug-board@$USER.service"
```

Setup installs the Python packages into `.venv`, builds the streamer, and
uses `sudo` to install and enable all four units. Run setup again while the
rig is idle to reinstall the units and restart the services.

The GPIO streamer serves load-cell samples on loopback port 5050. The
experiment server listens on all IPv4 interfaces on TCP port 8000. Clients on
the lab LAN can submit to `http://<pi-lan-ip>:8000/run`. The endpoint accepts
actuation uploads without authentication, so keep port 8000 on the trusted lab LAN.

The experiment server, debug board, and foreground collector share the motor
lock. Wait for the current tool or trial to finish before starting another.
The experiment service accepts runs again as soon as the lock is released.

See [the experiment commands](../experiment/README.md) for parameters and
output locations.

## Remove the Pi services

When the rig is idle, run `make remove-pi` as the same account used for setup.
It stops and disables the three services and removes their unit templates.
The built streamer, Python environment, ROS workspace, and experiment
recordings stay on disk.
