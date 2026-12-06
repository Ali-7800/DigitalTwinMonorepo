# SpiRob simulation API

From `numeric-rigidlink/`, install the API dependencies in your Python environment
and start the headless force-driven model.

```sh
python -m pip install -r requirements.txt fastapi uvicorn httpx
python -m api.spirob_api --device cpu
```

Use `--config configs/maxwell.json` to select a Newton configuration. The default uses the same measured geometry and physics as `run.py`.

On a CUDA host, start with `--device cuda:0` and forward the loopback port from
your MPC machine with `ssh -L 8000:127.0.0.1:8000 GPU_HOST`. Run one server
process per simulation. Open `http://127.0.0.1:8000/docs` for the API schema.

| Route | Operation |
| --- | --- |
| `GET /state` | Read the observation and current tick without advancing time. |
| `POST /step` | Set one force per tendon and advance 1–60 simulation frames. |
| `POST /rollout` | Predict each candidate from the current tick and return its trajectory. |
| `POST /reset` | Restore the initial hanging pose, zero force, and zero simulation time. |

```sh
curl http://127.0.0.1:8000/state
curl -X POST http://127.0.0.1:8000/step \
  -H 'Content-Type: application/json' \
  -d '{"expected_tick":0,"forces_n":[1,0,0,0,0,0],"frames":6}'
```

Send forces in the order given by `tendon_angles_deg`. The default model has six
tendons. The simulator accepts finite forces from 0 to 50 N per tendon. This
range comes from the interactive model and does not specify hardware limits.

The response includes the distal tip position `tip_xyz_m` in the simulator's
fixed base frame (+Z up), applied tendon forces, simulation time, and frame
duration. Six frames advance 0.1 s of simulated time. The force target is held
across those frames, with the same 0.5 s default ramp as the viewer. Set
`--ramp-time 0` for an instantaneous force input. After the initial state read,
use each step response as feedback for the next command. A stale expected tick
returns HTTP 409. Read the current state after a timeout before commanding again.

The MPC owns the reference trajectory, tendon allocation, and velocity estimate
from consecutive timestamped tip samples. Real-to-sim replay can feed recorded
applied forces with the ramp disabled. Keep hardware mocap timestamps and force
limits in the hardware interface.

### Predict candidate sequences

Read the current tick and send one or more nonempty sequences. Each action uses
the same force order, limits, frame duration and ramp behavior as `/step`.

```json
{
  "expected_tick": 6,
  "candidates": [
    [{"forces_n": [1,0,0,0,0,0], "frames": 3}, {"forces_n": [0,1,0,0,0,0], "frames": 3}],
    [{"forces_n": [0,1,0,0,0,0], "frames": 6}]
  ]
}
```

`POST /rollout` returns `base_tick` and `trajectories` in candidate order. Each
trajectory contains one `/state`-shaped observation at the end of each action.
For this example the first trajectory has predicted ticks 9 and 12, and the
second has tick 12. Commit the chosen first action with `POST /step` using
`expected_tick: 6`. A stale base tick returns HTTP 409.

Candidates run sequentially on a separate simulator on the configured device.
The lockstep server processes other requests after the batch finishes.

Run the CPU smoke test with `httpx` installed.

```sh
python -m api.smoke_test_spirob_api
```
