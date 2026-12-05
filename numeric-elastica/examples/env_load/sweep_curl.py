"""Sweep one long-tendon activation and plot the resulting 10-second curl.

The curl is the signed sum of successive centerline turning angles in the
arm's y-z bending plane. The no-self-contact arm uses the same 0.21 MPa
illustrative material and one-second ramp as run_curl.py.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_curl import send_slack_message


def curl_angle(position):
    segments = np.diff(position[1:3], axis=1)
    if not np.isfinite(segments).all() or np.any(np.linalg.norm(segments, axis=0) < 1e-12):
        raise ValueError("Centerline contains invalid or coincident nodes")
    angles = np.unwrap(np.arctan2(segments[1], segments[0]))
    return np.degrees(angles[-1] - angles[0])


def run_sweep(output):
    output.mkdir(parents=True, exist_ok=True)
    levels = np.array((0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75))
    positions, curl, tip_speed, actual_times = [], [], [], []
    for level in levels:
        env = gym.make("TendonArmReach-v0").unwrapped
        try:
            env.reset(seed=0)
            env.rod.bend_matrix *= 0.07
            env.rod.shear_matrix *= 0.07
            dt = env.time_step
            action_steps = env.simulation_steps_per_action
            total_steps = round(10.0 / dt)
            completed = 0
            while completed < total_steps:
                env.simulation_steps_per_action = min(action_steps, total_steps - completed)
                fraction = min(completed * dt, 1.0)
                action = np.zeros(12, dtype=np.float32)
                action[0] = level * fraction**2 * (3 - 2 * fraction)
                env.step(action)
                completed += env.simulation_steps_per_action
                if not (np.isfinite(env.rod.position_collection).all()
                        and np.isfinite(env.rod.velocity_collection).all()):
                    raise RuntimeError(f"Non-finite state at activation {level}, t={completed * dt:.4f}s")
            position = env.rod.position_collection.copy()
            positions.append(position)
            curl.append(curl_angle(position))
            tip_speed.append(np.linalg.norm(env.rod.velocity_collection[:, -1]))
            actual_times.append(completed * dt)
            print(f"activation={level:.2f} curl={curl[-1]:.2f} deg, tip speed={tip_speed[-1]:.5f} m/s", flush=True)
        finally:
            env.close()

    np.savez(output / "sweep_data.npz", activation=levels, tension=levels * 55.2,
             curl_degrees=curl, tip_speed=tip_speed, time=actual_times, position=positions)
    fig, (ax, shape_ax) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    ax.plot(levels * 55.2, curl, "o-", color="tab:blue")
    ax.set(xlabel="Long-tendon tension (N)", ylabel="Signed centerline turn (degrees)",
           title="Curl after 10 s")
    ax.grid(alpha=0.3)
    for level, position in zip(levels, positions):
        shape_ax.plot(position[2], position[1], label=f"{level * 55.2:.1f} N")
    shape_ax.set(xlabel="z (m)", ylabel="y (m)", title="Final centerlines")
    shape_ax.set_aspect("equal")
    shape_ax.legend(title="Tension")
    fig.suptitle("Single-tendon sweep · 0.21 MPa illustrative arm · no self-contact")
    fig.savefig(output / "activation_vs_curl.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("PAGER_JOB_ID") or f"local-{os.getpid()}"
    name = "spirob-curl-sweep"
    print(f"Job: {name} ({job_id})", flush=True)
    send_slack_message(f"🚀 Simulation started\nJob: {name} ({job_id})")
    status = "❌ Failed (exit code: 1)"
    try:
        run_sweep(Path("examples/env_load/output/sweep"))
        status = "✅ Completed"
    finally:
        send_slack_message(f"🏁 Simulation finished\nJob: {name} ({job_id})\nStatus: {status}")
