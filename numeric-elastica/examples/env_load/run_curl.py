"""Curl Gym Softrobot's Spirob arm with one long tendon.

Uses an elastic modulus 7% of the default reaching environment's value
to make the curl visible; this is an illustrative, uncalibrated material.

Requires gym-softrobot, matplotlib, python-dotenv, requests, and ffmpeg. Set
SLURM_JOB_ID or PAGER_JOB_ID to match the broker filter; otherwise the local
process ID is used. Slack credentials are read from the repository's .env.
"""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
import gymnasium as gym
import gym_softrobot  # noqa: F401 - registers the environment
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np
import requests

from gym_softrobot.envs.tendon_arm.rendering import add_tapered_rod


def send_slack_message(message):
    token = os.environ.get("SLACK_BOT_TOKEN")
    channel = os.environ.get("SLACK_CHANNEL")
    if not token or not channel:
        print("Slack notification skipped: token or channel is missing", flush=True)
        return
    try:
        response = requests.post(
            "https://slack.com/api/chat.postMessage",
            headers={"Authorization": f"Bearer {token}"},
            json={"channel": channel, "text": message},
            timeout=10,
        )
        response.raise_for_status()
        if not response.json().get("ok"):
            print(f"Slack error: {response.json().get('error')}", flush=True)
    except requests.RequestException as error:
        print(f"Slack notification failed: {error}", flush=True)


def run(duration, output):
    output.mkdir(parents=True, exist_ok=True)
    env = gym.make("TendonArmReach-v0").unwrapped
    try:
        env.reset(seed=0)
        rod = env.rod
        # Use 0.21 MPa instead of the environment's 3 MPa elastic modulus.
        rod.bend_matrix *= 0.07
        rod.shear_matrix *= 0.07
        dt = env.time_step
        steps_per_frame = env.simulation_steps_per_action
        total_steps = round(duration / dt)
        assert total_steps > 0
        times = [0.0]
        positions = [rod.position_collection.copy()]
        radii = [rod.radius.copy()]
        velocities = [rod.velocity_collection[:, -1].copy()]
        tensions = [0.0]
        completed = 0
        while completed < total_steps:
            env.simulation_steps_per_action = min(steps_per_frame, total_steps - completed)
            # Smoothly ramp one long tendon to 27.6 N over the first second.
            fraction = min(completed * dt, 1.0)
            action = np.zeros(12, dtype=np.float32)
            action[0] = 0.5 * fraction**2 * (3.0 - 2.0 * fraction)
            _, _, _, _, info = env.step(action)
            completed += env.simulation_steps_per_action
            if not np.isfinite(rod.position_collection).all():
                raise RuntimeError(f"Simulation became non-finite at {completed * dt:.3f} s")
            times.append(completed * dt)
            positions.append(rod.position_collection.copy())
            radii.append(rod.radius.copy())
            velocities.append(rod.velocity_collection[:, -1].copy())
            tensions.append(info["tendon_tensions"][0])
    finally:
        env.close()

    times = np.asarray(times)
    positions = np.asarray(positions)
    radii = np.asarray(radii)
    velocities = np.asarray(velocities)
    tensions = np.asarray(tensions)
    np.savez(output / "curl_data.npz", time=times, position=positions,
             tip_velocity=velocities, tendon_tension=tensions, radius=radii)

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, constrained_layout=True)
    axes[0].plot(times, positions[:, :, -1])
    axes[0].set_ylabel("Tip position (m)")
    axes[0].legend(["x", "y", "z"])
    axes[1].plot(times, np.linalg.norm(velocities, axis=1))
    axes[1].set_ylabel("Tip speed (m/s)")
    axes[2].plot(times, tensions)
    axes[2].set(xlabel="Time (s)", ylabel="Tendon tension (N)")
    fig.savefig(output / "diagnostics.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
    for index in np.linspace(0, len(times) - 1, 6, dtype=int):
        ax.plot(positions[index, 2], positions[index, 1], label=f"{times[index]:.1f} s")
    ax.set(xlabel="z (m)", ylabel="y (m)", title="Arm centerline during curling")
    ax.set_aspect("equal")
    ax.legend()
    fig.savefig(output / "centerlines.png", dpi=160)
    plt.close(fig)

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    writer = FFMpegWriter(fps=1.0 / (steps_per_frame * dt), codec="h264")
    with writer.saving(fig, str(output / "curl.mp4"), dpi=100):
        for time, position, radius in zip(times, positions, radii):
            ax.clear()
            add_tapered_rod(ax, position, radius)
            ax.set(xlim=(-0.2, 0.2), ylim=(-0.35, 0.05), zlim=(-0.2, 0.2),
                   xlabel="x (m)", ylabel="y (m)", zlabel="z (m)",
                   title=f"Long tendon 0: {time:.2f} s")
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=0, azim=0)
            writer.grab_frame()
    plt.close(fig)
    print(f"Simulated {times[-1]:.5f} s; saved results to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=10.0, help="simulation time in seconds")
    parser.add_argument("--output", type=Path, default=Path("examples/env_load/output"))
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("PAGER_JOB_ID") or f"local-{os.getpid()}"
    job_name = os.environ.get("SLURM_JOB_NAME", "spirob-curl")
    print(f"Job: {job_name} ({job_id})", flush=True)
    send_slack_message(
        f"🚀 Simulation started\nJob: {job_name} ({job_id})\n"
        f"Partition: {os.environ.get('SLURM_JOB_PARTITION', 'local')}\n"
        f"Node(s): {os.environ.get('SLURM_JOB_NODELIST', 'local')}"
    )
    exit_code = 1
    try:
        run(args.duration, args.output)
        exit_code = 0
    finally:
        result = "✅ Completed" if exit_code == 0 else f"❌ Failed (exit code: {exit_code})"
        send_slack_message(f"🏁 Simulation finished\nJob: {job_name} ({job_id})\nStatus: {result}")
