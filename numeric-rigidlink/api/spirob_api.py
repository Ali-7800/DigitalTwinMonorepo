"""Headless, lockstep HTTP control for the force-driven SpiRob."""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Annotated

from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel, Field, FiniteFloat
import uvicorn
import warp as wp

from simulation import build_simulation
from spirob.config import load_config
from spirob.geometry import MAX_TENDON_FORCE_N
from spirob.paths import CONFIGS


class ForceCommand(BaseModel):
    forces_n: list[FiniteFloat]
    frames: int = Field(default=1, strict=True, ge=1, le=60)


class StepCommand(ForceCommand):
    expected_tick: int = Field(strict=True, ge=0)


class RolloutCommand(BaseModel):
    expected_tick: int = Field(strict=True, ge=0)
    candidates: list[Annotated[list[ForceCommand], Field(min_length=1)]] = Field(min_length=1)


def copy_rollout_state(source, branch):
    branch.state_0.assign(source.state_0)
    branch.state_1.assign(source.state_1)
    branch.control.joint_target_q.assign(source.control.joint_target_q)
    branch.sim_time = source.sim_time
    for name in ("applied_tensions", "ramp_start", "ramp_target", "ramp_elapsed"):
        np.copyto(getattr(branch, name), getattr(source, name))
    branch.material = deepcopy(source.material)
    branch.plasticity = deepcopy(source.plasticity)
    # advance_frame recomputes tendon efforts and the IK work buffers.


def create_app(device=None, num_tendon=None, ramp_time=None, *, config=CONFIGS):
    cfg = load_config(config)
    if cfg["solver"]["name"] != "newton":
        raise ValueError("The lockstep force API requires the Newton solver")
    if cfg.get("actuation", {}).get("mode", "force") != "force":
        raise ValueError("The lockstep force API accepts prescribed tension only")
    if device is not None:
        cfg["solver"]["device"] = device
    if num_tendon is not None:
        cfg["robot"]["num_tendon"] = num_tendon
    if ramp_time is not None:
        cfg["robot"]["ramp_time"] = ramp_time
    device = cfg["solver"]["device"]


    @asynccontextmanager
    async def lifespan(app):
        with wp.ScopedDevice(device):
            app.state.robot = build_simulation(cfg)
        app.state.branch = None
        app.state.tick = 0
        yield

    app = FastAPI(title="SpiRob simulation", lifespan=lifespan)

    def observe(robot, tick):
        pose = robot.state_0.body_q.numpy()[robot.body_indices[-1]]
        # Rotate the local distal offset using Warp's (x, y, z, w) quaternion.
        xyz, w = pose[3:6], pose[6]
        offset = np.array([0.0, 0.0, -robot.segment_length / 2.0])
        tip = pose[:3] + offset + 2.0 * np.cross(
            xyz, np.cross(xyz, offset) + w * offset
        )
        return {
            "tick": tick,
            "sim_time_s": robot.sim_time,
            "frame_dt_s": robot.frame_dt,
            "ramp_time_s": robot.ramp_time,
            "tip_xyz_m": tip.tolist(),
            "applied_forces_n": robot.applied_tensions.tolist(),
            "tendon_angles_deg": np.degrees(robot.tendon_angles).tolist(),
            "max_force_n": MAX_TENDON_FORCE_N,
        }

    # Calls run on one event loop with no await inside a state transaction.
    @app.get("/state")
    async def state():
        return observe(app.state.robot, app.state.tick)

    def validate_forces(command):
        num_tendon = len(app.state.robot.tendon_angles)
        if len(command.forces_n) != num_tendon or any(
            not 0.0 <= force <= MAX_TENDON_FORCE_N for force in command.forces_n
        ):
            raise HTTPException(
                422, f"Provide {num_tendon} forces in [0, {MAX_TENDON_FORCE_N}] N"
            )

    def check_tick(expected_tick):
        if expected_tick != app.state.tick:
            raise HTTPException(409, "State changed. Read /state before stepping.")

    @app.post("/step")
    async def step(command: StepCommand):
        validate_forces(command)
        check_tick(command.expected_tick)
        targets = np.asarray(command.forces_n)
        with wp.ScopedDevice(device):
            for _ in range(command.frames):
                app.state.robot.advance_frame(targets)
                app.state.tick += 1
        return observe(app.state.robot, app.state.tick)

    @app.post("/rollout")
    async def rollout(command: RolloutCommand):
        check_tick(command.expected_tick)
        for sequence in command.candidates:
            for action in sequence:
                validate_forces(action)

        trajectories = []
        with wp.ScopedDevice(device):
            if app.state.branch is None:
                app.state.branch = build_simulation(cfg)
            branch = app.state.branch
            for sequence in command.candidates:
                copy_rollout_state(app.state.robot, branch)
                tick = command.expected_tick
                trajectory = []
                for action in sequence:
                    targets = np.asarray(action.forces_n)
                    for _ in range(action.frames):
                        branch.advance_frame(targets)
                    tick += action.frames
                    trajectory.append(observe(branch, tick))
                trajectories.append(trajectory)
        return {"base_tick": command.expected_tick, "trajectories": trajectories}

    @app.post("/reset")
    async def reset():
        with wp.ScopedDevice(device):
            app.state.robot.reset()
        # Keep the revision monotonic so commands issued before reset stay stale.
        app.state.tick += 1
        return observe(app.state.robot, app.state.tick)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIGS, help="Newton simulation configuration")
    parser.add_argument("--device", help="cpu or cuda:0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-tendon", type=int)
    parser.add_argument("--ramp-time", type=float)
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.device, args.num_tendon, args.ramp_time, config=args.config),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
