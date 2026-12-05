"""Run the rigid-link models without a viewer and save their response."""

import inspect
import json
import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import numpy as np

from spirob.data import parse_actuation, parse_experiment


from simulation import build_newton_robot


def run_dynamic(args, *, record_state=None):
    model = args.constitutive
    actuator = getattr(args, "actuation", {})
    routed = actuator.get("mode") == "routed"
    max_pull_mm = actuator.get("max_pull", 0.06) * 1000.0
    legacy_input = routed and actuator.get("input_units") == "legacy_normalized"
    legacy_scale = max_pull_mm / actuator.get("legacy_command_scale", 1.0)
    if args.num_tendon < 1 or not math.isfinite(args.ramp_time) or args.ramp_time < 0:
        raise ValueError(
            "num-tendon must be positive and ramp-time finite and nonnegative"
        )
    if args.duration is not None and (
        not math.isfinite(args.duration) or args.duration <= 0
    ):
        raise ValueError("duration must be finite and positive")
    if args.input:
        try:
            content = args.input.read_bytes()
            header = content.splitlines()[0].decode("utf-8-sig") if content else ""
            if "cycle_elapsed_s" in header:
                if routed and not legacy_input:
                    raise ValueError("Measured load CSVs provide force; routed input requires commanded cable pull")
                data = parse_experiment(content, args.num_tendon)
            else:
                maximum = max_pull_mm if routed else 50
                data = parse_actuation(content, args.num_tendon, 50 if legacy_input else maximum)
            if legacy_input:
                data[:, 1:] *= legacy_scale
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise ValueError(str(exc))
        duration = args.duration if args.duration is not None else data[-1, 0]
    else:
        duration = args.duration if args.duration is not None else 2.0
        target = np.zeros(args.num_tendon)
        target[0] = (legacy_scale if legacy_input else max_pull_mm) if routed else 1.0
        data = np.array(
            [[0, *np.zeros(args.num_tendon)], [max(args.ramp_time, 1e-9), *target]]
        )

    def values_at(t):
        return np.array(
            [np.interp(t, data[:, 0], data[:, i]) for i in range(1, data.shape[1])]
        )

    robot, options, material = build_newton_robot(args)
    from solvers.newton import SpiRob

    rows, shapes = [], []

    def record():
        poses = robot.state_0.body_q.numpy()[robot.body_indices].copy()
        q, w = poses[-1, 3:6], poses[-1, 6]
        local = np.array([0.0, 0.0, -robot.segment_length / 2])
        tip = poses[-1, :3] + local + 2 * np.cross(q, np.cross(q, local) + w * local)
        tension = robot.tension.numpy().copy() if routed else robot.applied_tensions
        if routed and (not np.isfinite(poses).all() or not np.isfinite(tension).all()):
            raise ValueError(f"Non-finite simulation state at {robot.sim_time:.6f} s")
        rows.append(
            [
                robot.sim_time,
                *tip,
                *tension,
                *values_at(robot.sim_time),
                *poses.ravel(),
            ]
        )
        shapes.append(np.vstack(([0.0, 0.0, 0.0], poses[:, :3], tip)))
        if record_state is not None:
            record_state(robot.sim_time, robot, tension if routed else values_at(robot.sim_time))

    record()
    args.output.mkdir(parents=True, exist_ok=True)
    viewer = None
    if getattr(args, "usd", False):
        import newton
        viewer = newton.viewer.ViewerUSD(output_path=str(args.output / f"{model}.usd"))
    try:
        if viewer is not None:
            viewer.set_model(robot.model)
        for _ in range(math.ceil(duration / robot.frame_dt)):
            robot.applied_tensions = values_at(robot.sim_time + robot.frame_dt)
            robot.advance_frame()
            record()
            if viewer is not None:
                viewer.begin_frame(robot.sim_time)
                viewer.log_state(robot.state_0)
                viewer.end_frame()
    finally:
        if viewer is not None:
            viewer.close()
    prefix = args.output / model
    parameters = inspect.signature(SpiRob).bind(**options)
    parameters.apply_defaults()
    geometry_and_solver = dict(parameters.arguments)
    for dependency in ("scene_objects", "joint_loads", "apply_body_loads"):
        geometry_and_solver.pop(dependency, None)
    if geometry_and_solver["twist_stiffness"] is None:
        geometry_and_solver["twist_stiffness"] = robot.twist_stiffness.tolist()
    configuration = {
        "constitutive": args.constitutive,
        "plasticity": getattr(args, "plasticity_settings", {"model": "none"}),
        "control": "routed" if routed else "force",
        "device": args.device,
        "model_parameters": geometry_and_solver,
        "material_parameters": material,
        "elasticity": {
            "youngs_modulus_pa": robot.youngs_modulus.tolist(),
            "poisson_ratio": robot.poisson_ratio,
            "second_moment_m4": robot.second_moment.tolist(),
            "joint_bending_stiffness_nm_rad": robot.stiffness.tolist(),
            "joint_twist_stiffness_nm_rad": np.asarray(robot.twist_stiffness).tolist(),
        },
        "solver": {
            **robot.solver_settings(),
            "frame_dt_s": robot.frame_dt,
            "substep_dt_s": robot.dt,
            "gravity_m_s2": [0.0, 0.0, robot.gravity_z],
            "velocity_annealing_rate_s_inv": robot.velocity_annealing_rate_s_inv,
            "joint_damping": robot.joint_damping,
            "hard_joint_limit_multiplier": 2.0,
            "soft_limit_start_fraction": 0.65,
            "soft_limit_target_fraction": 0.2,
            "tendon_moment_arm_radius_fraction": 0.8,
        },
        "requested_duration_s": duration,
        "actual_duration_s": robot.sim_time,
        "actuation": {
            "units": "mm" if routed else "N",
            "source": str(args.input) if args.input else "default",
            "time_and_tendon_values": data.tolist(),
        },
    }
    if routed:
        configuration["routed_actuation"] = actuator
    with prefix.with_suffix(".json").open("w") as f:
        json.dump(configuration, f, indent=2, allow_nan=False)
        f.write("\n")
    from spirob.data import simulation_schema

    simulation_schema(args.num_tendon, robot.n, command_unit="mm" if routed else "N").write(prefix.with_suffix(".csv"), rows)
    result = np.asarray(rows)
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(result[:, 0], result[:, 1:4])
    axes[0].legend(["x", "y", "z"])
    axes[0].set_ylabel("Tip position (m)")
    axes[1].plot(result[:, 0], result[:, 4 : 4 + args.num_tendon])
    axes[1].set_ylabel("Tendon tension (N)")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(prefix.with_name(prefix.name + "_response.png"), dpi=150)
    plt.close(fig)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    for i in np.unique(np.linspace(0, len(shapes) - 1, min(5, len(shapes)), dtype=int)):
        shape = shapes[i]
        ax.plot(*shape.T, label=f"{result[i, 0]:.2f} s")
    ax.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    ax.set_box_aspect((1, 1, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(prefix.with_name(prefix.name + "_shapes.png"), dpi=150)
    plt.close(fig)
    print(f"Saved {prefix}.csv and plots in {args.output}")

    return robot, np.asarray(rows)
