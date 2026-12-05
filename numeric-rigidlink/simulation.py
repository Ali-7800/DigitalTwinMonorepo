"""Simulation assembly and continuous replay for the rigid-link models."""

from pathlib import Path
import numpy as np
from spirob.data import Cycle, read_cycle
from spirob.geometry import DEFAULT_GEOMETRY, MAX_TENDON_FORCE_N
from solvers.overdamped import OverdampedSpiRob

# Effective properties of the whole printed section. E already accounts for
# compliance from the print; density uses the nominal 15% infill approximation.
EQUILIBRIUM_MODULUS_PA = 1.4e6
DENSITY_KG_M3 = 172.5
POISSON_RATIO = 0.5
BRANCH_RATIO = 0.8
FRACTIONAL_ORDER = 1.0
SECOND_BRANCH_RATIO = 0.0
SECOND_RELAXATION_TIME_S = 10.0
RELAXATION_TIME_S = 1.4
# Local Z torsional yield stays fixed until twisting experiments constrain it.
YIELD_ANGLE_DEG = (2.5, 2.5, 8.0)  # local X bend, Y bend, Z twist
PLASTIC_RATE_S_INV = 6.0
JOINT_LIMIT_DEG = 30.0  # Soft-stop onset per local rotation component.
JOINT_LIMIT_GAIN = 8.0
DAMPING_TIME_S = 0.08
GRAVITY_M_S2 = 9.81
MOMENT_ARM_FRACTION = 0.8
TENDON_ORDER = (0, 1, 3, 5, 4, 2)  # Zero-based load channels around the ring.
GEOMETRY_FILE = DEFAULT_GEOMETRY
OUTPUT_HZ = 60
SUBSTEPS = 4

# (name, active tendon, peak N). Each case starts from a fresh material state.
DEMO_CASES = (("tendon_1_9N", 1, 9.0), ("tendon_5_23N", 5, 23.0))
DEMO_CYCLES = 12
LOAD_TIME_S = 2.75
UNLOAD_TIME_S = 2.75
RELEASE_TIME_S = 0.5
BASELINE_FORCE_N = 0.0


def demo_cycles(tendon, peak):
    cycles = []
    waveform = np.array(
        [
            0.0,
            LOAD_TIME_S,
            LOAD_TIME_S + UNLOAD_TIME_S,
            LOAD_TIME_S + UNLOAD_TIME_S + RELEASE_TIME_S,
        ]
    )
    for i in range(DEMO_CYCLES):
        tensions = np.full((len(waveform), 6), BASELINE_FORCE_N)
        tensions[1, tendon - 1] = peak
        cycles.append(Cycle(i + 1, waveform + i * waveform[-1], tensions, None, None))
    return cycles


def replay_input(path):
    files = [path] if path.is_file() else sorted(path.rglob("cycle_*.csv"))
    if not files or len({file.parent for file in files}) != 1:
        raise ValueError(
            "Select one cycle CSV or a directory containing one recorded run"
        )
    records = [read_cycle(file) for file in files]
    if len({record[1] for record in records}) != 1:
        raise ValueError("Recorded run changes active tendon")
    cycles = sorted((record[0] for record in records), key=lambda cycle: cycle.number)
    return files[0].parent.parent.name, records[0][1], cycles


def simulate(
    cycles, parameters, substeps, *, record_frame=None, record_state=None, robot=None
):
    if robot is None:
        robot = OverdampedSpiRob(**parameters, substeps=substeps)
    t0 = cycles[0].time[0]
    knots = np.concatenate([cycle.time - t0 for cycle in cycles])
    loads = np.concatenate([cycle.tensions for cycle in cycles])
    if np.any(np.diff(knots) < 0):
        raise ValueError("Cycle timestamps overlap")
    clipped = np.count_nonzero((loads < 0) | (loads > MAX_TENDON_FORCE_N))
    loads = np.clip(loads, 0, MAX_TENDON_FORCE_N)
    times = np.arange(int(np.ceil(knots[-1] / robot.frame_dt)) + 1) * robot.frame_dt
    load_times = np.arange(1, (len(times) - 1) * substeps + 1) * (
        robot.frame_dt / substeps
    )
    commands = np.stack(
        [np.interp(load_times, knots, column) for column in loads.T], axis=1
    )
    commands = commands.reshape(-1, substeps, loads.shape[1])
    ends = np.array([cycle.time[-1] - t0 for cycle in cycles])
    # Record dynamic state once per frame, preserving history across boundaries.
    poses = np.empty((len(times), 7))
    states = [robot.material.reference.copy()]
    next_cycle = 0
    for i, time in enumerate(times):
        if i:
            robot.advance_frame(commands[i - 1])
        if record_frame is not None:
            record_frame(time, robot.ends, robot.orientation[-1])
        if record_state is not None:
            tensions = np.array([np.interp(time, knots, column) for column in loads.T])
            record_state(time, robot, tensions)
        poses[i, :3] = robot.ends[-1]
        poses[i, 3:] = robot.orientation[-1]
        while next_cycle < len(ends) and (time >= ends[next_cycle] - 1e-9):
            states.append(robot.material.reference.copy())
            next_cycle += 1
    if not np.isfinite(poses).all():
        raise RuntimeError(
            "Nonfinite simulated pose. Check load, material parameters, and substeps."
        )
    # Align quaternion signs before interpolation.
    quaternions = poses[:, 3:].copy()
    flips = np.sum(quaternions[1:] * quaternions[:-1], axis=1) < 0
    quaternions[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    result = []
    for cycle in cycles:
        start, end = cycle.time[[0, -1]] - t0
        # Use the original cycle endpoints, with interpolation from solver frames.
        samples = np.r_[
            start, times[(times > start + 1e-9) & (times < end - 1e-9)], end
        ]
        tensions = np.stack([np.interp(samples, knots, col) for col in loads.T], axis=1)
        position = np.stack(
            [np.interp(samples, times, col) for col in poses[:, :3].T], axis=1
        )
        quaternion = np.stack(
            [np.interp(samples, times, col) for col in quaternions.T], axis=1
        )
        quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
        result.append(Cycle(cycle.number, samples, tensions, position, quaternion))
    old, new = np.asarray(states[:-1]), np.asarray(states[1:])
    dot = np.abs(np.sum(old * new, axis=2)) / (
        np.linalg.norm(old, axis=2) * np.linalg.norm(new, axis=2)
    )
    change = np.degrees(2 * np.arccos(np.clip(dot, 0, 1))).max(axis=1)
    if robot.contact is not None:
        print(
            f"Contact pair-substeps: {robot.contact.events}; peak penetration: {1000 * robot.contact.max_depth:.4f} mm",
            flush=True,
        )
    return result, change, int(clipped)


def default_parameters():
    return dict(
        stiffness=EQUILIBRIUM_MODULUS_PA,
        density=DENSITY_KG_M3,
        poisson_ratio=POISSON_RATIO,
        branch_ratio=BRANCH_RATIO,
        relaxation_time_s=RELAXATION_TIME_S,
        fractional_order=FRACTIONAL_ORDER,
        second_branch_ratio=SECOND_BRANCH_RATIO,
        second_relaxation_time_s=SECOND_RELAXATION_TIME_S,
        yield_angle_deg=YIELD_ANGLE_DEG,
        plastic_rate_s_inv=PLASTIC_RATE_S_INV,
        joint_limit_deg=JOINT_LIMIT_DEG,
        joint_limit_gain=JOINT_LIMIT_GAIN,
        damping_time_s=DAMPING_TIME_S,
        gravity_m_s2=GRAVITY_M_S2,
        tendon_order=TENDON_ORDER,
        moment_arm_fraction=MOMENT_ARM_FRACTION,
        geometry_file=str(GEOMETRY_FILE),
        output_hz=OUTPUT_HZ,
    )


def newton_args(cfg, output):
    from functools import partial
    from types import SimpleNamespace
    from spirob.config import damping_parameters
    from solvers.newton import SpiRob
    import inspect

    law = cfg["viscoelasticity"].get("model", "linear")
    if law == "none":
        law = "linear"
    if law not in ("linear", "maxwell", "fractional"):
        raise ValueError(
            "Newton supports linear, maxwell, or fractional; fractional-sls uses the overdamped solver"
        )
    plastic_model = cfg["plasticity"].get("model", "none")
    if plastic_model not in ("none", "angular"):
        raise ValueError(
            "Newton uses angular plasticity; historical rotational fits require --solver overdamped"
        )
    factory = None
    if plastic_model == "angular":
        from spirob.materials.plastic import AngularPlasticity

        values = {k: v for k, v in cfg["plasticity"].items() if k != "model"}
        factory = partial(AngularPlasticity, **values)
    visc = cfg["viscoelasticity"]
    allowed_visc = {
        "model",
        "branch_stiffness",
        "relaxation_time",
        "coefficient",
        "alpha",
        "history_seconds",
    }
    if visc.keys() - allowed_visc:
        raise ValueError(
            f"Unknown Newton viscoelasticity settings: {sorted(visc.keys() - allowed_visc)}"
        )
    elasticity = dict(cfg["elasticity"])
    E = elasticity.pop("youngs_modulus_pa", 1e6)
    options = dict(
        cfg["robot"],
        **cfg["mechanics"],
        **elasticity,
        substeps=cfg["solver"].get("substeps", 64),
    )
    options.update(damping_parameters(cfg))
    options["integration"] = cfg["solver"].get("integration", "xpbd_legacy")
    allowed = set(inspect.signature(SpiRob).parameters) - {
        "scene_objects",
        "joint_loads",
        "apply_body_loads",
    }
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown Newton settings: {sorted(unknown)}")
    return SimpleNamespace(
        constitutive=law,
        device=cfg["solver"].get("device", "cpu"),
        duration=cfg["run"].get("duration"),
        input=Path(cfg["run"]["input"]) if cfg["run"].get("input") else None,
        num_tendon=options.get("num_tendon", 6),
        ramp_time=options.get("ramp_time", 0.5),
        twist_stiffness=options.get("twist_stiffness"),
        output=output,
        equilibrium_stiffness=E,
        branch_stiffness=visc.get("branch_stiffness", [1e5] * 3),
        relaxation_time=visc.get("relaxation_time", [0.1, 1.0, 10.0]),
        fractional_coefficient=visc.get("coefficient", 0.01),
        alpha=visc.get("alpha", 0.3),
        history_seconds=visc.get("history_seconds", 2.0),
        robot_options=options,
        actuation=cfg.get("actuation", {}),
        usd=cfg["run"].get("usd", False),
        plasticity_factory=factory,
        plasticity_settings=dict(cfg["plasticity"]),
    )


def build_newton_robot(
    args, *, scene_objects=(), joint_loads=None, apply_body_loads=None
):
    """Construct the same configured model for batch and live sessions."""
    import warp as wp
    from spirob.geometry import read_link_geometry
    from spirob.materials.elastic import section_properties

    model = args.constitutive
    wp.set_device(args.device)
    options = dict(
        num_tendon=args.num_tendon,
        ramp_time=args.ramp_time,
        twist_stiffness=args.twist_stiffness,
    )
    options.update(getattr(args, "robot_options", {}))
    try:
        from solvers.newton import ViscoelasticSpiRob
        from spirob.materials import (
            Linear,
            GeneralizedMaxwell,
            FractionalKelvinVoigt,
        )

        if not np.isfinite(args.equilibrium_stiffness).all() or np.any(
            np.asarray(args.equilibrium_stiffness) <= 0
        ):
            raise ValueError("equilibrium stiffness must be finite and positive")
        options["stiffness"] = args.equilibrium_stiffness
        actuator = getattr(args, "actuation", {})
        routed = actuator.get("mode") == "routed"
        if routed:
            from solvers.routed import RoutedSpiRob
            from spirob.materials.warp_joint import Linear, GeneralizedMaxwell, FractionalKelvinVoigt
            if joint_loads is not None or apply_body_loads is not None:
                raise ValueError("Routed tendons supply their own load provider")
            if actuator.get("fixture") == "post":
                from scene import cylindrical_post
                scene_objects = (*scene_objects, cylindrical_post())
        if model == "linear":
            material = {}
            factory = Linear
        elif model == "maxwell":
            material = {
                "branch_stiffness": args.branch_stiffness,
                "relaxation_time": args.relaxation_time,
            }
            geometry = read_link_geometry(
                options.get("geometry_file") or DEFAULT_GEOMETRY,
                options.get("links", 20),
            )
            _, compliance = section_properties(*geometry)
            branch_stiffness = (
                np.asarray(args.branch_stiffness)[:, None] * 2 / compliance[None, :]
            )
            factory = lambda shape, dt: GeneralizedMaxwell(
                shape, dt, branch_stiffness, args.relaxation_time
            )
        else:
            material = {
                "coefficient": args.fractional_coefficient,
                "alpha": args.alpha,
                "history_seconds": args.history_seconds,
            }
            geometry = read_link_geometry(
                options.get("geometry_file") or DEFAULT_GEOMETRY,
                options.get("links", 20),
            )
            _, compliance = section_properties(*geometry)
            fractional_coefficient = args.fractional_coefficient * 2 / compliance
            factory = lambda shape, dt: FractionalKelvinVoigt(
                shape, dt, fractional_coefficient, args.alpha, args.history_seconds
            )
        load_options = {"joint_loads": joint_loads} if joint_loads is not None else {}
        if routed:
            cable_options = {key: actuator[key] for key in ("tip_shape", "k_len", "c_len", "max_pull")
                             if key in actuator}
            robot = RoutedSpiRob(**options, **cable_options, scene_objects=scene_objects,
                                 material_factory=factory)
        else:
            robot = ViscoelasticSpiRob(
                scene_objects=scene_objects, apply_body_loads=apply_body_loads,
                **load_options, **options, material_factory=factory,
                plasticity=getattr(args, "plasticity_factory", None),
            )
    except ValueError as exc:
        raise ValueError(str(exc))

    return robot, options, material


def build_simulation(
    config, *, scene_objects=(), joint_loads=None, apply_body_loads=None
):
    """Construct a fresh configured robot with optional Newton scene and load providers."""
    from spirob.config import overdamped_parameters, validate_runtime

    validate_runtime(config)
    if config["solver"]["name"] == "overdamped":
        if scene_objects or joint_loads is not None or apply_body_loads is not None:
            raise ValueError(
                "External scene and load providers require the Newton backend"
            )
        return OverdampedSpiRob(
            **overdamped_parameters(config),
            substeps=config["solver"].get("substeps", 4),
        )
    robot, _, _ = build_newton_robot(
        newton_args(config, None),
        scene_objects=scene_objects,
        joint_loads=joint_loads,
        apply_body_loads=apply_body_loads,
    )
    return robot
