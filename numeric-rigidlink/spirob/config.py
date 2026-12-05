"""Versioned JSON settings and lossless loading of historical fit configurations."""

from copy import deepcopy
import inspect
import json
from pathlib import Path
import numpy as np
from spirob.paths import CONFIGS, ROOT

VISC_KEYS = {
    "branch_ratio",
    "relaxation_time_s",
    "fractional_order",
    "second_branch_ratio",
    "second_relaxation_time_s",
    "bend_time_scale",
    "bend_memory_scale",
    "maxwell_total_bend",
}
NEWTON_DAMPING_DEFAULTS = {"velocity_annealing_rate_s_inv": 10.0, "joint_damping": 0.15}
OVERDAMPED_DAMPING_DEFAULTS = {"damping_time_s": 0.08}


def damping_parameters(config):
    defaults = (
        NEWTON_DAMPING_DEFAULTS
        if config["solver"]["name"] == "newton"
        else OVERDAMPED_DAMPING_DEFAULTS
    )
    return {key: config["solver"].get(key, value) for key, value in defaults.items()}


ELASTIC_KEYS = {"stiffness", "poisson_ratio", "shear_modulus_pa"}
ROBOT_KEYS = {
    "density",
    "geometry_file",
    "links",
    "length",
    "root_radius",
    "tip_radius",
    "num_tendon",
    "ramp_time",
}


def resolve_geometry(path):
    """Locate the standard measured geometry in a relocated checkout."""
    path = Path(path)
    if not path.exists() and path.name == "taper_arm_geometry_joint.csv":
        return ROOT / "assets" / path.name
    return path


def load_config(path=CONFIGS):
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "default.json"
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a JSON object")
    if "material_and_robot" in raw:
        config = from_legacy_fit(raw)
    elif "model_parameters" in raw:
        config = from_legacy_newton(raw)
    else:
        config = deepcopy(raw)
        if config.get("schema_version") != 1:
            raise ValueError(
                "Expected schema_version: 1 or a historical fit/config JSON"
            )
    allowed = {
        "schema_version",
        "solver",
        "robot",
        "elasticity",
        "viscoelasticity",
        "plasticity",
        "mechanics",
        "run",
        "fit",
        "actuation",
    }
    unknown = config.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
    for section in allowed - {"schema_version", "actuation"}:
        config.setdefault(section, {})
        if not isinstance(config[section], dict):
            raise ValueError(f"{section} must be an object")
    config["solver"].setdefault("name", "newton")
    config["solver"].setdefault("device", "cpu")
    if config["solver"]["name"] not in ("newton", "overdamped"):
        raise ValueError("solver.name must be newton or overdamped")
    if config["solver"]["name"] == "newton":
        # Absence identifies existing configs/fits; replay their original solver.
        config["solver"].setdefault("integration", "xpbd_legacy")
    # Accept previously saved versioned configs that placed this solver term
    # with the material settings; new configs save it under solver.
    legacy_time = config["plasticity"].pop("damping_time_s", None)
    if legacy_time is not None:
        config["solver"].setdefault("damping_time_s", legacy_time)
    for key, value in damping_parameters(config).items():
        config["solver"].setdefault(key, value)
    for section, key in (
        ("robot", "geometry_file"),
        ("run", "input"),
        ("run", "output"),
    ):
        value = config[section].get(key)
        if value:
            candidate = Path(value).expanduser()
            if not candidate.is_absolute():
                candidate = (path.parent / candidate).resolve()
            if key == "geometry_file":
                candidate = resolve_geometry(candidate)
            config[section][key] = str(candidate)
    _finite(config)
    return config


def _finite(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)
    elif isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Configuration numbers must be finite")


def from_legacy_fit(raw):
    from spirob.materials.joint import JointMaterial

    material_keys = set(inspect.signature(JointMaterial).parameters) - {
        "stiffness",
        "dt",
    }
    config = {
        key: {}
        for key in ("robot", "elasticity", "viscoelasticity", "plasticity", "mechanics")
    }
    config.update(
        schema_version=1,
        solver={
            "name": "overdamped",
            "substeps": raw.get("replay_substeps", raw.get("substeps", 4)),
            "device": "cpu",
        },
        run={"input": raw.get("source", raw.get("input"))},
    )
    for key, value in raw["material_and_robot"].items():
        if key in ("output_hz", "damping_time_s"):
            config["solver"][key] = value
        elif key in ELASTIC_KEYS:
            config["elasticity"]["youngs_modulus_pa" if key == "stiffness" else key] = (
                value
            )
        elif key in ROBOT_KEYS:
            config["robot"][key] = value
        elif key in VISC_KEYS:
            config["viscoelasticity"][key] = value
        elif key in material_keys:
            config["plasticity"][key] = value
        else:
            config["mechanics"][key] = value
    # A legacy VEP law carries zero-strength branches/rates when disabled.
    config["viscoelasticity"]["model"] = (
        "fractional-sls"
        if config["viscoelasticity"].get("fractional_order", 1) < 1
        else "maxwell"
    )
    config["plasticity"]["model"] = "rotational"
    return config


def from_legacy_newton(raw):
    model = raw.get(
        "constitutive",
        "fractional"
        if "alpha" in raw
        else "maxwell"
        if "branch_youngs_modulus_pa" in raw
        else "linear",
    )
    params = deepcopy(raw["model_parameters"])
    material = deepcopy(raw.get("material_parameters", {}))
    if "branch_youngs_modulus_pa" in raw:
        material.update(
            branch_stiffness=[raw["branch_youngs_modulus_pa"]],
            relaxation_time=[raw["relaxation_time_s"]],
        )
    if "fractional_modulus_pa_s_alpha" in raw:
        material.update(
            coefficient=raw["fractional_modulus_pa_s_alpha"],
            alpha=raw["alpha"],
            history_seconds=raw.get("history_seconds", 2),
        )
    # Older run JSONs mislabeled a default torsion spring as Young's modulus.
    # Their explicit elasticity block contains the actual applied joint values.
    if "joint_twist_stiffness_nm_rad" in raw.get("elasticity", {}):
        params["twist_stiffness"] = raw["elasticity"]["joint_twist_stiffness_nm_rad"]
    damping = {
        key: params.pop(key, raw.get("solver", {}).get(key, value))
        for key, value in NEWTON_DAMPING_DEFAULTS.items()
    }
    substeps = params.pop("substeps", 64)
    integration = params.pop(
        "integration", raw.get("solver", {}).get("integration", "xpbd_legacy")
    )
    elasticity = {
        "youngs_modulus_pa": params.pop("stiffness", 1e6),
        "poisson_ratio": params.pop("poisson_ratio", 0.5),
    }
    mechanics = {
        key: params.pop(key)
        for key in ("twist_stiffness", "joint_limit_deg")
        if key in params
    }
    actuator = deepcopy(raw.get("routed_actuation", {}))
    if "k_len" in params and "max_pull" in params:
        # The standalone tendon runner called its normalized shortening a force.
        actuator = {key: params.pop(key) for key in ("k_len", "c_len", "max_pull", "tip_shape")
                    if key in params}
        actuator.update(mode="routed", fixture=raw.get("fixture", "none"),
                        input_units="legacy_normalized",
                        legacy_command_scale=params.pop("command_scale", 1.0))
        params.pop("contact_object", None)
    return dict(
        **({"actuation": actuator} if actuator else {}),
        schema_version=1,
        solver={
            "name": "newton",
            "substeps": substeps,
            "device": raw.get("device", "cpu"),
            "integration": integration,
            **damping,
        },
        robot=params,
        elasticity=elasticity,
        viscoelasticity=dict(model=model, **material),
        plasticity=deepcopy(raw.get("plasticity", {"model": "none"})),
        mechanics=mechanics,
        run={
            "input": raw.get("actuation", {}).get("source")
            if raw.get("actuation", {}).get("source") != "default"
            else None,
            "duration": raw.get("requested_duration_s"),
        },
    )


def overdamped_parameters(config):
    from simulation import default_parameters
    from solvers.overdamped import OverdampedSpiRob
    from spirob.materials.joint import JointMaterial

    params = default_parameters()
    for section in ("robot", "mechanics", "plasticity", "viscoelasticity"):
        params.update(
            {key: value for key, value in config[section].items() if key != "model"}
        )
    params.update(
        {
            ("stiffness" if key == "youngs_modulus_pa" else key): value
            for key, value in config["elasticity"].items()
        }
    )
    params["output_hz"] = config["solver"].get("output_hz", params["output_hz"])
    params.update(damping_parameters(config))
    visc = config["viscoelasticity"].get("model", "none")
    if visc in ("none", "linear"):
        params.update(branch_ratio=0.0, second_branch_ratio=0.0, fractional_order=1.0)
    elif visc == "maxwell":
        params["fractional_order"] = 1.0
    elif visc != "fractional-sls":
        raise ValueError(
            "Overdamped viscoelasticity supports none, maxwell, or fractional-sls"
        )
    plastic = config["plasticity"].get("model", "none")
    if plastic == "none":
        params["plastic_rate_s_inv"] = 0.0
    elif plastic != "rotational":
        raise ValueError("Overdamped plasticity supports none or rotational")
    allowed = (
        set(inspect.signature(OverdampedSpiRob).parameters)
        | set(inspect.signature(JointMaterial).parameters)
    ) - {"dt", "material", "substeps"}
    unknown = params.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown overdamped parameters: {sorted(unknown)}")
    return params


def save_config(path, config):
    Path(path).write_text(
        json.dumps(config, indent=2, allow_nan=False, default=str) + "\n"
    )


def validate_runtime(config):
    """Reject misspelled or unsupported settings before constructing a simulation."""
    _finite(config)
    solver = config["solver"]
    actuator = config.get("actuation", {})
    if not isinstance(actuator, dict):
        raise ValueError("actuation must be an object")
    mode = actuator.get("mode", "force")
    if mode not in ("force", "routed"):
        raise ValueError("actuation.mode must be force or routed")
    if mode == "routed":
        if solver["name"] != "newton" or solver.get("integration") != "xpbd_legacy":
            raise ValueError("Routed tendons require the Newton XPBD solver")
        if config["plasticity"].get("model", "none") != "none":
            raise ValueError("The routed Warp materials support elastic and viscoelastic response")
        if actuator.get("fixture", "none") not in ("none", "post"):
            raise ValueError("fixture must be none or post")
        if actuator.get("input_units", "mm") not in ("mm", "legacy_normalized"):
            raise ValueError("input_units must be mm or legacy_normalized")
        supported = {"mode", "fixture", "tip_shape", "k_len", "c_len", "max_pull", "input_units"}
        if actuator.get("input_units") == "legacy_normalized":
            supported.add("legacy_command_scale")
            scale = actuator.get("legacy_command_scale", 1.0)
            if not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
                raise ValueError("legacy_command_scale must be finite and positive")
    else:
        supported = {"mode"}
    if actuator.keys() - supported:
        raise ValueError(f"Unknown {mode} actuation settings: {sorted(actuator.keys() - supported)}")
    defaults = (
        NEWTON_DAMPING_DEFAULTS
        if solver["name"] == "newton"
        else OVERDAMPED_DAMPING_DEFAULTS
    )
    integration_keys = {"integration"} if solver["name"] == "newton" else set()
    unknown = solver.keys() - {
        "name",
        "device",
        "substeps",
        "output_hz",
        *defaults,
        *integration_keys,
    }
    if solver["name"] == "newton" and solver.get("integration", "xpbd_legacy") not in (
        "implicit",
        "xpbd_legacy",
    ):
        raise ValueError("solver.integration must be implicit or xpbd_legacy")
    for key, value in damping_parameters(config).items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"solver.{key} must be finite and nonnegative")
    if unknown:
        raise ValueError(f"Unknown solver settings: {sorted(unknown)}")
    steps = solver.get("substeps", 64 if solver["name"] == "newton" else 4)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("solver.substeps must be a positive integer")
    hz = solver.get("output_hz", 60)
    if (
        isinstance(hz, bool)
        or not isinstance(hz, (int, float))
        or not np.isfinite(hz)
        or hz <= 0
    ):
        raise ValueError("solver.output_hz must be finite and positive")
    if solver["name"] == "newton" and hz != 60:
        raise ValueError("The preserved Newton backend records at 60 Hz")
    if solver["name"] == "overdamped" and solver.get("device", "cpu") != "cpu":
        raise ValueError("The overdamped backend runs on CPU")
    allowed_run = {
        "input",
        "output",
        "duration",
        "demo_cycles",
        "usd",
        "peak_force_N",
        "active_tendon",
    }
    unknown = config["run"].keys() - allowed_run
    if unknown:
        raise ValueError(f"Unknown run settings: {sorted(unknown)}")
