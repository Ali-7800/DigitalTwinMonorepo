"""Fit a supported rod model using the shared fitting package."""

from pathlib import Path
import click
from spirob.config import (
    load_config,
    overdamped_parameters,
    damping_parameters,
    validate_runtime,
)
from spirob.paths import CONFIGS


@click.command(
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True}
)
@click.option(
    "--config",
    type=click.Path(exists=True, path_type=Path),
    default=CONFIGS,
    show_default=True,
)
@click.option("--input", "input_path", type=click.Path(exists=True, path_type=Path))
@click.option("--output", type=click.Path(path_type=Path))
@click.option("--generations", type=click.IntRange(min=1))
@click.option("--population", type=click.IntRange(min=4))
@click.option("--workers", type=click.IntRange(min=1))
@click.option("--seed", type=click.IntRange(min=1))
@click.option("--duration", type=click.FloatRange(min=0, min_open=True))
@click.option("--substeps", type=click.IntRange(min=1))
@click.option("--integration", type=click.Choice(["implicit", "xpbd_legacy"]))
@click.option(
    "--velocity-annealing-rate-s-inv", "--annealing-rate", type=click.FloatRange(min=0)
)
@click.option("--joint-damping", type=click.FloatRange(min=0))
@click.option("--damping-time-s", type=click.FloatRange(min=0))
@click.option("--device", multiple=True, help="Repeat for multiple Newton devices.")
@click.option(
    "--constitutive", type=click.Choice(["maxwell", "fractional", "fractional-sls"])
)
@click.pass_context
def main(
    ctx,
    config,
    input_path,
    output,
    generations,
    population,
    workers,
    seed,
    duration,
    substeps,
    integration,
    velocity_annealing_rate_s_inv,
    joint_damping,
    damping_time_s,
    device,
    constitutive,
):
    """Fit the configured model; additional research flags pass to its Click parser."""
    try:
        cfg = load_config(config)
        if integration is not None:
            cfg["solver"]["integration"] = integration
        for key, value in (
            ("velocity_annealing_rate_s_inv", velocity_annealing_rate_s_inv),
            ("joint_damping", joint_damping),
            ("damping_time_s", damping_time_s),
        ):
            if value is not None:
                cfg["solver"][key] = value
        validate_runtime(cfg)
        if cfg.get("actuation", {}).get("mode") == "routed":
            raise ValueError("Routed cable-pull fitting is unsupported; the Newton fitter requires force commands")
        if constitutive:
            cfg["viscoelasticity"]["model"] = constitutive
        settings = dict(cfg["fit"])
        path = input_path or cfg["run"].get("input")
        if path:
            settings["input"] = str(path)
        for name, value in (
            ("output", output),
            ("generations", generations),
            ("population", population),
            ("workers", workers),
            ("seed", seed),
            ("duration", duration),
        ):
            if value is not None:
                settings[name] = value
        argv = []
        if cfg["solver"]["name"] == "overdamped":
            from solvers.fit_rotational import main as fit

            if "input" not in settings:
                raise ValueError("Supply --input or run.input in the configuration")
            argv.append(str(settings.pop("input")))
            settings.setdefault(
                "fit_substeps", substeps or cfg["solver"].get("substeps", 4)
            )
            settings.setdefault("fit_hz", cfg["solver"].get("output_hz", 60))
            if cfg["plasticity"].get("model", "none") != "rotational":
                raise ValueError(
                    "The preserved rotational fitter requires plasticity.model=rotational"
                )
            base = overdamped_parameters(cfg)
        else:
            from solvers.fit_newton import main as fit

            law = cfg["viscoelasticity"].get("model", "maxwell")
            if law not in ("maxwell", "fractional"):
                raise ValueError(
                    "Choose a Maxwell or fractional configuration to fit Newton"
                )
            if cfg["plasticity"].get("model", "none") != "none":
                raise ValueError(
                    "The Newton viscoelastic fitter does not fit angular plasticity; use an overdamped rotational fit"
                )
            settings.setdefault(
                "substeps", substeps or cfg["solver"].get("substeps", 64)
            )
            settings["device"] = list(device) or [cfg["solver"].get("device", "cpu")]
            visc = cfg["viscoelasticity"]
            modulus = cfg["elasticity"].get("youngs_modulus_pa", 1e6)
            if law == "maxwell":
                branches = visc.get("branch_stiffness", [1e5])
                times = visc.get("relaxation_time", [1.0])
                if len(branches) != 1 or len(times) != 1:
                    raise ValueError(
                        "The preserved Newton fitter fits one Maxwell branch; use a single-branch config"
                    )
                settings.setdefault("initial", [modulus, branches[0], times[0]])
            else:
                if visc.get("history_seconds", 2.0) != 2.0:
                    raise ValueError(
                        "The preserved fractional fitter uses a 2-second history window"
                    )
                settings.setdefault(
                    "initial",
                    [modulus, visc.get("coefficient", 1e5), visc.get("alpha", 0.3)],
                )
            base = dict(cfg["robot"], **cfg["mechanics"])
            base.update(damping_parameters(cfg))
            base["integration"] = cfg["solver"].get("integration", "xpbd_legacy")
            base.update(
                {k: v for k, v in cfg["elasticity"].items() if k != "youngs_modulus_pa"}
            )
        search = {
            key: settings.pop(key) for key in ("initial", "bounds") if key in settings
        }
        for key, value in settings.items():
            flag = "--" + key.replace("_", "-")
            if value is True:
                argv.append(flag)
            elif value is not False and value is not None:
                argv.append(flag)
                argv.extend(
                    str(v)
                    for v in (value if isinstance(value, (list, tuple)) else [value])
                )
        argv.extend(ctx.args)
        if cfg["solver"]["name"] == "overdamped":
            if search:
                raise ValueError(
                    "Case-specific search bounds are defined in solvers/fit_rotational.py"
                )
            fit(argv, base_parameters=base)
        else:
            fit(law, argv, robot_options=base, fit_options=search)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
