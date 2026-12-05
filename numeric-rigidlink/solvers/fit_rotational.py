"""Fit the rotational viscoelastic–plastic model to one recorded run."""

from spirob import cli_support as argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import csv
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import cma
import matplotlib.pyplot as plt
import numpy as np

from visualization.plots import OUTPUT, cycle_coordinates, cycle_stats
from spirob.config import resolve_geometry
from fitting.run import evaluate_generation
from fitting.objective import displacement_loss, cycle6_loss, CYCLE6_WEIGHTS
from simulation import SUBSTEPS, default_parameters, replay_input, simulate

# Fit shared bend yield and one Maxwell branch, keeping torsion, gravity,
# damping and joint stops at their preset values for a single-tendon fit.
BOUNDS = (
    (0.25e6, 6e6),  # Effective equilibrium modulus (Pa)
    (0.03, 12.0),   # Maxwell stiffness ratio
    (0.1, 50.0),    # Relaxation time (s)
    (0.4, 20.0),    # Bend yield angle (degrees)
    (0.04, 16.0),   # Plastic flow rate (1/s)
)
FIT_HZ = 40
FIT_SUBSTEPS = 1
GENERATIONS = 12
POPULATION = 14
WORKERS = 14
SEED = 42
INITIAL_SPREAD = 0.23


EXTRAS = {
    "single": (),
    "fractional": (("fractional_order", 0.85, (0.45, 1.0)),),
    "two-maxwell": (("second_branch_ratio", 0.25, (0.005, 12.0)),
                    ("second_relaxation_time_s", 12.0, (0.1, 100.0))),
}

EXTRAS["two-maxwell-friction"] = (*EXTRAS["two-maxwell"], ("routing_friction", 0.06, (0.0001, 0.8)))
EXTRAS["two-maxwell-eg"] = (*EXTRAS["two-maxwell"], ("shear_modulus_pa", 0.25e6, (0.02e6, 3e6)))
EXTRAS["two-maxwell-eg-mass"] = (*EXTRAS["two-maxwell-eg"], ("mass_scale", 1.0, (0.1, 10.0)))
EXTRAS["two-maxwell-eg-mass-geometry"] = (
    *EXTRAS["two-maxwell-eg-mass"],
    ("distal_moment_ratio", 1., (0.4, 1.25)),
    ("distal_yield_ratio", 1., (0.4, 1.6)),
    ("taper_slope_ratio", 1., (0.95, 1.05)),
    ("distal_bend_ratio", 1., (0.5, 4.)),
)
EXTRAS["two-maxwell-eg-hardening"] = (*EXTRAS["two-maxwell-eg"], ("hardening_ratio", 0.1, (0.001, 3.0)))
FOLD_SEARCH = (("fold_base_deg", 30., (12., 50.)), ("fold_tip_deg", 30., (8., 45.)),
               ("fold_gain", 8., (1., 32.)))
SOFTENING_SEARCH = (("softening_max", 0.20, (0.001, 0.80)),
                    ("softening_strain", 0.15, (0.005, 1.5)))
JOINT_SCALE_BOUNDS = (0.7, 1.4)
EXTRAS["joint-bending"] = ()
EXTRAS["joint-routing"] = ()
EXTRAS["joint-routing-all"] = EXTRAS["two-maxwell-eg-mass"]
ROUTING_FRACTION_BOUNDS = (0.4, 1.0)
EXTRAS["two-maxwell-flow"] = (*EXTRAS["two-maxwell"], ("plastic_exponent", 1., (0.3, 3.0)))


def parameter_vector(parameters, extras=()):
    return np.array([
        parameters["stiffness"], parameters["branch_ratio"], parameters["relaxation_time_s"],
        parameters["yield_angle_deg"][0], parameters["plastic_rate_s_inv"],
        *(parameters.get(key, default) for key, default, _ in extras),
    ])


FINAL_PROFILES = (
    ("distal_rate_ratio", (0.1, 10.)),
    ("distal_memory_ratio", (0.2, 5.)),
    ("spatial_yield_ratio", (0.25, 4.)),
    ("distal_relaxation_ratio", (0.2, 5.)),
)


def material_parameters(preset, values):
    if preset.get("final_joint_fit"):
        standard = preset.copy()
        del standard["final_joint_fit"]
        count = len(FINAL_PROFILES)
        result = material_parameters(standard, values[:-count])
        result.update({key: float(v) for (key, _), v in zip(FINAL_PROFILES, values[-count:], strict=True)})
        return result
    extras = EXTRAS[preset.get("fit_variant", "single")]
    params = {key: value for key, value in preset.items() if key not in ("fit_variant", "displacement_first", "cycle6_focus", "registered_fitness", "yield_joint_count")}
    if preset.get("fit_breakaway_history"):
        standard = preset.copy()
        del standard["fit_breakaway_history"]
        return dict(material_parameters(standard, values[:-1]), breakaway_history_ratio=float(values[-1]))
    if preset.get("fit_breakaway_profile"):
        standard = preset.copy()
        del standard["fit_breakaway_profile"]
        return dict(material_parameters(standard, values[:-1]), distal_breakaway_ratio=float(values[-1]))
    if preset.get("fit_sliding_ratio"):
        standard = preset.copy()
        del standard["fit_sliding_ratio"]
        return dict(material_parameters(standard, values[:-1]), sliding_threshold_ratio=float(values[-1]))
    if preset.get("fit_breakaway"):
        standard = preset.copy()
        del standard["fit_breakaway"]
        return dict(material_parameters(standard, values[:-1]), breakaway_gain=float(values[-1]) - 1.)
    if preset.get("fit_preload_bend"):
        standard = preset.copy()
        del standard["fit_preload_bend"]
        return dict(material_parameters(standard, values[:-1]), preload_bend_gain=float(values[-1]) - 1.)
    if preset.get("fit_tip_flow_exponent"):
        standard = preset.copy()
        del standard["fit_tip_flow_exponent"]
        return dict(material_parameters(standard, values[:-1]), tip_flow_exponent=float(values[-1]))
    if preset.get("fit_guide_span"):
        standard = preset.copy()
        del standard["fit_guide_span"]
        return dict(material_parameters(standard, values[:-1]), guide_span_fraction=float(values[-1]))
    if preset.get("fit_yield_spread"):
        standard = preset.copy()
        del standard["fit_yield_spread"]
        return dict(material_parameters(standard, values[:-1]), bend_yield_spread=float(values[-1]) - 1)
    if preset.get("fit_radial_flow_exponent"):
        standard = preset.copy()
        del standard["fit_radial_flow_exponent"]
        return dict(material_parameters(standard, values[:-1]), plastic_exponent=float(values[-1]))
    if preset.get("fit_time_profile"):
        standard = preset.copy()
        del standard["fit_time_profile"]
        return dict(material_parameters(standard, values[:-1]), distal_relaxation_ratio=float(values[-1]))
    if preset.get("fit_transient_yield"):
        standard = preset.copy()
        del standard["fit_transient_yield"]
        return dict(material_parameters(standard, values[:-1]), transient_yield_fraction=float(values[-1])-1)
    if preset.get("fit_stop_profile"):
        standard = preset.copy()
        del standard["fit_stop_profile"]
        return dict(material_parameters(standard, values[:-1]), distal_fold_gain_ratio=float(values[-1]))
    if preset.get("fit_stop_curve"):
        standard = preset.copy()
        del standard["fit_stop_curve"]
        return dict(material_parameters(standard, values[:-1]), fold_exponent=float(values[-1]))
    if preset.get("fit_stop_time"):
        standard = preset.copy()
        del standard["fit_stop_time"]
        return dict(material_parameters(standard, values[:-1]), fold_time_ratio=float(values[-1]))
    if preset.get("fit_stop_memory"):
        standard = preset.copy()
        del standard["fit_stop_memory"]
        return dict(material_parameters(standard, values[:-1]), fold_transient_ratio=float(values[-1])-1)
    if preset.get("fit_guide_curve"):
        standard = preset.copy()
        del standard["fit_guide_curve"]
        return dict(material_parameters(standard, values[:-1]), guide_curve_fraction=float(values[-1]))
    if preset.get("fit_axial"):
        standard = preset.copy()
        del standard["fit_axial"]
        return dict(material_parameters(standard, values[:-1]), axial_compliance_scale=float(values[-1])-1)
    if preset.get("fit_shear"):
        standard = preset.copy()
        del standard["fit_shear"]
        return dict(material_parameters(standard, values[:-1]), shear_compliance_scale=float(values[-1])-1)
    if preset.get("fit_reference_recovery"):
        standard = preset.copy()
        del standard["fit_reference_recovery"]
        return dict(material_parameters(standard, values[:-1]), bend_reference_recovery_s_inv=(float(values[-1])-1)/60)
    if preset.get("fit_bend_curve"):
        standard = preset.copy()
        del standard["fit_bend_curve"]
        return dict(material_parameters(standard, values[:-1]), large_bend_stiffness_ratio=float(values[-1]))
    if preset.get("fit_xy_yield"):
        standard = preset.copy()
        del standard["fit_xy_yield"]
        return dict(material_parameters(standard, values[:-1]), yield_xy_ratio=float(values[-1]))
    if preset.get("fit_xy_memory"):
        standard = preset.copy()
        del standard["fit_xy_memory"]
        return dict(material_parameters(standard, values[:-1]), memory_xy_ratio=float(values[-1]))
    if preset.get("fit_xy_bend"):
        standard = preset.copy()
        del standard["fit_xy_bend"]
        return dict(material_parameters(standard, values[:-1]), bend_xy_ratio=float(values[-1]))
    if preset.get("fit_mid_yield"):
        standard = preset.copy()
        del standard["fit_mid_yield"]
        return dict(material_parameters(standard, values[:-1]), mid_yield_factor=float(values[-1]))
    if preset.get("fit_radius_yield"):
        standard = preset.copy()
        del standard["fit_radius_yield"]
        return dict(material_parameters(standard, values[:-1]), spatial_yield_ratio=float(values[-1]))
    if preset.get("fit_yield_growth"):
        standard = preset.copy()
        del standard["fit_yield_growth"]
        return dict(material_parameters(standard, values[:-1]), isotropic_yield_growth=float(values[-1])-1)
    if preset.get("fit_radial_hardening"):
        standard = preset.copy()
        del standard["fit_radial_hardening"]
        return dict(material_parameters(standard, values[:-1]), hardening_ratio=float(values[-1])-1)
    if preset.get("fit_memory_profile"):
        standard = preset.copy()
        del standard["fit_memory_profile"]
        return dict(material_parameters(standard, values[:-1]), distal_memory_ratio=float(values[-1]))
    if preset.get("fit_rate_profile"):
        standard = preset.copy()
        del standard["fit_rate_profile"]
        return dict(material_parameters(standard, values[:-1]), distal_rate_ratio=float(values[-1]))
    if preset.get("fit_fold"):
        standard = preset.copy()
        del standard["fit_fold"]
        return dict(material_parameters(standard, values[:-3]),
                    **{key: float(v) for (key, _, _), v in zip(FOLD_SEARCH, values[-3:], strict=True)})
    if preset.get("fit_softening"):
        standard = preset.copy()
        del standard["fit_softening"]
        return dict(material_parameters(standard, values[:-2]),
                    **{name: float(value) for (name, _, _), value in zip(SOFTENING_SEARCH, values[-2:], strict=True)})
    if preset.get("yield_joint_count"):
        n = preset["yield_joint_count"]
        thresholds = values[-n:]
        # Reinsert the proximal threshold at the former shared-yield slot.
        standard = np.insert(values[:-n], 3, thresholds[0])
        standard_preset = dict(preset, yield_joint_count=0)
        return dict(material_parameters(standard_preset, standard), joint_bend_yield_deg=thresholds.tolist())
    if preset.get("fit_variant") == "joint-routing-all":
        count = 5 + len(extras)
        material = material_parameters(dict(preset, fit_variant="two-maxwell-eg-mass"), values[:count])
        return dict(material, joint_bend_scales=list(map(float, values[count:-2])),
                    moment_arm_fraction=float(values[-2]), tip_moment_fraction=float(values[-1]))
    if preset.get("fit_variant") == "joint-routing":
        return dict(params, joint_bend_scales=list(map(float, values[:-2])), moment_arm_fraction=float(values[-2]), tip_moment_fraction=float(values[-1]))
    if preset.get("fit_variant") == "joint-bending":
        return dict(params, joint_bend_scales=list(map(float, values)))
    modulus, ratio, tau, yield_deg, rate, *extra_values = map(float, values)
    params.update({key: value for (key, _, _), value in zip(extras, extra_values, strict=True)})
    return dict(
        params, stiffness=modulus, branch_ratio=ratio, relaxation_time_s=tau,
        yield_angle_deg=[yield_deg, yield_deg, preset["yield_angle_deg"][2]],
        plastic_rate_s_inv=rate,
    )


def observations(cycles, tendon):
    origin = cycles[0].time[0]
    return [(cycle.time - origin, *cycle_coordinates(cycle, cycles[0], tendon)) for cycle in cycles]


def align(model, measured, tendon):
    return [
        np.column_stack((
            time, force, displacement, rotation,
            np.interp(time, model_time, pred_displacement),
            np.interp(time, model_time, pred_rotation),
        ))
        for (time, force, displacement, rotation), (model_time, _, pred_displacement, pred_rotation)
        in zip(measured, observations(model, tendon), strict=True)
    ]


def initialize(cycles, tendon, measured, scales, preset, hz, substeps):
    global _training
    _training = cycles, tendon, measured, scales, preset, hz, substeps


def score(values, *, fine=False):
    cycles, tendon, measured, scales, preset, hz, substeps = _training
    params = material_parameters(preset, values)
    if not fine:
        params["output_hz"] = hz
    model, _, _ = simulate(cycles, params, SUBSTEPS if fine else substeps)
    if "registered_fitness" in preset:
        return float(np.sqrt(preset["registered_fitness"].terms(model).sum()))
    rows = align(model, measured, tendon)
    if preset.get("cycle6_focus"):
        return cycle6_loss(rows, scales)
    if preset.get("displacement_first"):
        return displacement_loss(rows, scales)
    joined = np.concatenate(rows)
    error = (joined[:, 4:6] - joined[:, 2:4]) / scales
    return float(np.sqrt(np.mean(error**2)))


def save_comparison(output, cycles, measured, fitted, tendon, *, holdout=False, cycle6_focus=False):
    fitted_rows = align(fitted, measured, tendon)
    metrics = []
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("cycle", "split", "time_s", "active_tendon_N", "measured_displacement_mm",
                         "measured_rotation_deg", "fitted_displacement_mm", "fitted_rotation_deg"))
        for i, (cycle, fit) in enumerate(zip(cycles, fitted_rows, strict=True)):
            split = "holdout" if holdout and i == len(cycles) - 1 else "train"
            if cycle6_focus and cycle.number not in (1, 6):
                split = "replay"
            writer.writerows((cycle.number, split, *row) for row in fit)
            err = np.sqrt(np.mean((fit[:, 4:6] - fit[:, 2:4])**2, axis=0))
            record = dict(cycle=cycle.number, split=split,
                          fitted_displacement_rmse_mm=float(err[0]), fitted_rotation_rmse_deg=float(err[1]))
            for name, series in (("measured", cycles), ("fitted", fitted)):
                stats = cycle_stats(series[i], series[0], tendon)
                record[f"{name}_end_displacement_mm"] = float(stats[5])
                record[f"{name}_loop_area_N_mm"] = float(stats[9])
            metrics.append(record)
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 6), layout="constrained")
    series = (("Measured", fitted_rows, "#243548", 2), ("Fitted", fitted_rows, "#bc592f", 4))
    for label, rows, color, col in series:
        for i, row in enumerate(rows):
            for axis, offset in zip(axes, (0, 1)):
                axis.plot(row[:, 0], row[:, col + offset], color=color, lw=1.2, label=label if i == 0 else None)
    for axis in axes:
        if holdout:
            axis.axvspan(fitted_rows[-1][0, 0], fitted_rows[-1][-1, 0], color="#85b3cc",
                         alpha=0.17, label="Held-out cycle")
        axis.grid(alpha=.22)
    axes[0].set_ylabel("Tip displacement (mm)")
    axes[1].set_ylabel("Tip rotation (°)")
    axes[1].set_xlabel("Time since run start (s)")
    axes[0].legend(ncol=4, fontsize=9, loc="upper center")
    fig.savefig(output / "pose_comparison.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
    for i, column in ((0, 0), (len(cycles) - 1, 1)):
        for label, rows, color, col in series:
            for axis, offset in zip(axes[:, column], (0, 1)):
                axis.plot(rows[i][:, col + offset], rows[i][:, 1], color=color, lw=1.4, label=label)
                axis.set_ylabel(f"Tendon {tendon} tension (N)")
                axis.set_xlabel(("Tip displacement (mm)", "Tip rotation (°)")[offset])
                axis.grid(alpha=.22)
        heading = "holdout" if holdout and column else "fit"
        axes[0, column].set_title(f"Cycle {cycles[i].number} · {heading}")
    axes[0, 0].legend(fontsize=9)
    fig.savefig(output / "loop_comparison.png", dpi=165)
    plt.close(fig)


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_progress(output, history):
    generation, low, middle, incumbent = np.asarray(history).T
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(generation[1:], middle[1:], color="#687c8d", lw=1, label="Population median")
    ax.plot(generation[1:], low[1:], color="#6d9ba1", lw=1, label="Generation best")
    ax.step(generation, incumbent, where="post", color="#a64f2b", lw=2, label="Best so far")
    ax.set(xlabel="Generation", ylabel="Normalized training RMSE")
    ax.grid(alpha=.22)
    ax.legend(fontsize=9)
    temporary = output / ".fitness.png"
    fig.savefig(temporary, dpi=150)
    plt.close(fig)
    temporary.replace(output / "fitness.png")


def main(argv=None, *, base_parameters=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="directory for one measured run")
    parser.add_argument("--output", type=Path, default=OUTPUT / "fit")
    parser.add_argument("--warm-start", type=Path, help="fit.json or best.json from a previous run")
    parser.add_argument("--generations", type=int, default=GENERATIONS, help="generations per search")
    parser.add_argument("--initial-sigma", type=float, help="Override the first CMA search step size in normalized log-parameter space")
    parser.add_argument("--restarts", type=int, default=0, help="additional independent searches")
    parser.add_argument("--population", type=int, default=POPULATION)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--fit-hz", type=int, default=FIT_HZ)
    parser.add_argument("--fit-substeps", type=int, default=FIT_SUBSTEPS)
    parser.add_argument("--snapshot-every", type=int, default=10)
    parser.add_argument("--finalists", type=int, default=8)
    parser.add_argument("--max-plastic-rate", type=float, default=BOUNDS[-1][1])
    parser.add_argument("--variant", choices=EXTRAS, default="single")
    parser.add_argument("--displacement-first", action="store_true")
    parser.add_argument("--cycle6-focus", action="store_true")
    parser.add_argument("--force-pose-3d", action="store_true")
    parser.add_argument("--fit-rate-profile", action="store_true")
    parser.add_argument("--fit-time-profile", action="store_true")
    parser.add_argument("--tune-stop-gain", action="store_true")
    parser.add_argument("--tune-softening-law", action="store_true", help="Tune both softening parameters during the targeted routing/material search")
    parser.add_argument("--fit-sliding-ratio", action="store_true")
    parser.add_argument("--fit-breakaway-history", action="store_true")
    parser.add_argument("--fit-breakaway-profile", action="store_true")
    parser.add_argument("--fit-breakaway", action="store_true")
    parser.add_argument("--fit-preload-bend", action="store_true")
    parser.add_argument("--fit-tip-flow-exponent", action="store_true")
    parser.add_argument("--fit-guide-span", action="store_true")
    parser.add_argument("--tune-second-time", action="store_true", help="Free the inherited second Maxwell time during a targeted routing/material fit")
    parser.add_argument("--fit-yield-spread", action="store_true")
    parser.add_argument("--max-radial-flow-exponent", type=float, default=EXTRAS["two-maxwell-flow"][-1][2][1],
                        help="Upper CMA bound for the base radial-flow exponent")
    parser.add_argument("--fit-radial-flow-exponent", action="store_true")
    parser.add_argument("--fit-transient-yield", action="store_true")
    parser.add_argument("--fit-stop-profile", action="store_true")
    parser.add_argument("--fit-stop-curve", action="store_true")
    parser.add_argument("--fit-stop-time", action="store_true")
    parser.add_argument("--fit-stop-memory", action="store_true")
    parser.add_argument("--fit-guide-curve", action="store_true")
    parser.add_argument("--fit-axial", action="store_true")
    parser.add_argument("--fit-shear", action="store_true")
    parser.add_argument("--fit-reference-recovery", action="store_true")
    parser.add_argument("--fit-bend-curve", action="store_true")
    parser.add_argument("--fit-xy-yield", action="store_true")
    parser.add_argument("--fit-xy-memory", action="store_true")
    parser.add_argument("--fit-xy-bend", action="store_true")
    parser.add_argument("--fit-mid-yield", action="store_true")
    parser.add_argument("--fit-radius-yield", action="store_true")
    parser.add_argument("--allow-yield-weakening", action="store_true")
    parser.add_argument("--fit-yield-growth", action="store_true")
    parser.add_argument("--fit-radial-hardening", action="store_true")
    parser.add_argument("--fit-memory-profile", action="store_true")
    parser.add_argument("--target-relaxation", action="store_true", help="Tune only the two Maxwell stiffness ratios and relaxation times")
    parser.add_argument("--target-routing-material", action="store_true", help="Refine modulus, routing fractions, yield, plastic rate and first Maxwell branch")
    parser.add_argument("--target-base-fold", action="store_true", help="Tune base fold onset and bending scales at joints 1–12 only")
    parser.add_argument("--fit-fold", action="store_true")
    parser.add_argument("--fit-softening", action="store_true")
    parser.add_argument("--joint-yields", action="store_true")
    parser.add_argument("--final-joint-fit", action="store_true", help="Optimize all selected parameter coordinates plus the four inherited active spatial profiles")
    parser.add_argument("--shakedown-weight", type=float, default=0., help="Squared-loss fraction on signed C1-to-C6 end-bend change (10 degree scale)")
    parser.add_argument("--release-weight", type=float, default=0., help="Fraction of squared loss on unloading relative pose changes")
    parser.add_argument("--restore-gap", action="store_true")
    parser.add_argument("--registration-reference", type=Path, help="Reference fit for consistent pose registration across searches")
    parser.add_argument("--mask-c1-unloading-rotation", action="store_true")
    parser.add_argument("--cycle6-pose-weight", type=float, default=.85)
    args = parser.parse_args(argv)
    if not 0 <= args.shakedown_weight < 1 or (args.shakedown_weight and not args.release_weight):
        parser.error("Shakedown weight requires the unloading-motion objective")
    if not 0 <= args.release_weight < 1 or (args.release_weight and (not args.restore_gap or not args.force_pose_3d or args.mask_c1_unloading_rotation)):
        parser.error("Relative unloading pose weight requires the unmasked 3D gap objective")
    if args.initial_sigma is not None and not (np.isfinite(args.initial_sigma) and args.initial_sigma > 0):
        parser.error("Initial CMA sigma must be finite and positive")
    if not 0 < args.cycle6_pose_weight < 1 or ((args.mask_c1_unloading_rotation or args.cycle6_pose_weight != .85) and not args.force_pose_3d):
        parser.error("The rotation mask and cycle weight require the 3D pose objective and a weight in (0,1)")
    if (args.joint_yields or args.restore_gap) and not args.force_pose_3d:
        parser.error("Joint yield and restored gap pilots require --force-pose-3d")
    if args.force_pose_3d and (args.variant != "joint-routing-all" or not args.cycle6_focus):
        parser.error("--force-pose-3d requires joint-routing-all and --cycle6-focus")
    if args.tune_softening_law and not (args.fit_softening and args.target_routing_material):
        parser.error("Targeted softening search requires an active softening law")
    if args.tune_second_time and (not args.target_routing_material or args.variant != "joint-routing-all"):
        parser.error("Second-time search requires a targeted joint-routing-all material fit")
    positive = (args.generations, args.workers, args.fit_hz, args.fit_substeps,
                args.snapshot_every, args.finalists, args.seed)
    if (min(positive) < 1 or args.population < 4 or args.restarts < 0
            or not np.isfinite(args.max_plastic_rate) or args.max_plastic_rate <= BOUNDS[-1][0]):
        parser.error("Use positive settings, population >= 4, nonnegative restarts, and a valid plastic-rate cap")
    if (args.output / "evaluations.csv").exists():
        parser.error("Choose a new output directory. Use --warm-start to start from an existing checkpoint.")
    name, tendon, cycles = replay_input(args.input)
    if len(cycles) < 2:
        parser.error("The run must have at least two cycles to hold out the final cycle")
    args.output.mkdir(parents=True, exist_ok=True)

    measured = observations(cycles, tendon)
    if args.cycle6_focus and [c.number for c in cycles] != list(range(1, 7)):
        parser.error("--cycle6-focus requires cycles 1 through 6")
    replay = cycles if args.cycle6_focus else cycles[:-1]
    train = measured[:len(replay)]
    scales = np.maximum(np.max(np.concatenate([np.column_stack(row[2:]) for row in train]), axis=0), 1e-9)
    extras = EXTRAS[args.variant]
    preset = dict(base_parameters or default_parameters(), fit_variant=args.variant, displacement_first=args.displacement_first)
    preset["cycle6_focus"] = args.cycle6_focus
    preset.update({key: default for key, default, _ in extras})
    extra_columns = [key for key, _, _ in extras]
    bounds = [*BOUNDS[:-1], (BOUNDS[-1][0], args.max_plastic_rate), *(bound for _, _, bound in extras)]
    columns = ["modulus_Pa", "branch_ratio", "relaxation_s", "yield_deg", "plastic_rate_s_inv", *extra_columns]
    start = parameter_vector(preset, extras)
    if args.warm_start:
        previous = json.loads(args.warm_start.read_text())
        warm = previous["material_and_robot"]
        if previous.get("variant") != args.variant and not (
                (previous.get("variant") == "two-maxwell-eg-mass" and args.variant == "two-maxwell-eg-mass-geometry")
                or (previous.get("variant") == "two-maxwell" and args.variant.startswith("two-maxwell-"))
                or (previous.get("variant") == "two-maxwell-eg" and args.variant.startswith("two-maxwell-eg-"))):
            warm = {**warm, **{key: default for key, default, _ in extras}}
        if args.variant.startswith("two-maxwell-eg") and "shear_modulus_pa" not in warm:
            warm["shear_modulus_pa"] = warm["stiffness"] / (2 * (1 + warm["poisson_ratio"]))
        start = parameter_vector(warm, extras)
    material_bounds, material_columns = bounds, columns
    if args.variant in ("joint-bending", "joint-routing", "joint-routing-all"):
        if not args.warm_start or args.restarts:
            parser.error("Joint bending pilot requires a fixed warm-start material and no restarts")
        from spirob.geometry import read_link_geometry
        preset.update(previous["material_and_robot"])
        preset["geometry_file"] = str(resolve_geometry(preset["geometry_file"]))
        # A warm start seeds fitted material coordinates; the selected solver
        # damping remains the explicit condition of the new fit.
        if base_parameters is not None:
            preset["damping_time_s"] = base_parameters["damping_time_s"]
        n = len(read_link_geometry(preset["geometry_file"])[0]) - 1
        start = np.array(preset.get("joint_bend_scales", np.ones(n)))
        bounds = [JOINT_SCALE_BOUNDS] * n
        columns = [f"joint_{i+1}_bend_scale" for i in range(n)]
    if args.variant in ("joint-routing", "joint-routing-all"):
        from fitting.objective import ForcePoseFitness, RegisteredFitness
        registration_fit = json.loads(args.registration_reference.read_text()) if args.registration_reference else previous
        reference = registration_fit["material_and_robot"].copy()
        reference.pop("joint_bend_scales", None)
        reference["geometry_file"] = str(resolve_geometry(reference["geometry_file"]))
        baseline, _, _ = simulate(cycles, reference, SUBSTEPS)
        fitness_class = ForcePoseFitness if args.force_pose_3d else RegisteredFitness
        preset["registered_fitness"] = fitness_class(cycles, baseline, tendon)
        if args.force_pose_3d:
            preset["registered_fitness"].cycle_weights = {1: 1-args.cycle6_pose_weight, 6: args.cycle6_pose_weight}
            preset["registered_fitness"].mask_unloading_rotation = args.mask_c1_unloading_rotation
        if args.restore_gap:
            preset["registered_fitness"].gap_weight = 0.30
            preset["registered_fitness"].shakedown_weight = args.shakedown_weight
            preset["registered_fitness"].release_weight = args.release_weight
        start = np.r_[start, preset["moment_arm_fraction"], preset.get("tip_moment_fraction", 0.8)]
        bounds += [ROUTING_FRACTION_BOUNDS]*2
        columns += ["base_moment_fraction", "tip_moment_fraction"]
    if args.variant == "joint-routing-all":
        start = np.r_[parameter_vector(preset, extras), start]
        bounds = material_bounds + bounds
        columns = material_columns + columns
    if args.joint_yields:
        preset["yield_joint_count"] = n
        thresholds = preset.get("joint_bend_yield_deg", np.full(n, start[3]))
        start = np.r_[np.delete(start, 3), thresholds]
        bounds = bounds[:3] + bounds[4:] + [BOUNDS[3]] * n
        columns = columns[:3] + columns[4:] + [f"joint_{i+1}_yield_deg" for i in range(n)]
    if args.fit_softening:
        if args.variant != "joint-routing-all" or args.joint_yields or "joint_bend_yield_deg" in preset:
            parser.error("Softening comparison requires a shared-yield joint-routing-all warm start")
        preset["fit_softening"] = True
        for name, default, bound in SOFTENING_SEARCH:
            start = np.append(start, preset.get(name, default))
            bounds.append(bound)
            columns.append(name)
    if args.fit_fold:
        if not args.fit_softening:
            parser.error("--fit-fold requires --fit-softening")
        preset["fit_fold"] = True
        for key, default, bound in FOLD_SEARCH:
            start = np.append(start, preset.get(key, default))
            bounds.append(bound)
            columns.append(key)
    if args.fit_rate_profile:
        if not args.fit_fold or args.target_routing_material or args.target_base_fold or args.restarts:
            parser.error("Rate profile needs a fold warm start and a dedicated search")
        preset["fit_rate_profile"] = True
        start = np.append(start, preset.get("distal_rate_ratio", 1.0))
        columns.append("distal_rate_ratio")
        bounds.append((0.1, 10.0))
    if args.fit_memory_profile:
        if not args.target_relaxation:
            parser.error("Memory profile requires a paired relaxation search")
        preset["fit_memory_profile"] = True
        start = np.append(start, preset.get("distal_memory_ratio", 1.))
        columns.append("distal_memory_ratio")
        bounds.append((0.2, 5.))
    if args.fit_radial_hardening:
        if not args.target_routing_material or not preset.get("radial_bend_yield"):
            parser.error("Hardening trial requires radial yield and the matched material search")
        preset["fit_radial_hardening"] = True
        start = np.append(start, 1 + preset.get("hardening_ratio", 0))
        columns.append("one_plus_hardening_ratio")
        bounds.append((1., 4.))
    if args.allow_yield_weakening and not args.fit_yield_growth:
        parser.error("Yield weakening requires --fit-yield-growth")
    if args.fit_yield_growth:
        if not args.target_routing_material or not preset.get("radial_bend_yield") or args.fit_radial_hardening:
            parser.error("Yield growth requires a dedicated radial yield material search")
        preset["fit_yield_growth"] = True
        start = np.append(start, 1 + preset.get("isotropic_yield_growth", 0))
        columns.append("one_plus_yield_growth")
        bounds.append((0.25 if args.allow_yield_weakening else 1., 4.))
    if args.fit_radius_yield:
        if not args.target_routing_material or not preset.get("radial_bend_yield") or args.fit_yield_growth or args.fit_radial_hardening:
            parser.error("Choose the dedicated radial yield material search")
        preset["fit_radius_yield"] = True
        start = np.append(start, preset.get("spatial_yield_ratio", 1))
        columns.append("spatial_yield_ratio")
        bounds.append((0.25, 4.))
    if args.fit_mid_yield:
        if not args.fit_radius_yield:
            parser.error("Mid-arm yield factor requires --fit-radius-yield")
        preset["fit_mid_yield"] = True
        start = np.append(start, preset.get("mid_yield_factor", 1.))
        columns.append("mid_yield_factor")
        bounds.append((0.4, 2.5))
    if args.fit_time_profile:
        if not args.target_relaxation or args.fit_memory_profile:
            parser.error("Time profile requires a dedicated relaxation search")
        preset["fit_time_profile"] = True
        start = np.append(start, preset.get("distal_relaxation_ratio", 1.))
        columns.append("distal_relaxation_ratio")
        bounds.append((0.2, 5.))
    if args.fit_xy_bend:
        if not args.target_routing_material:
            parser.error("Directional bending trial requires the matched routing/material search")
        preset["fit_xy_bend"] = True
        start = np.append(start, preset.get("bend_xy_ratio", 1.))
        columns.append("bend_xy_ratio")
        bounds.append((0.5, 2.))
    if args.fit_xy_memory:
        if not args.fit_xy_bend:
            parser.error("Directional Maxwell comparison requires --fit-xy-bend")
        preset["fit_xy_memory"] = True
        start = np.append(start, preset.get("memory_xy_ratio", 1.))
        columns.append("memory_xy_ratio")
        bounds.append((0.4, 2.5))
    if args.fit_xy_yield:
        if not args.fit_xy_bend or not preset.get("radial_bend_yield") or args.fit_xy_memory:
            parser.error("Choose a dedicated directional yield trial")
        preset["fit_xy_yield"] = True
        start = np.append(start, preset.get("yield_xy_ratio", 1.))
        columns.append("yield_xy_ratio")
        bounds.append((0.5, 2.))
    if args.fit_bend_curve:
        if not args.fit_xy_bend:
            parser.error("Bending curve trial requires the matched directional bending search")
        preset["fit_bend_curve"] = True
        start = np.append(start, preset.get("large_bend_stiffness_ratio", 1.))
        columns.append("large_bend_stiffness_ratio")
        bounds.append((0.2, 5.))
    if args.fit_reference_recovery:
        if not args.fit_xy_bend:
            parser.error("Reference recovery requires the matched directional bending search")
        preset["fit_reference_recovery"] = True
        start = np.append(start, 1 + 60*preset.get("bend_reference_recovery_s_inv", 0.))
        columns.append("one_plus_recovery_per_minute")
        bounds.append((1., 13.))
    if args.fit_shear:
        if not args.fit_xy_bend or not preset.get("center_guides"):
            parser.error("Joint shear trial requires the directional center-guide model")
        preset["fit_shear"] = True
        start = np.append(start, 1 + preset.get("shear_compliance_scale", 0.))
        columns.append("one_plus_shear_compliance")
        bounds.append((1., 11.))
    if args.fit_axial:
        if not args.fit_xy_bend or not preset.get("center_guides") or args.fit_shear:
            parser.error("Axial trial requires a dedicated directional center-guide search")
        preset["fit_axial"] = True
        start = np.append(start, 1 + preset.get("axial_compliance_scale", 0.))
        columns.append("one_plus_axial_compliance")
        bounds.append((1., 2.))
    if args.fit_guide_curve:
        if not args.fit_xy_bend or not preset.get("center_guides"):
            parser.error("Guide-curve trial requires a matched center-guide search")
        preset["fit_guide_curve"] = True
        middle = (preset["moment_arm_fraction"] + preset["tip_moment_fraction"]) / 2
        start = np.append(start, preset.get("guide_curve_fraction", middle))
        columns.append("guide_curve_fraction")
        bounds.append(ROUTING_FRACTION_BOUNDS)
    if args.fit_stop_memory:
        if not args.fit_xy_bend or not args.fit_fold:
            parser.error("Transient fold-stop comparison requires the directional fold model")
        preset["fit_stop_memory"] = True
        start = np.append(start, 1 + preset.get("fold_transient_ratio", 0.))
        columns.append("one_plus_fold_transient_ratio")
        bounds.append((1., 5.))
    if args.fit_stop_time:
        if not args.fit_stop_memory:
            parser.error("Independent fold relaxation time requires a relaxing fold stop")
        preset["fit_stop_time"] = True
        start = np.append(start, preset.get("fold_time_ratio", 1.))
        columns.append("fold_time_ratio")
        bounds.append((0.1, 10.))
    if args.fit_stop_curve:
        if not args.fit_stop_memory or args.fit_stop_time:
            parser.error("Fold closure curve requires the shared-time relaxing stop")
        preset["fit_stop_curve"] = True
        start = np.append(start, preset.get("fold_exponent", 1.))
        columns.append("fold_exponent")
        bounds.append((0.6, 2.5))
    if args.tune_stop_gain and not args.fit_stop_memory:
        parser.error("Fold-gain trial requires the relaxing stop")
    if args.fit_stop_profile:
        if not args.tune_stop_gain:
            parser.error("Fold-gain profile requires a matched global gain search")
        preset["fit_stop_profile"] = True
        start = np.append(start, preset.get("distal_fold_gain_ratio", 1.))
        columns.append("distal_fold_gain_ratio")
        bounds.append((0.25, 4.))
    if args.fit_transient_yield:
        if not args.fit_xy_bend:
            parser.error("Transient yield trial requires the matched directional search")
        preset["fit_transient_yield"] = True
        start = np.append(start, 1 + preset.get("transient_yield_fraction", 0.))
        columns.append("one_plus_transient_yield_fraction")
        bounds.append((1., 2.))
    if args.fit_radial_flow_exponent:
        if not args.target_routing_material or not preset.get("radial_bend_yield"):
            parser.error("Radial flow exponent requires a radial-yield routing/material fit")
        name, default, interval = EXTRAS["two-maxwell-flow"][-1]
        preset["fit_radial_flow_exponent"] = True
        start = np.append(start, preset.get(name, default))
        columns.append(name)
        if not np.isfinite(args.max_radial_flow_exponent) or args.max_radial_flow_exponent <= interval[0]:
            parser.error("Maximum radial-flow exponent must be finite and above the lower bound")
        bounds.append((interval[0], args.max_radial_flow_exponent))
    if args.fit_yield_spread:
        if not args.fit_radial_flow_exponent:
            parser.error("Bending yield spread requires the radial-flow exponent fit")
        preset["fit_yield_spread"] = True
        start = np.append(start, 1 + preset.get("bend_yield_spread", 0.))
        columns.append("one_plus_yield_spread")
        bounds.append((1., 1.75))
    if args.fit_guide_span:
        if not args.target_routing_material or not preset.get("center_guides"):
            parser.error("Guide span requires a targeted fit with guide routing")
        preset["fit_guide_span"] = True
        start = np.append(start, preset.get("guide_span_fraction", 1.))
        columns.append("guide_span_fraction")
        bounds.append((0.15, 1.))
    if args.fit_tip_flow_exponent:
        if not args.fit_radial_flow_exponent:
            parser.error("Tip exponent requires a fitted base radial-flow exponent")
        preset["fit_tip_flow_exponent"] = True
        start = np.append(start, preset.get("tip_flow_exponent", preset.get("plastic_exponent", 1.)))
        columns.append("tip_flow_exponent")
        bounds.append(EXTRAS["two-maxwell-flow"][-1][2])
    if args.fit_preload_bend:
        if not args.target_routing_material or not preset.get("center_guides"):
            parser.error("Preload bending fit requires guide routing")
        preset["fit_preload_bend"] = True
        start = np.append(start, 1. + preset.get("preload_bend_gain", 0.))
        columns.append("one_plus_preload_gain")
        bounds.append((1., 3.))
    if args.fit_breakaway:
        if not args.target_routing_material or not preset.get("center_guides"):
            parser.error("Joint breakaway fit requires guide routing")
        preset["fit_breakaway"] = True
        start = np.append(start, 1. + preset.get("breakaway_gain", 0.))
        columns.append("one_plus_breakaway_gain")
        bounds.append((1., 1.6))
    if args.fit_sliding_ratio:
        if not args.fit_breakaway:
            parser.error("Sliding threshold fit requires joint breakaway")
        preset["fit_sliding_ratio"] = True
        start = np.append(start, preset.get("sliding_threshold_ratio", 1.))
        columns.append("sliding_threshold_ratio")
        bounds.append((0.2, 1.))
    if args.fit_breakaway_profile:
        if not args.fit_breakaway:
            parser.error("Breakaway gain profile requires a fitted base gain")
        preset["fit_breakaway_profile"] = True
        start = np.append(start, preset.get("distal_breakaway_ratio", 1.))
        columns.append("distal_breakaway_ratio")
        bounds.append((0.25, 4.))
    if args.fit_breakaway_history:
        if not args.fit_breakaway:
            parser.error("Breakaway history requires joint breakaway")
        preset["fit_breakaway_history"] = True
        start = np.append(start, preset.get("breakaway_history_ratio", 1.))
        columns.append("breakaway_history_ratio")
        bounds.append((0.25, 4.))
    if args.final_joint_fit:
        if not (args.warm_start and args.target_routing_material and args.variant == "joint-routing-all"):
            parser.error("Final joint calibration requires the established full-model warm start")
        preset["final_joint_fit"] = True
        for key, bound in FINAL_PROFILES:
            if key in columns:
                parser.error(f"Duplicate final calibration coordinate: {key}")
            columns.append(key)
            bounds.append(bound)
            start = np.append(start, preset[key])
    loglow, loghigh = np.log(np.array(bounds)).T
    logspan = loghigh - loglow
    if (not np.isfinite(start).all() or np.any(start < np.array(bounds)[:, 0])
            or np.any(start > np.array(bounds)[:, 1])):
        parser.error("Starting parameters must be within the search bounds")

    training = (replay, tendon, train, scales, preset, args.fit_hz, args.fit_substeps)
    initialize(*training)
    best = (score(start), 0, start)
    candidates_by_search = [[best]]
    history = [(0, best[0], best[0], best[0])]
    total_generations = args.generations * (1 + args.restarts)
    config = dict(
        source=str(args.input.resolve()), active_tendon=tendon,
        variant=args.variant, displacement_first=args.displacement_first,
        train_cycles=[1, 6] if args.cycle6_focus else [cycle.number for cycle in replay],
        holdout_cycle=None if args.cycle6_focus else cycles[-1].number,
        cycle6_weights=CYCLE6_WEIGHTS if args.cycle6_focus else None,
        fit_substeps=args.fit_substeps, fit_hz=args.fit_hz, replay_substeps=SUBSTEPS,
        search_bounds=bounds, seed=args.seed, generations_per_search=args.generations,
        restarts=args.restarts, population=args.population, total_generations=total_generations,
        displacement_scale_mm=float(scales[0]), rotation_scale_deg=float(scales[1]),
        warm_start=str(args.warm_start.resolve()) if args.warm_start else None,
        damping_time_s=preset["damping_time_s"],
        warm_start_damping_time_s=previous["material_and_robot"].get("damping_time_s", 0.08) if args.warm_start else None,
    )
    if args.variant in ("joint-routing", "joint-routing-all"):
        from fitting.objective import SCALES, WEIGHTS
        config.update(cycle6_weights=None, registered_weights=WEIGHTS, registered_scales=SCALES.tolist())
    if args.force_pose_3d:
        from fitting.objective import POSE_SCALES, POSE_CYCLE_WEIGHTS
        config.update(objective="matched_force_3d_pose", registered_weights={c: [w/2, w/2] for c,w in preset["registered_fitness"].cycle_weights.items()}, registered_scales=POSE_SCALES.tolist())
    if args.force_pose_3d:
        config["cycle1_unloading_rotation_excluded_N"] = [5,20] if args.mask_c1_unloading_rotation else None
    if args.restore_gap:
        config.update(objective="matched_force_pose_plus_cycle6_displacement_gap", pose_weight=0.70, gap_weight=0.30, relative_gap_scale=0.13)
    if args.release_weight:
        from fitting.objective import RELEASE_SCALES
        config.update(objective="matched_pose_gap_and_unloading_motion", release_weight=args.release_weight,
                      release_scales=RELEASE_SCALES.tolist(), release_force_anchors=[20,10,5],
                      pose_weight=.70*(1-args.release_weight), gap_weight=.30*(1-args.release_weight))
    if args.shakedown_weight:
        for key in ("release_weight", "pose_weight", "gap_weight"):
            config[key] *= 1 - args.shakedown_weight
        config.update(objective="pose_gap_release_and_signed_shakedown", shakedown_weight=args.shakedown_weight, shakedown_scale_deg=10.)
    if args.registration_reference:
        config["registration_reference"] = str(args.registration_reference.resolve())
    active = np.arange(len(start))
    if args.target_base_fold or args.target_routing_material:
        if not args.fit_fold or args.restarts:
            parser.error("Targeted base fold requires --fit-fold and no restarts")
        names = ["fold_base_deg", *(f"joint_{i}_bend_scale" for i in range(1, 13))]
        if args.target_routing_material:
            if args.target_base_fold:
                parser.error("Choose one targeted search")
            names = ["modulus_Pa", "base_moment_fraction", "tip_moment_fraction",
                     "yield_deg", "plastic_rate_s_inv", "branch_ratio", "relaxation_s"]
        if args.fit_radius_yield:
            names.append("spatial_yield_ratio")
        if args.fit_xy_bend:
            names.append("bend_xy_ratio")
        if args.tune_stop_gain:
            names.append("fold_gain")
        if args.tune_softening_law:
            names.extend(key for key, _, _ in SOFTENING_SEARCH)
        if args.fit_breakaway_history:
            names.append("breakaway_history_ratio")
        if args.fit_breakaway_profile:
            names.append("distal_breakaway_ratio")
        if args.fit_sliding_ratio:
            names.append("sliding_threshold_ratio")
        if args.fit_breakaway:
            names.append("one_plus_breakaway_gain")
        if args.fit_preload_bend:
            names.append("one_plus_preload_gain")
        if args.fit_tip_flow_exponent:
            names.append("tip_flow_exponent")
        if args.fit_guide_span:
            names.append("guide_span_fraction")
        if args.tune_second_time:
            names.append("second_relaxation_time_s")
        if args.fit_yield_spread:
            names.append("one_plus_yield_spread")
        if args.fit_radial_flow_exponent:
            names.append("plastic_exponent")
        if args.fit_transient_yield:
            names.append("one_plus_transient_yield_fraction")
        if args.fit_stop_profile:
            names.append("distal_fold_gain_ratio")
        if args.fit_stop_curve:
            names.append("fold_exponent")
        if args.fit_stop_time:
            names.append("fold_time_ratio")
        if args.fit_stop_memory:
            names.append("one_plus_fold_transient_ratio")
        if args.fit_guide_curve:
            names.append("guide_curve_fraction")
        if args.fit_axial:
            names.append("one_plus_axial_compliance")
        if args.fit_shear:
            names.append("one_plus_shear_compliance")
        if args.fit_reference_recovery:
            names.append("one_plus_recovery_per_minute")
        if args.fit_bend_curve:
            names.append("large_bend_stiffness_ratio")
        if args.fit_xy_yield:
            names.append("yield_xy_ratio")
        if args.fit_xy_memory:
            names.append("memory_xy_ratio")
        if args.fit_mid_yield:
            names.append("mid_yield_factor")
        if args.fit_yield_growth:
            names.append("one_plus_yield_growth")
        if args.fit_radial_hardening:
            names.append("one_plus_hardening_ratio")
        active = np.array([columns.index(name) for name in names])
        config["optimized_parameters"] = names
    if args.fit_rate_profile:
        names = ["plastic_rate_s_inv", "distal_rate_ratio"]
        active = np.array([columns.index(name) for name in names])
        config["optimized_parameters"] = names
    if args.target_relaxation:
        if not args.fit_fold or args.restarts or args.fit_rate_profile or args.target_routing_material or args.target_base_fold:
            parser.error("Relaxation search requires a dedicated fold warm start")
        names = ["branch_ratio", "relaxation_s", "second_branch_ratio", "second_relaxation_time_s"]
        if args.fit_memory_profile:
            names.append("distal_memory_ratio")
        if args.fit_time_profile:
            names.append("distal_relaxation_ratio")
        active = np.array([columns.index(name) for name in names])
        config["optimized_parameters"] = names
    if args.final_joint_fit:
        active = np.arange(len(columns))
        config["optimized_parameters"] = columns.copy()
        config["held_out_cycles"] = [2, 3, 4, 5]
        expected = json.loads(args.warm_start.read_text())["training_score"]
        damping_changed = preset["damping_time_s"] != previous["material_and_robot"].get("damping_time_s", 0.08)
        config["damping_changed_from_warm_start"] = damping_changed
        if not damping_changed and not np.isclose(best[0], expected, atol=1e-8, rtol=1e-7):
            raise ValueError(f"Warm-start replay differs: {best[0]} versus {expected}")
    latest_snapshot = None

    def checkpoint(generation, winner, **extra):
        loss, found_at, values = winner
        return dict(config, generation=generation, best_generation=found_at,
                    material_and_robot=material_parameters(preset, values),
                    training_score=float(loss), latest_snapshot=latest_snapshot, **extra)

    save_json(args.output / "best.json", checkpoint(0, best, phase="search"))
    print(f"{name}: starting training loss {best[0]:.6f}", flush=True)
    with (
        (args.output / "evaluations.csv").open("x", newline="") as evaluations,
        (args.output / "progress.csv").open("x", newline="") as progress,
        ProcessPoolExecutor(max_workers=min(args.workers, args.population),
                            initializer=initialize, initargs=training) as pool,
    ):
        writer = csv.writer(evaluations)
        writer.writerow(("generation", "score", *columns))
        writer.writerow((0, best[0], *start))
        summary = csv.writer(progress)
        summary.writerow(("generation", "generation_best", "median", "best_so_far"))
        summary.writerow(history[0])
        evaluations.flush()
        progress.flush()
        for search in range(1 + args.restarts):
            # First exploit the supplied fit, then explore around the original
            # parameter scale, then refine the best basin found so far.
            if search == 0:
                center, spread = start, 0.12 if args.warm_start else INITIAL_SPREAD
            elif search % 2:
                center, spread = parameter_vector(preset, extras), 0.28
            else:
                center, spread = best[2], 0.09
            if args.target_routing_material:
                spread = 0.025
            if search == 0 and args.initial_sigma is not None:
                spread = args.initial_sigma
            initial = np.clip((np.log(center) - loglow) / logspan, 0, 1)
            strategy = cma.CMAEvolutionStrategy(initial[active], spread, {
                **({"CMA_stds": [6. if (args.tune_softening_law and columns[i] in ("softening_max", "softening_strain")) or (args.tune_second_time and columns[i] == "second_relaxation_time_s") or columns[i] in ("breakaway_history_ratio", "distal_breakaway_ratio", "sliding_threshold_ratio", "one_plus_breakaway_gain", "one_plus_preload_gain", "tip_flow_exponent", "guide_span_fraction", "one_plus_yield_spread", "plastic_exponent", "spatial_yield_ratio", "mid_yield_factor", "bend_xy_ratio", "memory_xy_ratio", "yield_xy_ratio", "large_bend_stiffness_ratio", "one_plus_recovery_per_minute", "one_plus_shear_compliance", "one_plus_axial_compliance", "guide_curve_fraction", "one_plus_fold_transient_ratio", "fold_time_ratio", "fold_exponent", "distal_fold_gain_ratio", "one_plus_transient_yield_fraction", "one_plus_yield_growth") else 1. for i in active]} if args.fit_radius_yield or args.fit_xy_bend else {}),
                "bounds": [0, 1], "popsize": args.population, "seed": args.seed + search, "verbose": -9,
            })
            def decode(candidate):
                values = center.copy()
                values[active] = np.exp(loglow[active] + candidate * logspan[active])
                return values

            def evaluate(population):
                return pool.map(score, population)

            stage_results = []
            for i in range(1, args.generations + 1):
                generation = search * args.generations + i
                values, scores = evaluate_generation(strategy, decode, evaluate)
                results = [(loss, generation, params) for loss, params in zip(scores, values)]
                stage_results.extend(results)
                generation_best = min(results, key=lambda result: result[0])
                if generation_best[0] < best[0]:
                    best = generation_best
                history.append((generation, generation_best[0], median(scores), best[0]))
                writer.writerows((g, loss, *params) for loss, g, params in results)
                summary.writerow(history[-1])
                for stream in (evaluations, progress):
                    stream.flush()
                    os.fsync(stream.fileno())
                save_json(args.output / "best.json", checkpoint(generation, best, phase="search"))
                print(f"Generation {generation}/{total_generations} · best training loss {best[0]:.6f}",
                      flush=True)
                if generation % args.snapshot_every == 0 or generation == total_generations:
                    save_progress(args.output, history)
                    snapshots = args.output / "snapshots"
                    snapshots.mkdir(exist_ok=True)
                    target = snapshots / f"g{generation:04d}"
                    with TemporaryDirectory(dir=snapshots) as temporary:
                        staged = Path(temporary) / "snapshot"
                        staged.mkdir()
                        parameters = material_parameters(preset, best[2])
                        coarse = dict(parameters, output_hz=args.fit_hz)
                        fitted, _, _ = simulate(replay, coarse, args.fit_substeps)
                        save_comparison(staged, replay, train, fitted, tendon, cycle6_focus=args.cycle6_focus)
                        latest_snapshot = target.relative_to(args.output).as_posix()
                        save_json(staged / "best.json", checkpoint(generation, best, phase="search"))
                        staged.rename(target)
                    save_json(args.output / "best.json", checkpoint(generation, best, phase="search"))
            candidates_by_search.append(stage_results)

        # Check the warm start, the best converged candidates and the best
        # candidate from each restart at the normal timestep before selecting.
        rankings = sorted((row for group in candidates_by_search for row in group), key=lambda result: result[0])
        per_search = [min(group, key=lambda result: result[0]) for group in candidates_by_search]
        shortlisted = []
        for result in [*per_search, *rankings[:args.finalists]]:
            if not any(np.allclose(result[2], previous[2], rtol=1e-5, atol=0) for previous in shortlisted):
                shortlisted.append(result)
        save_json(args.output / "best.json", checkpoint(total_generations, best, phase="reranking"))
        fine_scores = list(pool.map(partial(score, fine=True), [row[2] for row in shortlisted]))

    with (args.output / "fine_ranking.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("generation", "search_score", "fine_score", *columns))
        for (search_loss, generation, values), fine_loss in zip(shortlisted, fine_scores, strict=True):
            writer.writerow((generation, search_loss, fine_loss, *values))
    i = int(np.argmin(fine_scores))
    search_loss, winner_gen, winner = shortlisted[i]
    parameters = material_parameters(preset, winner)
    fitted, _, clipped = simulate(cycles, parameters, SUBSTEPS)
    save_comparison(args.output, cycles, measured, fitted, tendon, holdout=not args.cycle6_focus, cycle6_focus=args.cycle6_focus)
    held_out = align(fitted, measured, tendon)[-1]
    holdout_loss = float(np.sqrt(np.mean(((held_out[:, 4:6] - held_out[:, 2:4]) / scales)**2)))
    if args.displacement_first:
        holdout_loss = displacement_loss([held_out], scales)
    final = checkpoint(total_generations, (fine_scores[i], winner_gen, winner), phase="complete",
                       search_score=float(search_loss), holdout_score=None if args.cycle6_focus else holdout_loss,
                       clipped_load_values=clipped)
    save_json(args.output / "fit.json", final)
    save_json(args.output / "best.json", final)
    print(f"Saved final fit to {args.output} · training {fine_scores[i]:.6f}"
          + ("" if args.cycle6_focus else f" · holdout {holdout_loss:.6f}"),
          flush=True)


if __name__ == "__main__":
    main()

