"""Reconstruct the tapered SpiRob from a synchronized OptiTrack CSV."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

from br2_vision.algorithms.rod_tools import forward_path
from br2_vision.smoothing import Observations, SmoothingOptions, reconstruct
from elastica.rod.cosserat_rod import CosseratRod

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE.parents[1] / "numeric-rigidlink" / "taper_arm_geometry_joint.csv"
LINKS = np.array([3, 7, 11, 19])
BODIES = ("arm_base", "arm_L1", "arm_L2", "arm_L3", "arm_L4")


def read_frames(path, bodies=BODIES):
    frames = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            body = row["body"]
            if body not in bodies:
                continue
            if row["frame"] != "world":
                raise ValueError("Expected all rigid-body poses in the world frame")
            stamp = int(row["ros_stamp_ns"])
            frame = frames.setdefault(stamp, {})
            if body in frame:
                raise ValueError(f"Duplicate {body} at ROS stamp {stamp}")
            pose = [float(row[key]) for key in ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")]
            frame[body] = pose
    stamps = np.array(sorted(frames), dtype=np.int64)
    if not stamps.size:
        raise ValueError("No pose frames found")
    complete = [stamp for stamp in stamps if len(frames[stamp]) == len(bodies)]
    if not complete or complete[0] != stamps[0]:
        raise ValueError("The first captured frame must contain the base and all selected markers")
    poses = np.array([[frames[stamp][body] for body in bodies] for stamp in complete])
    if not np.isfinite(poses).all() or np.any(np.linalg.norm(poses[..., 3:], axis=-1) == 0):
        raise ValueError("Found a non-finite pose or zero quaternion")
    return (np.array(complete) - stamps[0]) * 1e-9, poses, len(stamps) - len(complete)


def unwrap_half_turns(quaternions):
    """Correct abrupt half-turns in a body frame, treating q and -q alike."""
    measured = Rotation.from_quat(quaternions)
    if len(measured) < 2:
        return measured, np.empty(0, dtype=int)
    jumps = measured[:-1].inv() * measured[1:]
    angles = jumps.magnitude()
    events = np.flatnonzero(angles >= np.deg2rad(150))
    corrected = measured.as_quat()
    # shortcut: assume inter-frame turns over 150 degrees are symmetry flips.
    # Use a characterized rigid-body symmetry axis if actual motion can cross it.
    offset = Rotation.identity()
    for event, stop in zip(events, np.r_[events[1:] + 1, len(measured)]):
        axis = jumps[event].as_rotvec() / angles[event]
        offset = Rotation.from_rotvec(-np.pi * axis) * offset
        corrected[event + 1:stop] = (measured[event + 1:stop] * offset).as_quat()
    return Rotation.from_quat(corrected), events + 1


def preprocess(poses, flip_marker_z=(), bodies=BODIES, flip_marker_y=()):
    base = Rotation.from_quat(poses[0, 0, 3:])
    centers = base.inv().apply(
        (poses[:, 1:, :3] - poses[0, 0, :3]).reshape(-1, 3)
    ).reshape(-1, len(bodies) - 1, 3)
    # A centered five-sample median rejects isolated position spikes. Frame zero
    # retains its measured position. Keep all orientations at capture rate.
    centers[1:] = median_filter(centers, size=(5, 1, 1), mode="nearest")[1:]
    align = Rotation.from_rotvec([np.pi, 0, 0])
    frames, flips = [], []
    for index in range(1, len(bodies)):
        marker, events = unwrap_half_turns(poses[:, index, 3:])
        if bodies[index] in flip_marker_z:
            marker = marker * Rotation.from_rotvec([0, 0, np.pi])
            flips.append((bodies[index], 0))
        if bodies[index] in flip_marker_y:
            marker = marker * Rotation.from_rotvec([0, np.pi, 0])
            flips.append((bodies[index], 0))
        frames.append((base.inv() * marker * align).as_matrix())
        flips.extend((bodies[index], int(frame)) for frame in events)
    return centers, np.stack(frames, axis=1), flips


def fit_rest_window(lengths, centers, frames, base_director, links=LINKS):
    """Fit one reference to a stationary window, up to the last measured link."""
    count = links[-1]
    dl = lengths[:count]
    h = (dl[1:] + dl[:-1]) / 2
    base = Rotation.from_matrix(base_director)
    target = centers.mean(axis=0)
    rotations = [Rotation.from_matrix(series) for series in frames.swapaxes(0, 1)]
    means = Rotation.concatenate([series.mean() for series in rotations])
    # RMS per coordinate, with floors for marker registration uncertainty.
    pos_sd = np.maximum(0.0001, centers.std(axis=0))
    ang_sd = np.maximum(np.deg2rad(0.25), [
        np.sqrt(np.mean((mean.inv() * series).as_rotvec() ** 2))
        for mean, series in zip(means, rotations)
    ])
    nominal = np.array([0., 0., 1.])

    def geometry(x):
        shear = x[:3 * count].reshape(count, 3) + nominal
        director = base * Rotation.from_rotvec(np.vstack((
            np.zeros(3), x[3 * count:].reshape(-1, 3))))
        positions = np.cumsum(dl[:, None] * director.apply(shear), axis=0)
        kappa = (director[:-1].inv() * director[1:]).as_rotvec() / h[:, None]
        return shear, director, positions, kappa

    def residual(x):
        shear, director, positions, kappa = geometry(x)
        # Weak nominal-strain priors and a 30 mm smoothing length.
        # Quadrature uses lengths between the actual strain samples.
        shear_scale = np.array([0.10, 0.10, 0.05])
        return np.concatenate([v.ravel() for v in (
            (positions[links - 1] - target) / pos_sd,
            (means.inv() * director[links - 1]).as_rotvec() / ang_sd[:, None],
            np.sqrt(dl[:, None] / dl.sum()) * (shear - nominal) / shear_scale,
            np.sqrt(h[:, None] / dl.sum()) * kappa / 5.,
            0.03 * np.diff(shear, axis=0) / np.sqrt(h[:, None] * dl.sum()) / shear_scale,
            0.03 * np.diff(kappa, axis=0) / np.sqrt(dl[1:-1, None] * dl.sum()) / 5.,
        )])

    fit = least_squares(residual, np.zeros(6 * count - 3))
    if not fit.success:
        raise RuntimeError(f"Rest calibration failed: {fit.message}")
    shear, directors, position, kappa = geometry(fit.x)
    if count == len(lengths):
        return np.vstack((np.zeros(3), position)).T, directors
    # Continue all six material strains across the unmeasured tip.
    tip_spacing = (dl[-1] + lengths[-1]) / 2
    tip_director = directors[-1] * Rotation.from_rotvec(kappa[-1] * tip_spacing)
    tip = position[-1] + lengths[-1] * tip_director.apply(shear[-1])
    return np.vstack((np.zeros(3), position, tip)).T, Rotation.concatenate(
        [directors, tip_director])


def make_rod(geometry, centers, frames, youngs_modulus, links=LINKS, truncate=False):
    with geometry.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row["Link"] != "Base"]
    nodes = np.r_[0, [float(row["Measured distance"]) / 1000 for row in rows]]
    lengths = np.diff(nodes)
    outer = np.array([float(row["Outer diameter (mm)"]) / 2000 for row in rows])
    if (
        [row["Link"].strip() for row in rows] != [f"Link {i}" for i in range(1, 20)] + ["Tip"]
        or not np.isfinite([lengths, outer]).all()
        or np.any(lengths <= 0)
        or np.any(outer <= 0)
    ):
        raise ValueError("Expected the simulation's 19 tapered links and tip element")
    if truncate:
        end = links[-1]
        nodes, lengths, outer = nodes[:end + 1], lengths[:end], outer[:end]
    midpoints = (nodes[1:] + nodes[:-1]) / 2
    rod = CosseratRod.straight_rod(
        len(lengths), np.zeros(3), np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]), nodes[-1], outer, 172.5,
        youngs_modulus=youngs_modulus, shear_modulus=youngs_modulus / 3,
        position=np.vstack((np.zeros((2, len(nodes))), -nodes)),
    )

    rest_positions, rest_frames = fit_rest_window(
        lengths, centers, frames, rod.director_collection[:, :, 0].T, links)
    rod.position_collection[:] = rest_positions
    rod.director_collection[:] = rest_frames.as_matrix().transpose(2, 1, 0)

    # Use nominal lengths, so the rest strain includes real setup offsets.
    shear = rest_frames.inv().apply(np.diff(rest_positions, axis=1).T / lengths[:, None]).T
    kappa = (rest_frames[:-1].inv() * rest_frames[1:]).as_rotvec().T / np.diff(midpoints)
    rod.rest_sigma[:] = rod.sigma[:] = shear - np.array([[0.0], [0.0], [1.0]])
    rod.rest_kappa[:] = rod.kappa[:] = kappa

    # Use solid circular links with adjacent-link series compliance.
    area = np.pi * outer**2
    moment = np.pi / 4 * outer**4
    shear_modulus = youngs_modulus / 3
    rod.shear_matrix[0, 0] = rod.shear_matrix[1, 1] = (27 / 28) * shear_modulus * area
    rod.shear_matrix[2, 2] = youngs_modulus * area
    joint_moment = (lengths[:-1] + lengths[1:]) / (
        lengths[:-1] / moment[:-1] + lengths[1:] / moment[1:]
    )
    rod.bend_matrix[0, 0] = rod.bend_matrix[1, 1] = youngs_modulus * joint_moment
    rod.bend_matrix[2, 2] = 2 * shear_modulus * joint_moment

    positions = rest_positions.copy()
    directors = rod.director_collection.copy()
    forward_path(lengths, shear, kappa, positions, directors)
    np.testing.assert_allclose(positions, rest_positions, atol=1e-10)
    np.testing.assert_allclose(directors, rod.director_collection, atol=1e-10)
    return rod, nodes, midpoints


def solve_frames(rod, nodes, midpoints, centers, frames, options, links=LINKS):
    results = []
    for i, (points, orientations) in enumerate(zip(centers, frames)):
        observation = Observations(nodes[links], points.T, midpoints[links - 1],
                                   orientations.transpose(2, 1, 0))
        fit_options = replace(options, relative_tolerance=1e-9) if i == 0 else options
        previous_cost = None
        for attempt in range(1, 1001 if i == 0 else 2):
            result = reconstruct(rod, observation, options=fit_options)
            cost = result.outer_cost_history[-1]
            if previous_cost is not None:
                cost_change = abs(cost - previous_cost) / max(abs(previous_cost), 1e-12)
                curvature_change = np.max(np.abs(result.kappa - rod.kappa))
                shear_change = np.max(np.abs(result.shear - previous_shear))
                stable = cost_change <= 1e-4 and curvature_change <= 1e-3 and shear_change <= 1e-5
            # Update the warm start, keeping the calibrated reference fixed.
            rod.position_collection[:] = result.position
            rod.director_collection[:] = result.director
            rod.sigma[:] = result.shear
            rod.sigma[2] -= 1
            rod.kappa[:] = result.kappa
            if i != 0:
                break
            if previous_cost is not None and stable:
                print(f"Frame zero stabilized after {attempt} fits: relative cost {cost_change:.3g}, "
                      f"curvature {curvature_change:.3g} rad/m, shear/stretch {shear_change:.3g}")
                break
            previous_cost = cost
            previous_shear = result.shear.copy()
        else:
            raise RuntimeError(f"First-frame fit did not stabilize: {cost_change}, {curvature_change}, {shear_change}")
        results.append(result)
        if i == 0 or (i + 1) % 250 == 0 or i == len(centers) - 1:
            print(f"Reconstructed {i + 1}/{len(centers)} frames", flush=True)
    return results


def save_results(output, time, nodes, midpoints, rod, rest_position, centers, frames, results, indices, flips, links=LINKS):
    position = np.stack([result.position.T for result in results])
    director = np.stack([result.director.transpose(2, 1, 0) for result in results])
    shear = np.stack([result.shear.T for result in results])
    kappa = np.stack([result.kappa.T for result in results])
    rest_shear = rod.rest_sigma.T + [0, 0, 1]
    rest_kappa = rod.rest_kappa.T.copy()
    position_error = np.linalg.norm(position[:, links] - centers, axis=-1)
    measured = Rotation.from_matrix(frames.reshape(-1, 3, 3))
    fitted = Rotation.from_matrix(director[:, links - 1].reshape(-1, 3, 3))
    orientation_error = (measured.inv() * fitted).magnitude().reshape(-1, len(links))
    shear_delta, kappa_delta = shear - rest_shear, kappa - rest_kappa
    if rod.n_elems > links[-1]:
        np.testing.assert_allclose(rest_kappa[-1], rest_kappa[-2], atol=1e-10)
        np.testing.assert_allclose(rest_shear[-1], rest_shear[-2], atol=1e-10)
    if not all(np.isfinite(values).all() for values in (position, director, shear, kappa)):
        raise RuntimeError("Reconstruction contains non-finite poses or strains")
    if np.any(shear[..., 2] <= 0):
        raise RuntimeError("Reconstruction contains a negative axial stretch; reduce step size")

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "reconstruction.npz",
        time_s=time, capture_index=indices, node_s_m=nodes, element_s_m=midpoints,
        joint_s_m=nodes[1:-1], radius_m=rod.radius, measured_links=links,
        position_m=position, rest_position_m=rest_position, material_to_base=director,
        measured_position_m=centers, measured_material_to_base=frames,
        shear_stretch=shear, kappa_rad_m=kappa, rest_shear_stretch=rest_shear,
        rest_kappa_rad_m=rest_kappa, shear_stretch_delta=shear_delta, kappa_delta_rad_m=kappa_delta,
        marker_position_error_m=position_error, marker_orientation_error_rad=orientation_error,
        orientation_flip_body=np.array([body for body, _ in flips], dtype=str),
        orientation_flip_capture_index=np.array([index for _, index in flips], dtype=int),
        iterations=np.array([r.inner_iterations for r in results]),
        outer_iterations=np.array([len(r.outer_cost_history) - 1 for r in results]),
        outer_stop_reason=np.array([r.outer_stop_reason for r in results]),
        outer_initial_cost=np.array([r.outer_cost_history[0] for r in results]),
        base_shear_stretch=shear[:, 0],
        base_shear_stretch_delta=shear_delta[:, 0],
        base_kappa_rad_m=kappa[:, 0],
        base_kappa_delta_rad_m=kappa_delta[:, 0],
        final_cost=np.array([r.outer_cost_history[-1] for r in results]),
        stop_reason=np.array([r.stop_reason for r in results]),
    )
    with (output / "strains.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["capture_index", "time_s", "element", "element_s_m", "joint_s_m",
             "shear_1", "shear_2", "stretch", "bend_1_rad_m", "bend_2_rad_m", "twist_rad_m",
             "delta_shear_1", "delta_shear_2", "delta_stretch",
             "delta_bend_1_rad_m", "delta_bend_2_rad_m", "delta_twist_rad_m"]
        )
        for frame, stamp in enumerate(time):
            for i, s in enumerate(midpoints):
                joint_s = nodes[i + 1] if i < len(rest_kappa) else ""
                bend = kappa[frame, i] if joint_s != "" else ("",) * 3
                delta_bend = kappa_delta[frame, i] if joint_s != "" else ("",) * 3
                writer.writerow(
                    [indices[frame], stamp, i + 1, s, joint_s,
                     *shear[frame, i], *bend, *shear_delta[frame, i], *delta_bend]
                )

    limits = sum(r.outer_stop_reason == "iteration_limit" for r in results)
    print(f"Frames reaching outer iteration limit: {limits}/{len(time)}")
    print(f"Marker position RMS: {1e3 * np.sqrt(np.mean(position_error**2)):.3f} mm")
    print(f"Marker orientation RMS: {np.degrees(np.sqrt(np.mean(orientation_error**2))):.2f} deg")
    return position, director, shear_delta, kappa_delta


def video_frame_indices(time, fps):
    # The strain solve uses capture timestamps. The video uses a constant-rate
    # nearest capture so it plays at recording speed without plotting 117 fps.
    ticks = np.arange(int(np.ceil(time[-1] * fps)) + 1) / fps
    after = np.clip(np.searchsorted(time, ticks), 0, len(time) - 1)
    before = np.maximum(after - 1, 0)
    return np.where(ticks - time[before] <= time[after] - ticks, before, after)


def render_video(path, time, nodes, midpoints, radius, centers, rest_position, position, director,
                 shear_delta, kappa_delta, fps, endpoint_label="Tip"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(14, 9), layout="constrained")
    grid = fig.add_gridspec(4, 3, width_ratios=(1.9, 1, 1))
    scene = fig.add_subplot(grid[:, 0], projection="3d")
    rest, = scene.plot(*rest_position.T, "--", color="0.65", label="Calibrated rest")
    rod_line, = scene.plot([], [], [], color="#176f8d", lw=1.5, label="Reconstruction")
    marker, = scene.plot([], [], [], "o", color="#c66432", ms=5, label="Measured centers")
    surface = Poly3DCollection([], facecolor="#71b8ca", alpha=0.35, linewidth=0)
    scene.add_collection3d(surface)
    all_points = np.concatenate((position, centers), axis=1)
    low = all_points.min(axis=(0, 1)) - radius.max()
    high = all_points.max(axis=(0, 1)) + radius.max()
    scene.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
              xlabel="Base x (m)", ylabel="Base y (m)", zlabel="Base z (m)")
    scene.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
    scene.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
    scene.set_box_aspect(high - low)
    scene.view_init(elev=20, azim=-55)
    scene.legend(handles=[rest, rod_line, marker], loc="upper left", fontsize=8)

    plots = []
    for col, (s, values, labels) in enumerate((
        (midpoints, shear_delta, ("Shear 1", "Shear 2", "Axial stretch")),
        (nodes[1:-1], kappa_delta, ("Bend 1 (rad/m)", "Bend 2 (rad/m)", "Twist (rad/m)")),
    ), 1):
        for row, label in enumerate(labels):
            ax = fig.add_subplot(grid[row, col])
            maximum = max(float(np.abs(values[..., row]).max()) * 1.08, 1e-6)
            ax.set(xlim=(0, nodes[-1]), ylim=(-maximum, maximum), title=label)
            ax.axhline(0, color="0.75", lw=0.8)
            ax.grid(alpha=0.25)
            if row == 2:
                ax.set_xlabel("Rest arc length (m)")
            line, = ax.plot(s, values[0, :, row], color=("#176f8d", "#805683")[col - 1])
            plots.append((line, values[:, :, row]))
    tip_position = position[:, -1] * 1000
    tip_quaternion = Rotation.from_matrix(director[:, -1]).as_quat()
    # Choose adjacent quaternion signs consistently across the recording.
    flips = np.sum(tip_quaternion[1:] * tip_quaternion[:-1], axis=1) < 0
    tip_quaternion[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]

    pose_plots = []
    for col, (values, labels, heading) in enumerate((
        (tip_position, ("x", "y", "z"), f"{endpoint_label} position in base frame (mm)"),
        (tip_quaternion, ("qx", "qy", "qz", "qw"), f"{endpoint_label} quaternion (local to base)"),
    ), 1):
        ax = fig.add_subplot(grid[3, col])
        for trace, label in zip(values.T, labels):
            ax.plot(time, trace, lw=1, label=label)
        cursor = ax.axvline(time[0], color="0.35", lw=0.8)
        ax.set(title=heading, xlabel="Capture time (s)")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", ncols=len(labels), fontsize=8)
        pose_plots.append(cursor)

    title = fig.suptitle("")
    angles = np.arange(10) * 2 * np.pi / 10
    circle = np.stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)), axis=1)
    local_rings = radius[:, None, None] * circle
    video_indices = video_frame_indices(time, fps)
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    temp_path = path.with_name(path.stem + ".partial.mp4")
    try:
        with writer.saving(fig, str(temp_path), dpi=100):
            for count, frame in enumerate(video_indices):
                rod_line.set_data_3d(*position[frame].T)
                marker.set_data_3d(*centers[frame].T)
                rings = local_rings @ director[frame].transpose(0, 2, 1)
                start = position[frame, :-1, None, :] + rings
                end = position[frame, 1:, None, :] + rings
                panels = np.stack((start, np.roll(start, -1, axis=1),
                                   np.roll(end, -1, axis=1), end), axis=2)
                surface.set_verts(panels.reshape(-1, 4, 3))
                for line, values in plots:
                    line.set_ydata(values[frame])
                for cursor in pose_plots:
                    cursor.set_xdata([time[frame], time[frame]])
                title.set_text(f"BR2 reconstruction · {time[frame]:.2f} s · Strain relative to calibrated rest")
                writer.grab_frame()
                if (count + 1) % 200 == 0 or count + 1 == len(video_indices):
                    print(f"Rendered {count + 1}/{len(video_indices)} video frames", flush=True)
        temp_path.replace(path)
    finally:
        plt.close(fig)


def render_top_down_video(path, time, position, fps, endpoint_label="Tip"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    xy = 1000 * position[:, -1, :2]
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    ax.plot(*xy.T, color="#c5d1da", lw=1.4)
    trail, = ax.plot([], [], color="#176f8d", lw=2)
    tip, = ax.plot([], [], "o", color="#c66432", ms=7, zorder=5)
    ax.set(xlabel="Base X (mm)", ylabel="Base Y (mm)", aspect="equal")
    ax.grid(alpha=0.25)
    ax.margins(0.12)
    title = ax.set_title("")
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    temp_path = path.with_name(path.stem + ".partial.mp4")
    try:
        with writer.saving(fig, str(temp_path), dpi=120):
            for frame in video_frame_indices(time, fps):
                trail.set_data(*xy[:frame + 1].T)
                tip.set_data(*xy[frame:frame + 1].T)
                title.set_text(f"Reconstructed {endpoint_label.lower()} · Top-down view · {time[frame]:.2f} s")
                writer.grab_frame()
        temp_path.replace(path)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=HERE / "test.csv")
    parser.add_argument("--geometry", type=Path, default=GEOMETRY)
    parser.add_argument("--output", type=Path, default=HERE / "results-solid-circle")
    parser.add_argument("--youngs-modulus", type=float, default=1e6)
    parser.add_argument("--flip-marker-z", choices=BODIES[1:], action="append", default=[],
                        help="Correct a persistent marker half-turn about its local Z axis")
    parser.add_argument("--flip-marker-y", choices=BODIES[1:], action="append", default=[],
                        help="Correct a persistent marker half-turn about its local Y axis")
    parser.add_argument("--end-at-marker", choices=BODIES[1:],
                        help="Truncate the rod at the selected marker and ignore markers beyond it")
    parser.add_argument("--rest-seconds", type=float, default=0.5, help="Duration of known stationary prefix")
    parser.add_argument("--stride", type=int, default=1, help="Fit every Nth capture frame")
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--outer-iterations", type=int, default=5)
    parser.add_argument("--outer-relative-tolerance", type=float, default=1e-3)
    parser.add_argument("--step-size", type=float, default=1.5e-4)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--no-video", action="store_true", help="Skip both videos")
    args = parser.parse_args()
    if min(args.stride, args.iterations, args.outer_iterations, args.fps) < 1:
        parser.error("stride, iteration limits, and fps must be positive")
    positive = [args.youngs_modulus, args.step_size, args.outer_relative_tolerance]
    if not np.isfinite(positive).all() or min(positive) <= 0:
        parser.error("youngs-modulus, step-size, and outer-relative-tolerance must be finite and positive")

    bodies = BODIES if args.end_at_marker is None else BODIES[:BODIES.index(args.end_at_marker) + 1]
    links = LINKS[:len(bodies) - 1]
    if set(args.flip_marker_z + args.flip_marker_y) - set(bodies):
        parser.error("marker corrections must apply to selected markers")
    time, poses, skipped = read_frames(args.input, bodies)
    centers, frames, flips = preprocess(poses, args.flip_marker_z, bodies, args.flip_marker_y)
    print(f"{len(time)} complete captures, {skipped} incomplete, {len(flips)} orientation corrections")
    if not np.isfinite(args.rest_seconds) or not 0 < args.rest_seconds <= time[-1]:
        parser.error("rest-seconds must be positive and within the recording")
    window = time <= args.rest_seconds
    if window.sum() < 2:
        parser.error("rest calibration needs at least two complete frames")
    print(f"Calibrating from {window.sum()} captures in the first {args.rest_seconds:g} s")
    rod, nodes, midpoints = make_rod(
        args.geometry, centers[window], frames[window], args.youngs_modulus,
        links, truncate=args.end_at_marker is not None,
    )
    rest_position = rod.position_collection.T.copy()
    selected = np.unique(np.r_[np.arange(0, len(time), args.stride), len(time) - 1])
    options = SmoothingOptions(
        max_iterations=args.iterations, step_size=args.step_size, relative_tolerance=1e-5,
        position_weight=1e6, director_weight=1e3, argument_weight=0.2,
        max_outer_iterations=args.outer_iterations,
        outer_relative_tolerance=args.outer_relative_tolerance,
        fit_base_shear_stretch=True,
        regularize_relative_to_rest=False,
    )
    time, centers, frames = time[selected], centers[selected], frames[selected]
    results = solve_frames(rod, nodes, midpoints, centers, frames, options, links)
    arrays = save_results(args.output, time, nodes, midpoints, rod, rest_position, centers, frames, results, selected, flips, links)
    if not args.no_video:
        endpoint_label = "Tip" if args.end_at_marker is None else f"Link {links[-1]}"
        projection = "tip-top-down.mp4" if args.end_at_marker is None else "endpoint-top-down.mp4"
        render_video(args.output / "reconstruction.mp4", time, nodes, midpoints,
                     rod.radius, centers, rest_position, *arrays, args.fps, endpoint_label)
        render_top_down_video(args.output / projection, time, arrays[0], args.fps, endpoint_label)


if __name__ == "__main__":
    main()
