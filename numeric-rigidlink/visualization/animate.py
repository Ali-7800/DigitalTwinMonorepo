"""Scientific replay dashboard with pose, orientation, strain, and internal states."""

from pathlib import Path
import shutil
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from rotations import rotate, rotation_log

COLORS = ("#4fb3ff", "#ffb454", "#7bd88f", "#df8cff", "#ff757f", "#69dbd0")


def measured_traces(cycles, data):
    """Use one cycle-1 yaw registration; retain measured residuals thereafter."""
    if not cycles:
        return None, None
    knots = np.concatenate([c.time for c in cycles]) - cycles[0].time[0]
    positions = np.concatenate([c.position for c in cycles])
    target = np.column_stack(
        [np.interp(data["time"], knots, column) for column in positions.T]
    )
    target -= target[0]
    model = data["ends"][:, -1] - data["ends"][0, -1]
    first = data["time"] <= cycles[0].time[-1] - cycles[0].time[0]
    u, _, vt = np.linalg.svd(target[first, :2].T @ model[first, :2])
    yaw = u @ np.diag([1, np.linalg.det(u @ vt)]) @ vt
    target[:, :2] = target[:, :2] @ yaw
    target += data["ends"][0, -1]
    unique = np.r_[np.diff(knots) > 0, True]
    q = np.concatenate([c.quaternion for c in cycles])[unique].copy()
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]
    measured_q = np.column_stack(
        [np.interp(data["time"], knots[unique], column) for column in q.T]
    )
    measured_q /= np.linalg.norm(measured_q, axis=1, keepdims=True)
    matrices = lambda q: np.stack([rotate(q, axis) for axis in np.eye(3)], axis=-1)
    registration = np.eye(3)
    registration[:2, :2] = yaw.T
    measured = matrices(measured_q)
    measured = (
        registration
        @ measured
        @ measured[0].T
        @ registration.T
        @ matrices(data["orientation"][:, -1])[0]
    )
    return target, measured


def render_video(
    data,
    path,
    *,
    measured=None,
    fps=15,
    speed=4.0,
    title="SpiRob material-state replay",
):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to write MP4 video")
    if fps < 1 or speed <= 0 or not np.isfinite(speed):
        raise ValueError("Use positive fps and playback speed")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    time = data["time"]
    joints = np.arange(1, data["strain"].shape[1] + 1)
    if len(time) < 2:
        raise ValueError("At least two recorded frames are needed for a video")
    sample_times = np.arange(time[0], time[-1], speed / fps)
    indices = np.unique(np.r_[np.searchsorted(time, sample_times), len(time) - 1]).clip(
        0, len(time) - 1
    )
    ends = data["ends"] * 1000
    plastic = np.degrees(
        np.linalg.norm(rotation_log(data["reference"])[:, :, :2], axis=2)
    )
    total = np.degrees(np.linalg.norm(data["rotation"][:, :, :2], axis=2))
    elastic = np.degrees(np.linalg.norm(data["strain"][:, :, :2], axis=2))
    surface = 100 * data["surface_strain"]
    branch = np.linalg.norm(data["branches"], axis=-1)
    memory = np.linalg.norm(data["memory"], axis=-1)
    target, target_rotation = measured_traces(measured, data)
    tip_matrices = np.stack(
        [rotate(data["orientation"][:, -1], axis) for axis in np.eye(3)], axis=-1
    )
    with plt.rc_context(
        {
            "figure.facecolor": "#101723",
            "axes.facecolor": "#172130",
            "axes.edgecolor": "#536171",
            "text.color": "#e1e8ef",
            "axes.labelcolor": "#c4d0dc",
            "xtick.color": "#a4b3c3",
            "ytick.color": "#a4b3c3",
            "grid.color": "#536171",
            "grid.alpha": 0.25,
            "font.size": 9,
            "axes.titlesize": 11,
            "legend.fontsize": 7,
            "savefig.facecolor": "#101723",
        }
    ):
        fig = plt.figure(figsize=(18, 10), dpi=100)
        grid = fig.add_gridspec(
            3,
            4,
            height_ratios=(1, 1, 0.85),
            left=0.045,
            right=0.975,
            bottom=0.09,
            top=0.88,
            wspace=0.38,
            hspace=0.52,
        )
        posture = fig.add_subplot(grid[:2, 0], projection="3d")
        projection = fig.add_subplot(grid[0, 1])
        orientation = fig.add_subplot(grid[1, 1], projection="3d")
        strain_ax = fig.add_subplot(grid[0, 2])
        bend_ax = fig.add_subplot(grid[1, 2])
        memory_ax = fig.add_subplot(grid[0, 3])
        soft_ax = fig.add_subplot(grid[1, 3])
        timelines = [fig.add_subplot(grid[2, i]) for i in range(4)]
        fig.suptitle(title, fontsize=18, x=0.045, ha="left", y=0.975, weight="bold")
        status = fig.text(0.045, 0.925, "", fontsize=11, color="#a9bfd4")
        fig.text(
            0.045,
            0.025,
            "Surface strain = effective radius × recoverable joint curvature (beam estimate).  Plastic-reference and total rotations are not additive at finite angles.\nSolid: simulation. Dashed: measured pose after one fixed cycle-1 yaw registration. State snapshots use the stored constitutive history; recording does not advance it.",
            fontsize=8,
            color="#9dabb9",
        )
        posture.set(
            title="Arm posture", xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)"
        )
        posture.view_init(elev=15, azim=-55)
        posture.set_proj_type("ortho")
        all_points = ends.reshape(-1, 3)
        if target is not None:
            all_points = np.vstack((all_points, target * 1000))
        minimum = all_points.min(0)
        maximum = all_points.max(0)
        center = (minimum + maximum) / 2
        span = max((maximum - minimum).max(), 100)
        posture.set(
            xlim=(center[0] - span * 0.56, center[0] + span * 0.56),
            ylim=(center[1] - span * 0.56, center[1] + span * 0.56),
            zlim=(minimum[2] - 15, 15),
        )
        posture.set_box_aspect((1, 1, 1.3))
        for ax in (posture, orientation):
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.tick_params(labelsize=7, pad=0)
        posture.xaxis.label.set_size(8)
        posture.yaxis.label.set_size(8)
        posture.zaxis.label.set_size(8)
        norm = Normalize(0, max(surface.max(), 0.01))
        cmap = plt.get_cmap("viridis")
        segments = [posture.plot([], [], [], lw=3)[0] for _ in range(ends.shape[1])]
        initial = np.vstack(([0, 0, 0], ends[0]))
        posture.plot(*initial.T, color="#82909f", alpha=0.25, lw=1)
        target_dot = posture.plot([], [], [], "x", color="#ffb454", ms=7)[0]
        colorbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap),
            ax=posture,
            shrink=0.5,
            pad=0.11,
            location="bottom",
        )
        colorbar.set_label("Estimated recoverable surface strain (%)", fontsize=8)
        projection.set(
            title="X–Z posture", xlabel="X (mm)", ylabel="Z (mm)", aspect="equal"
        )
        projection.set_xlim(minimum[0] - 45, maximum[0] + 45)
        projection.set_ylim(minimum[2] - 15, 15)
        projection.grid(True)
        side = projection.plot([], [], "o-", color=COLORS[0], ms=3, lw=2)[0]
        measured_side = projection.plot([], [], "x", color=COLORS[1], ms=6)[0]
        orientation.set(
            title="Tip orientation · world axes",
            xlim=(-1.2, 1.2),
            ylim=(-1.2, 1.2),
            zlim=(-1.2, 1.2),
            xlabel="X",
            ylabel="Y",
            zlabel="Z",
        )
        orientation.set_box_aspect((1, 1, 1))
        orientation.view_init(elev=20, azim=-55)
        orientation.set_xticks([])
        orientation.set_yticks([])
        orientation.set_zticks([])
        triads = [
            [
                orientation.plot(
                    [],
                    [],
                    [],
                    color=COLORS[a],
                    lw=2.5,
                    ls="--" if m else "-",
                    alpha=0.6 if m else 1,
                )[0]
                for a in range(3)
            ]
            for m in range(2)
        ]
        for a, label in enumerate("XYZ"):
            orientation.text(
                *(np.eye(3)[a] * 1.25), label, color=COLORS[a], fontsize=10
            )
        strain_ax.set(
            title="Recoverable surface strain",
            xlabel="Joint (base → tip)",
            ylabel="Estimated strain (%)",
            xlim=(1, len(joints)),
            ylim=(0, max(surface.max() * 1.1, 0.1)),
        )
        strain_line = strain_ax.plot(joints, surface[0], color=COLORS[0], lw=2)[0]
        bend_ax.set(
            title="Joint bending states",
            xlabel="Joint (base → tip)",
            ylabel="Rotation magnitude (°)",
            xlim=(1, len(joints)),
            ylim=(0, max(total.max(), elastic.max(), plastic.max(), 1) * 1.1),
        )
        bend_lines = [
            bend_ax.plot(joints, array[0], color=COLORS[i], label=label, lw=1.8)[0]
            for i, (array, label) in enumerate(
                (
                    (total, "Total"),
                    (elastic, "Recoverable"),
                    (plastic, "Plastic reference"),
                )
            )
        ]
        bend_ax.legend(loc="upper left")
        memory_ax.set(
            title="Maxwell branch moments",
            xlabel="Joint (base → tip)",
            ylabel="Moment magnitude (N m)",
            xlim=(1, len(joints)),
            ylim=(0, max(memory.max(), branch.max() if branch.size else 0, 1e-6) * 1.1),
        )
        mem_line = memory_ax.plot(
            joints, memory[0], color=COLORS[0], lw=2, label="Net memory"
        )[0]
        branch_lines = [
            memory_ax.plot(
                joints,
                branch[0, b],
                color=COLORS[(b + 1) % 6],
                alpha=0.8,
                lw=1,
                label=f"Branch {b + 1}",
            )[0]
            for b in range(min(branch.shape[1], 4))
        ]
        memory_ax.legend(loc="upper left")
        soft_ax.set(
            title="Material softening",
            xlabel="Joint (base → tip)",
            ylabel="Equilibrium stiffness loss (%)",
            xlim=(1, len(joints)),
            ylim=(0, max(100 * data["softening"].max() * 1.1, 1)),
        )
        soft_line = soft_ax.plot(
            joints, 100 * data["softening"][0], color=COLORS[3], lw=2
        )[0]
        histories = []
        for tendon in range(data["tensions"].shape[1]):
            histories.append(
                (
                    timelines[0],
                    data["tensions"][:, tendon],
                    COLORS[tendon % 6],
                    f"T{tendon + 1}",
                )
            )
        tip = ends[:, -1] - ends[0, -1]
        for a in range(3):
            histories.append((timelines[1], tip[:, a], COLORS[a], "XYZ"[a]))
        selected = sorted(set((0, len(joints) // 2, len(joints) - 1)))
        for i, joint in enumerate(selected):
            histories.append(
                (timelines[2], surface[:, joint], COLORS[i], f"Joint {joint + 1}")
            )
        histories.append((timelines[3], memory.max(1), COLORS[0], "Peak over joints"))
        history_lines = []
        for ax, values, color, label in histories:
            ax.plot(time, values, color=color, alpha=0.13, lw=1)
            line = ax.plot([], [], color=color, label=label, lw=1.5)[0]
            history_lines.append((line, values))
        if target is not None:
            for a in range(3):
                timelines[1].plot(
                    time,
                    (target[:, a] - target[0, a]) * 1000,
                    color=COLORS[a],
                    ls="--",
                    alpha=0.45,
                    lw=0.8,
                )
        for ax, label, unit in zip(
            timelines,
            (
                "Measured tendon loads",
                "Tip displacement from start",
                "Recoverable strain history",
                "Memory moment history",
            ),
            ("Force (N)", "Position (mm)", "Estimated strain (%)", "Moment (N m)"),
        ):
            ax.set(
                title=label,
                xlabel="Simulation time (s)",
                ylabel=unit,
                xlim=(time[0], time[-1]),
            )
            ax.grid(True)
            ax.legend(loc="upper left", ncol=3 if ax is timelines[0] else 1)
        cursors = [
            ax.axvline(time[0], color="#dfe8ef", lw=0.9, alpha=0.8) for ax in timelines
        ]
        for ax in (strain_ax, bend_ax, memory_ax, soft_ax):
            ax.grid(True)
            ax.set_xticks([1, 5, 10, 15, len(joints)])
        writer = FFMpegWriter(
            fps=fps,
            codec="libx264",
            bitrate=3200,
            metadata={"title": title},
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        with writer.saving(fig, str(path), 100):
            for frame_no, index in enumerate(indices):
                points = np.vstack(([0, 0, 0], ends[index]))
                colors = np.r_[0, surface[index]]
                for link, line in enumerate(segments):
                    line.set_data_3d(*points[link : link + 2].T)
                    line.set_color(cmap(norm(colors[link])))
                side.set_data(points[:, 0], points[:, 2])
                if target is not None:
                    point = target[index] * 1000
                    target_dot.set_data_3d([point[0]], [point[1]], [point[2]])
                    measured_side.set_data([point[0]], [point[2]])
                for m, matrix in enumerate(
                    (
                        tip_matrices[index],
                        target_rotation[index] if target_rotation is not None else None,
                    )
                ):
                    if matrix is not None:
                        for a, line in enumerate(triads[m]):
                            line.set_data_3d(*np.stack((np.zeros(3), matrix[:, a])).T)
                strain_line.set_ydata(surface[index])
                for line, array in zip(bend_lines, (total, elastic, plastic)):
                    line.set_ydata(array[index])
                mem_line.set_ydata(memory[index])
                soft_line.set_ydata(100 * data["softening"][index])
                for b, line in enumerate(branch_lines):
                    line.set_ydata(branch[index, b])
                for line, values in history_lines:
                    line.set_data(time[: index + 1], values[: index + 1])
                for cursor in cursors:
                    cursor.set_xdata([time[index], time[index]])
                status.set_text(
                    f"t = {time[index]:6.2f} / {time[-1]:.2f} s   ·   playback {speed:g}×   ·   peak surface strain {surface[index].max():.2f}%   ·   peak plastic-reference bend {plastic[index].max():.1f}°"
                )
                writer.grab_frame()
                if frame_no % 100 == 0:
                    print(f"Video: {frame_no + 1}/{len(indices)} frames", flush=True)
                if frame_no == len(indices) // 2:
                    fig.savefig(path.with_suffix(".png"), dpi=100)
        plt.close(fig)
    print(f"Saved {path}", flush=True)
