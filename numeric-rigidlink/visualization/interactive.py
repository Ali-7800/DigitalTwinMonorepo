"""Live Viser controls for the configured Newton rigid-link solver."""

from contextlib import ExitStack
import colorsys
from collections import deque
import math
import time
from threading import Event

import newton
import numpy as np

from spirob.geometry import MAX_TENDON_FORCE_N
from visualization.interactive_video import CSVVideoDownload
from visualization.interactive_csv import ActuationCSV, LinkPoseDownload


def tapered_link_mesh(radius, half_length, sides=32):
    """Create a recessed link with tapered sides and conical joint ends."""
    angles = np.arange(sides) * (2.0 * np.pi / sides)
    # The small axial gap and narrow ends leave room for neighboring links to bend.
    rings = [
        (-0.94 * half_length, 0.10 * radius),
        (-0.30 * half_length, 0.94 * radius),
        (0.30 * half_length, radius),
        (0.94 * half_length, 0.10 * radius),
    ]
    vertices = [(r * np.cos(a), r * np.sin(a), z) for z, r in rings for a in angles]
    vertices.extend([(0.0, 0.0, rings[0][0]), (0.0, 0.0, rings[-1][0])])
    faces = []
    for ring in range(len(rings) - 1):
        for i in range(sides):
            a, b = ring * sides + i, ring * sides + (i + 1) % sides
            c, d = a + sides, b + sides
            faces.extend((a, b, d, a, d, c))
    for i in range(sides):
        j = (i + 1) % sides
        faces.extend((4 * sides, j, i, 4 * sides + 1, 3 * sides + i, 3 * sides + j))
    return np.asarray(vertices, dtype=np.float32), np.asarray(
        faces, dtype=np.uint32
    ).reshape(-1, 3)


class InteractiveView:
    panel = None

    def __init__(self, robot, server, *, model_viewer=None, actuator=None):
        self.robot = robot
        self.model_viewer = model_viewer
        self.command_unit = "mm" if model_viewer is not None else "N"
        self.server = server
        self.reset_requested = Event()
        length, links = robot.length, robot.n
        num_tendon = len(robot.tendon_angles)
        self.tendon_colors = [
            tuple(round(255 * c) for c in colorsys.hsv_to_rgb(i / num_tendon, 0.85, 1))
            for i in range(num_tendon)
        ]
        self.meshes = []
        if model_viewer is None:
            for i, radius in enumerate(robot.radii):
                vertices, faces = tapered_link_mesh(radius, robot.segment_length / 2)
                self.meshes.append(
                    server.scene.add_mesh_simple(
                        f"/arm/link_{i}",
                        vertices,
                        faces,
                        color=(174, 187, 202),
                    )
                )
        self.paused = server.gui.add_checkbox("Pause simulation", initial_value=False)
        # A visual reference below the tip; it does not affect the simulation.
        server.scene.add_grid(
            "/spirob_floor",
            width=2.0 * length,
            height=2.0 * length,
            plane="xy",
            position=(0.0, 0.0, -length - 0.05),
            cell_size=0.025,
            section_size=0.1,
            plane_color=(210, 210, 220),
            plane_opacity=0.7,
            fade_distance=10.0,
        )

        # Frame the meter-scale model closely without changing its physics.
        self.view_target = np.array((0.0, 0.0, -length / 2.0))
        with server.gui.add_folder("SpiRob view"):
            self.view_zoom = server.gui.add_slider(
                "Zoom",
                min=0.5,
                max=4.0,
                step=0.1,
                initial_value=1.0,
            )
            self.view_reset = server.gui.add_button("Reset view")

        @self.view_zoom.on_update
        def _zoom(_event):
            self.reset_view()

        @self.view_reset.on_click
        def _reset_view(_event):
            self.reset_view()

        @server.on_client_connect
        def _frame_client(client):
            self.reset_view(client)

        self.reset_view()

        with server.gui.add_folder("SpiRob tendons"):
            self.sliders = [
                server.gui.add_slider(
                    f"Tendon {i + 1} ({math.degrees(angle):g}°) ({self.command_unit})",
                    min=0.0,
                    max=robot.max_pull * 1000 if model_viewer is not None else MAX_TENDON_FORCE_N,
                    step=0.05,
                    initial_value=0.0,
                )
                for i, angle in enumerate(robot.tendon_angles)
            ]
            self.zero_button = server.gui.add_button("Release all tendons")
            self.reset_button = server.gui.add_button("Reset robot")
        # Sampled every six frames (10 Hz): at most five seconds plus its first sample.
        self.plot_history = deque(maxlen=51)
        self.plot_step_count = 0
        series = ({"label": "Time"},) + tuple(
            {
                "label": f"Tendon {i + 1}",
                "stroke": f"rgb({color[0]},{color[1]},{color[2]})",
                "width": 2,
            }
            for i, color in enumerate(self.tendon_colors)
        )
        empty_data = tuple(np.array([0.0]) for _ in range(num_tendon + 1))

        with server.gui.add_folder("Tendon response"):
            server.gui.add_markdown(
                "Applied force and estimated cable pull relative to the straight arm. "
                "Positive pull means shortening; colors match the tendon lines."
                if model_viewer is None else "Calculated cable tension and commanded shortening."
            )
            chart_options = dict(
                series=series, scales={"x": {"time": False}}, height=200
            )
            self.force_plot = server.gui.add_uplot(
                empty_data,
                title="Tendon tension (N) vs time (s)",
                **chart_options,
            )
            self.distance_plot = server.gui.add_uplot(
                empty_data,
                title=("Estimated" if model_viewer is None else "Commanded") + " cable pull (mm) vs time (s)",
                **chart_options,
            )
        self.tendon_lines = [
            server.scene.add_line_segments(
                f"/spirob_tendons/tendon_{i + 1}",
                points=np.zeros((links - 1 if model_viewer is not None else 2 * links - 1, 2, 3), dtype=np.float32),
                colors=color,
                thickness=2.0,
                thickness_units="screen",
            )
            for i, color in enumerate(self.tendon_colors)
        ]

        @self.zero_button.on_click
        def _release(_event):
            for slider in self.sliders:
                slider.value = 0.0

        @self.reset_button.on_click
        def _reset(_event):
            self.reset_requested.set()

        self.actuation = ActuationCSV(self, actuator)
        self.pose_download = LinkPoseDownload(self)
        self.video_download = CSVVideoDownload(self)
        self.record_response()
        self.render()

    def reset_view(self, client=None):
        """Center the orbit pivot on the arm; larger zoom moves closer."""
        offset = self.robot.length * np.array((1.4, -1.8, 0.8)) / self.view_zoom.value
        position = self.view_target + offset
        initial = self.server.initial_camera
        initial.position = position
        initial.look_at = self.view_target
        initial.up = (0.0, 0.0, 1.0)
        initial.fov = math.radians(45.0)
        clients = (
            (client,) if client is not None else self.server.get_clients().values()
        )
        for connected in clients:
            with connected.atomic():
                connected.camera.position = position
                connected.camera.look_at = self.view_target
                connected.camera.up_direction = (0.0, 0.0, 1.0)
                connected.camera.fov = initial.fov

    def record_response(self):
        """Record the work-conjugate small-angle cable shortening estimate."""
        robot = self.robot
        if self.model_viewer is not None:
            tension = robot.tension.numpy().copy()
            pull_mm = robot.applied_tensions.copy()
        else:
            newton.eval_ik(robot.model, robot.state_0, robot.plot_q, robot.plot_qd)
            angles = robot.plot_q.numpy()[robot.q_indices].reshape(-1, 2)
            radii = 0.4 * (robot.radii[:-1] + robot.radii[1:])
            x_bend, y_bend = np.sum(angles * radii[:, None], axis=0)
            pull_mm = 1000.0 * (
                np.sin(robot.tendon_angles) * x_bend - np.cos(robot.tendon_angles) * y_bend
            )
            tension = robot.applied_tensions.copy()
        self.plot_history.append((robot.sim_time, tension, pull_mm))
        while self.plot_history[0][0] < robot.sim_time - 5.0 - 1e-9:
            self.plot_history.popleft()
        times = np.array([sample[0] for sample in self.plot_history])
        for chart, index in ((self.force_plot, 1), (self.distance_plot, 2)):
            values = np.array([sample[index] for sample in self.plot_history])
            chart.data = (times,) + tuple(
                values[:, i] for i in range(len(robot.tendon_angles))
            )

    def render(self):
        robot = self.robot
        state = robot.state_0
        poses = state.body_q.numpy()
        tensions = robot.tension.numpy() if self.model_viewer is not None else robot.applied_tensions
        self.video_download.record(robot.sim_time, poses, tensions)
        self.draw_state(robot.sim_time, state, poses, tensions)

    def draw_state(self, t, state, poses, tensions):
        robot = self.robot
        poses = poses[robot.body_indices]
        q = poses[:, None, 3:6]
        w = poses[:, None, 6:7]
        if self.model_viewer is not None:
            self.model_viewer.begin_frame(t)
            self.model_viewer.log_state(state)
            self.model_viewer.end_frame()
        with self.server.atomic():
            for mesh, pose in zip(self.meshes, poses):
                mesh.position = pose[:3]
                mesh.wxyz = pose[[6, 3, 4, 5]]
            for angle, tension, line in zip(
                robot.tendon_angles, tensions, self.tendon_lines
            ):
                local = np.zeros((robot.n, 2, 3), dtype=np.float32)
                local[:, :, 0] = 0.8 * robot.radii[:, None] * math.cos(angle)
                local[:, :, 1] = 0.8 * robot.radii[:, None] * math.sin(angle)
                if self.model_viewer is None:
                    local[:, 0, 2] = robot.segment_length / 2
                    local[:, 1, 2] = -robot.segment_length / 2
                world = local + 2 * np.cross(q, np.cross(q, local) + w * local)
                points = (world + poses[:, None, :3]).reshape(-1, 3)
                if self.model_viewer is not None:
                    # Routed guides sit at link centers rather than at both ends.
                    points = world[:, 0] + poses[:, :3]
                line.points = np.stack((points[:-1], points[1:]), axis=1)
                line.thickness = 2 + 0.6 * tension

    def reset(self):
        self.video_download.reset()
        self.robot.reset()
        for slider in self.sliders:
            slider.value = 0.0
        self.plot_history.clear()
        self.plot_step_count = 0
        self.record_response()
        self.render()

    def frame(self):
        panel_targets = self.panel.process() if self.panel else None
        if panel_targets is None:
            self.actuation.process()
        self.pose_download.process()
        self.video_download.process()
        if self.reset_requested.is_set():
            self.reset_requested.clear()
            self.reset()
            return
        elif not self.paused.value and (self.model_viewer is None or self.model_viewer.should_step()):
            if panel_targets is not None:
                self.robot.advance_frame(panel_targets)
            elif self.actuation.data is None:
                self.robot.advance_frame(np.array([s.value for s in self.sliders]))
            else:
                self.robot.applied_tensions = self.actuation.values_at(
                    self.robot.sim_time + self.robot.frame_dt
                )
                self.robot.advance_frame()
            self.plot_step_count += 1
            if self.plot_step_count % 6 == 0:
                self.record_response()
        else:
            return
        self.render()


def run_viewer(robot, port, *, actuator=None, panel_port=8010, panel_host="127.0.0.1"):
    try:
        import viser
    except ImportError as exc:
        raise ValueError("Install viser>=1.1,<2 to use --interactive") from exc
    model_viewer = None
    if hasattr(robot, "cables"):
        model_viewer = newton.viewer.ViewerViser(host="127.0.0.1", port=port)
        model_viewer.set_model(robot.model)
        server = model_viewer.server
    else:
        server = viser.ViserServer(host="127.0.0.1", port=port)
    try:
        view = InteractiveView(robot, server, model_viewer=model_viewer, actuator=actuator)
        with ExitStack() as stack:
            if panel_port is not None:
                from visualization.debug_panel import serve_panel
                stack.enter_context(serve_panel(view, panel_host, panel_port))
            while model_viewer is None or model_viewer.is_running():
                start = time.monotonic()
                view.frame()
                time.sleep(max(0, robot.frame_dt - (time.monotonic() - start)))
    finally:
        if model_viewer is None:
            server.stop()
        else:
            model_viewer.close()
