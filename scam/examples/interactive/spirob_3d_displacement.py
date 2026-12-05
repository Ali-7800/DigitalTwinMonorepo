"""Displacement-controlled interactive 3D rigid-link SpiRob using Newton + Viser.

This is a reduced-order tendon-actuated rod, not a calibrated soft continuum model.
Compliant, tension-only tendons generate generalized torques through local moment arms.
Requires: pip install 'newton[examples]' viser numpy
Tested against documented Newton 1.7 API patterns; execution not verified here.
"""
from __future__ import annotations

import argparse
import colorsys
from collections import deque
import math
import time

import numpy as np
import newton
import warp as wp

try:
    from .actuation_csv import ActuationCSV
    from .link_pose_download import LinkPoseDownload
except ImportError:
    from actuation_csv import ActuationCSV
    from link_pose_download import LinkPoseDownload


def tapered_link_mesh(radius, half_length, sides=32):
    """Create a recessed link with tapered sides and conical joint ends."""
    angles = np.arange(sides) * (2.0 * np.pi / sides)
    # The small axial gap and narrow ends leave room for neighboring links to bend.
    rings = [(-0.94 * half_length, 0.10 * radius),
             (-0.30 * half_length, 0.94 * radius),
             (0.30 * half_length, radius),
             (0.94 * half_length, 0.10 * radius)]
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
    return newton.Mesh(np.asarray(vertices, dtype=np.float32),
                       np.asarray(faces, dtype=np.int32), compute_inertia=False)


@wp.kernel
def anneal_body_velocities(velocity: wp.array(dtype=wp.spatial_vector), factor: float):
    i = wp.tid()
    velocity[i] = velocity[i] * factor

# For experiment:
# 21 links, tip radius is 0.7cm, base block radius is about 2.2cm, the full length 27cm, taper angle=3.18 degrees

# Gym-softrobot:
# 24 links, 30cm, root radius 2.3cm, tip radius 1.078cm

class SpiRob:
    def __init__(self, viewer, *, links=21, length=0.27,
                 root_radius=0.022, tip_radius=0.007,
                 stiffness=5e2, density=500.0,
                 joint_limit_deg=30.0, substeps=16, num_tendon=6, ramp_time=0.5,
                 cable_stiffness=100.0, cable_damping=0.05, pretension=0.0,
                 max_tension=50.0):
        if num_tendon < 1:
            raise ValueError("num_tendon must be positive")
        if not math.isfinite(ramp_time) or ramp_time < 0:
            raise ValueError("ramp_time must be finite and nonnegative")
        if not math.isfinite(cable_stiffness) or cable_stiffness <= 0:
            raise ValueError("cable_stiffness must be finite and positive")
        if not math.isfinite(cable_damping) or cable_damping < 0:
            raise ValueError("cable_damping must be finite and nonnegative")
        if not math.isfinite(pretension) or pretension < 0:
            raise ValueError("pretension must be finite and nonnegative")
        if not math.isfinite(max_tension) or max_tension <= 0 or pretension > max_tension:
            raise ValueError("max_tension must be finite, positive, and at least pretension")
        if not math.isfinite(joint_limit_deg) or not 0 < joint_limit_deg < 90:
            raise ValueError("joint_limit_deg must be between 0 and 90 degrees")
        self.viewer = viewer
        self.n = links
        self.length = length
        self.segment_length = length / links
        self.radii = np.linspace(root_radius, tip_radius, links)
        # Match the 0.8-radius moment arm used for tendon torques, with a
        # continuous linear taper between the top and bottom of each link.
        radius_step = (tip_radius - root_radius) / (links - 1) if links > 1 else 0.0
        self.tendon_end_radii = 0.8 * np.column_stack(
            (self.radii - 0.5 * radius_step, self.radii + 0.5 * radius_step)
        )
        self.tendon_angles = 2.0 * np.pi * np.arange(num_tendon) / num_tendon
        self.ramp_time = ramp_time
        self.cable_stiffness = cable_stiffness
        self.cable_damping = cable_damping
        self.pretension = pretension
        self.max_tension = max_tension
        self.joint_limit = math.radians(joint_limit_deg)
        self.applied_tensions = np.full(num_tendon, pretension)
        self.commanded_pull = np.zeros(num_tendon)  # meters
        self.ramp_start = self.commanded_pull.copy()
        self.ramp_target = self.commanded_pull.copy()
        self.ramp_elapsed = np.zeros(num_tendon)
        self.tendon_colors = [tuple(round(255 * c) for c in colorsys.hsv_to_rgb(i / num_tendon, 0.85, 1.0))
                              for i in range(num_tendon)]
        self.stiffness = stiffness
        self.sim_time = 0.0
        self.fps = 60.0
        self.frame_dt = 1.0 / self.fps
        self.substeps = substeps
        self.dt = self.frame_dt / substeps

        # Model coordinates in meters, +Z upward. The arm hangs from the origin.
        base_z = 0.0
        builder = newton.ModelBuilder(
            up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81)
        )
        # The floor grid is visual only; the robot has a fixed base.
        joints = []
        bodies = []
        h = self.segment_length / 2.0
        for i in range(links):
            z = base_z - (i + 0.5) * self.segment_length
            r = float(self.radii[i])
            mass = density * math.pi * r * r * self.segment_length
            b = builder.add_link(
                xform=wp.transform(p=wp.vec3(0.0, 0.0, z), q=wp.quat_identity()),
                mass=mass,
                label=f"segment_{i:02d}",
            )
            # Preserve cylinder collision/inertia; the mesh is strictly visual.
            cylinder_cfg = newton.ModelBuilder.ShapeConfig(is_visible=False)
            builder.add_shape_cylinder(b, radius=r, half_height=h, cfg=cylinder_cfg)
            visual_cfg = newton.ModelBuilder.ShapeConfig(
                density=0.0, has_shape_collision=False, has_particle_collision=False,
            )
            builder.add_shape_mesh(
                b, mesh=tapered_link_mesh(r, h), cfg=visual_cfg,
                color=(115 / 255, 110 / 255, 250 / 255),
            )
            bodies.append(b)
            if i == 0:
                joints.append(builder.add_joint_fixed(
                    parent=-1, child=b,
                    parent_xform=wp.transform(
                        p=wp.vec3(0.0, 0.0, base_z), q=wp.quat_identity()
                    ),
                    child_xform=wp.transform(p=wp.vec3(0.0, 0.0, h), q=wp.quat_identity()),
                    label="fixed_base",
                ))
            else:
                Dof = newton.ModelBuilder.JointDofConfig
                # Keep XPBD's discontinuous hard-limit switch away from the
                # nominal limit; the smooth drive below resists bending first.
                bound = 2.0 * self.joint_limit
                axes = [
                    Dof(axis=newton.Axis.X, limit_lower=-bound,
                        limit_upper=bound, target_ke=stiffness,
                        target_kd=0.15, rest_q=0.0),
                    Dof(axis=newton.Axis.Y, limit_lower=-bound,
                        limit_upper=bound, target_ke=stiffness,
                        target_kd=0.15, rest_q=0.0),
                ]
                joints.append(builder.add_joint_d6(
                    parent=bodies[i - 1], child=b,
                    linear_axes=[], angular_axes=axes,
                    parent_xform=wp.transform(
                        p=wp.vec3(0.0, 0.0, -h), q=wp.quat_identity()
                    ),
                    child_xform=wp.transform(
                        p=wp.vec3(0.0, 0.0, h), q=wp.quat_identity()
                    ),
                    label=f"bend_{i:02d}",
                    collision_filter_parent=True,
                ))
        builder.add_articulation(joints, label="SpiRob")
        self.body_indices = np.asarray(bodies, dtype=np.int64)
        builder.color()
        self.model = builder.finalize()
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=24)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()
        newton.eval_fk(self.model, self.model.joint_q,
                       self.model.joint_qd, self.state_0)
        self.viewer.set_model(self.model)

        # A visual reference below the tip; it does not affect the simulation.
        viewer.server.scene.add_grid(
            "/spirob_floor", width=2.0 * length, height=2.0 * length,
            plane="xy", position=(0.0, 0.0, base_z - length - 0.05),
            cell_size=0.025, section_size=0.1,
            plane_color=(210, 210, 220), plane_opacity=0.7,
            fade_distance=10.0,
        )

        # Frame the meter-scale model closely without changing its physics.
        self.view_target = np.array((0.0, 0.0, base_z - length / 2.0))
        with viewer.server.gui.add_folder("SpiRob view"):
            self.view_zoom = viewer.server.gui.add_slider(
                "Zoom", min=0.5, max=4.0, step=0.1, initial_value=1.0,
            )
            self.view_reset = viewer.server.gui.add_button("Reset view")

        @self.view_zoom.on_update
        def _zoom(_event):
            self.reset_view()

        @self.view_reset.on_click
        def _reset_view(_event):
            self.reset_view()

        @viewer.server.on_client_connect
        def _frame_client(client):
            self.reset_view(client)

        self.reset_view()

        # Resolve DOF indices dynamically from the joint layout.
        qd_starts = self.model.joint_qd_start.numpy()
        self.dof_indices = np.array(
            [int(qd_starts[j]) + axis for j in joints[1:] for axis in (0, 1)],
            dtype=np.int64,
        )
        q_starts = self.model.joint_q_start.numpy()
        self.q_indices = np.array(
            [int(q_starts[j]) + axis for j in joints[1:] for axis in (0, 1)],
            dtype=np.int64,
        )
        target_starts = self.model.joint_target_q_start.numpy()
        self.target_indices = np.array(
            [int(target_starts[j]) + axis for j in joints[1:] for axis in (0, 1)],
            dtype=np.int64,
        )
        self.plot_q = wp.clone(self.model.joint_q)
        self.plot_qd = wp.clone(self.model.joint_qd)
        # GUI uses Viser's server exposed by Newton's ViewerViser.
        with viewer.server.gui.add_folder("SpiRob tendons"):
            self.sliders = [
                viewer.server.gui.add_slider(
                                              f"Tendon {i + 1} ({math.degrees(angle):g}°) pull (mm)", min=0.0, max=300.0,
                                              step=0.1, initial_value=0.0)
                for i, angle in enumerate(self.tendon_angles)
            ]
            self.zero_button = viewer.server.gui.add_button("Return all motors to zero")
            self.reset_button = viewer.server.gui.add_button("Reset robot")
        # Sampled every six frames (10 Hz): at most five seconds plus its first sample.
        self.plot_history = deque(maxlen=51)
        self.plot_step_count = 0
        series = ({"label": "Time"},) + tuple(
            {"label": f"Tendon {i + 1}", "stroke": f"rgb({color[0]},{color[1]},{color[2]})", "width": 2}
            for i, color in enumerate(self.tendon_colors)
        )
        empty_data = tuple(np.array([0.0]) for _ in range(num_tendon + 1))
        with viewer.server.gui.add_folder("Tendon response"):
            viewer.server.gui.add_markdown(
                "Motor pull is relative to the straight arm. Tension is estimated from "
                f"cable compliance and capped at {max_tension:g} N per tendon; "
                "colors match the tendon lines."
            )
            chart_options = dict(series=series, scales={"x": {"time": False}}, height=200)
            self.force_plot = viewer.server.gui.add_uplot(
                empty_data, title="Cable tension (N) vs time (s)", **chart_options,
            )
            self.distance_plot = viewer.server.gui.add_uplot(
                empty_data, title="Commanded motor pull (mm) vs time (s)", **chart_options,
            )
        self.tendon_lines = [
            viewer.server.scene.add_line_segments(
                f"/spirob_tendons/tendon_{i + 1}",
                points=np.zeros((2 * links - 1, 2, 3), dtype=np.float32),
                colors=color, thickness=2.0, thickness_units="screen",
            )
            for i, color in enumerate(self.tendon_colors)
        ]
        @self.zero_button.on_click
        def _release(_event):
            for slider in self.sliders:
                slider.value = 0.0
        self.reset_requested = False
        @self.reset_button.on_click
        def _reset(_event):
            self.reset_requested = True
        self._original_q = self.model.joint_q.numpy().copy()
        self._original_qd = self.model.joint_qd.numpy().copy()
        self.record_response()
        self.actuation = ActuationCSV(self, "mm")
        self.pose_download = LinkPoseDownload(self)

    def reset_view(self, client=None):
        """Center the orbit pivot on the arm; larger zoom moves closer."""
        offset = self.length * np.array((1.4, -1.8, 0.8)) / self.view_zoom.value
        position = self.view_target + offset
        initial = self.viewer.server.initial_camera
        initial.position = position
        initial.look_at = self.view_target
        initial.up = (0.0, 0.0, 1.0)
        initial.fov = math.radians(45.0)
        clients = (client,) if client is not None else self.viewer.server.get_clients().values()
        for connected in clients:
            with connected.atomic():
                connected.camera.position = position
                connected.camera.look_at = self.view_target
                connected.camera.up_direction = (0.0, 0.0, 1.0)
                connected.camera.fov = initial.fov

    def reset(self):
        self.state_0.joint_q.assign(self._original_q)
        self.state_0.joint_qd.assign(self._original_qd)
        newton.eval_fk(self.model, self.state_0.joint_q,
                       self.state_0.joint_qd, self.state_0)
        self.state_1 = self.model.state()
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=24)
        self.sim_time = 0.0
        self.applied_tensions.fill(self.pretension)
        self.commanded_pull.fill(0.0)
        self.ramp_start.fill(0.0)
        self.ramp_target.fill(0.0)
        self.ramp_elapsed.fill(0.0)
        self.plot_history.clear()
        self.plot_step_count = 0
        self.record_response()
        self.reset_requested = False

    def set_tendon_efforts(self):
        # Tension in evenly spaced longitudinal tendons. Under the ideal
        # small-angle constant-moment-arm approximation, each tendon produces
        # joint moment T*r. For the downward arm, +X tension bends about -Y;
        # +Y tension bends about +X. These are equivalent *generalized torques*
        # (not literal Newton body-point forces).
        tensions = self.applied_tensions
        tx = np.dot(tensions, np.cos(self.tendon_angles))
        ty = np.dot(tensions, np.sin(self.tendon_angles))
        f = np.zeros(self.model.joint_dof_count, dtype=np.float32)
        for j in range(1, self.n):
            radius = 0.5 * (self.radii[j - 1] + self.radii[j]) * 0.8
            tau_x = radius * ty
            tau_y = -radius * tx
            f[self.dof_indices[2 * (j - 1)]] = tau_x
            f[self.dof_indices[2 * (j - 1) + 1]] = tau_y
        self.control.joint_f.assign(f)

    def cable_kinematics(self):
        """Estimate shortening and its velocity from the current joint state."""
        newton.eval_ik(self.model, self.state_0, self.plot_q, self.plot_qd)
        angles = self.plot_q.numpy()[self.q_indices].reshape(-1, 2)
        velocities = self.plot_qd.numpy()[self.dof_indices].reshape(-1, 2)
        radii = 0.4 * (self.radii[:-1] + self.radii[1:])
        x_bend, y_bend = np.sum(angles * radii[:, None], axis=0)
        x_speed, y_speed = np.sum(velocities * radii[:, None], axis=0)
        cos_angles, sin_angles = np.cos(self.tendon_angles), np.sin(self.tendon_angles)
        return (sin_angles * x_bend - cos_angles * y_bend,
                sin_angles * x_speed - cos_angles * y_speed)

    def update_tensions(self, motor_velocity):
        """Apply a unilateral Kelvin-Voigt cable model; slack cables cannot push."""
        shortening, shortening_rate = self.cable_kinematics()
        extension = self.pretension / self.cable_stiffness + self.commanded_pull - shortening
        elastic_force = self.cable_stiffness * extension
        damping_force = self.cable_damping * (motor_velocity - shortening_rate)
        self.applied_tensions = np.where(extension > 0.0,
                                         np.clip(elastic_force + damping_force, 0.0, self.max_tension), 0.0)

    def update_soft_limits(self):
        """Move drive targets smoothly inward before the hard joint limits."""
        angles = self.plot_q.numpy()[self.q_indices]
        start = 0.65 * self.joint_limit
        progress = np.clip((np.abs(angles) - start) / (self.joint_limit - start), 0.0, 1.0)
        smooth = progress * progress * (3.0 - 2.0 * progress)
        targets = self.control.joint_target_q.numpy()
        targets[self.target_indices] = -np.sign(angles) * (0.2 * self.joint_limit) * smooth
        self.control.joint_target_q.assign(targets)

    def record_response(self):
        """Record cable tension and commanded motor displacement."""
        self.plot_history.append((self.sim_time, self.applied_tensions.copy(),
                                  1000.0 * self.commanded_pull.copy()))
        while self.plot_history[0][0] < self.sim_time - 5.0 - 1e-9:
            self.plot_history.popleft()
        times = np.array([sample[0] for sample in self.plot_history])
        for chart, index in ((self.force_plot, 1), (self.distance_plot, 2)):
            values = np.array([sample[index] for sample in self.plot_history])
            chart.data = (times,) + tuple(values[:, i] for i in range(len(self.tendon_angles)))

    def step(self):
        self.actuation.process()
        if self.reset_requested:
            self.reset()
        if self.actuation.data is None:
            targets = 0.001 * np.array([slider.value for slider in self.sliders])
            changed = targets != self.ramp_target
            self.ramp_start[changed] = self.commanded_pull[changed]
            self.ramp_target[changed] = targets[changed]
            self.ramp_elapsed[changed] = 0.0
        # Translational damping is zero; anneal velocities at 10 / s.
        annealing_factor = math.exp(-20.0 * self.dt)
        for substep in range(self.substeps):
            previous_pull = self.commanded_pull.copy()
            if self.actuation.data is not None:
                self.commanded_pull = 0.001 * self.actuation.values_at(
                    self.sim_time + (substep + 1) * self.dt
                )
            else:
                self.ramp_elapsed += self.dt
                fraction = np.minimum(self.ramp_elapsed / self.ramp_time, 1.0) if self.ramp_time else 1.0
                self.commanded_pull = self.ramp_start + fraction * (self.ramp_target - self.ramp_start)
            motor_velocity = (self.commanded_pull - previous_pull) / self.dt
            self.update_tensions(motor_velocity)
            self.update_soft_limits()
            self.set_tendon_efforts()
            self.state_0.clear_forces()
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control,
                             self.contacts, self.dt)
            wp.launch(
                anneal_body_velocities, dim=self.model.body_count,
                inputs=[self.state_1.body_qd, annealing_factor],
                device=self.model.device,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0
        self.sim_time += self.frame_dt
        self.plot_step_count += 1
        if self.plot_step_count % 6 == 0:
            self.record_response()

    def render(self):
        self.actuation.process()
        self.pose_download.process()
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        poses = self.state_0.body_q.numpy()[self.body_indices]
        # Warp quaternions are stored as (x, y, z, w).
        q, w = poses[:, 3:6], poses[:, 6:7]
        for angle, tension, line in zip(self.tendon_angles, self.applied_tensions, self.tendon_lines):
            local = np.zeros((self.n, 2, 3), dtype=np.float32)
            local[:, :, 0] = self.tendon_end_radii * math.cos(angle)
            local[:, :, 1] = self.tendon_end_radii * math.sin(angle)
            local[:, 0, 2] = self.segment_length / 2.0
            local[:, 1, 2] = -self.segment_length / 2.0
            qv = q[:, None, :]
            rotated = local + 2.0 * np.cross(qv, np.cross(qv, local) + w[:, None, :] * local)
            points = (rotated + poses[:, None, :3]).reshape(-1, 3)
            line.points = np.stack((points[:-1], points[1:]), axis=1)
            line.thickness = 2.0 + 0.6 * tension
        self.viewer.end_frame()


def main():
    p = argparse.ArgumentParser(description="Displacement-controlled Newton 3D SpiRob")
    p.add_argument("--device", default="cpu", help="cpu or cuda:0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--num-tendon", type=int, default=6,
                   help="number of evenly spaced tendons (default: 6)")
    p.add_argument("--ramp-time", type=float, default=0.5,
                   help="time in seconds to reach each new motor position (default: 0.5)")
    p.add_argument("--cable-stiffness", type=float, default=100.0,
                   help="effective cable stiffness in N/m (default: 100)")
    p.add_argument("--cable-damping", type=float, default=0.05,
                   help="effective cable damping in N s/m (default: 0.05)")
    p.add_argument("--pretension", type=float, default=0.0,
                   help="initial tension per cable in N (default: 0)")
    p.add_argument("--max-tension", type=float, default=5.0,
                   help="maximum tension per cable in N (default: 5)")
    args = p.parse_args()
    if args.num_tendon < 1:
        p.error("--num-tendon must be positive")
    if not math.isfinite(args.ramp_time) or args.ramp_time < 0:
        p.error("--ramp-time must be finite and nonnegative")
    if not math.isfinite(args.cable_stiffness) or args.cable_stiffness <= 0:
        p.error("--cable-stiffness must be finite and positive")
    if not math.isfinite(args.cable_damping) or args.cable_damping < 0:
        p.error("--cable-damping must be finite and nonnegative")
    if not math.isfinite(args.pretension) or args.pretension < 0:
        p.error("--pretension must be finite and nonnegative")
    if not math.isfinite(args.max_tension) or args.max_tension <= 0 or args.pretension > args.max_tension:
        p.error("--max-tension must be finite, positive, and at least --pretension")
    wp.set_device(args.device)
    viewer = newton.viewer.ViewerViser(port=args.port)
    robot = SpiRob(viewer, num_tendon=args.num_tendon,
                   ramp_time=args.ramp_time, cable_stiffness=args.cable_stiffness,
                   cable_damping=args.cable_damping, pretension=args.pretension,
                   max_tension=args.max_tension)
    print(f"Open http://localhost:{args.port} (or use SSH port forwarding)")
    try:
        while viewer.is_running():
            if viewer.should_step():
                robot.step()
            robot.render()
            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
