"""Tendon-controlled 3D rigid-link SpiRob using Newton.

This is a reduced-order tendon-actuated rod, not a calibrated soft continuum model.
"""

from __future__ import annotations

import math
import csv
from pathlib import Path
import pyvista as pv
import numpy as np
import newton
import warp as wp


@wp.kernel
def anneal_body_velocities(velocity: wp.array(dtype=wp.spatial_vector), factor: float):
    i = wp.tid()
    velocity[i] = velocity[i] * factor

# Newton/Warp spatial vector convention: verify for your Newton version.
# True  -> spatial_top = linear, spatial_bottom = angular
# False -> spatial_top = angular, spatial_bottom = linear (old warp.sim style)
LINEAR_FIRST = wp.constant(True)


@wp.func
def point_velocity(qd: wp.spatial_vector, com_w: wp.vec3, p: wp.vec3):
    top = wp.spatial_top(qd)
    bot = wp.spatial_bottom(qd)
    v = top
    w = bot
    if not LINEAR_FIRST:
        v = bot
        w = top
    return v + wp.cross(w, p - com_w)


@wp.func
def make_wrench(f: wp.vec3, tau: wp.vec3):
    if LINEAR_FIRST:
        return wp.spatial_vector(f, tau)
    return wp.spatial_vector(tau, f)


@wp.func
def guide_world(body_q: wp.array(dtype=wp.transform),
                body_com: wp.array(dtype=wp.vec3),
                body: int, local: wp.vec3):
    X = body_q[body]
    p = wp.transform_point(X, local)
    com_w = wp.transform_point(X, body_com[body])
    return p, com_w


@wp.kernel
def tendon_length_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_qd: wp.array(dtype=wp.spatial_vector),
    body_com: wp.array(dtype=wp.vec3),
    guide_body: wp.array(dtype=int),                 # (n_guides,) body of guide k
    guide_local: wp.array2d(dtype=wp.vec3),          # (n_tendons, n_guides)
    n_spans: int,
    tendon_len: wp.array(dtype=float),
    tendon_ldot: wp.array(dtype=float),
):
    tid = wp.tid()
    i = tid // n_spans
    k = tid % n_spans

    b0 = guide_body[k]
    b1 = guide_body[k + 1]
    p0, c0 = guide_world(body_q, body_com, b0, guide_local[i, k])
    p1, c1 = guide_world(body_q, body_com, b1, guide_local[i, k + 1])

    d = p1 - p0
    l = wp.length(d)
    dirn = d / wp.max(l, 1.0e-9)

    v0 = point_velocity(body_qd[b0], c0, p0)
    v1 = point_velocity(body_qd[b1], c1, p1)

    wp.atomic_add(tendon_len, i, l)
    wp.atomic_add(tendon_ldot, i, wp.dot(v1 - v0, dirn))


@wp.kernel
def tendon_tension_kernel(
    tendon_len: wp.array(dtype=float),
    tendon_ldot: wp.array(dtype=float),
    L0: wp.array(dtype=float),
    pull: wp.array(dtype=float),                     # commanded shortening [m]
    k_len: float, c_len: float, t_max: float,
    tension: wp.array(dtype=float),
):
    i = wp.tid()
    C = tendon_len[i] - (L0[i] - pull[i])            # >0: too long -> pull
    T = k_len * C + c_len * tendon_ldot[i]
    tension[i] = wp.clamp(T, 0.0, t_max)             # tendons only pull


@wp.kernel
def tendon_force_kernel(
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    guide_body: wp.array(dtype=int),
    guide_local: wp.array2d(dtype=wp.vec3),
    n_spans: int,
    tension: wp.array(dtype=float),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    tid = wp.tid()
    i = tid // n_spans
    k = tid % n_spans
    T = tension[i]

    b0 = guide_body[k]
    b1 = guide_body[k + 1]
    p0, c0 = guide_world(body_q, body_com, b0, guide_local[i, k])
    p1, c1 = guide_world(body_q, body_com, b1, guide_local[i, k + 1])

    d = p1 - p0
    dirn = d / wp.max(wp.length(d), 1.0e-9)

    f0 = T * dirn          # span pulls p0 toward p1
    f1 = -T * dirn         # and p1 toward p0

    wp.atomic_add(body_f, b0, make_wrench(f0, wp.cross(p0 - c0, f0)))
    wp.atomic_add(body_f, b1, make_wrench(f1, wp.cross(p1 - c1, f1)))

# For experiment:
# 21 links, tip radius is 0.7cm, base block radius is about 2.2cm, the full length 27cm, taper angle=3.18 degrees

# Gym-softrobot:
# 24 links, 30cm, root radius 2.3cm, tip radius 1.078cm

MAX_TENDON_FORCE_N = 50.0

class SpiRob:
    def __init__(
        self,
        *,
        links=20,
        length=0.26243,
        root_radius=0.01818,
        tip_radius=0.006725,
        stiffness=1e1,
        density=172.5,
        poisson_ratio=0.5,
        geometry_file=None,
        twist_stiffness=None,
        joint_limit_deg=30.0,
        substeps=64,
        num_tendon=6,
        ramp_time=0.5,
        k_len=1e1,
        c_len=0,
        max_pull=0.06,
        command_scale=1.0,
        contact_object=None,
    ):
        self.command_scale = command_scale   # CSV value that means "full pull"
        if num_tendon < 1:
            raise ValueError("num_tendon must be positive")
        if not math.isfinite(ramp_time) or ramp_time < 0:
            raise ValueError("ramp_time must be finite and nonnegative")
        if not math.isfinite(joint_limit_deg) or not 0 < joint_limit_deg < 90:
            raise ValueError("joint_limit_deg must be between 0 and 90 degrees")
        if not 0 < poisson_ratio < 0.5 + 1e-12:
            raise ValueError("poisson_ratio must be in (0, 0.5]")
        self.poisson_ratio = poisson_ratio
        self.geometry_file = (
            Path(geometry_file)
            if geometry_file
            else Path(__file__).with_name("taper_arm_geometry_joint.csv")
        )
        with self.geometry_file.open(newline="", encoding="utf-8-sig") as stream:
            measurements = list(csv.DictReader(stream))
        links_data = [
            row
            for row in measurements
            if row["Link"].startswith("Link ") or row["Link"] == "Tip"
        ]
        if len(links_data) != links:
            raise ValueError(f"Geometry CSV must provide {links} link rows")
        inner = np.array(
            [float(row["Inner diameter (mm)"].strip()) / 2000 for row in links_data]
        )
        outer = np.array(
            [float(row["Outer diameter (mm)"].strip()) / 2000 for row in links_data]
        )
        if np.any(inner <= 0) or np.any(outer <= inner):
            raise ValueError(
                "Geometry CSV must contain positive inner radii smaller than outer radii"
            )
        self.inner_radii, self.radii = inner, outer
        self.length = float(links_data[-1]["Measured distance"].strip()) / 1000
        self.segment_length = self.length / links
        self.segment_lengths = np.diff(
            np.array(
                [0.0]
                + [float(row["Measured distance"].strip()) / 1000 for row in links_data]
            )
        )
        self.segment_length = float(np.mean(self.segment_lengths))
        self.second_moment = np.pi / 4 * (outer**4 - inner**4)
        self.polar_moment = 2 * self.second_moment
        self.youngs_modulus = np.asarray(stiffness, dtype=float)
        if self.youngs_modulus.ndim == 0:
            self.youngs_modulus = np.full(links - 1, float(self.youngs_modulus))
        if (
            self.youngs_modulus.shape != (links - 1,)
            or not np.isfinite(self.youngs_modulus).all()
            or np.any(self.youngs_modulus <= 0)
        ):
            raise ValueError(
                "stiffness must be positive Young's modulus scalar or one value per joint"
            )
        self.bending_compliance = (
            self.segment_lengths[:-1] / self.second_moment[:-1]
            + self.segment_lengths[1:] / self.second_moment[1:]
        )
        self.torsion_compliance = (
            self.segment_lengths[:-1] / self.polar_moment[:-1]
            + self.segment_lengths[1:] / self.polar_moment[1:]
        )
        self.stiffness = 2 * self.youngs_modulus / self.bending_compliance
        shear_modulus = self.youngs_modulus / (2 * (1 + poisson_ratio))
        twist_stiffness = (
            2 * shear_modulus / self.torsion_compliance
            if twist_stiffness is None
            else twist_stiffness
        )
        twist_stiffness = np.asarray(twist_stiffness, dtype=float)
        if (
            self.stiffness.shape != (links - 1,)
            or not np.isfinite(self.stiffness).all()
            or np.any(self.stiffness <= 0)
        ):
            raise ValueError("stiffness must be positive scalar or one value per joint")
        if twist_stiffness.ndim == 0:
            twist_stiffness = np.full(links - 1, float(twist_stiffness))
        if (
            twist_stiffness.shape != (links - 1,)
            or not np.isfinite(twist_stiffness).all()
            or np.any(twist_stiffness < 0)
        ):
            raise ValueError(
                "twist_stiffness must be finite, nonnegative, and scalar or per-joint"
            )
        self.twist_stiffness = twist_stiffness
        self.n = links
        self.tendon_angles = 2.0 * np.pi * np.arange(num_tendon) / num_tendon
        self.k_len, self.c_len, self.max_pull = k_len, c_len, max_pull
        self.max_tension = MAX_TENDON_FORCE_N
        self.ramp_time = ramp_time
        self.applied_tensions = np.zeros(num_tendon)
        self.ramp_start = self.applied_tensions.copy()
        self.ramp_target = self.applied_tensions.copy()
        self.ramp_elapsed = np.zeros(num_tendon)
        self.joint_limit = math.radians(joint_limit_deg)
        self.sim_time = 0.0
        self.fps = 60.0
        self.frame_dt = 1.0 / self.fps
        self.substeps = substeps
        self.dt = self.frame_dt / substeps

        # Model coordinates in meters, +Z upward. The arm hangs from the origin.
        base_z = 0.0
        # builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))

        if contact_object is not None:
            self.object_body = builder.add_body(
                xform=contact_object.xform,
                label="contact_object",
            )
            if contact_object.shape == "sphere":
                object_shape = builder.add_shape_sphere(
                    body=self.object_body,#-1,
                    radius=contact_object.radius, #0.01
                    color=contact_object.color,
                    cfg=contact_object.cfg,
                )
            elif contact_object.shape == "cylinder":
                builder.add_shape_cylinder(
                    self.object_body,
                    radius=contact_object.radius,
                    half_height=contact_object.half_height,
                    color =contact_object.color,
                    cfg=contact_object.cfg,
  
                )
            elif contact_object.shape == "box":
                builder.add_shape_box(
                    body=self.object_body,
                    hx=contact_object.hx,
                    hy=contact_object.hy,
                    hz=contact_object.hz,
                    cfg=contact_object.cfg,
                    color=contact_object.color,
                )
            elif contact_object.shape == "mesh":
                builder.add_shape_mesh(self.object_body,
                                       mesh=contact_object.mesh,
                                        color=contact_object.color,
                                        cfg=contact_object.cfg)

            if contact_object.fixed:
                builder.add_joint_fixed(parent=-1,
                                        child=self.object_body,
                                        parent_xform=contact_object.xform,
                                        )
        # The floor grid is visual only; the robot has a fixed base.
        joints = []
        bodies = []
        # h = self.segment_length / 2.0
        for i in range(links):
            # z = base_z - (i + 0.5) * self.segment_length
            h = self.segment_lengths[i] / 2.0
            z = base_z - np.sum(self.segment_lengths[:i]) - 0.5*h
            r = float(self.radii[i])
            b = builder.add_link(
                xform=wp.transform(p=wp.vec3(0.0, 0.0, z), q=wp.quat_identity()),
                label=f"segment_{i:02d}",
            )
            mass = (
                density
                * math.pi
                * (r**2 - self.inner_radii[i] ** 2)
                * self.segment_lengths[i]
            )
            #cylinder for collision
            cylinder = builder.add_shape_cylinder(
                b,
                radius=r,
                half_height=h,
                cfg=newton.ModelBuilder.ShapeConfig(density=density,
                                                    has_shape_collision=True,
                                                    is_visible=False),
                
            )
            #actual mesh segment for rendering
            #Load and ensure pure triangles
            pv_mesh = pv.read(r"segments/segment_{0}.stl".format(i+1)).triangulate()
            pv_mesh = pv_mesh.scale([1e-2,1e-2,1e-2])
            pv_mesh = pv_mesh.rotate_x(90)
            # mesh = mesh.rotate_z(-90)
            pv_mesh = pv_mesh.rotate_y(180)

            # Extract (N, 3) float32 vertices and flattened int32 triangle indices
            vertices = np.asarray(pv_mesh.points, dtype=np.float32)
            indices = np.asarray(pv_mesh.regular_faces, dtype=np.int32).reshape(-1)
            

            # Create the Newton Mesh and attach it to a body
            stl_mesh = newton.Mesh(vertices,
                                   indices,
                                    )
            builder.add_shape_mesh(b,
                                   mesh=stl_mesh,
                                   color=(1, 1, 1),
                                   cfg=newton.ModelBuilder.ShapeConfig(density=0,
                                                                        has_shape_collision=False,
                                                                        is_visible=True),)

            builder.body_mass[b] = mass
            bodies.append(b)
            if i == 0:
                joints.append(
                    builder.add_joint_fixed(
                        parent=-1,
                        child=b,
                        parent_xform=wp.transform(
                            p=wp.vec3(0.0, 0.0, base_z), q=wp.quat_identity()
                        ),
                        child_xform=wp.transform(
                            p=wp.vec3(0.0, 0.0, h), q=wp.quat_identity()
                        ),
                        label="fixed_base",
                    )
                )
            else:
                Dof = newton.ModelBuilder.JointDofConfig
                # Apply a gradual drive near the nominal limit; retain a wider
                # hard limit as a backup against the XPBD limit/drive switch.
                bound = 2.0 * self.joint_limit
                axes = [
                    Dof(
                        axis=newton.Axis.X,
                        limit_lower=-bound,
                        limit_upper=bound,
                        target_ke=float(self.stiffness[i - 1]),
                        target_kd=0.15,
                        rest_q=0.0,
                    ),
                    Dof(
                        axis=newton.Axis.Y,
                        limit_lower=-bound,
                        limit_upper=bound,
                        target_ke=float(self.stiffness[i - 1]),
                        target_kd=0.15,
                        rest_q=0.0,
                    ),
                    Dof(
                        axis=newton.Axis.Z,
                        limit_lower=-bound,
                        limit_upper=bound,
                        target_ke=float(self.twist_stiffness[i - 1]),
                        target_kd=0.15,
                        rest_q=0.0,
                    ),
                ]
                joints.append(
                    builder.add_joint_d6(
                        parent=bodies[i - 1],
                        child=b,
                        linear_axes=[],
                        angular_axes=axes,
                        parent_xform=wp.transform(
                            p=wp.vec3(0.0, 0.0, -h), q=wp.quat_identity()
                        ),
                        child_xform=wp.transform(
                            p=wp.vec3(0.0, 0.0, h), q=wp.quat_identity()
                        ),
                        label=f"bend_{i:02d}",
                        collision_filter_parent=True,
                    )
                )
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
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        self._build_tendons(guide_radius_frac=0.8)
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
        self._original_q = self.model.joint_q.numpy().copy()
        self._original_qd = self.model.joint_qd.numpy().copy()

    def reset(self):
        self.state_0.joint_q.assign(self._original_q)
        self.state_0.joint_qd.assign(self._original_qd)
        newton.eval_fk(
            self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0
        )
        self.state_1 = self.model.state()
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=24)
        self.sim_time = 0.0
        self.applied_tensions.fill(0.0)
        self.ramp_start.fill(0.0)
        self.ramp_target.fill(0.0)
        self.ramp_elapsed.fill(0.0)
        self.pull.zero_()
        self.tension.zero_()

    def _build_tendons(self, guide_radius_frac=0.8):
        n_t = len(self.tendon_angles)
        guide_local = np.zeros((n_t, self.n, 3), dtype=np.float32)
        for k in range(self.n):
            r = guide_radius_frac * self.radii[k]
            guide_local[:, k, 0] = r * np.cos(self.tendon_angles)
            guide_local[:, k, 1] = r * np.sin(self.tendon_angles)
            # z = 0: guide at the link center. Replace with real hole positions.
        self.n_t, self.n_spans = n_t, self.n - 1
        self.guide_body = wp.array(self.body_indices.astype(np.int32), dtype=int)
        self.guide_local = wp.array(guide_local, dtype=wp.vec3)
        self.tendon_len = wp.zeros(n_t, dtype=float)
        self.tendon_ldot = wp.zeros(n_t, dtype=float)
        self.tension = wp.zeros(n_t, dtype=float)
        self.pull = wp.zeros(n_t, dtype=float)
        self.L0 = wp.zeros(n_t, dtype=float)
        self._measure_lengths(self.state_0)
        self.L0.assign(self.tendon_len.numpy())   # rest length from initial pose

    def _measure_lengths(self, state):
        self.tendon_len.zero_()
        self.tendon_ldot.zero_()
        wp.launch(tendon_length_kernel, dim=self.n_t * self.n_spans,
                  inputs=[state.body_q, state.body_qd, self.model.body_com,
                          self.guide_body, self.guide_local, self.n_spans,
                          self.tendon_len, self.tendon_ldot],
                  device=self.model.device)

    def apply_tendon_forces(self):
        """Call after state_0.clear_forces(), before solver.step()."""
        s = self.state_0
        self._measure_lengths(s)
        wp.launch(tendon_tension_kernel, dim=self.n_t,
                  inputs=[self.tendon_len, self.tendon_ldot, self.L0, self.pull,
                          self.k_len, self.c_len, self.max_tension, self.tension],
                  device=self.model.device)
        wp.launch(tendon_force_kernel, dim=self.n_t * self.n_spans,
                  inputs=[s.body_q, self.model.body_com, self.guide_body,
                          self.guide_local, self.n_spans, self.tension, s.body_f],
                  device=self.model.device)

    def set_tendon_efforts(self):
        # Ramped command is now a normalized pull in [0, MAX_TENDON_FORCE_N]
        # (same UI range as before), mapped to shortening in meters.
        pull_m = self.max_pull * np.asarray(self.applied_tensions) / self.command_scale
        self.pull.assign(pull_m.astype(np.float32))

    def update_soft_limits(self):
        """Smoothly bias each joint drive inward near the nominal limit."""
        newton.eval_ik(self.model, self.state_0, self.plot_q, self.plot_qd)
        angles = self.plot_q.numpy()[self.q_indices]
        start = 0.65 * self.joint_limit
        progress = np.clip(
            (np.abs(angles) - start) / (self.joint_limit - start), 0.0, 1.0
        )
        smooth = progress * progress * (3.0 - 2.0 * progress)
        targets = self.control.joint_target_q.numpy()
        targets[self.target_indices] = (
            -np.sign(angles) * (0.2 * self.joint_limit) * smooth
        )
        self.control.joint_target_q.assign(targets)

    def advance_frame(self, targets=None):
        if targets is not None:
            changed = targets != self.ramp_target
            self.ramp_start[changed] = self.applied_tensions[changed]
            self.ramp_target[changed] = targets[changed]
            self.ramp_elapsed[changed] = 0.0
            self.ramp_elapsed += self.frame_dt
            fraction = (
                np.minimum(self.ramp_elapsed / self.ramp_time, 1.0)
                if self.ramp_time
                else 1.0
            )
            self.applied_tensions = self.ramp_start + fraction * (
                self.ramp_target - self.ramp_start
            )
        self.set_tendon_efforts()
        # Translational damping is zero; anneal velocities at 15 / s.
        annealing_factor = math.exp(-10.0 * self.dt)
        for _ in range(self.substeps):
            self.update_soft_limits()
            self.state_0.clear_forces()
            self.apply_tendon_forces()
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0, self.state_1, self.control, self.contacts, self.dt
            )
            wp.launch(
                anneal_body_velocities,
                dim=self.model.body_count,
                inputs=[self.state_1.body_qd, annealing_factor],
                device=self.model.device,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0
        self.sim_time += self.frame_dt


def main():
    from run import main as run

    run()


if __name__ == "__main__":
    main()
