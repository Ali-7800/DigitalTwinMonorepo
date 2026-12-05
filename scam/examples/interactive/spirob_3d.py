"""Headless force-driven model for the lockstep simulation API."""
from __future__ import annotations

import math

import numpy as np
import newton
import warp as wp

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

MAX_TENDON_FORCE_N = 50.0


class SpiRob:
    def __init__(self, *, links=21, length=0.27,
                 root_radius=0.022, tip_radius=0.007,
                 stiffness=1e1, density=500.0,
                 joint_limit_deg=30.0, substeps=16, num_tendon=6, ramp_time=0.5):
        if num_tendon < 1:
            raise ValueError("num_tendon must be positive")
        if not math.isfinite(ramp_time) or ramp_time < 0:
            raise ValueError("ramp_time must be finite and nonnegative")
        if not math.isfinite(joint_limit_deg) or not 0 < joint_limit_deg < 90:
            raise ValueError("joint_limit_deg must be between 0 and 90 degrees")
        self.n = links
        self.length = length
        self.segment_length = length / links
        self.radii = np.linspace(root_radius, tip_radius, links)
        self.tendon_angles = 2.0 * np.pi * np.arange(num_tendon) / num_tendon
        self.ramp_time = ramp_time
        self.applied_tensions = np.zeros(num_tendon)
        self.ramp_start = self.applied_tensions.copy()
        self.ramp_target = self.applied_tensions.copy()
        self.ramp_elapsed = np.zeros(num_tendon)
        self.stiffness = stiffness
        self.joint_limit = math.radians(joint_limit_deg)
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
                # Apply a gradual drive near the nominal limit; retain a wider
                # hard limit as a backup against the XPBD limit/drive switch.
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
        newton.eval_fk(self.model, self.state_0.joint_q,
                       self.state_0.joint_qd, self.state_0)
        self.state_1 = self.model.state()
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=24)
        self.sim_time = 0.0
        self.applied_tensions.fill(0.0)
        self.ramp_start.fill(0.0)
        self.ramp_target.fill(0.0)
        self.ramp_elapsed.fill(0.0)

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


    def update_soft_limits(self):
        """Smoothly bias each joint drive inward near the nominal limit."""
        newton.eval_ik(self.model, self.state_0, self.plot_q, self.plot_qd)
        angles = self.plot_q.numpy()[self.q_indices]
        start = 0.65 * self.joint_limit
        progress = np.clip((np.abs(angles) - start) / (self.joint_limit - start), 0.0, 1.0)
        smooth = progress * progress * (3.0 - 2.0 * progress)
        targets = self.control.joint_target_q.numpy()
        targets[self.target_indices] = -np.sign(angles) * (0.2 * self.joint_limit) * smooth
        self.control.joint_target_q.assign(targets)


    def advance_frame(self, targets=None):
        if targets is not None:
            changed = targets != self.ramp_target
            self.ramp_start[changed] = self.applied_tensions[changed]
            self.ramp_target[changed] = targets[changed]
            self.ramp_elapsed[changed] = 0.0
            self.ramp_elapsed += self.frame_dt
            fraction = np.minimum(self.ramp_elapsed / self.ramp_time, 1.0) if self.ramp_time else 1.0
            self.applied_tensions = self.ramp_start + fraction * (self.ramp_target - self.ramp_start)
        self.set_tendon_efforts()
        # Translational damping is zero; anneal velocities at 15 / s.
        annealing_factor = math.exp(-10.0 * self.dt)
        for _ in range(self.substeps):
            self.update_soft_limits()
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
