"""Overdamped rigid-link motion with the original ideal tendon moment arms."""

import numpy as np

from spirob.geometry import DEFAULT_GEOMETRY, read_link_geometry
from spirob.materials.joint import RotationalVEP
from spirob.materials.elastic import section_properties
from rotations import inverse, product, rotate, rotation_exp, rotation_log


class OverdampedSpiRob:
    """Follow slow tendon ramps with optional nonadjacent link contact."""

    def __init__(
        self,
        *,
        stiffness,
        density,
        poisson_ratio,
        joint_limit_deg,
        joint_limit_gain,
        gravity_m_s2,
        moment_arm_fraction,
        joint_bend_yield_deg=None,
        tip_moment_fraction=None,
        joint_bend_scales=None,
        distal_moment_ratio=1.0,
        distal_yield_ratio=1.0,
        taper_slope_ratio=1.0,
        distal_bend_ratio=1.0,
        memory_xy_ratio=1.0,
        bend_xy_ratio=1.0,
        guide_curve_fraction=None,
        guide_span_fraction=1.0,
        axial_compliance_scale=0.0,
        shear_compliance_scale=0.0,
        center_guides=False,
        distal_relaxation_ratio=1.0,
        distal_memory_ratio=1.0,
        mid_yield_factor=1.0,
        spatial_yield_ratio=1.0,
        distal_rate_ratio=1.0,
        tip_flow_exponent=None,
        preload_bend_gain=0.0,
        breakaway_gain=0.0,
        distal_breakaway_ratio=1.0,
        fold_base_deg=None,
        fold_tip_deg=None,
        fold_gain=8.0,
        distal_fold_gain_ratio=1.0,
        fold_exponent=1.0,
        fold_time_ratio=1.0,
        fold_transient_ratio=0.0,
        contact_stiffness=0.0,
        mass_scale=1.0,
        tendon_order=tuple(range(6)),
        shear_modulus_pa=None,
        routing_friction=0.0,
        geometry_file=DEFAULT_GEOMETRY,
        substeps=4,
        output_hz=60,
        tendon_gains=(1.0,) * 6,
        **material,
    ):
        if (
            not np.isfinite(
                [
                    stiffness,
                    density,
                    poisson_ratio,
                    joint_limit_deg,
                    joint_limit_gain,
                    gravity_m_s2,
                    moment_arm_fraction,
                    output_hz,
                ]
            ).all()
            or stiffness <= 0
            or density <= 0
            or not 0 < poisson_ratio <= 0.5
            or not 0 < joint_limit_deg < 90
            or joint_limit_gain < 0
            or gravity_m_s2 < 0
            or not 0 < moment_arm_fraction <= 1
            or substeps < 1
            or output_hz <= 0
        ):
            raise ValueError("Invalid geometry, stiffness, limits or solver settings")
        if not np.isfinite(routing_friction) or routing_friction < 0:
            raise ValueError("Routing friction must be finite and nonnegative")
        self.tendon_gains = np.asarray(tendon_gains, dtype=float)
        if self.tendon_gains.shape != (6,) or not np.all(
            (self.tendon_gains >= 0.5) & (self.tendon_gains <= 1.5)
        ):
            raise ValueError("Expected six tendon gains in [0.5, 1.5]")
        self.routing_friction = routing_friction
        self.length, inner, outer = read_link_geometry(geometry_file)
        ratios = np.array(
            [
                distal_moment_ratio,
                distal_yield_ratio,
                taper_slope_ratio,
                distal_bend_ratio,
            ]
        )
        if not np.all(np.isfinite(ratios) & (ratios > 0)):
            raise ValueError("Geometry ratios must be positive and finite")
        outer = outer + (taper_slope_ratio - 1) * (outer - outer[0])
        if np.any(outer <= inner):
            raise ValueError("Corrected outer radius must exceed the bore radius")
        station = np.cumsum(self.length)[:-1]
        distal_profile = ((station - station[0]) / (station[-1] - station[0])) ** 2
        from spirob.mechanics.contact import LinkContact

        self.contact = (
            LinkContact(self.length, outer, contact_stiffness)
            if contact_stiffness > 0
            else None
        )
        second_moment, joint_compliance = section_properties(self.length, inner, outer)
        bend = 2 * stiffness / joint_compliance
        if shear_modulus_pa is None:
            shear_modulus_pa = stiffness / (2 * (1 + poisson_ratio))
        if not np.isfinite(shear_modulus_pa) or shear_modulus_pa <= 0:
            raise ValueError("Shear modulus must be positive and finite")
        if not np.isfinite(shear_compliance_scale) or shear_compliance_scale < 0:
            raise ValueError("Shear compliance scale must be finite and nonnegative")
        if not np.isfinite(axial_compliance_scale) or axial_compliance_scale < 0:
            raise ValueError("Axial compliance scale must be finite and nonnegative")
        self.shear_offset = None
        if shear_compliance_scale or axial_compliance_scale:
            if not center_guides or self.contact is not None:
                raise ValueError(
                    "Transverse joint shear requires center guides and contact off"
                )
            link_compliance = self.length / (
                shear_modulus_pa * np.pi * (outer**2 - inner**2)
            )
            self.shear_compliance = (
                shear_compliance_scale
                * (link_compliance[:-1] + link_compliance[1:])
                / 2
            )
            axial = (
                axial_compliance_scale
                * (link_compliance[:-1] + link_compliance[1:])
                * shear_modulus_pa
                / (2 * stiffness)
            )
            self.translation_compliance = np.column_stack(
                (self.shear_compliance, self.shear_compliance, axial)
            )
            self.shear_offset = np.zeros((len(bend), 3))
            self.shear_dt_ratio = material["damping_time_s"] * output_hz * substeps
        # Circular annulus has polar second moment J = 2 I.
        torsion = 4 * shear_modulus_pa / joint_compliance
        bend *= 1 + (distal_bend_ratio - 1) * distal_profile
        if joint_bend_scales is not None:
            scales = np.asarray(joint_bend_scales, dtype=float)
            if scales.shape != bend.shape or not np.all(
                np.isfinite(scales) & (scales > 0)
            ):
                raise ValueError("Expected one positive bending scale per moving joint")
            bend *= scales
        if not np.isfinite(bend_xy_ratio) or bend_xy_ratio <= 0:
            raise ValueError("Bending stiffness X/Y ratio must be finite and positive")
        axis_scale = np.sqrt(bend_xy_ratio)
        self.k = np.column_stack((bend * axis_scale, bend / axis_scale, torsion))
        if not np.isfinite(mass_scale) or mass_scale <= 0:
            raise ValueError("Mass scale must be positive and finite")
        self.weight = (
            mass_scale
            * gravity_m_s2
            * density
            * np.pi
            * (outer**2 - inner**2)
            * self.length
        )
        self.distal_weight = np.cumsum(self.weight[::-1])[::-1][1:, None]
        self.moment_arm = (moment_arm_fraction / 2) * (outer[:-1] + outer[1:])[:, None]
        if tip_moment_fraction is not None:
            if not 0 < tip_moment_fraction <= 1:
                raise ValueError("Tip tendon fraction must be in (0,1]")
            fraction = np.interp(
                station, station[[0, -1]], [moment_arm_fraction, tip_moment_fraction]
            )
            self.moment_arm = (fraction * (outer[:-1] + outer[1:]) / 2)[:, None]
        self.moment_arm *= (1 + (distal_moment_ratio - 1) * distal_profile)[:, None]
        angles = np.arange(6) * (2 * np.pi / 6)
        if sorted(tendon_order) != list(range(6)):
            raise ValueError(
                "Tendon order must be a permutation of channels 0 through 5"
            )
        angles = angles[np.argsort(tendon_order)]
        self.tendon_map = np.stack(
            (np.sin(angles), -np.cos(angles), np.zeros(6)), axis=1
        )
        if guide_curve_fraction is not None and (
            not center_guides or not 0 < guide_curve_fraction <= 1
        ):
            raise ValueError(
                "Guide curve requires center guides and a control fraction in (0,1]"
            )
        if not 0 < guide_span_fraction <= 1 or (
            guide_span_fraction != 1 and not center_guides
        ):
            raise ValueError(
                "Free tendon span requires guide routing and a fraction in (0, 1]"
            )
        if (
            not np.isfinite(preload_bend_gain)
            or preload_bend_gain < 0
            or (preload_bend_gain and not center_guides)
        ):
            raise ValueError(
                "Preload bending requires a nonnegative gain and guide routing"
            )
        self.preload_lever = (
            preload_bend_gain * (outer[:-1] + outer[1:]) / 2
            if preload_bend_gain
            else None
        )
        if (
            not np.isfinite(breakaway_gain)
            or breakaway_gain < 0
            or (breakaway_gain and not center_guides)
        ):
            raise ValueError(
                "Joint breakaway requires nonnegative gain and guide routing"
            )
        self.breakaway_lever = (
            breakaway_gain * (outer[:-1] + outer[1:]) / 2 if breakaway_gain else None
        )
        if not np.isfinite(distal_breakaway_ratio) or distal_breakaway_ratio <= 0:
            raise ValueError("Distal breakaway ratio must be finite and positive")
        if self.breakaway_lever is not None and distal_breakaway_ratio != 1:
            fraction = (station - station[0]) / (station[-1] - station[0])
            self.breakaway_lever *= distal_breakaway_ratio**fraction
        self.center_guides = center_guides
        if center_guides:
            if routing_friction or distal_moment_ratio != 1:
                raise ValueError(
                    "Center-guide routing assumes frictionless tendons and unmodified guide radii"
                )
            centers = np.cumsum(self.length) - self.length / 2
            tip_fraction = (
                moment_arm_fraction
                if tip_moment_fraction is None
                else tip_moment_fraction
            )
            fractions = np.interp(
                centers, centers[[0, -1]], [moment_arm_fraction, tip_fraction]
            )
            if guide_curve_fraction is not None:
                t = (centers - centers[0]) / (centers[-1] - centers[0])
                fractions += (
                    2
                    * t
                    * (1 - t)
                    * (guide_curve_fraction - (moment_arm_fraction + tip_fraction) / 2)
                )
            radial = np.stack(
                (np.cos(angles), np.sin(angles), np.zeros_like(angles)), axis=1
            )
            guides = (outer * fractions)[:, None, None] * radial
            self.parent_guides = guides[:-1].copy()
            self.child_guides = guides[1:].copy()
            # The cable exits and enters straight guide passages on either side of the joint.
            self.parent_guides[:, :, 2] = (
                guide_span_fraction * self.length[:-1, None] / 2
            )
            self.child_guides[:, :, 2] = (
                -guide_span_fraction * self.length[1:, None] / 2
            )
        self.rotation = np.tile([0.0, 0.0, 0.0, 1.0], (len(bend), 1))
        self.transmitted = np.zeros((len(bend), 6))
        self.identity = np.array([[0.0, 0.0, 0.0, 1.0]])
        self.limit = np.radians(joint_limit_deg)
        if (
            not np.isfinite(fold_transient_ratio)
            or fold_transient_ratio < 0
            or (fold_transient_ratio and fold_base_deg is None)
        ):
            raise ValueError(
                "Transient stop strength requires a radial stop and a finite nonnegative ratio"
            )
        if not np.isfinite(fold_time_ratio) or fold_time_ratio <= 0:
            raise ValueError("Fold relaxation-time ratio must be positive and finite")
        if not np.isfinite(distal_fold_gain_ratio) or distal_fold_gain_ratio <= 0:
            raise ValueError("Distal fold gain ratio must be finite and positive")
        if not np.isfinite(fold_exponent) or fold_exponent <= 0:
            raise ValueError("Fold closure exponent must be finite and positive")
        self.fold_exponent = fold_exponent
        self.fold_reference_angle = np.radians(5.0)
        self.fold_transient_ratio = fold_transient_ratio
        if fold_transient_ratio:
            dt_over_tau = 1 / (
                output_hz * substeps * material["relaxation_time_s"] * fold_time_ratio
            )
            self.stop_decay = np.exp(-dt_over_tau)
            self.stop_gain = -np.expm1(-dt_over_tau) / dt_over_tau
            self.stop_memory = np.zeros_like(bend)
            self.previous_closure = np.zeros_like(bend)
        self.fold_limit = None
        if fold_base_deg is not None or fold_tip_deg is not None:
            if (
                not all(
                    x is not None and 0 < x < 90 for x in (fold_base_deg, fold_tip_deg)
                )
                or not 0 < fold_gain < np.inf
            ):
                raise ValueError("Invalid fold angles or gain")
            self.fold_limit = np.radians(
                np.interp(station, station[[0, -1]], [fold_base_deg, fold_tip_deg])
            )
            self.fold_stiffness = fold_gain * bend
            if distal_fold_gain_ratio != 1:
                fraction = (station - station[0]) / (station[-1] - station[0])
                self.fold_stiffness *= distal_fold_gain_ratio**fraction
        self.limit_gain = joint_limit_gain
        self.frame_dt = 1 / output_hz
        if not np.isfinite(distal_memory_ratio) or distal_memory_ratio <= 0:
            raise ValueError(
                "Distal Maxwell stiffness ratio must be finite and positive"
            )
        memory_scale = None
        if distal_memory_ratio != 1:
            fraction = (station - station[0]) / (station[-1] - station[0])
            memory_scale = distal_memory_ratio**fraction
        if not np.isfinite(memory_xy_ratio) or memory_xy_ratio <= 0:
            raise ValueError("Maxwell X/Y strength ratio must be positive and finite")
        if memory_xy_ratio != 1:
            profile = np.ones_like(station) if memory_scale is None else memory_scale
            scale = np.sqrt(memory_xy_ratio)
            memory_scale = profile[:, None] * np.array([scale, 1 / scale])
        if not np.isfinite(distal_relaxation_ratio) or distal_relaxation_ratio <= 0:
            raise ValueError("Distal relaxation-time ratio must be positive and finite")
        time_scale = None
        if distal_relaxation_ratio != 1:
            fraction = (station - station[0]) / (station[-1] - station[0])
            time_scale = distal_relaxation_ratio**fraction
        self.surface_strain_per_rad = (outer[:-1] + outer[1:]) / (
            self.length[:-1] + self.length[1:]
        )
        self.material = RotationalVEP(
            self.k,
            self.frame_dt / substeps,
            bend_time_scale=time_scale,
            bend_memory_scale=memory_scale,
            surface_strain_per_rad=(outer[:-1] + outer[1:])
            / (self.length[:-1] + self.length[1:]),
            **material,
        )
        if tip_flow_exponent is not None:
            if (
                not self.material.radial_bend_yield
                or not np.isfinite(tip_flow_exponent)
                or tip_flow_exponent <= 0
            ):
                raise ValueError(
                    "Tip flow exponent requires radial bending yield and a positive finite exponent"
                )
            self.material.bend_flow_exponent = np.interp(
                station,
                station[[0, -1]],
                [self.material.plastic_exponent, tip_flow_exponent],
            )[:, None]
        if not np.isfinite(distal_rate_ratio) or distal_rate_ratio <= 0:
            raise ValueError("Distal plastic rate ratio must be finite and positive")
        if distal_rate_ratio != 1:
            fraction = (station - station[0]) / (station[-1] - station[0])
            rate = material["plastic_rate_s_inv"] * distal_rate_ratio**fraction
            scale = np.full_like(self.k, self.material.flow_scale)
            scale[:, :2] = -np.expm1(-rate[:, None] * self.frame_dt / substeps)
            self.material.flow_scale = scale
        if distal_yield_ratio != 1:
            # Surface-strain yield gives an angular threshold proportional to length/radius.
            aspect = (self.length[:-1] + self.length[1:]) / (outer[:-1] + outer[1:])
            profile = np.log(aspect / aspect[0]) / np.log(aspect[-1] / aspect[0])
            angles = np.tile(self.material.yield_angle, (len(bend), 1))
            angles[:, :2] *= distal_yield_ratio ** profile[:, None]
            self.material.yield_angle = angles
        if not np.isfinite(spatial_yield_ratio) or spatial_yield_ratio <= 0:
            raise ValueError("Distal/proximal yield ratio must be positive and finite")
        if not np.isfinite(mid_yield_factor) or mid_yield_factor <= 0:
            raise ValueError("Mid-arm yield factor must be positive and finite")
        if spatial_yield_ratio != 1 or mid_yield_factor != 1:
            if joint_bend_yield_deg is not None or distal_yield_ratio != 1:
                raise ValueError("Choose one spatial yield law")
            joint_radius = (outer[:-1] + outer[1:]) / 2
            fraction = np.log(joint_radius / joint_radius[0]) / np.log(
                joint_radius[-1] / joint_radius[0]
            )
            angles = np.broadcast_to(self.material.yield_angle, self.k.shape).copy()
            angles[:, :2] *= spatial_yield_ratio ** fraction[:, None]
            if mid_yield_factor != 1:
                mid_weight = 1 - np.abs(2 * fraction - 1)
                angles[:, :2] *= mid_yield_factor ** mid_weight[:, None]
            self.material.yield_angle = angles
        if joint_bend_yield_deg is not None:
            thresholds = np.asarray(joint_bend_yield_deg, dtype=float)
            if thresholds.shape != bend.shape or not np.all(
                np.isfinite(thresholds) & (thresholds > 0)
            ):
                raise ValueError("Expected one positive bending yield angle per joint")
            angles = np.broadcast_to(self.material.yield_angle, self.k.shape).copy()
            angles[:, :2] = np.radians(thresholds[:, None])
            self.material.yield_angle = angles
        self.link_vectors = np.column_stack((np.zeros((len(outer), 2)), -self.length))
        self.update_kinematics()

    def update_kinematics(self):
        # Parallel prefix of relative rotations, including the fixed base link.
        orientation = np.concatenate((self.identity, self.rotation))
        width = 1
        while width < len(orientation):
            orientation[width:] = product(orientation[:-width], orientation[width:])
            width *= 2
        self.orientation = orientation
        vectors = rotate(orientation, self.link_vectors)
        self.ends = np.cumsum(vectors, axis=0)
        if self.shear_offset is not None:
            self.world_shear = rotate(orientation[:-1], self.shear_offset)
            self.ends[1:] += np.cumsum(self.world_shear, axis=0)
        self.centers = self.ends - vectors / 2

    def advance_frame(self, tensions):
        for forces in tensions * self.tendon_gains:
            angle = rotation_log(self.rotation)
            local_forces = forces
            if self.routing_friction:
                # Effective centerline wrap from preceding guides. Retain tension
                # inside the capstan stick band through holds and reversals.
                bend = np.arccos(
                    np.clip(1 - 2 * np.sum(self.rotation[:, :2] ** 2, axis=1), -1, 1)
                )
                wrap = np.r_[0.0, np.cumsum(bend[:-1])][:, None]
                factor = np.exp(self.routing_friction * wrap)
                self.transmitted = np.clip(
                    self.transmitted, forces / factor, forces * factor
                )
                local_forces = self.transmitted
            tendon = self.moment_arm * (local_forces @ self.tendon_map)
            weighted_centers = self.centers * self.weight[:, None]
            distal = np.cumsum(weighted_centers[::-1], axis=0)[::-1][1:]
            lever = distal - self.distal_weight * self.ends[:-1]
            if self.shear_offset is not None:
                lever -= self.distal_weight * self.world_shear
            gravity = np.column_stack((-lever[:, 1], lever[:, 0], np.zeros(len(lever))))
            if self.contact is not None:
                gravity += self.contact.moments(
                    self.centers, self.orientation, self.ends
                )
            preload_stiffness = breakaway_moment = None
            if self.center_guides:
                # Only the span crossing this joint changes length under its virtual rotation.
                guides = self.parent_guides
                if self.shear_offset is not None:
                    guides = guides - self.shear_offset[:, None]
                parent = rotate(inverse(self.rotation)[:, None], guides)
                span = parent - self.child_guides
                direction = span / np.maximum(
                    np.linalg.norm(span, axis=2, keepdims=True), 1e-12
                )
                if self.shear_offset is not None:
                    # The parent-frame sliding joint carries gravity and the crossing tendon spans.
                    pull = rotate(
                        self.rotation, np.einsum("jta,t->ja", direction, forces)
                    )
                    weight = np.zeros_like(pull)
                    weight[:, 2] = -self.distal_weight[:, 0]
                    pull += rotate(inverse(self.orientation[:-1]), weight)
                    compliance = self.translation_compliance
                    tangent_bound = (
                        forces / np.maximum(np.linalg.norm(span, axis=2), 1e-12)
                    ).sum(1)[:, None]
                    self.shear_offset += (compliance * pull - self.shear_offset) / (
                        1 + self.shear_dt_ratio + compliance * tangent_bound
                    )
                if self.preload_lever is not None or self.breakaway_lever is not None:
                    compression = np.maximum(direction[:, :, 2] @ forces, 0.0)
                    if self.preload_lever is not None:
                        preload_stiffness = (self.preload_lever * compression)[:, None]
                    if self.breakaway_lever is not None:
                        breakaway_moment = (self.breakaway_lever * compression)[:, None]
                tendon_local = np.einsum(
                    "jta,t->ja", np.cross(self.child_guides, direction), forces
                )
            else:
                tendon_local = rotate(inverse(self.rotation), tendon)
            load = tendon_local + rotate(inverse(self.orientation[1:]), gravity)
            stop = (
                self.k
                * self.limit_gain
                * np.sign(angle)
                * np.maximum(np.abs(angle) - self.limit, 0)
            )
            if self.fold_limit is not None:
                # In the child frame the bend axis is parent z crossed with child z.
                parent_z = rotate(inverse(self.rotation), np.array([0.0, 0.0, 1.0]))
                axis = np.column_stack((parent_z[:, 1], -parent_z[:, 0]))
                sine = np.linalg.norm(axis, axis=1)
                fold = np.arctan2(sine, parent_z[:, 2])
                closure = np.maximum(fold - self.fold_limit, 0)
                if self.fold_exponent != 1:
                    closure = (
                        self.fold_reference_angle
                        * (closure / self.fold_reference_angle) ** self.fold_exponent
                    )
                torque = self.fold_stiffness * closure
                if self.fold_transient_ratio:
                    self.stop_memory = np.where(
                        closure > 0,
                        self.stop_decay * self.stop_memory
                        + self.stop_gain * (closure - self.previous_closure),
                        0.0,
                    )
                    torque = self.fold_stiffness * np.maximum(
                        closure + self.fold_transient_ratio * self.stop_memory, 0
                    )
                    self.previous_closure = closure
                stop[:, :2] = axis * (torque / np.maximum(sine, 1e-12))[:, None]
            load -= stop
            self.rotation = integrate_material(
                self.material, self.rotation, load, preload_stiffness, breakaway_moment
            )
            self.update_kinematics()


def integrate_material(
    material, rotation, moment, preload_stiffness=None, breakaway_moment=None
):
    restoring, compliance = material.begin_step(rotation, preload_stiffness)
    # Solve the damping and spring balance with a local diagonal tangent.
    # It is exact for a fixed-reference single-axis strain increment.
    net_moment = moment - restoring
    if breakaway_moment is not None:
        # Independent dry-friction sliders in the two local bending directions.
        bend = net_moment[:, :2]
        threshold = breakaway_moment
        if material.breakaway_history_ratio != 1:
            saturation = -np.expm1(
                -material.accumulated_bend_flow / material.yield_angle[..., :1]
            )
            threshold = threshold * (
                1 + (material.breakaway_history_ratio - 1) * saturation
            )
        if material.sliding_direction is not None:
            # Continued slip sees kinetic friction. Rest or reversal requires breakaway again.
            threshold = threshold * np.where(
                bend * material.sliding_direction > 0,
                material.sliding_threshold_ratio,
                1.0,
            )
        bend -= np.clip(bend, -threshold, threshold)
        if material.sliding_direction is not None:
            material.sliding_direction[:] = np.sign(bend)
    rotation = product(rotation, rotation_exp(compliance * net_moment))
    rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
    material.commit_step(rotation)
    return rotation
