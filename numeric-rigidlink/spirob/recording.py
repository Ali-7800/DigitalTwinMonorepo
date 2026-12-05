"""Read-only state snapshots; recording never advances material history."""

from pathlib import Path
import numpy as np
from spirob.data import JOINT_STATE_SCHEMA, BRANCH_STATE_SCHEMA
from rotations import inverse, product, rotate, rotation_exp, rotation_log


class StateRecorder:
    def __init__(self):
        self.frames = []

    def __call__(self, time, robot, tensions):
        if hasattr(robot, "ends"):
            m = robot.material
            rotation = rotation_log(robot.rotation)
            strain = m.strain.copy()
            reference = m.reference.copy()
            lengths = robot.length
            ends = robot.ends
            orientation = robot.orientation
            branches = m.ratios[:, None, None] * m.z
            if m.bend_memory_scale is not None:
                branches = branches.copy()
                branches[:, :, :2] *= m.bend_memory_scale
            branches = m.stiffness[None] * branches
            equilibrium = m.stiffness * strain
            loss = (
                -m.softening_max * np.expm1(-m.softening_history)
                if m.softening_max
                else np.zeros(len(strain))
            )
            equilibrium[:, :2] *= 1 - loss[:, None]
            if m.large_bend_stiffness_ratio != 1:
                e = strain[:, :2]
                k = m.stiffness[:, :2] * (1 - loss[:, None])
                equilibrium[:, :2] += (
                    k
                    * (m.large_bend_stiffness_ratio - 1)
                    * (e - m.bend_transition_rad * np.arctan(e / m.bend_transition_rad))
                )
            radius_per_length = robot.surface_strain_per_rad
            internal_rotation = m.z.copy()
            yield_angle = np.broadcast_to(m.yield_angle, strain.shape).copy()
            hardening = (
                m.back_angle.copy()
                if m.back_angle is not None
                else np.zeros_like(strain)
            )
            accumulated_flow = (
                getattr(m, "accumulated_bend_flow", np.zeros((len(strain), 1)))
                .copy()
                .reshape(-1)
            )
            softening_history = getattr(
                m, "softening_history", np.zeros(len(strain))
            ).copy()
        else:
            import newton

            poses = robot.state_0.body_q.numpy()[robot.body_indices]
            orientation = poses[:, 3:]
            local = np.tile([0.0, 0.0, -robot.segment_length / 2], (robot.n, 1))
            ends = poses[:, :3] + rotate(orientation, local)
            newton.eval_ik(robot.model, robot.state_0, robot.plot_q, robot.plot_qd)
            ids = robot.q_indices.reshape(-1, 2)[:, :1] + np.arange(3)
            rotation = robot.plot_q.numpy()[ids]
            plastic = (
                robot.plasticity.reference
                if robot.plasticity
                else np.zeros_like(rotation)
            )
            reference = rotation_exp(plastic)
            strain = rotation - plastic
            lengths = robot.segment_lengths
            k = np.column_stack(
                (robot.stiffness, robot.stiffness, robot.twist_stiffness)
            )
            equilibrium = k * strain
            if hasattr(robot.material, "branches"):
                branch_state = robot.material.branches
                if hasattr(branch_state, "numpy"):
                    branch_state = branch_state.numpy().reshape(-1, robot.n - 1, 2)
                branches = np.pad(branch_state, ((0, 0), (0, 0), (0, 1)))
            else:
                branches = np.zeros((0, len(strain), 3))
            if hasattr(getattr(robot.material, "history", None), "numpy"):
                # The routed adapter writes the current memory torque directly to bending DOFs.
                moment = -robot.control.joint_f.numpy()[robot.dof_indices].reshape(-1, 2)
                memory_override = np.pad(moment, ((0, 0), (0, 1)))
            elif hasattr(robot.material, "history") and len(robot.material.history):
                history = np.asarray(robot.material.history)
                derivative = np.tensordot(
                    robot.material.weights[: len(history)], history, axes=(0, 0)
                )
                factor = np.asarray(robot.material.factor)
                moment = (
                    factor[:, None] * derivative if factor.ndim else factor * derivative
                )
                memory_override = np.pad(moment, ((0, 0), (0, 1)))
            else:
                memory_override = None
            radius_per_length = (robot.radii[:-1] + robot.radii[1:]) / (
                lengths[:-1] + lengths[1:]
            )
            loss = np.zeros(len(strain))
            internal_rotation = np.zeros_like(branches)
            if hasattr(robot.material, "stiffnesses"):
                stiffnesses = robot.material.stiffnesses
                stiffnesses = (
                    stiffnesses.reshape((-1, 1, 1))
                    if stiffnesses.ndim == 1
                    else stiffnesses[:, :, None]
                )
                np.divide(
                    branches[:, :, :2],
                    stiffnesses,
                    out=internal_rotation[:, :, :2],
                    where=stiffnesses > 0,
                )
            yield_angle = (
                np.broadcast_to(robot.plasticity.yield_angle, strain.shape).copy()
                if robot.plasticity
                else np.zeros_like(strain)
            )
            hardening = np.zeros_like(strain)
            accumulated_flow = np.zeros(len(strain))
            softening_history = np.zeros(len(strain))
        joint_length = (lengths[:-1] + lengths[1:]) / 2
        memory = branches.sum(axis=0)
        if not hasattr(robot, "ends") and memory_override is not None:
            memory = memory_override
        self.frames.append(
            dict(
                time=float(time),
                ends=ends.copy(),
                orientation=orientation.copy(),
                rotation=rotation.copy(),
                strain=strain.copy(),
                reference=reference.copy(),
                curvature=strain / joint_length[:, None],
                surface_strain=np.linalg.norm(strain[:, :2], axis=1)
                * radius_per_length,
                equilibrium=equilibrium.copy(),
                memory=memory.copy(),
                branches=branches.copy(),
                softening=loss.copy(),
                yield_angle=yield_angle,
                hardening_back_angle=hardening,
                accumulated_plastic_flow=accumulated_flow,
                softening_history=softening_history,
                branch_internal_rotation=internal_rotation,
                stop_memory=getattr(robot, "stop_memory", np.zeros(len(strain))).copy(),
                tensions=np.array(tensions, copy=True),
            )
        )

    def arrays(self):
        if not self.frames:
            raise ValueError("No state frames were recorded")
        return {
            key: np.asarray([frame[key] for frame in self.frames])
            for key in self.frames[0]
        }

    def save(self, prefix):
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        data = self.arrays()
        np.savez_compressed(str(prefix) + "_states.npz", **data)
        plastic = rotation_log(data["reference"])

        def rows():
            for frame, time in enumerate(data["time"]):
                for joint in range(data["strain"].shape[1]):
                    yield (
                        time,
                        joint + 1,
                        *data["rotation"][frame, joint],
                        *data["strain"][frame, joint],
                        *data["reference"][frame, joint],
                        *plastic[frame, joint],
                        *data["curvature"][frame, joint],
                        data["surface_strain"][frame, joint],
                        *data["equilibrium"][frame, joint],
                        *data["memory"][frame, joint],
                        data["softening"][frame, joint],
                    )

        JOINT_STATE_SCHEMA.write(str(prefix) + "_joint_states.csv", rows())

        def branch_rows():
            for frame, time in enumerate(data["time"]):
                for branch in range(data["branches"].shape[1]):
                    for joint in range(data["strain"].shape[1]):
                        yield (
                            time,
                            joint + 1,
                            branch + 1,
                            *data["branches"][frame, branch, joint],
                        )

        BRANCH_STATE_SCHEMA.write(str(prefix) + "_branch_states.csv", branch_rows())
        return data
