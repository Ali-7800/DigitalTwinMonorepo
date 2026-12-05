"""Apply prescribed tendon tension through the ideal joint moment arms."""
from spirob.mechanics.tendons import ideal_tendon_efforts


def joint_tendon_efforts(robot):
    return ideal_tendon_efforts(
        robot.applied_tensions,
        robot.tendon_angles,
        robot.radii,
        robot.dof_indices,
        robot.model.joint_dof_count,
    )
