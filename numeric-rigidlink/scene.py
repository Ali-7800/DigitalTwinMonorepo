"""Named environment elements, installed before the Newton model is finalized."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class SceneObject:
    name: str
    add_to_builder: Callable


def register_objects(builder, objects):
    objects = tuple(objects)
    names = [obj.name for obj in objects]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("Scene objects require unique, nonempty names")
    return {obj.name: obj.add_to_builder(builder) for obj in objects}


def cylindrical_post():
    """Fixed frictionless post for the routed arm's pull-and-hold experiment."""
    import math
    import newton
    import warp as wp

    def install(builder):
        pose = wp.transform(wp.vec3(0.036, 0, -0.23),
                            wp.quat_from_axis_angle(wp.vec3(1, 0, 0), math.pi / 2))
        body = builder.add_link(xform=pose, label="contact_object")
        builder.add_shape_cylinder(body, radius=0.015, half_height=0.05,
                                   color=(1, 0, 0), cfg=newton.ModelBuilder.ShapeConfig(mu=0))
        joint = builder.add_joint_fixed(parent=-1, child=body, parent_xform=pose)
        builder.add_articulation([joint], label="fixture")
        return body

    return SceneObject("post", install)
