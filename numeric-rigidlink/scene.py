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
