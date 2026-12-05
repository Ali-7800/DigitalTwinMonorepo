"""
Objects for arm contact.
"""

from __future__ import annotations
import numpy as np
import newton
import warp as wp

class ContactObject:
    def __init__(self,
                 position=wp.vec3(0.03,0.0,-0.209),
                 quaternion=wp.quat_identity(),
                 color = (1,0,0),
                 fixed=True,
                 density=1000,
                 mu=0.5) -> None:
        self.xform = wp.transform(p=position, q=quaternion)
        self.color = color
        self.fixed = fixed
        self.shape = None
        self.cfg = newton.ModelBuilder.ShapeConfig(density=density,
                                                   mu=mu,
                                                   is_visible=True,
        )

class ContactSphere(ContactObject):
    def __init__(self,
                 radius = 0.01,
                  position=wp.vec3(0.03, 0, -0.209),
                  quaternion=wp.quat_identity(),
                  color=(1, 0, 0),
                  fixed=True,
                  density=1000,
                  mu=0.5,
                  ) -> None:
        super().__init__(position, quaternion, color, fixed, density, mu)
        self.radius = radius
        self.shape = "sphere"

class ContactCylinder(ContactObject):
    def __init__(self,
                radius=0.01,
                half_height=0.01,
                position=wp.vec3(0.03, 0, -0.209),
                quaternion=wp.quat_identity(),
                color=(1, 0, 0),
                fixed=True,
                density=1000,
                mu=0.5) -> None:
        super().__init__(position, quaternion, color, fixed, density, mu)
        self.radius=radius
        self.half_height = half_height
        self.shape = "cylinder"

class ContactBox(ContactObject):
    def __init__(self,
                hx=0.01,
                hy=0.01,
                hz=0.01,
                position=wp.vec3(0.03, 0, -0.209),
                quaternion=wp.quat_identity(),
                color=(1, 0, 0),
                fixed=True,
                density=1000,
                mu=0.5) -> None:
        super().__init__(position, quaternion, color, fixed, density, mu)
        self.hx = hx
        self.hy = hy
        self.hz = hz
        self.shape = "box"

class ContactMesh(ContactObject):
    def __init__(self,
                pv_mesh,
                position=wp.vec3(0.03, 0, -0.209),
                quaternion=wp.quat_identity(),
                color=(1, 0, 0),
                fixed=True,
                density=1000,
                mu=0.5) -> None:
        super().__init__(position, quaternion, color, fixed, density, mu)
        # Extract (N, 3) float32 vertices and flattened int32 triangle indices
        vertices = np.asarray(pv_mesh.points, dtype=np.float32)
        indices = np.asarray(pv_mesh.regular_faces, dtype=np.int32).reshape(-1)
        

        # Create the Newton Mesh and attach it to a body
        self.mesh = newton.Mesh(vertices,
                                indices,
                                )
        self.shape = "mesh"
