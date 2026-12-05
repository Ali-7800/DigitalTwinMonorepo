"""Frictionless penalty contact between convex polygonal link envelopes."""

import numpy as np
from rotations import rotate

FACETS = 16
CONTACT_STIFFNESS_N_M = 2000.0


class LinkContact:
    def __init__(self, lengths, radii, stiffness):
        self.stiffness = stiffness
        self.half = lengths / 2
        self.radii = radii
        self.bound = np.hypot(self.half, radii)
        self.left, self.right = np.triu_indices(len(lengths), 2)
        theta = 2 * np.pi * np.arange(FACETS) / FACETS
        ring = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(FACETS)))
        top = radii[:, None, None] * ring
        top[:, :, 2] = self.half[:, None]
        self.vertices = np.concatenate((top, top * [1, 1, -1]), axis=1)
        edges = np.roll(ring, -1, axis=0) - ring
        self.edges = np.vstack(
            (edges[: FACETS // 2] / np.linalg.norm(edges[0]), [0, 0, 1])
        )
        self.normals = np.vstack((np.cross(self.edges[:-1], [0, 0, 1]), [0, 0, 1]))
        self.events = 0
        self.max_depth = 0.0

    def moments(self, centers, orientation, ends):
        torque = np.zeros_like(ends[:-1])
        delta = centers[self.right] - centers[self.left]
        near = (
            np.sum(delta**2, axis=1)
            < (self.bound[self.left] + self.bound[self.right]) ** 2
        )
        if not near.any():
            return torque
        verts = rotate(orientation[:, None], self.vertices) + centers[:, None]
        normals = rotate(orientation[:, None], self.normals)
        edges = rotate(orientation[:, None], self.edges)
        for i, j in zip(self.left[near], self.right[near]):
            # Exact separating-axis test for the two inscribed prisms.
            cross = np.cross(edges[i, :, None], edges[j, None, :]).reshape(-1, 3)
            norm = np.linalg.norm(cross, axis=1)
            valid = norm > 1e-9
            axes = np.vstack((normals[i], normals[j], cross[valid] / norm[valid, None]))
            a, b = verts[i] @ axes.T, verts[j] @ axes.T
            pos, neg = a.max(0) - b.min(0), b.max(0) - a.min(0)
            overlap = np.minimum(pos, neg)
            k = overlap.argmin()
            depth = overlap[k]
            if depth <= 0:
                continue
            normal = axes[k] if pos[k] <= neg[k] else -axes[k]
            av, bv = verts[i] @ normal, verts[j] @ normal
            point = (
                verts[i][av >= av.max() - 1e-9].mean(0)
                + verts[j][bv <= bv.min() + 1e-9].mean(0)
            ) / 2
            # Equal/opposite forces cancel upstream of both bodies.
            torque[i:j] += np.cross(point - ends[i:j], self.stiffness * depth * normal)
            self.events += 1
            self.max_depth = max(self.max_depth, depth)
        return torque
