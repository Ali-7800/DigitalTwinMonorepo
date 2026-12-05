"""Render saved Spirob rod states as separated Open3D links and an MP4.

Requires the project's visualize extras and a working Open3D graphics context.
Older recordings contain only the final radii, which are used for every frame.
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import open3d as o3d


def rod_mesh(positions, radii, sides=24):
    """Draw one beveled cylindrical link per simulated rod element."""
    points = np.asarray(positions, dtype=float).T
    radii = np.asarray(radii, dtype=float)
    if points.shape != (len(radii) + 1, 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite (3, n+1) positions and n radii")
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("Radii must be finite and positive")
    tangent = np.diff(points, axis=0)
    lengths = np.linalg.norm(tangent, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("Cannot render coincident rod nodes")
    tangent /= lengths[:, None]
    reference = np.eye(3)[np.argmin(np.abs(tangent), axis=1)]
    normal = np.cross(tangent, reference)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    binormal = np.cross(tangent, normal)
    node_radii = np.r_[radii[0], (radii[:-1] + radii[1:]) / 2, radii[-1]]
    angles = 2 * np.pi * np.arange(sides) / sides
    vertices = []
    triangles = []
    for i in range(len(radii)):
        # Shorten each link to leave the bending region visibly open.
        center = (points[i] + points[i + 1]) / 2
        direction = tangent[i]
        radial = (np.cos(angles)[:, None] * normal[i]
                  + np.sin(angles)[:, None] * binormal[i])
        base = len(vertices)
        for offset, scale in ((-0.25, 0.65), (-0.15, 1.0),
                              (0.15, 1.0), (0.25, 0.65)):
            local_radius = np.interp(offset + 0.5, (0, 1), node_radii[i:i + 2])
            vertices.extend(center + offset * lengths[i] * direction + scale * local_radius * radial)
        for ring in range(3):
            for j in range(sides):
                a = base + ring * sides + j
                b = base + ring * sides + (j + 1) % sides
                triangles.extend(((a, b, a + sides), (b, b + sides, a + sides)))
        vertices.extend((center - 0.25 * lengths[i] * direction,
                         center + 0.25 * lengths[i] * direction))
        for j in range(sides):
            k = (j + 1) % sides
            triangles.extend(((base + 4 * sides, base + k, base + j),
                              (base + 4 * sides + 1, base + 3 * sides + j,
                               base + 3 * sides + k)))
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(triangles)
    )
    mesh.paint_uniform_color((0.08, 0.48, 0.72))
    mesh.compute_vertex_normals()
    return mesh


def render(data_path, video_path):
    with np.load(data_path) as data:
        positions, radii, times = data["position"], data["radius"], data["time"]
    if radii.ndim == 1:
        print("Recording has only final radii; using them for every frame.")
        radii = np.broadcast_to(radii, (len(times), len(radii)))
    if len(positions) != len(times) or radii.shape != (len(times), positions.shape[2] - 1):
        raise ValueError("Inconsistent positions, radii, and time arrays")
    fps = 1 / np.median(np.diff(times))
    vis = o3d.visualization.Visualizer()
    if not vis.create_window(window_name="Spirob", width=960, height=720, visible=False):
        raise RuntimeError("Open3D could not create a graphics window")
    try:
        mesh = rod_mesh(positions[0], radii[0])
        vis.add_geometry(mesh)
        options = vis.get_render_option()
        options.background_color = np.array((0.94, 0.96, 0.98))
        options.mesh_show_back_face = True
        view = vis.get_view_control()
        view.set_lookat((0, -0.15, 0.05))
        view.set_front((0.75, 0.15, 1.0))
        view.set_up((0, 1, 0))
        view.set_zoom(0.7)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(video_path, fps=fps, codec="libx264", quality=8) as writer:
            for position, radius in zip(positions, radii):
                frame_mesh = rod_mesh(position, radius)
                mesh.vertices = frame_mesh.vertices
                mesh.vertex_normals = frame_mesh.vertex_normals
                vis.update_geometry(mesh)
                vis.poll_events()
                vis.update_renderer()
                image = np.asarray(vis.capture_screen_float_buffer(do_render=True))
                writer.append_data(np.uint8(np.clip(image * 255, 0, 255)))
    finally:
        vis.destroy_window()
    print(f"Saved {len(times)} frames to {video_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("examples/env_load/output/curl_data.npz"))
    parser.add_argument("--output", type=Path, default=Path("examples/env_load/output/curl_links.mp4"))
    args = parser.parse_args()
    render(args.data, args.output)
