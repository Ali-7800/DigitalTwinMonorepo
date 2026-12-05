"""Procedural link visuals adapted from GazzolaLab/ElasticaSCAM examples/interactive."""

import newton
import numpy as np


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


def play(robot, port):
    """Animate the same XPBD model used by the batch recorder."""
    import time
    import threading
    viewer = newton.viewer.ViewerViser(host="127.0.0.1", port=port)
    reset = threading.Event()
    try:
        viewer.set_model(robot.model)
        camera = viewer.server.initial_camera
        camera.position = (0.38, -0.42, 0.09)
        camera.look_at = (0.0, 0.0, -robot.length / 2)
        camera.up_direction = (0.0, 0.0, 1.0)
        sliders = [
            viewer.server.gui.add_slider(f"Tendon {i + 1} pull (mm)", min=0.0,
                                         max=robot.max_pull * 1000, step=0.1, initial_value=0.0)
            for i in range(robot.n_t)
        ]
        viewer.server.gui.add_button("Reset robot").on_click(lambda _: reset.set())
        while viewer.is_running():
            start = time.monotonic()
            if reset.is_set():
                reset.clear()
                robot.reset()
                for slider in sliders:
                    slider.value = 0.0
            if viewer.should_step():
                pull_mm = np.array([slider.value for slider in sliders])
                robot.advance_frame(pull_mm * robot.command_scale / (1000 * robot.max_pull))
            viewer.begin_frame(robot.sim_time)
            viewer.log_state(robot.state_0)
            viewer.end_frame()
            time.sleep(max(0.0, robot.frame_dt - (time.monotonic() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()
