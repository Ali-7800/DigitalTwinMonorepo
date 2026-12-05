"""Procedural visuals from axial sections of the printed CAD links."""

from functools import lru_cache
from pathlib import Path

import newton
import numpy as np


@lru_cache(maxsize=1)
def _profiles():
    return np.loadtxt(Path(__file__).with_name("link_profiles.csv"), delimiter=",", skiprows=1)


def tapered_link_mesh(radius, half_length, *, link_number, sides=64):
    """Revolve the printed link's outer wall and central bore about local Z."""
    profiles = _profiles()
    section = profiles[profiles[:, 0] == link_number]
    if not len(section):
        raise ValueError(f"No printed profile for link {link_number}")
    z = section[:, 1] * half_length
    heights = np.concatenate((z, z[::-1]))
    radii = radius * np.concatenate((section[:, 2], section[::-1, 3]))
    angles = np.arange(sides) * (2 * np.pi / sides)
    x = radii[:, None] * np.cos(angles)
    y = radii[:, None] * np.sin(angles)
    vertices = np.stack((x, y, np.broadcast_to(heights[:, None], x.shape)), axis=-1)
    # The return path down the bore and the wrap to the first ring close both ends.
    a = np.arange(x.size).reshape(x.shape)
    b = np.roll(a, -1, axis=1)
    c = np.roll(a, -1, axis=0)
    d = np.roll(c, -1, axis=1)
    triangles = np.stack((a, b, d, a, d, c), axis=-1)
    return newton.Mesh(vertices.reshape(-1, 3).astype(np.float32),
                       triangles.ravel().astype(np.int32), compute_inertia=False)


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
