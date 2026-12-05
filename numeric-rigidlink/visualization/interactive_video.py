"""Download a CSV replay rendered by the requesting Viser client."""

import queue
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class CSVVideoDownload:
    fps = 15

    def __init__(self, view):
        self.view = view
        self.pending = queue.SimpleQueue()
        self.frames = []
        self.button = view.server.gui.add_button(
            "Download CSV replay (MP4)", disabled=True, order=1_000_001,
        )
        self.status = view.server.gui.add_markdown("", order=1_000_002)

        @self.button.on_click
        def request(event):
            if event.client is None or self.button.disabled:
                return
            camera = event.client.camera
            scale = min(1, 960 / max(1, camera.image_width, camera.image_height))
            options = dict(
                width=max(2, int(camera.image_width * scale) // 2 * 2),
                height=max(2, int(camera.image_height * scale) // 2 * 2),
                position=camera.position.copy(), wxyz=camera.wxyz.copy(), fov=camera.fov,
            )
            self.pending.put((event.client, options, self.frames))

    def reset(self):
        self.frames = []
        self.button.disabled = True
        self.status.content = ""

    def record(self, t, body_poses, tensions):
        data = self.view.actuation.data
        if data is None or not self.button.disabled:
            return
        finished = t + 1e-9 >= data[-1, 0]
        if finished or t + 1e-9 >= len(self.frames) / self.fps:
            # Warp CPU numpy views can alias the live solver buffers.
            self.frames.append((t, body_poses.copy(), tensions.copy()))
        if finished:
            self.button.disabled = False
            self.status.content = "Replay ready. Set your camera view, then download."

    def process(self):
        if self.pending.empty():
            return
        client, camera, frames = self.pending.get_nowait()
        if frames is not self.frames or self.button.disabled:
            return
        self.status.content = "Rendering replay…"
        try:
            with TemporaryDirectory() as directory:
                path = Path(directory) / "spirob-replay.mp4"
                self.encode(path, client, camera, frames)
                client.send_file_download(path.name, path.read_bytes(), save_immediately=True)
            self.status.content = "Video ready. You can download another view."
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.status.content = f"Video export failed: {exc}"
        finally:
            self.view.render()

    def encode(self, path, client, camera, frames):
        view = self.view
        state = view.robot.model.state() if view.model_viewer is not None else None
        size = f"{camera['width']}x{camera['height']}"
        command = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", size, "-r", str(self.fps), "-i", "pipe:0", "-an", "-c:v",
                   "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for t, poses, tensions in frames:
                if state is not None:
                    state.body_q.assign(poses)
                view.draw_state(t, state, poses, tensions)
                image = client.get_render(**camera, transport_format="jpeg", timeout=15)
                encoder.stdin.write(np.ascontiguousarray(image).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the replay")
