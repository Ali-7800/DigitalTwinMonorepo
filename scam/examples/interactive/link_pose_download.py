"""Download a snapshot of simulated link poses from the requesting browser."""
from __future__ import annotations

import csv
import io
import queue


class LinkPoseDownload:
    def __init__(self, robot):
        self.robot = robot
        self.pending = queue.SimpleQueue()
        self.button = robot.viewer.server.gui.add_button(
            "Download link poses (CSV)", order=1_000_000,
        )

        @self.button.on_click
        def _download(event):
            if event.client is not None:
                self.pending.put(event.client)

    def process(self):
        while not self.pending.empty():
            client = self.pending.get_nowait()
            # Read on the simulation thread, keeping the timestamp and poses
            # from the same frame and avoiding races with state swapping.
            poses = self.robot.state_0.body_q.numpy()[self.robot.body_indices]
            output = io.StringIO(newline="")
            writer = csv.writer(output)
            writer.writerow(("time_s", "link", "position_x_m", "position_y_m", "position_z_m",
                             "quaternion_x", "quaternion_y", "quaternion_z", "quaternion_w"))
            for index, pose in enumerate(poses):
                writer.writerow((self.robot.sim_time, f"segment_{index:02d}", *map(float, pose)))
            client.send_file_download("spirob_link_poses.csv", output.getvalue().encode("utf-8"),
                                      save_immediately=True)
