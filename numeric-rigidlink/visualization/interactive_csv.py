"""Browser CSV playback and snapshot controls for the live model."""

import csv
import io
import queue
import numpy as np
from spirob.data import ActuationRangeError, read_command_csv


class ActuationCSV:
    def __init__(self, view, actuator):
        self.view = view
        self.actuator = actuator or {}
        self.data = None
        self.pending = queue.SimpleQueue()
        count = len(view.sliders)
        gui = view.server.gui
        with gui.add_folder("CSV actuation"):
            self.upload = gui.add_upload_button(
                "Load actuation CSV", mime_type=".csv,text/csv"
            )
            self.clear = gui.add_button("Clear CSV")
            self.status = gui.add_markdown("Slider control active.")
            with gui.add_folder("Activation plot", expand_by_default=False):
                series = ({"label": "Time"},) + tuple(
                    {
                        "label": f"Tendon {i + 1}",
                        "stroke": f"rgb({c[0]},{c[1]},{c[2]})",
                        "width": 2,
                    }
                    for i, c in enumerate(view.tendon_colors)
                )
                self.plot = gui.add_uplot(
                    tuple(np.array([0.0]) for _ in range(count + 1)),
                    series,
                    title=f"CSV command ({view.command_unit}) vs time (s)",
                    scales={"x": {"time": False}},
                    height=200,
                )
            with gui.add_folder("Activation table", expand_by_default=False):
                self.table = gui.add_markdown("No CSV loaded.")

        @self.upload.on_upload
        def _load(event):
            self.pending.put(("load", event.target.value))

        @self.clear.on_click
        def _clear(_event):
            self.pending.put(("clear", None))

    def process(self):
        while not self.pending.empty():
            action, uploaded = self.pending.get_nowait()
            if action == "clear":
                self.data = None
                self.view.video_download.reset()
                for slider in self.view.sliders:
                    slider.disabled = False
                self.view.zero_button.disabled = False
                self.view.robot.ramp_target.fill(np.nan)
                self.status.content = "Slider control active."
                self.table.content = "No CSV loaded."
                self.plot.data = tuple(
                    np.array([0.0]) for _ in range(len(self.view.sliders) + 1)
                )
                continue
            if self.data is not None:
                self.status.content = (
                    "**CSV not loaded:** Click Clear CSV before loading another file."
                )
                continue
            try:
                data = read_command_csv(
                    uploaded.content, len(self.view.sliders), self.actuator
                )
            except ActuationRangeError:
                self.status.content = "**CSV not loaded.**"
                continue
            except ValueError as exc:
                self.status.content = f"**CSV not loaded:** {exc}"
                continue
            self.data = data
            self.view.reset()
            for slider in self.view.sliders:
                slider.disabled = True
            self.view.zero_button.disabled = True
            self.plot.data = tuple(data[:, i].copy() for i in range(data.shape[1]))
            header = ["time_s"] + [
                f"tendon_{i + 1}" for i in range(len(self.view.sliders))
            ]
            lines = [
                "| " + " | ".join(header) + " |",
                "| " + " | ".join(["---"] * len(header)) + " |",
            ]
            lines += [
                "| " + " | ".join(f"{value:g}" for value in row) + " |" for row in data
            ]
            self.table.content = "\n".join(lines)
            self.status.content = (
                f"Loaded {len(data)} rows; playing from simulation time 0."
            )

    def values_at(self, time):
        return np.array(
            [
                np.interp(time, self.data[:, 0], self.data[:, i])
                for i in range(1, self.data.shape[1])
            ]
        )


class LinkPoseDownload:
    def __init__(self, view):
        self.robot = view.robot
        self.pending = queue.SimpleQueue()
        self.button = view.server.gui.add_button(
            "Download link poses (CSV)",
            order=1_000_000,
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
            writer.writerow(
                (
                    "time_s",
                    "link",
                    "position_x_m",
                    "position_y_m",
                    "position_z_m",
                    "quaternion_x",
                    "quaternion_y",
                    "quaternion_z",
                    "quaternion_w",
                )
            )
            for index, pose in enumerate(poses):
                writer.writerow(
                    (self.robot.sim_time, f"segment_{index:02d}", *map(float, pose))
                )
            client.send_file_download(
                "spirob_link_poses.csv",
                output.getvalue().encode("utf-8"),
                save_immediately=True,
            )
