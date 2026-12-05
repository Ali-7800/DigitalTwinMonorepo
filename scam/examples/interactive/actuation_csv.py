"""CSV input and browser controls shared by the interactive SpiRob examples."""
from __future__ import annotations

import csv
import io
import queue

import numpy as np


class ActuationRangeError(ValueError):
    """A tendon command falls outside its slider range."""


def parse_actuation(content, count, maximum):
    """Read time_s and tendon_1..tendon_N, in slider units."""
    if len(content) > 1_000_000:
        raise ValueError("CSV must be at most 1 MB")
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8-sig")))
        header = next(reader)
        expected = ["time_s"] + [f"tendon_{i + 1}" for i in range(count)]
        if [name.strip().lower() for name in header] != expected:
            raise ValueError("Expected header: " + ",".join(expected))
        rows = []
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != count + 1:
                raise ValueError(f"Each row needs {count + 1} columns")
            rows.append([float(cell) for cell in row])
            if len(rows) > 2000:
                raise ValueError("CSV may contain at most 2000 data rows")
    except (UnicodeDecodeError, StopIteration, csv.Error) as exc:
        raise ValueError("CSV must be UTF-8 with a header and numeric rows") from exc
    except ValueError as exc:
        if str(exc).startswith("could not convert"):
            raise ValueError("All CSV values must be numeric") from exc
        raise
    data = np.asarray(rows, dtype=float)
    if len(rows) < 2:
        raise ValueError("Provide at least two data rows")
    if not np.isfinite(data).all():
        raise ValueError("All CSV values must be finite")
    if data[0, 0] != 0 or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError("time_s must start at 0 and increase strictly")
    if np.any(data[:, 1:] < 0) or np.any(data[:, 1:] > maximum):
        raise ActuationRangeError(f"Tendon values must be between 0 and {maximum:g}")
    return data


class ActuationCSV:
    def __init__(self, robot, unit):
        self.robot = robot
        self.data = None
        self.pending = queue.SimpleQueue()
        count = len(robot.sliders)
        gui = robot.viewer.server.gui
        with gui.add_folder("CSV actuation"):
            self.upload = gui.add_upload_button("Load actuation CSV", mime_type=".csv,text/csv")
            self.clear = gui.add_button("Clear CSV")
            self.status = gui.add_markdown("Slider control active.")
            with gui.add_folder("Activation plot", expand_by_default=False):
                series = ({"label": "Time"},) + tuple(
                    {"label": f"Tendon {i + 1}",
                     "stroke": f"rgb({c[0]},{c[1]},{c[2]})", "width": 2}
                    for i, c in enumerate(robot.tendon_colors)
                )
                self.plot = gui.add_uplot(
                    tuple(np.array([0.0]) for _ in range(count + 1)), series,
                    title=f"CSV activation ({unit}) vs time (s)",
                    scales={"x": {"time": False}}, height=200,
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
                for slider in self.robot.sliders:
                    slider.disabled = False
                self.robot.zero_button.disabled = False
                self.robot.ramp_target.fill(np.nan)
                self.status.content = "Slider control active."
                self.table.content = "No CSV loaded."
                self.plot.data = tuple(np.array([0.0]) for _ in range(len(self.robot.sliders) + 1))
                continue
            if self.data is not None:
                self.status.content = "**CSV not loaded:** Click Clear CSV before loading another file."
                continue
            try:
                data = parse_actuation(uploaded.content, len(self.robot.sliders),
                                       self.robot.sliders[0].max)
            except ActuationRangeError:
                self.status.content = "**CSV not loaded.**"
                continue
            except ValueError as exc:
                self.status.content = f"**CSV not loaded:** {exc}"
                continue
            self.robot.reset()
            self.data = data
            for slider in self.robot.sliders:
                slider.disabled = True
            self.robot.zero_button.disabled = True
            self.plot.data = tuple(data[:, i].copy() for i in range(data.shape[1]))
            header = ["time_s"] + [f"tendon_{i + 1}" for i in range(len(self.robot.sliders))]
            lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
            lines += ["| " + " | ".join(f"{value:g}" for value in row) + " |" for row in data]
            self.table.content = "\n".join(lines)
            self.status.content = f"Loaded {len(data)} rows; playing from simulation time 0."

    def values_at(self, time):
        return np.array([np.interp(time, self.data[:, 0], self.data[:, i])
                         for i in range(1, self.data.shape[1])])
