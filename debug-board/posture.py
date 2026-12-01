"""Latest arm poses for the board's read-only sidebar."""

import logging
import threading
import time


class Posture:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = {}
        self.unavailable = False

    def receive(self, now, _stamp, _frame, name, values):
        if name.startswith("arm_"):
            with self.lock:
                self.latest[name] = (now, values)

    def snapshot(self):
        cutoff = time.monotonic() - 2
        with self.lock:
            self.latest = {name: sample for name, sample in self.latest.items() if sample[0] >= cutoff}
            return {"unavailable": self.unavailable,
                    "poses": {name: values for name, (_, values) in sorted(self.latest.items())}}

    def listen(self, stop):
        try:
            from experiment_runner.mocap import receive_poses
            receive_poses(self.receive, stop, threading.Event(), node_name="spirob_debug_board_posture")
        except Exception:
            logging.exception("Debug board pose subscription unavailable")
            with self.lock:
                self.unavailable = True
