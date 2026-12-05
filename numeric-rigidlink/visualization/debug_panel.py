"""Connect the shared debug panel to the interactive viewer's frame loop."""
from concurrent.futures import Future, TimeoutError
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from queue import Empty, SimpleQueue
import secrets
import sys
from threading import Thread

import numpy as np

from simulation import TENDON_ORDER
from spirob.data import NEWTONS_PER_KGF

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "debug-board"))
from board_http import Handler
from continuous_control import ContinuousTargets, parse_continuous


class TwinPanel:
    def __init__(self, view):
        self.view = view
        self.requests = SimpleQueue()
        self.session = None
        self.limit = view.sliders[0].max / NEWTONS_PER_KGF

    def action(self, action, values):
        # The viewer thread owns both robot state and input-source transitions.
        reply = Future()
        self.requests.put((action, values, reply))
        try:
            return reply.result(timeout=5)
        except TimeoutError:
            reply.cancel()
            raise RuntimeError("Simulator is busy")

    def process(self):
        while True:
            try:
                action, values, reply = self.requests.get_nowait()
            except Empty:
                break
            if reply.set_running_or_notify_cancel():
                try:
                    reply.set_result(self.handle(action, values))
                except Exception as error:
                    reply.set_exception(error)
        if self.session:
            self.controls.apply(self.targets, self.limit, [])
            return np.take(self.targets, TENDON_ORDER) * NEWTONS_PER_KGF

    def set_active(self, active):
        view = self.view
        for slider in view.sliders:
            slider.value = 0.0
            slider.disabled = active
        for widget in (view.zero_button, view.reset_button, view.actuation.upload, view.actuation.clear):
            widget.disabled = active
        view.actuation.status.content = "Debug board control active." if active else "Slider control active."

    def handle(self, action, values):
        view = self.view
        supported = view.model_viewer is None and len(view.sliders) == 6
        available = supported and view.actuation.data is None
        if action == "start":
            if values["tool"] != "continuous" or not supported:
                raise ValueError("The twin panel requires six force-driven tendons and Continuous interaction.")
            if self.session or not available:
                raise RuntimeError("Another input source is active.")
            self.controls = ContinuousTargets()
            self.controls.locked = [True] * 6
            self.targets = [0.0] * 6
            self.set_active(True)
            self.session = secrets.token_hex(12)
        elif action == "stop" and self.session:
            self.set_active(False)
            self.session = None
        elif action == "control":
            if not self.session or values["session"] != self.session:
                raise RuntimeError("Control session ended.")
            self.controls.apply(self.targets, self.limit, [parse_continuous(values, self.limit)])
        telemetry = {}
        if self.session:
            loads = np.empty(6)
            loads[list(TENDON_ORDER)] = view.robot.applied_tensions / NEWTONS_PER_KGF
            telemetry = dict(targets=self.targets.copy(), loads=loads.tolist(),
                             locked=self.controls.locked, minimum=self.controls.minimum,
                             maximum=self.controls.maximum, decay=self.controls.decay)
        return dict(twin=True, tools=["continuous"] if available else [], motors=[0, 1, 4, 5, 3, 2],
                    session=self.session, running=bool(self.session), stopping=False,
                    tool="continuous" if self.session else None, telemetry=telemetry)


@contextmanager
def serve_panel(view, host, port):
    with ThreadingHTTPServer((host, port), Handler) as server:
        view.panel = server.board = TwinPanel(view)
        server.extra_status = dict
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        print(f"Digital twin debug board at http://{host}:{port}", flush=True)
        try:
            yield
        finally:
            server.shutdown()
            worker.join()
