"""Lightweight LAN launcher for the Pi's debug tools."""
import fcntl
import http.client
import json
import secrets
import signal
import socket
import time
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from board_http import Handler
from continuous_control import parse_continuous
from pathlib import Path

from posture import Posture

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HARDWARE_LOCK = Path.home() / ".spirob-experiment-hardware.lock"


def command(tool):
    if tool in ("pid", "jog", "continuous"):
        return [sys.executable, "-u", str(HERE / "live.py"), tool]
    if tool == "xbox":
        return [sys.executable, "-u", str(ROOT / "debug" / "xbox_controller_6motors.py")]
    raise ValueError("Unknown tool")


class Board:
    def __init__(self):
        self.motors = [0, 1, 4, 5, 3, 2]
        self.channel = None
        self.session = None
        self.telemetry = {}
        self.lock = threading.Lock()
        self.process = None
        self.tool = None
        self.stopping = False

    def action(self, action, values):
        with self.lock:
            active = self.process is not None and self.process.poll() is None
            if action == "stop":
                if active and not self.stopping:
                    self.process.send_signal(signal.SIGINT)
                    self.stopping = True
            elif action == "start":
                if active:
                    raise RuntimeError("Stop the current tool before starting another.")
                tool = values["tool"]
                args = command(tool)
                with HARDWARE_LOCK.open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise RuntimeError("Motors in use. Wait for the current run to finish.")
                    # The child owns the lock through motor cleanup, even if the board exits.
                    if self.channel:
                        self.channel.close()
                        self.channel = None
                    if tool in ("pid", "jog", "continuous"):
                        self.force_limit = float(json.loads((ROOT / "pins.json").read_text())["max_force_kgf"])
                        parent, child = socket.socketpair(type=socket.SOCK_DGRAM)
                        try:
                            with child:
                                args.append(str(child.fileno()))
                                self.process = subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL,
                                    pass_fds=(lock.fileno(), child.fileno()), start_new_session=True)
                        except BaseException:
                            parent.close()
                            raise
                        parent.setblocking(False)
                        self.channel = parent
                    else:
                        self.process = subprocess.Popen(args, cwd=ROOT, pass_fds=(lock.fileno(),),
                                                        stdin=subprocess.DEVNULL, start_new_session=True)
                self.session = secrets.token_hex(12)
                self.telemetry = {}
                self.tool = tool
                self.stopping = False
            elif action == "control":
                if not active or self.stopping or not self.channel or values["session"] != self.session:
                    raise RuntimeError("Control session ended.")
                motor = int(values["motor"])
                if motor not in range(6):
                    raise ValueError("Choose motor 0 through 5.")
                if "locked" in values:
                    if self.tool not in ("pid", "continuous") or values["locked"] not in ("true", "false"):
                        raise ValueError("Invalid PID lock setting.")
                    message = [motor, values["locked"] == "true"]
                elif self.tool == "continuous":
                    message = parse_continuous(values, self.force_limit)
                elif self.tool == "pid":
                    target = float(values["target"])
                    if not (0 <= target <= 5 and target < self.force_limit):
                        raise ValueError("Target must be 0–5 kgf and below the configured force limit.")
                    message = [motor, target]
                else:
                    direction = int(values["direction"])
                    if direction not in (-1, 0, 1):
                        raise ValueError("Invalid jog direction.")
                    message = [motor, direction, time.monotonic()]
                self.channel.send(json.dumps(message).encode())
            elif action != "status":
                raise ValueError("Unknown action")
            code = self.process.poll() if self.process else None
            if self.channel and code is not None:
                self.channel.close()
                self.channel = None
            if self.channel and code is None:
                while True:
                    try:
                        self.telemetry = json.loads(self.channel.recv(2048))
                    except BlockingIOError:
                        break
            fresh = code is None and time.monotonic() - self.telemetry.get("stamp", -10) < 1
            return {"motors": self.motors, "session": self.session, "telemetry": self.telemetry if fresh else {}, "tool": self.tool, "running": self.process is not None and code is None,
                    "stopping": self.stopping and code is None, "exit": code}


def runner_state():
    conn = http.client.HTTPConnection("127.0.0.1", 8000, timeout=0.5)
    try:
        conn.request("GET", "/status")
        response = conn.getresponse()
        if response.status == 200:
            state = json.loads(response.read(256))["state"]
            if state in ("ready", "running", "paused"):
                return state
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        pass
    finally:
        conn.close()
    return "unavailable"


if __name__ == "__main__":
    with ThreadingHTTPServer(("", 8010), Handler) as server:
        server.board = Board()
        server.posture = Posture()
        server.extra_status = lambda: {"runner": runner_state(), "posture": server.posture.snapshot()}
        stop_posture = threading.Event()
        threading.Thread(target=server.posture.listen, args=(stop_posture,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.board.action("stop", {})
            if server.board.process:
                server.board.process.wait()
        finally:
            stop_posture.set()
