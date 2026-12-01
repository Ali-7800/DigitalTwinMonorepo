"""Lightweight LAN launcher for the Pi's debug tools."""
import configparser
import fcntl
import http.client
import json
import math
import secrets
import signal
import socket
import time
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HARDWARE_LOCK = Path.home() / ".spirob-experiment-hardware.lock"
TOOLS = {"xbox": "xbox_controller_6motors.py",
         "force": "PID_tune_motor.py"}


def command(tool, values):
    if tool in ("pid", "jog"):
        return [sys.executable, "-u", str(HERE / "live.py"), tool]
    if tool not in TOOLS:
        raise ValueError("Unknown tool")
    args = [sys.executable, "-u", str(ROOT / "debug" / TOOLS[tool])]
    if tool == "force":
        motor = int(values["motor"])
        target = float(values["target"])
        limit = float(values["limit"])
        steps = int(values["steps"])
        settings = json.loads((ROOT / "pins.json").read_text())
        if motor not in range(6) or not math.isfinite(target) or not (
            0 <= target < limit <= settings["max_force_kgf"] and limit > 0.1
            and 0 < steps <= settings["max_tightening_steps"]
        ):
            raise ValueError("Check the motor, target and verified limits in pins.json.")
        args += ["--motor", str(motor), "--target-kg", str(target),
                 "--max-tension-kg", str(limit), "--max-tightening-steps", str(steps)]
    return args


class Board:
    def __init__(self):
        config = configparser.ConfigParser()
        config.read(ROOT / "experiment-runner/experiment_runner/config.ini")
        self.motors = list(map(int, config["actuation"]["motors"].split(",")))
        if sorted(self.motors) != list(range(6)):
            raise ValueError("Invalid tendon-to-motor mapping")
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
                args = command(tool, values)
                with HARDWARE_LOCK.open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise RuntimeError("Motors in use. Wait for the current run to finish.")
                    # The child owns the lock through motor cleanup, even if the board exits.
                    if self.channel:
                        self.channel.close()
                        self.channel = None
                    if tool in ("pid", "jog"):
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
                if self.tool == "pid":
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


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def reply(self, status, body, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/controls.js":
            self.reply(200, (HERE / "controls.js").read_bytes(), "text/javascript")
        elif self.path == "/status":
            state = self.server.board.action("status", {})
            state["runner"] = runner_state()
            self.reply(200, json.dumps(state).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ("/start", "/stop", "/control"):
            return self.send_error(404)
        if self.headers.get("X-Debug-Board") != "1":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 1024:
                raise ValueError("Invalid request length")
            values = json.loads(self.rfile.read(size))
            if not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
                raise ValueError("Expected text fields")
            state = self.server.board.action(self.path[1:], values)
        except (ValueError, KeyError, TypeError) as error:
            self.reply(400, json.dumps({"error": str(error)}).encode())
        except (OSError, RuntimeError) as error:
            self.reply(409, json.dumps({"error": str(error)}).encode())
        else:
            self.reply(200, json.dumps(state).encode())

    def log_request(self, code="-", size="-"):
        if self.path != "/status" or code != 200:
            super().log_request(code, size)


if __name__ == "__main__":
    with ThreadingHTTPServer(("", 8010), Handler) as server:
        server.board = Board()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.board.action("stop", {})
            if server.board.process:
                server.board.process.wait()
