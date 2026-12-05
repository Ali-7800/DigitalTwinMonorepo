"""HTTP contract and shared assets for the SpiRob debug panel."""
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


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
        elif self.path in ("/controls.js", "/continuous.js"):
            self.reply(200, (HERE / self.path[1:]).read_bytes(), "text/javascript")
        elif self.path == "/status":
            state = self.server.board.action("status", {})
            state.update(self.server.extra_status())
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
