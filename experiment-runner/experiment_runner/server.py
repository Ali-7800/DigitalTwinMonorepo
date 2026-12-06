"""Serve uploaded force tables and synchronously return pose-aligned measurements."""
import argparse
import configparser
import csv
import fcntl
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from heapq import merge
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .hardware import Calibration, Hardware
from .runner import CLOUD_DATA_FIELD, CLOUD_OFFSET_FIELD, POSE_SAMPLE_FIELD, Experiments, POSE_FIELDS
from .table import CSV_SIZE_ERROR, MAX_CSV, TENDONS, parse_table


def export(folder, mapping):
    result = folder / "result.csv"
    cloud_path = folder / "point_clouds.csv"
    cloud_input = cloud_path.open(newline="") if cloud_path.is_file() else nullcontext()
    with cloud_input as clouds, (folder / "poses.csv").open() as poses, \
            (folder / "controls.csv").open() as controls, result.open("w", newline="") as out:
        writer = csv.writer(out)
        rows = csv.DictReader(poses)
        fields = ("target_kgf", "load_kgf", "sample_s")
        cloud_columns = []
        sync_columns = (POSE_SAMPLE_FIELD, CLOUD_OFFSET_FIELD) if POSE_SAMPLE_FIELD in rows.fieldnames else ()
        if clouds is not None:
            max_points = max((len(json.loads(row[CLOUD_DATA_FIELD])) for row in csv.DictReader(clouds)), default=0)
            clouds.seek(0)
            cloud_columns = ["point_cloud_count",
                             *(f"point_{index}_{axis}_m" for index in range(1, max_points + 1) for axis in "xyz")]
        writer.writerow([*POSE_FIELDS, *(f"{t}_{f}" for t in TENDONS for f in fields),
                         *(f"{t}_position_steps" for t in TENDONS), *cloud_columns, *sync_columns])
        samples = csv.DictReader(controls)
        sample = next(samples, None)
        latest = {}
        if clouds is not None:
            rows = merge(rows, csv.DictReader(clouds), key=lambda row: float(row["elapsed_s"]))
        for row in rows:
            while sample and float(sample["elapsed_s"]) <= float(row["elapsed_s"]):
                latest[sample["tendon"]] = sample
                sample = next(samples, None)
            channels = [latest.get(TENDONS[motor], {}) for motor in mapping]
            cloud_values = []
            if CLOUD_DATA_FIELD in row:
                points = json.loads(row[CLOUD_DATA_FIELD])
                cloud_values = [len(points), *(coordinate for point in points for coordinate in point)]
            cloud_values.extend([""] * (len(cloud_columns) - len(cloud_values)))
            writer.writerow([*(row.get(k, "") for k in POSE_FIELDS),
                             *(channel.get(k, "") for channel in channels for k in ("setpoint", "load_kgf", "elapsed_s")),
                             *(channel.get("position_steps", "") for channel in channels),
                             *cloud_values, *(row.get(k, "") for k in sync_columns)])
    return result


HARDWARE_LOCK = Path.home() / ".spirob-experiment-hardware.lock"
NATNET_CLOUD_TOPIC = "/spirob_natnet/pointCloud"
FINISHED_RUNS = ("complete", "failed", "cancelled", "interrupted")


def prune_runs(runner, keep_runs, newest_id=None):
    candidates = []
    for manifest in runner.root.glob("*/run.json"):
        folder = manifest.parent
        if folder.is_symlink() or manifest.is_symlink():
            continue
        try:
            run = json.loads(manifest.read_text())
        except (OSError, ValueError):
            continue
        if (isinstance(run, dict) and run.get("id") == folder.name and run.get("label") == "LAN upload"
                and isinstance(run.get("created"), str) and run.get("status") in FINISHED_RUNS):
            candidates.append((folder.name == newest_id, run["created"], folder))
    for _, _, folder in sorted(candidates, reverse=True)[keep_runs:]:
        try:
            shutil.rmtree(folder)
        except OSError:
            logging.exception("Could not prune experiment run %s", folder.name)
        else:
            with runner.lock:
                runner.runs.pop(folder.name, None)
            logging.info("Pruned experiment run %s", folder.name)


@contextmanager
def natnet_capture(command, ready):
    ready.clear()
    try:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    except OSError as error:
        raise RuntimeError(f"Could not start NatNet: {error}") from error
    try:
        if not ready.wait(8) or process.poll() is not None:
            raise RuntimeError("NatNet did not provide a nonempty point cloud.")
        yield
    finally:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def handler(runner, mapping, natnet_command=None, *, keep_runs=0):
    busy = threading.Lock()
    order = tuple(mapping.index(i) for i in range(6))

    class Upload(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/observation":
                with runner.lock:
                    data = dict(server_time_s=time.monotonic(),
                                poses=runner.live_poses.copy(), controls=runner.live_controls,
                                motor_mapping=list(mapping))
                    body = json.dumps(data, allow_nan=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path != "/status":
                return self.send_error(404)
            with HARDWARE_LOCK.open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    state = "ready"
                except BlockingIOError:
                    state = "running" if busy.locked() else "paused"
            body = json.dumps({"state": state}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_request(self, code="-", size="-"):
            if self.path != "/status" or code != 200:
                super().log_request(code, size)

        def do_POST(self):
            try:
                url = urlsplit(self.path)
                params = parse_qs(url.query, keep_blank_values=True)
                if (url.path != "/run" or url.fragment or params.keys() - {"unit", "all-points-clouds"}
                        or params.get("unit", ["N"]) not in (["N"], ["kgf"])
                        or params.get("all-points-clouds", [""]) not in ([""], ["1"])):
                    raise ValueError("Use POST /run with optional unit=N or unit=kgf and all-points-clouds=1")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_CSV:
                    raise ValueError(CSV_SIZE_ERROR)
                self.connection.settimeout(15)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("Incomplete upload")
                table = parse_table(raw, "force", "kgf", optional_tendons=True)
                table = replace(table, values=tuple(tuple(row[i] for i in order) for row in table.values))
                if not busy.acquire(False):
                    self.send_error(409, "Experiment already running")
                    return
                try:
                    with HARDWARE_LOCK.open("a") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            self.send_error(409, "Experiment runner paused: motors in use")
                            return
                        clouds = "all-points-clouds" in params
                        receiver = natnet_capture(natnet_command, runner.cloud_ready) if clouds and natnet_command else nullcontext()
                        with receiver:
                            run, = runner.submit(table, raw, "LAN upload", 1, body_prefix="arm_",
                                                 all_points_clouds=clouds)
                            runner.worker.join()
                        run = runner.get(run["id"])
                        if keep_runs:
                            prune_runs(runner, keep_runs, run["id"])
                        if run["status"] != "complete":
                            self.log_error("Experiment %s %s: %r", run["id"], run["status"], run.get("error"))
                            self.send_error(503, run["status"], run.get("error"))
                            return
                        stream = export(runner.root / run["id"], mapping).open("rb")
                finally:
                    busy.release()
            except ValueError as error:
                self.send_error(400, str(error))
                return
            except RuntimeError as error:
                self.send_error(503, explain=str(error))
                return
            with stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/csv")
                self.send_header("Content-Disposition", 'attachment; filename="result.csv"')
                self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                self.end_headers()
                shutil.copyfileobj(stream, self.wfile)
    return Upload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.ini"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--runs", type=Path, default=Path("server-runs"))
    parser.add_argument("--keep-runs", type=int, metavar="N", default=10,
                        help="Keep the newest N finished HTTP runs (default: %(default)s; 0 keeps all)")
    args = parser.parse_args()
    if args.keep_runs < 0:
        parser.error("--keep-runs must be nonnegative")
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    config = configparser.ConfigParser()
    with args.config.open() as stream:
        config.read_file(stream)
    mapping = tuple(map(int, config["actuation"]["motors"].split(",")))
    if sorted(mapping) != list(range(6)):
        parser.error("motors must list each motor 0 through 5 exactly once")
    from ament_index_python.packages import get_packages_with_prefixes
    from control_core import safety_limits
    pins = json.loads(Path(os.environ.get("SPIROB_PINS_CONFIG", "pins.json")).read_text())
    hardware = Hardware(Calibration.force_only(pins, safety_limits(pins)))
    runner = Experiments(args.runs, hardware)
    package = "motion_capture_tracking"
    prefix = get_packages_with_prefixes().get(package)
    natnet_command = None
    if prefix and (natnet_config := Path(prefix) / "share" / package / "config/natnet.yaml").is_file():
        binary = Path(prefix) / "lib" / package / "spirob_natnet_receiver"
        natnet_command = [str(binary), "--ros-args", "--params-file", str(natnet_config),
                          "-r", "__node:=spirob_natnet", "-r", "/poses:=/spirob_natnet/poses",
                          "-r", "/tf:=/spirob_natnet/tf", "-r", "/tf_static:=/spirob_natnet/tf_static",
                          "-r", f"/pointCloud:={NATNET_CLOUD_TOPIC}"]
    try:
        upload = handler(runner, mapping, natnet_command, keep_runs=args.keep_runs)
        with ThreadingHTTPServer((args.host, args.port), upload) as server:
            if args.keep_runs:
                with HARDWARE_LOCK.open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        logging.info("Startup run cleanup deferred until the next trial.")
                    else:
                        prune_runs(runner, args.keep_runs)
            logging.info("Experiment runner listening on %s:%s. Waiting for ROS poses.", *server.server_address)
            runner.start_mocap(subscribe_clouds=True, cloud_topic=NATNET_CLOUD_TOPIC if natnet_command else "/pointCloud")
            server.serve_forever()
    finally:
        runner.close()
