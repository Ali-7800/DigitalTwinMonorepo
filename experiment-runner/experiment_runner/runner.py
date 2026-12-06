"""Persist each trial on the Pi and decouple recording from live preview."""
import csv
import json
import logging
import math
import re
import threading
import time
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from queue import Empty, Full, Queue
from uuid import uuid4

from .table import TENDONS

POSE_FIELDS = ("elapsed_s", "ros_stamp_ns", "frame", "body", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
POSE_SAMPLE_FIELD = "pose_sample_id"
CLOUD_OFFSET_FIELD = "cloud_minus_pose_s"
CLOUD_DATA_FIELD = "point_cloud_xyz_m"
CLOUD_FIELDS = (*POSE_FIELDS[:3], CLOUD_DATA_FIELD, POSE_SAMPLE_FIELD, CLOUD_OFFSET_FIELD)
CLOUD_MATCH_WINDOW_S = 0.025
CONTROL_FIELDS = ("elapsed_s", "tendon", "setpoint", "unit", "load_kgf", "position_steps", "output_steps_s")
VIDEO_FILE = "webcam.mp4"
logger = logging.getLogger(__name__)
ACTIVE = {"queued", "running", "stopping"}


class BusyError(Exception):
    pass


def write_json(path, obj):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, allow_nan=False) + "\n")
    pending.replace(path)


class Simulated:
    interval = 0.025

    def open(self, _table, _cancel):
        self.position = 0

    def update(self, _table, values, _now, dt, _end):
        target = sum(max(-100, min(100, value)) for value in values if value is not None)
        self.position += (target - self.position) * min(1, dt * 8)
        return [(value * 0.1 if value is not None else "", "", "") for value in values]

    def finish(self):
        pass

    def close(self):
        pass


class Experiments:
    def __init__(self, root, hardware=None, *, repeat_pause=0.5, webcam=None, record_poses=True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hardware = hardware or Simulated()
        self.simulated = hardware is None
        self.repeat_pause = repeat_pause
        self.webcam = webcam
        self.record_poses = record_poses
        self.lock = threading.RLock()
        self.runs = {}
        self.cancel = threading.Event()
        self.mocap_stop = threading.Event()
        self.mocap_ready = threading.Event()
        self.cloud_ready = threading.Event()
        self.poses = None
        self.point_clouds = None
        self.latest_cloud = None
        self.pose_frame = (None, 0)
        self.pose_prefix = None
        self.last_pose = 0
        self.last_body_pose = {}
        self.live_poses = {}
        self.live_controls = None
        self.mocap_error = None
        self.worker = None
        self.mocap_thread = None
        self.preview = deque(maxlen=1200)
        self.sequence = 0
        for path in self.root.glob("*/run.json"):
            run = json.loads(path.read_text())
            if run["status"] in ACTIVE:
                run.update(status="interrupted", error="Service restarted before the trial finished.",
                           has_video=(path.parent / VIDEO_FILE).is_file())
                write_json(path, run)
            self.runs[run["id"]] = run

    def start_mocap(self, *, subscribe_clouds=False, cloud_topic="/pointCloud"):
        if self.simulated or not self.record_poses:
            return
        from .mocap import receive_poses

        def listen():
            try:
                receive_poses(self.on_pose, self.mocap_stop, self.mocap_ready,
                              emit_cloud=self.on_point_cloud if subscribe_clouds else None, cloud_topic=cloud_topic)
            except Exception as error:
                self.mocap_error = str(error)
                self.mocap_ready.set()

        self.mocap_thread = threading.Thread(target=listen, name="mocap", daemon=True)
        self.mocap_thread.start()

    def on_point_cloud(self, msg):
        if not msg.width or not msg.height:
            return
        now = time.monotonic()
        if not self.cloud_ready.is_set():
            self.cloud_ready.set()
        if self.point_clouds is None:
            return
        with self.lock:
            if self.point_clouds is not None:
                self.latest_cloud = (now, msg)

    def on_pose(self, now, stamp, frame, name, values):
        with self.lock:
            self.last_pose = now
            self.last_body_pose[name] = now
            if name in ("arm_base", "arm_tip"):
                self.live_poses[name] = dict(received_s=now, stamp_ns=stamp, frame=frame, pose=list(values))
            if self.poses is not None and (self.pose_prefix is None or name.startswith(self.pose_prefix)):
                row = (now, str(stamp), frame, name, *values)
                if self.point_clouds is not None:
                    frame_time, sample_id = self.pose_frame
                    # The ROS callback passes the same receive time for each body in a message.
                    if now != frame_time:
                        sample_id += 1
                        self.pose_frame = (now, sample_id)
                        if self.latest_cloud is not None:
                            cloud_time, msg = self.latest_cloud
                            if 0 <= now - cloud_time <= CLOUD_MATCH_WINDOW_S:
                                self.point_clouds.append((now, cloud_time, sample_id, msg))
                                self.latest_cloud = None
                    row = (*row, sample_id)
                try:
                    self.poses.put_nowait(row)
                except Full:
                    self.pose_overrun = True

    def list(self):
        with self.lock:
            return [run.copy() for run in reversed(self.runs.values())]

    def get(self, run_id):
        with self.lock:
            return self.runs[run_id].copy()

    def mark(self, run, status, error=None):
        with self.lock:
            has_video = (self.root / run["id"] / VIDEO_FILE).is_file()
            updated = dict(run, status=status, error=error, has_video=has_video)
            write_json(self.root / run["id"] / "run.json", updated)
            run.update(updated)

    def submit(self, table, raw, label, repeats, required_bodies=(), *, body_prefix=None, name=None, run_id=None,
               all_points_clouds=False):
        if run_id is not None and (repeats != 1 or name or not re.fullmatch(r"[0-9]{8}_[0-9]{6}_[0-9]{6}", run_id)):
            raise ValueError("An explicit run ID must be a timestamp for a single unnamed trial.")
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise BusyError("A batch is already active.")
            if not self.simulated:
                self.hardware.validate(table)
            self.cancel.clear()
            batch = uuid4().hex
            sequence = sha256(json.dumps(table.response(), sort_keys=True).encode()).hexdigest()
            runs = []
            for trial in range(1, repeats + 1):
                trial_id = run_id or uuid4().hex
                if name:
                    trial_id += f"_{name}"
                folder = self.root / trial_id
                folder.mkdir()
                (folder / "actuation.csv").write_bytes(raw)
                run = dict(id=trial_id, batch=batch, sequence=sequence, trial=trial, label=label, table=table.response(),
                           simulated=self.simulated, created=datetime.now(timezone.utc).isoformat())
                if all_points_clouds:
                    run["all_points_clouds"] = True
                self.mark(run, "queued")
                self.runs[trial_id] = run
                runs.append(run)
            self.worker = threading.Thread(target=self.play, args=(table, runs, required_bodies, body_prefix),
                                           name="trial-runner")
            self.worker.start()
            return [run.copy() for run in runs]

    def stop(self, run_id):
        with self.lock:
            run = self.runs[run_id]
            if run["status"] not in ACTIVE:
                raise BusyError("This trial has already finished.")
            self.cancel.set()
            if run["status"] == "running":
                self.mark(run, "stopping")
            return run.copy()

    def emit_preview(self, run_id, kind, data):
        with self.lock:
            self.sequence += 1
            self.preview.append((self.sequence, run_id, kind, data))

    def play(self, table, runs, required_bodies, body_prefix):
        for run in runs:
            if self.cancel.is_set():
                self.mark(run, "cancelled")
                continue
            try:
                self.record(table, run, required_bodies, body_prefix)
            except Exception as error:
                self.cancel.set()
                failure = str(error)
            else:
                failure = None
            try:
                from .diagnostics import save_diagnostics

                save_diagnostics(self.root / run["id"], table,
                                 complete=failure is None and not self.cancel.is_set())
            except Exception:
                logger.exception("Could not export diagnostics for trial %s", run["id"])
            if failure is not None:
                self.mark(run, "failed", failure)
            else:
                self.mark(run, "cancelled" if self.cancel.is_set() else "complete")
                if run is not runs[-1]:
                    self.cancel.wait(self.repeat_pause)

    def check_required_bodies(self, names, now, body_prefix=None):
        with self.lock:
            missing = [name for name in names if now - self.last_body_pose.get(name, -math.inf) > 1]
            if body_prefix is not None and not any(
                name.startswith(body_prefix) and now - timestamp <= 1
                for name, timestamp in self.last_body_pose.items()
            ):
                raise RuntimeError(f"No recent mocap pose with prefix {body_prefix!r}.")
        if missing:
            raise RuntimeError("No recent mocap pose for " + ", ".join(missing) + ".")

    def record(self, table, run, required_bodies, body_prefix):
        if self.record_poses and not self.simulated and (self.mocap_error or time.monotonic() - self.last_pose > 1):
            raise RuntimeError(self.mocap_error or "No recent OptiTrack poses. Check the ROS bridge.")
        if self.record_poses and not self.simulated:
            self.check_required_bodies(required_bodies, time.monotonic(), body_prefix)
        folder = self.root / run["id"]
        clouds = [] if run.get("all_points_clouds") else None
        pose_output = (folder / "poses.csv").open("w", newline="") if self.record_poses else nullcontext()
        with pose_output as pose_file, \
                (folder / "controls.csv").open("w", newline="") as control_file:
            pose_rows = [(*POSE_FIELDS, POSE_SAMPLE_FIELD) if clouds is not None else POSE_FIELDS]
            control_rows = [CONTROL_FIELDS]
            queue = Queue(maxsize=8192) if self.record_poses else None
            latest = {}
            stop_video = None
            start = None
            longest_gap = None
            slowest_update = None
            try:
                self.hardware.open(table, self.cancel)
                if self.cancel.is_set():
                    return
                if self.webcam is not None:
                    try:
                        stop_video = self.webcam(folder, filename=VIDEO_FILE)
                    except Exception:
                        logger.exception("Could not start webcam recording")
                start = time.monotonic()
                end = start + table.duration
                with self.lock:
                    self.pose_prefix = body_prefix
                    self.poses = queue
                    self.point_clouds = clouds
                    self.pose_frame = (None, 0)
                    self.pose_overrun = False
                    if not self.cancel.is_set():
                        self.mark(run, "running")
                tick = previous = start
                recent_timing = deque(maxlen=8)
                previous_update = None
                while not self.cancel.is_set():
                    now = time.monotonic()
                    if now >= end:
                        break
                    if self.record_poses and (self.pose_overrun or (not self.simulated and
                            (self.mocap_error or now - self.last_pose > 1))):
                        raise RuntimeError("Pose recording was interrupted or fell behind.")
                    if self.record_poses and (required_bodies or body_prefix) and not self.simulated:
                        self.check_required_bodies(required_bodies, now, body_prefix)
                    values = table.at(now - start)
                    update_start = time.monotonic()
                    timing = dict(elapsed_s=now - start, tick_gap_s=now - previous,
                                  wake_late_s=max(0.0, now - tick),
                                  update_gap_s=None if previous_update is None else update_start - previous_update,
                                  pre_update_s=update_start - now)
                    if previous_update is not None and (
                            longest_gap is None or timing["update_gap_s"] > longest_gap["tick"]["update_gap_s"]):
                        longest_gap = {"tick": timing, "previous_tick": recent_timing[-1]}
                    recent_timing.append(timing)
                    previous_update = update_start
                    try:
                        outputs = self.hardware.update(table, values, now, max(now - previous, 0.001), end)
                    except RuntimeError as error:
                        if str(error) == "Motion command expired":
                            timing["expired"] = True
                            with self.lock:
                                run["control_timing"] = list(recent_timing)
                        raise
                    finally:
                        timing["hardware_update_s"] = time.monotonic() - update_start
                        if slowest_update is None or timing["hardware_update_s"] > slowest_update["hardware_update_s"]:
                            slowest_update = timing
                    if outputs is None:
                        break
                    rows = [(now - start, tendon, value, table.unit, *output)
                            for tendon, value, output in zip(TENDONS, values, outputs)]
                    with self.lock:
                        self.live_controls = dict(run_id=run["id"], received_s=now, elapsed_s=now-start,
                                                  unit=table.unit, targets=list(values), outputs=outputs)
                    control_rows.extend(rows)
                    preview_start = time.monotonic()
                    self.emit_preview(run["id"], "controls", rows)
                    control_preview_s = time.monotonic() - preview_start
                    if self.record_poses and self.simulated:
                        x = self.hardware.position * 0.008
                        stamp = time.time_ns()
                        tip = (x, x * math.sin(now - start), 0.14 + abs(x) * 0.5,
                               0, 0, math.sin(x), math.cos(x))
                        self.on_pose(now, stamp, "world", "Rigid Body 001", tip)
                        if required_bodies or body_prefix:
                            self.on_pose(now, stamp, "world", "arm_tip", tip)
                            self.on_pose(now, stamp, "world", "arm_base", (0, 0, 0.3, 0, 0, 0, 1))
                    drain_start = time.monotonic()
                    if queue is not None:
                        self.drain(queue, start, end, pose_rows, latest)
                    drain_end = time.monotonic()
                    if latest:
                        self.emit_preview(run["id"], "poses", list(latest.values()))
                        latest.clear()
                    timing["pose_drain_s"] = drain_end - drain_start
                    timing["preview_s"] = control_preview_s + (time.monotonic() - drain_end)
                    previous = now
                    tick = max(tick + self.hardware.interval, now + self.hardware.interval * 0.25)
                    self.cancel.wait(max(0, min(end, tick) - time.monotonic()))
            finally:
                with self.lock:
                    self.poses = None
                    self.point_clouds = None
                    self.latest_cloud = None
                    self.live_controls = None
                try:
                    self.hardware.finish()
                finally:
                    if slowest_update is not None:
                        with self.lock:
                            run["watchdog_timing"] = {"longest_update_gap": longest_gap,
                                                      "slowest_hardware_update": slowest_update}
                        if longest_gap is not None:
                            gap = longest_gap["tick"]
                            level = logging.WARNING if gap["update_gap_s"] > 0.200 else logging.INFO
                            logger.log(level, "Trial %s timing: longest update gap %.1f ms at %.3f s "
                                       "(wake %.1f ms late), slowest hardware update %.1f ms at %.3f s.",
                                       run["id"], 1000 * gap["update_gap_s"], gap["elapsed_s"],
                                       1000 * gap["wake_late_s"], 1000 * slowest_update["hardware_update_s"],
                                       slowest_update["elapsed_s"])
                    if stop_video is not None:
                        try:
                            stop_video()
                        except Exception:
                            logger.exception("Could not finalize webcam recording")
                    if pose_file is not None:
                        if start is not None:
                            self.drain(queue, start, end, pose_rows, latest)
                        csv.writer(pose_file).writerows(pose_rows)
                    csv.writer(control_file).writerows(control_rows)
                    if clouds is not None:
                        from .mocap import cloud_points

                        with (folder / "point_clouds.csv").open("w", newline="") as cloud_file:
                            writer = csv.writer(cloud_file)
                            writer.writerow(CLOUD_FIELDS)
                            for pose_time, cloud_time, sample_id, msg in clouds:
                                if start <= cloud_time <= pose_time <= end:
                                    header = msg.header
                                    stamp = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
                                    writer.writerow((cloud_time - start, stamp, header.frame_id,
                                                     json.dumps(list(cloud_points(msg)), separators=(",", ":")),
                                                     sample_id, cloud_time - pose_time))
            if self.pose_overrun:
                raise RuntimeError("Pose recorder could not keep up.")

    @staticmethod
    def drain(queue, start, end, rows, latest):
        # Keep draining bounded even if mocap produces new samples during this tick.
        for _ in range(queue.qsize()):
            try:
                timestamp, *pose = queue.get_nowait()
            except Empty:
                return
            if start <= timestamp <= end:
                row = (timestamp - start, *pose)
                rows.append(row)
                latest[pose[2]] = row

    def close(self):
        self.cancel.set()
        if self.worker:
            self.worker.join()
        self.mocap_stop.set()
        if self.mocap_thread:
            self.mocap_thread.join()
        self.hardware.close()
