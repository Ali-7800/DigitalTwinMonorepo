"""Contract tests for table validation, durable trial playback, and hardware units."""
import csv
import io
import json
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .hardware import Calibration, Hardware
from .runner import Experiments, POSE_FIELDS
from .server import export, handler, natnet_capture, prune_runs
from .table import parse_table

HEADER = b"time_s,tendon_1,tendon_2,tendon_3,tendon_4,tendon_5,tendon_6\n"
ZERO = b"0,0,0,0,0,0,0\n"
EXAMPLE = HEADER + ZERO + b"0.15,2,0,0,0,0,0\n0.30,0,0,0,0,0,0\n"


class ExportTest(unittest.TestCase):
    def test_observation_exposes_latest_poses_and_motor_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Experiments(directory)
            runner.on_pose(12.0, 123, "world", "arm_base", (1, 2, 3, 0, 0, 0, 1))
            runner.on_pose(12.0, 123, "world", "arm_tip", (4, 5, 6, 0, 0, 0, 1))
            upload = handler(runner, (0, 2, 3, 5, 4, 1))
            request = SimpleNamespace(path="/observation", wfile=io.BytesIO(),
                                      send_response=Mock(), send_header=Mock(), end_headers=Mock())
            upload.do_GET(request)
            result = json.loads(request.wfile.getvalue())
            self.assertEqual(result["motor_mapping"], [0, 2, 3, 5, 4, 1])
            self.assertEqual(result["poses"]["arm_tip"]["pose"][:3], [4, 5, 6])
            self.assertEqual(result["poses"]["arm_base"]["stamp_ns"], 123)
            self.assertIsNone(result["controls"])
            runner.close()

    def test_pruning_keeps_newest_finished_uploads_and_ignores_other_folders(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Experiments(directory)
            records = (
                ("old", "complete", "LAN upload", "2026-06-01"),
                ("latest", "failed", "LAN upload", "2026-06-03"),
                ("middle", "complete", "LAN upload", "2026-06-02"),
                ("active", "running", "LAN upload", "2026-05-01"),
                ("collector", "complete", "Manual collection", "2026-04-01"),
            )
            for name, status, label, created in records:
                folder = runner.root / name
                folder.mkdir()
                run = dict(id=name, status=status, label=label, created=created)
                (folder / "run.json").write_text(json.dumps(run))
                runner.runs[name] = run
            (runner.root / "notes").mkdir()
            prune_runs(runner, 2)
            self.assertEqual({p.name for p in runner.root.iterdir()},
                             {"middle", "latest", "active", "collector", "notes"})
            self.assertNotIn("old", runner.runs)
            prune_runs(runner, 1, newest_id="middle")
            self.assertFalse((runner.root / "latest").exists())
            self.assertTrue((runner.root / "middle").is_dir())

    def test_natnet_requires_a_cloud_and_stops_the_receiver(self):
        ready = Mock()
        ready.wait.side_effect = [True, False]
        process = Mock()
        process.poll.return_value = None
        with patch("experiment_runner.server.subprocess.Popen", return_value=process):
            with natnet_capture(["receiver"], ready):
                process.terminate.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "nonempty point cloud"):
                with natnet_capture(["receiver"], ready):
                    self.fail("capture should not start without a cloud")
        self.assertEqual(process.terminate.call_count, 2)

    def test_upload_pairs_one_fresh_cloud_with_all_bodies_in_a_pose_message(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = Experiments(root / "runs")
            update = runner.hardware.update
            fields = [SimpleNamespace(name=axis, offset=offset, datatype=7, count=1)
                      for axis, offset in zip("xyz", (0, 4, 8))]
            header = SimpleNamespace(frame_id="world", stamp=SimpleNamespace(sec=2, nanosec=3))
            cloud = SimpleNamespace(header=header, fields=fields, width=2, height=1, point_step=12,
                                    row_step=24, is_bigendian=False, data=struct.pack("<6f", 1, 2, 3, 4, 5, 6))
            empty = SimpleNamespace(**{**vars(cloud), "width": 0, "row_step": 0, "data": b""})

            tick = 0

            def update_with_clouds(table, values, now, dt, end):
                nonlocal tick
                if runner.point_clouds is not None:
                    tick += 1
                    if tick == 2:
                        with patch("experiment_runner.runner.time.monotonic", side_effect=[now - .004, now - .001]):
                            runner.on_point_cloud(SimpleNamespace(**{**vars(cloud), "data": bytes(24)}))
                            runner.on_point_cloud(cloud)
                            runner.on_point_cloud(empty)
                    if tick == 4:
                        with patch("experiment_runner.runner.time.monotonic", return_value=now - .026):
                            runner.on_point_cloud(cloud)
                return update(table, values, now, dt, end)

            upload = handler(runner, tuple(range(6)), keep_runs=1)

            def post(path):
                request = SimpleNamespace(path=path, headers={"Content-Length": str(len(EXAMPLE))},
                                          rfile=io.BytesIO(EXAMPLE), wfile=io.BytesIO(), connection=Mock(),
                                          send_response=Mock(), send_header=Mock(), end_headers=Mock())
                upload.do_POST(request)
                request.send_response.assert_called_once_with(200)
                return request.wfile.getvalue().decode()

            with patch.object(runner.hardware, "update", side_effect=update_with_clouds), \
                    patch("experiment_runner.server.HARDWARE_LOCK", root / "hardware.lock"), \
                    patch("experiment_runner.diagnostics.save_diagnostics"):
                rows = list(csv.DictReader(io.StringIO(post("/run?unit=N&all-points-clouds=1"))))
                clouds = [row for row in rows if row["point_cloud_count"]]
                columns = [f"point_{index}_{axis}_m" for index in (1, 2) for axis in "xyz"]
                self.assertEqual([row["point_cloud_count"] for row in clouds], ["2"])
                self.assertEqual([[row[column] for column in columns] for row in clouds],
                                 [["1.0", "2.0", "3.0", "4.0", "5.0", "6.0"]])
                matched, = clouds
                self.assertEqual(matched["ros_stamp_ns"], "2000000003")
                self.assertAlmostEqual(float(matched["cloud_minus_pose_s"]), -.001)
                self.assertEqual({row["body"] for row in rows if row["body"] and
                                  row["pose_sample_id"] == matched["pose_sample_id"]}, {"arm_tip", "arm_base"})
                self.assertTrue(any(row["body"] and row["pose_sample_id"] != matched["pose_sample_id"] for row in rows))
                first_run, = runner.root.iterdir()
                with (first_run / "result.csv").open("rb") as first_download:
                    plain_header = post("/run?unit=N").splitlines()[0]
                    self.assertIn(b"pose_sample_id", first_download.readline())
                self.assertNotIn("point_cloud_count", plain_header)
                self.assertNotIn("pose_sample_id", plain_header)
                self.assertFalse(first_run.exists())
                self.assertEqual(len(list(runner.root.iterdir())), 1)
            runner.close()

    def test_pose_aligned_motor_counts_follow_upload_order(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with (folder / "poses.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(POSE_FIELDS)
                writer.writerows((time_s, *([0] * (len(POSE_FIELDS) - 1))) for time_s in (0, 1, 2))
            (folder / "controls.csv").write_text(
                "elapsed_s,tendon,setpoint,load_kgf,position_steps\n"
                "1,tendon_3,2,1.5,-42\n1,tendon_1,,0.5,0\n3,tendon_3,3,2.5,-50\n"
            )
            with export(folder, (2, 0, 1, 3, 4, 5)).open(newline="") as stream:
                before, aligned, later = csv.DictReader(stream)
            self.assertEqual(before["tendon_1_position_steps"], "")
            self.assertEqual(aligned["tendon_1_position_steps"], "-42")
            self.assertEqual(aligned["tendon_1_load_kgf"], "1.5")
            self.assertEqual(aligned["tendon_2_position_steps"], "0")
            self.assertEqual(aligned["tendon_2_target_kgf"], "")
            self.assertEqual(later["tendon_1_position_steps"], "-42")


class TableTest(unittest.TestCase):
    def test_sparse_force_upload_ignores_only_blank_spreadsheet_padding(self):
        raw = b"time_s,tendon_6,,\n0,,,\n,,,\n0.5,2, ,\n1,0,,\n"
        table = parse_table(raw, "force", "kgf", optional_tendons=True)
        self.assertEqual(table.times, (0, 0.5, 1))
        self.assertEqual(table.at(0.5), (None, None, None, None, None, 2))
        with self.assertRaisesRegex(ValueError, "must match the CSV header"):
            parse_table(raw.replace(b"2, ,", b"2,3,"), "force", "kgf", optional_tendons=True)

    def test_sparse_force_upload(self):
        raw = b"time_s,tendon_2,tendon_5\n0,1,\n1,,0\n2,,\n"
        table = parse_table(raw, "force", "kgf", optional_tendons=True)
        self.assertEqual(table.at(0.5), (None, 1, None, None, None, None))
        self.assertEqual(table.at(1), (None, None, None, None, 0, None))
        self.assertEqual(table.at(2), (None,) * 6)
        Calibration.force_only({"max_tightening_steps": 10}, (2, 100)).validate(table)

    def test_modes_and_interpolation(self):
        self.assertEqual(parse_table(EXAMPLE, "force", "N").at(0.10)[0], 0)
        self.assertEqual(parse_table(EXAMPLE, "displacement", "mm").at(0.075)[0], 1)
        self.assertEqual(parse_table(EXAMPLE, "force", "N").at(0.15)[0], 2)
        for row in (b"0,2,0,0,0,0,0", b"1,nan,0,0,0,0,0", b"1,-1,0,0,0,0,0", b"1,10"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                parse_table(HEADER + ZERO + row, "force", "N")

    def test_calibration_defaults_and_global_caps(self):
        calibration = dict(steps_per_mm=[2] * 6, travel_mm=[[0, 20]] * 6)
        limits = (4.5, 3000)
        config = Calibration.load(calibration, limits)
        self.assertEqual((config.max_force_kgf, config.max_step_rate), limits)
        for overrides in ({"max_force_kgf": 4.6}, {"max_step_rate": 3001}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "global"):
                Calibration.load({**calibration, **overrides}, limits)

    def test_force_only_uses_configured_limits(self):
        limits = (4.5, 3000)
        config = Calibration.force_only({"max_tightening_steps": 120}, limits)
        with self.assertRaisesRegex(ValueError, "max_tightening_steps"):
            Calibration.force_only({}, limits)
        with self.assertRaisesRegex(ValueError, "calibration file"):
            config.validate(parse_table(EXAMPLE, "displacement", "mm"))

        def open_controller(path, bounds, **options):
            self.assertEqual(bounds, [(-120, 120)] * 6)
            self.assertEqual(options["max_tightening_steps"], 120)
            self.assertEqual((options["max_force"], options["max_rate"]), limits)
            return object()

        table = parse_table(EXAMPLE, "force", "kgf")
        hardware = Hardware(config, open_controller=open_controller)
        hardware.validate(table)
        cancelled = threading.Event()
        cancelled.set()
        hardware.open(table, cancelled)

    def test_force_trial_can_reopen_away_from_zero_without_api_homing(self):
        config = Calibration.load(
            {"steps_per_mm": [2] * 6, "travel_mm": [[-20, 20]] * 6}, (4.5, 3000),
        )
        bounds_seen = []

        class Controller:
            def ready(self):
                return True

            def status(self):
                return [(0, 3, 0)] * 6

            def stop(self):
                pass

        def open_controller(_path, bounds, **_options):
            bounds_seen.append(bounds)
            return Controller()

        hardware = Hardware(config, open_controller=open_controller)
        force = parse_table(EXAMPLE, "force", "N")
        cancel = threading.Event()
        hardware.open(force, cancel)
        hardware.finish()

        displacement = parse_table(EXAMPLE, "displacement", "mm")
        with self.assertRaisesRegex(RuntimeError, "mechanical zero"):
            hardware.open(displacement, cancel)

        hardware.open(force, cancel)
        self.assertEqual(bounds_seen, [[(-40, 40)] * 6, [(-43, 37)] * 6])
        hardware.finish()
        self.assertEqual(hardware.position_steps, (6,) * 6)

    def test_hardware_unit_and_speed_contract(self):
        config = Calibration.load(dict(steps_per_mm=[-2, 2, 2, 2, 2, 2],
                                      travel_mm=[[0, 20]] * 6, max_force_kgf=1, max_step_rate=100), (4.5, 3000))
        config.validate(parse_table(EXAMPLE, "displacement", "mm"))
        with self.assertRaisesRegex(ValueError, "force command"):
            config.validate(parse_table(EXAMPLE, "force", "kgf"))
        with self.assertRaisesRegex(ValueError, "speed"):
            config.validate(parse_table(EXAMPLE.replace(b"0.15", b"0.001"), "displacement", "mm"))
        commands = []

        class Controller:
            def ready(self):
                return True

            def command(self, targets, force, ttl):
                commands.append((targets, force, ttl))

            def status(self):
                return [(0, 0, 0)] * 6

            def stop(self):
                commands.append("stop")

        def open_controller(path, bounds, **options):
            self.assertEqual(bounds[0], (-40, 0))
            return Controller()

        hardware = Hardware(config, open_controller=open_controller)
        for mode, unit, expected in (("force", "N", 2 / 9.80665), ("displacement", "mm", -4)):
            table = parse_table(EXAMPLE, mode, unit)
            hardware.open(table, threading.Event())
            now = time.monotonic()
            hardware.update(table, table.at(.15), now, .02, now + .05)
            self.assertAlmostEqual(commands[-1][0][0], expected)
            self.assertEqual(commands[-1][1], mode == "force")
            self.assertGreater(commands[-1][2], 0)
            self.assertLessEqual(commands[-1][2], .05)
            now = time.monotonic()
            hardware.update(table, table.at(.15), now, .02, now + 1)
            self.assertEqual(commands[-1][2], .30)
            hardware.finish()
            self.assertEqual(commands[-1], "stop")


class RunnerTest(unittest.TestCase):
    def wait_for(self, predicate):
        deadline = time.monotonic() + 4
        while not predicate():
            self.assertLess(time.monotonic(), deadline, "Experiment failed to reach expected state")
            time.sleep(.02)

    def test_record_flushes_samples_after_controller_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            experiment = Experiments(folder)
            run = {"id": "buffered"}
            directory = Path(folder) / run["id"]
            directory.mkdir()
            paths = [directory / name for name in ("poses.csv", "controls.csv")]
            update = experiment.hardware.update
            updates = 0

            def fail_after_one_sample(*args):
                nonlocal updates
                self.assertEqual([path.stat().st_size for path in paths], [0, 0])
                updates += 1
                if updates == 2:
                    raise RuntimeError("Motion command expired")
                time.sleep(.205)
                return update(*args)

            def finish():
                self.assertEqual([path.stat().st_size for path in paths], [0, 0])

            experiment.hardware.update = fail_after_one_sample
            experiment.hardware.finish = finish
            table = parse_table(EXAMPLE.replace(b"0.30", b"1.30"), "force", "N")
            with self.assertLogs("experiment_runner.runner", level="WARNING") as logs:
                with self.assertRaisesRegex(RuntimeError, "Motion command expired"):
                    experiment.record(table, run, (), None)
            self.assertIn("longest update gap", logs.output[0])
            experiment.mark(run, "failed", "Motion command expired")
            restored = Experiments(folder).get(run["id"])
            first, expired = restored["control_timing"]
            self.assertIsNone(first["update_gap_s"])
            self.assertGreaterEqual(first["pose_drain_s"], 0)
            self.assertGreaterEqual(first["preview_s"], 0)
            self.assertTrue(expired["expired"])
            self.assertGreater(expired["update_gap_s"], 0)
            self.assertGreaterEqual(expired["hardware_update_s"], 0)
            self.assertEqual(restored["watchdog_timing"]["longest_update_gap"],
                             {"tick": expired, "previous_tick": first})
            for path, row_count in zip(paths, (1, 6)):
                with path.open(newline="") as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), row_count)

    def test_repeats_record_files_and_reload(self):
        with tempfile.TemporaryDirectory() as folder:
            experiment = Experiments(folder, repeat_pause=.01)
            table = parse_table(EXAMPLE, "displacement", "mm")
            runs = experiment.submit(table, EXAMPLE, "Bending", 2, name="baseline")
            self.wait_for(lambda: not experiment.worker.is_alive())
            restored = Experiments(folder)
            for run in runs:
                directory = Path(folder) / run["id"]
                result = restored.get(run["id"])
                self.assertEqual(result["status"], "complete")
                timing = result["watchdog_timing"]
                self.assertGreater(timing["longest_update_gap"]["tick"]["update_gap_s"], 0)
                self.assertGreaterEqual(timing["slowest_hardware_update"]["hardware_update_s"], 0)
                self.assertTrue(run["id"].endswith("_baseline"))
                self.assertEqual((directory / "actuation.csv").read_bytes(), EXAMPLE)
                with (directory / "poses.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(tuple(rows[0]), POSE_FIELDS)
                self.assertEqual(rows[0]["body"], "Rigid Body 001")
                self.assertGreater(len(rows), 3)
                self.assertEqual((directory / "diagnostics.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_required_body_missing_prevents_hardware_open(self):
        calibration = Calibration.load(dict(steps_per_mm=[2] * 6, travel_mm=[[0, 20]] * 6,
                                            max_force_kgf=1, max_step_rate=100), (4.5, 3000))
        opened = []
        hardware = Hardware(calibration, open_controller=lambda *args, **kwargs: opened.append(True))
        with tempfile.TemporaryDirectory() as folder:
            experiment = Experiments(folder, hardware)
            experiment.on_pose(time.monotonic(), time.time_ns(), "world", "arm_base",
                               (0, 0, 0, 0, 0, 0, 1))
            table = parse_table(EXAMPLE, "force", "N")
            run, = experiment.submit(table, EXAMPLE, "Bending", 1, ("arm_base", "arm_tip"))
            experiment.worker.join(timeout=2)
            result = experiment.get(run["id"])
            self.assertEqual(result["status"], "failed")
            self.assertIn("arm_tip", result["error"])
            self.assertEqual(opened, [])

    def test_prefix_requires_a_fresh_matching_body_and_records_all_matches(self):
        from .runner import Simulated

        pose = (0, 0, 0, 0, 0, 0, 1)

        class HardwareStub(Simulated):
            def validate(self, table):
                pass

            def update(self, table, values, now, dt, end):
                for name in ("arm_mid", "arm_joint_2", "other_body"):
                    experiment.on_pose(now, time.time_ns(), "world", name, pose)
                return super().update(table, values, now, dt, end)

        with tempfile.TemporaryDirectory() as folder:
            experiment = Experiments(folder, HardwareStub())
            table = parse_table(EXAMPLE, "force", "N")
            experiment.on_pose(time.monotonic(), time.time_ns(), "world", "other_body", pose)
            run, = experiment.submit(table, EXAMPLE, "Bending", 1, body_prefix="arm_")
            experiment.worker.join(timeout=5)
            self.assertIn("prefix 'arm_'", experiment.get(run["id"])["error"])

            experiment.on_pose(time.monotonic(), time.time_ns(), "world", "arm_mid", pose)
            run, = experiment.submit(table, EXAMPLE, "Bending", 1, body_prefix="arm_")
            experiment.worker.join(timeout=5)
            self.assertEqual(experiment.get(run["id"])["status"], "complete")
            with (Path(folder) / run["id"] / "poses.csv").open() as stream:
                self.assertEqual({row["body"] for row in csv.DictReader(stream)}, {"arm_mid", "arm_joint_2"})

    def test_hold_end_sampling_uses_only_completed_holds(self):
        from .diagnostics import hold_end_samples

        series = {"arm_tip": [
            {"elapsed_s": str(time), "x_m": str(time)} for time in (.25, .9, 1, 1.5, 3.1)
        ]}
        result = hold_end_samples(series, (0, 1, 2, 3, 4), 3.1)
        self.assertEqual(result["arm_tip"], [
            {"elapsed_s": 1, "x_m": "0.9"}, {"elapsed_s": 2, "x_m": "1.5"}
        ])

    def test_stop_retains_partial_record_and_cancels_queued_trials(self):
        with tempfile.TemporaryDirectory() as folder:
            experiment = Experiments(folder)
            raw = EXAMPLE.replace(b"0.30", b"2.00")
            table = parse_table(raw, "force", "N")
            first, second = [run["id"] for run in experiment.submit(table, raw, "Bending", 2)]
            self.wait_for(lambda: experiment.get(first)["status"] == "running")
            experiment.stop(first)
            self.wait_for(lambda: not experiment.worker.is_alive())
            self.assertEqual(experiment.get(first)["status"], "cancelled")
            self.assertEqual(experiment.get(second)["status"], "cancelled")
            self.assertTrue((Path(folder) / first / "controls.csv").is_file())


if __name__ == "__main__":
    unittest.main()
