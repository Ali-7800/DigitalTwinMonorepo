import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

from server import Board, command


class BoardTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "hardware.lock"
        lock = patch("server.HARDWARE_LOCK", self.path)
        lock.start()
        self.addCleanup(lock.stop)

    def test_active_experiment_blocks_launch(self):
        with self.path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "Motors in use"):
                Board().action("start", {"tool": "pid"})

    def test_force_limits(self):
        fields = dict(motor="2", target="0.2", limit="0.5", steps="20")
        self.assertIn("--max-tightening-steps", command("force", fields))
        for change in (dict(target="nan"), dict(limit="0.2"), dict(steps="0"), dict(motor="6")):
            with self.assertRaises(ValueError):
                command("force", fields | change)

    def test_start_conflict_and_stop(self):
        board = Board()
        with patch("server.command", return_value=[sys.executable, "-c", "import time; time.sleep(20)"]):
            self.assertTrue(board.action("start", {"tool": "pid"})["running"])
            try:
                with self.assertRaises(RuntimeError):
                    board.action("start", {"tool": "xbox"})
                with self.path.open("a") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for fields in (dict(session="old", motor="1", target="1"),
                               dict(session=board.session, motor="1", target="5.1"),
                               dict(session=board.session, motor="6", target="1")):
                    with self.assertRaises((ValueError, RuntimeError)):
                        board.action("control", fields)
                board.action("stop", {})
                board.process.wait(timeout=3)
                with self.path.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertFalse(board.action("status", {})["running"])
            finally:
                board.process.kill()
                board.process.wait()
