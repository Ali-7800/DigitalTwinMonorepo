import unittest
from unittest.mock import Mock

import numpy as np

from visualization.interactive_video import CSVVideoDownload


class CSVVideoTests(unittest.TestCase):
    def setUp(self):
        self.view = Mock()
        self.view.actuation.data = np.array([[0.0, 0.0], [0.1, 1.0]])
        self.view.server.gui.add_button.return_value = Mock(disabled=True)
        self.video = CSVVideoDownload(self.view)

    def test_record_full_csv_once_and_drop_stale_request_after_reset(self):
        poses = np.zeros((3, 7))
        tension = np.zeros(2)
        for i in range(15):
            poses.fill(i)
            tension.fill(i)
            self.video.record(i / 60, poses, tension)
        self.assertEqual([t for t, _, _ in self.video.frames], [0, 4 / 60, 0.1])
        np.testing.assert_array_equal(self.video.frames[0][1], np.zeros_like(poses))
        np.testing.assert_array_equal(self.video.frames[-1][2], [6, 6])
        self.assertFalse(self.video.button.disabled)
        client = Mock()
        self.video.pending.put((client, {}, self.video.frames))
        self.video.reset()
        self.video.process()
        self.assertEqual(self.video.frames, [])
        self.assertTrue(self.video.button.disabled)
        client.send_file_download.assert_not_called()

    def test_restore_live_scene_when_render_times_out(self):
        self.video.record(0, np.zeros((1, 7)), np.zeros(1))
        self.video.record(0.1, np.zeros((1, 7)), np.zeros(1))
        client = Mock()
        self.video.pending.put((client, {}, self.video.frames))
        self.video.encode = Mock(side_effect=TimeoutError("client timeout"))
        self.video.process()
        self.assertIn("client timeout", self.video.status.content)
        self.view.render.assert_called_once()
        client.send_file_download.assert_not_called()
