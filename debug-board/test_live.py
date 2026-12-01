import json
import socket
import time
import unittest
from unittest.mock import Mock, patch

from live import Live


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.client, channel = socket.socketpair(type=socket.SOCK_DGRAM)
        self.addCleanup(self.client.close)
        self.addCleanup(channel.close)
        self.live = Live(channel)

    def send(self, values):
        self.client.send(json.dumps(values).encode())

    def test_independent_targets_and_measured_load(self):
        targets = [0.1] * 6
        for message in ([1, 5], [2, 0], [3, 5.1]):
            self.send(message)
        self.live.update_targets(targets, 10)
        self.assertEqual(targets, [0.1, 5, 0, 0.1, 0.1, 0.1])
        self.live.publish(targets, [(0.2, 0)] * 6)
        self.assertEqual(json.loads(self.client.recv(1024))["loads"], [0.2] * 6)

    def test_jog_bounded_and_stale_messages_discarded(self):
        motors = Mock()
        motors.status.return_value = [(0, 20, 0)] * 6
        self.send([2, -1, time.monotonic() - 1])
        self.send([3, 1, time.monotonic()])
        self.send([3, 0, time.monotonic()])
        with patch("live.time.sleep", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.live.jog(motors)
        self.assertEqual([call.args for call in motors.manual_command.call_args_list],
                         [(3, 800, 124), (3, 0)])
