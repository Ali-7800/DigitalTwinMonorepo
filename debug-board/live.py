"""Private socket to the board-owned PID or jog worker."""
import json
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "debug"))


class Live:
    def __init__(self, channel):
        self.channel = channel
        self.channel.setblocking(False)
        self.last_report = 0
        self.locked = [True] * 6

    def messages(self):
        while True:
            try:
                yield json.loads(self.channel.recv(1024))
            except BlockingIOError:
                return

    def force_messages(self):
        for message in self.messages():
            if len(message) == 2 and isinstance(message[1], bool):
                self.locked[message[0]] = message[1]
            else:
                yield message

    def command_targets(self, targets):
        return [target if locked else None for target, locked in zip(targets, self.locked)]

    def update_targets(self, targets, limit):
        for motor, target in self.force_messages():
            if self.locked[motor] and 0 <= target <= 5 and target < limit:
                targets[motor] = target

    def report(self, values):
        now = time.monotonic()
        if now - self.last_report >= 0.2:
            try:
                self.channel.send(json.dumps(dict(values, stamp=now, locked=self.locked), allow_nan=False).encode())
                self.last_report = now
            except BlockingIOError:
                pass

    def publish(self, targets, status):
        self.report({"targets": targets, "loads": [row[0] for row in status]})

    def jog(self, motors):
        from xbox_controller_6motors import MAX_STEP_RATE, TAP_STEPS

        while True:
            for motor, direction, issued in self.messages():
                if direction == 0:
                    motors.manual_command(motor, 0)
                elif time.monotonic() - issued < 0.15:
                    position = motors.status()[motor][1]
                    motors.manual_command(motor, direction * MAX_STEP_RATE,
                                          position + direction * TAP_STEPS)
            self.report({"steps": [row[1] for row in motors.status()]})
            time.sleep(0.01)


class Continuous(Live):
    maximum = 1.5
    decay = 0.1
    last_update = None

    def update_targets(self, targets, limit):
        now = time.monotonic()
        elapsed = 0 if self.last_update is None else now - self.last_update
        self.last_update = now
        targets[:] = [max(0, target - self.decay * elapsed) for target in targets]
        for maximum, decay, levels, issued in self.force_messages():
            if now - issued > 0.25 or maximum >= limit:
                continue
            self.maximum, self.decay = maximum, decay
            for motor, level in enumerate(levels):
                targets[motor] = min(targets[motor], maximum) if level == -1 or not self.locked[motor] else level * maximum

    def publish(self, targets, status):
        self.report({"targets": targets, "loads": [row[0] for row in status],
                     "maximum": self.maximum, "decay": self.decay})


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[2])) as channel:
        if sys.argv[1] in ("pid", "continuous"):
            from PID_multi import main
            if sys.argv[1] == "continuous":
                main(live=Continuous(channel), initial_target=0,
                     use_configured_tightening_limit=True)
            else:
                main(live=Live(channel))
        else:
            from control_core import open_manual_controller
            from xbox_controller_6motors import MAX_STEP_RATE
            motors = open_manual_controller(ROOT / "pins.json", max_rate=MAX_STEP_RATE)
            try:
                Live(channel).jog(motors)
            except KeyboardInterrupt:
                pass
            finally:
                motors.stop()
