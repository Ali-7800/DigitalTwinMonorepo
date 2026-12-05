"""Continuous panel input and target decay in motor-channel order."""
import time


def parse_continuous(values, limit):
    minimum = float(values.get("minimum", 0))
    maximum = float(values["maximum"])
    decay = float(values["decay"])
    levels = [float(level) for level in values["levels"].split(",")]
    if not (0 <= minimum <= 0.5 and 1 <= maximum <= 3 and maximum < limit
            and 0.01 <= decay <= 1 and len(levels) == 6
            and all(level == -1 or 0 <= level <= 1 for level in levels)):
        raise ValueError("Invalid continuous force settings.")
    return [minimum, maximum, decay, levels, time.monotonic()]


class ContinuousTargets:
    minimum = 0
    maximum = 1.5
    decay = 0.1
    last_update = None

    def apply(self, targets, limit, messages):
        now = time.monotonic()
        elapsed = 0 if self.last_update is None else now - self.last_update
        self.last_update = now
        targets[:] = [max(self.minimum, target - self.decay * elapsed) for target in targets]
        for minimum, maximum, decay, levels, issued in messages:
            if now - issued > 0.25 or maximum >= limit:
                continue
            self.minimum, self.maximum, self.decay = minimum, maximum, decay
            for motor, level in enumerate(levels):
                if level == -1 or not self.locked[motor]:
                    targets[motor] = max(minimum, min(targets[motor], maximum))
                else:
                    targets[motor] = minimum + level * (maximum - minimum)
