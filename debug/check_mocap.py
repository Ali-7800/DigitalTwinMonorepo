"""Measure valid ROS 2 /poses delivery without controlling the rig."""

import argparse
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime

from experiment_runner.mocap import receive_poses


@dataclass
class Body:
    count: int = 0
    first: float = 0.0
    last: float = 0.0
    max_gap: float = 0.0
    dropouts: int = 0

    def observe(self, now, threshold):
        gap = 0.0
        if self.count:
            gap = now - self.last
            self.max_gap = max(self.max_gap, gap)
            self.dropouts += gap > threshold
        else:
            self.first = now
        self.last = now
        self.count += 1
        return gap


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=positive, default=300, help="sample for this many seconds")
    parser.add_argument("--threshold", type=positive, default=1, help="flag gaps longer than this many seconds")
    parser.add_argument("--bodies", nargs="+", default=["arm_base", "arm_tip"], help="expected rigid body names")
    args = parser.parse_args()

    bodies = {name: Body() for name in args.bodies}
    stop = threading.Event()
    start = time.monotonic()

    def observe(now, _stamp, _frame, name, _values):
        body = bodies.get(name)
        if body is None:
            return
        gap = body.observe(now, args.threshold)
        if gap > args.threshold:
            stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
            print(f"{stamp} {name} resumed after {gap:.3f} s at +{now-start:.3f} s", flush=True)

    timer = threading.Timer(args.duration, stop.set)
    timer.start()
    print(f"Listening on /poses for {', '.join(bodies)} for {args.duration:g} s", flush=True)
    try:
        receive_poses(observe, stop, threading.Event(), node_name="spirob_mocap_probe")
    except KeyboardInterrupt:
        pass
    finally:
        timer.cancel()
    elapsed = time.monotonic() - start
    failed = False
    print(f"Observed for {elapsed:.3f} s")
    for name, body in bodies.items():
        if not body.count:
            print(f"{name}: no valid poses received")
            failed = True
            continue
        trailing = elapsed - (body.last - start)
        failed |= bool(body.dropouts or trailing > args.threshold)
        print(f"{name}: {body.count} poses ({body.count / elapsed:.1f} Hz over capture), "
              f"first at +{body.first-start:.3f} s, max gap {body.max_gap:.3f} s, "
              f"{body.dropouts} gaps > {args.threshold:g} s, last pose age {trailing:.3f} s")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
