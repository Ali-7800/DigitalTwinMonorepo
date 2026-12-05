#!/usr/bin/env python3
"""
Make a ramp-hold-ramp actuation CSV for one motor, using fixed steps.

Every row is dt seconds apart, and on the ramps the value changes by a fixed
--step (kgf) per row. The ramp time is whatever it takes to get there; the last
step of a ramp is shortened if needed so it lands exactly on the peak/end value.

Profile:  start (pre)  ->  ramp up  ->  peak (hold)  ->  ramp down  ->  end (post)

Defaults: dt = 0.1 s, step = 0.04 kgf per row (0.4 kg/s, about the slow-run rate),
          pre = 1 s at start, post = 6 s at end.

Motor numbering: motor 0 -> column tendon_1, ..., motor 5 -> tendon_6.
All other tendon columns are left blank (uncommanded).

Examples
  python make_actuation.py --motor 0 --start 0.1 --peak 6 --hold 10 --end 0.1
  python make_actuation.py 0 0.1 6 10 0.1                 # short form: motor start peak hold end
  python make_actuation.py 0 0.1 6 10 0.1 --step 0.02     # half the speed
  python make_actuation.py 0 0.1 6 0 0.1                  # no hold
  python make_actuation.py 0 0.1 6 6 0.1 --plot           # also save a preview PNG
"""
import argparse

import numpy as np


def ramp(a, b, step):
    """Values after `a`, moving toward `b` by `step` per row; last value is exactly b."""
    if a == b:
        return []
    n = int(np.ceil(abs(b - a) / step - 1e-9))
    s = np.sign(b - a) * step
    vals = [a + s * i for i in range(1, n)]
    return vals + [b]


def main():
    p = argparse.ArgumentParser(description="Fixed-step ramp-hold-ramp actuation CSV for one motor.")
    p.add_argument("values", nargs="*", type=float, help="short form: MOTOR START PEAK HOLD END")
    p.add_argument("--motor", type=int, help="motor index 0-5 (0 -> tendon_1)")
    p.add_argument("--start", type=float, help="starting value (kgf)")
    p.add_argument("--peak", type=float, help="peak value (kgf)")
    p.add_argument("--hold", type=float, help="seconds at peak")
    p.add_argument("--end", type=float, help="final value (kgf)")
    p.add_argument("--step", type=float, default=None, help="change per row on the ramps, kgf (default 0.04)")
    p.add_argument("--dt", type=float, default=0.1, help="time between rows, s (default 0.1)")
    p.add_argument("--pre", type=float, default=1.0, help="seconds at start before ramping (default 1)")
    p.add_argument("--post", type=float, default=6.0, help="seconds at end after ramping (default 6)")
    p.add_argument("--out", help="output CSV name (default built from the settings)")
    p.add_argument("--plot", action="store_true", help="also save a preview PNG")
    a = p.parse_args()

    names = ["motor", "start", "peak", "hold", "end"]
    if a.values:
        if len(a.values) != 5:
            p.error("short form needs exactly 5 numbers: MOTOR START PEAK HOLD END")
        for n, v in zip(names, a.values):
            if getattr(a, n) is None:
                setattr(a, n, v)
    missing = [n for n in names if getattr(a, n) is None]
    if missing:
        p.error("missing: " + ", ".join("--" + m for m in missing))
    step_given = a.step is not None
    if not step_given:
        a.step = 0.04
    motor = int(a.motor)
    if not 0 <= motor <= 5:
        p.error("--motor must be 0-5")
    if a.step <= 0 or a.dt <= 0:
        p.error("--step and --dt must be > 0")
    if min(a.hold, a.pre, a.post) < 0:
        p.error("--hold, --pre and --post must be >= 0")

    rows = lambda secs: int(round(secs / a.dt))
    pre = [a.start] * (rows(a.pre) + 1)          # includes t = 0
    up = ramp(a.start, a.peak, a.step)
    hold = [a.peak] * rows(a.hold)
    down = ramp(a.peak, a.end, a.step)
    post = [a.end] * rows(a.post)
    v = pre + up + hold + down + post
    t = np.arange(len(v)) * a.dt

    # phase boundaries for the printout
    b = np.cumsum([len(pre) - 1, len(up), len(hold), len(down), len(post)]) * a.dt

    col = motor + 1
    stem = f"motor{motor}_{a.start:g}_to_{a.peak:g}_hold{a.hold:g}_to_{a.end:g}"
    if step_given:
        stem += f"_step{a.step:g}"
    out = a.out or stem.replace(".", "p") + ".csv"
    tdec = len(f"{a.dt:g}".split(".")[1]) if "." in f"{a.dt:g}" else 1
    vdec = max(3, len(f"{a.step:g}".split(".")[1]) if "." in f"{a.step:g}" else 3)
    with open(out, "w", newline="") as f:
        f.write("time_s," + ",".join(f"tendon_{k}" for k in range(1, 7)) + "\n")

        for ti, vi in zip(t, v):
            cells = [
                f"{vi:.{vdec}f}" if k == col else "0.000"
                for k in range(1, 7)
            ]
            f.write(f"{ti:.{tdec}f}," + ",".join(cells) + "\n")

    f2 = lambda x: f"{x:.{tdec}f}"
    print(f"wrote {out}  ({len(v)} rows, {f2(t[-1])} s, dt {a.dt:g} s, step {a.step:g} kgf/row "
          f"{'' if step_given else '(default) '}= {a.step / a.dt:g} kg/s)")
    print(f"  motor {motor} -> tendon_{col}; other tendons blank")
    print(f"  0 - {f2(b[0])} s       at {a.start:g}")
    print(f"  {f2(b[0])} - {f2(b[1])} s    ramp to {a.peak:g}  ({len(up)} steps)")
    print(f"  {f2(b[1])} - {f2(b[2])} s    hold {a.peak:g}")
    print(f"  {f2(b[2])} - {f2(b[3])} s    ramp to {a.end:g}  ({len(down)} steps)")
    print(f"  {f2(b[3])} - {f2(b[4])} s    at {a.end:g}")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(t, v, lw=2, label=f"tendon_{col} (motor {motor})")
        ax.set_xlabel("time (s)"); ax.set_ylabel("target (kgf)"); ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right"); ax.set_title(out)
        fig.tight_layout()
        png = out.rsplit(".", 1)[0] + ".png"
        fig.savefig(png, dpi=110)
        print("  preview:", png)


if __name__ == "__main__":
    main()
