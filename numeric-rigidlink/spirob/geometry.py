"""Shared hollow-section geometry for the two SpiRob solvers."""

import csv
from pathlib import Path

import numpy as np


MAX_TENDON_FORCE_N = 50.0
from spirob.paths import ASSETS

DEFAULT_GEOMETRY = ASSETS / "taper_arm_geometry_joint.csv"


def read_link_geometry(path=DEFAULT_GEOMETRY, links=20):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row["Link"].startswith("Link ") or row["Link"] == "Tip"
        ]
    if len(rows) != links:
        raise ValueError(f"Geometry CSV must provide {links} link rows")
    length = np.diff([0.0, *(float(row["Measured distance"]) / 1000 for row in rows)])
    inner = np.array([float(row["Inner diameter (mm)"]) / 2000 for row in rows])
    outer = np.array([float(row["Outer diameter (mm)"]) / 2000 for row in rows])
    if (
        not np.isfinite([length, inner, outer]).all()
        or np.any(length <= 0)
        or np.any(inner <= 0)
        or np.any(outer <= inner)
    ):
        raise ValueError(
            "Geometry needs positive lengths and inner radii smaller than outer radii"
        )
    return length, inner, outer
