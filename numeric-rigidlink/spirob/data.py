"""CSV input validation for tendon commands."""

from __future__ import annotations

import csv
import io

import numpy as np


class ActuationRangeError(ValueError):
    """A tendon command falls outside the allowed range."""


def parse_actuation(content, count, maximum):
    """Read time_s and tendon_1..tendon_N, in N or mm."""
    if len(content) > 1_000_000:
        raise ValueError("CSV must be at most 1 MB")
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8-sig")))
        header = next(reader)
        expected = ["time_s"] + [f"tendon_{i + 1}" for i in range(count)]
        if [name.strip().lower() for name in header] != expected:
            raise ValueError("Expected header: " + ",".join(expected))
        rows = []
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != count + 1:
                raise ValueError(f"Each row needs {count + 1} columns")
            rows.append([float(cell) for cell in row])
            if len(rows) > 2000:
                raise ValueError("CSV may contain at most 2000 data rows")
    except (UnicodeDecodeError, StopIteration, csv.Error) as exc:
        raise ValueError("CSV must be UTF-8 with a header and numeric rows") from exc
    except ValueError as exc:
        if str(exc).startswith("could not convert"):
            raise ValueError("All CSV values must be numeric") from exc
        raise
    data = np.asarray(rows, dtype=float)
    if len(rows) < 2:
        raise ValueError("Provide at least two data rows")
    if not np.isfinite(data).all():
        raise ValueError("All CSV values must be finite")
    if data[0, 0] != 0 or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError("time_s must start at 0 and increase strictly")
    if np.any(data[:, 1:] < 0) or np.any(data[:, 1:] > maximum):
        raise ActuationRangeError(f"Tendon values must be between 0 and {maximum:g}")
    return data


def legacy_pull_scale(actuator):
    if actuator.get("input_units") == "legacy_normalized":
        return actuator.get("max_pull", 0.06) * 1000 / actuator.get("legacy_command_scale", 1.0)
    return None


def read_command_csv(content, count, actuator):
    """Decode force or pull commands in the units expected by the simulator."""
    scale = legacy_pull_scale(actuator)
    routed = actuator.get("mode") == "routed"
    header = content.partition(b"\n")[0].decode("utf-8-sig")
    if "cycle_elapsed_s" in header:
        if routed and scale is None:
            raise ValueError("Measured load CSVs provide force; routed input requires commanded cable pull")
        data = parse_experiment(content, count)
    else:
        maximum = actuator.get("max_pull", 0.06) * 1000 if routed and scale is None else 50
        data = parse_actuation(content, count, maximum)
    if scale is not None:
        data[:, 1:] *= scale
    return data


def parse_experiment(content, count, maximum=50):
    """Read measured tendon loads from a postprocessed experimental cycle."""
    if count != 6:
        raise ValueError("Experimental cycles require six tendons")
    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        required = {
            "body",
            "cycle_elapsed_s",
            *(f"tendon_{i}_load_kgf" for i in range(1, 7)),
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "Expected an experimental cycle CSV with six measured tendon loads"
            )
        rows = []
        for row in reader:
            if row["body"] != "arm_base":
                continue
            sample = [float(row["cycle_elapsed_s"])] + [
                9.80665 * float(row[f"tendon_{i}_load_kgf"]) for i in range(1, 7)
            ]
            if rows and sample[0] == rows[-1][0]:
                if sample != rows[-1]:
                    raise ValueError("Conflicting loads at the same cycle time")
                continue
            rows.append(sample)
    except (UnicodeDecodeError, csv.Error, TypeError, KeyError) as exc:
        raise ValueError("Invalid experimental cycle CSV") from exc
    if len(rows) < 2:
        raise ValueError("Experimental cycle must have at least two arm_base samples")
    data = np.asarray(rows)
    if (
        not np.isfinite(data).all()
        or data[0, 0] < 0
        or np.any(np.diff(data[:, 0]) <= 0)
    ):
        raise ValueError(
            "Experimental cycle times and loads must be finite, with increasing nonnegative times"
        )
    if maximum is not None and (
        np.any(data[:, 1:] < 0) or np.any(data[:, 1:] > maximum)
    ):
        raise ValueError(f"Experimental measured loads outside 0–{maximum:g} N")
    if data[0, 0] > 0:
        data = np.vstack(([0.0, *data[0, 1:]], data))
    return data


from dataclasses import dataclass
from pathlib import Path

NEWTONS_PER_KGF = 9.80665


@dataclass
class Cycle:
    number: int
    time: np.ndarray
    tensions: np.ndarray
    position: np.ndarray
    quaternion: np.ndarray


def read_cycle(path):
    """Read the synchronized tip pose and all measured loads in SI units."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row["body"] == "arm_tip"]
    if len(rows) < 2:
        raise ValueError(f"{path} has fewer than two tip samples")
    tendons = {row["active_tendon"] for row in rows}
    if len(tendons) != 1:
        raise ValueError(f"{path} has inconsistent active tendon labels")
    fields = (
        "elapsed_s",
        *(f"tendon_{i}_load_kgf" for i in range(1, 7)),
        "x_m",
        "y_m",
        "z_m",
        "qx",
        "qy",
        "qz",
        "qw",
    )
    data = np.array([[float(row[field]) for field in fields] for row in rows])
    if not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(
            f"{path} needs finite pose and load data with strictly increasing times"
        )
    if np.any(np.linalg.norm(data[:, 10:14], axis=1) <= 1e-12):
        raise ValueError(f"{path} contains a zero tip quaternion")
    return (
        Cycle(
            int(rows[0]["cycle"]),
            data[:, 0],
            data[:, 1:7] * NEWTONS_PER_KGF,
            data[:, 7:10],
            data[:, 10:14],
        ),
        int(tendons.pop().split("_")[-1]),
        rows[0]["run_status"],
    )


@dataclass(frozen=True)
class ExperimentRow:
    """One raw experimental CSV row; names and units match the source exactly."""

    run_id: str
    run_status: str
    cycle: int
    elapsed_s: float
    cycle_elapsed_s: float
    ros_stamp_ns: int
    source_frame: str
    body: str
    x_m: float
    y_m: float
    z_m: float
    qx: float
    qy: float
    qz: float
    qw: float
    active_tendon: str
    control_elapsed_s: float
    active_target: float
    target_unit: str
    active_load_kgf: float
    tendon_1_load_kgf: float
    tendon_2_load_kgf: float
    tendon_3_load_kgf: float
    tendon_4_load_kgf: float
    tendon_5_load_kgf: float
    tendon_6_load_kgf: float


@dataclass(frozen=True)
class CsvSchema:
    """Ordered, exact CSV columns; source tables and normalized tables stay distinct."""

    columns: tuple[str, ...]

    def validate_header(self, header):
        if tuple(header or ()) != self.columns:
            raise ValueError(
                "Expected CSV columns in this order: " + ",".join(self.columns)
            )

    def write(self, path, rows):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.columns)
            for row in rows:
                if len(row) != len(self.columns):
                    raise ValueError(
                        f"Expected {len(self.columns)} cells; got {len(row)}"
                    )
                writer.writerow(row)

    def read(self, path):
        with Path(path).open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream)
            self.validate_header(next(reader, None))
            for line, row in enumerate(reader, 2):
                if len(row) != len(self.columns):
                    raise ValueError(
                        f"{path}:{line}: expected {len(self.columns)} cells"
                    )
                yield row


from dataclasses import fields, astuple
from typing import get_type_hints

EXPERIMENT_SCHEMA = CsvSchema(tuple(field.name for field in fields(ExperimentRow)))
CYCLE_SCHEMA = CsvSchema(
    (
        "cycle",
        "time_s",
        *(f"tendon_{i}_N" for i in range(1, 7)),
        "tip_x_m",
        "tip_y_m",
        "tip_z_m",
        "tip_qx",
        "tip_qy",
        "tip_qz",
        "tip_qw",
    )
)
JOINT_STATE_SCHEMA = CsvSchema(
    (
        "time_s",
        "joint",
        *(f"rotation_{axis}_rad" for axis in "xyz"),
        *(f"elastic_{axis}_rad" for axis in "xyz"),
        *(f"plastic_reference_q{axis}" for axis in "xyzw"),
        *(f"plastic_{axis}_rad" for axis in "xyz"),
        *(f"curvature_{axis}_rad_m" for axis in "xyz"),
        "surface_bending_strain",
        *(f"equilibrium_moment_{axis}_Nm" for axis in "xyz"),
        *(f"memory_moment_{axis}_Nm" for axis in "xyz"),
        "softening_fraction",
    )
)
BRANCH_STATE_SCHEMA = CsvSchema(
    ("time_s", "joint", "branch", *(f"moment_{a}_Nm" for a in "xyz"))
)


def simulation_schema(tendons=6, links=20, *, command_unit="N"):
    return CsvSchema(
        (
            "time_s",
            "tip_x_m",
            "tip_y_m",
            "tip_z_m",
            *(f"tension_{i + 1}_N" for i in range(tendons)),
            *(f"command_{i + 1}_{command_unit}" for i in range(tendons)),
            *(
                f"link_{i:02d}_{field}"
                for i in range(links)
                for field in ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
            ),
        )
    )


def read_experiment_rows(path):
    types = get_type_hints(ExperimentRow)
    for line, row in enumerate(EXPERIMENT_SCHEMA.read(path), 2):
        try:
            values = [
                types[field.name](value)
                for field, value in zip(fields(ExperimentRow), row, strict=True)
            ]
            record = ExperimentRow(*values)
            numeric = [value for value in values if isinstance(value, (int, float))]
            if not np.isfinite(numeric).all():
                raise ValueError("nonfinite numeric value")
            yield record
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line}: invalid experiment row: {exc}") from exc


def write_experiment_rows(path, records):
    EXPERIMENT_SCHEMA.write(path, (astuple(record) for record in records))
