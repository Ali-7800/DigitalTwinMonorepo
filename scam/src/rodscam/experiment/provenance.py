"""Run identity, immutable output layout, and local provenance capture."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def stable_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_run_directory(
    config: dict[str, Any],
    output_root: str | Path,
    *,
    resume: bool = False,
    run_id: str | None = None,
) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = run_id or config.get("run_id") or f"{stamp}-{stable_hash(config)[:10]}"
    path = Path(output_root) / run_id
    if path.exists() and not resume:
        raise FileExistsError(f"run already exists: {path}")
    path.mkdir(parents=True, exist_ok=resume)
    for name in (
        "metrics",
        "predictions",
        "checkpoints",
        "figures",
        "tables",
        "logs",
        "episodes",
    ):
        (path / name).mkdir(exist_ok=True)
    config_path = path / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if stable_hash(previous) != stable_hash(config):
            raise ValueError("cannot resume: configuration hash changed")
    else:
        config_path.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return path


def _git(repo: Path, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_provenance(
    run_dir: str | Path,
    *,
    config: dict[str, Any],
    inputs: Iterable[str | Path] = (),
    repo: str | Path = ".",
) -> Path:
    repo_path = Path(repo).resolve()
    input_hashes = {str(Path(p)): file_hash(p) for p in inputs if Path(p).is_file()}
    lock = repo_path / "uv.lock"
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": stable_hash(config),
        "git_commit": _git(repo_path, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo_path, "status", "--porcelain")),
        "uv_lock_sha256": file_hash(lock) if lock.exists() else None,
        "python": sys.version,
        "platform": platform.platform(),
        "input_sha256": input_hashes,
        "seeds": config.get("seeds", [config.get("seed", 0)]),
        "sensor_tiers": config.get("sensor_tiers", []),
    }
    target = Path(run_dir) / "provenance.json"
    if target.exists() and input_hashes:
        previous = json.loads(target.read_text(encoding="utf-8"))
        previous_inputs = previous.get("input_sha256", {})
        if previous_inputs and previous_inputs != input_hashes:
            raise ValueError("cannot resume: input hashes changed")
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target
