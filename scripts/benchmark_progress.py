"""Opt-in local restart records for the serial SP500 benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(root: Path, config: Path, data_dirs: set[Path], inputs: dict) -> str:
    """Read inputs once per invocation. Do not edit them during a run."""
    files = {
        config,
        *root.glob("src/alpha_evolve/**/*.py"),
        *root.glob("scripts/**/*.py"),
    }
    for directory in data_dirs:
        files.update(directory.glob("*.csv"))
    contents = {}
    for path in sorted(files):
        with path.open("rb") as stream:
            contents[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return _digest(
        {
            "inputs": inputs,
            "files": contents,
            "runtime": [
                sys.version,
                np.__version__,
                pd.__version__,
                os.getenv("PYTHONHASHSEED"),
            ],
        }
    )


def save(path: Path, signature: str, records: list[dict]) -> None:
    """Publish the whole completed prefix, never a partially written seed."""
    state = {"version": 1, "signature": signature, "records": records}
    # Normalize integer generation keys to the strings JSON will load.
    normalized = json.loads(json.dumps(state))
    normalized["checksum"] = _digest(normalized)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        with tmp.open("wb") as stream:
            stream.write(json.dumps(normalized).encode())
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)


def load(path: Path, signature: str, seeds: list[int]) -> list[dict]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.pop("checksum") != _digest(state) or state["version"] != 1:
            raise ValueError("invalid checksum or version")
        if state["signature"] != signature:
            raise ValueError("benchmark inputs changed")
        records = state["records"]
        if not isinstance(records, list):
            raise TypeError("invalid records")
        if [r["seed"] for r in records] != seeds[: len(records)]:
            raise ValueError("invalid completed seed order")
        for record in records:
            if not (Path(record["run_dir"]) / "SUMMARY.json").is_file():
                raise ValueError(f"missing run summary for seed {record['seed']}")
        return records
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SystemExit(f"Cannot resume {path}: {exc}") from exc
