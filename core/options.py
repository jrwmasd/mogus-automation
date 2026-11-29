"""Practice-mode behaviour switches that you can change at any time (even mid-match).

Stored in state/practice_options.json, written by the control window's checkboxes and read by
the crewmate AI (re-read at most once a second). Environment variables win when set:
    MOGUS_REPORT_BODIES=0     bots never report bodies
Command line: `mogus.py practice --no-report` sets that variable for the run. Write with put().
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "state" / "practice_options.json"
DEFAULTS = {"report_bodies": True}
ENV = {"report_bodies": "MOGUS_REPORT_BODIES"}
_lock = threading.Lock()
_cache: dict = {"at": 0.0, "values": dict(DEFAULTS)}


def load(path: Path | None = None) -> dict[str, bool]:
    path = PATH if path is None else path
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    return {k: bool(data.get(k, v)) for k, v in DEFAULTS.items()}


def get(name: str, path: Path | None = None) -> bool:
    env = os.environ.get(ENV.get(name, ""), "")
    if env:
        return env != "0"
    if path is not None:
        return load(path)[name]
    with _lock:
        if time.monotonic() - _cache["at"] > 1.0:
            _cache["values"], _cache["at"] = load(), time.monotonic()
        return _cache["values"][name]


def put(name: str, value: bool, path: Path | None = None) -> None:
    path = PATH if path is None else path
    values = load(path)
    values[name] = bool(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    with _lock:
        _cache["at"] = 0.0
