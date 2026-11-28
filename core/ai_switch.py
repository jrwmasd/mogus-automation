"""Per-account AI on/off switches, shared between the overlay (overlay.py) and practice mode.

The overlay writes state/ai_enabled.json; the crewmate AI reads it (cheaply: only re-parsed
when the file changes). An account that isn't listed is on. Off means the AI leaves that
account completely alone: no walking, no map, no votes, so you can play it yourself.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

STATE = Path(__file__).resolve().parent.parent / "state" / "ai_enabled.json"
_lock = threading.Lock()
_cache: tuple[tuple, dict[int, bool]] = ((), {})


def load(path: Path | None = None) -> dict[int, bool]:
    global _cache
    path = STATE if path is None else path
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    with _lock:
        if key == _cache[0]:
            return dict(_cache[1])
        try:
            data = {int(k): bool(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError):
            return dict(_cache[1])           # half-written file: keep the last good state
        _cache = (key, data)
        return dict(data)


def enabled(index: int, path: Path | None = None) -> bool:
    return load(path).get(index, True)


AUTO = STATE.with_name("ai_auto_off.json")   # accounts the AI itself switched off (Impostor)


def _paths(path: Path | None, auto: Path | None) -> tuple[Path, Path]:
    """The switch file and its auto-off list, looked up at call time (tests point both at
    temporary files). A non-default switch file gets its own list next to it, never the real one."""
    path = STATE if path is None else path
    if auto is None:
        auto = AUTO if path == STATE else path.with_name(path.stem + "_auto.json")
    return path, auto


def _auto(path: Path) -> set[int]:
    try:
        return {int(i) for i in json.loads(path.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return set()


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)                     # atomic: readers never see half a file


def impostor_off(index: int, path: Path | None = None, auto: Path | None = None) -> bool:
    """This account is the Impostor this match: switch its AI off (shown on the overlay).
    Returns True if it was on."""
    path, auto = _paths(path, auto)
    if not enabled(index, path):
        return False
    set_enabled(index, False, path, by_user=False)
    _write(auto, sorted(_auto(auto) | {index}))
    return True


def crewmate_again(index: int, path: Path | None = None, auto: Path | None = None) -> bool:
    """A crewmate this match: switch the AI back on, but only if impostor_off() switched it off
    (one you switched off yourself stays off). Returns True if it was switched back on."""
    path, auto = _paths(path, auto)
    if index not in _auto(auto):
        return False
    set_enabled(index, True, path, by_user=False)
    _write(auto, sorted(_auto(auto) - {index}))
    return True


def set_enabled(index: int, on: bool, path: Path | None = None, by_user: bool = True,
                auto: Path | None = None) -> None:
    path, a = _paths(path, auto)
    if by_user:                               # your click overrides any automatic switching
        if index in _auto(a):
            _write(a, sorted(_auto(a) - {index}))
    data = load(path)
    data[index] = on
    _write(path, {str(k): v for k, v in sorted(data.items())})
