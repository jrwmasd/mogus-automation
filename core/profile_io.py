"""Write values into a profile YAML file, keeping its comments, with a backup of the old file."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

from .profile import Profile

BACKUPS = Path(__file__).resolve().parent.parent / "backups"


def _plain(obj):
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_plain(v) for v in obj]
    return obj


def _tidy(v):
    """Store 15.0 as 15 so the file stays readable."""
    return int(v) if isinstance(v, float) and v.is_integer() else v


def save_sections(path: str | Path, sections: dict[str, dict], backup: bool = True) -> dict[str, list[str]]:
    """Set `sections` (e.g. {"account": {...}, "game_options": {...}}) in the profile at `path`.

    Values given replace existing ones; keys not given are left as they are. The result is
    validated with the tool's own rules before anything is written. Returns the changed lines
    per section, e.g. {"account": ["music_volume: 60 -> 20"]}.
    """
    path = Path(path)
    yaml = YAML()
    yaml.preserve_quotes = True
    data = yaml.load(path.read_text(encoding="utf-8")) or CommentedMap()
    changes: dict[str, list[str]] = {}
    for section, values in sections.items():
        block = data.setdefault(section, CommentedMap())
        for key, value in values.items():
            if value is None:
                continue
            value = _tidy(value)
            old = block.get(key)
            if old != value:
                changes.setdefault(section, []).append(f"{key}: {old} -> {value}")
                block[key] = value
    Profile.model_validate(_plain(data))          # refuse to write a profile the tool would reject
    if changes:
        if backup:
            BACKUPS.mkdir(exist_ok=True)
            shutil.copy2(path, BACKUPS / f"{path.stem}_{time.strftime('%Y%m%d-%H%M%S')}.yaml")
        with path.open("w", encoding="utf-8") as f:
            yaml.dump(data, f)
    return changes
