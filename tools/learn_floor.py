"""Seed (or rebuild) what walking has learned from the saved benchmark runs.

    python tools/learn_floor.py            add every captures/walk_bench/*/results.jsonl
    python tools/learn_floor.py --fresh    start from nothing first

Writes state/walked_floor.png (floor walked without bumping) and state/bumps.json (bumps per
20 px cell). Routes prefer walked floor and avoid cells bumped into 3+ times (core/walk.py).
Every walk adds to both as it happens; this is only needed to start from old runs.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import walk                                       # noqa: E402

if "--fresh" in sys.argv[1:]:
    for f in (walk.WALKED_PATH, walk.BUMPS_PATH):
        f.unlink(missing_ok=True)
n = 0
for f in sorted((ROOT / "captures" / "walk_bench").glob("*/results.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        bumps = [tuple(b[1]) for b in r.get("bumps", []) if b[0] in ("sidestep", "back_off")]
        walk.record_walk([tuple(p) for p in r["trail"]], bumps, r["reached"])
        n += 1
walk.walked_floor.cache_clear()
walk.bump_blocks.cache_clear()
m = walk.walked_floor()
print(f"{n} walks added; walked floor: {0 if m is None else int(m.sum())} px; "
      f"cells avoided (bumped {walk.BUMP_BLOCK_AT}+ times): {len(walk.bump_blocks())}")
for b in walk.bump_blocks():
    print("  avoid", b, walk.room_at(*b) or "corridor")
