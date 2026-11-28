"""Supervised walking test on ONE account during a match (run only with the user's OK).

    python tools/walk_test.py INSTANCE ROOM [ROOM ...]
    e.g. python tools/walk_test.py 1 Admin Storage

Walks the account to each room in turn using the map, logs every step, saves the map at the
start and end of each walk to captures/walk_<time>/, and closes the map when done. Stops at
once if a meeting, the end screen or anything other than normal play / the map comes up.
"""
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import vision, walk                       # noqa: E402
from core.device import Device                      # noqa: E402
from core.practice import in_normal_play            # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
idx, rooms = int(sys.argv[1]), sys.argv[2:]
unknown = [r for r in rooms if r not in walk.ROOMS]
if not rooms or unknown:
    sys.exit(f"rooms must be from: {', '.join(walk.ROOMS)} (unknown: {unknown})")
dev = Device(idx, f"instance{idx}", r"C:\LDPlayer\LDPlayer14")
out = Path(__file__).resolve().parent.parent / "captures" / f"walk_{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True)


def still_playing() -> bool:
    img = dev.screenshot()
    return walk.map_is_open(img) or in_normal_play(img)


if not still_playing():
    sys.exit("the account isn't in normal play (meeting, lobby, dead screen...?); not walking")
for room in rooms:
    t = time.monotonic()
    img = walk.open_map(dev)
    if img is not None:
        cv2.imwrite(str(out / f"{room}_start.png"), img)
    res = walk.walk_to(dev, room, keep_going=still_playing)
    img = dev.screenshot()
    cv2.imwrite(str(out / f"{room}_end.png"), img)
    where = walk.room_at(*res.position) if res.position else None
    print(f"{room}: {'ARRIVED' if res.reached else 'NOT reached'} in {time.monotonic() - t:.0f}s "
          f"({res.reason}; ended at {res.position}, room {where}; trail {res.trail[-5:] if res.trail else []})", flush=True)
    if not res.reached:
        break
    time.sleep(2)
walk.close_map(dev)
print(f"screens: {out}")
