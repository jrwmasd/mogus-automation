"""Capture task screens in Freeplay (single-player: PLAY > PRACTICE > The Skeld), for new solvers.

    python tools/task_probe.py [--instances 0,1,2,3] [--minutes 10] [--frames 3]

Every emulator runs its own Freeplay game at the same time. Freeplay hands out a random task
list, so each emulator reads its list, walks to a task no solver handles yet that nobody has
captured, presses USE and saves a few frames to captures/task_probe/<time>/; when its list has
nothing wanted left, it leaves and starts a new Freeplay game (a new list). Each emulator goes
for its own group of rooms first, so they don't all chase the same task.
Refuses to run on an emulator that's in a lobby or a match.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import tasks, vision, walk                    # noqa: E402
from core.device import Device                          # noqa: E402
from core.profile import load_profile                   # noqa: E402
from tools.walk_bench import enter_freeplay             # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("task_probe")

# which tasks each emulator goes for first (any other wanted task comes after)
GROUPS = [
    {"Stabilize Steering", "Chart Course", "Clear Asteroids"},
    {"Submit Scan", "Inspect Sample", "Prime Shields"},
    {"Empty Garbage", "Empty Chute", "Fuel Engines", "Clean O2 Filter"},
    {"Unlock Manifolds", "Start Reactor", "Calibrate Distributor", "Clean Vent"},
]


def key(room: str, task: str) -> str:
    """What counts as one capture: Fuel Engines looks different in Storage (the can) and at an engine."""
    if task == "Fuel Engines":
        return f"Fuel Engines ({'Storage' if room == 'Storage' else 'engine'})"
    return task


def leave_freeplay(dev: Device) -> None:
    """Settings (cog) > Leave Game (same taps as tools/walk_bench.py)."""
    walk.close_map(dev)
    dev.tap(1573, 52)
    time.sleep(1.0)
    dev.tap(858, 545)
    time.sleep(3)


def marker_for(markers: list[tuple[int, int]], room: str) -> tuple[int, int] | None:
    inside = [p for p in markers if walk.room_at(*p) == room]
    if inside:
        return inside[0]
    near = [p for p in markers if room in walk.ROOMS and math.dist(p, walk.ROOMS[room]) < 110]
    return near[0] if near else None


def probe(dev: Device, out: Path, done: dict, lock: threading.Lock, deadline: float,
          frames: int, in_match: bool = False, only: set | None = None, solve: bool = False) -> None:
    mine = GROUPS[dev.index % len(GROUPS)]
    while time.monotonic() < deadline:
        if not in_match:
            try:
                enter_freeplay(dev)
            except RuntimeError as e:
                log.info("%s: %s", dev.name, e)
                return
        time.sleep(1.5)
        lines = [ln for ln in tasks.read_tasks(dev.screenshot())
                 if ln["state"] != "done" and tasks.supported(ln["task"]) == solve]
        log.info("%s: unsolved tasks on this list: %s", dev.name, [f"{l['room']}: {l['task']}" for l in lines])
        tried_any = False
        for ln in sorted(lines, key=lambda l: l["task"] not in mine):
            k = key(ln["room"], ln["task"])
            if only and k not in only and ln["task"] not in only:
                continue
            with lock:
                if k in done:
                    continue
                done[k] = "trying"
            if time.monotonic() >= deadline:
                with lock:
                    done.pop(k, None)
                break
            tried_any = True
            if solve:
                ok = solve_one(dev, ln["room"], ln["task"])
                back = tasks.WAIT_UNTIL.get((dev.serial, ln["task"]))
                if ok and back is not None and back - time.monotonic() < 90:
                    log.info("%s: %s needs a second visit in %.0fs; waiting here", dev.name, k,
                             back - time.monotonic())
                    time.sleep(max(0.0, back - time.monotonic()) + 1)
                    ok = solve_one(dev, ln["room"], ln["task"]) and \
                        (dev.serial, ln["task"]) not in tasks.WAIT_UNTIL
                    k = f"{k} (step 2)"
                if ok and ln["task"] == "Fuel Engines" and ln["room"] == "Storage":
                    # the fuel can is full: the next steps are at the engines, in this same game
                    time.sleep(1.0)
                    for nxt in [l for l in tasks.read_tasks(dev.screenshot())
                                if l["task"] == "Fuel Engines" and l["room"] != "Storage" and l["state"] != "done"]:
                        ok2 = solve_one(dev, nxt["room"], "Fuel Engines")
                        with lock:
                            RESULTS.append((dev.name, "Fuel Engines (engine)", nxt["room"], ok2))
                            log.info("%s: SOLVE Fuel Engines (engine) in %s: %s", dev.name, nxt["room"],
                                     "done" if ok2 else "FAILED")
                        break
                with lock:
                    RESULTS.append((dev.name, k, ln["room"], ok))
                    log.info("%s: SOLVE %s in %s: %s", dev.name, k, ln["room"], "done" if ok else "FAILED")
                    if ok:
                        done[k] = dev.name
                    else:
                        done.pop(k, None)
                continue
            ok = capture(dev, ln["room"], ln["task"], k, out, frames)
            with lock:
                if ok:
                    done[k] = dev.name
                else:
                    done.pop(k, None)            # someone else may get it
        if not tried_any:
            log.info("%s: nothing wanted on this list; new Freeplay game", dev.name)
        if in_match:
            return
        leave_freeplay(dev)


RESULTS: list[tuple[str, str, str, bool]] = []


def solve_one(dev: Device, room: str, task: str) -> bool:
    m = walk.open_map(dev)
    if m is None:
        return False
    spot = marker_for(walk.task_markers(m), room)
    walk.close_map(dev)
    return tasks.do_task(dev, room, spot=spot) is not None


def capture(dev: Device, room: str, task: str, k: str, out: Path, frames: int) -> bool:
    m = walk.open_map(dev)
    if m is None:
        return False
    spot = marker_for(walk.task_markers(m), room)
    if spot is None:
        log.info("%s: no marker in %s for %s", dev.name, room, task)
        walk.close_map(dev)
        return False
    res = walk.walk_to(dev, tasks.stand_point(spot), arrive_px=tasks.ARRIVE_PX, timeout=60)
    walk.close_map(dev)
    time.sleep(0.4)
    tag = f"{k.replace(' ', '_').replace('(', '').replace(')', '')}_{dev.index}"
    if not tasks.approach(dev):
        cv2.imwrite(str(out / f"{tag}_nouse.png"), dev.screenshot())
        log.info("%s: %s: USE didn't light (walk: %s)", dev.name, k, res.reason)
        return False
    dev.tap(*tasks.USE_BUTTON)
    time.sleep(1.0)
    for i in range(frames):
        cv2.imwrite(str(out / f"{tag}_{i}.png"), dev.screenshot())
        time.sleep(0.5)
    log.info("%s: captured %s (%s, marker %s)", dev.name, k, room, spot)
    tasks.close_panel(dev)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="0,1,2,3")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--in-match", action="store_true",
                    help="the emulators are in a LOCAL match already: one pass over their task lists")
    ap.add_argument("--solve", action="store_true",
                    help="run the real solvers on tasks that have one (default: capture tasks that don't)")
    ap.add_argument("--only", default="", help="comma-separated captures wanted (default: every unsolved one)")
    args = ap.parse_args()
    profile = load_profile(str(ROOT / "profiles" / "default.yaml"))
    devs = [Device(int(i), f"instance{i}", profile.ldplayer_dir) for i in args.instances.split(",")]
    for d in devs:
        img = d.screenshot()
        if vision.find(img, "meeting_skip") or (vision.find(img, "lobby_room_code") and not args.in_match):
            print(f"{d.name} is in a lobby or a match; not probing")
            return 1
    out = ROOT / "captures" / "task_probe" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    done: dict[str, str] = {}
    lock = threading.Lock()
    deadline = time.monotonic() + args.minutes * 60
    threads = [threading.Thread(target=probe, args=(d, out, done, lock, deadline, args.frames, args.in_match,
                                     {o.strip() for o in args.only.split(",") if o.strip()}, args.solve))
               for d in devs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    (out / "captured.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    if args.solve:
        for r in RESULTS:
            print("RESULT", *r)
    print(f"captured {len(done)}: {sorted(done)}")
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
