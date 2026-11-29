"""Walking score: how close a real walk comes to the geometrically perfect one.

    python tools/walk_score.py [--instance 0] [--start 905,180] [--end 1040,400] [--runs 3]

1. The walkable floor of The Skeld (core/walk.py's floor map: the map overlay's floor minus the
   furniture measured in the game) is saved to captures/walk_score/walkable.png.
2. The perfect path: the shortest way a body BODY_R px wide fits along that floor (a 1 px
   grid search, then pulled tight around the corners), and its length.
3. The character's top speed (map px/s), measured by walking straight with the stick fully over.
4. The character walks to the start, then to the end, timed from the stick going down to the
   walk arriving. Score = perfect time / actual time x 100 (1-100), per run.

Runs in Freeplay (single-player: PLAY > PRACTICE > The Skeld) on one emulator; it leaves at the end.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import walk                                          # noqa: E402
from core.device import Device                                 # noqa: E402
from core.profile import load_profile                          # noqa: E402

BODY_R = 4             # map px: half the character's width (it can't hug a wall closer)
OUT = ROOT / "captures" / "walk_score"


# --- the perfect path ---------------------------------------------------------------------------
def free_space() -> np.ndarray:
    m = walk.walkable().astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BODY_R + 1, 2 * BODY_R + 1))
    return cv2.erode(m, k) > 0


def _nearest_free(free: np.ndarray, p: tuple[int, int]) -> tuple[int, int]:
    ys, xs = np.nonzero(free)
    k = int(np.argmin((xs - p[0]) ** 2 + (ys - p[1]) ** 2))
    return int(xs[k]), int(ys[k])


def grid_path(free: np.ndarray, a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    """Shortest 8-connected path on the 1 px grid (A*), as pixel points."""
    h, w = free.shape
    a, b = _nearest_free(free, a), _nearest_free(free, b)
    steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
    dist = {a: 0.0}
    prev: dict = {}
    pq = [(math.dist(a, b), 0.0, a)]
    while pq:
        _, d, p = heapq.heappop(pq)
        if p == b:
            break
        if d > dist.get(p, math.inf):
            continue
        x, y = p
        for dx, dy, c in steps:
            q = (x + dx, y + dy)
            if 0 <= q[0] < w and 0 <= q[1] < h and free[q[1], q[0]]:
                nd = d + c
                if nd < dist.get(q, math.inf):
                    dist[q], prev[q] = nd, p
                    heapq.heappush(pq, (nd + math.dist(q, b), nd, q))
    if b not in prev and b != a:
        return []
    out = [b]
    while out[-1] != a:
        out.append(prev[out[-1]])
    return out[::-1]


def visible(free: np.ndarray, p: tuple[int, int], q: tuple[int, int]) -> bool:
    n = int(math.dist(p, q)) + 1
    for i in range(n + 1):
        x = round(p[0] + (q[0] - p[0]) * i / n)
        y = round(p[1] + (q[1] - p[1]) * i / n)
        if not free[y, x]:
            return False
    return True


def pull_tight(free: np.ndarray, pts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """String-pulling: from each corner, jump to the furthest path point still in straight sight."""
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not visible(free, pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return out


def path_length(pts) -> float:
    return sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))


def perfect_path(a, b) -> tuple[list[tuple[int, int]], float]:
    free = free_space()
    g = grid_path(free, a, b)
    if not g:
        return [], math.inf
    tight = pull_tight(free, g)
    return tight, path_length(tight)


def save_floor_map(path_pts: list[tuple[int, int]] | None, trails: list[list] | None, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    floor = walk.walkable()
    free = free_space()
    img = np.zeros(floor.shape + (3,), np.uint8)
    img[floor] = (90, 90, 90)          # floor (the body's centre can't reach its edges)
    img[free] = (200, 200, 200)        # where the body's centre fits
    for x0, y0, x1, y1 in walk.FURNITURE:
        cv2.rectangle(img, (x0, y0), (x1, y1), (60, 60, 160), 1)
    for name_, (x, y) in walk.ROOMS.items():
        cv2.putText(img, name_, (x - 25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    for tr in trails or []:
        for p, q in zip(tr, tr[1:]):
            cv2.line(img, tuple(map(int, p)), tuple(map(int, q)), (0, 140, 255), 1)
    if path_pts:
        for p, q in zip(path_pts, path_pts[1:]):
            cv2.line(img, p, q, (0, 170, 0), 2)
        cv2.circle(img, path_pts[0], 5, (255, 0, 0), -1)
        cv2.circle(img, path_pts[-1], 5, (0, 0, 255), -1)
    out = OUT / name
    cv2.imwrite(str(out), img)
    return out


# --- live --------------------------------------------------------------------------------------
def measure_speed(dev: Device) -> float | None:
    """Top speed (map px/s): hold the stick fully over in a straight line, fit position vs time."""
    found = walk.identify_icon(dev)
    if found is None:
        return None
    pos, colour = found
    best = None
    for direction in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        stick = walk.stick_for(dev)
        stick.steer(*direction, fast=True)
        samples = []
        t_end = time.monotonic() + 1.6
        while time.monotonic() < t_end:
            img = dev.screenshot()
            t = time.monotonic()
            p = walk.own_position(img, colour, near=pos)
            if p is not None:
                samples.append((t, p))
                pos = p
        stick.release()
        time.sleep(0.4)
        mid = samples[2:]                               # skip the start-up
        if len(mid) >= 4:
            ts = np.array([s[0] for s in mid]) - mid[0][0]
            xs = np.array([s[1][0] for s in mid], float)
            ys = np.array([s[1][1] for s in mid], float)
            v = math.hypot(np.polyfit(ts, xs, 1)[0], np.polyfit(ts, ys, 1)[0])
            moved = math.dist(mid[0][1], mid[-1][1])
            if moved > 25:                              # not straight into a wall
                best = v if best is None else max(best, v)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--start", default="905,190")      # Cafeteria, below the table
    ap.add_argument("--end", default="1082,424")       # Admin: where Swipe Card is done from
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--arrive", type=int, default=15)
    ap.add_argument("--no-live", action="store_true", help="only compute and draw the perfect path")
    args = ap.parse_args()
    a = tuple(int(v) for v in args.start.split(","))
    b = tuple(int(v) for v in args.end.split(","))
    t0 = time.monotonic()
    path, length = perfect_path(a, b)
    print(f"perfect path {a} -> {b}: {length:.1f} map px, {len(path)} corners "
          f"(computed in {time.monotonic() - t0:.1f}s)")
    print("  corners:", path)
    print("  floor map:", save_floor_map(path, None, "walkable.png"))
    if args.no_live:
        return 0

    from tools.walk_bench import enter_freeplay
    profile = load_profile(str(ROOT / "profiles" / "default.yaml"))
    dev = Device(args.instance, f"instance{args.instance}", profile.ldplayer_dir)
    enter_freeplay(dev)
    time.sleep(1.5)
    walk.open_map(dev)
    speed = measure_speed(dev)
    if not speed:
        print("couldn't measure the top speed")
        return 1
    print(f"top speed: {speed:.1f} map px/s (Freeplay)")
    results, trails = [], []
    for run in range(args.runs):
        r0 = walk.walk_to(dev, a, arrive_px=6, timeout=40)
        if r0.position is None:
            print(f"run {run + 1}: couldn't get to the start ({r0.reason})")
            continue
        time.sleep(0.5)
        start = r0.position
        p, plen = perfect_path(start, b)
        plen = max(0.0, plen - args.arrive)               # arriving within --arrive px counts
        t1 = time.monotonic()
        walk.TRACE = []
        r = walk.walk_to(dev, b, arrive_px=args.arrive, timeout=60)
        took = time.monotonic() - t1
        trace, walk.TRACE = walk.TRACE, None
        loops = len(trace)
        slow = sum(1 for e in trace if e[3])
        first_move = next((e[0] for e in trace if e[1] != trace[0][1]), None) if trace else None
        print(f"   loops {loops} ({took / max(loops, 1):.2f}s each), eased off in {slow}, "
              f"first move seen at {first_move}s")
        perfect = plen / speed
        score = max(1, min(100, round(100 * perfect / took))) if r.reached else 1
        walked = path_length(r.trail or [])
        results.append({"trace": [[e[0], list(e[1]), list(e[2]), e[3]] for e in trace], "run": run + 1, "start": start, "reached": r.reached, "reason": r.reason,
                        "time": round(took, 2), "perfect_time": round(perfect, 2),
                        "perfect_px": round(plen, 1), "walked_px": round(walked, 1), "score": score})
        trails.append(r.trail or [])
        print(f"run {run + 1}: {'arrived' if r.reached else r.reason} in {took:.2f}s; perfect {perfect:.2f}s "
              f"({plen:.0f} px); walked {walked:.0f} px  ->  SCORE {score}")
    walk.close_map(dev)
    from tools.task_probe import leave_freeplay
    leave_freeplay(dev)
    if results:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        img = save_floor_map(path, trails, f"run_{stamp}.png")
        (OUT / f"run_{stamp}.json").write_text(json.dumps({"speed": speed, "results": results}, indent=1))
        print(f"mean score {sum(r['score'] for r in results) / len(results):.0f}; picture {img}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
