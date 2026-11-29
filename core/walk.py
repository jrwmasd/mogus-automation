"""Walking on The Skeld from the in-game map.

The map overlay (top-right map button) is fixed on screen, so everything here is in screen
pixels of that overlay (1718x678):
  * skeld_walkable.png  - rooms and corridors of the map, white = floor (built from a capture,
                          with the task markers / players that covered it patched in by hand)
  * own position        - your own crewmate icon: the only opaque, non-map-coloured blob
  * task markers        - yellow "!" circles on rooms where you have tasks
Routes are planned on a downscaled copy of the mask, preferring the middle of corridors. The
joystick is held down for the whole walk and turned smoothly toward a point a little way along
the route, while the position is re-read from the map in a loop. Map up = screen up in the world view, so map directions are joystick directions.

Only practice mode (core/practice.py) may drive this, and only behind its own-accounts gate.
"""
from __future__ import annotations

import atexit
import heapq
import json
import logging
import math
import os
import random
import subprocess
import threading
import time
from dataclasses import dataclass
from functools import lru_cache

from pathlib import Path

import cv2
import numpy as np

from . import sabotage, vision
from .device import Device

log = logging.getLogger(__name__)

MAP_BUTTON = (1668, 52)                     # top-right, normal play
JOYSTICK = (98, 578)                        # joystick centre (see README: WASD mapping)
JOY_RADIUS = 60
GRID = 6                                    # route grid: one cell = 6x6 screen px
LOOKAHEAD = 22                              # px along the path the joystick aims at
APPROACH_PX = 30                            # within this of a console: ease off the stick
APPROACH_POWER = 0.4                        # ~1/3 walking speed (measured in Freeplay)
BLOCK_CELLS = 4                             # radius (cells) of a learned obstacle (~24 px)
BLOCK_AHEAD = 20                            # px ahead of you where the obstacle is assumed
LEARNED_BLOCKS: list[tuple[int, int]] = []  # obstacles found this match, shared by every bot

# --- what walking has taught us (kept across runs, in state/) ---------------------------------
# The map overlay draws rooms as plain shapes; the real floor is smaller (desks along walls,
# crates, consoles). So routes prefer floor bots have actually walked without bumping, and avoid
# spots they've bumped into again and again. Every successful walk adds to both.
STATE_DIR = Path(__file__).resolve().parent.parent / "state"
WALKED_PATH = STATE_DIR / "walked_floor.png"
BUMPS_PATH = STATE_DIR / "bumps.json"
UNWALKED_COST = 3.0         # route cost on floor no bot has walked yet, relative to walked floor
WALKED_WIDTH = 3            # px: thickness of a walked segment
BUMP_CELL = 20              # px: bumps are counted per cell this size
USE_BUMP_CELLS = False      # off: counts never fade, so bumps from since-fixed map errors (Admin's
                            # doorway, 2026-11-26) kept steering bots wrong. Still recorded, for diagnosis
BUMP_BLOCK_AT = 3           # bumps in one cell (over all runs) before routes keep off it
LEARN_MAX_DETOUR = 1.6      # a walk this much longer than its route isn't learned from
BUMP_COST = 3.0             # route cost there (x), and no straight shortcuts through it
USE_LEARNED = os.environ.get("MOGUS_NO_LEARNED_FLOOR", "") != "1"   # tests pin the plain map
_LEARN_LOCK = threading.Lock()
LAST_POS: dict[str, tuple[int, int]] = {}    # device serial -> latest map position read (any walk)
TEMP_BLOCKS: dict[tuple[int, int], float] = {}   # shut doors: point -> time.monotonic() it reopens
DOOR_ROOMS = {"Cafeteria", "MedBay", "Security", "Electrical", "Upper Engine", "Lower Engine", "Storage"}
DOOR_SHUT_SECONDS = 12      # Skeld doors reopen after ~10 s
DOOR_WAITS, DOOR_WAIT_STEP = 5, 2.0   # wait at most 5 x 2 s in a doorway before backing off


def at_door(pos: tuple[int, int], reach: int = 20) -> bool:
    """Near the edge of a room that has doors (where a shut door would stop you)."""
    here = room_at(*pos)
    around = {room_at(pos[0] + dx, pos[1] + dy) for dx, dy in
              ((reach, 0), (-reach, 0), (0, reach), (0, -reach))}
    rooms = (around | {here}) - {None}
    return len(around | {here}) > 1 and bool(rooms & DOOR_ROOMS)
VIEWED: list[tuple[int, int]] = []           # spots whose game view was saved (this run)
# Obstacles the map draws as floor, found by bumping into them in every benchmark and match:
STATIC_BLOCKS: list[tuple[int, int]] = [(855, 562), (900, 540), (826, 530),   # Storage: crates (bumps)
                                         (868, 491), (896, 479), (829, 432), (805, 465),   # Storage: crates and
                                         # barrels seen in Freeplay 2026-11-25
                                         # Cafeteria tables (measured in Freeplay 2026-11-25): middle
                                         # (Emergency), top-left, top-right, bottom-left, bottom-right
                                         (899, 173), (830, 110), (955, 106), (839, 239), (959, 239)]

ROOMS = {                                   # a point inside each room, on the map overlay
    "Cafeteria": (905, 132), "Weapons": (1157, 185), "O2": (1087, 290),
    "Navigation": (1360, 310), "Shields": (1157, 540), "Communications": (1020, 610),
    "Storage": (900, 595), "Admin": (1062, 385), "Electrical": (700, 490),
    "Lower Engine": (480, 540), "Security": (575, 340), "Reactor": (357, 330),
    "Upper Engine": (480, 222), "MedBay": (680, 280),
}


def on_floor(p: tuple[int, int], reach: int = 40) -> tuple[int, int]:
    """p itself if it's walkable floor, else the nearest floor pixel within `reach`."""
    m = walkable()
    x, y = p
    if 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and m[y, x]:
        return p
    y0, x0 = max(0, y - reach), max(0, x - reach)
    ys, xs = np.nonzero(m[y0:y + reach + 1, x0:x + reach + 1])
    if len(xs) == 0:
        return p
    i = int(np.argmin((xs + x0 - x) ** 2 + (ys + y0 - y) ** 2))
    return int(xs[i] + x0), int(ys[i] + y0)


# Furniture the map draws as floor, cut out of it (x0, y0, x1, y1 in map px), seen in Freeplay
FURNITURE = [
    (998, 340, 1078, 386),      # Admin: the desks and chairs along the top wall, up to the O2
                                # keypad's pocket (x 1078+), which is entered and left from below
    (940, 340, 968, 369),       # Admin's west doorway is only y 369-395 (game view 2026-11-26;
    (940, 396, 968, 470),       # the map draws it 347-402): wall above and below it
    (919, 340, 940, 369),       # the corner where Cafeteria's south hallway (x 879-919) opens east
                                # to Admin's corridor (y 369-395): the map has floor above that
                                # corridor; bots cut through it and stalled on the corner ~1 s
                                # (walk score trace, 2026-11-28)
    (993, 404, 1066, 443),      # Admin: the map table, with the card reader on its east end to x 1066;
                                # its top is at y ~398-404 in two game views (2026-11-27/28; bots
                                # stuck at y 396-410 above it) (earlier measured 2026-11-26: the
                                # walkway above it is y 385-415, and there's room on all its sides)
    (628, 207, 660, 290),       # MedBay: beds and counters along the left wall
    (711, 207, 742, 290),       # MedBay: beds and counters along the right (walkway x 661-710)
    (433, 316, 470, 327),       # the couch by the Reactor/Engines junction (bots coming down hit it)
    (945, 470, 1100, 500),      # the Storage-Shields corridor's top: its real wall is at y ~501,
                                # the map draws it 25 px higher (a bot pressed on it, stuck, 2026-11-26)
    (415, 140, 512, 203),       # Upper Engine: the engine and its railing (game view 2026-11-26:
    (415, 140, 445, 221),       # ... a bot pressed on the railing at y 205) and the align console left of it
    (411, 455, 512, 515),       # Lower Engine: the same, mirrored (railing at y ~516)
    (411, 455, 445, 533),       # ... and its align console
    (656, 434, 724, 464),       # Electrical: the row of cabinets across the middle (the way between
                                # its top and bottom halves is to their right; game views 2026-11-26)
    (690, 516, 760, 524),       # Electrical's bottom wall right of its only doorway (x 658-690): the
                                # map leaves a second opening there (game views 2026-11-27). Only the
                                # wall: the hallway below starts at y ~526 (bots stood at y 528-531
                                # and found "no route", 2026-11-28)
    (745, 434, 790, 470),       # Electrical's east wall runs diagonally from (754, 434) down to
    (730, 470, 790, 495),       # (712, 517); the map has floor east of it (bots stuck at the
    (715, 495, 790, 518),       # cabinets and in the doorway, 2026-11-27)
    (813, 455, 911, 535),       # Storage: the crate pile in the middle (an L: wide at the top ...
    (858, 535, 911, 577),       # ... narrow at the bottom; routes squeezed between the old
]                               # STATIC_BLOCKS circles and bots circled in it, 2026-11-26)


@lru_cache(maxsize=1)
def map_floor() -> np.ndarray:
    """The floor as the map overlay draws it: where icons and task markers can appear."""
    m = cv2.imread(str(vision.template_dir() / "skeld_walkable.png"), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError("templates/<set>/skeld_walkable.png is missing")
    return m > 0


@lru_cache(maxsize=1)
def walkable() -> np.ndarray:
    """Where you can actually walk: the map's floor minus FURNITURE (for routes and steering)."""
    m = map_floor().copy()
    for x0, y0, x1, y1 in FURNITURE:
        m[y0:y1 + 1, x0:x1 + 1] = False
    return m


def map_is_open(img: np.ndarray) -> bool:
    return vision.find(img, "map_close", 0.7) is not None   # 0.7: the X over Reactor's bright core scores ~0.79


@lru_cache(maxsize=1)
def _room_labels() -> tuple[np.ndarray, dict[int, str]]:
    _, lab = cv2.connectedComponents(rooms_mask().astype(np.uint8))
    return lab, {int(lab[y, x]): name for name, (x, y) in ROOMS.items() if lab[y, x]}


def room_at(x: float, y: float) -> str | None:
    """Name of the room a map point is in (by the room shapes), or None in a corridor/outside."""
    lab, names = _room_labels()
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1]):
        return None
    if lab[yi, xi] in names:
        return names[lab[yi, xi]]
    near = lab[max(0, yi - 12):yi + 13, max(0, xi - 12):xi + 13]     # icons/markers sit on edges
    ids = [i for i in np.unique(near) if i in names]
    return names[ids[0]] if len(ids) == 1 else None


# --- reading the map ---------------------------------------------------------------------
def _map_colours(img: np.ndarray):
    a = img.astype(np.int16)
    b, g, r = a[..., 0], a[..., 1], a[..., 2]
    room = (b > 200) & (g < 90) & (r < 60)
    corridor = (b > 215) & (g > 170) & (r > 150) & (b - r > 20)
    white = a.min(axis=2) > 200
    yellow = (r > 150) & (g > 120) & (b < 80)
    return room, corridor, white, yellow


@lru_cache(maxsize=1)
def rooms_mask() -> np.ndarray:
    m = cv2.imread(str(vision.template_dir() / "skeld_rooms.png"), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError("templates/<set>/skeld_rooms.png is missing")
    return m > 0


MARKER_RADIUS = 27         # task marker disc on the map, in px
# Fixed map features that pass the icon test in nearly every frame (found by scanning 127 map
# captures from all four accounts, 2026-11-25): never the icon.
FIXED_SPOTS = [(1236, 384), (1236, 516), (732, 528), (762, 444), (720, 414),
               (824, 654), (707, 390)]   # last two: "PING" text, a grey fixture by Electrical
FIXED_SPOT_RADIUS = 14
ICON_DEVIATION = 90        # colour distance from the map's own room/corridor colour (this frame)


SEARCH_HALF = 110          # px: with a last position, look this far around it first (an icon
                           # moves ~20-40 px between reads; the full map costs ~10x more)


def icon_candidates(img: np.ndarray, ring: int = 0, skip_fixed: bool = True,
                    near: tuple[int, int] | None = None) -> list[tuple[int, int, tuple[float, float, float], int]]:
    """Opaque blobs on the floor whose colour is far from the map's own room/corridor colour IN
    THIS FRAME (sabotages tint everything red, so fixed colours don't work), not white labels
    and not on a task marker: (x, y, mean BGR colour, pixel count), biggest first.
    `near`: only the SEARCH_HALF box around that point (the map colours are still judged
    from the box when it has enough of them, else from the whole frame)."""
    floor, rooms = map_floor(), rooms_mask()
    x0 = y0 = 0
    if near is not None:
        h, w = floor.shape
        x0, y0 = max(0, near[0] - SEARCH_HALF), max(0, near[1] - SEARCH_HALF)
        x1, y1 = min(w, near[0] + SEARCH_HALF), min(h, near[1] + SEARCH_HALF)
        full, img = img, img[y0:y1, x0:x1]
        floor, rooms = floor[y0:y1, x0:x1], rooms[y0:y1, x0:x1]
    a = img.astype(np.int16)
    corridors = floor & ~rooms
    where = floor if not ring else (_ring(ring)[y0:y0 + a.shape[0], x0:x0 + a.shape[1]])
    dev = np.zeros(a.shape[:2], np.float32)
    meds = {}
    for name, part in (("rooms", rooms), ("corridors", corridors)):
        if not part.any():
            continue
        if part.sum() >= 400 or near is None:
            med = np.median(a[part], axis=0)
        else:                                        # too little of it in the box: whole frame
            big = (map_floor() & rooms_mask()) if name == "rooms" else (map_floor() & ~rooms_mask())
            med = np.median(full.astype(np.int16)[big], axis=0)
        meds[name] = med
        dev[part] = np.linalg.norm(a[part] - med, axis=1)
    white = a.min(axis=2) > 190
    if ring and "corridors" in meds:                 # off the floor: judged against the corridor colour
        dev[where] = np.linalg.norm(a[where] - meds["corridors"], axis=1)
    cand = (where & (dev > ICON_DEVIATION) & ~white).astype(np.uint8)
    # Blank out every task marker's disc: its grey body isn't a map colour either, and an icon
    # standing next to a marker would otherwise merge with it into one oversized blob.
    marks = task_markers(img) if near is None else task_markers(
        full, (max(0, x0 - MARKER_RADIUS), max(0, y0 - MARKER_RADIUS),
               x0 + img.shape[1] + MARKER_RADIUS, y0 + img.shape[0] + MARKER_RADIUS))
    for m in marks:
        cv2.circle(cand, (m[0] - x0, m[1] - y0), MARKER_RADIUS, 0, -1)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(cand)
    out = []
    for i in range(1, n):
        c = (cen[i][0] + x0, cen[i][1] + y0)
        if 150 <= st[i, 4] <= 2500 and st[i, 2] <= 60 and st[i, 3] <= 60                 and (not skip_fixed or all(math.dist(c, f) > FIXED_SPOT_RADIUS for f in FIXED_SPOTS)):
            core = cv2.erode((lab == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            px = img[core] if core.sum() >= 20 else img[lab == i]
            colour = tuple(float(v) for v in np.median(px, axis=0))   # centre only: edges blend
            out.append((int(c[0]), int(c[1]), colour, int(st[i, 4])))
    return sorted(out, key=lambda c: -c[3])


ICON_COLOUR_MATCH = 60     # same account icon: mean colour within this distance
OFF_FLOOR_RING = 12        # px outside the mapped floor still searched for a known icon colour


@lru_cache(maxsize=4)
def _ring(px: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    w = map_floor().astype(np.uint8)
    return (cv2.dilate(w, k) > 0) & ~(w > 0)
ICON_COLOURS: dict[str, tuple] = {}         # learned icon colour per device serial (one match)
ICON_ANCHORS: dict[str, tuple] = {}         # the colour first learned this match: never overwritten


def own_position(img: np.ndarray, colour=None, near=None) -> tuple[int, int] | None:
    """Your own icon on the open map. Without hints: the biggest candidate. With `colour` (the
    icon's mean colour learned earlier; an account's icon colour never changes) only candidates
    of that colour count, and with `near` (last position) the closest of those wins."""
    # once the icon's colour is known the grey marker centres can't be mistaken for it, and the
    # icon itself may stand right on a marker (doing that task)
    if colour is not None and near is not None:      # fast path: just around where I was
        local = [c for c in icon_candidates(img, near=near) if same_colour(c[2], colour)]
        if local:
            x, y, col, _ = min(local, key=lambda c: math.dist(c[:2], near))
            _SEEN.last = (id(img), (x, y), col)      # icon_colour() of this frame needs no new search
            return x, y
    every = icon_candidates(img)
    cands = every
    if colour is not None:
        cands = [c for c in every if same_colour(c[2], colour)]
        if not cands and near is not None:       # colour drifted? accept one right next to us
            cands = [c for c in every if math.dist(c[:2], near) < 35]
        if not cands and near is not None:       # standing on a fixed map detail: my colour still
            cands = [c for c in icon_candidates(img, skip_fixed=False)   # counts, but only right where
                     if same_colour(c[2], colour)                         # I was (never a jump to it
                     and math.dist(c[:2], near) < 35]                    # from across the map)
        if not cands:                            # just off the mapped floor (the map is a bit tight)
            cands = [c for c in icon_candidates(img, ring=OFF_FLOOR_RING)
                     if same_colour(c[2], colour)]
    if not cands:
        return None
    if near is not None:
        x, y, _, _ = min(cands, key=lambda c: math.dist(c[:2], near))
    else:
        x, y, _, _ = cands[0]
    return x, y


def find_me(img: np.ndarray, colour, anchor, near) -> tuple[tuple[int, int] | None, tuple | None]:
    """own_position with the current colour, falling back to the match's first-learned colour
    (a sabotage's flashing tint can leave a wrong colour learned). Returns (pos, colour)."""
    pos = own_position(img, colour, near)
    if pos is None and anchor is not None and colour is not None and math.dist(colour, anchor) > 1:
        pos = own_position(img, anchor, near)
        if pos is not None:
            return pos, anchor
    return pos, colour


def same_colour(seen, mine) -> bool:
    """Is this my icon's colour? Close in plain colour, or - for a clearly coloured icon - the
    same mix of blue/green/red at another brightness (half over a dark room edge, or under a
    sabotage tint the icon reads darker or lighter). Only your own icon is on your map."""
    if math.dist(seen, mine) < ICON_COLOUR_MATCH:
        return True
    ts, tm = sum(seen), sum(mine)
    if ts < 120 or tm < 120:
        return False
    a, b = [v / ts for v in seen], [v / tm for v in mine]
    vivid = max(b) - min(b) > 0.12              # grey/white/black icons: plain colour only
    return vivid and math.dist(a, b) < 0.05 and 0.6 < ts / tm < 1.5


_SEEN = threading.local()          # (id(frame), position, colour) of the icon own_position just picked


def icon_colour(img: np.ndarray, pos: tuple[int, int]):
    """Mean colour of the icon candidate at pos (to track it in later frames), or None."""
    seen = getattr(_SEEN, "last", None)
    if seen is not None and seen[0] == id(img) and seen[1] == tuple(pos):
        return seen[2]
    for x, y, colour, _ in icon_candidates(img, near=pos):
        if math.dist((x, y), pos) < 3:
            return colour
    return None


def task_markers(img: np.ndarray, box: tuple[int, int, int, int] | None = None) -> list[tuple[int, int]]:
    """Yellow "!" markers on the open map (rooms where this account has tasks). They turn orange
    under a sabotage's red tint, so the test is "warm and much greener than blue".
    `box` (x0, y0, x1, y1): only markers in that part of the map (faster)."""
    x0, y0, x1, y1 = box if box is not None else (0, 0, img.shape[1], img.shape[0])
    a = img[y0:y1, x0:x1].astype(np.int16)
    b, g, r = a[..., 0], a[..., 1], a[..., 2]
    y = ((r > 180) & (g > 130) & (b < 80) & (g - b > 70) & map_floor()[y0:y1, x0:x1]).astype(np.uint8)
    y = cv2.dilate(y, np.ones((9, 9), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(y)
    out: list[tuple[int, int]] = []
    for i in sorted(range(1, n), key=lambda i: -st[i, 4]):
        c = (int(cen[i][0]) + x0, int(cen[i][1]) + y0)
        if st[i, 4] > 150 and all(math.dist(c, o) > 45 for o in out):   # one marker can split
            out.append(c)
    return out


# --- learned floor ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def walked_floor() -> np.ndarray | None:
    """Floor bots have walked without bumping (all runs so far), or None (nothing learned yet,
    or switched off). A snapshot at the first call: routes stay stable while a run goes on."""
    if not USE_LEARNED or not WALKED_PATH.exists():
        return None
    m = cv2.imread(str(WALKED_PATH), cv2.IMREAD_GRAYSCALE)
    if m is None or m.shape != map_floor().shape or (m > 0).sum() < 20000:
        return None
    return (m > 0) & map_floor()


def _load_bumps() -> dict[str, int]:
    try:
        return {k: int(v) for k, v in json.loads(BUMPS_PATH.read_text(encoding="utf-8")).items()}
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=1)
def bump_blocks() -> tuple[tuple[int, int], ...]:
    """Cells bumped into BUMP_BLOCK_AT times or more over all runs (a snapshot, like walked_floor)."""
    if not USE_LEARNED or not USE_BUMP_CELLS:
        return ()
    out = []
    for k, n in _load_bumps().items():
        if n >= BUMP_BLOCK_AT:
            x, y = (int(v) for v in k.split(","))
            out.append((x * BUMP_CELL + BUMP_CELL // 2, y * BUMP_CELL + BUMP_CELL // 2))
    return tuple(sorted(out))


def record_walk(trail: list[tuple[int, int]], bumps: list[tuple[int, int]], reached: bool) -> None:
    """Add a walk to what's been learned: its segments away from any bump (only walks that
    arrived: a lost or misread icon can't add floor), and its bump spots."""
    if not USE_LEARNED or (not bumps and not (reached and len(trail) > 2)):
        return
    if reached and len(trail) > 2:            # a walk that went round in circles teaches nothing
        walked = sum(math.dist(a, b) for a, b in zip(trail, trail[1:]))
        best = len(plan_route(trail[0], trail[-1], step_px=GRID)) * GRID
        if best and walked > LEARN_MAX_DETOUR * best + 60:
            reached = False
    with _LEARN_LOCK:
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            if reached and len(trail) > 2:
                m = cv2.imread(str(WALKED_PATH), cv2.IMREAD_GRAYSCALE) if WALKED_PATH.exists() else None
                if m is None or m.shape != map_floor().shape:
                    m = np.zeros(map_floor().shape, np.uint8)
                for a, b in zip(trail, trail[1:]):
                    if 0 < math.dist(a, b) < 45 and all(math.dist(a, q) > 15 and math.dist(b, q) > 15
                                                        for q in bumps):
                        cv2.line(m, tuple(a), tuple(b), 255, WALKED_WIDTH)
                cv2.imwrite(str(WALKED_PATH), m)
            if bumps:
                counts = _load_bumps()
                for x, y in bumps:
                    k = f"{int(x) // BUMP_CELL},{int(y) // BUMP_CELL}"
                    counts[k] = counts.get(k, 0) + 1
                BUMPS_PATH.write_text(json.dumps(counts, sort_keys=True), encoding="utf-8")
        except OSError as e:
            log.warning("could not save what this walk learned: %s", e)


# --- routes --------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _grid() -> tuple[np.ndarray, np.ndarray]:
    """Downscaled floor grid and a per-cell cost that is low in the middle of corridors."""
    m = walkable().astype(np.uint8)
    small = cv2.resize(m, (m.shape[1] // GRID, m.shape[0] // GRID), interpolation=cv2.INTER_AREA) > 0
    return small, _cost(small)


@lru_cache(maxsize=1)
def _walked_cells() -> np.ndarray | None:
    w = walked_floor()
    if w is None:
        return None
    small = cv2.resize(w.astype(np.uint8), (w.shape[1] // GRID, w.shape[0] // GRID),
                       interpolation=cv2.INTER_AREA) > 0
    return cv2.dilate(small.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def _cost(small: np.ndarray) -> np.ndarray:
    """Per-cell route cost: hugging walls is expensive (keep to the middle), and so is floor no
    bot has walked yet (the map's room shapes include desks and consoles along the walls)."""
    walked = _walked_cells()
    # Keep to the middle: of the walked lanes where there are any (the map draws corridors up to
    # twice their real width, so its middle can be a real wall), else of the map's floor
    lanes = small if walked is None else (small & walked)
    dist = cv2.distanceTransform(lanes.astype(np.uint8), cv2.DIST_L2, 3)
    cost = 1.0 + 25.0 / (1.0 + dist) ** 1.5
    if walked is not None:
        cost = np.where(lanes, cost, cost * UNWALKED_COST)
    for bx, by in bump_blocks():      # bumped into again and again: dearer, never forbidden
        cx, cy = bx // GRID, by // GRID                # (forbidding one in a doorway would cut
        cost[max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3] *= BUMP_COST     # the route off)
    return cost


def _nearest_floor(small: np.ndarray, c: tuple[int, int]) -> tuple[int, int] | None:
    ys, xs = np.nonzero(small)
    if len(xs) == 0:
        return None
    i = int(np.argmin((xs - c[0]) ** 2 + (ys - c[1]) ** 2))
    return int(xs[i]), int(ys[i])


SHORTCUT_LANE = 8          # px either side of walked floor a straight shortcut may use
SHORTCUT_DEEP = 18         # ... or this far from any wall (open floor)
CLEARANCE = 7              # px: a straight-line shortcut keeps the icon's centre this far from walls
# Doorways bots kept clipping when cutting the corner (benchmarks and matches): aim at the centre
DOORS: list[tuple[int, int]] = [(430, 338),   # in front of Reactor's doorway (seen: centre y 338)
                               (390, 338),   # Reactor's doorway itself (its frame is at x 386-390)
                               (484, 300),   # the corridor down to that junction, its real centre
                               (484, 335),   # the Engines/Security/Reactor junction's centre
                                             # (strict: see DOOR_THROUGH; bots cut its corner
                                             # into Security, 8 bumps on one walk 2026-11-26)
                               (897, 405),   # the neck between Storage and the corridor to Admin
                               (899, 328),   # Cafeteria's south exit: a narrow hallway (x 879-919)
                               (899, 385),   # ... where its side opening east to Admin starts (y 360-400)
                               (684, 200),   # MedBay's door (into the walkway between the beds)
                               (1160, 232),  # the passage south of Weapons (x 1138-1183): bots
                                             # hugged its west wall (3 bumps, 2026-11-26)
                               (960, 382),   # Admin's west doorway (y 369-395): bots hit the wall below it
                               (1086, 392),  # out of the O2 keypad pocket in Admin (x 1072-1093): straight
                                             # down first, not diagonally into the chairs (2026-11-28)
                               (674, 536),   # Electrical's doorway (x 658-690): bots caught its right edge
                               (1050, 534)]  # the passage down into Communications (x 1032-1068 from
                                             # y 530): bots caught its corners (7 bumps, 2026-11-26)
DOOR_RADIUS = 24
DOOR_THROUGH = {(484, 335): 10, (960, 382): 10, (1050, 534): 12, (674, 536): 10, (1086, 392): 8}   # doorways to get this close to (px) before turning off: a
                                  # four-way junction is turned in its middle (else DOOR_RADIUS)
DOOR_SLOW_PX = 40          # ease off the stick this close to a tight doorway
BRAKE_ANGLE = 50           # deg: a turn sharper than this, at speed, eases off the stick
SIGHT_MAX = 160            # px: aim no further ahead than this


@lru_cache(maxsize=1)
def clear_floor() -> np.ndarray:
    """Floor at least CLEARANCE px from any wall (where a straight line is safe to walk)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * CLEARANCE + 1, 2 * CLEARANCE + 1))
    m = walkable().astype(np.uint8)
    for b in STATIC_BLOCKS:
        cv2.circle(m, b, BLOCK_CELLS * GRID, 0, -1)
    clear = cv2.erode(m, k) > 0
    for b in bump_blocks():      # clipped there before: follow the route, don't cut across
        cv2.circle(clear.view(np.uint8), b, BUMP_CELL, 0, -1)
    walked = walked_floor()
    if walked is not None:       # along walked lanes, or well away from any wall (open floor)
        lane = np.ones((2 * SHORTCUT_LANE + 1, 2 * SHORTCUT_LANE + 1), np.uint8)
        lanes = cv2.dilate(walked.astype(np.uint8), lane) > 0
        deep = cv2.erode(m, np.ones((2 * SHORTCUT_DEEP + 1, 2 * SHORTCUT_DEEP + 1), np.uint8)) > 0
        clear &= lanes | deep
    return clear


def in_sight(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """A straight walk from a to b stays on clear floor (the first few px may be near a wall)."""
    m = clear_floor()
    d = math.dist(a, b)
    for k in range(int(min(d, CLEARANCE + 2)), int(d) + 1, 3):
        x = int(a[0] + (b[0] - a[0]) * k / d)
        y = int(a[1] + (b[1] - a[1]) * k / d)
        if not (0 <= y < m.shape[0] and 0 <= x < m.shape[1] and m[y, x]):
            return False
    return True


@lru_cache(maxsize=1)
def _wall_dist() -> np.ndarray:
    return cv2.distanceTransform(walkable().astype(np.uint8), cv2.DIST_L2, 3)


def wall_distance(p: tuple[int, int]) -> float:
    """Map px from p to the nearest wall or piece of furniture."""
    d = _wall_dist()
    x, y = int(p[0]), int(p[1])
    if 0 <= y < d.shape[0] and 0 <= x < d.shape[1]:
        return float(d[y, x])
    return 0.0


def sharp_turn(vel, want, min_speed: float = 25.0, angle: float | None = None) -> bool:
    """Moving at speed in a direction more than `angle` (default BRAKE_ANGLE) away from where we
    now want to go. At a tight doorway a gentler turn (35 deg) already counts."""
    if vel is None or math.hypot(*vel) < max(min_speed, 1e-6) or not any(want):
        return False
    cos = (vel[0] * want[0] + vel[1] * want[1]) / (math.hypot(*vel) * math.hypot(*want))
    return cos < math.cos(math.radians(BRAKE_ANGLE if angle is None else angle))


def furthest_in_sight(pos: tuple[int, int], route: list[tuple[int, int]]) -> tuple[int, int] | None:
    """The furthest route point (within SIGHT_MAX) reachable in a straight line, stopping at the
    first one out of sight so corners aren't cut, and at a tight doorway's centre (DOORS) until
    we're through it."""
    best = None
    for q in route[1:]:
        if math.dist(q, pos) > SIGHT_MAX or not in_sight(pos, q):
            break
        best = q
        door = next((dr for dr in (DOORS if FORCE_ALL_DOORS else DOOR_THROUGH)
                     if math.dist(q, dr) < DOOR_RADIUS), None)
        if door is not None and math.dist(pos, door) > DOOR_THROUGH.get(door, DOOR_RADIUS):
            return door                      # line up with the doorway first
    return best


_STEPS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]


def _shift(a: np.ndarray, dx: int, dy: int, fill: float) -> np.ndarray:
    """out[y, x] = a[y + dy, x + dx] (fill outside)."""
    out = np.full_like(a, fill)
    h, w = a.shape
    out[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] =         a[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    return out


@lru_cache(maxsize=48)
def _field(goal_cell: tuple[int, int], blocked: frozenset) -> tuple[np.ndarray, list]:
    """Cost-to-go from every floor cell to goal_cell (inf where unreachable), and each cell's
    downhill step (index into _STEPS, -1 at the goal or off the floor). Computed once per goal (and set of blocked spots) with whole-array NumPy
    relaxation, so each step of a walk just reads it: re-planning from any position is free."""
    small, cost = _grid()
    if blocked:
        small = small.copy()
        for bx, by in blocked:
            cv2.circle(small.view(np.uint8), (bx // GRID, by // GRID), BLOCK_CELLS, 0, -1)
        cost = _cost(small)
    cost = np.where(small, cost, np.inf).astype(np.float64)
    d = np.full(small.shape, np.inf)
    d[goal_cell[1], goal_cell[0]] = 0.0
    for _ in range(4000):
        before = d
        for dx, dy, w in _STEPS:     # reach a cell from its neighbour: half of each cell's cost
            d = np.minimum(d, _shift(d, dx, dy, np.inf) + w * 0.5 * (cost + _shift(cost, dx, dy, np.inf)))
        if np.array_equal(d, before):
            break
    # each cell's downhill neighbour (as a step index into _STEPS; -1: none), for following
    best = d.copy()
    step = np.full(d.shape, -1, np.int8)
    for k, (dx, dy, _) in enumerate(_STEPS):
        nb = _shift(d, dx, dy, np.inf)
        better = nb < best
        best = np.where(better, nb, best)
        step[better] = k
    return d, step.tolist()


def plan_route(start: tuple[int, int], goal: tuple[int, int], step_px: int = 45,
               blocked: list[tuple[int, int]] | None = None) -> list[tuple[int, int]]:
    """Waypoints (map px) from start to goal along the floor, about step_px apart. [] if none.
    `blocked` = map points found to be obstacles (crates, tables, players): avoided.
    Follows the goal's cost-to-go field (_field) downhill from the start."""
    small, _ = _grid()
    h, w = small.shape
    t = (goal[0] // GRID, goal[1] // GRID)
    if not (0 <= t[0] < w and 0 <= t[1] < h and small[t[1], t[0]]):
        t = _nearest_floor(small, t)
        if t is None:
            return []
    d, step = _field(t, frozenset(blocked or ()))
    s = (start[0] // GRID, start[1] // GRID)
    inside = 0 <= s[0] < w and 0 <= s[1] < h
    if not inside or not np.isfinite(d[s[1], s[0]]):
        # On real floor but with no way to the goal: the blocked spots cut this area off (MedBay
        # with its door blocked). No route: the caller then walks without the blocks. (Starting
        # from the nearest cell that has a way sent a bot into MedBay's wall toward Electrical,
        # 30 s, 2026-11-28.)
        if inside and small[s[1], s[0]] and blocked:
            return []
        ys, xs = np.nonzero(np.isfinite(d))        # icon read just off the floor: from the
        if len(xs) == 0:                           # nearest cell that has a way there, if close
            return []
        k = int(np.argmin((xs - s[0]) ** 2 + (ys - s[1]) ** 2))
        if (xs[k] - s[0]) ** 2 + (ys[k] - s[1]) ** 2 > 3 ** 2:
            return []
        s = (int(xs[k]), int(ys[k]))
    cells = [s]
    x, y = s
    while (x, y) != t and len(cells) < 2000:
        k = step[y][x]
        if k < 0:
            break
        x, y = x + _STEPS[k][0], y + _STEPS[k][1]
        cells.append((x, y))
    pts = [(x * GRID + GRID // 2, y * GRID + GRID // 2) for x, y in cells]
    out = [p for i, p in enumerate(pts) if i % max(1, step_px // GRID) == 0]
    if out[-1] != pts[-1]:
        out.append(pts[-1])
    return out


# --- moving --------------------------------------------------------------------------------
class Stick:
    """One finger held on the joystick for a whole walk, steered smoothly.

    A background thread keeps the touch down and turns it toward the latest requested
    direction at a limited rate (no snapping), so the character walks in continuous curves
    instead of stop-start steps. Commands go through one persistent `adb shell`, paced by an
    echo per command so they never queue up. Every device has its own Stick, so all accounts
    walk at the same time.
    """
    PERIOD = 0.05                      # s between joystick updates
    TURN_RATE = math.radians(300)      # deg/s the stick turns toward a new direction
    FAST_TURN = math.radians(900)      # for sidesteps and big corrections
    SHARP = math.radians(45)           # corrections bigger than this turn at FAST_TURN
    RAMP = 0.15                        # s to push the stick from centre to full on press

    def __init__(self, dev: Device):
        self.dev = dev
        self._lock = threading.Lock()
        self._target: float | None = None
        self._power = 1.0                       # how far out the stick is pushed (0-1)
        self._rate = self.TURN_RATE
        self._angle: float | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None

    # plumbing: one shell per stick, each command acknowledged before the next
    def _send(self, cmd: str) -> None:
        try:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = subprocess.Popen([self.dev.adb_exe, "-s", self.dev.serial, "shell"],
                                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._proc.stdin.write(f"{cmd}; echo k\n")
            self._proc.stdin.flush()
            self._proc.stdout.readline()
        except (OSError, ValueError, AttributeError):
            self._proc = None
            self.dev.shell(cmd)                         # fall back to one-shot adb

    @property
    def held(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def steer(self, dx: float, dy: float, fast: bool = False, power: float = 1.0) -> None:
        """Walk toward (dx, dy) (screen/map directions), pushing the stick `power` (0-1) of the
        way out. Presses the stick if it isn't held."""
        if (dx == 0 and dy == 0) or PAUSED.is_set():
            return
        with self._lock:
            self._target = math.atan2(dy, dx)
            self._rate = self.FAST_TURN if fast else self.TURN_RATE
            self._power = max(0.2, min(1.0, power))
        if not self.held:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name=f"stick-{self.dev.index}")
            self._thread.start()

    def release(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=3)
            self._thread = None

    def close(self) -> None:
        self.release()
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.kill()
            except OSError:
                pass
            self._proc = None

    def _point(self, angle: float, r: float) -> tuple[int, int]:
        return (int(round(JOYSTICK[0] + math.cos(angle) * r)),
                int(round(JOYSTICK[1] + math.sin(angle) * r)))

    def _run(self) -> None:
        with self._lock:
            self._angle = self._target
        self._send(f"input motionevent DOWN {JOYSTICK[0]} {JOYSTICK[1]}")
        start = last_t = time.monotonic()
        last_pt = None
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                dt, last_t = now - last_t, now
                with self._lock:
                    diff = (self._target - self._angle + math.pi) % (2 * math.pi) - math.pi
                    rate = self.FAST_TURN if abs(diff) > self.SHARP else self._rate
                    step = rate * dt
                    self._angle += max(-step, min(step, diff))
                    angle = self._angle
                    power = self._power
                r = JOY_RADIUS * power * min(1.0, (now - start) / self.RAMP) ** 0.5   # ease out of centre
                pt = self._point(angle, max(r, 12))
                if pt != last_pt:
                    self._send(f"input motionevent MOVE {pt[0]} {pt[1]}")
                    last_pt = pt
                self._stop.wait(max(0.0, self.PERIOD - (time.monotonic() - now)))
        except Exception:
            log.exception("%s: joystick thread failed", self.dev)
        finally:
            pt = last_pt or JOYSTICK
            try:
                self._send(f"input motionevent UP {pt[0]} {pt[1]}")
            except Exception:
                log.exception("%s: could not lift the joystick", self.dev)


_STICKS: dict[str, Stick] = {}
PAUSED = threading.Event()         # set during meetings: no stick may be pressed
_STICKS_LOCK = threading.Lock()


def stick_for(dev: Device) -> Stick:
    with _STICKS_LOCK:
        s = _STICKS.get(dev.serial)
        if s is None or s.dev is not dev:
            s = _STICKS[dev.serial] = Stick(dev)
        return s


def release(dev: Device) -> None:
    """Let go of this device's joystick, if it has one going (its walk sees the meeting next)."""
    st = _STICKS.get(getattr(dev, "serial", None))
    if st is not None:
        st.release()


def release_all(pause: bool = False) -> None:
    """Lift every held joystick (a meeting, the end of a match, Ctrl+C). pause=True also keeps
    them up until resume() (walk loops racing the meeting can't press again)."""
    if pause:
        PAUSED.set()
    with _STICKS_LOCK:
        sticks = list(_STICKS.values())
    for s in sticks:
        s.release()


atexit.register(release_all)       # never leave a character walking after the tool exits


def resume() -> None:
    PAUSED.clear()


def push_joystick(dev: Device, dx: float, dy: float, seconds: float) -> None:
    """Hold the joystick toward (dx, dy) for `seconds`, then let go."""
    n = math.hypot(dx, dy) or 1.0
    x, y = JOYSTICK[0] + dx / n * JOY_RADIUS, JOYSTICK[1] + dy / n * JOY_RADIUS
    dev.shell(f"input motionevent DOWN {JOYSTICK[0]} {JOYSTICK[1]}")
    dev.shell(f"input motionevent MOVE {int(x)} {int(y)}")
    time.sleep(seconds)
    dev.shell(f"input motionevent UP {int(x)} {int(y)}")


@dataclass
class WalkResult:
    reached: bool
    position: tuple[int, int] | None
    reason: str
    trail: list = None                       # positions read along the way


def open_map(dev: Device) -> np.ndarray | None:
    img = dev.screenshot()
    if map_is_open(img):
        return img
    if vision.find(img, "hud_notes", 0.8) is None:   # not in a match: that spot is another button
        return None
    dev.tap(*MAP_BUTTON)
    time.sleep(0.8)
    img = dev.screenshot()
    return img if map_is_open(img) else None


def close_map(dev: Device) -> None:
    m = vision.find(dev.screenshot(), "map_close", 0.7)   # same as map_is_open (Reactor's core)
    if m:
        dev.tap(*m.center)
        time.sleep(0.5)


def identify_icon(dev: Device, tries: int = 6):
    """Which candidate is MY icon? Push the joystick briefly and see which one moved THE WAY IT
    WAS PUSHED; it counts once two pushes in different directions agree on the same colour.
    (Fixed map features can wobble a few pixels between frames, but not along the push.)
    Returns (position, colour) or None. Leaves the map open."""
    directions = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    hits: list[tuple[tuple[int, int], tuple, tuple[int, int]]] = []   # (pos, colour, direction)
    for k in range(tries):
        img0 = open_map(dev)
        if img0 is None:
            return None
        before = icon_candidates(img0)
        dx, dy = directions[k % 4]
        push_joystick(dev, dx, dy, 0.35)
        time.sleep(0.15)
        img1 = dev.screenshot()
        if not map_is_open(img1):
            continue
        for x1, y1, c1, n1 in icon_candidates(img1):
            for x0, y0, c0, n0 in before:
                mx, my = x1 - x0, y1 - y0
                d = math.hypot(mx, my)
                if 6 <= d <= 60 and math.dist(c0, c1) < ICON_COLOUR_MATCH \
                        and (mx * dx + my * dy) > 0.7 * d:          # moved along the push
                    for pos, colour, way in hits:
                        if way != (dx, dy) and math.dist(colour, c1) < ICON_COLOUR_MATCH:
                            return (x1, y1), c1
                    hits.append(((x1, y1), c1, (dx, dy)))
    return None


def _save_debug(dev: Device, frames: list, why: str) -> None:
    """Keep the last map frames of a failed walk (captures/walk_debug/) for diagnosis."""
    if not frames:
        return
    out = vision.ROOT / "captures" / "walk_debug"
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for k, f in enumerate(frames):
        cv2.imwrite(str(out / f"{stamp}_{dev.index}_{why}_{k}.png"), f)


def walk_to(dev: Device, goal: tuple[int, int] | str, keep_going=lambda: True,
            step_seconds: float = 0.45, arrive_px: int = 22, timeout: float | None = None,
            events: list | None = None) -> WalkResult:
    """Walk to a map point, or to a room by name (arrived as soon as you're inside it).

    The joystick stays held for the whole walk (see Stick) and is steered toward a point
    LOOKAHEAD px along the planned route, re-planned from every position read off the map.
    `keep_going()` is checked every loop (practice mode passes its stop flag); the walk also
    ends when the map won't stay open (a meeting, a body report, the match ending).
    """
    stick = stick_for(dev)
    events = [] if events is None else events
    try:
        res = _walk(dev, stick, goal, keep_going, step_seconds, arrive_px, timeout, events)
    finally:
        stick.release()
    record_walk(res.trail or [], [tuple(p) for kind, p, _ in events if kind in ("sidestep", "back_off")],
                res.reached)
    return res


STUCK_WINDOW = 0.9          # s: moved less than STUCK_PX over this long = bumped into something
STUCK_PX = 5
SIDESTEP_SECONDS = 0.45
PREDICT_AHEAD = os.environ.get("MOGUS_PREDICT_AHEAD", "1") != "0"   # steer from where it will be
VEL_WINDOW = float(os.environ.get("MOGUS_VEL_WINDOW", "0.45"))   # s of positions the velocity is taken over (was 0.8)
FORCE_ALL_DOORS = os.environ.get("MOGUS_FORCE_ALL_DOORS", "0") != "0"   # aim at every DOORS
                            # point first (until 2026-11-28); now only the tight ones (DOOR_THROUGH):
                            # three wide junction points 20 px apart below Cafeteria made the
                            # target flip and the walk zigzag for ~2 s (walk score trace)
NARROW_PX = float(os.environ.get("MOGUS_NARROW_PX", "0"))               # closer than this to a wall (furniture included) counts as a narrow place
BRAKE_ON_TURNS = os.environ.get("MOGUS_BRAKE_ON_TURNS", "0") != "0"       # ease off at every sharp turn (was always on until 2026-11-28)
TRACE: list | None = None   # tools/walk_score.py: (s, position, steering at, eased off, velocity) per loop
LAG_EXTRA = 0.12            # s from a steer() call until the game sees the stick move
BLOCK_DETOUR = 1.5          # avoiding learned obstacles may lengthen a route this much, no more
PROGRESS_PX = 25            # net movement that counts as getting somewhere
UNSTICK_AFTER = 4.0         # s without PROGRESS_PX despite sidesteps: back off with the map closed
UNSTICK_TRIES = 3           # then give up on this goal (the caller picks another)


def _unstick(dev, stick, away: tuple[float, float], k: int) -> None:
    """Map closed, back away from what we ran into, then push to one side (alternating)."""
    stick.release()
    close_map(dev)
    time.sleep(0.2)
    _save_debug(dev, [dev.screenshot()], "backoff_view")   # the game itself: what's in the way
    bx, by = -away[0], -away[1]
    push_joystick(dev, bx, by, 0.6)
    side = 1 if k % 2 else -1
    push_joystick(dev, -by * side, bx * side, 0.5)


def _walk(dev, stick, goal, keep_going, step_seconds, arrive_px, timeout, events=None) -> WalkResult:
    events = [] if events is None else events  # ("sidestep" | "back_off", position, seconds in)
    t_start = time.monotonic()
    room = goal if isinstance(goal, str) else None
    if room is not None:
        goal = ROOMS[room]
    else:
        goal = on_floor(goal)                # a console just off the floor: stand next to it
    if timeout is None:                      # long routes get longer: ~1 s per 25 map px, min 40 s
        img = open_map(dev)
        here = own_position(img) if img is not None else None
        timeout = 40 if here is None else max(40, len(plan_route(here, goal)) * 45 / 25 + 20)
    end = time.monotonic() + timeout
    last: tuple[int, int] | None = LAST_POS.get(dev.serial)   # where the last walk left me (a
    # bot standing on a task marker is hidden under it: without this a new walk could never start)
    close_first = False                      # set if the joystick does nothing while the map is open
    ever_moved = False
    started = None                           # when the stick was first pressed
    blocked: list[tuple[int, int]] = []      # obstacles learned on this walk
    colour = ICON_COLOURS.get(dev.serial)     # this account's icon colour (learned on a first read)
    if colour is None:                       # first walk of the match: find the icon by moving it
        found = identify_icon(dev)
        if found is not None:
            colour = ICON_COLOURS[dev.serial] = found[1]
            ICON_ANCHORS.setdefault(dev.serial, found[1])
            last = LAST_POS[dev.serial] = found[0]   # (lets a spot on a fixed map detail count)
            log.info("%s: my icon is the one at %s (it moved)", dev, found[0])
    misses = 0
    hidden = 0                               # frames walked "blind" while my icon is under a marker
    flashes = 0                              # frames walked "blind" through the red alarm flash
    jump: tuple[int, int] | None = None      # a far-off reading waiting for a second opinion
    frames: list = []                        # last map frames, saved if the walk fails
    last_dir = (0.0, 0.0)
    trail: list[tuple[int, int]] = []
    history: list[tuple[float, tuple[int, int]]] = []   # (time, position) for stuck detection
    sidestep_until = 0.0
    inside_since: float | None = None
    anchor: tuple[float, tuple[int, int]] | None = None   # (time, position) of the last real progress
    unsticks = 0
    door_waits = 0
    marker_steps = 0                         # times stepped out from under a task marker
    route_left: float | None = None          # px of route left, as of the last loop
    best_left = math.inf                     # the least route left seen since the last progress
    while time.monotonic() < end:
        if not keep_going():
            return WalkResult(False, last, "stopped by the caller", trail)
        shot_at = time.monotonic()
        img = dev.screenshot()
        if not map_is_open(img):
            stick.release()                  # never hold the stick through a meeting or menu
            if not close_first:
                time.sleep(0.3)              # one odd frame (a flash) isn't a reason to stop
            img = open_map(dev)
            if img is None:
                _save_debug(dev, [dev.screenshot()], "map_wont_open")   # what was on screen
                return WalkResult(False, last, "map would not open (meeting, task or menu on screen?)", trail)
        now = time.monotonic()
        pos, colour = find_me(img, colour, ICON_ANCHORS.get(dev.serial), last)
        if pos is None and last is not None and hidden < 8 \
                and any(math.dist(last, m) < MARKER_RADIUS + 25 for m in task_markers(img)):
            pos, hidden = last, hidden + 1   # under a task marker (drawn on top): carry on
        elif pos is None and last is not None and flashes < 12 and sabotage.red_alarm(img):
            pos, flashes = last, flashes + 1  # the alarm tints the icon into the floor: carry on
        elif pos is not None:
            hidden = flashes = 0
        if pos is None:
            misses += 1
            if misses >= 4:
                # standing under a task marker's "!" (drawn over the icon): step away from it
                # and look again, before giving the walk up
                near_mark = None if last is None else next(
                    (m for m in task_markers(img) if math.dist(last, m) < MARKER_RADIUS + 30), None)
                if near_mark is not None and marker_steps < 2:
                    marker_steps += 1
                    stick.release()
                    close_map(dev)
                    away = (last[0] - near_mark[0], last[1] - near_mark[1])
                    if not any(away):
                        away = (random.uniform(-1, 1), random.uniform(-1, 1))
                    push_joystick(dev, *away, 0.5)
                    log.info("%s: my icon is under a task marker at %s; stepped away", dev, near_mark)
                    misses, hidden = 0, 0
                    continue
                stick.release()
                _save_debug(dev, frames + [img], "icon_lost")
                return WalkResult(False, last, "own icon not found on the map", trail)
            continue
        misses = 0
        if last is not None and math.dist(pos, last) > 70:      # one read can't jump that far
            if jump is None or math.dist(pos, jump) > 20:
                jump = pos
                continue                                         # misread? ask again
        jump = None
        frames = (frames + [img])[-3:]
        seen = icon_colour(img, pos)
        first = ICON_ANCHORS.setdefault(dev.serial, seen) if seen is not None else None
        if seen is not None and (colour is None or math.dist(seen, colour) >= ICON_COLOUR_MATCH)                 and math.dist(seen, first) < 2 * ICON_COLOUR_MATCH:
            colour = seen                         # re-learn, but never drift far from the anchor
            ICON_COLOURS[dev.serial] = colour
        trail.append(pos)
        # a room counts once you're well inside it: near its middle, or a second past the door
        inside = room is not None and room_at(*pos) == room
        inside_since = (inside_since or now) if inside else None
        if math.dist(pos, goal) <= arrive_px or (inside and (math.dist(pos, goal) < 60
                                                             or now - inside_since >= 1.0)):
            stick.release()
            return WalkResult(True, pos, "arrived", trail)
        if last is not None and math.dist(pos, last) >= 3:
            ever_moved = True
        last = LAST_POS[dev.serial] = pos
        history = [h for h in history if now - h[0] <= STUCK_WINDOW + 0.6] + [(now, pos)]

        # sidesteps haven't helped: properly back off, and in the end give this goal up.
        # Progress = the route left getting shorter (moving in circles round a crate pile isn't)
        left = route_left if route_left is not None else math.inf
        if left > best_left + 60 and left != math.inf:
            best_left = left                     # the route switched to a longer way: judge from it
        if anchor is None or flashes or left <= best_left - PROGRESS_PX:      # blind: not stuck
            anchor, best_left = (now, pos), min(best_left, left)
        elif started is not None and now - anchor[0] > UNSTICK_AFTER and door_waits < DOOR_WAITS                 and at_door(pos):
            # stuck in a doorway of a room with doors: the Impostor probably shut it (~10 s).
            # Mark it blocked for everyone for a while (routes use another door) and wait a bit.
            door_waits += 1
            n = math.hypot(*last_dir) or 1.0
            ahead = (int(pos[0] + last_dir[0] / n * BLOCK_AHEAD), int(pos[1] + last_dir[1] / n * BLOCK_AHEAD))
            TEMP_BLOCKS[ahead] = now + DOOR_SHUT_SECONDS
            events.append(("door_wait", pos, round(now - t_start, 1)))
            log.info("%s: blocked in a doorway at %s (a shut door?); waiting (%d/%d)", dev, pos,
                     door_waits, DOOR_WAITS)
            stick.release()
            time.sleep(DOOR_WAIT_STEP)
            anchor, sidestep_until = None, 0.0
            history.clear()
            continue
        elif started is not None and now - anchor[0] > UNSTICK_AFTER:
            if unsticks >= UNSTICK_TRIES:
                stick.release()
                _save_debug(dev, frames, "stuck")
                if trail and max(math.dist(trail[0], p) for p in trail) < 6:
                    # pushed and backed off, yet "my icon" never moved: it's not my icon
                    ICON_COLOURS.pop(dev.serial, None)
                    ICON_ANCHORS.pop(dev.serial, None)
                    LAST_POS.pop(dev.serial, None)      # it pointed at that icon too
                    log.warning("%s: icon at %s never moved; will find my icon again", dev, pos)
                return WalkResult(False, pos, f"stuck at {pos[0]},{pos[1]}", trail)
            unsticks += 1
            best_left = math.inf                 # judge progress afresh after backing off
            events.append(("back_off", pos, round(now - t_start, 1)))
            log.info("%s: stuck at %s for %.0fs; backing off (%d/%d)", dev, pos,
                     now - anchor[0], unsticks, UNSTICK_TRIES)
            _unstick(dev, stick, last_dir if any(last_dir) else (random.uniform(-1, 1), 1), unsticks)
            anchor, sidestep_until = None, 0.0
            history.clear()
            continue

        # stuck: held for a while and hardly moved over the last STUCK_WINDOW seconds
        old = [p for t, p in history if now - t >= STUCK_WINDOW]
        stuck = bool(started is not None and now - started > STUCK_WINDOW and hidden == 0 and flashes == 0
                     and old and math.dist(old[-1], pos) < STUCK_PX and now >= sidestep_until)
        if stuck and not ever_moved and not close_first and now - started > 3:
            close_first = True                # the joystick does nothing while the map is open
            log.info("%s: not moving at all with the map open; closing it to walk", dev)
        if stuck and ever_moved:              # bumped into something: remember it
            n = math.hypot(*last_dir) or 1.0
            spot = (int(pos[0] + last_dir[0] / n * BLOCK_AHEAD), int(pos[1] + last_dir[1] / n * BLOCK_AHEAD))
            blocked.append(spot)
            LEARNED_BLOCKS.append(spot)
            history.clear()

        if now < sidestep_until:
            continue                          # let the sidestep play out
        # learned spots, but never one we're standing on (a player who has since moved, say)
        for b in [b for b, until in TEMP_BLOCKS.items() if until < now]:
            TEMP_BLOCKS.pop(b, None)                 # a shut door has opened again
        # (the same list all walk long, so the goal's route field is built once and reused; if
        # I'm standing in a blocked spot, plan_route starts from the nearest cell out of it)
        avoid = sorted(b for b in set(blocked) | set(LEARNED_BLOCKS) | set(STATIC_BLOCKS) | set(TEMP_BLOCKS)
                       if math.dist(b, goal) > 30)
        plain = plan_route(pos, goal, step_px=GRID)                               # dense: every cell
        route = plan_route(pos, goal, step_px=GRID, blocked=avoid) if avoid else plain
        if not route or len(route) > BLOCK_DETOUR * len(plain) + 10:
            # boxed in, or the spots close a passage (a bump there was a clipped corner, not an
            # obstacle): going the long way round the map costs far more than one more bump
            route, avoid = plain, []
        if len(route) < 2:
            stick.release()
            return WalkResult(False, pos, "no route on the map", trail)
        route_left = len(route) * GRID
        # The frame is a few tenths of a second old by the time the stick turns: steer from where
        # the character will be by then (current velocity x that delay), or it overshoots doors.
        recent = [(t, p) for t, p in history if now - t <= VEL_WINDOW]
        vel = None
        if PREDICT_AHEAD and stick.held and len(recent) >= 2 and recent[-1][0] - recent[0][0] > 0.2:
            (t0, p0), (t1, p1) = recent[0], recent[-1]
            lag = time.monotonic() - shot_at + LAG_EXTRA
            vx, vy = (p1[0] - p0[0]) / (t1 - t0), (p1[1] - p0[1]) / (t1 - t0)
            vel = (vx, vy)
            ahead = (int(pos[0] + vx * lag), int(pos[1] + vy * lag))
            if 0 <= ahead[1] < walkable().shape[0] and 0 <= ahead[0] < walkable().shape[1]                     and walkable()[ahead[1], ahead[0]]:
                route = plan_route(ahead, goal, step_px=GRID, blocked=avoid or None) or route
                pos_for_steer = ahead
            else:
                pos_for_steer = pos
        else:
            pos_for_steer = pos
        # steer at the furthest route point in a clear straight line (straight across rooms, no
        # staircase weaving); at least LOOKAHEAD px along the path, so corners are still followed
        nxt = next((q for q in route[1:] if math.dist(q, pos_for_steer) >= LOOKAHEAD), route[-1])
        far = furthest_in_sight(pos_for_steer, route)
        if far is not None and math.dist(far, pos_for_steer) > math.dist(nxt, pos_for_steer):
            nxt = far
        dx, dy = nxt[0] - pos_for_steer[0], nxt[1] - pos_for_steer[1]
        fast = False
        if stuck and ever_moved:              # sidestep briefly, then the route takes over again
            side = random.choice((-1, 1))
            dx, dy = -dy * side + 0.3 * dx, dx * side + 0.3 * dy
            sidestep_until, fast = now + SIDESTEP_SECONDS, True
            again = any(kind == "sidestep" and math.dist(p, pos) < 25 for kind, p, _ in events)
            events.append(("sidestep", pos, round(now - t_start, 1)))
            if again and not any(math.dist(p, pos) < 25 for p in VIEWED):
                VIEWED.append(pos)                # the same spot twice: keep a look at the game
                                                  # (once per spot per run: it costs ~1.5 s)
                stick.release()
                close_map(dev)
                time.sleep(0.3)
                _save_debug(dev, [dev.screenshot()], f"sidestep_view_{pos[0]}_{pos[1]}")
                continue                          # the next loop opens the map again
        last_dir = (dx, dy)
        if started is None:
            started = now
        if close_first:                       # fallback: the map blocks the stick, short holds
            stick.release()
            close_map(dev)
            push_joystick(dev, dx, dy, step_seconds)
            continue
        # ease off instead of overshooting: the last stretch to a console (a point, not a room),
        # a tight doorway, and any sharp turn while moving fast (worse at 1.5x player speed)
        # (Not at every turn: characters have no momentum, turning is instant, and easing off at
        # each change of direction left walks at 40% power over half the time: walk score 52,
        # tools/walk_score.py 2026-11-28. Overshoot comes from lag, which steering from where
        # the character will be already allows for.)
        tight_door = any(math.dist(pos, dr) < DOOR_SLOW_PX for dr in DOOR_THROUGH)   # wide ones: no
        # a turn in a narrow place (Admin's walkway between the chairs and the table, ~18 px):
        # at full power the lag carries it onto the table's corner (walk score traces, 2026-11-28)
        narrow = wall_distance(pos) < NARROW_PX
        slow = (room is None and math.dist(pos, goal) < APPROACH_PX) \
            or (tight_door and sharp_turn(vel, (dx, dy), 0, 35)) \
            or (narrow and sharp_turn(vel, (dx, dy), 0, 30)) \
            or (BRAKE_ON_TURNS and sharp_turn(vel, (dx, dy)))
        stick.steer(dx, dy, fast=fast, power=APPROACH_POWER if slow else 1.0)
        if TRACE is not None:
            TRACE.append((round(now - t_start, 3), pos, nxt, bool(slow), vel))
    stick.release()
    _save_debug(dev, frames, "timeout")
    return WalkResult(False, last, "timed out", trail)
