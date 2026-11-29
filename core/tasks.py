"""Doing real tasks (crewmate AI): find the task, walk up to it, open it, solve its mini-game.

Finding it: the map's "!" marker says which room; in the room, an assigned task's console has a
yellow outline on screen. The bot steers toward the outline until USE lights up, presses it, and
the screen that opens says which task it is (one handler per task in SOLVERS).
"""
from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from . import vision

log = logging.getLogger(__name__)

LAST_FAIL: dict[str, str] = {}    # serial -> why its last do_task walk failed
CLOSE_ENOUGH = 45                 # map px from a task's marker: near enough to look for its outline
# Task markers whose map point can't be reached in the game (furniture the floor map doesn't
# have): walk to where the console is used from instead. Matched within 30 map px (the marker
# shifts ~20 px with which Electrical tasks are on the list).
STAND_AT = {
    (720, 390): (768, 400),       # Electrical: Fix Wiring (marker on the label; bots stall at
                                  # the top-right corner, with the panel on screen)
    (428, 206): (452, 224),       # Upper Engine: Align Engine Output (the console stack is used
    (428, 510): (452, 538),       # from in front, below the railing); Lower Engine: the same
    (1065, 417): (1082, 424),     # Admin: Swipe Card (the reader is on the table's east end: walks
                                  # to the marker pushed into the table, 35-44 s per swipe 2026-11-27)
}
ARRIVE_PX = 35                    # stop this short of a task marker: right on it, the "!" covers my own icon
SCREEN_CENTRE = (859, 340)        # the player, on screen
PX_PER_MAP = 4.3                  # screen px per map px (measured 2026-11-25)
USE_BUTTON = (1627, 617)
OUTLINE_MIN_HUE = 24              # outline yellow ~28 (OpenCV hue), railing orange ~17-21


def outlines(img: np.ndarray) -> list[tuple[tuple[int, int], int]]:
    """Yellow outlines of assigned tasks' consoles on screen: (centre, size), biggest first.
    Their colour shifts with the lighting, so the shape decides: a hollow frame (little fill, an
    empty middle), not a filled sign or a cable."""
    a = img.astype(np.int16)
    b, g, r = a[..., 0], a[..., 1], a[..., 2]
    m = ((g > 120) & (r > 140) & (np.abs(r - g) < 60) & (b < 100) & (r - b > 90)).astype(np.uint8)
    m[:230, :520] = 0                 # task list
    m[:110, 1420:] = 0                # top-right buttons
    m[540:, 1440:] = 0                # USE / REPORT
    m[480:, :200] = 0                 # joystick
    raw = m.copy()
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 150 or w < 15 or h < 15:
            continue
        blob = lab[y:y + h, x:x + w] == i
        middle = blob[h // 4:h - h // 4, w // 4:w - w // 4]
        if area / (w * h) >= 0.45 or middle.mean() >= 0.3:
            continue
        px = img[y:y + h, x:x + w][blob & (raw[y:y + h, x:x + w] > 0)]
        hue = np.median(cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV)[:, 0, 0])
        if hue >= OUTLINE_MIN_HUE:        # orange railings are a frame too, but redder (hue ~17-21)
            out.append(((int(cen[i][0]), int(cen[i][1])), int(area)))
    return sorted(out, key=lambda o: -o[1])


def use_lit(img: np.ndarray) -> bool:
    """USE is lit (something usable in reach). The template also matches the dimmed button
    (~0.86), so count its white pixels: ~470 lit, none dim."""
    m = vision.find(img, "hud_use", 0.75)
    if m is None:
        return False
    box = img[m.y:m.y + m.h, m.x:m.x + m.w]
    return int((box.min(axis=2) > 200).sum()) > 150


NUDGES = ((0, 1), (-1, 0), (0, -1), (1, 0))


USE_REACH = 190                  # screen px from the player: an outline this close is the one USE is for


def _off_centre(p: tuple[int, int]) -> float:
    return ((p[0] - SCREEN_CENTRE[0]) ** 2 + (p[1] - SCREEN_CENTRE[1]) ** 2) ** 0.5


def approach(dev, tries: int = 16, prefer: tuple[int, int] | None = None) -> bool:
    """Map closed, in the task's room: steer toward the nearest yellow outline until USE lights.
    An outline that pushing gets no closer to (behind a railing or a wall) is dropped for the
    next one. Being stuck means not moving, so the dropped one stays at the same screen spot."""
    from . import walk
    dropped: list[tuple[int, int]] = []
    target, best, stuck, nudges = None, None, 0, 0
    for _ in range(tries):
        img = dev.screenshot()
        found = [o for o in outlines(img)
                 if all(abs(o[0][0] - x) + abs(o[0][1] - y) > 60 for x, y in dropped)]
        # USE also lights for things that aren't tasks (Admin's map table, Security's cameras):
        # it counts only with an outline (or none visible: hidden behind me) close to the player
        if use_lit(img) and (not found or min(_off_centre(o[0]) for o in found) < USE_REACH):
            return True
        if not found:
            # a small console can hide behind the player: step around a little to uncover it
            if nudges >= len(NUDGES):
                return False
            walk.push_joystick(dev, *NUDGES[nudges], 0.15)
            nudges += 1
            time.sleep(0.25)
            continue
        # Two consoles in one room (Reactor: Start Reactor beside Unlock Manifolds): head for the
        # one nearest where the task's marker is on screen, not just the nearest outline
        aim = SCREEN_CENTRE if prefer is None or target is not None else prefer
        if target is not None:
            aim = target
        (x, y), _ = min(found, key=lambda o: (o[0][0] - aim[0]) ** 2 + (o[0][1] - aim[1]) ** 2)
        dx, dy = x - SCREEN_CENTRE[0], y - SCREEN_CENTRE[1]
        dist = (dx * dx + dy * dy) ** 0.5
        if target is not None and abs(x - target[0]) + abs(y - target[1]) < 60 + (best or 0) / 3:
            stuck = stuck + 1 if dist > best - 8 else 0
            best = min(best, dist)
            if stuck >= 2:
                log.info("%s: can't get closer to the outline at %s; trying another", dev, (x, y))
                dropped.append((x, y))
                target, best, stuck = None, None, 0
                continue
        else:
            best, stuck = dist, 0
        target = (x, y)
        walk.push_joystick(dev, dx, dy, min(0.8, max(0.12, dist / PX_PER_MAP / 70)))
        time.sleep(0.25)
    return use_lit(dev.screenshot())


# --- the task list ---------------------------------------------------------------------------
TASK_LIST = (20, 75, 480, 260)    # x, y, w, h (same panel as the sabotage lines)
LINE_TOP, LINE_PITCH, LINE_H, MAX_LINES = 80, 24.8, 26, 9   # the list's lines are evenly spaced

_DIVERT_TO = ("Upper Engine", "Lower Engine", "Security", "Navigation", "Shields", "Weapons",
              "Communications", "O2")
# Every line The Skeld's task list can show: OCR'd lines are snapped to the closest one
SKELD_TASKS = sorted({
    *[f"Admin: {t}" for t in ("Swipe Card", "Fix Wiring", "Upload Data")],
    *[f"Cafeteria: {t}" for t in ("Fix Wiring", "Empty Garbage", "Download Data")],
    *[f"Communications: {t}" for t in ("Download Data", "Accept Diverted Power")],
    *[f"Electrical: {t}" for t in ("Fix Wiring", "Calibrate Distributor", "Download Data")],
    *[f"Electrical: Divert Power to {r}" for r in _DIVERT_TO],
    *[f"{e}: {t}" for e in ("Upper Engine", "Lower Engine")
      for t in ("Fuel Engines", "Align Engine Output", "Accept Diverted Power")],
    *[f"MedBay: {t}" for t in ("Submit Scan", "Inspect Sample")],
    *[f"Navigation: {t}" for t in ("Chart Course", "Stabilize Steering", "Download Data",
                                    "Fix Wiring", "Accept Diverted Power", "Fuel Engines")],
    *[f"O2: {t}" for t in ("Clean O2 Filter", "Empty Chute", "Accept Diverted Power")],
    *[f"Reactor: {t}" for t in ("Start Reactor", "Unlock Manifolds")],
    *[f"Security: {t}" for t in ("Fix Wiring", "Accept Diverted Power")],
    *[f"Shields: {t}" for t in ("Prime Shields", "Accept Diverted Power")],
    *[f"Storage: {t}" for t in ("Fuel Engines", "Empty Garbage", "Fix Wiring")],
    *[f"Weapons: {t}" for t in ("Clear Asteroids", "Download Data", "Accept Diverted Power")],
    # Clean Vent, wherever there's a vent (without it, "Electrical: Clean Vent" was read as
    # "Electrical: Fix Wiring" and a bot opened the vent, 2026-11-26)
    *[f"{r}: Clean Vent" for r in ("Admin", "Cafeteria", "Electrical", "Lower Engine", "Upper Engine",
                                   "MedBay", "Navigation", "Reactor", "Security", "Shields", "Weapons",
                                   "Hallway")],
})
LETTER_KERNELS = (5, 7)
MIN_MATCH = 0.6                   # difflib ratio to accept a snapped line


def _letters(seg: np.ndarray, k: int = 5) -> np.ndarray:
    """The list's letters: bright fill within k//2 px of their near-black outline. Works on any
    background (the list is see-through), where a plain brightness threshold doesn't. A wider
    k fills thicker strokes (seen in matches), a narrower one keeps busy backgrounds out."""
    v = seg.max(axis=2)
    lo = cv2.erode(v, np.ones((k, k), np.uint8)).astype(np.int16)
    return (v.astype(np.int16) - lo > 80) & (lo < 75) & (v > 110)


def read_tasks(img: np.ndarray) -> list[dict]:
    """The task list's lines: room, task, step and state ('todo' white, 'doing' yellow, 'done'
    green). Lines that aren't a Skeld task (sabotages, role hints) are skipped. Lines are cut
    at the fixed pitch; OCR is rough on a busy background, so each is snapped to SKELD_TASKS."""
    import difflib
    import re
    import pytesseract
    x, w = TASK_LIST[0], TASK_LIST[2]
    out, blank = [], 0
    for i in range(MAX_LINES):
        top = int(LINE_TOP + i * LINE_PITCH)
        seg = img[top:top + LINE_H, x:x + w - 30]
        fill = _letters(seg)
        if fill.sum() < 40:
            blank += 1
            if blank >= 2:
                break
            continue
        blank = 0
        best, score, t = None, 0.0, ""
        for k in LETTER_KERNELS:                     # the second only if the first is unsure
            f = fill if k == LETTER_KERNELS[0] else _letters(seg, k)
            bw = 255 - cv2.resize(f.astype(np.uint8) * 255, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            tk = pytesseract.image_to_string(bw, config="--psm 7").strip()
            name = re.sub(r"\s*\(.*$", "", tk).lower()
            cand = max(SKELD_TASKS, key=lambda c: difflib.SequenceMatcher(None, c.lower(), name).ratio())
            sc = difflib.SequenceMatcher(None, cand.lower(), name).ratio()
            if sc > score:
                best, score, t = cand, sc, tk
            if score >= 0.85:
                break
        if score < MIN_MATCH:
            continue
        step = re.search(r"\((\d)/(\d)\)", t)
        px = seg[fill].astype(np.int16)
        b_, g, r = px[:, 0], px[:, 1], px[:, 2]
        yellow = int(((r > 150) & (g > 150) & (b_ < 90)).sum())
        green = int(((g > 100) & (r < 90) & (b_ < 90)).sum())
        state = "done" if green > yellow and green > len(px) // 4 else \
            "doing" if yellow > len(px) // 4 else "todo"
        room, task = best.split(": ", 1)
        out.append({"room": room, "task": task, "state": state,
                    "step": (int(step.group(1)), int(step.group(2))) if step else None})
    return out


# --- solving ---------------------------------------------------------------------------------
def solve_data(dev) -> bool:
    """Download / Upload Data: press the button, wait for the transfer (~9 s)."""
    img = dev.screenshot()
    m = vision.find(img, "task_download") or vision.find(img, "task_upload")
    if m is None:
        return False
    dev.tap(*m.center)
    end = time.monotonic() + 20
    while time.monotonic() < end and vision.find(dev.screenshot(), "task_data_frame"):
        time.sleep(0.7)
    return vision.find(dev.screenshot(), "task_data_frame") is None


DIVERT_X, DIVERT_HANDLE_Y, DIVERT_TOP_Y = (646, 706, 767, 828, 889, 949, 1010, 1071), 493, 425


def solve_divert(dev) -> bool:
    """Divert Power (Electrical): the slider for the room to power is drawn brighter than the
    rest; drag it to the top."""
    img = dev.screenshot()
    bright = [img[DIVERT_HANDLE_Y - 13:DIVERT_HANDLE_Y + 13, x - 18:x + 18].astype(int).sum(axis=2).mean()
              for x in DIVERT_X]
    x = DIVERT_X[int(np.argmax(bright))]
    dev.swipe(x, DIVERT_HANDLE_Y, x, DIVERT_TOP_Y, 400)
    time.sleep(1.2)
    return vision.find(dev.screenshot(), "task_divert") is None


ALIGN_AREA = (985, 80, 1125, 600)   # x0, y0, x1, y1: the arc the arrow slides along
ALIGN_TARGET = (1040, 340)            # the arc's middle: the engine level with the centre line


def align_handle(img: np.ndarray) -> tuple[int, int] | None:
    """The Align Engine Output arrow on the arc: light grey with a lavender tint (the panel
    behind it is neutral grey)."""
    x0, y0, x1, y1 = ALIGN_AREA
    a = img[y0:y1, x0:x1].astype(np.int16)
    m = ((a.min(axis=2) > 110) & (a[..., 0] - a[..., 2] >= 8) & (a[..., 0] - a[..., 2] <= 30)).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 300:
        return None
    return int(cen[i][0]) + x0, int(cen[i][1]) + y0


def solve_align(dev) -> bool:
    """Align Engine Output (either engine): drag the arrow to the middle of its arc."""
    h = align_handle(dev.screenshot())
    if h is None:
        return False
    dev.swipe(h[0], h[1], *ALIGN_TARGET, 700)
    time.sleep(1.6)
    return vision.find(dev.screenshot(), "task_align") is None


ACCEPT_SWITCH = (858, 342)


def solve_accept(dev) -> bool:
    """Accept Diverted Power: flip the switch in the middle of the panel."""
    dev.tap(*ACCEPT_SWITCH)
    time.sleep(1.6)
    return vision.find(dev.screenshot(), "task_accept_power") is None


SWIPE_WALLET_CARD = (735, 520)
SWIPE_FROM, SWIPE_TO, SWIPE_MS = (600, 270), (1400, 270), 700   # 1100 ms reads "too slow"


def solve_swipe(dev) -> bool:
    """Swipe Card (Admin): take the card out of the wallet, swipe it across the reader at a
    steady speed. The reader can still say "too fast/slow": try again, a little slower/faster."""
    dev.tap(*SWIPE_WALLET_CARD)
    time.sleep(1.0)
    for ms in (SWIPE_MS, SWIPE_MS - 120, SWIPE_MS + 150):
        dev.swipe(*SWIPE_FROM, *SWIPE_TO, ms)
        time.sleep(1.8)
        if vision.find(dev.screenshot(), "task_swipe") is None:
            return True
    return False


WIRE_Y = (170, 287, 404, 520)                 # the four wire ends, both sides
WIRE_LEFT_X, WIRE_RIGHT_X = 587, 1136         # where to sample each end's colour
WIRE_FROM_X, WIRE_TO_X = 630, 1075            # drag from the left end to the right end


def wire_colours(img: np.ndarray, x: int) -> list[np.ndarray]:
    return [img[y - 6:y + 7, x - 5:x + 5].reshape(-1, 3).astype(float).mean(axis=0) for y in WIRE_Y]


def solve_wiring(dev) -> bool:
    """Fix Wiring (one panel of three): drag each left wire to the right end of the same colour
    (red, blue, yellow, pink; the colours are vivid, so the nearest colour is the match)."""
    img = dev.screenshot()
    left, right = wire_colours(img, WIRE_LEFT_X), wire_colours(img, WIRE_RIGHT_X)
    for i, c in enumerate(left):
        j = int(np.argmin([np.linalg.norm(c - r) for r in right]))
        dev.swipe(WIRE_FROM_X, WIRE_Y[i], WIRE_TO_X, WIRE_Y[j], 350)
        time.sleep(0.3)
    time.sleep(1.4)
    return vision.find(dev.screenshot(), "task_wiring") is None


def _closed(dev, template: str, wait: float = 1.4) -> bool:
    time.sleep(wait)
    return vision.find(dev.screenshot(), template) is None


# --- Unlock Manifolds (Reactor): press 1 to 10 in order (a wrong press starts it over) ----------
MANIFOLD_CELLS = [(x, y) for y in (290, 388) for x in (666, 762, 858, 954, 1050)]


def _digit_templates() -> dict[int, np.ndarray]:
    d = vision.template_dir() / "manifold_digits"
    return {n: cv2.imread(str(d / f"{n}.png"), cv2.IMREAD_GRAYSCALE) for n in range(1, 11)}


def manifold_order(img: np.ndarray) -> list[tuple[int, int]] | None:
    """The ten buttons' centres in the order 1..10, read by matching each button's digit
    (taken from a Freeplay screenshot, 2026-11-27). None if the reading isn't one-to-one."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    temps = _digit_templates()
    scores = np.zeros((len(MANIFOLD_CELLS), 10))
    for i, (x, y) in enumerate(MANIFOLD_CELLS):
        cell = g[y - 42:y + 42, x - 40:x + 40]
        for n, t in temps.items():
            scores[i, n - 1] = cv2.matchTemplate(cell, t, cv2.TM_CCOEFF_NORMED).max()
    pos: dict[int, tuple[int, int]] = {}
    for _ in range(10):                            # best pairs first
        i, n = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[i, n] < 0.5:
            return None
        pos[n + 1] = MANIFOLD_CELLS[i]
        scores[i, :] = -1
        scores[:, n] = -1
    return [pos[n] for n in range(1, 11)]


def solve_manifolds(dev) -> bool:
    for _ in range(2):
        order = manifold_order(dev.screenshot())
        if order is None:
            return False
        for x, y in order:
            dev.tap(x, y)
            time.sleep(0.25)
        if _closed(dev, "task_manifolds"):
            return True
    return False


# --- Prime Shields: tap the red hexagons (tapping a white one turns it red) ---------------------
SHIELD_HEXES = ((858, 180), (712, 258), (985, 258), (858, 338), (712, 418), (998, 420), (858, 498))


def red_hexes(img: np.ndarray) -> list[tuple[int, int]]:
    out = []
    for x, y in SHIELD_HEXES:
        b, g, r = img[y - 8:y + 8, x - 8:x + 8].reshape(-1, 3).astype(float).mean(axis=0)
        if r - g > 80 and r - b > 60:
            out.append((x, y))
    return out


def solve_shields(dev) -> bool:
    for _ in range(2):
        for x, y in red_hexes(dev.screenshot()):
            dev.tap(x, y)
            time.sleep(0.2)
        if _closed(dev, "task_shields"):
            return True
    return False


# --- Stabilize Steering: put the crosshair on the centre -----------------------------------------
STEER_CENTRE = (858, 338)
STEER_BOX = (610, 90, 1110, 590)       # the round screen


def steering_target(img: np.ndarray) -> tuple[int, int] | None:
    """The crosshair: the one long white vertical and horizontal line on the round screen."""
    x0, y0, x1, y1 = STEER_BOX
    w = img[y0:y1, x0:x1].min(axis=2) > 220
    cols, rows = w.sum(axis=0), w.sum(axis=1)
    if cols.max() < 250 or rows.max() < 250:
        return None
    return int(np.argmax(cols)) + x0, int(np.argmax(rows)) + y0


def solve_steering(dev) -> bool:
    dev.tap(*STEER_CENTRE)
    if _closed(dev, "task_steering", 1.2):
        return True
    t = steering_target(dev.screenshot())
    if t is not None:
        dev.drag(*t, *STEER_CENTRE, steps=8, hold=0.4)
    return _closed(dev, "task_steering")


# --- Empty Garbage / Empty Chute: pull the lever down and hold it until the bin is empty --------
LEVER_TOP, LEVER_BOTTOM = (1055, 265), (1055, 560)


def solve_lever(dev) -> bool:
    for hold in (3.5, 5.0):
        dev.drag(*LEVER_TOP, *LEVER_BOTTOM, steps=6, hold=hold)
        if _closed(dev, "task_lever"):
            return True
    return False


# --- Submit Scan (MedBay): stand still on the scanner until the scan is done (~10 s) -----------
def solve_scan(dev) -> bool:
    end = time.monotonic() + 16
    while time.monotonic() < end:
        if vision.find(dev.screenshot(), "task_scan") is None:
            return True
        time.sleep(1.0)
    return False


# --- Fuel Engines: hold the button until the can (Storage) or the engine is full (~3 s) ---------
FUEL_BUTTON = (1176, 550)


def solve_fuel(dev) -> bool:
    for hold in (4.5, 3.0):
        dev.drag(*FUEL_BUTTON, *FUEL_BUTTON, steps=1, hold=hold)
        if _closed(dev, "task_fuel"):
            return True
    return False


# --- helpers for the harder mini-games ----------------------------------------------------------
WAIT_UNTIL: dict[tuple[str, str], float] = {}   # (serial, task) -> don't come back before (Inspect Sample)


def _debug(dev, name: str, img) -> None:
    """Keep a frame of a harder mini-game that didn't work (captures/tasks_failed/)."""
    from pathlib import Path
    out = Path(__file__).resolve().parent.parent / "captures" / "tasks_failed"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{time.strftime('%Y%m%d-%H%M%S')}_{dev.index}_{name}.png"), img)


def _path_drag(dev, points: list[tuple[int, int]], steps: int = 6, pause: float = 0.0,
               hold: float = 0.0) -> None:
    """One finger down at the first point, through every point in turn, up at the last."""
    (x, y), rest = points[0], points[1:]
    dev.shell(f"input motionevent DOWN {int(x)} {int(y)}")
    for nx, ny in rest:
        for i in range(1, steps + 1):
            dev.shell(f"input motionevent MOVE {int(x + (nx - x) * i / steps)} {int(y + (ny - y) * i / steps)}")
        x, y = nx, ny
        if pause:
            time.sleep(pause)
    time.sleep(hold)
    dev.shell(f"input motionevent UP {int(x)} {int(y)}")


def _blobs(mask: np.ndarray, min_area: int) -> list[tuple[tuple[int, int], int]]:
    n, _, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [((int(cen[i][0]), int(cen[i][1])), int(st[i, 4])) for i in range(1, n) if st[i, 4] >= min_area]


# --- Chart Course (Navigation): drag the ship through the waypoints, left to right ---------------
CHART_BOX = (545, 160, 1175, 520)


def chart_points(img: np.ndarray) -> list[tuple[int, int]]:
    """The ship and the waypoints (white sparkle rings; stars are specks): left to right."""
    x0, y0, x1, y1 = CHART_BOX
    m = (img[y0:y1, x0:x1].min(axis=2) > 215).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    return sorted((cx + x0, cy + y0) for (cx, cy), _ in _blobs(m, 3000))


def solve_chart(dev) -> bool:
    img = dev.screenshot()
    pts = chart_points(img)
    if len(pts) < 3:
        _debug(dev, "chart_points", img)
        return False
    # the ship trails the finger: slowly, a pause at each waypoint, a hold at the end (a fast
    # drag left it short of the last one, 2026-11-28)
    _path_drag(dev, pts, steps=14, pause=0.3, hold=0.6)
    if _closed(dev, "task_chart", 1.5):
        return True
    _debug(dev, "chart_after", dev.screenshot())
    return False


# --- Clean O2 Filter: drag every leaf into the vent on the left ----------------------------------
O2_BOX = (695, 62, 1135, 615)
O2_VENT = (615, 340)


def leaves(img: np.ndarray) -> list[tuple[int, int]]:
    x0, y0, x1, y1 = O2_BOX
    a = img[y0:y1, x0:x1].astype(np.int16)
    b, r = a[..., 0], a[..., 2]
    m = ((r - b > 40) & (r > 90)).astype(np.uint8)          # warm leaves on the blue glass
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    return [(cx + x0, cy + y0) for (cx, cy), _ in sorted(_blobs(m, 700), key=lambda o: -o[1])]


def solve_o2filter(dev) -> bool:
    for _ in range(4):
        found = leaves(dev.screenshot())
        if not found:
            break
        for x, y in found:
            dev.swipe(x, y, *O2_VENT, 300)
            time.sleep(0.15)
        if _closed(dev, "task_o2filter", 0.8):
            return True
    if _closed(dev, "task_o2filter", 0.8):
        return True
    _debug(dev, "o2filter", dev.screenshot())
    return False


# --- Inspect Sample (MedBay): start it, come back after the 60 s wait, pick the odd tube --------
INSPECT_START = (1047, 588)
INSPECT_TUBES = (717, 788, 860, 931, 1002)
INSPECT_TUBE_Y, INSPECT_BUTTON_Y = (300, 370), 532
INSPECT_WAIT_S = 62


def odd_tube(img: np.ndarray) -> int | None:
    """Index of the tube that differs in colour from the rest (the anomaly), or None."""
    y0, y1 = INSPECT_TUBE_Y
    cols = np.array([img[y0:y1, x - 8:x + 8].reshape(-1, 3).astype(float).mean(axis=0) for x in INSPECT_TUBES])
    d = np.linalg.norm(cols - np.median(cols, axis=0), axis=1)
    k = int(np.argmax(d))
    return k if d[k] > 40 and sorted(d)[-2] < d[k] / 2 else None


def _start_lit(img: np.ndarray) -> bool:
    a = img[570:608, 700:1015].astype(np.int16)
    return int(((a[..., 1] > 180) & (a[..., 0] < 120) & (a[..., 2] < 120)).sum()) > 400


def solve_inspect(dev) -> bool:
    img = dev.screenshot()
    k = odd_tube(img)
    if k is not None:                                   # second visit: the results are in
        dev.tap(INSPECT_TUBES[k], INSPECT_BUTTON_Y)
        WAIT_UNTIL.pop((dev.serial, "Inspect Sample"), None)
        if _closed(dev, "task_inspect", 1.6):
            return True
        _debug(dev, "inspect_pick", dev.screenshot())
        return False
    if _start_lit(img):                                 # first visit: start the 60 s test
        dev.tap(*INSPECT_START)
        time.sleep(0.8)
        WAIT_UNTIL[(dev.serial, "Inspect Sample")] = time.monotonic() + INSPECT_WAIT_S
        close_panel(dev)
        return True
    WAIT_UNTIL[(dev.serial, "Inspect Sample")] = time.monotonic() + 20    # still counting down
    _debug(dev, "inspect_waiting", img)
    close_panel(dev)
    return True


# --- Calibrate Distributor (Electrical): stop each spinning ring when its notch meets the wire --
CAL_RINGS = ((700, 165), (700, 335), (700, 505))
CAL_BUTTONS = ((1030, 195), (1030, 365), (1030, 525))
CAL_R = 72
CAL_TARGET = 0.21          # radians: the notch at the wire's plug (a hit locks there exactly, 2026-11-29)
CAL_LAG = 0.18             # s between a screenshot and the tap landing


def ring_angle(img: np.ndarray, centre: tuple[int, int]) -> float | None:
    """Angle of the ring's dark notch (radians, 0 = right, clockwise positive in screen coords)."""
    cx, cy = centre
    angs = np.linspace(-np.pi, np.pi, 120, endpoint=False)
    vals = np.array([float(img[int(cy + CAL_R * np.sin(t)) - 2:int(cy + CAL_R * np.sin(t)) + 3,
                               int(cx + CAL_R * np.cos(t)) - 2:int(cx + CAL_R * np.cos(t)) + 3].mean())
                     for t in angs])
    k = int(np.argmin(vals))
    if vals[k] > 0.6 * np.median(vals):                 # no clearly dark notch
        return None
    return float(angs[k])


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _spin(dev, ring, frames: int = 6):
    """(time, unwrapped angle) samples of a ring's notch, and its fitted speed (rad/s)."""
    ts, angs = [], []
    for _ in range(frames):
        a = ring_angle(dev.screenshot(), ring)
        t = time.monotonic()
        if a is None:
            continue
        if angs:
            a = angs[-1] + _wrap(a - angs[-1])
        ts.append(t)
        angs.append(a)
    if len(ts) < 3:
        return ts, angs, None
    w = float(np.polyfit(np.array(ts) - ts[0], angs, 1)[0])
    return ts, angs, w


CAL_DONE_RAD = 0.4         # a still notch this close to the wire counts as calibrated
_cal_lag: dict[str, float] = {}   # serial -> tap lag learnt from where the rings actually stopped


def _stop_ring(dev, ring, button) -> bool:
    """Tap the button just as the notch reaches the wire (CAL_TARGET); True once it stays there.

    The rings start one after another (one not started yet rests still, off the wire), and a
    tap stops a ring wherever it is: off the wire, the game sets them spinning again. Each
    miss corrects the tap lag by how far past (or short of) the wire the notch stopped."""
    lag = _cal_lag.get(dev.serial, CAL_LAG)
    for _ in range(4):
        w = None
        for _wait in range(4):                          # up to ~2 s for this ring to start
            ts, angs, w = _spin(dev, ring)
            if w is not None and abs(w) >= 0.3:
                break
        if w is None:
            continue
        if abs(w) < 0.3:                                # never started: done already, or not its turn
            done = abs(_wrap(angs[-1] - CAL_TARGET)) < CAL_DONE_RAD
            log.info("%s: calibrate ring %s still at %.2f rad (%s)", dev, ring, _wrap(angs[-1]),
                     "on the wire" if done else "not its turn")
            return done
        end = time.monotonic() + 2 * (2 * np.pi / abs(w)) + 1
        t_last, a_last = ts[-1], angs[-1]
        tapped = False
        while time.monotonic() < end:
            a = ring_angle(dev.screenshot(), ring)
            now = time.monotonic()
            if a is not None:
                a_last, t_last = a_last + _wrap(a - a_last), now
            left = _wrap(CAL_TARGET - a_last)
            if left * w < 0:
                left += np.sign(w) * 2 * np.pi
            eta = left / w - (now - t_last)             # s until the notch is at the wire
            if eta <= 0.2 + lag:                         # before the next frame would come
                time.sleep(max(0.0, eta - lag))
                dev.tap(*button)
                tapped = True
                break
        if not tapped:
            continue
        time.sleep(0.15)
        _, angs2, w2 = _spin(dev, ring, frames=4)
        if not angs2:
            continue
        err = _wrap(angs2[0] - CAL_TARGET)              # + = past the wire in the spin direction if w > 0
        still = w2 is not None and abs(w2) < 0.3
        log.info("%s: calibrate ring %s: tapped (lag %.2fs, %.2f rad/s); stopped %s at %.2f rad from the wire",
                 dev, ring, lag, w, "still" if still else "NOT", err)
        if still and abs(err) < CAL_DONE_RAD:
            return True
        if still and abs(err) < 1.0:                    # a near miss: learn the lag from it (a ring
            lag = float(np.clip(lag + err / w, 0.0, 0.6))   # far off is the game resetting it to rest
            _cal_lag[dev.serial] = lag                  # at ~pi, which says nothing about timing)
        if still:
            time.sleep(0.6)                              # the game sets it spinning again
    return False


def solve_calibrate(dev) -> bool:
    for _attempt in range(3):
        for ring, button in zip(CAL_RINGS, CAL_BUTTONS):
            if not _stop_ring(dev, ring, button):
                break
        if _closed(dev, "task_calibrate", 1.5):
            return True
    _debug(dev, "calibrate", dev.screenshot())
    return False


# --- Clear Asteroids (Weapons): tap the moving rocks (20) ----------------------------------------
AST_BOX = (605, 88, 1110, 590)
AST_LEAD = 0.25            # s ahead to aim at


def solve_asteroids(dev, limit: float = 50.0) -> bool:
    x0, y0, x1, y1 = AST_BOX
    frames: list[np.ndarray] = []
    prev: list[tuple[int, int]] = []
    prev_t = time.monotonic()
    end = time.monotonic() + limit
    while time.monotonic() < end:
        img = dev.screenshot()
        t = time.monotonic()
        if vision.find(img, "task_asteroids") is None:
            return True                                  # closed: all 20 done
        g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.int16)
        frames = (frames + [g])[-5:]
        if len(frames) < 3:
            prev_t = t
            continue
        bg = np.median(np.stack(frames[:-1]), axis=0)
        fg = (np.abs(g - bg) > 35).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fg = cv2.dilate(fg, np.ones((9, 9), np.uint8))
        cur = [c for c, _ in _blobs(fg, 400)]
        dt = max(t - prev_t, 0.05)
        for cx, cy in cur:
            near = min(prev, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2, default=None)
            vx = vy = 0.0
            if near is not None and (near[0] - cx) ** 2 + (near[1] - cy) ** 2 < 90 ** 2:
                vx, vy = (cx - near[0]) / dt, (cy - near[1]) / dt
            tx, ty = cx + vx * AST_LEAD, cy + vy * AST_LEAD
            if 0 <= tx < x1 - x0 and 0 <= ty < y1 - y0:
                dev.tap(int(tx + x0), int(ty + y0))
        prev, prev_t = cur, t
    _debug(dev, "asteroids", dev.screenshot())
    return False


# --- Start Reactor: repeat the flashed squares on the keypad, five rounds -----------------------
REACTOR_SHOW = [(x, y) for y in (302, 377, 452) for x in (595, 670, 745)]     # left screen cells
REACTOR_KEYS = [(x, y) for y in (297, 375, 453) for x in (970, 1048, 1126)]  # right keypad


def reactor_lit(img: np.ndarray) -> int | None:
    """Which left-screen cell is flashing blue now (0-8), or None."""
    best, k = 0.0, None
    for i, (x, y) in enumerate(REACTOR_SHOW):
        b, g, r = img[y - 15:y + 15, x - 15:x + 15].reshape(-1, 3).astype(float).mean(axis=0)
        if b > 180 and r < 140 and b - r > 80 and b > best:
            best, k = b, i
    return k


def solve_reactor(dev, limit: float = 75.0) -> bool:
    end = time.monotonic() + limit
    while time.monotonic() < end:
        seq: list[int] = []
        last, quiet = None, time.monotonic()
        watch_start = time.monotonic()
        watch_end = watch_start + 12
        while time.monotonic() < watch_end:
            img = dev.screenshot()
            if vision.find(img, "task_reactor") is None:
                return True
            k = reactor_lit(img)
            if not seq and k is None and time.monotonic() - watch_start > 3.0:
                # nothing shown: it's waiting for a sequence we didn't see (round 1 flashes as the
                # panel opens). A wrong press makes it show the sequence again from the start.
                dev.tap(*REACTOR_KEYS[4])
                time.sleep(0.3)
                watch_start = time.monotonic()
                watch_end = watch_start + 12
                continue
            if k is not None and k != last:
                seq.append(k)
            if k is not None:
                quiet = time.monotonic()
            last = k
            if seq and k is None and time.monotonic() - quiet > 1.1:
                break                                    # the sequence has been shown
        if not seq:
            continue
        for k in seq:
            dev.tap(*REACTOR_KEYS[k])
            time.sleep(0.35)
        time.sleep(0.6)
    if vision.find(dev.screenshot(), "task_reactor") is None:
        return True
    _debug(dev, "reactor", dev.screenshot())
    return False


# --- Clean Vent: open the grate, tap out what's inside ------------------------------------------
VENT_BOX = (510, 90, 1210, 590)


def solve_vent(dev) -> bool:
    dev.tap(858, 340)                                    # the grate
    time.sleep(1.0)
    _debug(dev, "vent_opened", dev.screenshot())         # (kept: this screen hasn't been seen yet)
    x0, y0, x1, y1 = VENT_BOX
    for _ in range(12):
        img = dev.screenshot()
        if vision.find(img, "task_vent") is None and _closed(dev, "task_vent", 0.0):
            pass
        a = img[y0:y1, x0:x1].astype(np.int16)
        sat = (a.max(axis=2) - a.min(axis=2)) > 60       # coloured rubbish on the grey vent
        found = _blobs(cv2.dilate(sat.astype(np.uint8), np.ones((7, 7), np.uint8)), 300)
        if not found:
            break
        for (cx, cy), _ in found:
            dev.tap(cx + x0, cy + y0)
            time.sleep(0.25)
        time.sleep(0.5)
    if _closed(dev, "task_vent", 1.0):
        return True
    _debug(dev, "vent_after", dev.screenshot())
    return False


# task name (as in the task list) -> (screen template that says it's open, solver)
SOLVERS = {
    "Download Data": ("task_download", solve_data),
    "Upload Data": ("task_upload", solve_data),
    "Divert Power": ("task_divert", solve_divert),
    "Align Engine Output": ("task_align", solve_align),
    "Accept Diverted Power": ("task_accept_power", solve_accept),
    "Swipe Card": ("task_swipe", solve_swipe),
    "Fix Wiring": ("task_wiring", solve_wiring),
    "Unlock Manifolds": ("task_manifolds", solve_manifolds),
    "Prime Shields": ("task_shields", solve_shields),
    "Stabilize Steering": ("task_steering", solve_steering),
    "Empty Garbage": ("task_lever", solve_lever),
    "Empty Chute": ("task_lever", solve_lever),
    "Submit Scan": ("task_scan", solve_scan),
    "Fuel Engines": ("task_fuel", solve_fuel),
    "Chart Course": ("task_chart", solve_chart),
    "Clean O2 Filter": ("task_o2filter", solve_o2filter),
    "Inspect Sample": ("task_inspect", solve_inspect),
    "Calibrate Distributor": ("task_calibrate", solve_calibrate),
    "Clear Asteroids": ("task_asteroids", solve_asteroids),
    "Start Reactor": ("task_reactor", solve_reactor),
    "Clean Vent": ("task_vent", solve_vent),
}


def solver_for(task: str):
    """The SOLVERS entry for a task-list name ("Divert Power to Security" -> "Divert Power")."""
    return next((v for k, v in SOLVERS.items() if task.startswith(k)), None)


def supported(task: str) -> bool:
    return solver_for(task) is not None


def close_panel(dev) -> None:
    """Close an open task panel with its round X (the same X as the map's; the Back key doesn't
    close task panels: seen 2026-11-27). Falls back to Back when no X is found."""
    img = dev.screenshot()
    t = vision.load_template("map_close")
    r = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(r)
    if score >= 0.65:
        dev.tap(x + t.shape[1] // 2, y + t.shape[0] // 2)
    else:
        dev.back()
    time.sleep(0.6)


def _save_unknown(dev, img, why: str = "unknown") -> None:
    """Keep what USE opened when it's no known task (for adding solvers / finding mistakes)."""
    from pathlib import Path
    out = Path(__file__).resolve().parent.parent / "captures" / "tasks_unknown"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_{dev.index}_{why}.png"
    cv2.imwrite(str(path), img)
    log.info("%s: USE opened no known task; saved %s", dev, path.name)


def marker_on_screen(spot: tuple[int, int] | None, pos: tuple[int, int] | None) -> tuple[int, int] | None:
    """Where a map point (the task's marker) is on screen, with the player at map `pos`."""
    if spot is None or pos is None:
        return None
    return (int(SCREEN_CENTRE[0] + (spot[0] - pos[0]) * PX_PER_MAP),
            int(SCREEN_CENTRE[1] + (spot[1] - pos[1]) * PX_PER_MAP))


def open_task(dev, prefer: tuple[int, int] | None = None) -> str | None:
    """Standing in the room: steer to a yellow outline (the one nearest `prefer` on screen, if
    given), press USE. Returns the opened task's name (from SOLVERS), or None (nothing found,
    or a task we can't do: closed again)."""
    if not approach(dev, prefer=prefer):
        img = dev.screenshot()
        log.info("%s: couldn't get USE to light up at a task outline (outlines %s)", dev,
                 [c for c, _ in outlines(img)])
        _save_unknown(dev, img, "no_use")
        return None
    dev.tap(*USE_BUTTON)
    time.sleep(1.2)
    img = dev.screenshot()
    for name, (template, _) in SOLVERS.items():
        if vision.find(img, template):
            return name
    _save_unknown(dev, img)
    close_panel(dev)                               # a task we don't know yet
    return None


def stand_point(spot: tuple[int, int]) -> tuple[int, int]:
    """Where to walk for the task whose marker is at `spot` (map px)."""
    for marker, stand in STAND_AT.items():
        if (marker[0] - spot[0]) ** 2 + (marker[1] - spot[1]) ** 2 < 30 ** 2:
            return stand
    from . import walk
    return walk.on_floor(spot)


def do_task(dev, room: str, keep_going=lambda: True, spot: tuple[int, int] | None = None) -> str | None:
    """Walk to the task (its map marker `spot` if known, else the room), open it and solve it.
    Returns the task done, or None. The marker is where the console is: a room-centre walk can
    leave the console off screen in a big room (Upper Engine's Accept Diverted Power)."""
    from . import walk
    if spot is not None:
        goal = stand_point(spot)
        res = walk.walk_to(dev, goal, arrive_px=ARRIVE_PX, keep_going=keep_going, timeout=60)
    else:
        res = walk.walk_to(dev, room, keep_going=keep_going)
    walk.close_map(dev)
    # Wall consoles (Cafeteria's Download Data) have their marker on the wall: the walk stops a
    # little short, which is close enough for the outline to be on screen.
    near = (spot is not None and res.position is not None
            and ((res.position[0] - goal[0]) ** 2 + (res.position[1] - goal[1]) ** 2) ** 0.5 < CLOSE_ENOUGH)
    if not keep_going():
        return None
    if not (res.reached or near):
        # The marker's floor point can be across a wall from where the console is used
        # (Electrical's wiring, from the hallway): a yellow outline on screen is worth a try
        if spot is None or not outlines(dev.screenshot()):
            log.info("%s: walk to the %s task: %s", dev, room, res.reason)
            LAST_FAIL[dev.serial] = res.reason
            return None
        log.info("%s: walk to the %s task: %s, but an outline is in view; trying it", dev, room, res.reason)
    time.sleep(0.4)
    name = open_task(dev, prefer=marker_on_screen(spot, res.position))
    if name is None:
        log.info("%s: no known task opened in %s", dev, room)
        return None
    ok = SOLVERS[name][1](dev)
    log.info("%s: task %s in %s: %s", dev, name, room, "done" if ok else "FAILED")
    if not ok and SOLVERS[name][0] and vision.find(dev.screenshot(), SOLVERS[name][0]):
        close_panel(dev)                           # don't leave a half-done panel open
    return name if ok else None
