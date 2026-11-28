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


def approach(dev, tries: int = 16) -> bool:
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
        (x, y), _ = min(found, key=lambda o: (o[0][0] - SCREEN_CENTRE[0]) ** 2 + (o[0][1] - SCREEN_CENTRE[1]) ** 2)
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


# task name (as in the task list) -> (screen template that says it's open, solver)
SOLVERS = {
    "Download Data": ("task_download", solve_data),
    "Upload Data": ("task_upload", solve_data),
    "Divert Power": ("task_divert", solve_divert),
    "Align Engine Output": ("task_align", solve_align),
    "Accept Diverted Power": ("task_accept_power", solve_accept),
    "Swipe Card": ("task_swipe", solve_swipe),
    "Fix Wiring": ("task_wiring", solve_wiring),
}


def solver_for(task: str):
    """The SOLVERS entry for a task-list name ("Divert Power to Security" -> "Divert Power")."""
    return next((v for k, v in SOLVERS.items() if task.startswith(k)), None)


def supported(task: str) -> bool:
    return solver_for(task) is not None


def _save_unknown(dev, img, why: str = "unknown") -> None:
    """Keep what USE opened when it's no known task (for adding solvers / finding mistakes)."""
    from pathlib import Path
    out = Path(__file__).resolve().parent.parent / "captures" / "tasks_unknown"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_{dev.index}_{why}.png"
    cv2.imwrite(str(path), img)
    log.info("%s: USE opened no known task; saved %s", dev, path.name)


def open_task(dev) -> str | None:
    """Standing in the room: steer to a yellow outline, press USE. Returns the opened task's
    name (from SOLVERS), or None (nothing found, or a task we can't do: closed again)."""
    if not approach(dev):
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
    dev.back()                                     # a task we don't know yet
    time.sleep(0.6)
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
    name = open_task(dev)
    if name is None:
        log.info("%s: no known task opened in %s", dev, room)
        return None
    ok = SOLVERS[name][1](dev)
    log.info("%s: task %s in %s: %s", dev, name, room, "done" if ok else "FAILED")
    if not ok and SOLVERS[name][0] and vision.find(dev.screenshot(), SOLVERS[name][0]):
        dev.back()                                 # don't leave a half-done panel open
        time.sleep(0.6)
    return name if ok else None
