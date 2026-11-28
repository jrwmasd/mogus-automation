"""Sabotages on The Skeld, as a crewmate sees them: detection from the task list.

A sabotage adds a red/orange line to the task list ("Reactor Meltdown in 29 (0/2)",
"Oxygen Depleted in 30 (0/2)", "Fix Lights", "Comms Sabotaged"). It reads the same under the
red alarm tint and on a ghost's screen. Comms also hides the rest of the task list and your
own icon on the map.

Only practice mode (core/crew.py) acts on this, behind its own-accounts gate.
"""
from __future__ import annotations

import logging
import math
import re
import time

import numpy as np

from . import vision

log = logging.getLogger(__name__)

TASK_LIST = (20, 75, 460, 260)        # the task list panel (top-left, under the task bar)

PATTERNS = {                          # loose: OCR drops or swaps letters in the small font
    "reactor": re.compile(r"reac|meltd", re.I),
    "o2": re.compile(r"oxyg|depleted", re.I),
    "lights": re.compile(r"fix\s*li|lights", re.I),
    "comms": re.compile(r"comm\w*\s*sab|sabotaged", re.I),
}
DEAD = re.compile(r"you.?re\s*d[ae]", re.I)
COUNTDOWN = re.compile(r"in\s*(\d{1,2})\b")


def warm_lines(img: np.ndarray) -> list[tuple[int, int]]:
    """(top, bottom) y of task-list lines written in red/orange: sabotages and "You're dead".
    Blue is the tell: white text under the red alarm tint is pink (blue ~150), red/orange
    text has almost none."""
    x, y, w, h = TASK_LIST
    warm = _warm_mask(img[y:y + h, x:x + w])
    rows = warm.sum(axis=1) >= 3
    out, start = [], None
    for i, on in enumerate(list(rows) + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            if i - start >= 5:                       # a line of text, not a speck
                out.append((y + max(0, start - 4), y + min(h, i + 4)))
            start = None
    return out


def _warm_mask(a: np.ndarray) -> np.ndarray:
    a = a.astype(int)
    return (a[..., 2] > 140) & (a[..., 0] < 50) & (a[..., 2] - a[..., 0] > 100)


def warm_text(img: np.ndarray) -> list[str]:
    """OCR of each red/orange/yellow task-list line, read from the colour mask itself (yellow
    on the grey panel has too little contrast once turned grey)."""
    import cv2
    import pytesseract
    x, _, w, _ = TASK_LIST
    out = []
    for t, b in warm_lines(img):
        m = _warm_mask(img[t:b, x:x + w]).astype(np.uint8) * 255
        m = cv2.resize(m, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        m = cv2.GaussianBlur(m, (3, 3), 0)
        masked = pytesseract.image_to_string(255 - m, config="--psm 7").strip()
        plain = vision.read_text(img, (x, t, w, b - t), scale=2.5)
        out.append(f"{plain} | {masked}")        # each misreads some colours: keep both
    return out


def active(img: np.ndarray, lines: list[str] | None = None) -> str | None:
    """'reactor' | 'o2' | 'lights' | 'comms' while that sabotage is on (its red/orange line in
    the task list), else None."""
    for line in warm_text(img) if lines is None else lines:
        for name, pat in PATTERNS.items():
            if pat.search(line):
                return name
    return None


CRITICAL = ("reactor", "o2")          # these flash the whole screen red until fixed
RED_ALARM = 0.15                      # share of red pixels: ~0.6 at a flash's peak, <0.03 otherwise


def red_alarm(img: np.ndarray) -> bool:
    """The Reactor/O2 alarm's red flash is on this frame (map open or not)."""
    a = img[::4, ::4].astype(np.int16)
    b, g, r = a[..., 0], a[..., 1], a[..., 2]
    return float(((r > 110) & (r * 2 > g * 3) & (r * 5 > b * 7)).mean()) >= RED_ALARM


TASKS_TAB = (17, 140)                 # the collapsed task list's "Tasks" tab (tap to open it)
_TAB_BOX = (0, 100, 34, 75)           # where the tab's vertical "Tasks" lettering is


def _tab_letters() -> np.ndarray:
    import cv2
    m = cv2.imread(str(vision.template_dir() / "masks" / "tasks_tab_letters.png"), cv2.IMREAD_GRAYSCALE)
    return m > 0


def tasks_collapsed(img: np.ndarray) -> bool:
    """The task list is folded into its "Tasks" tab, so no sabotage line can be read. Compares the
    white lettering only (the tab is see-through, its background varies)."""
    x, y, w, h = _TAB_BOX
    m = img[y:y + h, x:x + w].min(axis=2) > 200
    ref = _tab_letters()
    union = (m | ref).sum()
    return bool(union) and (m & ref).sum() / union > 0.6


def seconds_left(img: np.ndarray) -> int | None:
    for line in warm_text(img):
        m = COUNTDOWN.search(line)
        if m:
            return int(m.group(1))
    return None


def is_dead(img: np.ndarray, lines: list[str] | None = None) -> bool:
    return any(DEAD.search(l) for l in (warm_text(img) if lines is None else lines))


# --- fixing ------------------------------------------------------------------------------------
# Measured in a private match on 2026-11-25 (1718x678). Console spots are map-overlay pixels
# (same frame as core/walk.py); the USE button lights up within reach of a console.
SPOTS = {
    "lights": [(675, 476)],                    # Electrical, the panel left of the door (approx.)
    "comms": [(1058, 589)],                    # Communications, the desk in the middle
    "o2": [(1088, 367), (1103, 270)],          # keypads: Admin (top-right wall), O2 (by the tank)
    "reactor": [(368, 232), (365, 426)],       # hand scanners: against the ceiling / the floor wall
                                               # (lower down, USE picks the Reactor task panels instead)
}
USE_BUTTON = (1627, 617)
# Consoles on a wall: after arriving, lean into that wall so USE reaches the console, not a task
# panel nearby (joystick direction per console, same order as SPOTS)
WALL_PUSH = {"reactor": [(0, -1), (0, 1)],
             "o2": [(-0.4, -1), None]}            # Admin keypad: on the wall up-left of the spot

LIGHTS_X = (641, 750, 858, 970, 1078)         # the five switches
LIGHTS_SWITCH_Y, LIGHTS_LED_Y = 492, 566

KEYPAD = {str(n): (758 + 101 * ((n - 1) % 3), 238 + 102 * ((n - 1) // 3)) for n in range(1, 10)}
KEYPAD.update({"0": (858, 543), "ok": (960, 543)})
NOTE_BOX = (1010, 150, 220, 110)              # the sticky note with today's code (rotated ~20 deg)

DIAL_CENTRE, DIAL_R = (1036, 530), 55         # Comms: the knob
WAVE_BOX = (925, 255, 220, 145)               # Comms: the noisy wave on the right

REACTOR_HAND = (850, 430)                     # hand scanner: the middle of the hand (seen 2026-11-25)


def _led(img, x):
    return img[LIGHTS_LED_Y - 6:LIGHTS_LED_Y + 6, x - 6:x + 6].reshape(-1, 3).mean(axis=0)


def lights_open(img: np.ndarray) -> bool:
    """The Fix Lights panel: five green LEDs (dark = that switch is off)."""
    return all(c[1] > 60 and c[1] > c[2] + 30 and c[1] > c[0] + 30
               for c in (_led(img, x) for x in LIGHTS_X))


def lights_off(img: np.ndarray) -> list[int]:
    return [x for x in LIGHTS_X if _led(img, x)[1] < 150]


def keypad_open(img: np.ndarray) -> bool:
    return vision.find(img, "fix_o2_keypad", 0.85) is not None


def comms_open(img: np.ndarray) -> bool:
    return vision.find(img, "fix_comms_panel", 0.85) is not None


def read_o2_code(img: np.ndarray) -> str | None:
    """Today's code from the keypad's sticky note: OCR at a few rotations and brightness cut-offs
    (the O2 alarm flashes the screen red, so no single cut-off always works), majority vote."""
    import cv2
    import pytesseract
    from collections import Counter
    x, y, w, h = NOTE_BOX
    g = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    votes: Counter = Counter()
    for ang in (-24, -21, -18, -15):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1)
        r = cv2.warpAffine(g, m, (w, h), borderValue=255)
        r = cv2.resize(r, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        for th in (70, 90, 110, None):          # None: Otsu, picked from this image
            if th is None:
                _, bw = cv2.threshold(r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            else:
                _, bw = cv2.threshold(r, th, 255, cv2.THRESH_BINARY)
            txt = pytesseract.image_to_string(bw, config="--psm 6 -c tessedit_char_whitelist=0123456789")
            votes.update(t for t in txt.split() if len(t) == 5)
    top = votes.most_common(2)
    if not top or top[0][1] < 2 or (len(top) > 1 and top[1][1] == top[0][1]):
        return None
    return top[0][0]


def _wave_px(img: np.ndarray) -> int:
    x, y, w, h = WAVE_BOX
    a = img[y:y + h, x:x + w].astype(int)
    return int(((a[..., 1] > 150) & (a[..., 0] < 120)).sum())


def fix_lights(dev) -> bool:
    for _ in range(3):
        img = dev.screenshot()
        if not lights_open(img):
            return True                       # the panel closes itself once all are on
        for x in lights_off(img):
            dev.tap(x, LIGHTS_SWITCH_Y)
            time.sleep(0.25)
        time.sleep(0.8)
    return not lights_open(dev.screenshot())


def fix_o2(dev) -> bool:
    from . import walk
    before = dev.screenshot()
    code = read_o2_code(before)
    if code is None:
        walk._save_debug(dev, [before], "o2_code_unread")
        return False
    for k in [*code, "ok"]:
        dev.tap(*KEYPAD[k])
        time.sleep(0.15)
    end = time.monotonic() + 3.0                # a right code shows its result a moment first
    while True:
        time.sleep(0.5)
        after = dev.screenshot()
        if not keypad_open(after) or time.monotonic() > end:
            break
    if keypad_open(after):
        walk._save_debug(dev, [before, after], f"o2_code_{code}_rejected")
        return False
    return True


def _dial(k: float) -> tuple[int, int]:
    cx, cy = DIAL_CENTRE
    return (int(cx + DIAL_R * math.cos(math.radians(-90 + k))),
            int(cy + DIAL_R * math.sin(math.radians(-90 + k))))


COMMS_COARSE, COMMS_FINE, COMMS_FINE_SPAN = 12, 2, 10   # dial degrees per step / fine pass span
COMMS_SETTLE = 0.25        # s after a move before reading the wave (it lags the dial)


def fix_comms(dev) -> bool:
    """Turn the knob (a held drag round its centre) to where the right-hand wave is cleanest
    and hold it there: a coarse sweep, then a fine one around the best angle. The dial follows
    the finger continuously, so the way back is stepped too (no jumps), just without readings.
    Moves go through the persistent adb shell (~50 ms each instead of a new adb per move)."""
    from . import walk
    send = walk.stick_for(dev)._send
    last = -160
    t_start, readings = time.monotonic(), 0
    send("input motionevent DOWN %d %d" % _dial(last))

    def move(k, wait=0.0):
        nonlocal last
        send("input motionevent MOVE %d %d" % _dial(k))
        last = k
        if wait:
            time.sleep(wait)

    def wave() -> int | None:
        nonlocal readings
        img = dev.screenshot()
        readings += 1
        return None if not comms_open(img) else _wave_px(img)   # None: the panel closed (fixed)

    def sweep(angles) -> int | None:
        found = []
        for k in angles:
            move(k, COMMS_SETTLE)
            w = wave()
            if w is None:
                return None
            found.append((w, k))
        return min(found)[1]

    try:
        best = sweep(range(-160, 161, COMMS_COARSE))
        if best is None:
            return True
        lo = max(-160, best - COMMS_FINE_SPAN)
        for k in range(last, lo - 1, -COMMS_COARSE):         # back over it, no jumps
            move(k)
        best = sweep(range(lo, min(160, best + COMMS_FINE_SPAN) + 1, COMMS_FINE))
        if best is None:
            return True
        for k in range(last, best - 1, -COMMS_FINE):
            move(k)
        move(best, 2.0)                          # completes once the wave holds still a moment
    finally:
        send("input motionevent UP %d %d" % _dial(last))
        log.info("comms dial: %d readings in %.1fs", readings, time.monotonic() - t_start)
    time.sleep(0.8)
    return not comms_open(dev.screenshot())


def fix_reactor(dev, still_on, timeout: float = 30) -> bool:
    """Hold the hand on the scanner until the sabotage is over (a second player must hold the
    other scanner at the same time). UNVERIFIED: the scanner screen hasn't been captured yet."""
    x, y = REACTOR_HAND
    dev.shell(f"input motionevent DOWN {x} {y}")
    end = time.monotonic() + timeout
    try:
        while time.monotonic() < end and still_on():
            time.sleep(0.5)
    finally:
        dev.shell(f"input motionevent UP {x} {y}")
    return not still_on()


def panel_open(which: str, img: np.ndarray) -> bool:
    if which == "reactor":                       # "HOLD TO STOP MELTDOWN" (the HUD stays visible)
        return vision.find(img, "fix_reactor_hand", 0.85) is not None
    return {"lights": lights_open, "o2": keypad_open, "comms": comms_open}[which](img)


def open_console(dev, which: str, tries: int = 10) -> bool:
    """Standing near the console: press USE (lit within reach), nudging around until it is.
    A different console's screen (a task right next to it) is closed again with BACK."""
    from . import walk
    directions = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1), (0, 0)]
    lit = False
    for k in range(tries):
        dx, dy = directions[k % len(directions)]
        if dx or dy:
            walk.push_joystick(dev, dx, dy, 0.18)
            time.sleep(0.25)
        if vision.find(dev.screenshot(), "hud_use", 0.75) is None:
            if dx or dy:
                walk.push_joystick(dev, -dx, -dy, 0.18)     # back to where we were
            continue
        lit = True
        dev.tap(*USE_BUTTON)
        time.sleep(1.0)
        img = dev.screenshot()
        if panel_open(which, img):
            return True
        walk._save_debug(dev, [img], f"console_{which}_wrong_screen")   # what USE opened instead
        dev.back()                                       # wrong console: close it
        time.sleep(0.6)
    if not lit:
        walk._save_debug(dev, [dev.screenshot()], f"console_{which}_use_never_lit")
    return False
