"""M4: apply settings from the profile.

Account settings (every instance) live in the lobby's gear menu:
  General tab: Controls (Joystick/Touch), joystick Size, SFX, Music, Censor Chat,
               Friend & Lobby Invites, Colorblind Text.     Graphics tab: Screen Shake.
Game options (host only) live in the lobby's EDIT > GAME SETTINGS list, a scrolling list of
rows with a label, a value box and -/+ buttons (or a checkbox).

Every change is read back from the screen; nothing is assumed to have worked.
"""
from __future__ import annotations

import difflib
import logging
import re
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import pytesseract

from . import vision
from .device import Device
from .profile import AccountSettings, GameOptions

log = logging.getLogger(__name__)


class SettingsError(RuntimeError):
    pass


@dataclass
class Report:
    device: str
    changed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


# ======================================================================================
# Account settings (gear menu)
# ======================================================================================
TAB_GENERAL, TAB_GRAPHICS = (745, 68), (971, 68)
RETURN_TO_GAME = (860, 612)
# name -> (x0, y0, x1, y1) of a button whose green border means "selected"/"On"
TOGGLES = {
    "controls_joystick": (628, 133, 852, 179),
    "controls_touch": (866, 133, 1090, 179),
    "censor_chat": (566, 407, 848, 452),
    "friend_invites": (862, 407, 1145, 452),
    "colorblind_text": (566, 463, 848, 508),
    "screen_shake": (690, 375, 1028, 419),          # Graphics tab
}
# name -> (row y, track start x, track end x)
SLIDERS = {"joystick_size": (209, 721, 1059), "sfx_volume": (347, 744, 1081), "music_volume": (384, 744, 1081)}
SLIDER_TOLERANCE = 1.5      # percent


def _green_border(img: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    x0, y0, x1, y1 = box
    roi = img[y0:y1, x0:x1].astype(int)
    b, g, r = roi[..., 0], roi[..., 1], roi[..., 2]
    green = (g > 160) & (r < 120) & (b < 120)
    return int(green.sum()) > 150


def _slider_pct(img: np.ndarray, name: str) -> float | None:
    y, x0, x1 = SLIDERS[name]
    seg = img[y - 14:y + 15, x0 - 20:x1 + 30]
    col = (seg.min(axis=2) > 200).sum(axis=0)
    hx = np.where(col > 20)[0]
    if not len(hx):
        return None                                   # greyed out (Touch controls) or not shown
    centre = x0 - 20 + (hx.min() + hx.max()) / 2
    return max(0.0, min(100.0, (centre - x0) / (x1 - x0) * 100))


def read_account(img_general: np.ndarray, img_graphics: np.ndarray | None = None) -> dict:
    s = {
        "controls": "touch" if _green_border(img_general, TOGGLES["controls_touch"]) else "joystick",
        "joystick_size": _slider_pct(img_general, "joystick_size"),
        "sfx_volume": _slider_pct(img_general, "sfx_volume"),
        "music_volume": _slider_pct(img_general, "music_volume"),
        "censor_chat": _green_border(img_general, TOGGLES["censor_chat"]),
        "friend_invites": _green_border(img_general, TOGGLES["friend_invites"]),
        "colorblind_text": _green_border(img_general, TOGGLES["colorblind_text"]),
    }
    if img_graphics is not None:
        s["screen_shake"] = _green_border(img_graphics, TOGGLES["screen_shake"])
    return s


def _open_gear(dev: Device) -> None:
    if not vision.find(dev.screenshot(), "menu_leave_game"):
        vision.tap(dev, "lobby_gear", threshold=0.75)
        vision.wait_for(dev, "menu_leave_game", timeout=5)


def _close_gear(dev: Device) -> None:
    dev.tap(*TAB_GENERAL)                  # Return To Game is only on the General tab
    time.sleep(0.6)
    dev.tap(*RETURN_TO_GAME)
    time.sleep(0.8)


def _set_slider(dev: Device, name: str, want: float, report: Report) -> None:
    y, x0, x1 = SLIDERS[name]
    have = _slider_pct(dev.screenshot(), name)
    if have is None:
        report.problems.append(f"{name}: slider not readable (greyed out?)")
        return
    if abs(have - want) <= SLIDER_TOLERANCE:
        report.unchanged.append(name)
        return
    for _ in range(3):
        hx = x0 + have / 100 * (x1 - x0)
        dev.swipe(hx, y, x0 + want / 100 * (x1 - x0), y, 500)
        time.sleep(0.7)
        have = _slider_pct(dev.screenshot(), name)
        if have is not None and abs(have - want) <= SLIDER_TOLERANCE:
            report.changed.append(f"{name} -> {want:g}")
            return
    report.problems.append(f"{name}: wanted {want:g}, slider shows {have}")


def _set_toggle(dev: Device, name: str, want: bool, report: Report) -> None:
    box = TOGGLES[name]
    if _green_border(dev.screenshot(), box) == want:
        report.unchanged.append(name)
        return
    dev.tap((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    time.sleep(0.7)
    if _green_border(dev.screenshot(), box) == want:
        report.changed.append(f"{name} -> {'on' if want else 'off'}")
    else:
        report.problems.append(f"{name}: tapped but it did not turn {'on' if want else 'off'}")


def read_account_live(dev: Device) -> dict:
    """Open the gear menu, read both tabs, close it."""
    _open_gear(dev)
    dev.tap(*TAB_GENERAL)
    time.sleep(0.6)
    general = dev.screenshot()
    dev.tap(*TAB_GRAPHICS)
    time.sleep(0.6)
    graphics = dev.screenshot()
    _close_gear(dev)
    s = read_account(general, graphics)
    return {k: (round(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in s.items()}


def apply_account(dev: Device, want: AccountSettings) -> Report:
    report = Report(str(dev))
    w = want.model_dump(exclude_none=True)
    if not w:
        return report
    try:
        _open_gear(dev)
        dev.tap(*TAB_GENERAL)
        time.sleep(0.6)
        if "controls" in w:
            key = f"controls_{w['controls']}"
            if _green_border(dev.screenshot(), TOGGLES[key]):
                report.unchanged.append("controls")
            else:
                box = TOGGLES[key]
                dev.tap((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                time.sleep(0.7)
                ok = _green_border(dev.screenshot(), box)
                (report.changed.append(f"controls -> {w['controls']}") if ok
                 else report.problems.append(f"controls: could not select {w['controls']}"))
        if "joystick_size" in w:
            if read_account(dev.screenshot())["controls"] == "touch":
                report.unchanged.append("joystick_size (ignored with touch controls)")
            else:
                _set_slider(dev, "joystick_size", w["joystick_size"], report)
        for name in ("sfx_volume", "music_volume"):
            if name in w:
                _set_slider(dev, name, w[name], report)
        for name in ("censor_chat", "friend_invites", "colorblind_text"):
            if name in w:
                _set_toggle(dev, name, w[name], report)
        if "screen_shake" in w:
            dev.tap(*TAB_GRAPHICS)
            time.sleep(0.6)
            _set_toggle(dev, "screen_shake", w["screen_shake"], report)
        _close_gear(dev)
    except (vision.NotFound, SettingsError) as e:
        report.problems.append(str(e))
    return report


# ======================================================================================
# Game options (host: lobby EDIT > GAME SETTINGS)
# ======================================================================================
EDIT_BUTTON = (1518, 475)
GAME_SETTINGS_TAB = (480, 490)
CLOSE_X = (1413, 136)
LABEL_COL = (822, 330, 1030, 595)      # x0, y0, x1, y1: rows fully visible (bottom fades out)
MINUS_X, PLUS_X = 1067, 1230
VALUE_X0, VALUE_X1 = 1092, 1206
LIST_SWIPE = ((1000, 540), (1000, 400))

# option key -> (label on screen, kind, enum order)
OPTIONS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "impostors": ("# Impostors", "num", ()),
    "kill_cooldown": ("Kill Cooldown", "num", ()),
    "impostor_vision": ("Impostor Vision", "num", ()),
    "kill_distance": ("Kill Distance", "enum", ("short", "medium", "long")),
    "player_speed": ("Player Speed", "num", ()),
    "crewmate_vision": ("Crewmate Vision", "num", ()),
    "emergency_meetings": ("# Emergency Meetings", "num", ()),
    "emergency_cooldown": ("Emergency Cooldown", "num", ()),
    "discussion_time": ("Discussion Time", "num", ()),
    "voting_time": ("Voting Time", "num", ()),
    "anonymous_votes": ("Anonymous Votes", "check", ()),
    "confirm_ejects": ("Confirm Ejects", "check", ()),
    "task_bar_updates": ("Task Bar Updates", "enum", ("always", "meetings", "never")),
    "common_tasks": ("# Common Tasks", "num", ()),
    "long_tasks": ("# Long Tasks", "num", ()),
    "short_tasks": ("# Short Tasks", "num", ()),
    "visual_tasks": ("Visual Tasks", "check", ()),
}
_LABELS = {v[0].lower(): k for k, v in OPTIONS.items()}


@dataclass
class Row:
    key: str
    y: int
    value: object          # float | str | bool | None


def _label_lines(img: np.ndarray) -> list[tuple[str, int]]:
    """OCR the label column into (text, centre y) lines."""
    x0, y0, x1, y1 = LABEL_COL
    crop = img[y0:y1, x0:x1].max(axis=2)
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(crop, 150, 255, cv2.THRESH_BINARY_INV)   # white text -> dark on light
    d = pytesseract.image_to_data(bw, config="--psm 6", output_type=pytesseract.Output.DICT)
    lines: dict[tuple, list] = {}
    for i, word in enumerate(d["text"]):
        if word.strip() and float(d["conf"][i]) > 30:
            k = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            lines.setdefault(k, []).append((d["left"][i], word, d["top"][i] + d["height"][i] / 2))
    out = []
    for words in lines.values():
        words.sort()
        text = " ".join(w for _, w, _ in words)
        y = y0 + int(sum(c for *_, c in words) / len(words) / 2)
        out.append((text, y))
    return out


def _match_label(text: str) -> str | None:
    m = difflib.get_close_matches(text.lower(), list(_LABELS), n=1, cutoff=0.7)
    return _LABELS[m[0]] if m else None


# (min, max, step) of every numeric option, as the game offers them. A reading that doesn't fit
# is an OCR slip (e.g. "1.25x" read as "175"), so it is rejected and read again.
NUM_RANGE = {
    "impostors": (1, 3, 1), "kill_cooldown": (10, 60, 2.5), "impostor_vision": (0.25, 5, 0.25),
    "player_speed": (0.5, 3, 0.25), "crewmate_vision": (0.25, 5, 0.25),
    "emergency_meetings": (0, 9, 1), "emergency_cooldown": (0, 60, 5),
    "discussion_time": (0, 120, 15), "voting_time": (0, 300, 15),
    "common_tasks": (0, 2, 1), "long_tasks": (0, 3, 1), "short_tasks": (0, 5, 1),
}


def _valid_num(key: str, v: float) -> bool:
    lo, hi, step = NUM_RANGE[key]
    return lo <= v <= hi and abs((v - lo) / step - round((v - lo) / step)) < 1e-6


def _read_value(img: np.ndarray, key: str, y: int):
    kind, enum = OPTIONS[key][1], OPTIONS[key][2]
    if kind == "check":
        roi = img[y - 18:y + 18, MINUS_X - 20:MINUS_X + 20].astype(int)
        cyan = (roi[..., 1] > 150) & (roi[..., 0] > 120) & (roi[..., 2] < 120)
        return bool(cyan.sum() > 40)
    if kind == "enum":
        for dy in (0, -3, 3, -6, 6):        # the label's centre can be a few pixels off
            m = difflib.get_close_matches(_ocr_value(img, y + dy, False).lower(), list(enum), n=1, cutoff=0.6)
            if m:
                return m[0]
        return None
    # Numbers: vote. Single digits in this font are easy to misread once (4 -> 7), so a value
    # counts only when two independent readings (offset x OCR mode) agree and it fits the range.
    votes: dict[float, int] = {}
    for dy in (0, -3, 3, -6, 6):
        for psm in (7, 8):
            num = re.search(r"\d+(?:\.\d+)?", _ocr_value(img, y + dy, True, psm))
            if num and _valid_num(key, float(num.group())):
                v = float(num.group())
                votes[v] = votes.get(v, 0) + 1
                if votes[v] >= 2 and votes[v] > sum(votes.values()) - votes[v]:
                    return v
    return None


def _ocr_value(img: np.ndarray, y: int, numeric: bool, psm: int = 7) -> str:
    """OCR inside a value box. Settings tuned on real screenshots (12/12 exact): crop inside the
    white border, 3x, fixed threshold 200, single line."""
    g = img[y - 13:y + 13, VALUE_X0 + 4:VALUE_X1 - 4].max(axis=2)
    g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(g, 200, 255, cv2.THRESH_BINARY_INV)
    bw = cv2.copyMakeBorder(bw, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    cfg = f"--psm {psm}" + (" -c tessedit_char_whitelist=0123456789.sx" if numeric else "")
    return pytesseract.image_to_string(bw, config=cfg).strip()


def read_rows(img: np.ndarray) -> list[Row]:
    rows = []
    for text, y in _label_lines(img):
        key = _match_label(text)
        if key:
            rows.append(Row(key, y, _read_value(img, key, y)))
    return rows


def _same(key: str, have, want) -> bool:
    if OPTIONS[key][1] == "num":
        return have is not None and abs(float(have) - float(want)) < 0.01
    return have == want


def _step_to(dev: Device, key: str, y: int, have, want, report: Report) -> None:
    kind, enum = OPTIONS[key][1], OPTIONS[key][2]
    if kind == "check":
        dev.tap(MINUS_X, y)
        time.sleep(0.5)
        have = _read_value(dev.screenshot(), key, y)
    elif kind == "num":
        # Starting value is a confirmed (voted) reading and every press moves exactly one step,
        # so press the exact number of times, then confirm the result.
        step = NUM_RANGE[key][2]
        n = round((float(want) - float(have)) / step)
        for _ in range(abs(n)):
            dev.tap(PLUS_X if n > 0 else MINUS_X, y)
            time.sleep(0.3)
        time.sleep(0.8)                   # let the value box finish updating before reading
        for _ in range(5):
            have = _read_value(dev.screenshot(), key, y)
            if have is not None:
                break
            time.sleep(0.5)
    else:
        for _ in range(40):
            if have is None:
                break
            if kind == "num":
                up = float(want) > float(have)
            else:
                up = enum.index(want) > enum.index(have)
            dev.tap(PLUS_X if up else MINUS_X, y)
            time.sleep(0.35)
            new = _read_value(dev.screenshot(), key, y)
            for _ in range(2):            # one unreadable frame is not a reason to give up
                if new is not None:
                    break
                time.sleep(0.3)
                new = _read_value(dev.screenshot(), key, y)
            if new is None:
                report.problems.append(f"{key}: value became unreadable while stepping from {have}")
                return
            if _same(key, new, want):
                have = new
                break
            if new == have:
                report.problems.append(f"{key}: stuck at {have}, can't reach {want} (outside the game's range?)")
                return
            if kind == "num" and (float(new) > float(want)) == up and new != want:
                report.problems.append(f"{key}: jumped from {have} to {new}, {want} isn't one of its steps")
                return
            have = new
    if _same(key, have, want):
        report.changed.append(f"{key} -> {want}")
    else:
        report.problems.append(f"{key}: wanted {want}, screen shows {have}")


def _scroll_to_top(dev: Device) -> None:
    (x, y_lo), (_, y_hi) = LIST_SWIPE
    for _ in range(4):
        dev.swipe(x, y_hi, x, y_lo + 60, 250)
    time.sleep(0.8)


def _page_sig(img: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = LABEL_COL
    return cv2.resize(img[y0:y1, x0:x1], (64, 32)).astype(int)


def walk_options(dev: Device, on_row) -> set[str]:
    """Scroll through the whole list from the top, calling on_row(row) once per option."""
    _scroll_to_top(dev)
    seen: set[str] = set()
    prev = None
    for _ in range(20):
        img = dev.screenshot()
        for row in read_rows(img):
            # Only rows fully inside the readable band, with a valid reading, count as seen;
            # anything else is read again on the next page, where it sits elsewhere.
            if row.key not in seen and row.value is not None and LABEL_COL[1] + 15 <= row.y <= LABEL_COL[3] - 15:
                seen.add(row.key)
                on_row(row)
        sig = _page_sig(dev.screenshot())
        if prev is not None and np.abs(sig - prev).mean() < 2:
            break
        prev = sig
        (x, y0), (_, y1) = LIST_SWIPE
        dev.drag(x, y0, x, y1)            # held drag: no fling, so no rows are skipped
        time.sleep(0.6)
    return seen


def _open_game_settings(dev: Device) -> None:
    img = dev.screenshot()
    if vision.find(img, "gs_title"):          # dialog already open (e.g. after an interrupted run)
        dev.tap(*GAME_SETTINGS_TAB)
        time.sleep(1.0)
        return
    if not vision.find(img, "lobby_room_code"):
        raise SettingsError(f"{dev}: not in a lobby")
    dev.tap(*EDIT_BUTTON)
    time.sleep(1.5)
    dev.tap(*GAME_SETTINGS_TAB)
    time.sleep(1.2)


def read_game_options(dev: Device) -> dict:
    _open_game_settings(dev)
    found: dict = {}
    walk_options(dev, lambda r: found.__setitem__(r.key, r.value))
    dev.tap(*CLOSE_X)
    time.sleep(1)
    return found


def apply_game_options(dev: Device, want: GameOptions) -> Report:
    report = Report(str(dev))
    w = want.model_dump(exclude_none=True)
    if not w:
        return report
    try:
        _open_game_settings(dev)

        def on_row(row: Row):
            if row.key not in w:
                return
            if _same(row.key, row.value, w[row.key]):
                report.unchanged.append(row.key)
            else:
                _step_to(dev, row.key, row.y, row.value, w[row.key], report)

        seen = walk_options(dev, on_row)
        if set(w) - seen:                 # second pass for anything the first one missed
            log.info("%s second pass for %s", dev, sorted(set(w) - seen))
            seen |= walk_options(dev, on_row)
        for key in sorted(set(w) - seen):
            report.problems.append(f"{key}: row not found in the Game Settings list")
        dev.tap(*CLOSE_X)
        time.sleep(1)
    except (vision.NotFound, SettingsError) as e:
        report.problems.append(str(e))
    return report
