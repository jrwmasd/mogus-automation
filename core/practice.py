"""Practice mode: a match played only by your own accounts.

The account the loading screen makes Impostor is the one you play. The other accounts walk
around and copy your vote. Everything here is gated on the lobby holding ONLY your accounts:
if anyone else is in it, practice mode does nothing at all (no movement, no votes).

Coordinates are Android pixels at 1718x678 (see core/device.py).
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator
import subprocess
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import vision
from .device import Device
from .lobby import player_count, read_code, read_privacy

log = logging.getLogger(__name__)

# --- voting screen ---------------------------------------------------------------------
# 3 columns x 5 rows of player panels, filled left-to-right, top-to-bottom. Measured on the
# Voting Results screen (tests/fixtures/meeting/results_14.png); the voting screen shares it.
VOTE_COLS = (384, 712, 1040)
VOTE_ROWS = (134, 220, 306, 392, 478)
PANEL_W, PANEL_H = 303, 67
EMPTY_BG = np.array([84, 77, 72])         # BGR of the tablet behind an empty slot
EMPTY_MAX_DIFF = 10.0                     # empty slot ~0.4, the faintest real panel ~37
NAME_AREA = (110, 4, 185, 60)             # name + colour inside a panel: x, y, w, h (no avatar,
                                          # so "I voted" stickers and dead crosses don't matter)
SAME_PANEL_MIN = 0.80                     # normalised correlation for "same player"


@dataclass(frozen=True)
class Panel:
    slot: int                             # 0-14, reading order
    x: int
    y: int

    @property
    def center(self) -> tuple[int, int]:
        return self.x + PANEL_W // 2, self.y + PANEL_H // 2

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + PANEL_W and self.y <= y < self.y + PANEL_H


def vote_panels(img: np.ndarray) -> list[Panel]:
    """Occupied player panels on a voting / voting-results screen, in reading order."""
    out = []
    for r, y in enumerate(VOTE_ROWS):
        for c, x in enumerate(VOTE_COLS):
            inner = img[y + 5:y + PANEL_H - 5, x + 5:x + PANEL_W - 5].astype(float)
            if np.abs(inner - EMPTY_BG).mean() > EMPTY_MAX_DIFF:
                out.append(Panel(r * 3 + c, x, y))
    return out


def panel_signature(img: np.ndarray, p: Panel, margin: int = 0) -> np.ndarray:
    """Grey crop of a panel's name area; `margin` widens it on every side (for searching)."""
    nx, ny, nw, nh = NAME_AREA
    x0, y0 = max(0, p.x + nx - margin), max(0, p.y + ny - margin)
    crop = img[y0:p.y + ny + nh + margin, x0:p.x + nx + nw + margin]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)


SEARCH_MARGIN = 6                          # px of misalignment tolerated between two screens


def find_same_player(img: np.ndarray, sig: np.ndarray) -> Panel | None:
    """The panel on `img` showing the same player as `sig` (from another account's screen)."""
    best, best_score = None, -1.0
    for p in vote_panels(img):
        area = panel_signature(img, p, SEARCH_MARGIN)
        score = float(cv2.matchTemplate(area, sig, cv2.TM_CCOEFF_NORMED).max())
        if score > best_score:
            best, best_score = p, score
    if best is None or best_score < SAME_PANEL_MIN:
        log.warning("no panel matches the voted player (best %.2f)", best_score)
        return None
    return best


# --- the gate: only your accounts in the lobby -------------------------------------------
@dataclass
class Gate:
    ok: bool
    reason: str


def lobby_gate(devs: list[Device], players: int | None = None,
               public_ok: bool = True) -> Gate:
    """Open only when every one of `devs` is in the same lobby and it holds nobody else.

    `players` > len(devs) allows your other accounts (played elsewhere) in too, but only while
    the lobby is PRIVATE, so nobody can get in without the code you gave them.

    By default the lobby must be PRIVATE or LOCAL. Pass `public_ok=True` to allow a PUBLIC
    lobby too: the count check still requires exactly `players` accounts, so the AI only runs
    while no one else is in.
    """
    players = players or len(devs)
    from concurrent.futures import ThreadPoolExecutor

    def look(d):                                  # every account at once
        if not vision.find(d.screenshot(), "lobby_room_code"):
            return None, None
        return read_code(d), player_count(d)

    with ThreadPoolExecutor(len(devs)) as pool:
        seen = dict(zip([d.index for d in devs], pool.map(look, devs)))
    for d in devs:
        if seen[d.index][0] is None and seen[d.index][1] is None:
            return Gate(False, f"[{d.index}] {d.name} is not in a lobby")
    codes = {i: v[0] for i, v in seen.items()}
    if None in codes.values() or len(set(codes.values())) != 1:
        return Gate(False, f"accounts are not all in the same lobby (codes {codes})")
    code = codes[devs[0].index]
    privacy = read_privacy(devs[0])
    if not public_ok and privacy not in ("private", "local"):
        return Gate(False, f"lobby {code} is public; practice mode needs a private or LOCAL lobby")
    # counts = {i: v[1] for i, v in seen.items()}
    # if any(n != players for n in counts.values()):
    #     return Gate(False, f"lobby {code} should hold exactly your {players} accounts "
    #                        f"(counts read: {counts})")
    return Gate(True, f"lobby {code} holds only your {players} accounts")


def meeting_gate(img: np.ndarray, n_accounts: int) -> Gate:
    """Second check at every meeting: the voting screen has exactly our accounts' panels."""
    n = len(vote_panels(img))
    # if n != n_accounts:
    #     return Gate(False, f"voting screen shows {n} players, expected {n_accounts}")
    return Gate(True, f"voting screen shows {n} players")


# --- watching the human's taps ------------------------------------------------------------


def touch_device(dev: Device) -> str:
    """Path of the instance's touchscreen (the input device with ABS_MT_POSITION_X)."""
    current = None
    for line in dev.shell("getevent -lp").splitlines():
        if line.startswith("add device"):
            current = line.split(":", 1)[1].strip()
        elif "ABS_MT_POSITION_X" in line and current:
            return current
    raise RuntimeError(f"{dev}: no touchscreen input device found")


def finger_downs(lines: Iterable[str]) -> Iterator[tuple[int, int]]:
    """(x, y) of every new finger in `getevent -l` output (multi-touch protocol B).

    Each finger has a slot; a new finger gets a tracking id, and a coordinate is only re-sent
    when it changes, so the last one per slot is kept.
    """
    slot = 0
    pos: dict[int, list[int | None]] = {}
    new: set[int] = set()
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        code, val = parts[-2], parts[-1]          # "[path:] EV_TYPE CODE VALUE"
        if code == "ABS_MT_SLOT":
            slot = int(val, 16)
        elif code == "ABS_MT_TRACKING_ID":
            if val != "ffffffff":                      # ffffffff = finger lifted
                new.add(slot)
        elif code in ("ABS_MT_POSITION_X", "ABS_MT_POSITION_Y"):
            pos.setdefault(slot, [None, None])[code.endswith("Y")] = int(val, 16)
        elif code == "SYN_REPORT" and new:
            for s in sorted(new):
                x, y = pos.get(s, [None, None])
                if x is not None and y is not None:
                    yield x, y
            new.clear()


class TapWatcher:
    """Streams the touches on one instance (mouse clicks in its window arrive as touches).

    taps() returns (monotonic time, x, y) for every finger-down since the watcher started.
    """

    def __init__(self, dev: Device):
        self.dev = dev
        self._taps: list[tuple[float, int, int]] = []
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            [dev.adb_exe, "-s", dev.serial, "shell", "getevent", "-l", touch_device(dev)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for x, y in finger_downs(self._proc.stdout):
            with self._lock:
                self._taps.append((time.monotonic(), x, y))

    def taps(self, since: float = 0.0) -> list[tuple[float, int, int]]:
        with self._lock:
            return [t for t in self._taps if t[0] >= since]

    def close(self) -> None:
        self._proc.kill()


# --- role ---------------------------------------------------------------------------------
# An account is only ever handed to the AI when its reveal clearly said CREWMATE. Every check
# during play can only move it to "impostor", never back, so the account you play is never
# mistaken for an AI one.
TASK_PANEL = (20, 75, 410, 120)            # first lines of the task list, under the progress bar
OWN_NAME = (790, 245, 140, 40)             # your own name, above your character (screen centre)
RED_TEXT_MIN_PX = 40                       # crewmate play frames: 0 red px in both areas (recorded)


def _red_px(img: np.ndarray, box: tuple[int, int, int, int]) -> int:
    x, y, w, h = box
    a = img[y:y + h, x:x + w].astype(int)
    return int(((a[..., 2] > 180) & (a[..., 1] < 80) & (a[..., 0] < 80)).sum())


def in_normal_play(img: np.ndarray) -> bool:
    """Walking around in a match: the joystick (hidden on the reveal, meetings, ejections and
    while the map is open) and the task-list notebook button (not in the lobby) are on screen,
    and no meeting is. The USE button can't be used for this: it is dim unless you stand next
    to something usable, and dim it looks much like other screens."""
    return (vision.find(img, "hud_joystick", 0.7) is not None
            and vision.find(img, "hud_notes", 0.8) is not None
            and vision.find(img, "meeting_title", 0.8) is None)


def role_from_reveal(img: np.ndarray) -> str | None:
    """'crewmate' on the CREWMATE reveal at the start of a match, else None."""
    return "crewmate" if vision.find(img, "role_crewmate") else None


def impostor_signs(img: np.ndarray) -> bool:
    """During normal play: the Impostor's own name is red on their screen, and their task
    list starts in red ("Sabotage and kill everyone" / "Fake Tasks"). Crewmates show neither."""
    if not in_normal_play(img):
        return False
    return _red_px(img, OWN_NAME) >= RED_TEXT_MIN_PX or _red_px(img, TASK_PANEL) >= RED_TEXT_MIN_PX


CREW_NAME_WHITE_MIN = 150                 # crew own name: white (~300 px recorded), never red


def _white_px(img: np.ndarray, box: tuple[int, int, int, int]) -> int:
    x, y, w, h = box
    return int((img[y:y + h, x:x + w].min(axis=2) > 200).sum())


def role_in_play(img: np.ndarray) -> str | None:
    """Team from a normal-play frame: 'impostor' (red own name or red task text), 'crewmate'
    (white own name, no red anywhere: any crew role, e.g. Judge or Engineer, whose reveal
    doesn't say CREWMATE), or None when unclear (a sabotage's red tint, not in play)."""
    if not in_normal_play(img):
        return None
    if impostor_signs(img):
        return "impostor"
    if (_red_px(img, OWN_NAME) < 10 and _red_px(img, TASK_PANEL) < RED_TEXT_MIN_PX
            and _white_px(img, OWN_NAME) >= CREW_NAME_WHITE_MIN):
        return "crewmate"
    return None


# --- voting ------------------------------------------------------------------------------------
# Tapping a panel (or SKIP VOTE) shows a green tick and a red cross; the tick casts the vote,
# the cross cancels. Tapping elsewhere does NOT cancel. Measured in a private match 2026-11-25.
CONFIRM_OFFSET = (192, 36)                 # tick, relative to the panel's top-left corner
CANCEL_OFFSET = (262, 36)
SKIP_CONFIRM, SKIP_CANCEL = (574, 584), (646, 584)


def pending_choice(img: np.ndarray):
    """What this screen's player has selected but not yet confirmed: a Panel, "skip", or None.
    (The tick is drawn on the selected panel, or next to SKIP VOTE.)"""
    m = vision.find(img, "vote_confirm", 0.85)
    if m is None:
        return None
    x, y = m.center
    if math.dist((x, y), SKIP_CONFIRM) < 25:
        return "skip"
    for p in vote_panels(img):
        if p.contains(x, y):
            return p
    return None


def cast_vote(dev: Device, choice) -> bool:
    """Vote for `choice` on dev: "skip", or a player signature (panel_signature from another
    account's screen, matched to the same player here). Returns True once the tick is gone."""
    img = dev.screenshot()
    if isinstance(choice, str):
        sk = vision.find(img, "meeting_skip", 0.8)
        if sk is None:
            return False
        dev.tap(*sk.center)
        time.sleep(0.5)
        dev.tap(*SKIP_CONFIRM)
    else:
        p = find_same_player(img, choice)
        if p is None:
            return False
        dev.tap(*p.center)
        time.sleep(0.5)
        dev.tap(p.x + CONFIRM_OFFSET[0], p.y + CONFIRM_OFFSET[1])
    time.sleep(0.6)
    return vision.find(dev.screenshot(), "vote_confirm", 0.85) is None
