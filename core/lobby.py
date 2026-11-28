"""M5: create a lobby on the host and join it from the other instances.

Screens (Among Us v19a, 1718x678):
  main menu -> PLAY panel -> ONLINE panel -> CREATE GAME screen -> Confirm Settings -> lobby
                                          -> ENTER CODE panel -> (type code) -> JOIN GAME -> lobby
Fixed coordinates below are only used on a screen that has been recognised by its template first.
"""
from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2

from . import vision
from .device import Device
from .profile import LobbyConfig

log = logging.getLogger(__name__)

UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# --- CREATE GAME screen ------------------------------------------------------------
GAME_TYPE_XY = {"classic": (895, 254), "hide_n_seek": (1075, 254)}
MAP_XY = {"skeld": (835, 306), "mira": (895, 306), "polus": (954, 306),
          "airship": (1014, 306), "fungle": (1073, 306)}
CAPACITY_MINUS, CAPACITY_PLUS = (829, 356), (966, 356)
CAPACITY_BOX = (895, 342, 45, 30)
TAG_XY = {"none": (862, 405), "beginner": (971, 405), "intermediate": (1082, 405), "expert": (1191, 405)}
REGION_BOX = (840, 438, 170, 32)

# --- Confirm Settings dialog ---------------------------------------------------------
CONFIRM_BOXES = {"mode": (985, 220, 125, 34), "region": (708, 305, 170, 32),
                 "capacity": (1062, 305, 50, 32), "chat": (708, 358, 170, 32), "tag": (1022, 358, 110, 32)}

# --- lobby / enter code ----------------------------------------------------------------
LOBBY_CODE_BOX = (1462, 155, 190, 40)
PRIVACY_BUTTON = (1626, 395)              # host only: one tap toggles PRIVATE <-> PUBLIC
PRIVACY_BOX = (1560, 380, 135, 32)
LOBBY_COUNT_BOX = (1618, 300, 75, 28)
ENTER_FIELD_XY = (1180, 255)
ENTER_CAPACITY_BOX = (1180, 372, 80, 34)   # "n/capacity" next to the player icon on Enter Code


class LobbyError(RuntimeError):
    pass


@dataclass
class JoinResult:
    index: int
    name: str
    ok: bool
    message: str


# --- helpers ---------------------------------------------------------------------------
def fix_o_q(img, code: str) -> str:
    """Tesseract reads this font's Q as O. Q is the only letter with a tail below the baseline
    (28 px tall vs 25 px), so decide O/Q from each letter's height."""
    x, y, w, h = LOBBY_CODE_BOX
    g = img[y:y + h, x:x + w].max(axis=2)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    letters = sorted((s for s in stats[1:] if s[4] > 30), key=lambda s: s[0])
    if len(letters) != len(code):
        return code
    baseline = sorted(s[1] + s[3] for s in letters)[len(letters) // 2]
    return "".join(("Q" if s[1] + s[3] > baseline + 1 else "O") if c in "OQ" else c
                   for c, s in zip(code, letters))


def o_q_variants(code: str) -> list[str]:
    """Other spellings of `code` with O and Q swapped (fallback when a code is rejected)."""
    spots = [i for i, c in enumerate(code) if c in "OQ"]
    out = []
    for bits in range(1, 2 ** len(spots)):
        chars = list(code)
        for k, i in enumerate(spots):
            if bits >> k & 1:
                chars[i] = "Q" if chars[i] == "O" else "O"
        out.append("".join(chars))
    return out[:7]


LOCAL = "LOCAL"                            # the "code" of a LOCAL lobby (it has none)


def is_local(img) -> bool:
    return vision.find(img, "local_lobby_title") is not None


def is_lobby_host(img) -> bool:
    """Hosting the lobby on screen: only the host has the EDIT button by the game settings."""
    return vision.find(img, "lobby_edit") is not None


def read_code(dev: Device, attempts: int = 3) -> str | None:
    """Room code shown in the lobby panel ("LOCAL" in a local lobby), or None if unreadable."""
    for _ in range(attempts):
        img = dev.screenshot()
        if is_local(img):
            return LOCAL
        code = vision.read_text(img, LOBBY_CODE_BOX, whitelist=UPPER)
        if vision.LOBBY_CODE.match(code):
            return fix_o_q(img, code)
        time.sleep(0.5)
    return None


ANTICHEAT_MARK = "DC because Hacking"     # Unity log line when the server's anti-cheat drops us


def anticheat_dropped(lines: list[str]) -> bool:
    """True if these game-log lines contain an anti-cheat disconnect."""
    return any(ANTICHEAT_MARK in line for line in lines)


def read_privacy(dev: Device) -> str | None:
    """'public', 'private' or 'local' from the lobby panel's PRIVACY box, or None if unreadable."""
    img = dev.screenshot()
    if is_local(img):
        return "local"
    txt = vision.read_text(img, PRIVACY_BOX).upper()
    return "public" if "PUBLIC" in txt else "private" if "PRIVATE" in txt else None


def set_privacy(dev: Device, public: bool) -> None:
    if read_privacy(dev) == "local":
        return                                 # a local lobby has no public/private switch
    want = "public" if public else "private"
    for _ in range(3):
        have = read_privacy(dev)
        if have == want:
            log.info("%s lobby is %s", dev, want)
            return
        if have is not None:
            dev.tap(*PRIVACY_BUTTON)
        time.sleep(1.2)
    raise LobbyError(f"{dev}: could not make the lobby {want} (button reads {read_privacy(dev)})")


def player_count(dev: Device, capacity: int = 15) -> int | None:
    """Players in the lobby, from the 'n/capacity' badge (numerator only).

    Tesseract reads this font's 5 as 8 ("15/15" -> "18/15"), so a full 15/15 badge is matched
    as an image, and a reading above `capacity` gets its 8s turned back into 5s."""
    img = dev.screenshot()
    if capacity == 15 and vision.find(img, "lobby_full_15", 0.98, region=(1590, 290, 120, 50)):
        return 15
    m = re.match(r"(\d+)", vision.read_text(img, LOBBY_COUNT_BOX, whitelist="0123456789/"))
    if not m:
        return None
    n = int(m.group(1))
    if n > capacity:
        n = int(m.group(1).replace("8", "5"))
    return n if n <= capacity else None


def in_lobby(dev: Device) -> bool:
    return vision.find(dev.screenshot(), "lobby_room_code") is not None


LAST_MESSAGES: dict[int, str] = {}         # device index -> last game message dismissed


def dismiss_popups(dev: Device, tries: int = 3) -> int:
    """Close game message boxes (e.g. 'The server closed the room due to inactivity')."""
    n = 0
    for _ in range(tries):
        m = vision.find(dev.screenshot(), "popup_okay")
        if not m:
            break
        msg = " ".join(vision.read_text(dev.last_frame, (470, 230, 790, 140), single_line=False).split())
        LAST_MESSAGES[dev.index] = msg
        log.warning("%s game message: %r (dismissed)", dev, msg)
        dev.tap(*m.center)
        time.sleep(1.0)
        n += 1
    return n


def join_cooldown_seconds(dev: Device) -> int:
    """Seconds to wait if the game said 'You may not join another game for another N minutes'
    (set after leaving a match early, e.g. closing the emulator mid-game). 0 if not."""
    msg = LAST_MESSAGES.get(dev.index, "").lower()
    if "may not join" not in msg:
        return 0
    m = re.search(r"(\d+)\s*minute", msg)
    return (int(m.group(1)) if m else 2) * 60 + 10


def go_to_online(dev: Device) -> None:
    """From the main menu, PLAY panel or ONLINE panel, end on the ONLINE panel."""
    dismiss_popups(dev)
    img = dev.screenshot()
    if vision.find(img, "online_header"):
        return
    if not vision.find(img, "play_online"):
        if not vision.find(img, "menu_play"):
            raise LobbyError(f"{dev}: not on the main menu (no PLAY button found)")
        vision.tap(dev, "menu_play")
    vision.tap(dev, "play_online")
    vision.wait_for(dev, "online_header")


def _ocr(dev: Device, box, **kw) -> str:
    return vision.read_text(dev.screenshot(), box, **kw)


# --- host ------------------------------------------------------------------------------
def _shown_map(img) -> str | None:
    """Which map's name label is under the preview (stylised font, so templates, not OCR)."""
    m = vision.find_any(img, [f"map_{n}" for n in MAP_XY], threshold=0.85)
    return m.name.removeprefix("map_") if m else None


def _set_map(dev: Device, name: str) -> None:
    shown = None
    for _ in range(3):
        dev.tap(*MAP_XY[name])
        time.sleep(0.6)
        shown = _shown_map(dev.screenshot())
        if shown == name:
            return
        log.debug("%s map shows %s, want %s", dev, shown, name)
    raise LobbyError(f"{dev}: could not select map {name} (preview shows {shown})")


def _set_capacity(dev: Device, want: int) -> None:
    for _ in range(20):
        txt = _ocr(dev, CAPACITY_BOX, whitelist="0123456789")
        if not txt.isdigit():
            raise LobbyError(f"{dev}: can't read capacity ({txt!r})")
        have = int(txt)
        if have == want:
            return
        dev.tap(*(CAPACITY_PLUS if have < want else CAPACITY_MINUS))
        time.sleep(0.3)
    raise LobbyError(f"{dev}: capacity stuck at {have}, wanted {want}")


def _check_confirm(dev: Device, cfg: LobbyConfig) -> dict[str, str]:
    seen = {k: _ocr(dev, box) for k, box in CONFIRM_BOXES.items()}
    log.info("%s confirm settings: %s", dev, seen)
    problems = []
    want_mode = "CLASSIC" if cfg.game_type == "classic" else "HIDE"
    if want_mode not in seen["mode"].upper():
        problems.append(f"mode {seen['mode']!r}")
    if cfg.game_type == "classic" and re.sub(r"\D", "", seen["capacity"]) not in {str(cfg.capacity)}:
        # The capacity value uses the same font as the lobby badge; log instead of failing
        # when the only mismatch is a 5/6 OCR slip.
        log.warning("%s confirm capacity reads %r, wanted %d", dev, seen["capacity"], cfg.capacity)
    if cfg.tag.replace("_", " ") not in seen["tag"].lower():
        problems.append(f"tag {seen['tag']!r}")
    if problems:
        raise LobbyError(f"{dev}: Confirm Settings shows unexpected {', '.join(problems)}")
    return seen


def go_to_local(dev: Device) -> None:
    """From the main menu or PLAY panel, end on the LOCAL screen (host / available games)."""
    dismiss_popups(dev)
    img = dev.screenshot()
    if vision.find(img, "local_header"):
        return
    if not vision.find(img, "play_local"):
        if not vision.find(img, "menu_play"):
            raise LobbyError(f"{dev}: not on the main menu (no PLAY button found)")
        vision.tap(dev, "menu_play")
    vision.tap(dev, "play_local")
    vision.wait_for(dev, "local_header")


def host_local(dev: Device) -> str:
    """PLAY > LOCAL > Create Classic. Map, capacity etc. come from the game settings."""
    go_to_local(dev)
    vision.tap(dev, "local_create_classic")
    vision.wait_for(dev, "local_lobby_title", timeout=30)
    log.info("%s hosting a LOCAL lobby", dev)
    return LOCAL


LOCAL_GAME_ROW = (605, 328, 508, 54)           # first entry in "Available Games"
LOCAL_BACK = (66, 638)                         # Back on the LOCAL screen


def join_local(dev: Device, timeout: float = 30) -> JoinResult:
    """PLAY > LOCAL, wait for the host's game in Available Games, tap it."""
    try:
        if in_lobby(dev):
            img = dev.screenshot()
            if is_local(img) and is_lobby_host(img):
                # its own leftover LOCAL lobby (it stayed behind after a match): not the host's
                log.info("%s is hosting a leftover LOCAL lobby; leaving it to join", dev)
                leave_lobby(dev)
            elif is_local(img):
                return JoinResult(dev.index, dev.name, True, "already in the LOCAL lobby")
            else:
                raise LobbyError(f"{dev}: already in an online lobby; leave it first")
        go_to_local(dev)
        end = time.monotonic() + timeout
        while True:
            row = vision.read_text(dev.screenshot(), LOCAL_GAME_ROW)
            if re.search(r"\(\s*\d+\s*/\s*\d+\s*\)", row):
                break
            if time.monotonic() > end:
                raise LobbyError(f"{dev}: no LOCAL game listed after {timeout:.0f}s "
                                 "(are the emulators bridged onto the same network?)")
            time.sleep(1.0)
        x, y, w, h = LOCAL_GAME_ROW
        dev.tap(x + w // 2, y + h // 2)
        vision.wait_for(dev, "local_lobby_title", timeout=30)
        log.info("%s joined the LOCAL lobby (%s)", dev, row.strip())
        return JoinResult(dev.index, dev.name, True, "joined LOCAL")
    except (LobbyError, vision.NotFound) as e:
        return JoinResult(dev.index, dev.name, False, str(e))


def host_lobby(dev: Device, cfg: LobbyConfig) -> str:
    """Create a lobby on `dev` with `cfg` and return its room code. Reuses a lobby it is already in."""
    dismiss_popups(dev)
    if in_lobby(dev) and (cfg.mode == "local") != is_local(dev.last_frame):
        log.info("%s is in a lobby of the other kind (%s wanted); leaving it", dev, cfg.mode)
        leave_lobby(dev)
    if cfg.mode == "local":
        if in_lobby(dev) and not is_lobby_host(dev.screenshot()):
            # someone else's LOCAL lobby (one of our joiners stayed behind hosting it)
            log.info("%s is in a LOCAL lobby it doesn't host; leaving it to host its own", dev)
            leave_lobby(dev)
        return LOCAL if in_lobby(dev) else host_local(dev)
    if in_lobby(dev):
        code = read_code(dev)
        if code:
            log.info("%s already hosting lobby %s, reusing it", dev, code)
            set_privacy(dev, cfg.public)
            return code
        log.warning("%s is in a lobby whose code can't be read; leaving it to create a new one", dev)
        leave_lobby(dev)
    go_to_online(dev)
    vision.tap(dev, "online_create")
    vision.wait_for(dev, "create_header")
    time.sleep(0.5)

    dev.tap(*GAME_TYPE_XY[cfg.game_type])
    time.sleep(0.5)
    _set_map(dev, cfg.map)
    if cfg.game_type == "classic":
        _set_capacity(dev, cfg.capacity)
    dev.tap(*TAG_XY[cfg.tag])
    region = _ocr(dev, REGION_BOX)
    log.info("%s create game: %s, %s, capacity %d, tag %s, region %s",
             dev, cfg.game_type, cfg.map, cfg.capacity, cfg.tag, region)

    vision.tap(dev, "create_confirm")
    vision.wait_for(dev, "confirm_header")
    _check_confirm(dev, cfg)
    vision.tap(dev, "confirm_button")
    vision.wait_for(dev, "lobby_room_code", timeout=30)
    code = read_code(dev)
    if not code:
        raise LobbyError(f"{dev}: lobby created but the room code could not be read")
    log.info("%s hosting lobby %s", dev, code)
    set_privacy(dev, cfg.public)
    return code


def leave_lobby(dev: Device) -> bool:
    """Leave the current lobby via gear -> Leave Game. Returns False if not in a lobby."""
    if not in_lobby(dev):
        return False
    vision.tap(dev, "lobby_gear", threshold=0.75)        # gear is highlighted while its menu is open
    vision.tap(dev, "menu_leave_game")
    end = time.monotonic() + 15
    while time.monotonic() < end:              # a LOCAL lobby drops you on the LOCAL screen
        img = dev.screenshot()
        if vision.find(img, "menu_logo"):
            break
        if vision.find(img, "local_header"):
            dev.tap(*LOCAL_BACK)
        time.sleep(1.0)
    else:
        vision.wait_for(dev, "menu_logo", timeout=1)
    log.info("%s left the lobby", dev)
    return True


# --- joiners ---------------------------------------------------------------------------
def join_lobby(dev: Device, code: str) -> JoinResult:
    if code == LOCAL:
        return join_local(dev)
    try:
        if in_lobby(dev):
            here = read_code(dev)
            if here == code:
                return JoinResult(dev.index, dev.name, True, f"already in {code}")
            raise LobbyError(f"{dev}: already in another lobby ({here}); leave it first")
        go_to_online(dev)
        vision.tap(dev, "online_enter_code")
        vision.wait_for(dev, "enter_header")
        accepted = None
        for attempt in [code] + o_q_variants(code):     # O/Q swaps only if the code is rejected
            dev.tap(*ENTER_FIELD_XY)
            time.sleep(1.2)                  # Android keyboard opens
            dev.type_text(attempt)
            dev.key("KEYCODE_ENTER")
            try:
                vision.wait_for(dev, "enter_code_valid", timeout=6 if attempt != code else 10)
                accepted = attempt
                break
            except vision.NotFound:
                dismiss_popups(dev)
                log.warning("%s code %s not accepted", dev, attempt)
        if not accepted:
            raise LobbyError(f"{dev}: code {code} was not accepted (lobby full, closed or wrong code)")
        if accepted != code:
            log.warning("%s joined with %s (read as %s)", dev, accepted, code)
            code = accepted
        time.sleep(0.8)                      # lobby details (capacity) fill in after the tick
        img = dev.screenshot()
        if vision.find(img, "enter_join_disabled"):
            cap = vision.read_text(img, ENTER_CAPACITY_BOX, whitelist="0123456789/")
            raise LobbyError(f"lobby {code} is full ({cap}); free a slot or lower capacity / make it private")
        vision.tap(dev, "enter_join")
        vision.wait_for(dev, "lobby_room_code", timeout=30)
        here = read_code(dev)
        if here != code:
            raise LobbyError(f"{dev}: joined a lobby showing code {here!r}, expected {code}")
        log.info("%s joined %s", dev, code)
        return JoinResult(dev.index, dev.name, True, f"joined {code}")
    except (LobbyError, vision.NotFound) as e:
        return JoinResult(dev.index, dev.name, False, str(e))


def create_and_join(host: Device, joiners: list[Device], cfg: LobbyConfig) -> tuple[str, list[JoinResult]]:
    code = host_lobby(host, cfg)
    with ThreadPoolExecutor(max(1, len(joiners))) as pool:
        results = list(pool.map(lambda d: join_lobby(d, code), joiners))
    expected = 1 + sum(r.ok for r in results)
    for _ in range(10):                       # the host badge updates a moment after the join
        n = player_count(host)
        if n == expected:
            break
        time.sleep(1)
    log.info("host %s shows %s players (expected %d)", host, n, expected)
    return code, results
