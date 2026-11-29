"""Among Us multi-instance automation.

Usage:
    python mogus.py run     [--profile profiles/default.yaml]   launch + tile + lobby + settings
    python mogus.py lobby   [--profile ...]   create the lobby on the host, join from the rest
    python mogus.py settings [--profile ...]  apply account settings (all) + game options (host)
    python mogus.py capture [--instance 0] [--profile ...]  save one emulator's settings into the profile
    python mogus.py read-settings [--profile ...]  print current settings as profile YAML
    python mogus.py leave   [--profile ...]   every instance leaves its lobby
    python mogus.py check   [--profile ...]
    python mogus.py launch  [--profile ...] [--no-app]   (also tiles windows unless layout.enabled is false)
    python mogus.py layout  [--profile ...]
    python mogus.py ads
    python mogus.py quit    [--profile ...]
    python mogus.py start   [--profile ...]   tap START once the lobby is full (so nobody is dropped)
    python mogus.py practice [--start] [--profile ...]  you play the Impostor; AI crewmates (own accounts only)
    python mogus.py record  [--profile ...]   record the next match on every account (read-only)
    python mogus.py overlay                   per-account "AI on/off" switches on the emulator windows
"""
from __future__ import annotations

import argparse
import os
import logging
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import yaml

from core.ads import AdWatcher, close_ads
from core.device import Device
from core.launcher import check_resolutions, launch_all, memory_low
from core.layout import tile
from core.ldconsole import LDConsole
from core.lobby import LobbyError, dismiss_popups, host_lobby, join_lobby, leave_lobby, player_count
from core.lobby import LAST_MESSAGES, anticheat_dropped, join_cooldown_seconds
from core.lobby import go_to_local
from core.lobby import read_code as lobby_mod_read_code
from core.lobby import LOCAL_BACK
from core.crew import Practice, start_practice
from core.practice import TapWatcher, lobby_gate
from core.profile import load_profile
from core.profile_io import save_sections
from core.settings import apply_account, apply_game_options, read_account_live, read_game_options
from core import vision
from core.vision import NotFound, find, find_any

ROOT = Path(__file__).parent
log = logging.getLogger("mogus")


# ======================================================================================
# Run summary
# ======================================================================================
@dataclass
class Summary:
    phases: list[tuple[str, float, bool]] = field(default_factory=list)
    instances: dict[int, str] = field(default_factory=dict)        # index -> name
    status: dict[int, str] = field(default_factory=dict)           # index -> last status line
    code: str | None = None
    problems: list[str] = field(default_factory=list)
    t0: float = field(default_factory=time.monotonic)
    started: datetime = field(default_factory=datetime.now)

    def phase(self, name: str, seconds: float, ok: bool) -> None:
        self.phases.append((name, seconds, ok))

    @property
    def ok(self) -> bool:
        return not self.problems and all(ok for _, _, ok in self.phases)

    def print(self, log_path: Path) -> None:
        line = "=" * 64
        out = [line, f" {'DONE' if self.ok else 'FINISHED WITH PROBLEMS'}  "
                     f"({time.monotonic() - self.t0:.0f}s total)", line]
        for name, secs, ok in self.phases:
            out.append(f"  {'ok ' if ok else 'ERR'}  {name:<10} {secs:5.0f}s")
        if self.code:
            out.append(f"\n  Lobby code: {self.code}   (copied to the clipboard)")
        if self.status:
            out.append("")
            for i, name in self.instances.items():
                out.append(f"  [{i}] {name:<12} {self.status.get(i, '-')}")
        if self.problems:
            out.append("\n  Problems:")
            out += [f"   - {p}" for p in self.problems]
            out.append(f"\n  Screenshots: {ROOT / 'logs' / 'failures'}")
        out += [f"\n  Log: {log_path}", line]
        print("\n".join(out), flush=True)


def snapshot_all(devs: list[Device], tag: str) -> None:
    """Save a screenshot of every instance (used when a phase fails)."""
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    for d in devs:
        try:
            d.save_screenshot(ROOT / "logs" / "failures" / f"{ts}_{tag}_{d.index}.png")
        except Exception as e:      # instance down: nothing to capture
            log.debug("no screenshot of %s: %s", d, e)


def copy_to_clipboard(text: str) -> None:
    try:
        subprocess.run("clip", input=text.encode(), check=True, shell=True)
    except Exception as e:
        log.debug("clipboard copy failed: %s", e)


# ======================================================================================
# Phases
# ======================================================================================
def devices(ld: LDConsole, profile) -> list[Device]:
    return [Device(i, ld.info(i).name, profile.ldplayer_dir) for i in profile.instances]


GAME_COMPLETE_QUIT = (70, 567)


def start_overlay() -> None:
    """The per-account AI on/off switches (overlay.py); never let it stop a run."""
    try:
        import overlay
        overlay.launch_in_background()
    except Exception as e:                       # noqa: BLE001
        log.warning("couldn't start the AI switch overlay: %s", e)


def wait_ready(d: Device, timeout: float = 60, local: bool = False) -> bool:
    """On the menu or in a lobby (or, for LOCAL lobbies, already on the LOCAL screen)."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        dismiss_popups(d)
        img = d.screenshot()
        if find_any(img, ["menu_logo", "lobby_room_code"] + (["local_header"] if local else [])):
            return True
        m = find(img, "end_continue")
        if m:                                   # Victory/Defeat screen after a match
            d.tap(*m.center)
        elif find(img, "end_game_complete"):
            d.tap(*GAME_COMPLETE_QUIT)          # Game Complete (XP/beans): QUIT goes to the menu
        elif m := find(img, "end_play_again"):
            d.tap(*m.center)                    # LOCAL end screen: PLAY AGAIN goes back to the lobby
        elif find(img, "local_header"):
            d.tap(*LOCAL_BACK)                  # PLAY > LOCAL screen: back to the menu
        time.sleep(1)
    return False


def recover(d: Device) -> None:
    """Back out of a half-finished lobby step to a known screen (menu or lobby)."""
    for _ in range(4):
        dismiss_popups(d)
        img = d.screenshot()
        if find_any(img, ["menu_logo", "lobby_room_code"]):
            return
        if find(img, "confirm_header"):
            d.tap(1158, 30)                 # Confirm Settings: X
        elif find(img, "create_header"):
            d.tap(166, 42)                  # Create Game: BACK
        else:
            d.back()
        time.sleep(1.2)


def restart_app(ld: LDConsole, profile, d: Device) -> None:
    """Restart only Among Us (seconds, not a minute-long emulator restart). After being dropped
    from a LOCAL lobby the game can stop seeing LAN games until it's restarted."""
    log.warning("%s sees no LOCAL games; restarting Among Us on it", d)
    d.shell(f"am force-stop {profile.package}")
    time.sleep(1.0)
    ld.run_app(d.index, profile.package)
    if not wait_ready(d, local=True):
        log.warning("%s: Among Us not back on its menu after the restart", d)


def run_lobby(ld: LDConsole, profile, summary: Summary) -> bool:
    devs = devices(ld, profile)
    host = next(d for d in devs if d.index == profile.host_index)
    joiners = [d for d in devs if d is not host]
    with ThreadPoolExecutor(len(devs)) as pool:   # all at once (Among Us can take a moment to show its menu)
        ready = list(pool.map(lambda d: wait_ready(d, local=profile.lobby.mode == "local"), devs))
    for d, ok in zip(devs, ready):
        if not ok:
            summary.problems.append(f"[{d.index}] Among Us is not on its menu or in a lobby after 60s")
            snapshot_all(devs, "lobby")
            return False

    # LOCAL: the joiners open PLAY > LOCAL while the host is still creating the lobby
    early = None
    if profile.lobby.mode == "local":
        early = ThreadPoolExecutor(max(1, len(joiners)))
        for d in joiners:
            early.submit(lambda dev: (go_to_local(dev) if not find_any(dev.screenshot(), IN_LOBBY) else None), d)
    code = None
    for attempt in (1, 2, 3):
        try:
            code = host_lobby(host, profile.lobby)
            break
        except (LobbyError, NotFound) as e:
            log.warning("host attempt %d failed: %s", attempt, e)
            snapshot_all([host], f"host{attempt}")
            recover(host)
            wait = join_cooldown_seconds(host)
            if wait and attempt < 3:
                log.warning("Among Us join cooldown (left a match early); waiting %ds", wait)
                print(f"\n  Among Us says this account left a match early and must wait. "
                      f"Waiting {wait}s...\n", flush=True)
                time.sleep(wait)
                LAST_MESSAGES.pop(host.index, None)
            elif attempt >= 2:
                summary.problems.append(f"host [{host.index}] could not create the lobby: {e}")
                return False
    if early is not None:
        early.shutdown(wait=True)
    summary.code = code
    summary.status[host.index] = f"hosting {code}"
    copy_to_clipboard(code)

    pending = joiners
    for attempt in (1, 2):
        with ThreadPoolExecutor(max(1, len(pending))) as pool:
            results = list(pool.map(lambda d: join_lobby(d, code), pending))
        for r in results:
            summary.status[r.index] = r.message if r.ok else f"FAILED: {r.message}"
        failed = [d for d, r in zip(pending, results) if not r.ok]
        if not failed:
            break
        snapshot_all(failed, f"join{attempt}")
        if attempt == 1:
            log.warning("retrying join for %s", [d.index for d in failed])
            for d, r in zip(pending, results):
                if r.ok:
                    continue
                if "no LOCAL game listed" in r.message:
                    restart_app(ld, profile, d)
                else:
                    recover(d)
            pending = failed
        else:
            summary.problems += [f"[{d.index}] {summary.status[d.index]}" for d in failed]

    n = player_count(host)
    log.info("host shows %s players", n)
    return not summary.problems


APPLIED = ROOT / "state" / "settings_applied.json"   # fingerprint of what each account last got


def settings_fingerprint(profile, index: int) -> str:
    """What `settings` would set on this account: its account settings (+ game options on the
    host). Joiners take the host's game options with the lobby, so only the host needs those."""
    import hashlib
    import json
    want = {"account": profile.account_for(index).model_dump(mode="json", exclude_none=True)}
    if index == profile.host_index:
        want["game"] = profile.game_options.model_dump(mode="json", exclude_none=True)
    return hashlib.sha1(json.dumps(want, sort_keys=True).encode()).hexdigest()


def settings_unchanged(profile) -> bool:
    import json
    try:
        done = json.loads(APPLIED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return all(done.get(str(i)) == settings_fingerprint(profile, i) for i in profile.instances)


def remember_settings(profile, indexes) -> None:
    import json
    try:
        done = json.loads(APPLIED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        done = {}
    done.update({str(i): settings_fingerprint(profile, i) for i in indexes})
    APPLIED.parent.mkdir(parents=True, exist_ok=True)
    APPLIED.write_text(json.dumps(done, indent=1), encoding="utf-8")


def run_settings(ld: LDConsole, profile, summary: Summary) -> bool:
    """Account settings on every instance (in parallel), then game options on the host."""
    devs = devices(ld, profile)
    host = next(d for d in devs if d.index == profile.host_index)
    # The lobby panel is hidden while one of the lobby's own dialogs is open.
    not_in_lobby = [d.index for d in devs
                    if not find_any(d.screenshot(), ["lobby_room_code", "gs_title", "menu_leave_game"])]
    if not_in_lobby:
        summary.problems.append(f"instances {not_in_lobby} are not in a lobby; run `mogus.py lobby` first")
        return False
    with ThreadPoolExecutor(len(devs)) as pool:
        reports = list(pool.map(lambda d: apply_account(d, profile.account_for(d.index)), devs))
    reports.append(apply_game_options(host, profile.game_options))
    for r in reports:
        log.info("%s settings: %d changed %s, %d already right%s", r.device, len(r.changed),
                 r.changed or "", len(r.unchanged), "" if r.ok else f", PROBLEMS: {r.problems}")
        summary.problems += [f"{r.device}: {p}" for p in r.problems]
    changed = sum(len(r.changed) for r in reports)
    for d in devs:
        prev = summary.status.get(d.index, "")
        summary.status[d.index] = (prev + ", " if prev else "") + "settings applied"
    log.info("settings: %d value(s) changed", changed)
    if not all(r.ok for r in reports):
        snapshot_all(devs, "settings")
    else:
        remember_settings(profile, [d.index for d in devs])
    return all(r.ok for r in reports)


IN_LOBBY = ["lobby_room_code", "gs_title", "menu_leave_game"]   # lobby panel, or one of its dialogs


STABLE_SECONDS = 20       # Among Us' server anti-cheat drops a flagged joiner ~15 s after it joins
LOCAL_STABLE_SECONDS = 3  # LOCAL lobbies: no server, no anti-cheat
MAX_REJOINS = 3


def run_recheck(ld: LDConsole, profile, summary: Summary) -> bool:
    """Keep every joiner in the host's lobby until the lobby has held for STABLE_SECONDS.

    A joiner that drops out is rejoined, EXCEPT when Among Us' server anti-cheat removed it
    ("Server > Client DC because Hacking" in its game log, ~15 s after joining; the screen just
    says "You were kicked"). Those drops add to the account's ban points, and putting the account
    straight back in would invite another one, so it is left out and reported instead.
    """
    devs = devices(ld, profile)
    host = next(d for d in devs if d.index == profile.host_index)
    code = summary.code or (lobby_mod_read_code(host) if find_any(host.screenshot(), IN_LOBBY) else None)
    if not code:
        summary.problems.append(f"host [{host.index}] is not in a lobby any more")
        return False
    joiners = [d for d in devs if d is not host]
    # No server, no anti-cheat in a LOCAL lobby: a few seconds show everyone stayed
    stable = LOCAL_STABLE_SECONDS if profile.lobby.mode == "local" else STABLE_SECONDS
    rejoins = {d.index: 0 for d in joiners}
    flagged: list[Device] = []                     # removed by the anti-cheat; left out
    last_join = time.monotonic() - 5               # the joins/settings just before count as recent
    deadline = time.monotonic() + stable + 60 * MAX_REJOINS
    while time.monotonic() < deadline:
        watching = [d for d in joiners if d not in flagged]
        missing = [d for d in watching if not find_any(d.screenshot(), IN_LOBBY)]
        if missing:            # confirm with a second look: something can hide the panel for a frame
            time.sleep(1.5)
        dropped = [d for d in missing if not find_any(d.screenshot(), IN_LOBBY)]
        for d in dropped:
            if anticheat_dropped(d.game_log(summary.started)):
                flagged.append(d)
                dismiss_popups(d)
                summary.status[d.index] = "REMOVED by Among Us anti-cheat (not rejoined)"
                summary.problems.append(
                    f"[{d.index}] {d.name} was removed by Among Us' anti-cheat "
                    f"('DC because Hacking'). Not rejoined, to avoid more ban points.")
                log.warning("[%d] %s removed by the game's anti-cheat; leaving it out", d.index, d.name)
                snapshot_all([d], "anticheat")
                continue
            if rejoins[d.index] >= MAX_REJOINS:
                summary.problems.append(f"[{d.index}] keeps being dropped from {code} "
                                        f"(rejoined {MAX_REJOINS} times)")
                snapshot_all([d], "rejoin")
                return False
            rejoins[d.index] += 1
            log.warning("[%d] %s dropped from lobby %s; rejoin %d/%d", d.index, d.name, code,
                        rejoins[d.index], MAX_REJOINS)
            r = join_lobby(d, code)                # dismisses the "You were kicked" message first
            if r.ok and r.message.startswith("already in"):
                rejoins[d.index] -= 1              # it never actually left
                log.info("[%d] %s was still in the lobby after all", d.index, d.name)
                continue
            if not r.ok:
                recover(d)
                if "full" in r.message:
                    summary.problems.append(f"[{d.index}] was dropped and {r.message}")
                    return False
            last_join = time.monotonic()
        still_out = [d for d in dropped if d not in flagged]
        if not still_out and time.monotonic() - last_join >= stable:
            for d in joiners:
                if rejoins[d.index] and d not in flagged:
                    prev = summary.status.get(d.index, "")
                    summary.status[d.index] = ((prev + ", ") if prev else "") + \
                        f"rejoined {rejoins[d.index]}x after being dropped"
            log.info("lobby %s held %d of %d players for %ds", code, len(devs) - len(flagged),
                     len(devs), stable)
            return not flagged

        time.sleep(2)
    summary.problems.append(f"lobby {code} never held all players for {stable}s")
    return False


def run_launch(ld: LDConsole, profile, summary: Summary, start_app: bool = True) -> bool:
    problems = check_resolutions(ld, profile)
    if problems:
        summary.problems += problems + ["fix the resolutions above (launch.resolution in the profile)"]
        return False
    if profile.launch.close_ads:
        with AdWatcher() as ads:
            results = launch_all(ld, profile, start_app=start_app)
        log.info("closed %d ad window(s)", ads.closed)
    else:
        results = launch_all(ld, profile, start_app=start_app)
    for r in results:
        summary.status[r.index] = r.message if r.ok else f"FAILED: {r.message}"
        if not r.ok:
            summary.problems.append(f"[{r.index}] {r.message}")
    ok = all(r.ok for r in results)
    if profile.layout.enabled and any(r.ok for r in results):
        for p in tile(ld, profile):
            log.warning("layout: %s", p)
        if profile.launch.close_ads:
            close_ads()
    return ok


def capture(ld: LDConsole, profile, profile_path: str, index: int) -> int:
    """Save one emulator's current settings into the profile (account, plus game options if it hosts)."""
    d = Device(index, ld.info(index).name, profile.ldplayer_dir)
    try:
        img = d.screenshot()
    except Exception:
        log.error("instance %d (%s) isn't running. Start it, open Among Us and create a lobby first.",
                  index, d.name)
        return 1
    if not find_any(img, ["lobby_room_code", "gs_title", "menu_leave_game"]):
        log.error("[%d] %s is not in a lobby. In Among Us: PLAY > ONLINE > CREATE GAME, set things "
                  "up, then run capture again.", index, d.name)
        return 1
    sections = {"account": read_account_live(d)}
    if find(d.screenshot(), "lobby_edit"):          # only the host gets the EDIT button
        sections["game_options"] = read_game_options(d)
    else:
        log.info("[%d] %s isn't hosting this lobby, so only account settings are captured", index, d.name)
    missing = [f"{s}.{k}" for s, vals in sections.items() for k, v in vals.items() if v is None]
    if missing:
        log.warning("could not read %s; those lines are left as they were", missing)
    changes = save_sections(profile_path, sections)
    if not changes:
        print(f"\nProfile already matches {d.name}; nothing changed.")
    else:
        print(f"\nSaved {d.name}'s settings to {profile_path} (old file backed up in backups\\):")
        for section, lines in changes.items():
            print(f"  {section}:")
            for line in lines:
                print(f"    {line}")
    return 0


def read_settings(ld: LDConsole, profile) -> int:
    devs = devices(ld, profile)
    host = next(d for d in devs if d.index == profile.host_index)
    with ThreadPoolExecutor(len(devs)) as pool:
        accounts = dict(zip((d.index for d in devs), pool.map(read_account_live, devs)))
    opts = read_game_options(host)
    opts = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) for k, v in opts.items()}
    print(yaml.safe_dump({"accounts_now": {f"{d.index} {d.name}": accounts[d.index] for d in devs},
                          "game_options": opts}, sort_keys=False))
    return 0


def record(ld: LDConsole, profile) -> int:
    """Record the next match on every account: screenshots + touches, for building practice mode.

    Read-only: it never taps, moves or votes for any account, so it is fine in any lobby.
    Waits up to 30 min for the match to start, records until everyone is back in the
    lobby/menu (max 30 min), and saves JPEGs to captures/match_<time>/.
    """
    devs = devices(ld, profile)
    out = ROOT / "captures" / f"match_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    watchers = {d.index: TapWatcher(d) for d in devs}
    t0 = time.monotonic()
    print(f"\n  Recording to {out}\n  Read-only: nothing is tapped on any account. "
          "Play the next match as usual.\n", flush=True)
    started_at = None
    n = 0
    try:
        while True:
            now = time.monotonic()
            if (started_at or t0) + 30 * 60 < now:
                log.warning("record: time limit reached")
                break
            imgs = [d.screenshot() for d in devs]
            in_lobby = sum(bool(find_any(img, ["lobby_room_code", "menu_logo"])) for img in imgs)
            if started_at is None:
                if in_lobby == len(devs):          # not started yet
                    time.sleep(1.0)
                    continue
                started_at = now
                log.info("record: match started")
            for d, img in zip(devs, imgs):
                cv2.imwrite(str(out / f"{n:05d}_{d.index}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
            if in_lobby == len(devs):
                log.info("record: everyone is back in the lobby/menu")
                break
            time.sleep(1.0)
    finally:
        with open(out / "taps.txt", "w") as f:
            for i, w in watchers.items():
                w.close()
                for t, x, y in w.taps():
                    f.write(f"{t - t0:8.2f} {i} {x} {y}\n")
    log.info("recorded %d frames per account to %s", n, out)
    return 0


SETTLE_SECONDS = 15        # after the last join: presses 4.5-6 s after a join each lost a player (00:58)
FULL_MIN = 0.98            # "15/15" badge template: exactly 1.0 when full, 0.91 at 12/15
START_WAIT_MINUTES = 10
LOBBY_EVENT = re.compile(r"Player \d+ joined|disconnected: \d+")


def last_lobby_event(host: Device) -> datetime | None:
    """Time of the last join/drop in the host's game log (last 2 min), or None."""
    stamps = [l[:18] for l in host.game_log(datetime.now() - timedelta(minutes=2)) if LOBBY_EVENT.search(l)]
    if not stamps:
        return None
    return datetime.strptime(f"{datetime.now().year}-{stamps[-1]}", "%Y-%m-%d %H:%M:%S.%f")


def lobby_full(img, capacity: int) -> bool:
    """The lobby badge shows capacity/capacity. Template for 15/15 (OCR misreads it as 18/15)."""
    if capacity == 15:
        return find(img, "lobby_full_15", FULL_MIN, region=(1590, 290, 120, 50)) is not None
    m = re.fullmatch(r"(\d+)/(\d+)", vision.read_text(img, (1600, 298, 95, 32), whitelist="0123456789/"))
    return bool(m) and int(m.group(1)) == int(m.group(2)) == capacity


# Among Us host bug (seen 2026-11-25): a player joins and is gone ~0.2 s later, while the host
# is still sending their new character to everyone. The host logs
#   "WHAT!? child net obj on spawn with id 4, owner id N, and flags IsClientCharacter is now
#    null during serialize values"
# and keeps a half-built character: no name, default green, taking a slot. The next START
# removes it (it shows for one frame), the count changes, and the countdown is cancelled.
GHOST_MARK = "IsClientCharacter is now null"
GHOST_OWNER = re.compile(r"owner id (\d+)")


def ghost_owners(host: Device, since: datetime) -> set[str]:
    """Players whose character the host failed to build since `since` (see GHOST_MARK)."""
    return {m.group(1) for l in host.game_log(since) if GHOST_MARK in l
            and (m := GHOST_OWNER.search(l))}


def countdown_result(host: Device, seconds: float = 12, frames: list | None = None) -> str:
    """After START: 'started' (host left the lobby screen), 'cancelled' (START is back), or
    'timeout'. Polls fast, because a cancelled countdown flips back within half a second.
    Every screenshot taken is appended to `frames` (for explaining a cancel afterwards)."""
    end = time.monotonic() + seconds
    t0 = time.monotonic()
    counting = False                           # seen "STARTING IN" yet?
    while time.monotonic() < end:
        img = host.screenshot()
        if frames is not None:
            frames.append(img)
        if find(img, "lobby_starting"):
            counting = True
        elif find(img, "lobby_start"):
            # The button keeps saying START for a moment after the tap, before "STARTING IN"
            # is drawn; only a START that comes back after the countdown showed is a cancel.
            if counting:
                return "cancelled"
            if time.monotonic() - t0 > 2.5:
                return "not_registered"         # the tap never started a countdown
            time.sleep(0.2)
            continue
        if find_any(img, ["menu_logo", "popup_okay"]):
            return "host_dropped"              # the server threw the host out (see run_start)
        if not find_any(img, ["lobby_room_code", "lobby_starting"]):
            return "started"
        time.sleep(0.3)
    return "timeout"


NOTICES_BOX = (0, 80, 620, 300)           # left-side "X left the game" feed in the lobby


def explain_cancel(host: Device, press: int, tapped: datetime, frames: list, cap: int) -> None:
    """Record why a countdown was cancelled: the frames around it (captures/start_cancels/),
    the badge count, any "... left the game" notices, and the host's join/drop log lines."""
    for _ in range(2):                         # the notice feed updates a moment later
        time.sleep(0.3)
        frames.append(host.screenshot())
    out = ROOT / "captures" / "start_cancels"
    out.mkdir(parents=True, exist_ok=True)
    stamp = tapped.strftime("%Y%m%d-%H%M%S")
    for k, img in enumerate(frames):
        cv2.imwrite(str(out / f"{stamp}_press{press}_{k:02d}.png"), img)
    notices = sorted({line.strip() for img in frames[-3:]
                      for line in vision.read_text(img, NOTICES_BOX, single_line=False).splitlines()
                      if "left" in line.lower()})
    events = [l[6:18] + " " + LOBBY_EVENT.search(l).group(0) for l in host.game_log(tapped)
              if LOBBY_EVENT.search(l)]
    events += [l[6:18] + " broken character (owner " + m.group(1) + ")"
               for l in host.game_log(tapped) if GHOST_MARK in l and (m := GHOST_OWNER.search(l))]
    before = [l for l in host.game_log(tapped - timedelta(minutes=2)) if " joined" in l and l[:18] < tapped.strftime("%m-%d %H:%M:%S.%f")[:18]]
    gap = (tapped - datetime.strptime(f"{tapped.year}-{before[-1][:18]}", "%Y-%m-%d %H:%M:%S.%f")).total_seconds() if before else None
    log.info("  cancel %d: last join %s before the tap; lobby %s full when START came back; "
             "notices: %s; host log since the tap: %s; frames: %s", press,
             f"{gap:.1f}s" if gap is not None else "over 2 min",
             "still" if lobby_full(frames[-1], cap) else "NOT",
             "; ".join(notices) or "none", "; ".join(sorted(set(events))) or "nothing",
             out / f"{stamp}_press{press}_*.png")


def run_start(ld: LDConsole, profile) -> int:
    """Tap START on the host so the match actually begins and nobody is dropped by it.

    What goes wrong in a public lobby (seen on the host, 2026-11-25):
      * Any change in the player count during the 5 s countdown cancels it: "STARTING IN 5"
        flips back to START within half a second. Strangers join/leave every few seconds.
      * Anyone who joins during the countdown has no character yet and the host drops them
        at once ("A player without a character disconnected"): that is the "kick". A joiner
        the host never sets up is left hanging, and ~30 s later the server disconnects the
        HOST ("Timeout while waiting for player ID assignment"), taking the lobby down
        (everyone "left the game due to error"). Pressing START repeatedly makes this likely.
    So: wait until the lobby is FULL (nobody can join) and the last joiner has had
    SETTLE_SECONDS to load, tap START, and if a leave cancels the countdown, do it again as
    soon as the lobby is full and settled again, until START_WAIT_MINUTES is up.
    """
    devs = devices(ld, profile)
    host = next(d for d in devs if d.index == profile.host_index)
    cap = profile.lobby.capacity
    deadline = time.monotonic() + START_WAIT_MINUTES * 60
    print(f"\n  Waiting for the lobby to be full ({cap}/{cap}), then tapping START "
          f"(retries for up to {START_WAIT_MINUTES} min)...\n", flush=True)
    attempt = 0
    last_press: datetime | None = None
    while time.monotonic() < deadline:
        img = host.screenshot()
        if find(img, "lobby_starting"):                    # countdown already running
            result = countdown_result(host)
        elif find_any(img, ["menu_logo", "popup_okay"]):
            result = "host_dropped"
        elif not find(img, "lobby_start"):
            log.error("the host isn't showing START (not in a lobby, a menu is open, or it isn't the host)")
            return 1
        else:
            last = last_lobby_event(host)
            settled = last is None or (datetime.now() - last).total_seconds() >= SETTLE_SECONDS
            if not (lobby_full(img, cap) and settled):
                time.sleep(0.5)
                continue
            # A half-built "ghost" character (see GHOST_MARK) is cleaned up by the next START,
            # which changes the count and cancels that countdown. So a press made while a
            # ghost exists only clears it; the real start is the next press on a clean lobby.
            ghosts = ghost_owners(host, last_press or datetime.now() - timedelta(minutes=2))
            # The checks above take a moment; look again right before the tap, so a join or
            # leave in between doesn't get a press on a lobby that is no longer full/settled.
            fresh = host.screenshot()
            last = last_lobby_event(host)
            if not (find(fresh, "lobby_start") and lobby_full(fresh, cap)
                    and (last is None or (datetime.now() - last).total_seconds() >= SETTLE_SECONDS)):
                log.debug("lobby changed just before the tap; waiting again")
                time.sleep(0.3)
                continue
            attempt += 1
            tapped = last_press = datetime.now()
            host.tap(*find(fresh, "lobby_start").center)
            frames = [fresh]
            result = countdown_result(host, frames=frames)
            if ghosts:
                log.info("START press %d: clearing %d broken character(s) left by players %s -> %s",
                         attempt, len(ghosts), ", ".join(sorted(ghosts)), result)
            else:
                log.info("START press %d on a clean lobby: %s", attempt, result)
            if result == "cancelled":
                explain_cancel(host, attempt, tapped, frames, cap)
        if result == "started":
            log.info("match is starting")
            return 0
        if result == "host_dropped":
            why = [l[34:].strip() for l in host.game_log(datetime.now() - timedelta(minutes=1))
                   if "DC because" in l]
            log.error("the host was disconnected by the server%s", f": {why[-1]}" if why else "")
            return 1
        time.sleep(0.5)
    log.error("no START held within %d min (%d press(es), every countdown was cancelled; "
              "see captures\\start_cancels)", START_WAIT_MINUTES, attempt)
    return 1


PRACTICE_MAX_MINUTES = 45


def run_practice(ld: LDConsole, profile, tap_start: bool) -> int:
    """Practice mode: play the Impostor yourself; the AI drives the other accounts (crewmates).

    Only in a lobby holding nothing but your accounts (checked now, and again every 2 s until
    the match starts; at every meeting the voting screen must show only your accounts too).
    Your role comes from the loading screen: whichever account is made Impostor is yours to play.
    The crewmates walk between task rooms and, in meetings, vote exactly as you do (or skip).
    """
    devs = devices(ld, profile)
    host = next(d for d in devs if d.index == profile.host_index)
    pr = start_practice(devs, public_ok=True)
    if pr is None:
        print("\n  Practice mode only runs when the lobby holds just your own accounts.\n"
              "  Set one up with the practice profile (1 impostor):\n"
              "    .venv\\Scripts\\python.exe mogus.py run --profile profiles\\practice.yaml\n", flush=True)
        return 1
    if tap_start:
        m = find(host.screenshot(), "lobby_start")
        if m is None:
            log.error("the host isn't showing START")
            return 1
        host.tap(*m.center)
        log.info("tapped START")
    else:
        print("\n  Practice mode is ready. Press START on the host when you want to begin.\n", flush=True)
    # until the match starts: keep checking that nobody else has come in
    deadline = time.monotonic() + 30 * 60
    while True:
        img = host.screenshot()
        if not find_any(img, ["lobby_room_code", "lobby_start", "lobby_starting"]):
            break                                         # the match is starting
        if find_any(img, ["menu_logo", "popup_okay"]):
            log.error("the host left the lobby; practice mode stopped")
            return 1
        if not find(img, "lobby_starting"):               # (count reads are unreliable mid-countdown)
            gate = lobby_gate(devs, public_ok=True)
            if not gate.ok:
                log.error("practice mode stopped before the match: %s", gate.reason)
                return 1
        if time.monotonic() > deadline:
            log.error("the match didn't start within 30 minutes; practice mode stopped")
            return 1
        time.sleep(2)
    log.info("match starting; practice mode running")
    pr.run(timeout_minutes=PRACTICE_MAX_MINUTES)
    print_practice_log(pr)
    return 0


def print_practice_log(pr) -> None:
    print("\n  Practice match log:")
    for e in pr.events:
        print(f"   {e}")
    print(flush=True)


def run_practice_now(ld: LDConsole, profile) -> int:
    """Practice mode in a match that's already running (`practice --now`).

    There's no lobby left to count players in, so running this is your word that only your
    accounts are in the match. Roles are read from play (name colour, Impostor buttons), and the
    first meeting checks the voting screen: if it shows anyone else, the AI stops for good.
    """
    devs = devices(ld, profile)
    host = next(d for d in devs if d.index == profile.host_index)
    img = host.screenshot()
    if find_any(img, ["lobby_room_code", "lobby_start", "lobby_starting"]):
        print("\n  You're still in the lobby: use `mogus.py practice` (it checks the lobby first).\n",
              flush=True)
        return 1
    if find_any(img, ["menu_logo", "popup_okay"]):
        log.error("the host isn't in a match")
        return 1
    log.warning("practice mode taking over a running match: unchecked until the first meeting, "
                "which must show only your %d accounts", len(devs))
    pr = Practice(devs, unverified=True)
    pr.run(timeout_minutes=PRACTICE_MAX_MINUTES)
    print_practice_log(pr)
    return 0


# ======================================================================================
# CLI
# ======================================================================================
def setup_logging() -> Path:
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    path = logs / f"{datetime.now():%Y%m%d-%H%M%S}.log"
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
        handlers=[logging.FileHandler(path, encoding="utf-8")],
    )
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    logging.getLogger().addHandler(console)
    return path


def timed(summary: Summary, name: str, fn, *a) -> bool:
    t = time.monotonic()
    try:
        ok = fn(*a)
    except Exception as e:                  # never end a run with a bare traceback
        log.exception("%s crashed", name)
        summary.problems.append(f"{name} crashed: {e}")
        ok = False
    summary.phase(name, time.monotonic() - t, ok)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "check", "launch", "layout", "lobby", "settings",
                                        "capture", "read-settings", "leave", "quit", "ads", "record", "start",
                                        "practice", "overlay"])
    ap.add_argument("--profile", default=str(ROOT / "profiles" / "default.yaml"))
    ap.add_argument("--instance", type=int, help="capture: which emulator to read (default: the host)")
    ap.add_argument("--no-app", action="store_true", help="boot instances but don't start Among Us")
    ap.add_argument("--start", action="store_true", help="practice: tap START on the host for you")
    ap.add_argument("--no-report", action="store_true",
                    help="practice: the bots don't report bodies (also the control window's checkbox)")
    ap.add_argument("--now", action="store_true",
                    help="practice: take over a match that's already running (only your accounts in it)")
    ap.add_argument("--restart-if-low", action="store_true",
                    help="run: restart the emulators first if memory is running low (never mid-match)")
    ap.add_argument("--settings", action="store_true",
                    help="run: apply the settings even if the profile hasn't changed since last time")
    args = ap.parse_args()

    log_path = setup_logging()
    profile = load_profile(args.profile)
    ld = LDConsole(profile.ldplayer_dir)
    summary = Summary(instances={i: ld.info(i).name for i in profile.instances})

    cmd = args.command
    if cmd == "ads":
        log.info("closed %d ad window(s)", close_ads())
        return 0
    if cmd == "layout":
        problems = tile(ld, profile)
        if profile.launch.close_ads:
            close_ads()
        for p in problems:
            log.error(p)
        return 1 if problems else 0
    if cmd == "leave":
        devs = devices(ld, profile)
        host = next(d for d in devs if d.index == profile.host_index)
        for d in [d for d in devs if d is not host] + [host]:     # host last
            try:
                log.info("[%d] %s", d.index, "left lobby" if leave_lobby(d) else "not in a lobby")
            except NotFound as e:
                log.error("[%d] %s", d.index, e)
        return 0
    if cmd == "start":
        return run_start(ld, profile)
    if cmd == "overlay":
        import overlay
        return overlay.main()
    if cmd == "practice":
        if args.no_report:
            os.environ["MOGUS_REPORT_BODIES"] = "0"
        start_overlay()
        if args.now:
            return run_practice_now(ld, profile)
        return run_practice(ld, profile, args.start)
    if cmd == "record":
        return record(ld, profile)
    if cmd == "read-settings":
        return read_settings(ld, profile)
    if cmd == "capture":
        idx = profile.host_index if args.instance is None else args.instance
        return capture(ld, profile, args.profile, idx)
    if cmd == "quit":
        for i in profile.instances:
            ld.quit(i)
        log.info("quit sent to instances %s", profile.instances)
        return 0
    if cmd == "check":
        problems = check_resolutions(ld, profile)
        for p in problems:
            log.error(p)
        if not problems:
            log.info("all %d instances match the profile resolution", len(profile.instances))
        return 1 if problems else 0

    # run / launch / lobby / settings: phases with a summary at the end
    if cmd in ("run", "launch"):
        start_overlay()
        low = memory_low() if cmd == "run" else None
        if low and args.restart_if_low:          # between matches: an issue worth a restart
            log.warning("%s; restarting the emulators", low)
            for i in profile.instances:
                ld.quit(i)
            end = time.monotonic() + 90
            while time.monotonic() < end and any(ld.is_running(i) for i in profile.instances):
                time.sleep(2)
        elif low:
            log.warning("%s Add --restart-if-low (or restart them from the control window).", low)
        if timed(summary, "launch", run_launch, ld, profile, summary, not args.no_app) and cmd == "run":
            if timed(summary, "lobby", run_lobby, ld, profile, summary):
                if args.settings or not settings_unchanged(profile):
                    timed(summary, "settings", run_settings, ld, profile, summary)
                else:                            # every account still has what it was last given
                    log.info("settings: unchanged since they were last applied; skipped "
                             "(add --settings to apply them anyway)")
                timed(summary, "recheck", run_recheck, ld, profile, summary)
    elif cmd == "lobby":
        if timed(summary, "lobby", run_lobby, ld, profile, summary):
            timed(summary, "recheck", run_recheck, ld, profile, summary)
    elif cmd == "settings":
        timed(summary, "settings", run_settings, ld, profile, summary)
        timed(summary, "recheck", run_recheck, ld, profile, summary)
    summary.print(log_path)
    return 0 if summary.ok else 1


if __name__ == "__main__":
    sys.exit(main())
