"""Walking benchmark in Freeplay (PLAY > PRACTICE > The Skeld): single-player, no lobby, no timer.
With --match it runs in a LOCAL match instead, at the lobby's player speed (1.5x in your profiles).

Every emulator walks a tour of all rooms and sabotage consoles at the same time. Per walk it
records the time, the planned route length, the effective speed (planned length / time) and every
bump (sidestep or back-off) with where it happened. Output in captures/walk_bench/<time>/:
results.jsonl, summary.txt and heatmap.png (trails, with bumps circled).

    python tools/walk_bench.py [--instances 0 1 2 3] [--rounds 1]

Refuses to start on an emulator that is already in a match (only Freeplay is driven).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import lobby, sabotage, vision, walk          # noqa: E402
from core.device import Device                          # noqa: E402
from core.ldconsole import LDConsole                    # noqa: E402
from core.profile import load_profile                   # noqa: E402

PRACTICE_BUTTON = (1280, 571)          # PLAY panel: PRACTICE (under ONLINE)
END_QUIT = (80, 580)                   # Victory/Defeat screen: QUIT
TARGETS = [(name, name) for name in walk.ROOMS] + [
    (f"{which} console {k + 1}", spot) for which, spots in sabotage.SPOTS.items()
    for k, spot in enumerate(spots)]
COLOURS = [(255, 200, 0), (0, 220, 0), (255, 0, 255), (0, 160, 255)]   # BGR per instance


def enter_freeplay(dev: Device, timeout: float = 90) -> None:
    """From the menu, a lobby, the LOCAL screen or an end screen into Freeplay on The Skeld."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        lobby.dismiss_popups(dev)
        img = dev.screenshot()
        if vision.find(img, "hud_notes") or walk.map_is_open(img):
            return
        if vision.find(img, "freeplay_skeld"):
            dev.tap(*vision.find(img, "freeplay_skeld").center)
            vision.wait_for(dev, "hud_notes", timeout=40)
            time.sleep(2)
            return
        if vision.find(img, "end_play_again") or vision.find(img, "end_continue"):
            dev.tap(*END_QUIT)
        elif vision.find(img, "local_header"):
            dev.tap(*lobby.LOCAL_BACK)
        elif vision.find(img, "lobby_room_code"):
            lobby.leave_lobby(dev)
        elif vision.find(img, "play_local") or vision.find(img, "play_online"):
            dev.tap(*PRACTICE_BUTTON)
        elif vision.find(img, "menu_play"):
            vision.tap(dev, "menu_play")
        time.sleep(1.5)
    raise RuntimeError(f"{dev}: couldn't get into Freeplay")


def start_local_match(devs: list[Device], host_index: int) -> list[Device] | None:
    """Press START in a LOCAL lobby (never online: no other players, no anti-cheat), wait for the
    match, return the crewmates (the Impostor account just stands still)."""
    from core.practice import impostor_signs, in_normal_play
    host = next(d for d in devs if d.index == host_index)
    if not lobby.is_local(host.screenshot()):
        print("the host isn't in a LOCAL lobby: --match only runs in LOCAL lobbies")
        return None
    vision.tap(host, "lobby_start", timeout=20)
    end = time.monotonic() + 60
    while time.monotonic() < end and not all(in_normal_play(d.screenshot()) for d in devs):
        time.sleep(1)
    time.sleep(2)
    imps = [d for d in devs if impostor_signs(d.screenshot())]
    crew = [d for d in devs if d not in imps]
    print(f"match on; Impostor {[d.name for d in imps]} stands still, touring {[d.name for d in crew]}",
          flush=True)
    return crew


DOOR_BUTTONS = {"Cafeteria": (899, 165), "Storage": (868, 508), "MedBay": (684, 271),
                "Electrical": (665, 443)}         # on the Impostor's sabotage map


def shut_doors(imp: Device, deadline: float, every: float = 20.0) -> None:
    time.sleep(8)
    while time.monotonic() < deadline:
        imp.tap(1405, 605); time.sleep(1.2)       # SABOTAGE: the sabotage map
        for xy in DOOR_BUTTONS.values():
            imp.tap(*xy); time.sleep(0.3)
        walk.close_map(imp)
        print(f"{datetime.now():%H:%M:%S} [impostor] shut the doors", flush=True)
        time.sleep(every)


def leave_local_match(devs: list[Device], host_index: int) -> None:
    host = next(d for d in devs if d.index == host_index)
    for d in [d for d in devs if d is not host] + [host]:          # the host last
        try:                                     # one emulator dropping off adb mustn't keep
            walk.close_map(d)                    # the others in the match
            d.tap(1573, 52); time.sleep(1.0); d.tap(858, 545); time.sleep(0.5)
        except Exception as e:                   # noqa: BLE001
            print(f"{d.name}: couldn't leave ({e})", flush=True)


def route_length(a, b) -> float:
    r = walk.plan_route(a, b)
    return sum(math.dist(p, q) for p, q in zip(r, r[1:])) if len(r) > 1 else 0.0


def tour(dev: Device, rounds: int, out: list, lock: threading.Lock, bg: dict,
         deadline: float, log_path: Path) -> None:
    k = dev.index * 5
    order = TARGETS[k:] + TARGETS[:k]                   # each emulator starts somewhere else
    for _ in range(rounds):
        for name, goal in order:
            if time.monotonic() >= deadline:
                walk.close_map(dev)
                return
            m = walk.open_map(dev)
            if m is None:
                time.sleep(1)
                continue
            bg.setdefault("img", m)
            start = walk.own_position(m, walk.ICON_COLOURS.get(dev.serial))
            target = goal if isinstance(goal, str) else walk.on_floor(goal)
            planned = route_length(start, walk.ROOMS[goal] if isinstance(goal, str) else target) if start else None
            events: list = []
            t0 = time.monotonic()
            res = walk.walk_to(dev, goal, arrive_px=22 if isinstance(goal, str) else 12,
                               timeout=60, events=events,
                               keep_going=lambda: time.monotonic() < deadline)
            if res.reason == "stopped by the caller":
                break                                   # time's up: this walk doesn't count
            took = time.monotonic() - t0
            row = {"instance": dev.index, "name": dev.name, "target": name, "start": start,
                   "reached": res.reached, "reason": res.reason, "seconds": round(took, 1),
                   "planned_px": round(planned) if planned else None,
                   "speed": round(planned / took, 1) if planned and res.reached else None,
                   "bumps": events, "trail": res.trail or []}
            with lock:
                out.append(row)
                with open(log_path, "a", encoding="utf-8") as f:      # saved as we go
                    f.write(json.dumps(row) + "\n")
            print(f"{datetime.now():%H:%M:%S} [{dev.name}] {name}: "
                  f"{'arrived' if res.reached else res.reason} in {took:.1f}s"
                  f"{f', {row["speed"]} px/s' if row['speed'] else ''}"
                  f"{f', {len(events)} bump(s)' if events else ''}", flush=True)
    walk.close_map(dev)


def summarise(rows: list) -> str:
    lines = []
    arrived = [r for r in rows if r["reached"]]
    bumped = [r for r in rows if r["bumps"]]
    speeds = sorted(r["speed"] for r in arrived if r["speed"])
    doors = sum(1 for r in rows for e in r["bumps"] if e[0] == "door_wait")
    lines.append(f"waited at shut doors: {doors} time(s)") if doors else None
    lines.append(f"walks: {len(rows)}, arrived: {len(arrived)} ({100 * len(arrived) / max(1, len(rows)):.0f}%), "
                 f"with a bump: {len(bumped)} ({100 * len(bumped) / max(1, len(rows)):.0f}%), "
                 f"back-offs: {sum(1 for r in rows for e in r['bumps'] if e[0] == 'back_off')}")
    if speeds:
        lines.append(f"effective speed (planned px / s): mean {sum(speeds) / len(speeds):.1f}, "
                     f"median {speeds[len(speeds) // 2]:.1f}, slowest {speeds[0]:.1f}, fastest {speeds[-1]:.1f}")
    best = max(speeds) if speeds else 1
    slow = [r for r in arrived if r["speed"] and r["speed"] < best / 1.5]
    lines.append(f"walks slower than 1.5x the best speed: {len(slow)}")
    for r in sorted(slow, key=lambda r: r["speed"])[:8]:
        lines.append(f"   {r['name']:>10} -> {r['target']:<18} {r['speed']:5.1f} px/s  {r['seconds']}s  "
                     f"bumps {len(r['bumps'])}")
    failed = [r for r in rows if not r["reached"]]
    for r in failed:
        lines.append(f"   FAILED {r['name']} -> {r['target']}: {r['reason']}")
    spots = Counter((round(e[1][0] / 20) * 20, round(e[1][1] / 20) * 20) for r in rows for e in r["bumps"])
    lines.append("bump spots (map px, 20 px cells), most first:")
    for (x, y), n in spots.most_common(12):
        lines.append(f"   ({x}, {y}): {n}  [{walk.room_at(x, y) or 'corridor'}]")
    return "\n".join(lines)


def heatmap(rows: list, bg, path: Path) -> None:
    img = bg.copy() if bg is not None else None
    if img is None:
        return
    for r in rows:
        pts = [tuple(p) for p in r["trail"]]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, COLOURS[r["instance"] % 4], 2)
    for r in rows:
        for kind, (x, y), _ in r["bumps"]:
            cv2.circle(img, (int(x), int(y)), 9 if kind == "back_off" else 5,
                       (0, 0, 255) if kind == "back_off" else (0, 140, 255), 2)
    cv2.imwrite(str(path), img)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, nargs="*")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=None, help="stop after this long")
    ap.add_argument("--in-freeplay", action="store_true",
                    help="the emulators already in a game are in Freeplay (not a match)")
    ap.add_argument("--doors", action="store_true",
                    help="--match: the Impostor shuts the Cafeteria/Storage/MedBay/Electrical doors every 20 s")
    ap.add_argument("--match", action="store_true",
                    help="from a LOCAL lobby: start a match and tour the crewmates at match speed")
    args = ap.parse_args()
    profile = load_profile(ROOT / "profiles" / "default.yaml")
    names = {i.index: i.name for i in LDConsole(profile.ldplayer_dir).list2()}
    idx = args.instances if args.instances else profile.instances
    devs = [Device(i, names.get(i, str(i)), profile.ldplayer_dir) for i in idx]
    busy = [d.name for d in devs if vision.find(d.screenshot(), "hud_notes")]
    if args.match:
        crew = start_local_match(devs, profile.host_index)
        if crew is None:
            return 2
        imp = [d for d in devs if d not in crew]
    elif busy and not args.in_freeplay:
        print(f"already in a game: {busy}. If that's Freeplay, add --in-freeplay; "
              "this tool never drives a real match.")
        return 2
    out_dir = ROOT / "captures" / "walk_bench" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True)
    if not args.match:
        threads = [threading.Thread(target=enter_freeplay, args=(d,)) for d in devs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        crew = devs
    walk.ICON_COLOURS.clear()
    walk.ICON_ANCHORS.clear()
    walk.resume()
    rows: list = []
    lock = threading.Lock()
    bg: dict = {}
    deadline = time.monotonic() + (args.minutes * 60 if args.minutes else 10 ** 9)
    threads = [threading.Thread(target=tour, args=(d, args.rounds, rows, lock, bg, deadline,
                                                     out_dir / "results.jsonl"), daemon=True)
               for d in crew]
    if args.match and args.doors and imp:
        threading.Thread(target=shut_doors, args=(imp[0], deadline), daemon=True).start()
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(0.5)
    except KeyboardInterrupt:
        print("stopped early: summarising what's done", flush=True)
    walk.release_all()
    leave_local_match(devs, profile.host_index)   # a match or Freeplay: leave it (so the next
                                                  # lobby setup doesn't find them in a game)
    text = summarise(rows)
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")
    heatmap(rows, bg.get("img"), out_dir / "heatmap.png")
    print("\n" + text + f"\n\nresults: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
