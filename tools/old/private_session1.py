"""Private-lobby session 1 (only your own accounts): learn what's still unknown.

    python tools/private_session1.py

Refuses unless the own-accounts gate is open. Then: taps START on the host, records every
account's role reveal, checks role detection during play, walks one crewmate to Admin and back,
calls an emergency meeting from another crewmate, and during voting taps one panel and SKIP on
two accounts (screenshots of the confirm buttons, then taps away: no vote cast).
Everything goes to captures/private1_<time>/ with a log.
"""
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import vision, walk                                           # noqa: E402
from core.device import Device                                          # noqa: E402
from core.practice import (impostor_signs, in_normal_play, lobby_gate,  # noqa: E402
                           role_from_reveal, vote_panels)

LD = r"C:\LDPlayer\LDPlayer14"
devs = [Device(i, n, LD) for i, n in enumerate(["ises", "jrw", "prtcreo", "LDPlayer-3"])]
out = ROOT / "captures" / f"private1_{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True)
logf = open(out / "log.txt", "w", encoding="utf-8")


def say(*a):
    line = f"{datetime.now():%H:%M:%S} " + " ".join(str(x) for x in a)
    print(line, flush=True)
    logf.write(line + "\n")
    logf.flush()


def save(d, name, img=None):
    cv2.imwrite(str(out / f"{datetime.now():%H%M%S}_{d.index}_{name}.png"), d.screenshot() if img is None else img)


gate = lobby_gate(devs)
say("gate:", gate)
if not gate.ok:
    sys.exit("gate closed; not doing anything")

host = devs[0]
m = vision.find(host.screenshot(), "lobby_start")
if not m:
    sys.exit("host isn't showing START")
host.tap(*m.center)
say("tapped START")

# --- reveal: record every account until each has left the reveal -----------------------
roles = {}
t0 = time.monotonic()
k = 0
while time.monotonic() - t0 < 25 and len(roles) < 4:
    for d in devs:
        if d.index in roles:
            continue
        img = d.screenshot()
        if k % 2 == 0:
            save(d, f"reveal{k:03d}", img)
        if role_from_reveal(img):
            roles[d.index] = "crewmate"
        elif in_normal_play(img):
            roles[d.index] = "not crewmate (no CREWMATE reveal seen)"
    k += 1
for d in devs:
    roles.setdefault(d.index, "not crewmate (no CREWMATE reveal seen)")
say("roles from the reveal:", {devs[i].name: r for i, r in roles.items()})

# --- play: role checks ------------------------------------------------------------------------
end = time.monotonic() + 30
while time.monotonic() < end and not all(in_normal_play(d.screenshot()) for d in devs):
    time.sleep(1)
for d in devs:
    img = d.screenshot()
    save(d, "play", img)
    say(f"[{d.name}] normal play={in_normal_play(img)} impostor signs={impostor_signs(img)}")
crew = [d for d in devs if roles[d.index] == "crewmate"]
if len(crew) < 2:
    sys.exit("need two crewmates for the walk + meeting steps")
walker, caller = crew[0], crew[1]

# --- walking (in a thread) while another crewmate calls a meeting ----------------------------
def walk_job():
    for room in ("Admin", "Cafeteria"):
        img = walk.open_map(walker)
        if img is not None:
            save(walker, f"walk_{room}_start", img)
        t = time.monotonic()
        res = walk.walk_to(walker, walk.ROOMS[room], keep_going=lambda: in_normal_play(walker.screenshot())
                           or walk.map_is_open(walker.screenshot()), timeout=50)
        save(walker, f"walk_{room}_end")
        say(f"[{walker.name}] walk to {room}: reached={res.reached} in {time.monotonic() - t:.0f}s "
            f"({res.reason}) at {res.position} = {walk.room_at(*res.position) if res.position else None}")
        if not res.reached:
            break
    walk.close_map(walker)


wt = threading.Thread(target=walk_job)
wt.start()
wt.join(timeout=110)
say("walk thread finished" if not wt.is_alive() else "walk thread still running (timed out)")

# emergency meeting: the caller is still at the table where everyone spawns
time.sleep(1)
img = caller.screenshot()
save(caller, "before_emergency", img)
use = vision.find(img, "hud_use", 0.8)
if use:
    caller.tap(*use.center)
    say(f"[{caller.name}] tapped USE (emergency button?)")
time.sleep(1.5)
save(caller, "after_use")
img = caller.screenshot()
# the emergency panel has a big red button in the middle; tap it if it opened
caller.tap(859, 400)
say(f"[{caller.name}] tapped the middle of the screen (emergency panel button)")

# --- meeting: capture the confirm buttons ------------------------------------------------------
end = time.monotonic() + 90
while time.monotonic() < end and not vision.find(caller.screenshot(), "meeting_skip", 0.8):
    time.sleep(0.5)
if not vision.find(caller.screenshot(), "meeting_skip", 0.8):
    say("voting never opened")
    sys.exit(0)
say("voting open")
voters = [d for d in devs if vision.find(d.screenshot(), "meeting_skip", 0.8)]
for d in voters[:2]:
    img = d.screenshot()
    panels = vote_panels(img)
    save(d, "vote_open", img)
    say(f"[{d.name}] {len(panels)} panels; tapping panel slot {panels[1].slot}")
    d.tap(*panels[1].center)
    time.sleep(0.6)
    save(d, "vote_panel_selected")
    d.tap(859, 30)
    time.sleep(0.6)
    save(d, "vote_panel_tapped_away")
    sk = vision.find(d.screenshot(), "meeting_skip", 0.8)
    if sk:
        d.tap(*sk.center)
        time.sleep(0.6)
        save(d, "vote_skip_selected")
        d.tap(859, 30)
        time.sleep(0.6)
        save(d, "vote_skip_tapped_away")
say("done; files in", out)
