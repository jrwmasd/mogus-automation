"""Test stand-in for YOU in practice mode: plays the Impostor account while `mogus.py practice`
drives the crewmates. Finds the Impostor from the reveal (the account that doesn't show
CREWMATE), waits, walks to the emergency button and calls a meeting, then votes for the
first other player (or presses Skip with "skip") and confirms.

    python tools/sim_impostor.py [skip]

Evidence goes to captures/sim_<time>/. Only for testing in a private, own-accounts lobby.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import vision, walk                                               # noqa: E402
from core.crew import in_meeting, match_over                                # noqa: E402
from core.device import Device                                              # noqa: E402
from core.practice import (CONFIRM_OFFSET, SKIP_CONFIRM, in_normal_play,     # noqa: E402
                           role_from_reveal, vote_panels)

LD = r"C:\LDPlayer\LDPlayer14"
devs = [Device(i, n, LD) for i, n in enumerate(["ises", "jrw", "prtcreo", "LDPlayer-3"])]
skip = "skip" in sys.argv[1:]
out = ROOT / "captures" / f"sim_{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True)


def say(*a):
    print(f"{datetime.now():%H:%M:%S} [you]", *a, flush=True)


def save(d, name):
    cv2.imwrite(str(out / f"{datetime.now():%H%M%S}_{d.index}_{name}.png"), d.screenshot())


# --- who am I? -------------------------------------------------------------------------------
crew, end = set(), time.monotonic() + 600
while time.monotonic() < end:
    for d in devs:
        if d.index not in crew and role_from_reveal(d.screenshot()):
            crew.add(d.index)
    if crew and all(in_normal_play(d.screenshot()) for d in devs if d.index not in crew):
        break
    time.sleep(0.3)
imps = [d for d in devs if d.index not in crew]
if len(imps) != 1:
    sys.exit(f"expected one Impostor, found {[d.name for d in imps]}")
me = imps[0]
say(f"I am {me.name}")
if "--no-meeting" in sys.argv[1:]:                           # drills: just tell who the Impostor is
    sys.exit(0)
time.sleep(60)                                               # let the crewmates wander
for d in devs:
    save(d, "wandering")

# --- call a meeting ---------------------------------------------------------------------------
for _ in range(25):
    img = me.screenshot()
    u = vision.find(img, "hud_use", 0.5)
    if u and u.score > 0.9:
        me.tap(*u.center); time.sleep(1.5); me.tap(860, 285)
        say("pressed the emergency button")
        break
    t = vision.find(img, "emergency_table", 0.6)
    if t is None:
        walk.walk_to(me, (897, 165), timeout=40); walk.close_map(me); continue
    walk.push_joystick(me, t.center[0] - 859, t.center[1] - 339, 0.25); time.sleep(0.3)
end = time.monotonic() + 90
while time.monotonic() < end and not vision.find(me.screenshot(), "meeting_skip", 0.8):
    time.sleep(0.3)
if not vision.find(me.screenshot(), "meeting_skip", 0.8):
    sys.exit("voting never opened")
time.sleep(2)

# --- vote ------------------------------------------------------------------------------------------
img = me.screenshot()


def red_name(p):
    a = img[p.y + 8:p.y + 40, p.x + 110:p.x + 295].astype(int)
    return int(((a[..., 2] > 180) & (a[..., 1] < 80) & (a[..., 0] < 80)).sum()) > 40


if skip:
    me.tap(*vision.find(img, "meeting_skip", 0.8).center); time.sleep(0.6)
    me.tap(*SKIP_CONFIRM)
    say("pressed SKIP VOTE and confirmed")
else:
    pick = [p for p in vote_panels(img) if not red_name(p)][0]
    me.tap(*pick.center); time.sleep(0.6)
    me.tap(pick.x + CONFIRM_OFFSET[0], pick.y + CONFIRM_OFFSET[1])
    say(f"voted for panel slot {pick.slot} and confirmed")
time.sleep(5)
for d in devs:
    save(d, "votes")
end = time.time() + 90                     # Voting Results waits for the host's PROCEED (v19a)
while time.time() < end:
    m = vision.find(me.screenshot(), "meeting_proceed")
    if m:
        time.sleep(3)
        me.tap(*m.center)
        say("pressed PROCEED")
        break
    time.sleep(1)
say("evidence:", out)
