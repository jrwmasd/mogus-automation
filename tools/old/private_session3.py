"""Private session 3: full crewmate-AI proof from the lobby.

Gate check -> START -> the AI reads roles from the reveal, drives every crewmate (walking), and
copies "your" vote. This script plays "you" on whichever account the reveal made Impostor: it
waits, calls an emergency meeting, votes for the first other player and confirms. Evidence
in captures/private3_<time>/ (screens + ai_events.txt + log.txt).
"""
import logging, sys, threading, time
from datetime import datetime
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import vision, walk                                         # noqa: E402
from core.crew import in_meeting, start_practice                      # noqa: E402
from core.device import Device                                        # noqa: E402
from core.practice import vote_panels, CONFIRM_OFFSET, pending_choice  # noqa: E402

LD = r"C:\LDPlayer\LDPlayer14"
devs = [Device(i, n, LD) for i, n in enumerate(["ises", "jrw", "prtcreo", "LDPlayer-3"])]
out = ROOT / "captures" / f"private3_{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                    handlers=[logging.FileHandler(out / "log.txt"), logging.StreamHandler(sys.stdout)])
say = logging.getLogger("session3").info
def save(d, name): cv2.imwrite(str(out / f"{datetime.now():%H%M%S}_{d.index}_{name}.png"), d.screenshot())

pr = start_practice(devs)
if pr is None:
    sys.exit("gate closed")
host = devs[0]
host.tap(*vision.find(host.screenshot(), "lobby_start").center)
say("tapped START")
ai = threading.Thread(target=pr.run, kwargs={"timeout_minutes": 8}, daemon=True)
ai.start()
while pr.human is None and ai.is_alive():
    time.sleep(0.5)
human = pr.human
if human is None:
    sys.exit("no single Impostor among the accounts")
say(f"'you' are {human.name} (Impostor); bots: {[d.name for d in pr.bots]}")
time.sleep(60)
for d in devs:
    save(d, "wandering")
for _ in range(20):                                       # "you" call a meeting from the table
    img = human.screenshot()
    u = vision.find(img, "hud_use", 0.5)
    if u and u.score > 0.9:
        human.tap(*u.center); time.sleep(1.5); save(human, "emergency_panel"); human.tap(860, 285); break
    t = vision.find(img, "emergency_table", 0.6)
    if t is None:
        walk.walk_to(human, (897, 165), timeout=40); walk.close_map(human); continue
    walk.push_joystick(human, t.center[0] - 859, t.center[1] - 339, 0.25); time.sleep(0.3)
end = time.monotonic() + 90
while time.monotonic() < end and not vision.find(human.screenshot(), "meeting_skip", 0.8):
    time.sleep(0.3)
time.sleep(2)
img = human.screenshot()
def red_name(p):
    a = img[p.y + 8:p.y + 40, p.x + 110:p.x + 295].astype(int)
    return int(((a[..., 2] > 180) & (a[..., 1] < 80) & (a[..., 0] < 80)).sum()) > 40
others = [p for p in vote_panels(img) if not red_name(p)]
save(human, "you_before")
if "skip" in sys.argv[1:]:
    from core.practice import SKIP_CONFIRM
    human.tap(*vision.find(img, "meeting_skip", 0.8).center); time.sleep(0.6); save(human, "you_selected")
    human.tap(*SKIP_CONFIRM); time.sleep(0.8); save(human, "you_confirmed")
    say("'you' pressed SKIP VOTE and confirmed")
else:
    pick = others[0]
    human.tap(*pick.center); time.sleep(0.6); save(human, "you_selected")
    human.tap(pick.x + CONFIRM_OFFSET[0], pick.y + CONFIRM_OFFSET[1]); time.sleep(0.8); save(human, "you_confirmed")
    say(f"'you' voted for panel slot {pick.slot}")
say(f"your SKIP VOTE button still showing after confirming: {vision.find(human.screenshot(), 'meeting_skip', 0.8) is not None}")
time.sleep(5)
for d in devs:
    save(d, "after_votes")
while in_meeting(human.screenshot()):
    if vision.find(human.screenshot(), "meeting_title", 0.8) is None:
        break
    time.sleep(1)
    save(human, "meeting_end")
time.sleep(20)
for d in devs:
    save(d, "after_meeting")
pr.stop.set()
ai.join(timeout=60)
(out / "ai_events.txt").write_text("\n".join(pr.events), encoding="utf-8")
say("AI events:\n" + "\n".join(pr.events))
say(f"evidence: {out}")
