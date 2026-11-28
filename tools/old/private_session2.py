"""Private session 2: the crewmate AI drives every crewmate while this script plays "you" on
the Impostor account: after a while it presses the emergency button, then votes for one
crewmate and confirms. Evidence (screens, AI event log) goes to captures/private2_<time>/.

    python tools/private_session2.py IMPOSTOR_INDEX TARGET_NAME   (roles already known)
"""
import logging, sys, threading, time
from datetime import datetime
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import vision, walk                                         # noqa: E402
from core.crew import Practice, in_meeting                            # noqa: E402
from core.device import Device                                        # noqa: E402
from core.practice import lobby_gate, vote_panels, CONFIRM_OFFSET     # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
LD = r"C:\LDPlayer\LDPlayer14"
devs = [Device(i, n, LD) for i, n in enumerate(["ises", "jrw", "prtcreo", "LDPlayer-3"])]
imp, target = int(sys.argv[1]), sys.argv[2]
out = ROOT / "captures" / f"private2_{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True)
def save(d, name): cv2.imwrite(str(out / f"{datetime.now():%H%M%S}_{d.index}_{name}.png"), d.screenshot())

pr = Practice(devs, roles={d.index: ("impostor" if d.index == imp else "crewmate") for d in devs})
ai = threading.Thread(target=pr.run, kwargs={"timeout_minutes": 6}, daemon=True)
ai.start()
human = devs[imp]
time.sleep(30)                                            # let the bots wander for a while
for d in devs:
    save(d, "wandering")
for _ in range(15):                                       # "you" walk to the table and call a meeting
    img = human.screenshot()
    u = vision.find(img, "hud_use", 0.5)
    if u and u.score > 0.9:
        human.tap(*u.center); time.sleep(1.5); human.tap(860, 285); break
    t = vision.find(img, "emergency_table", 0.6)
    if t is None:
        walk.walk_to(human, walk.ROOMS["Cafeteria"], timeout=30); walk.close_map(human); continue
    walk.push_joystick(human, t.center[0] - 859, t.center[1] - 339, 0.25); time.sleep(0.3)
end = time.monotonic() + 90
while time.monotonic() < end and not vision.find(human.screenshot(), "meeting_skip", 0.8):
    time.sleep(0.3)
time.sleep(2)
img = human.screenshot()
names = {}
import pytesseract
for p in vote_panels(img):
    names[p.slot] = vision.read_text(img, (p.x + 110, p.y + 8, 180, 26))
print("panels:", names, flush=True)
pick = next((p for p in vote_panels(img) if target.lower() in names[p.slot].lower()), None)
if pick is None:
    sys.exit(f"no panel named {target}")
save(human, "you_before")
human.tap(*pick.center); time.sleep(0.6); save(human, "you_selected")
human.tap(pick.x + CONFIRM_OFFSET[0], pick.y + CONFIRM_OFFSET[1]); time.sleep(0.8); save(human, "you_confirmed")
print("you voted for", names[pick.slot], flush=True)
time.sleep(4)
for d in devs:
    save(d, "after_votes")
end = time.monotonic() + 40
while time.monotonic() < end and in_meeting(human.screenshot()):
    for d in devs[:1]:
        save(d, "meeting")
    time.sleep(2)
pr.stop.set()
ai.join(timeout=60)
(out / "ai_events.txt").write_text("\n".join(pr.events), encoding="utf-8")
print("\n".join(pr.events))
print("evidence:", out)
