"""Private session 1b: press the emergency button on one crewmate, then capture the vote
confirm buttons on two accounts (tap a panel / SKIP, screenshot, tap away: no vote cast)."""
import sys, time
from datetime import datetime
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import vision, walk                             # noqa: E402
from core.device import Device                            # noqa: E402
from core.practice import lobby_gate, vote_panels, in_normal_play   # noqa: E402

LD = r"C:\LDPlayer\LDPlayer14"
devs = [Device(i, n, LD) for i, n in enumerate(["ises", "jrw", "prtcreo", "LDPlayer-3"])]
caller = devs[int(sys.argv[1]) if len(sys.argv) > 1 else 2]
out = sorted((ROOT / "captures").glob("private1_*"))[-1]
def save(d, name):
    cv2.imwrite(str(out / f"{datetime.now():%H%M%S}_{d.index}_{name}.png"), d.screenshot())
def say(*a): print(f"{datetime.now():%H:%M:%S}", *a, flush=True)

if not vision.find(caller.screenshot(), "meeting_title", 0.8):
    for _ in range(12):                      # walk up to the table until USE lights up
        img = caller.screenshot()
        use = vision.find(img, "hud_use", 0.5)
        if use and use.score > 0.9:
            caller.tap(*use.center); time.sleep(1.5); break
        t = vision.find(img, "emergency_table", 0.6)
        if not t:
            say("emergency table not on screen"); break
        walk.push_joystick(caller, t.center[0] - 859, t.center[1] - 339, 0.25)
        time.sleep(0.3)
    save(caller, "emergency_panel")
    caller.tap(860, 285); say(f"[{caller.name}] pressed the emergency button")
    time.sleep(2); save(caller, "after_button")
end = time.monotonic() + 90
k = 0
while time.monotonic() < end:
    img = caller.screenshot()
    if k % 3 == 0:
        for d in devs:
            save(d, f"meet{k:03d}")
    k += 1
    if vision.find(img, "meeting_skip", 0.8):
        break
    if k > 8 and not vision.find(img, "meeting_title", 0.6) and in_normal_play(img):
        say("meeting over without SKIP VOTE being seen"); break
    time.sleep(0.4)
voters = [d for d in devs if vision.find(d.screenshot(), "meeting_skip", 0.8)]
say("voting open on", [d.name for d in voters])
for d in voters[:2]:
    img = d.screenshot(); panels = vote_panels(img)
    save(d, "vote_open")
    d.tap(*panels[1].center); time.sleep(0.6); save(d, "vote_panel_selected")
    d.tap(859, 30); time.sleep(0.6); save(d, "vote_panel_tapped_away")
    sk = vision.find(d.screenshot(), "meeting_skip", 0.8)
    if sk:
        d.tap(*sk.center); time.sleep(0.6); save(d, "vote_skip_selected")
        d.tap(859, 30); time.sleep(0.6); save(d, "vote_skip_tapped_away")
say("done", out)
