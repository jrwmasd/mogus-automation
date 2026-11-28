"""One-off probe on ONE account during the next match, to learn the map and the vote buttons.

    python tools/probe_match.py [instance=1]

During normal play: opens the map once, screenshots it, closes it.
At the first meeting where the account can vote: taps SKIP VOTE, screenshots the confirm
buttons, taps away to cancel; then the same on the first other player's panel.
It never taps a confirm button, so no vote is cast. Screens go to captures/probe_<time>/.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import vision                                   # noqa: E402
from core.device import Device                            # noqa: E402
from core.practice import in_normal_play, vote_panels     # noqa: E402

MAP_BUTTON = (1668, 52)          # top-right map icon in normal play
NEUTRAL = (859, 30)              # top edge of the tablet: nothing to select there

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
dev = Device(idx, f"instance{idx}", r"C:\LDPlayer\LDPlayer14")
out = Path(__file__).resolve().parent.parent / "captures" / f"probe_{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True)


def save(name: str) -> None:
    cv2.imwrite(str(out / f"{datetime.now():%H%M%S}_{name}.png"), dev.screenshot())
    print(f"{datetime.now():%H:%M:%S} saved {name}", flush=True)


map_done = vote_done = started = False
end = time.time() + 45 * 60
while time.time() < end and not (map_done and vote_done):
    img = dev.screenshot()
    lobby = vision.find_any(img, ["lobby_room_code", "menu_logo"])
    if started and lobby:
        print("match over")
        break
    started = started or (not lobby and (in_normal_play(img) or vision.find(img, "role_crewmate")
                                         or vision.find(img, "meeting_title", 0.8)))
    if lobby:                                            # lobby also has a USE button
        time.sleep(1)
        continue
    if not map_done and in_normal_play(img):
        time.sleep(4)                                    # let the start settle
        save("play_before_map")
        dev.tap(*MAP_BUTTON)
        time.sleep(1.5)
        save("map_open")
        dev.tap(*MAP_BUTTON)
        time.sleep(1.2)
        save("map_after_tap_again")
        if not in_normal_play(dev.screenshot()):
            dev.back()
            time.sleep(1.2)
            save("map_after_back")
        map_done = True
    elif not vote_done and vision.find(img, "meeting_title", 0.8):
        skip = vision.find(img, "meeting_skip", 0.8)
        if skip is None:                                 # dead, or voting not open yet
            time.sleep(1)
            continue
        save("meeting")
        dev.tap(*skip.center)
        time.sleep(0.8)
        save("skip_selected")
        dev.tap(*NEUTRAL)
        time.sleep(0.8)
        save("skip_after_tap_away")
        panels = vote_panels(img)
        if len(panels) > 1:
            dev.tap(*panels[1].center)                   # panel 0 may be our own
            time.sleep(0.8)
            save("panel_selected")
            dev.tap(*NEUTRAL)
            time.sleep(0.8)
            save("panel_after_tap_away")
        vote_done = True
    time.sleep(1)
print("probe finished", "map" if map_done else "", "vote" if vote_done else "")
