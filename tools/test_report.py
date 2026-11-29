"""Live check of body reporting, in a LOCAL match (own accounts only), with practice mode running.

    python tools/test_report.py        (after `mogus.py practice --start` has started the match)

Stand-in for you: finds the Impostor account, switches one crewmate's AI off so it stands still
(the victim), steers the Impostor to it on screen by its suit colour and presses KILL, then
watches for up to 60 s whether a bot reports the body (a meeting starts). Prints RESULT.
The victim's AI switch is put back afterwards.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import ai_switch, vision, walk                    # noqa: E402
from core.crew import in_meeting                            # noqa: E402
from core.device import Device                              # noqa: E402
from core.practice import impostor_signs, in_normal_play   # noqa: E402

LD = r"C:\LDPlayer\LDPlayer14"
KILL_BUTTON = (1625, 490)
# suit colours of the four accounts (BGR tests): ises cyan, jrw lime, prtcreo pink, LDPlayer-3 red
SUIT = {
    0: lambda b, g, r: (g > 170) & (b > 170) & (r < 120),
    1: lambda b, g, r: (g > 140) & (r < 100) & (b < 100) & (g - r > 90) & (g - b > 80),
    2: lambda b, g, r: (r > 200) & (b > 150) & (g < 140),
    3: lambda b, g, r: (r > 170) & (g < 60) & (b < 60),
}


def say(*a):
    print(f"{datetime.now():%H:%M:%S}", *a, flush=True)


def suit_on_screen(img, idx):
    a = img.astype(np.int16)
    m = SUIT[idx](a[..., 0], a[..., 1], a[..., 2]).astype(np.uint8)
    m[:270, :580] = 0
    m[420:, 1330:] = 0
    m[480:, :200] = 0
    m[:110, 1420:] = 0
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    blobs = [(st[i, 4], cen[i]) for i in range(1, n) if st[i, 4] > 150]
    return max(blobs, key=lambda b: b[0])[1] if blobs else None


def main() -> int:
    devs = [Device(i, n, LD) for i, n in enumerate(["ises", "jrw", "prtcreo", "LDPlayer-3"])]
    end = time.monotonic() + 60
    while time.monotonic() < end and not all(in_normal_play(d.screenshot()) for d in devs):
        time.sleep(1)
    time.sleep(3)
    imps = [d for d in devs if impostor_signs(d.screenshot())]
    if len(imps) != 1:
        say("couldn't find the one Impostor:", [d.name for d in imps])
        return 1
    imp = imps[0]
    victim = next(d for d in devs if d is not imp)
    ai_switch.set_enabled(victim.index, False, by_user=False)
    say(f"Impostor {imp.name}; victim {victim.name} (AI off, stands still)")
    try:
        killed_at = None
        last = (0.0, 1.0)
        end = time.monotonic() + 90
        while time.monotonic() < end and killed_at is None:
            img = imp.screenshot()
            if in_meeting(img):
                say("a meeting started before the kill")
                return 1
            c = suit_on_screen(img, victim.index)
            if c is None:                          # not on screen: walk to it on the map
                walk.push_joystick(imp, *last, 0.3)
                continue
            dx, dy = c[0] - 859, c[1] - 360
            if (dx * dx + dy * dy) ** 0.5 < 90:
                imp.tap(*KILL_BUTTON)
                time.sleep(1.2)
                if suit_on_screen(victim.screenshot(), victim.index) is None or \
                        vision.find(imp.screenshot(), "hud_report_lit", 0.92):
                    killed_at = time.monotonic()
                continue
            last = (dx, dy)
            walk.push_joystick(imp, dx, dy, min(0.5, max(0.12, ((dx * dx + dy * dy) ** 0.5) / 900)))
        if killed_at is None:
            say("RESULT no kill (couldn't reach the victim)")
            return 1
        say("killed; bringing a witness (AI off) back to the body, then its AI goes on")
        witness = next(d for d in devs if d is not imp and d is not victim)
        ai_switch.set_enabled(witness.index, False, by_user=False)
        time.sleep(1.5)
        walk.close_map(witness)
        walk.walk_to(witness, "Cafeteria", timeout=40)
        walk.close_map(witness)
        for _ in range(20):                         # on screen: toward the victim's suit
            c = suit_on_screen(witness.screenshot(), victim.index)
            if c is None:
                break
            dx, dy = c[0] - 859, c[1] - 360
            if (dx * dx + dy * dy) ** 0.5 < 200:
                break
            walk.push_joystick(witness, dx, dy, 0.25)
        cv2.imwrite(str(ROOT / "captures" / f"report_witness_{datetime.now():%H%M%S}.png"), witness.screenshot())
        ai_switch.set_enabled(witness.index, True, by_user=False)
        on_at = time.monotonic()
        say(f"{witness.name}'s AI back on near the body")
        while time.monotonic() - on_at < 30:
            if in_meeting(imp.screenshot()):
                say(f"RESULT reported {time.monotonic() - on_at:.0f}s after the witness's AI went on")
                return 0
            time.sleep(1)
        say("RESULT not reported within 30 s")
        return 0
    finally:
        ai_switch.set_enabled(victim.index, True, by_user=False)


if __name__ == "__main__":
    sys.exit(main())
