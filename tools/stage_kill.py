"""Stage a kill in a LOCAL match (own accounts only) to capture what a body and a lit REPORT
button look like, for the body-reporting AI.

    python tools/stage_kill.py

Needs a LOCAL lobby with all four accounts (mogus.py run --profile profiles/practice.yaml).
Presses START, finds the Impostor, has it walk to one crewmate and press KILL, then walks the
other crewmates toward the body, saving frames at several distances to captures/body_<time>/.
Nobody presses REPORT. Everyone leaves the LOCAL game at the end.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import walk                                       # noqa: E402
from core.device import Device                              # noqa: E402
from core.profile import load_profile                       # noqa: E402
from tools.walk_bench import leave_local_match, start_local_match   # noqa: E402

KILL_BUTTON = (1625, 490)


def main() -> int:
    profile = load_profile(str(ROOT / "profiles" / "practice.yaml"))
    devs = [Device(i, f"instance{i}", profile.ldplayer_dir) for i in profile.instances]
    out = ROOT / "captures" / f"body_{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)

    def save(d, name):
        cv2.imwrite(str(out / f"{datetime.now():%H%M%S}_{d.index}_{name}.png"), d.screenshot())

    crew = start_local_match(devs, profile.host_index)
    if not crew or len(crew) != 3:
        print("couldn't tell the Impostor apart; stopping")
        if crew is not None:
            leave_local_match(devs, profile.host_index)
        return 1
    imp = next(d for d in devs if d not in crew)
    victim = next(d for d in crew if d.index == 0)   # ises: the only cyan crewmate
    witnesses = [d for d in crew if d is not victim]
    save(imp, "imp_before")
    killed = False
    from core.practice import in_normal_play
    import numpy as np
    end = time.monotonic() + 60
    last = (0.0, 1.0)
    while time.monotonic() < end and not killed:
        img = imp.screenshot()
        a = img.astype(np.int16)
        m = ((a[..., 1] > 170) & (a[..., 0] > 170) & (a[..., 2] < 120)).astype(np.uint8)  # cyan suit
        m[:270, :580] = 0
        m[420:, 1330:] = 0
        m[480:, :200] = 0
        m[:110, 1420:] = 0
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        blobs = [(st[i, 4], cen[i]) for i in range(1, n) if st[i, 4] > 150]
        if not blobs:
            walk.push_joystick(imp, *last, 0.3)
            continue
        cx, cy = max(blobs, key=lambda b: b[0])[1]
        dx, dy = cx - 859, cy - 360
        if (dx * dx + dy * dy) ** 0.5 < 90:
            save(imp, "imp_try")
            imp.tap(*KILL_BUTTON)
            time.sleep(1.0)
            v = victim.screenshot()
            cv2.imwrite(str(out / f"{datetime.now():%H%M%S}_{victim.index}_victim.png"), v)
            if not in_normal_play(v):
                killed = True
            continue
        last = (dx, dy)
        walk.push_joystick(imp, dx, dy, min(0.5, max(0.12, ((dx * dx + dy * dy) ** 0.5) / 900)))
    print("killed" if killed else "no kill within 60 s", flush=True)
    time.sleep(2)
    for w in witnesses:
        save(w, "far")
    # the body is where the Impostor stands now (it killed from within a step): find it on the
    # witnesses' screens by walking them to the Impostor's last spot is unreliable, so just walk
    # each witness toward the cyan body on its own screen, saving frames on the way
    for w in witnesses:
        for k in range(12):
            img = w.screenshot()
            cv2.imwrite(str(out / f"{datetime.now():%H%M%S}_{w.index}_approach{k}.png"), img)
            a = img.astype(np.int16)
            m = ((a[..., 1] > 170) & (a[..., 0] > 170) & (a[..., 2] < 120)).astype(np.uint8)
            m[:270, :580] = 0
            m[420:, 1330:] = 0
            m[480:, :200] = 0
            m[:110, 1420:] = 0
            n, _, st, cen = cv2.connectedComponentsWithStats(m)
            blobs = [(st[i, 4], cen[i]) for i in range(1, n) if st[i, 4] > 100]
            if not blobs:
                break
            cx, cy = max(blobs, key=lambda b: b[0])[1]
            dx, dy = cx - 859, cy - 360
            if (dx * dx + dy * dy) ** 0.5 < 60:
                break
            walk.push_joystick(w, dx, dy, 0.25)
            time.sleep(0.3)
        save(w, "at_body")
    print(f"saved to {out}", flush=True)
    leave_local_match(devs, profile.host_index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
