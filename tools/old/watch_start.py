"""Read-only: when someone presses START on the host, record who leaves and how.

    python tools/watch_start.py [minutes=20]

Never taps anything. Each time "STARTING IN" appears on the host, it saves host screenshots
for 4 s (captures/start_watch_<time>/) and prints the "... left the game" notices it reads.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import vision                    # noqa: E402
from core.device import Device             # noqa: E402

NOTICES = (0, 80, 620, 300)                # left-side "X left the game" feed
host = Device(0, "ises", r"C:\LDPlayer\LDPlayer14")
out = Path(__file__).resolve().parent.parent / "captures" / f"start_watch_{datetime.now():%Y%m%d-%H%M%S}"
out.mkdir(parents=True)
end = time.time() + 60 * float(sys.argv[1] if len(sys.argv) > 1 else 20)
presses = 0
print("watching the host for START presses (read-only)", flush=True)
while time.time() < end:
    img = host.screenshot()
    if vision.find(img, "lobby_starting"):
        presses += 1
        stamp = datetime.now().strftime("%H%M%S")
        seen: set[str] = set()
        t0 = time.time()
        k = 0
        while time.time() - t0 < 4:
            cv2.imwrite(str(out / f"{stamp}_{k:02d}.png"), img)
            text = vision.read_text(img, NOTICES, single_line=False)
            for line in text.splitlines():
                if "left" in line.lower() and line not in seen:
                    seen.add(line)
                    print(f"{datetime.now():%H:%M:%S.%f}"[:-3], f"press {presses}:", line.strip(), flush=True)
            k += 1
            img = host.screenshot()
        state = "countdown still running" if vision.find(img, "lobby_starting") else \
                "START is back (cancelled)" if vision.find(img, "lobby_start") else "left the lobby screen"
        print(f"press {presses}: after 4 s -> {state}", flush=True)
    time.sleep(0.2)
print("done")
