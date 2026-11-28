"""Poll every instance every 2 s and print when anyone leaves the lobby (diagnostic).

    python tools/watch_lobby.py [seconds]
"""
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import vision                  # noqa: E402
from core.device import Device           # noqa: E402

LD = r"C:\LDPlayer\LDPlayer14"
devs = [Device(i, n, LD) for i, n in enumerate(["ises", "jrw", "prtcreo", "LDPlayer-3"])]
end = time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 120)
last = {}
while time.time() < end:
    for d in devs:
        img = d.screenshot()
        state = ("lobby" if vision.find(img, "lobby_room_code")
                 else "POPUP" if vision.find(img, "popup_okay") else "other")
        if last.get(d.index) != state:
            msg = vision.read_text(img, (470, 230, 790, 140), single_line=False) if state == "POPUP" else ""
            print(f"{datetime.now():%H:%M:%S.%f}"[:-3], d.name, state, msg.replace("\n", " "), flush=True)
            last[d.index] = state
    time.sleep(2)
