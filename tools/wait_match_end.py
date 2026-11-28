"""Block until the current Among Us match is over on the host (it's back in the lobby or menu).

    python tools/wait_match_end.py [max_minutes]

Exit code 0 when the match has ended, 1 on timeout.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import vision                    # noqa: E402
from core.device import Device             # noqa: E402

host = Device(0, "ises", r"C:\LDPlayer\LDPlayer14")
end = time.time() + 60 * float(sys.argv[1] if len(sys.argv) > 1 else 45)
while time.time() < end:
    try:
        if vision.find_any(host.screenshot(), ["lobby_room_code", "menu_logo", "popup_okay", "end_continue"]):
            print(f"{datetime.now():%H:%M:%S} match over: host is back in the lobby/menu", flush=True)
            sys.exit(0)
    except Exception as e:                  # emulator closed by the user, etc.
        print(f"{datetime.now():%H:%M:%S} host not reachable ({e}); treating the match as over")
        sys.exit(0)
    time.sleep(10)
print("still in a match after the time limit")
sys.exit(1)
