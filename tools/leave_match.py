"""Everyone leaves the LOCAL match (the host last). LOCAL only: there's no server, so no penalty.

    python tools/leave_match.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from core.device import Device                    # noqa: E402
from core.ldconsole import LDConsole              # noqa: E402
from core.lobby import is_local                   # noqa: E402
from core.profile import load_profile             # noqa: E402
from walk_bench import leave_local_match          # noqa: E402

profile = load_profile(ROOT / "profiles" / "practice.yaml")
if profile.lobby.mode != "local":
    sys.exit("refusing: leave_match.py is for LOCAL practice matches only")
names = {i.index: i.name for i in LDConsole(profile.ldplayer_dir).list2()}
devs = [Device(i, names.get(i, str(i)), profile.ldplayer_dir) for i in profile.instances]
# the crew AI is still driving the bots: switch it off first (as the tool, not as you: an
# Impostor's automatic switch-off stays marked), or it presses USE on the menus as we leave
from core import ai_switch                        # noqa: E402
saved = {d.index: ai_switch.enabled(d.index) for d in devs}
try:
    for d in devs:
        ai_switch.set_enabled(d.index, False, by_user=False)
    import time
    time.sleep(1.5)                               # let a running walk or task notice
    leave_local_match(devs, profile.host_index)
finally:
    for i, on in saved.items():
        ai_switch.set_enabled(i, on, by_user=False)
print("everyone left the LOCAL match")
