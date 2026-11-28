"""M3 acceptance test: on every instance at once, PLAY -> ONLINE -> check panel -> BACK.

    python tools/smoke_menu.py [--profile profiles/default.yaml]

Leaves every instance back on the PLAY panel. Exit code 0 when all instances pass.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import vision                  # noqa: E402
from core.device import Device           # noqa: E402
from core.ldconsole import LDConsole     # noqa: E402
from core.profile import load_profile    # noqa: E402


def run(dev: Device) -> tuple[bool, str]:
    t0 = time.perf_counter()
    steps = []
    try:
        vision.wait_for(dev, "menu_logo", timeout=10)
        steps.append("menu")
        vision.tap(dev, "menu_play")
        vision.tap(dev, "play_online")
        vision.wait_for(dev, "online_header")
        for name in ("online_create", "online_enter_code"):
            vision.wait_for(dev, name, timeout=5)
        steps.append("online panel")
        vision.tap(dev, "online_back")
        vision.wait_for(dev, "play_header")
        steps.append("back")
        return True, f"{' > '.join(steps)} in {time.perf_counter() - t0:.1f}s"
    except vision.NotFound as e:
        return False, f"after {' > '.join(steps) or 'start'}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(Path(__file__).resolve().parent.parent / "profiles" / "default.yaml"))
    profile = load_profile(ap.parse_args().profile)
    ld = LDConsole(profile.ldplayer_dir)
    devs = [Device(i, ld.info(i).name, profile.ldplayer_dir) for i in profile.instances]

    with ThreadPoolExecutor(len(devs)) as pool:
        results = list(pool.map(run, devs))
    for d, (ok, msg) in zip(devs, results):
        print(f"[{d.index} {d.name}] {'PASS' if ok else 'FAIL'}  {msg}")
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
