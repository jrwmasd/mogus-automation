"""Capture a template from a live instance (or a saved screenshot).

    python tools/capture_template.py NAME X Y W H [--instance 0] [--from captures/0_menu.png]

Coordinates are Android pixels. Pick a part of the button that doesn't animate or change
per account (its label text, not the crewmate icon). The template is saved to
templates/<TEMPLATE_SET>/NAME.png and immediately checked against all running instances.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.device import Device                      # noqa: E402
from core.vision import find, load_template, template_dir   # noqa: E402

LD = r"C:\LDPlayer\LDPlayer14"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("box", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--from", dest="src", help="crop from this screenshot instead of a live capture")
    ap.add_argument("--check", type=int, nargs="*", default=[0, 1, 2, 3],
                    help="instances to test the new template on")
    a = ap.parse_args()

    img = cv2.imread(a.src) if a.src else Device(a.instance, "", LD).screenshot()
    x, y, w, h = a.box
    out = template_dir() / f"{a.name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img[y:y + h, x:x + w])
    load_template.cache_clear()
    print(f"saved {out} ({w}x{h})")

    for i in a.check:
        try:
            m = find(Device(i, "", LD).screenshot(), a.name, threshold=0.0)
            print(f"  instance {i}: score {m.score:.3f} at {m.x},{m.y}")
        except Exception as e:  # instance not running
            print(f"  instance {i}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
