"""Scroll the host's Game Settings list and save each page (exploration helper)."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.device import Device  # noqa: E402

d = Device(0, "ises", r"C:\LDPlayer\LDPlayer14")
prev = None
for page in range(30):
    img = d.screenshot()
    d.save_screenshot(f"captures/opts_{page:02d}.png", img)
    crop = img[300:620, 660:1380].astype(int)
    if prev is not None and np.abs(crop - prev).mean() < 2:
        print("end of list at page", page)
        break
    prev = crop
    d.swipe(1000, 560, 1000, 360, 600)
    time.sleep(1.0)
