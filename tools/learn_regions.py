"""Work out where on screen each template appears, from the test screenshots, and save it.

vision.find then searches only that area (plus a margin) instead of the whole 1718x678 screen:
about 30 ms -> a few ms per search. Templates without test screenshots keep the full search.

    python tools/learn_regions.py        (after adding or recapturing a template + its fixture)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from core import vision                                    # noqa: E402
from test_vision import EXPECTED, SCREENS                  # noqa: E402

MARGIN = 60
# part of the map, not the HUD: moves with the camera, so always searched on the whole screen
ANYWHERE = {"emergency_table"}
H, W = 678, 1718

regions = {}
for name, screens in sorted(EXPECTED.items()):
    boxes = []
    for s in screens:
        m = vision._find(SCREENS[s], name, 0.0, None, (1.0,))
        boxes.append((m.x, m.y, m.x + m.w, m.y + m.h))
    if not boxes:
        continue
    x0 = max(0, min(b[0] for b in boxes) - MARGIN)
    y0 = max(0, min(b[1] for b in boxes) - MARGIN)
    x1 = min(W, max(b[2] for b in boxes) + MARGIN)
    y1 = min(H, max(b[3] for b in boxes) + MARGIN)
    regions[name] = [x0, y0, x1 - x0, y1 - y0]
# In-match templates have no lobby fixtures: learn them from the match and meeting screenshots,
# wherever they match clearly (a strong match is the element itself, not a look-alike)
import cv2                                                 # noqa: E402
MATCH_SHOTS = [cv2.imread(str(f)) for d in ("match", "meeting", "tasks")
               for f in sorted((ROOT / "tests" / "fixtures" / d).glob("*")) if f.suffix in (".png", ".jpg")]
MATCH_SHOTS = [m for m in MATCH_SHOTS if m is not None and m.shape[:2] == (H, W)]
for name in sorted(n for n, scr in EXPECTED.items() if not scr):
    boxes = []
    for img in MATCH_SHOTS:
        m = vision._find(img, name, 0.0, None, (1.0,))
        if m is not None and m.score >= 0.95:
            boxes.append((m.x, m.y, m.x + m.w, m.y + m.h))
    if boxes:
        x0 = max(0, min(b[0] for b in boxes) - MARGIN)
        y0 = max(0, min(b[1] for b in boxes) - MARGIN)
        x1 = min(W, max(b[2] for b in boxes) + MARGIN)
        y1 = min(H, max(b[3] for b in boxes) + MARGIN)
        regions[name] = [x0, y0, x1 - x0, y1 - y0]
        print(f"  {name}: seen on {len(boxes)} match screenshot(s)")
for name in ANYWHERE:
    regions.pop(name, None)
out = vision.template_dir() / "regions.json"
out.write_text(json.dumps(regions, indent=1), encoding="utf-8")
print(f"{len(regions)} template regions written to {out}")
