"""Rebuild templates/<set>/skeld_walkable.png and skeld_rooms.png from two map captures.

    python tools/build_skeld_mask.py

A = tests/fixtures/match/map_open_jrw.png       normal colours (rooms blue, corridors light blue)
B = tests/fixtures/match/map_open_sabotage.png  red sabotage tint; its markers/players are in
                                                different places, so it shows floor A has covered
Floor = room or corridor colour in either capture (B judged against its own colours, measured on
A's floor), plus small BRIGHT holes (labels, task markers); dark holes are walls. A few spots
covered in both captures are patched by hand below.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.vision import template_dir      # noqa: E402
from core.walk import ROOMS               # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "match"
A = cv2.imread(str(FIX / "map_open_jrw.png")).astype(np.int16)
B = cv2.imread(str(FIX / "map_open_sabotage.png")).astype(np.int16)

b, g, r = A[..., 0], A[..., 1], A[..., 2]
roomA = (b > 200) & (g < 90) & (r < 60)
corrA = (b > 215) & (g > 170) & (r > 150) & (b - r > 20)
roomB = np.linalg.norm(B - np.median(B[roomA], axis=0), axis=2) < 30
corrB = np.linalg.norm(B - np.median(B[corrA], axis=0), axis=2) < 30
white = (A.min(axis=2) > 190) | (B.min(axis=2) > 190)

floor = (roomA | corrA | roomB | corrB | white).astype(np.uint8)
floor[:, 1600:] = 0
floor[:60, :] = 0
n, lab, st, _ = cv2.connectedComponentsWithStats(1 - floor, connectivity=4)
for i in range(1, n):                      # bright small holes = labels/markers; dark = walls
    if st[i, 4] < 2500:
        m = lab == i
        if max(A[m].max(axis=1).mean(), B[m].max(axis=1).mean()) > 160:
            floor[m] = 1
cv2.rectangle(floor, (873, 312), (918, 416), 1, -1)   # Cafeteria-Storage corridor: players in both
cv2.rectangle(floor, (528, 312), (552, 352), 1, -1)   # Security door (outline drawn across it)
cv2.circle(floor, (347, 90), 30, 0, -1)               # the map's close button
# Wall gap between MedBay's diagonal side and the Cafeteria-Storage corridor: players stood in it
# in both captures, leaving specks of "floor" that the own body (seen through the map) lights up.
gap = np.zeros_like(floor, bool)
gap[270:420, 745:872] = True
floor[gap & ~(roomA | roomB)] = 0
# Cafeteria and O2 share a diagonal wall (no door; O2 is entered from the corridor on its right)
cv2.line(floor, (1070, 230), (1008, 294), 0, 11)
floor = cv2.morphologyEx(floor, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))   # thin outlines across doorways
floor = cv2.morphologyEx(floor, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
rooms = (roomA | roomB).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(1 - rooms, connectivity=4)
for i in range(1, n):
    if st[i, 4] < 2500:
        rooms[lab == i] = 1
rooms = cv2.morphologyEx(rooms, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool) & (floor > 0)
n, lab, st, _ = cv2.connectedComponentsWithStats(floor)
floor = lab == 1 + int(np.argmax(st[1:, 4]))
rooms &= floor

n, lab = cv2.connectedComponents(floor.astype(np.uint8))
cut_off = [k for k, (x, y) in ROOMS.items() if not floor[y, x]]
print("rooms not on the floor:", cut_off or "none")
print("wall gaps marked floor:", [p for p in [(952, 419), (950, 440), (1111, 368)] if floor[p[1], p[0]]] or "none")
print("floor px", int(floor.sum()), "room px", int(rooms.sum()))
cv2.imwrite(str(template_dir() / "skeld_walkable.png"), floor.astype(np.uint8) * 255)
cv2.imwrite(str(template_dir() / "skeld_rooms.png"), rooms.astype(np.uint8) * 255)
