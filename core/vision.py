"""M3: find things on screen (template matching) and read text (OCR).

Templates live in templates/<set>/<name>.png, where <set> names the game version and
resolution they were captured at (e.g. v19a_1718x678). When a game update moves or restyles
a button, recapture that template with tools/capture_template.py.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytesseract

if TYPE_CHECKING:
    from .device import Device

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_SET = "v19a_1718x678"
TESSERACT_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if TESSERACT_EXE.is_file():
    pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_EXE)

DEFAULT_THRESHOLD = 0.85


@dataclass(frozen=True)
class Match:
    name: str
    x: int
    y: int
    w: int
    h: int
    score: float

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2


class NotFound(RuntimeError):
    pass


def template_dir(template_set: str = TEMPLATE_SET) -> Path:
    return ROOT / "templates" / template_set


@lru_cache(maxsize=None)
def load_template(name: str, template_set: str = TEMPLATE_SET) -> np.ndarray:
    path = template_dir(template_set) / f"{name}.png"
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"template {name!r} not found at {path}")
    return img


def find(img: np.ndarray, name: str, threshold: float = DEFAULT_THRESHOLD,
         region: tuple[int, int, int, int] | None = None,
         scales: tuple[float, ...] = (1.0,)) -> Match | None:
    """Best match of template `name` in `img` (optionally inside region x,y,w,h), or None."""
    for other in (name, *ALIASES.get(name, ())):   # "in a lobby": the room code OR "LOCAL LOBBY"
        m = _find(img, other, threshold, region, scales)
        if m:
            return m
    return None


ALIASES = {"lobby_room_code": ("local_lobby_title",)}


@lru_cache(maxsize=4)
def _regions(template_set: str = TEMPLATE_SET) -> dict:
    """Where each template appears on screen (tools/learn_regions.py): searching only there is
    ~10x faster than the whole screen. Missing file or template: the whole screen."""
    import json
    try:
        return json.loads((template_dir(template_set) / "regions.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _find(img: np.ndarray, name: str, threshold: float, region, scales) -> Match | None:
    tpl = load_template(name)
    ox = oy = 0
    if region is None and img.shape[:2] == (678, 1718):
        region = _regions().get(name)
    if region:
        ox, oy, rw, rh = region
        img = img[oy:oy + rh, ox:ox + rw]
    best: Match | None = None
    for s in scales:
        t = tpl if s == 1.0 else cv2.resize(tpl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        th, tw = t.shape[:2]
        if th > img.shape[0] or tw > img.shape[1]:
            continue
        res = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        if best is None or score > best.score:
            best = Match(name, ox + x, oy + y, tw, th, float(score))
    if best and best.score >= threshold:
        return best
    log.debug("find %s: best %.3f < %.2f", name, best.score if best else -1, threshold)
    return None


def find_any(img: np.ndarray, names: list[str], threshold: float = DEFAULT_THRESHOLD) -> Match | None:
    """Highest-scoring match among several templates (e.g. to tell which screen is showing)."""
    hits = [m for n in names if (m := find(img, n, threshold))]
    return max(hits, key=lambda m: m.score, default=None)


def wait_for(dev: "Device", name: str, timeout: float = 15, threshold: float = DEFAULT_THRESHOLD,
             interval: float = 0.5, region: tuple[int, int, int, int] | None = None) -> Match:
    """Poll screenshots until `name` appears. On timeout, saves the last frame and raises NotFound."""
    end = time.monotonic() + timeout
    while True:
        img = dev.screenshot()
        m = find(img, name, threshold, region)
        if m:
            return m
        if time.monotonic() >= end:
            shot = dev.save_screenshot(
                ROOT / "logs" / "failures" / f"{time.strftime('%Y%m%d-%H%M%S')}_{dev.index}_{name}.png", img)
            raise NotFound(f"{dev}: {name!r} not found within {timeout:.0f}s (screenshot: {shot})")
        time.sleep(interval)


def tap(dev: "Device", name: str, timeout: float = 15, threshold: float = DEFAULT_THRESHOLD,
        offset: tuple[int, int] = (0, 0)) -> Match:
    """Wait for `name` and tap its centre (plus offset)."""
    m = wait_for(dev, name, timeout, threshold)
    cx, cy = m.center
    dev.tap(cx + offset[0], cy + offset[1])
    log.info("%s tapped %s (score %.2f)", dev, name, m.score)
    return m


def read_text(img: np.ndarray, region: tuple[int, int, int, int] | None = None,
              whitelist: str | None = None, single_line: bool = True, scale: float = 3.0) -> str:
    """OCR a region. Upscales and binarises first; Among Us text is light on dark or dark on light."""
    if region:
        x, y, w, h = region
        img = img[y:y + h, x:x + w]
    # Brightest channel, not luminance: red/cyan text (player count, room code) is bright in
    # its own channel but nearly as dark as the background in grayscale.
    gray = img.max(axis=2)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(bw) < 127:                      # make it dark text on a light background
        bw = cv2.bitwise_not(bw)
    cfg = f"--psm {7 if single_line else 6}"
    if whitelist:
        cfg += f" -c tessedit_char_whitelist={whitelist}"
    return pytesseract.image_to_string(bw, config=cfg).strip()


LOBBY_CODE = re.compile(r"^[A-Z]{6}$")
