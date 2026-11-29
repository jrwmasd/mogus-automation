"""M3: one Android instance driven over ADB — screenshots and input.

All coordinates are Android pixels (the instance resolution, e.g. 1718x678), so taps are
unaffected by window size and never move the real mouse.
"""
from __future__ import annotations

import logging
import subprocess
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

ADB_PORT_BASE = 5554      # LDPlayer instance N listens as emulator-(5554 + 2N)
RAW_SCREENSHOTS = os.environ.get("MOGUS_PNG_SCREENSHOTS", "0") == "0"   # raw pixels (faster) unless set


class DeviceError(RuntimeError):
    pass


class Device:
    def __init__(self, index: int, name: str, ldplayer_dir: str | Path):
        self.index = index
        self.name = name
        self.serial = f"emulator-{ADB_PORT_BASE + 2 * index}"
        self.adb_exe = str(Path(ldplayer_dir) / "adb.exe")
        self.last_frame: np.ndarray | None = None
        self.last_frame_at = 0.0                     # time.monotonic() of last_frame

    def __repr__(self) -> str:
        return f"Device({self.index} {self.name} {self.serial})"

    # --- plumbing ------------------------------------------------------------
    def _run(self, args, timeout: float):
        return subprocess.run([self.adb_exe, "-s", self.serial, *args],
                              capture_output=True, timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _adb(self, *args: str, timeout: float = 20) -> bytes:
        try:
            res = self._run(args, timeout)
        except subprocess.TimeoutExpired:                # a hung adb: the same as offline
            res = subprocess.CompletedProcess(args, 1, b"", b"timed out (offline?)")
        if res.returncode != 0 and (b"offline" in res.stderr or b"not found" in res.stderr):
            # adb now and then marks a running emulator "offline" (2026-11-28, mid-match):
            # ask adb to reconnect it and try once more before giving up
            log.warning("%s: adb says offline; reconnecting", self)
            try:
                subprocess.run([self.adb_exe, "reconnect", "offline"], capture_output=True, timeout=15,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                time.sleep(2)
                res = self._run(args, timeout)
            except subprocess.TimeoutExpired:
                raise DeviceError(f"{self}: adb {' '.join(args)} timed out, even after reconnecting") from None
        if res.returncode != 0:
            raise DeviceError(f"{self}: adb {' '.join(args)} failed: "
                              f"{res.stderr.decode(errors='replace').strip()}")
        return res.stdout

    def shell(self, cmd: str, timeout: float = 20) -> str:
        return self._adb("shell", cmd, timeout=timeout).decode("utf-8", errors="replace").strip()

    # --- screen --------------------------------------------------------------
    def screenshot(self) -> np.ndarray:
        """Current screen as a BGR image (height x width x 3).

        adb now and then hands back a cut-off PNG; that is retried a few times.
        Raw pixels first (no PNG encoding on the emulator: 0.12 s instead of 0.21 s, the same
        image; 2026-11-28), PNG if the raw data doesn't add up."""
        if RAW_SCREENSHOTS:
            try:
                raw = self._adb("exec-out", "screencap", timeout=15)
                w, h = (int(v) for v in np.frombuffer(raw[:8], np.uint32))
                off = len(raw) - w * h * 4
                if 0 < w < 10000 and 0 < h < 10000 and off in (12, 16):
                    rgba = np.frombuffer(raw, np.uint8, offset=off).reshape(h, w, 4)
                    img = np.ascontiguousarray(rgba[..., 2::-1])
                    self.last_frame, self.last_frame_at = img, time.monotonic()
                    return img
            except (ValueError, DeviceError):
                pass
        for _ in range(3):
            png = self._adb("exec-out", "screencap", "-p", timeout=15)
            img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                break
        else:
            raise DeviceError(f"{self}: could not decode screenshot ({len(png)} bytes)")
        self.last_frame, self.last_frame_at = img, time.monotonic()
        return img

    def save_screenshot(self, path: str | Path, img: np.ndarray | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), self.screenshot() if img is None else img)
        return path

    def size(self) -> tuple[int, int]:
        out = self.shell("wm size")            # "Physical size: 1718x678"
        w, h = out.rsplit(" ", 1)[-1].split("x")
        return int(w), int(h)

    # --- input ---------------------------------------------------------------
    def tap(self, x: float, y: float) -> None:
        log.debug("%s tap %d,%d", self, x, y)
        self.shell(f"input tap {int(x)} {int(y)}")

    def swipe(self, x1: float, y1: float, x2: float, y2: float, ms: int = 300) -> None:
        self.shell(f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {ms}")

    def game_log(self, since: "datetime") -> list[str]:
        """Among Us (Unity) log lines written since `since` (emulator clock = PC clock)."""
        stamp = since.strftime("%m-%d %H:%M:%S")       # same format as logcat's "-v time" prefix
        try:
            out = self._adb("logcat", "-d", "-v", "time", "-s", "Unity:V", timeout=60)
        except (DeviceError, subprocess.TimeoutExpired):
            return []
        # "MM-DD HH:MM:SS.mmm ..." sorts as text within a year, so compare the prefix directly
        return [l for l in out.decode("utf-8", errors="replace").splitlines() if l[:14] >= stamp]

    def drag(self, x1: float, y1: float, x2: float, y2: float, steps: int = 8, hold: float = 0.35) -> None:
        """Drag and hold still before releasing, so scroll lists stop where dragged (no fling)."""
        self.shell(f"input motionevent DOWN {int(x1)} {int(y1)}")
        for i in range(1, steps + 1):
            x = x1 + (x2 - x1) * i / steps
            y = y1 + (y2 - y1) * i / steps
            self.shell(f"input motionevent MOVE {int(x)} {int(y)}")
        time.sleep(hold)
        self.shell(f"input motionevent MOVE {int(x2)} {int(y2)}")
        self.shell(f"input motionevent UP {int(x2)} {int(y2)}")

    def type_text(self, text: str) -> None:
        """Type into the focused field. Spaces and shell characters are escaped."""
        safe = "".join("%s" if c == " " else c if c.isalnum() else f"\\{c}" for c in text)
        self.shell(f"input text {safe}")

    def key(self, keycode: int | str) -> None:
        self.shell(f"input keyevent {keycode}")

    def back(self) -> None:
        self.key("KEYCODE_BACK")

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)
