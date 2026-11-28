"""Close LDPlayer's own ad pop-ups.

LDPlayer (dnplayer.exe) shows ads as separate Win32 windows:
  - ADFullScreenFrame: full-size overlay on top of an emulator window
  - adframe:           small toast in the bottom-right corner of the monitor
They are closed with WM_CLOSE, so no clicking or screen reading is involved.
"""
from __future__ import annotations

import logging
import threading

import psutil
import win32con
import win32gui
import win32process

log = logging.getLogger(__name__)

AD_CLASSES = {
    "adframe",                       # bottom-right toast ad
    "ADFullScreenFrame",             # full-size ad over an emulator
    "LDPlayerResolutionNotFrame",    # "Game settings: resolution not recommended" nag. Closing it
                                     # keeps our resolution; its Modify button would undo it.
}                                    # all closed with WM_CLOSE (same as the window's X)
# Web panel over the emulator ("Play on your computer" pill). Tied to the emulator window,
# so it is hidden rather than closed.
HIDE_CLASSES = {"LDLDBroadScreenWndIE"}
AD_PROCESSES = {"dnplayer.exe", "dnmultiplayer.exe", "dnmultiplayerex.exe"}


def _process_name(hwnd: int) -> str:
    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        return psutil.Process(pid).name().lower()
    except Exception:
        return ""


def find_ad_windows() -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return True
        cls = win32gui.GetClassName(hwnd)
        if cls in AD_CLASSES | HIDE_CLASSES and _process_name(hwnd) in AD_PROCESSES:
            found.append((hwnd, cls))
        return True

    win32gui.EnumWindows(cb, None)
    return found


def close_ads() -> int:
    """Close every visible LDPlayer ad window. Returns how many were closed."""
    n = 0
    for hwnd, cls in find_ad_windows():
        try:
            if cls in HIDE_CLASSES:
                win32gui.ShowWindow(hwnd, win32con.SW_HIDE)
            else:
                win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
            log.info("closed LDPlayer ad window (%s, hwnd %d)", cls, hwnd)
            n += 1
        except Exception as e:  # window vanished between enumerate and close
            log.debug("could not close ad %d: %s", hwnd, e)
    return n


class AdWatcher:
    """Background thread that closes ad windows as they appear."""

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="ad-watcher", daemon=True)
        self.closed = 0

    def _loop(self):
        while not self._stop.is_set():
            self.closed += close_ads()
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)
        self.closed += close_ads()
