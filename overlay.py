"""Minimal always-on-top overlay: one "AI on / AI off" switch on each running emulator window.

Click a switch to take an account over yourself (AI off) or hand it back (AI on). The state
is shared with practice mode through state/ai_enabled.json (core/ai_switch.py). The switches
follow their windows, hide while an emulator is closed or minimised, and the overlay exits
once every emulator has been closed. Only one overlay runs at a time.

    .venv\\Scripts\\pythonw.exe overlay.py          (started for you by `mogus.py run` / `practice`)
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
import tkinter as tk
from pathlib import Path

import win32gui

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from core import ai_switch                          # noqa: E402
from core.ldconsole import LDConsole                # noqa: E402
from core.profile import load_profile               # noqa: E402

LOCK = ROOT / "state" / "overlay.pid"
ON_BG, OFF_BG, FG = "#1f9d55", "#555b61", "#ffffff"
FOLLOW_MS = 300            # re-position the switches this often
REFRESH_S = 3.0            # re-read which emulators are running this often
EXIT_AFTER_S = 15.0        # no emulator running for this long: close the overlay


def _pid_alive(pid: int) -> bool:
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)   # QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return code.value == 259                                     # STILL_ACTIVE


def already_running() -> bool:
    try:
        return _pid_alive(int(LOCK.read_text()))
    except (OSError, ValueError):
        return False


def launch_in_background() -> None:
    """Start the overlay as its own windowless process unless one is already up."""
    if already_running():
        return
    import subprocess
    exe = Path(sys.executable)
    pyw = exe.with_name("pythonw.exe")
    subprocess.Popen([str(pyw if pyw.exists() else exe), str(ROOT / "overlay.py")], cwd=str(ROOT),
                     creationflags=getattr(subprocess, "DETACHED_PROCESS", 0)
                     | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))


class Switch:
    def __init__(self, root: tk.Tk, index: int, name: str):
        self.index, self.name = index, name
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.attributes("-alpha", 0.9)
        self.label = tk.Label(self.win, font=("Segoe UI", 9, "bold"), fg=FG, padx=8, pady=1,
                              cursor="hand2")
        self.label.pack()
        self.label.bind("<Button-1>", self.toggle)
        self.shown = None
        self.paint()

    def toggle(self, _event=None) -> None:
        ai_switch.set_enabled(self.index, not ai_switch.enabled(self.index))
        self.paint()

    def paint(self) -> None:
        on = ai_switch.enabled(self.index)
        self.label.config(text=f"{self.name}  AI {'ON' if on else 'OFF'}", bg=ON_BG if on else OFF_BG)

    def place(self, hwnd: int | None) -> None:
        visible = bool(hwnd) and win32gui.IsWindow(hwnd) and win32gui.IsWindowVisible(hwnd) \
            and not win32gui.IsIconic(hwnd)
        if not visible:
            if self.shown is not False:
                self.win.withdraw()
                self.shown = False
            return
        left, top, right, _ = win32gui.GetWindowRect(hwnd)
        w = self.win.winfo_reqwidth()
        # centred on the window's title bar, clear of LDPlayer's own buttons at both ends
        self.win.geometry(f"+{left + (right - left - w) // 2}+{top + 4}")
        if self.shown is not True:
            self.win.deiconify()
            self.shown = True
        self.paint()                          # practice mode or another overlay may change it


def main() -> int:
    if already_running():
        return 0
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(str(os.getpid()))
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # window rects in real pixels
    except (AttributeError, OSError):
        pass
    profile = load_profile(ROOT / "profiles" / "default.yaml")
    ld = LDConsole(profile.ldplayer_dir)
    root = tk.Tk()
    root.withdraw()
    switches: dict[int, Switch] = {}
    hwnds: dict[int, int] = {}
    state = {"checked": 0.0, "last_running": time.monotonic()}

    def tick() -> None:
        now = time.monotonic()
        if now - state["checked"] >= REFRESH_S:
            state["checked"] = now
            try:
                infos = {i.index: i for i in ld.list2() if i.index in profile.instances}
            except Exception:
                infos = {}
            hwnds.clear()
            for idx, info in infos.items():
                if info.top_hwnd:
                    hwnds[idx] = info.top_hwnd
                    if idx not in switches:
                        switches[idx] = Switch(root, idx, info.name)
            if hwnds:
                state["last_running"] = now
            elif now - state["last_running"] > EXIT_AFTER_S:
                root.destroy()
                return
        for idx, sw in switches.items():
            sw.place(hwnds.get(idx))
        root.after(FOLLOW_MS, tick)

    root.after(0, tick)
    try:
        root.mainloop()
    finally:
        try:
            if LOCK.read_text() == str(os.getpid()):
                LOCK.unlink()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
