"""M2: tile the LDPlayer windows in a grid on the primary monitor.

The grid is sized so each window's *game view* keeps the instance's aspect ratio (16:9),
with LDPlayer's title bar and border measured live and added around it.
"""
from __future__ import annotations

import ctypes
import logging
import math
from dataclasses import dataclass

import win32api
import win32con
import win32gui

from .ldconsole import LDConsole
from .profile import Profile

log = logging.getLogger(__name__)


def set_dpi_aware() -> None:
    """Use real pixels for window coordinates, whatever the display scaling."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor
    except (OSError, AttributeError):
        ctypes.windll.user32.SetProcessDPIAware()


def primary_work_area() -> tuple[int, int, int, int]:
    """(left, top, width, height) of the primary monitor, excluding the taskbar."""
    mon = win32api.MonitorFromPoint((0, 0), win32con.MONITOR_DEFAULTTOPRIMARY)
    l, t, r, b = win32api.GetMonitorInfo(mon)["Work"]
    return l, t, r - l, b - t


@dataclass(frozen=True)
class Cell:
    x: int
    y: int
    w: int      # outer window size
    h: int


def plan_grid(n: int, area: tuple[int, int, int, int], chrome: tuple[int, int], aspect: float,
              columns: int | None = None, gap: int = 0, align: str = "center") -> list[Cell]:
    """Window rectangles for n windows. columns=None picks the layout with the largest game view."""
    left, top, aw, ah = area
    cw, ch = chrome

    def view_width(cols: int) -> float:
        rows = math.ceil(n / cols)
        cell_w = (aw - gap * (cols - 1)) / cols
        cell_h = (ah - gap * (rows - 1)) / rows
        return min(cell_w - cw, (cell_h - ch) * aspect)

    cols = columns or max(range(1, n + 1), key=view_width)
    rows = math.ceil(n / cols)
    vw = math.floor(view_width(cols))
    vh = round(vw / aspect)
    ow, oh = vw + cw, vh + ch

    grid_w = cols * ow + gap * (cols - 1)
    grid_h = rows * oh + gap * (rows - 1)
    x0 = {"left": left, "right": left + aw - grid_w}.get(align, left + (aw - grid_w) // 2)
    y0 = top + (ah - grid_h) // 2
    return [Cell(x0 + (k % cols) * (ow + gap), y0 + (k // cols) * (oh + gap), ow, oh)
            for k in range(n)]


def _chrome(top_hwnd: int, bind_hwnd: int) -> tuple[int, int]:
    ol, ot, or_, ob = win32gui.GetWindowRect(top_hwnd)
    il, it, ir, ib = win32gui.GetWindowRect(bind_hwnd)
    return (or_ - ol) - (ir - il), (ob - ot) - (ib - it)


def tile(ld: LDConsole, profile: Profile) -> list[str]:
    """Tile the running instances in profile order. Returns problem lines (empty = all placed)."""
    set_dpi_aware()
    insts = [ld.info(i) for i in profile.instances]
    running = [x for x in insts if x.top_hwnd and win32gui.IsWindow(x.top_hwnd)]
    problems = [f"instance {x.index} ({x.name}) has no window; is it running?"
                for x in insts if x not in running]
    if not running:
        return problems

    first = running[0]
    chrome = _chrome(first.top_hwnd, first.bind_hwnd)
    aspect = first.width / first.height
    lay = profile.layout
    area = primary_work_area()
    # Keep every slot in place even if an instance is missing, so positions stay predictable.
    cells = plan_grid(len(insts), area, chrome, aspect, lay.columns, lay.gap, lay.align)
    log.info("layout: area %s, chrome %s, window %dx%d", area, chrome, cells[0].w, cells[0].h)

    for inst, cell in zip(insts, cells):
        if inst not in running:
            continue
        hwnd = inst.top_hwnd
        if win32gui.IsIconic(hwnd) or win32gui.GetWindowPlacement(hwnd)[1] == win32con.SW_SHOWMAXIMIZED:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        win32gui.MoveWindow(hwnd, cell.x, cell.y, cell.w, cell.h, True)

        l, t, r, b = win32gui.GetWindowRect(hwnd)
        if (l, t, r - l, b - t) != (cell.x, cell.y, cell.w, cell.h):
            problems.append(f"instance {inst.index} ({inst.name}) landed at {(l, t, r - l, b - t)}, "
                            f"wanted {(cell.x, cell.y, cell.w, cell.h)}")
        else:
            log.info("[%d %s] placed at %d,%d size %dx%d", inst.index, inst.name,
                     cell.x, cell.y, cell.w, cell.h)
    return problems
