"""M1: launch instances, wait for Android to boot, start Among Us."""
from __future__ import annotations

import ctypes
import logging
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .ldconsole import AdbUnavailable, LDConsole
from .profile import Profile

log = logging.getLogger(__name__)
POLL = 2.0
ADB_KEY = "basicSettings.adbDebug"   # 1 = ADB debugging, local connection
BACKUPS = Path(__file__).resolve().parent.parent / "backups"


@dataclass
class LaunchResult:
    index: int
    ok: bool
    message: str
    seconds: float
    attempts: int = 1


class LaunchFailed(RuntimeError):
    pass


def check_resolutions(ld: LDConsole, profile: Profile) -> list[str]:
    """Return a problem line for every instance whose resolution differs from the profile."""
    want = tuple(profile.launch.resolution)
    problems = []
    for i in profile.instances:
        inst = ld.info(i)
        have = (inst.width, inst.height, inst.dpi)
        if have != want:
            problems.append(f"instance {i} ({inst.name}) is {have[0]}x{have[1]} dpi {have[2]}, "
                            f"expected {want[0]}x{want[1]} dpi {want[2]}")
    return problems


MEM_KEY = "advancedSettings.memorySize"   # MB reserved by each VM
COMMIT_MARGIN_MB = 2048
VM_OVERHEAD_MB = 2304     # per VM on top of its configured memory (graphics, VM process). Measured
                          # 2026-11-24: four 2 GB VMs raised commit by ~17 GB (~4.2 GB each).


def _commit_available_mb() -> int:
    """Windows commit headroom (RAM + page file not yet promised), in MB."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPageFile // (1024 * 1024)


LOW_COMMIT_MB = 6000          # less than this commit headroom left: emulators should be restarted
LOW_RAM_MB = 1500             # ... or less free RAM than this


def _ram_available_mb() -> int:
    import psutil
    return psutil.virtual_memory().available // (1024 * 1024)


def emulator_commit_mb() -> int:
    """Memory the running emulators (Ld9BoxHeadless) have reserved: they grow over hours."""
    import psutil
    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        if (p.info["name"] or "").lower().startswith("ld9boxheadless"):
            total += getattr(p.info["memory_info"], "private", 0) or p.info["memory_info"].vms
    return total // (1024 * 1024)


def memory_low() -> str | None:
    """A problem line when memory is running out (the emulators grow; a restart frees it)."""
    commit, ram, emu = _commit_available_mb(), _ram_available_mb(), emulator_commit_mb()
    if commit < LOW_COMMIT_MB or ram < LOW_RAM_MB:
        return (f"memory is low: {commit} MB commit and {ram} MB RAM free; the emulators have "
                f"reserved {emu} MB (they grow over hours). Restarting them frees it.")
    return None


def memory_summary() -> str:
    return (f"{_ram_available_mb() / 1024:.1f} GB RAM free, {_commit_available_mb() / 1024:.1f} GB commit "
            f"free, emulators {emulator_commit_mb() / 1024:.1f} GB")


def check_memory(ld: LDConsole, profile: Profile) -> str | None:
    """Return a problem line if the instances still to launch won't fit in Windows' commit limit."""
    to_start = [i for i in profile.instances if not ld.is_running(i)]
    need = sum(int(ld.get_config(i, MEM_KEY, 4096)) + VM_OVERHEAD_MB for i in to_start)
    have = _commit_available_mb()
    if need + COMMIT_MARGIN_MB > have:
        sizes = ", ".join(f"{i}: {ld.get_config(i, MEM_KEY, 4096)} MB" for i in to_start)
        return (f"not enough memory to start instances {to_start}: they need about {need} MB "
                f"({sizes}, plus {VM_OVERHEAD_MB} MB overhead each) "
                f"but Windows has {have} MB of commit left (keeping {COMMIT_MARGIN_MB} MB spare). "
                f"Close other apps, lower instance memory, or enlarge the page file.")
    return None


def ensure_adb_enabled(ld: LDConsole, profile: Profile) -> None:
    """Turn on ADB debugging for every instance. A running instance without it is restarted."""
    for i in profile.instances:
        if ld.get_config(i, ADB_KEY) == 1:
            continue
        if ld.is_running(i):
            log.info("[%d] ADB debugging is off; stopping the instance to turn it on", i)
            ld.quit(i)
            _wait(lambda: not ld.is_running(i), 60, f"instance {i} to stop")
            time.sleep(2)
        ld.set_config(i, ADB_KEY, 1, backup_dir=BACKUPS)


def _wait(cond, timeout: float, what: str, abort=None) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        if abort:
            reason = abort()
            if reason:
                raise LaunchFailed(f"{what}: {reason}")
        time.sleep(POLL)
    raise LaunchFailed(f"timed out after {timeout:.0f}s waiting for {what}")


_UNSEEN_SINCE: dict[int, float] = {}       # instance -> when Android was up but adb didn't list it
_ADB_RESTARTED = threading.Event()
ADB_RESCAN_AFTER = 60.0


def _boot_completed(ld: LDConsole, index: int) -> bool:
    try:
        ok = ld.adb(index, "shell getprop sys.boot_completed").strip() == "1"
        _UNSEEN_SINCE.pop(index, None)
        return ok
    except AdbUnavailable:
        # The adb server finds emulators when it starts; one that comes up later (a slow boot)
        # can stay unlisted even though Android is running. Restarting the server finds it.
        if ld.info(index).android_started:
            since = _UNSEEN_SINCE.setdefault(index, time.monotonic())
            if time.monotonic() - since > ADB_RESCAN_AFTER and not _ADB_RESTARTED.is_set():
                _ADB_RESTARTED.set()
                log.warning("[%d] Android is up but adb doesn't list it; restarting the adb server", index)
                adb = str(ld.exe.parent / "adb.exe")
                subprocess.run([adb, "kill-server"], capture_output=True, timeout=20,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                subprocess.run([adb, "start-server"], capture_output=True, timeout=30,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return False   # VM still starting, adb device not up yet


def _app_running(ld: LDConsole, index: int, package: str) -> bool:
    return ld.adb(index, f"shell pidof {package}").strip() != ""


class _ExitWatch:
    """Reports an exited emulator only after it was seen running, or after a start-up grace period.

    `ldconsole isrunning` reads "stop" for a moment right after `launch`, which must not count.
    """

    GRACE = 30.0

    def __init__(self, ld: LDConsole, index: int):
        self.ld, self.index = ld, index
        self.seen_running = False
        self.t0 = time.monotonic()

    def __call__(self) -> str | None:
        if self.ld.is_running(self.index):
            self.seen_running = True
            return None
        if self.seen_running or time.monotonic() - self.t0 > self.GRACE:
            return "the emulator exited (crashed or was closed)"
        return None


def _bring_up_once(ld: LDConsole, profile: Profile, index: int, start_app: bool) -> str:
    name = ld.info(index).name
    gone = _ExitWatch(ld, index)
    _wait(lambda: _boot_completed(ld, index), profile.launch.boot_timeout_seconds,
          f"instance {index} ({name}) to boot", abort=gone)
    log.info("[%d %s] Android booted", index, name)
    if not start_app:
        return "booted"

    if profile.package not in ld.adb(index, "shell pm list packages innersloth"):
        raise LaunchFailed(f"{profile.package} is not installed on instance {index}")
    if not _app_running(ld, index, profile.package):
        ld.run_app(index, profile.package)
    _wait(lambda: _app_running(ld, index, profile.package), profile.launch.app_timeout_seconds,
          f"Among Us to start on instance {index} ({name})", abort=gone)
    log.info("[%d %s] Among Us running", index, name)
    return "Among Us running"


def _bring_up(ld: LDConsole, profile: Profile, index: int, t0: float, start_app: bool) -> LaunchResult:
    attempts = 1 + profile.launch.retries
    for attempt in range(1, attempts + 1):
        try:
            msg = _bring_up_once(ld, profile, index, start_app)
            return LaunchResult(index, True, msg, time.monotonic() - t0, attempt)
        except (LaunchFailed, AdbUnavailable, OSError) as e:
            log.warning("[%d] attempt %d/%d failed: %s", index, attempt, attempts, e)
            if attempt == attempts:
                return LaunchResult(index, False, str(e), time.monotonic() - t0, attempt)
            if "not installed" in str(e):
                return LaunchResult(index, False, str(e), time.monotonic() - t0, attempt)
            log.info("[%d] restarting the instance", index)
            ld.quit(index)
            try:
                _wait(lambda: not ld.is_running(index), 60, f"instance {index} to stop")
            except LaunchFailed:
                pass
            time.sleep(3)
            ld.launch(index)
    raise AssertionError("unreachable")


def launch_all(ld: LDConsole, profile: Profile, start_app: bool = True) -> list[LaunchResult]:
    t0 = time.monotonic()
    ensure_adb_enabled(ld, profile)
    problem = check_memory(ld, profile)
    if problem:
        log.error(problem)
        return [LaunchResult(i, False, "not launched: not enough memory", 0.0, 0)
                for i in profile.instances]

    launched_any = False
    for i in profile.instances:
        if ld.is_running(i):
            log.info("[%d] already running, skipping launch", i)
            continue
        if launched_any and profile.launch.stagger_seconds:
            time.sleep(profile.launch.stagger_seconds)
        log.info("[%d] launching", i)
        ld.launch(i)
        launched_any = True

    with ThreadPoolExecutor(max_workers=len(profile.instances)) as pool:
        futures = [pool.submit(_bring_up, ld, profile, i, t0, start_app) for i in profile.instances]
        return [f.result() for f in futures]
