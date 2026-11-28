"""Thin wrapper around LDPlayer's ldconsole.exe command line."""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class InstanceInfo:
    """One row of `ldconsole list2`."""

    index: int
    name: str
    top_hwnd: int      # outer emulator window handle (0 when not running)
    bind_hwnd: int     # render child window handle
    android_started: bool
    pid: int
    vbox_pid: int
    width: int
    height: int
    dpi: int

    @classmethod
    def parse(cls, line: str) -> "InstanceInfo":
        f = line.strip().split(",")
        if len(f) < 10:
            raise ValueError(f"unexpected list2 line: {line!r}")
        # The name may itself contain commas; numeric fields are fixed at both ends.
        name = ",".join(f[1:-8])
        idx, top, bind, started, pid, vpid, w, h, dpi = (
            f[0], *f[-8:]
        )
        return cls(int(idx), name, int(top), int(bind), started == "1",
                   int(pid), int(vpid), int(w), int(h), int(dpi))


class LDConsoleError(RuntimeError):
    pass


class LDConsole:
    def __init__(self, ldplayer_dir: str | Path):
        self.exe = Path(ldplayer_dir) / "ldconsole.exe"
        if not self.exe.is_file():
            raise FileNotFoundError(f"ldconsole.exe not found at {self.exe}")

    def _run(self, *args: str, timeout: float = 60) -> str:
        cmd = [str(self.exe), *args]
        log.debug("ldconsole %s", " ".join(args))
        res = subprocess.run(cmd, capture_output=True, timeout=timeout,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # no console flash from windowless callers
        out = res.stdout.decode("utf-8", errors="replace").strip()
        # ldconsole often returns non-zero codes on success, so only stdout is trusted.
        return out

    # --- queries -----------------------------------------------------------
    def list2(self) -> list[InstanceInfo]:
        return [InstanceInfo.parse(l) for l in self._run("list2").splitlines() if l.strip()]

    def info(self, index: int) -> InstanceInfo:
        for inst in self.list2():
            if inst.index == index:
                return inst
        raise LDConsoleError(f"no LDPlayer instance with index {index}")

    def is_running(self, index: int) -> bool:
        return self._run("isrunning", "--index", str(index)).lower() == "running"

    # --- actions -----------------------------------------------------------
    def launch(self, index: int) -> None:
        self._run("launch", "--index", str(index))

    def quit(self, index: int) -> None:
        self._run("quit", "--index", str(index))

    def modify_resolution(self, index: int, w: int, h: int, dpi: int) -> None:
        self._run("modify", "--index", str(index), "--resolution", f"{w},{h},{dpi}")

    def run_app(self, index: int, package: str) -> None:
        self._run("runapp", "--index", str(index), "--packagename", package)

    def adb(self, index: int, command: str, timeout: float = 30) -> str:
        """Run an adb command (e.g. 'shell getprop x') against one instance.

        Raises AdbUnavailable when adb can't see the device (ADB debugging off, or VM down).
        """
        out = self._run("adb", "--index", str(index), "--command", command, timeout=timeout)
        if "not found" in out and out.startswith("adb"):
            raise AdbUnavailable(out)
        return out

    # --- per-instance config file -----------------------------------------
    def config_path(self, index: int) -> Path:
        return self.exe.parent / "vms" / "config" / f"leidian{index}.config"

    def set_config(self, index: int, key: str, value, backup_dir: Path | None = None) -> bool:
        """Set one key in leidianN.config. Returns True if the file changed.

        LDPlayer rewrites this file on exit, so it is only edited while the instance is stopped.
        """
        if self.is_running(index):
            raise LDConsoleError(f"instance {index} must be stopped to edit its config")
        path = self.config_path(index)
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get(key) == value:
            return False
        if backup_dir:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup_dir / f"{path.name}.{time.strftime('%Y%m%d-%H%M%S')}.bak")
        data[key] = value
        path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
        log.info("instance %d: set %s = %r", index, key, value)
        return True

    def get_config(self, index: int, key: str, default=None):
        return json.loads(self.config_path(index).read_text(encoding="utf-8")).get(key, default)


class AdbUnavailable(LDConsoleError):
    pass
