"""Mogus control window: every everyday action as a button, the accounts at a glance, and the
log right there in the window. Settings are still edited in gui.py ("Settings..." opens it).

    .venv\\Scripts\\pythonw.exe control.py        (or double-click "Mogus Control.bat")
"""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from core import ai_switch, options                 # noqa: E402
from core.launcher import memory_low, memory_summary  # noqa: E402
from core.ldconsole import LDConsole                # noqa: E402
from core.profile import load_profile               # noqa: E402

PY = ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT = ROOT / "profiles" / "default.yaml"
PRACTICE = ROOT / "profiles" / "practice.yaml"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
ON_BG, OFF_BG, IDLE_BG = "#1f9d55", "#555b61", "#3a3f44"


def mogus(*args: str, profile: Path = DEFAULT) -> list[str]:
    return [str(PY), "-u", "mogus.py", *args, "--profile", str(profile)]


class Job:
    """Runs its steps one after another in a worker thread; output lines go to `out`."""

    def __init__(self, title: str, steps: list, out: queue.Queue):
        self.title, self.steps, self.out = title, steps, out
        self.proc: subprocess.Popen | None = None
        self.stopped = False
        self.ok = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        try:
            for step in self.steps:
                if self.stopped:
                    return
                if callable(step):
                    step(self)
                    continue
                self.proc = subprocess.Popen(step, cwd=ROOT, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
                                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                for raw in self.proc.stdout:
                    line = raw.decode("utf-8", errors="replace").rstrip()
                    if " DEBUG " not in line:
                        self.out.put(line)
                code = self.proc.wait()
                if code != 0 and not self.stopped:
                    self.out.put(f"--- stopped: that step ended with code {code}")
                    return
            self.ok = not self.stopped
        finally:
            self.out.put(None)                      # done marker

    def stop(self) -> None:
        self.stopped = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


def wait_all_closed(job: Job, timeout: float = 90) -> None:
    ld = LDConsole(load_profile(DEFAULT).ldplayer_dir)
    end = time.monotonic() + timeout
    job.out.put("waiting for the emulators to close...")
    while time.monotonic() < end and not job.stopped:
        if not any(ld.is_running(i) for i in load_profile(DEFAULT).instances):
            job.out.put("all closed")
            return
        time.sleep(2)


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Mogus")
        root.minsize(760, 560)
        self.profile = load_profile(DEFAULT)
        self.ld = LDConsole(self.profile.ldplayer_dir)
        self.lines: queue.Queue = queue.Queue()
        self.job: Job | None = None
        self.buttons: list[ttk.Button] = []

        style = ttk.Style(root)
        style.configure("Big.TButton", padding=(10, 8))
        style.configure("Head.TLabel", font=("Segoe UI", 10, "bold"))

        # --- accounts strip ---------------------------------------------------------------
        top = ttk.Frame(root, padding=(12, 12, 12, 4))
        top.pack(fill="x")
        ttk.Label(top, text="Accounts", style="Head.TLabel").pack(anchor="w")
        strip = ttk.Frame(top)
        strip.pack(fill="x", pady=(4, 0))
        self.cards: dict[int, tuple[tk.Label, tk.Label, tk.Label]] = {}
        for idx in self.profile.instances:
            card = tk.Frame(strip, bg=IDLE_BG, padx=10, pady=6)
            card.pack(side="left", padx=(0, 8), fill="x", expand=True)
            name = tk.Label(card, text=f"#{idx}", bg=IDLE_BG, fg="white", font=("Segoe UI", 10, "bold"))
            name.pack(anchor="w")
            state = tk.Label(card, text="...", bg=IDLE_BG, fg="#c9cdd1", font=("Segoe UI", 9))
            state.pack(anchor="w")
            ai = tk.Label(card, text="", fg="white", font=("Segoe UI", 9, "bold"), padx=6, cursor="hand2")
            ai.pack(anchor="w", pady=(4, 0))
            ai.bind("<Button-1>", lambda _e, i=idx: self.toggle_ai(i))
            self.cards[idx] = (name, state, ai)
        ttk.Label(top, text="Click AI ON / OFF to take an account over yourself during a practice match.",
                  foreground="#777").pack(anchor="w", pady=(4, 0))
        self.report_bodies = tk.BooleanVar(value=options.get("report_bodies"))
        ttk.Checkbutton(top, text="Bots report bodies (practice; takes effect at once, even mid-match)",
                        variable=self.report_bodies,
                        command=lambda: options.put("report_bodies", self.report_bodies.get())
                        ).pack(anchor="w", pady=(4, 0))
        self.memory = tk.StringVar(value="")
        self.memory_label = ttk.Label(top, textvariable=self.memory, foreground="#777")
        self.memory_label.pack(anchor="w")

        # --- actions ----------------------------------------------------------------------
        acts = ttk.Frame(root, padding=(12, 8))
        acts.pack(fill="x")
        acts.columnconfigure((0, 1, 2), weight=1, uniform="a")
        groups = [
            ("Play", [
                ("Start everything", "Launch, tile, create the lobby (your normal profile), "
                 "join all four, apply settings", self.run_normal),
                ("Press START when full", "Waits for a full lobby, then starts the match", self.start_match),
            ]),
            ("Practice (your 4 accounts, LOCAL)", [
                ("Practice match", "LOCAL lobby on your network + crewmate AI; START is pressed for you. "
                 "Play the account that shows IMPOSTOR", self.practice),
                ("Practice in this lobby", "AI for the LOCAL or private lobby that's already up", self.practice_here),
            ]),
            ("Emulators", [
                ("Restart emulators", "Fixes 'User is not logged in'. Not during a match", self.restart),
                ("Close emulators", "Closes all four. Not during a match", self.quit_all),
                ("Re-tile windows", "Puts the four windows back in the 2x2 grid", self.layout),
            ]),
        ]
        for col, (head, items) in enumerate(groups):
            box = ttk.LabelFrame(acts, text=head, padding=8)
            box.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 0))
            for text, tip, cmd in items:
                b = ttk.Button(box, text=text, style="Big.TButton", command=cmd)
                b.pack(fill="x", pady=(0, 2))
                ttk.Label(box, text=tip, foreground="#777", wraplength=220,
                          font=("Segoe UI", 8)).pack(anchor="w", pady=(0, 8))
                self.buttons.append(b)

        # --- log --------------------------------------------------------------------------
        logbar = ttk.Frame(root, padding=(12, 4, 12, 0))
        logbar.pack(fill="x")
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(logbar, textvariable=self.status, style="Head.TLabel").pack(side="left")
        self.stop_btn = ttk.Button(logbar, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="right")
        ttk.Button(logbar, text="Open logs folder",
                   command=lambda: os.startfile(ROOT / "logs")).pack(side="right", padx=6)
        ttk.Button(logbar, text="Settings...", command=self.settings).pack(side="right")
        frame = ttk.Frame(root, padding=(12, 4, 12, 12))
        frame.pack(fill="both", expand=True)
        self.log = tk.Text(frame, height=16, wrap="word", bg="#1e2124", fg="#d8dadc",
                           insertbackground="white", font=("Consolas", 9), relief="flat", padx=8, pady=6)
        sb = ttk.Scrollbar(frame, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set, state="disabled")
        sb.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        for tag, colour in (("warn", "#f0b429"), ("bad", "#ff6b6b"), ("good", "#5fd68a"), ("head", "#8ab4f8")):
            self.log.tag_configure(tag, foreground=colour)

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_accounts()
        self.pump()

    # --- accounts -------------------------------------------------------------------------
    def refresh_accounts(self) -> None:
        def read():
            try:
                infos = {i.index: i for i in self.ld.list2()}
            except Exception:
                infos = {}
            low, summary = memory_low(), memory_summary()
            self.root.after(0, lambda: self.paint_accounts(infos))
            self.root.after(0, lambda: self.paint_memory(low, summary))
        threading.Thread(target=read, daemon=True).start()
        self.root.after(3000, self.refresh_accounts)

    def paint_accounts(self, infos) -> None:
        for idx, (name, state, ai) in self.cards.items():
            info = infos.get(idx)
            name.config(text=f"#{idx}  {info.name if info else ''}".rstrip())
            running = bool(info and info.top_hwnd)
            state.config(text=("running" if info.android_started else "starting...") if running else "off")
            on = ai_switch.enabled(idx)
            ai.config(text=f"AI {'ON' if on else 'OFF'}", bg=ON_BG if on else OFF_BG)

    def paint_memory(self, low, summary) -> None:
        self.memory.set(("Memory LOW - restart the emulators between matches.  " if low else "Memory: ") + summary)
        self.memory_label.configure(foreground="#c0392b" if low else "#777")

    def toggle_ai(self, idx: int) -> None:
        ai_switch.set_enabled(idx, not ai_switch.enabled(idx))
        _, _, ai = self.cards[idx]
        on = ai_switch.enabled(idx)
        ai.config(text=f"AI {'ON' if on else 'OFF'}", bg=ON_BG if on else OFF_BG)

    # --- jobs -----------------------------------------------------------------------------
    def begin(self, title: str, steps: list) -> None:
        if self.job is not None:
            messagebox.showinfo("Busy", f"'{self.job.title}' is still running. Stop it first.")
            return
        self.write(f"=== {title}  ({time.strftime('%H:%M:%S')})", "head")
        self.status.set(f"Running: {title}...")
        for b in self.buttons:
            b.state(["disabled"])
        self.stop_btn.state(["!disabled"])
        self.job = Job(title, steps, self.lines)
        self.job.start()

    def pump(self) -> None:
        try:
            while True:
                line = self.lines.get_nowait()
                if line is None:
                    self.finished()
                else:
                    self.write(line, self.tag_for(line))
        except queue.Empty:
            pass
        self.root.after(100, self.pump)

    @staticmethod
    def tag_for(line: str) -> str | None:
        low = line.lower()
        if any(w in low for w in ("error", "failed", "removed", "traceback", "refuse", "not logged")):
            return "bad"
        if any(w in low for w in ("warning", "kicked", "stuck", "couldn't", "stopped")):
            return "warn"
        if any(w in low for w in ("done", "arrived", "fixed", "joined", "voted", "practice mode on")):
            return "good"
        return None

    def finished(self) -> None:
        job, self.job = self.job, None
        if job is None:
            return
        verdict = "stopped" if job.stopped else ("finished" if job.ok else "had a problem (see the log)")
        self.write(f"=== {job.title} {verdict}", "head")
        self.status.set(f"{job.title}: {verdict}.")
        for b in self.buttons:
            b.state(["!disabled"])
        self.stop_btn.state(["disabled"])

    def write(self, text: str, tag: str | None = None) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n", (tag,) if tag else ())
        if int(self.log.index("end-1c").split(".")[0]) > 5000:
            self.log.delete("1.0", "1000.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def stop(self) -> None:
        if self.job is not None:
            self.write("--- stopping...", "warn")
            self.job.stop()
            self.lift_touches()

    def lift_touches(self) -> None:
        """A process stopped mid-walk can leave the joystick held: let go on every emulator."""
        adb = str(Path(self.profile.ldplayer_dir) / "adb.exe")
        for i in self.profile.instances:
            subprocess.Popen([adb, "-s", f"emulator-{5554 + 2 * i}", "shell",
                              "input motionevent UP 98 578"], creationflags=NO_WINDOW,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # --- the actions ----------------------------------------------------------------------
    def run_normal(self) -> None:
        self.begin("Start everything", [mogus("run")])

    def start_match(self) -> None:
        self.begin("Press START when full", [mogus("start")])

    def practice(self) -> None:
        self.begin("Practice match", [mogus("run", profile=PRACTICE),
                                      mogus("practice", "--start", profile=PRACTICE)])

    def practice_here(self) -> None:
        self.begin("Practice in this lobby", [mogus("practice", "--start", profile=PRACTICE)])

    def restart(self) -> None:
        if messagebox.askokcancel("Restart emulators", "Close and restart all four emulators?\n\n"
                                  "Don't do this during a match: leaving a match counts against "
                                  "the account."):
            self.begin("Restart emulators", [mogus("quit"), wait_all_closed, mogus("launch")])

    def quit_all(self) -> None:
        if messagebox.askokcancel("Close emulators", "Close all four emulators?\n\n"
                                  "Don't do this during a match."):
            self.begin("Close emulators", [mogus("quit"), wait_all_closed])

    def layout(self) -> None:
        self.begin("Re-tile windows", [mogus("layout")])

    def settings(self) -> None:
        pyw = PY.with_name("pythonw.exe")
        subprocess.Popen([str(pyw if pyw.exists() else PY), str(ROOT / "gui.py")], cwd=ROOT)

    def close(self) -> None:
        if self.job is not None and not messagebox.askokcancel(
                "Quit", f"'{self.job.title}' is still running. Stop it and close?"):
            return
        if self.job is not None:
            self.job.stop()
            self.lift_touches()
        self.root.destroy()


def main() -> int:
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
