"""M7: a small window for editing profiles/default.yaml and starting a run.

    .venv\\Scripts\\pythonw.exe gui.py [--profile profiles/default.yaml]

Fields are generated from the profile schema (core/profile.py), so they always match what the
tool accepts. Saving keeps the comments in the YAML file. "(leave)" means "don't touch this
setting"; it removes the line from the profile.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tkinter as tk
import typing
from pathlib import Path
from tkinter import messagebox, ttk

from pydantic import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.profile import AccountSettings, GameOptions, LobbyConfig, Profile   # noqa: E402
from core.settings import NUM_RANGE                                          # noqa: E402

LEAVE = "(leave)"
SECTIONS = [  # (yaml key, tab title, model, fields may be left out)
    ("lobby", "Lobby", LobbyConfig, False),
    ("account", "All accounts", AccountSettings, True),
    ("game_options", "Game options (host)", GameOptions, True),
]
HINTS = {"joystick_size": "0-100", "sfx_volume": "0-100", "music_volume": "0-100", "capacity": "4-15",
         "friend_invites": "Friend & Lobby Invites"}
LABELS = {"sfx_volume": "SFX volume", "impostors": "# Impostors", "emergency_meetings": "# Emergency meetings",
          "common_tasks": "# Common tasks", "long_tasks": "# Long tasks", "short_tasks": "# Short tasks",
          "game_type": "Game type", "friend_invites": "Friend invites"}


def field_kind(annotation) -> tuple[str, tuple]:
    """('choice', options) | ('bool', ()) | ('int', ()) | ('float', ()) for a model field."""
    t = annotation
    if typing.get_origin(t) is not typing.Literal:          # unwrap `X | None`
        args = [a for a in typing.get_args(t) if a is not type(None)]
        t = args[0] if args else t
    if typing.get_origin(t) is typing.Literal:
        return "choice", typing.get_args(t)
    if t is bool:
        return "bool", ()
    return ("int" if t is int else "float"), ()


def label_for(key: str) -> str:
    return LABELS.get(key, key.replace("_", " ").capitalize())


def hint_for(key: str) -> str:
    if key in NUM_RANGE:
        lo, hi, step = NUM_RANGE[key]
        return f"{lo:g}-{hi:g}" + (f", steps of {step:g}" if step != 1 else "")
    return HINTS.get(key, "")


class ProfileForm:
    """The editable fields. Kept apart from the window so it can be tested without clicking."""

    def __init__(self, master, profile_path: Path):
        self.path = profile_path
        self.yaml = YAML()
        self.yaml.preserve_quotes = True
        self.data = self.yaml.load(profile_path.read_text(encoding="utf-8")) or CommentedMap()
        self.vars: dict[tuple[str, str], tuple[tk.Variable, str]] = {}
        self.notebook = ttk.Notebook(master)
        for section, title, model, optional in SECTIONS:
            frame = ttk.Frame(self.notebook, padding=12)
            self.notebook.add(frame, text=title)
            current = self.data.get(section) or {}
            for row, (key, info) in enumerate(model.model_fields.items()):
                kind, options = field_kind(info.annotation)
                value = current.get(key, None if optional else info.default)
                ttk.Label(frame, text=label_for(key)).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=3)
                var = tk.StringVar(value=self._to_text(value, kind))
                if kind in ("choice", "bool"):
                    values = list(options) if kind == "choice" else ["on", "off"]
                    widget = ttk.Combobox(frame, textvariable=var, state="readonly", width=14,
                                          values=([LEAVE] if optional else []) + values)
                else:
                    widget = ttk.Entry(frame, textvariable=var, width=16)
                widget.grid(row=row, column=1, sticky="w", pady=3)
                hint = hint_for(key) + ("   (blank = leave)" if optional and kind in ("int", "float") else "")
                ttk.Label(frame, text=hint, foreground="#777").grid(row=row, column=2, sticky="w", padx=(10, 0))
                self.vars[(section, key)] = (var, kind)

    @staticmethod
    def _to_text(value, kind: str) -> str:
        if value is None:
            return LEAVE if kind in ("choice", "bool") else ""
        if kind == "bool":
            return "on" if value else "off"
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    @staticmethod
    def _from_text(text: str, kind: str):
        text = text.strip()
        if text in ("", LEAVE):
            return None
        if kind == "bool":
            return text == "on"
        if kind == "int":
            return int(float(text))
        if kind == "float":
            v = float(text)
            return int(v) if v.is_integer() else v
        return text

    def collect(self) -> CommentedMap:
        """Write the form into the loaded YAML (comments kept) and validate it. Raises on errors."""
        errors = []
        for (section, key), (var, kind) in self.vars.items():
            try:
                value = self._from_text(var.get(), kind)
            except ValueError:
                errors.append(f"{label_for(key)}: '{var.get()}' is not a number")
                continue
            block = self.data.setdefault(section, CommentedMap())
            if value is None:
                block.pop(key, None)
            else:
                block[key] = value
        if errors:
            raise ValueError("\n".join(errors))
        Profile.model_validate(_plain(self.data))   # same checks the tool runs
        return self.data

    def save(self) -> None:
        data = self.collect()
        with self.path.open("w", encoding="utf-8") as f:
            self.yaml.dump(data, f)


def _plain(obj):
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_plain(v) for v in obj]
    return obj


def explain(e: ValidationError) -> str:
    return "\n".join(f"{' > '.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(ROOT / "profiles" / "default.yaml"))
    path = Path(ap.parse_args().profile)

    root = tk.Tk()
    root.title("Mogus settings")
    root.resizable(False, False)
    holder = ttk.Frame(root)
    holder.pack(fill="both", expand=True, padx=10, pady=(10, 0))
    form = None

    def load_form() -> None:
        nonlocal form
        tab = form.notebook.index("current") if form else 0
        if form:
            form.notebook.destroy()
        form = ProfileForm(holder, path)
        form.notebook.pack(fill="both", expand=True)
        form.notebook.select(tab)

    load_form()
    ttk.Label(root, text=f"Profile: {path}", foreground="#777").pack(anchor="w", padx=12, pady=(6, 0))

    status = tk.StringVar(value="")

    def save(quiet=False) -> bool:
        try:
            form.save()
        except ValidationError as e:
            messagebox.showerror("Not saved", explain(e))
            return False
        except ValueError as e:
            messagebox.showerror("Not saved", str(e))
            return False
        status.set("Saved.")
        return True

    py = ROOT / ".venv" / "Scripts" / "python.exe"

    def console(args: str) -> subprocess.Popen:
        return subprocess.Popen(f'cmd /c ""{py}" mogus.py {args} --profile "{path}" & echo. & pause"',
                                cwd=ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE)

    def start(command: str) -> None:
        if not save():
            return
        console(command)
        status.set(f"Started '{command}' in a new window.")

    def capture() -> None:
        if not messagebox.askokcancel(
                "Capture from emulator",
                "Reads the settings from the host emulator (instance 0) and saves them into this "
                "profile. The old profile is backed up first.\n\nThe emulator must be in a lobby it "
                "created (PLAY > ONLINE > CREATE GAME) for game options to be captured too.\n\n"
                "Unsaved changes in this window will be replaced."):
            return
        proc = console("capture")
        status.set("Capturing... the form reloads when it finishes.")

        def wait():
            if proc.poll() is None:
                root.after(1000, wait)
            else:
                load_form()
                status.set("Reloaded from the profile.")
        root.after(1000, wait)

    def reload() -> None:
        load_form()
        status.set("Reloaded from the profile.")

    buttons = ttk.Frame(root, padding=(10, 10, 10, 0))
    buttons.pack(fill="x")
    ttk.Button(buttons, text="Save", command=save).pack(side="left")
    ttk.Button(buttons, text="Save + Run everything", command=lambda: start("run")).pack(side="left", padx=6)
    ttk.Button(buttons, text="Save + Apply settings", command=lambda: start("settings")).pack(side="left")
    ttk.Button(buttons, text="Close", command=root.destroy).pack(side="right")
    row2 = ttk.Frame(root, padding=10)
    row2.pack(fill="x")
    ttk.Button(row2, text="Capture from emulator", command=capture).pack(side="left")
    ttk.Button(row2, text="Reload", command=reload).pack(side="left", padx=6)
    ttk.Label(row2, textvariable=status, foreground="#2a7").pack(side="left", padx=10)
    root.mainloop()


if __name__ == "__main__":
    main()
