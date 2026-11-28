import shutil
import tkinter as tk
from pathlib import Path

import pytest

from core.profile import load_profile
from gui import LEAVE, ProfileForm

DEFAULT = Path(__file__).resolve().parent.parent / "profiles" / "default.yaml"


@pytest.fixture
def form(tmp_path):
    p = tmp_path / "profile.yaml"
    shutil.copy(DEFAULT, p)
    root = tk.Tk()
    root.withdraw()
    yield ProfileForm(root, p)
    root.destroy()


def test_save_unchanged_keeps_values_and_comments(form):
    before = load_profile(form.path)
    form.save()
    assert load_profile(form.path) == before
    assert "# Host only" in form.path.read_text(encoding="utf-8")


def test_edit_and_leave(form):
    form.vars[("account", "music_volume")][0].set("30")
    form.vars[("account", "screen_shake")][0].set(LEAVE)
    form.vars[("lobby", "map")][0].set("polus")
    form.save()
    p = load_profile(form.path)
    assert p.account.music_volume == 30
    assert p.account.screen_shake is None
    assert p.lobby.map == "polus"


def test_out_of_range_is_refused(form):
    form.vars[("game_options", "impostors")][0].set("9")
    with pytest.raises(Exception):
        form.save()
