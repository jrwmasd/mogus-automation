import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from core import profile_io
from core.profile import load_profile

DEFAULT = Path(__file__).resolve().parent.parent / "profiles" / "default.yaml"


@pytest.fixture
def prof(tmp_path, monkeypatch):
    monkeypatch.setattr(profile_io, "BACKUPS", tmp_path / "backups")
    p = tmp_path / "profile.yaml"
    shutil.copy(DEFAULT, p)
    return p


def test_capture_writes_values_keeps_comments_and_backs_up(prof):
    captured = {
        "account": {"controls": "joystick", "joystick_size": None, "sfx_volume": 40, "music_volume": 0,
                    "censor_chat": True, "friend_invites": True, "colorblind_text": True, "screen_shake": False},
        "game_options": {"impostors": 2.0, "kill_cooldown": 22.5, "kill_distance": "medium"},
    }
    changes = profile_io.save_sections(prof, captured)
    p = load_profile(prof)
    assert p.account.sfx_volume == 40 and p.account.music_volume == 0 and p.account.censor_chat is True
    assert p.account.joystick_size == 50                      # None = left as it was
    assert p.game_options.impostors == 2 and p.game_options.kill_cooldown == 22.5
    assert "impostors: 2\n" in prof.read_text() or "impostors: 2 " in prof.read_text()   # stored as 2, not 2.0
    assert "# Host only" in prof.read_text()                  # comments kept
    assert "music_volume: 60 -> 0" in changes["account"]
    assert len(list((prof.parent / "backups").glob("*.yaml"))) == 1


def test_nothing_changed_writes_nothing(prof):
    before = prof.read_text()
    assert profile_io.save_sections(prof, {"account": {"sfx_volume": 60}}) == {}
    assert prof.read_text() == before
    assert not (prof.parent / "backups").exists()


def test_invalid_capture_is_refused(prof):
    before = prof.read_text()
    with pytest.raises(ValidationError):
        profile_io.save_sections(prof, {"game_options": {"impostors": 7}})
    assert prof.read_text() == before
