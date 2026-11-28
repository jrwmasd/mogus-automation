"""mogus.py start: when is the lobby quiet enough to press START?"""
from datetime import datetime

import mogus


class FakeHost:
    def __init__(self, lines):
        self.lines = lines

    def game_log(self, since):
        return self.lines


def test_last_lobby_event_picks_latest_join_or_drop():
    host = FakeHost([
        "11-25 00:07:53.922 I/Unity   ( 2529): Player 24992 joined",
        "11-25 00:07:54.180 W/Unity   ( 2529): [Gameplay] > [AmongUsClient] > A player without a character disconnected: 24992: True",
        "11-25 00:07:55.000 I/Unity   ( 2529): GameStartManager:ReallyBegin(Boolean)",
    ])
    assert mogus.last_lobby_event(host) == datetime(datetime.now().year, 11, 25, 0, 7, 54, 180000)


def test_no_events_means_quiet():
    assert mogus.last_lobby_event(FakeHost(["11-25 00:07:55.000 I/Unity ( 1): something else"])) is None


def test_lobby_full_only_at_15_of_15():
    from pathlib import Path
    import cv2
    d = Path(__file__).parent / "fixtures"
    assert mogus.lobby_full(cv2.imread(str(d / "lobby_count" / "full_15.png")), 15)
    assert not mogus.lobby_full(cv2.imread(str(d / "lobby_count" / "11_of_15.png")), 15)
    assert not mogus.lobby_full(cv2.imread(str(d / "0_lobby_public.png")), 15)     # 4/15


def test_ghost_owners_from_spawn_errors():
    host = FakeHost([
        "11-25 00:39:55.403 I/Unity   ( 2487): Player 669 joined",
        "11-25 00:39:55.635 E/Unity   ( 2487): WHAT!? child net obj on spawn with id 4, owner id 669, and flags IsClientCharacter is now null during serialize values",
        "11-25 00:39:55.637 E/Unity   ( 2487): WHAT!? child net obj on spawn with id 4, owner id 669, and flags IsClientCharacter is now null during serialize values",
        "11-25 00:40:30.145 E/Unity   ( 2487): WHAT!? child net obj on spawn with id 4, owner id 688, and flags IsClientCharacter is now null during serialize values",
    ])
    assert mogus.ghost_owners(host, datetime.now()) == {"669", "688"}


def test_explain_cancel_saves_frames_and_summarises(tmp_path, monkeypatch, caplog):
    import logging
    from pathlib import Path
    import cv2
    d = Path(__file__).parent / "fixtures" / "lobby_count"
    full, eleven = cv2.imread(str(d / "full_15.png")), cv2.imread(str(d / "11_of_15.png"))

    class Host(FakeHost):
        def screenshot(self):
            return eleven

    host = Host([
        "11-25 00:48:23.944 I/Unity   ( 2487): Player 209 joined",
        "11-25 00:48:24.100 E/Unity   ( 2487): WHAT!? child net obj on spawn with id 4, owner id 209, and flags IsClientCharacter is now null during serialize values",
    ])
    monkeypatch.setattr(mogus, "ROOT", tmp_path)
    monkeypatch.setattr(mogus.time, "sleep", lambda s: None)
    with caplog.at_level(logging.INFO, logger="mogus"):
        mogus.explain_cancel(host, 2, datetime(2026, 11, 25, 0, 48, 23), [full], 15)
    saved = sorted(p.name for p in (tmp_path / "captures" / "start_cancels").iterdir())
    assert saved == [f"20261125-004823_press2_{k:02d}.png" for k in range(3)]
    msg = caplog.text
    assert "lobby NOT full" in msg and "last join" in msg and "Player 209 joined" in msg and "broken character (owner 209)" in msg


def test_player_count_handles_5_read_as_8():
    from pathlib import Path
    import cv2
    from core.lobby import player_count
    d = Path(__file__).parent / "fixtures"

    class Dev:
        def __init__(self, img):
            self.img = img

        def screenshot(self):
            return self.img

    assert player_count(Dev(cv2.imread(str(d / "lobby_count" / "full_15.png")))) == 15   # OCR says 18
    assert player_count(Dev(cv2.imread(str(d / "lobby_count" / "11_of_15.png")))) == 11
    assert player_count(Dev(cv2.imread(str(d / "0_lobby_public.png")))) == 4
