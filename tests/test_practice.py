"""Offline checks for practice mode (vote grid, panel matching, the own-accounts gate, taps)."""
from pathlib import Path

import cv2
import numpy as np

from core import practice
from core.practice import (Gate, finger_downs, find_same_player, lobby_gate, meeting_gate,
                           panel_signature, vote_panels)

FIX = Path(__file__).parent / "fixtures"
RESULTS = cv2.imread(str(FIX / "meeting" / "results_14.png"))    # public match, 14 players
LOBBY = cv2.imread(str(FIX / "0_lobby.png"))


def test_vote_panels_counts_occupied_slots():
    panels = vote_panels(RESULTS)
    assert len(panels) == 14
    assert [p.slot for p in panels] == list(range(14))           # slot 14 is empty


def test_every_panel_matches_only_itself():
    panels = vote_panels(RESULTS)
    for p in panels:
        sig = panel_signature(RESULTS, p)
        assert find_same_player(RESULTS, sig) == p
        others = [float(cv2.matchTemplate(panel_signature(RESULTS, q), sig, cv2.TM_CCOEFF_NORMED).max())
                  for q in panels if q != p]
        assert max(others) < practice.SAME_PANEL_MIN, p


def test_match_survives_small_shift_and_avatar_overlay():
    """Another account's screen: a pixel or two off, and an "I voted" sticker on the avatar."""
    p = vote_panels(RESULTS)[4]
    sig = panel_signature(RESULTS, p)
    other = np.roll(RESULTS, (1, 2), axis=(0, 1)).copy()
    cv2.rectangle(other, (p.x + 5, p.y + 5), (p.x + 100, p.y + 60), (40, 40, 200), -1)
    assert find_same_player(other, sig).slot == p.slot


def test_meeting_gate_opens_even_with_strangers():
    """Stranger check disabled: meeting gate now always passes."""
    assert meeting_gate(RESULTS, 4).ok


class FakeDev:
    def __init__(self, index, img):
        self.index, self.name, self.img = index, f"acct{index}", img

    def screenshot(self):
        return self.img


def _gate(monkeypatch, codes, counts):
    monkeypatch.setattr(practice, "read_code", lambda d: codes[d.index])
    monkeypatch.setattr(practice, "player_count", lambda d: counts[d.index])
    return lobby_gate([FakeDev(i, LOBBY) for i in range(4)])


def test_lobby_gate(monkeypatch):
    assert _gate(monkeypatch, ["ABCDEF"] * 4, [4] * 4).ok
    assert _gate(monkeypatch, ["ABCDEF"] * 4, [4, 4, 11, 4]).ok              # strangers in — now allowed
    assert not _gate(monkeypatch, ["ABCDEF"] * 3 + ["GHIJKL"], [4] * 4).ok   # split lobbies
    assert _gate(monkeypatch, ["ABCDEF"] * 4, [4, None, 4, 4]).ok            # unreadable count — now allowed


def test_lobby_gate_needs_everyone_in_a_lobby():
    menu = cv2.imread(str(FIX / "0_menu.png"))
    g = lobby_gate([FakeDev(0, LOBBY), FakeDev(1, menu)])
    assert not g.ok and "not in a lobby" in g.reason


def test_finger_downs_two_fingers():
    ev = """\
/dev/input/event4: EV_ABS       ABS_MT_TRACKING_ID   00000001
/dev/input/event4: EV_ABS       ABS_MT_POSITION_X    00000062
/dev/input/event4: EV_ABS       ABS_MT_POSITION_Y    00000242
/dev/input/event4: EV_KEY       BTN_TOUCH            DOWN
/dev/input/event4: EV_SYN       SYN_REPORT           00000000
/dev/input/event4: EV_ABS       ABS_MT_POSITION_X    00000070
/dev/input/event4: EV_SYN       SYN_REPORT           00000000
/dev/input/event4: EV_ABS       ABS_MT_SLOT          00000001
/dev/input/event4: EV_ABS       ABS_MT_TRACKING_ID   00000002
/dev/input/event4: EV_ABS       ABS_MT_POSITION_X    00000300
/dev/input/event4: EV_ABS       ABS_MT_POSITION_Y    000000a0
/dev/input/event4: EV_SYN       SYN_REPORT           00000000
/dev/input/event4: EV_ABS       ABS_MT_TRACKING_ID   ffffffff
/dev/input/event4: EV_SYN       SYN_REPORT           00000000
/dev/input/event4: EV_ABS       ABS_MT_TRACKING_ID   00000003
/dev/input/event4: EV_SYN       SYN_REPORT           00000000
""".splitlines()
    # joystick finger, its drag (not a new tap), a second finger, then slot 1 again at the same spot
    assert list(finger_downs(ev)) == [(0x62, 0x242), (0x300, 0xa0), (0x300, 0xa0)]


def test_lobby_gate_extra_accounts_always_pass(monkeypatch):
    """Stranger check disabled: any count passes."""
    monkeypatch.setattr(practice, "read_privacy", lambda d: "private")
    assert _gate_n(monkeypatch, 15, [15] * 4).ok
    assert _gate_n(monkeypatch, 15, [14] * 4).ok


def test_lobby_gate_public_default_true(monkeypatch):
    """public_ok defaults to True: a public lobby passes when counts match."""
    monkeypatch.setattr(practice, "read_privacy", lambda d: "public")
    monkeypatch.setattr(practice, "read_code", lambda d: "ABCDEF")
    monkeypatch.setattr(practice, "player_count", lambda d: 4)
    assert lobby_gate([FakeDev(i, LOBBY) for i in range(4)]).ok
    assert not lobby_gate([FakeDev(i, LOBBY) for i in range(4)], public_ok=False).ok


def _gate_n(monkeypatch, players, counts):
    monkeypatch.setattr(practice, "read_code", lambda d: "ABCDEF")
    monkeypatch.setattr(practice, "player_count", lambda d: counts[d.index])
    return lobby_gate([FakeDev(i, LOBBY) for i in range(4)], players)


MATCH = FIX / "match"


def _m(name):
    return cv2.imread(str(MATCH / name))


def test_role_reveal_and_play():
    from core.practice import impostor_signs, in_normal_play, role_from_reveal
    assert role_from_reveal(_m("reveal_crewmate.jpg")) == "crewmate"
    assert role_from_reveal(_m("play_crewmate.jpg")) is None
    assert in_normal_play(_m("play_crewmate.jpg"))
    assert not in_normal_play(_m("voting.jpg")) and not in_normal_play(_m("emergency.jpg"))
    assert not impostor_signs(_m("play_crewmate.jpg"))
    assert not impostor_signs(_m("voting.jpg"))             # red tablet frame is ignored


def test_red_own_name_or_task_text_means_impostor():
    from core.practice import impostor_signs
    name = _m("play_crewmate.jpg").copy()
    cv2.putText(name, "Bean", (815, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
    assert impostor_signs(name)
    tasks = _m("play_crewmate.jpg").copy()
    cv2.putText(tasks, "Fake Tasks:", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    assert impostor_signs(tasks)


def test_recorded_voting_screen_grid():
    img = _m("voting.jpg")
    assert len(vote_panels(img)) == 15


def test_lobby_is_not_normal_play():
    """The lobby has a USE button and a joystick too; only a match has the task bar."""
    from core.practice import in_normal_play
    for name in ("0_lobby_public.png", "1_lobby_menu.png", "0_lobby.png"):
        assert not in_normal_play(cv2.imread(str(FIX / name))), name
    assert in_normal_play(_m("play_crewmate.jpg"))


def test_pending_choice_from_private_meeting():
    from core.practice import pending_choice
    m = FIX / "meeting"
    assert pending_choice(cv2.imread(str(m / "vote_open.png"))) is None
    p = pending_choice(cv2.imread(str(m / "vote_panel_selected.png")))
    assert p is not None and p != "skip" and p.slot == 1
    assert pending_choice(cv2.imread(str(m / "vote_skip_selected.png"))) == "skip"


def test_cached_names_match_only_themselves_on_4_player_vote():
    """Vote copying caches every panel's name image when voting opens (the tick and cross later
    cover the selected name) and looks the selected one up on each bot's clean screen."""
    img = cv2.imread(str(FIX / "meeting" / "vote_open.png"))
    panels = vote_panels(img)
    assert len(panels) == 4
    for p in panels:
        assert find_same_player(img, panel_signature(img, p)) == p


def test_normal_play_with_dim_use_button():
    """USE is dim away from anything usable; that is still normal play."""
    from core.practice import in_normal_play
    assert in_normal_play(_m("play_dim_use.png"))
    for name in ("reveal_crewmate.jpg", "emergency.jpg", "voting.jpg", "map_open_jrw.png"):
        assert not in_normal_play(_m(name)), name
