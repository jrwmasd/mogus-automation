"""Practice-mode meeting logic, offline: fake devices replay real private-match screenshots."""
from pathlib import Path

import cv2
import pytest

from core import crew, practice
from core.practice import CONFIRM_OFFSET, SKIP_CONFIRM, vote_panels

M = Path(__file__).parent / "fixtures" / "meeting"
OPEN = cv2.imread(str(M / "vote_open.png"))
PICKED = cv2.imread(str(M / "vote_panel_selected.png"))       # tick on panel slot 1
SKIPPED = cv2.imread(str(M / "vote_skip_selected.png"))        # tick next to SKIP VOTE
PLAY = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "play_dim_use.png"))


def voted(img):
    """Same meeting after confirming: no tick, and the SKIP VOTE button is gone."""
    out = img.copy()
    out[575:610, 375:500] = out[560:595, 375:500]           # paint over SKIP VOTE with tablet
    return out


VOTED = voted(OPEN)


class FakeDev:
    def __init__(self, index, name, frames):
        self.index, self.name, self.frames, self.taps = index, name, list(frames), []

    def screenshot(self):
        return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]

    def tap(self, x, y):
        self.taps.append((int(x), int(y)))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(crew.time, "sleep", lambda s: None)
    monkeypatch.setattr(practice.time, "sleep", lambda s: None)
    real = crew.ai_switch.enabled                                   # ignore the live switch file
    monkeypatch.setattr(crew.ai_switch, "enabled",
                        lambda index, path=None: True if path is None else real(index, path))


def make(human_frames, bot_frames):
    human = FakeDev(1, "you", human_frames)
    bots = [FakeDev(i, f"bot{i}", bot_frames) for i in (0, 2, 3)]
    pr = crew.Practice([bots[0], human, bots[1], bots[2]],
                       roles={0: "crewmate", 1: "impostor", 2: "crewmate", 3: "crewmate"})
    return pr, human, bots


def test_bots_vote_for_the_same_player():
    # you: voting open -> select slot 1 -> confirmed. Bots: clean voting screen, then voted.
    pr, human, bots = make([OPEN, OPEN, PICKED, PICKED, VOTED], [OPEN, OPEN, VOTED])
    pr.follow_vote()
    target = vote_panels(OPEN)[1]
    for b in bots:
        assert b.taps == [target.center, (target.x + CONFIRM_OFFSET[0], target.y + CONFIRM_OFFSET[1])]
    assert sum("voted the same player as you did: done" in e for e in pr.events) == 3


def test_bots_skip_when_you_skip():
    pr, human, bots = make([OPEN, OPEN, SKIPPED, VOTED], [OPEN, OPEN, VOTED])
    pr.follow_vote()
    for b in bots:
        assert b.taps[-1] == SKIP_CONFIRM
    assert sum("voted skip as you did: done" in e for e in pr.events) == 3


def test_no_vote_from_you_means_no_votes():
    # you select, cancel (tick gone but SKIP VOTE still there), then the meeting ends
    pr, human, bots = make([OPEN, OPEN, PICKED, OPEN, PLAY], [OPEN])
    pr.follow_vote()
    assert all(b.taps == [] for b in bots)
    assert any("without a vote from you" in e for e in pr.events)


def test_meeting_with_strangers_still_votes():
    """Stranger check disabled: bots vote even with strangers on the voting screen."""
    big = cv2.imread(str(M / "results_14.png"))              # 14 players on the voting screen
    pr, human, bots = make([big], [OPEN])
    pr.follow_vote()
    assert not pr.stop.is_set()


# --- `practice --now`: taking over a running match ---------------------------------------
RESULTS_14 = cv2.imread(str(Path(__file__).parent / "fixtures" / "meeting" / "results_14.png"))


def test_unchecked_match_with_strangers_still_runs():
    """Stranger check disabled: unverified match with strangers still runs."""
    pr, human, bots = make([RESULTS_14], [RESULTS_14])
    pr.unverified = True
    pr.follow_vote()
    assert not pr.stop.is_set()


def test_unchecked_match_is_checked_by_a_meeting_with_only_our_accounts():
    pr, human, bots = make([OPEN, OPEN, SKIPPED, VOTED], [OPEN, OPEN, VOTED])
    pr.unverified = True
    pr.follow_vote()
    assert not pr.stop.is_set() and not pr.unverified
    assert all(b.taps[-1] == SKIP_CONFIRM for b in bots)


# --- reporting bodies -------------------------------------------------------------------------
FIXM = Path(__file__).parent / "fixtures" / "match"


def test_report_lit_only_with_a_body_in_sight():
    assert crew.report_lit(cv2.imread(str(FIXM / "report_lit_body.png")))
    assert not crew.report_lit(cv2.imread(str(FIXM / "report_dim_table.png")))   # body behind a table
    assert not crew.report_lit(cv2.imread(str(FIXM / "report_dim_dark.png")))    # dim on a dark floor


def test_a_bot_reports_once_and_others_stay_quiet():
    lit = cv2.imread(str(FIXM / "report_lit_body.png"))
    pr, human, bots = make([PLAY], [lit])
    assert pr.report_if_body(bots[0], lit)
    assert bots[0].taps == [crew.REPORT_BUTTON]
    assert not pr.report_if_body(bots[1], lit)          # the meeting is already starting
    assert bots[1].taps == []
    assert any("found a body and reported it" in e for e in pr.events)


def test_ghosts_and_your_accounts_never_report():
    lit = cv2.imread(str(FIXM / "report_lit_body.png"))
    pr, human, bots = make([PLAY], [lit])
    pr.dead.add(bots[0].index)
    assert not pr.report_if_body(bots[0], lit)
    assert not pr.report_if_body(human, lit)            # the Impostor account is yours


def test_report_toggle(monkeypatch):
    """Switched off (control window checkbox / --no-report): no reports and no glances."""
    from core import options
    lit = cv2.imread(str(FIXM / "report_lit_body.png"))
    pr, human, bots = make([PLAY], [lit])
    options.put("report_bodies", False)
    assert not options.get("report_bodies")
    assert not pr.report_if_body(bots[0], lit) and bots[0].taps == []
    assert not pr.glance(bots[0])
    options.put("report_bodies", True)
    assert pr.report_if_body(bots[0], lit)
    monkeypatch.setenv("MOGUS_REPORT_BODIES", "0")          # the environment wins
    assert not options.get("report_bodies")
