"""Per-account AI switches (overlay <-> practice mode)."""
from core import ai_switch, crew
from tests.test_crew import OPEN, PICKED, VOTED, make, no_sleep  # noqa: F401  (fixture)


def test_default_on_and_toggle(tmp_path):
    f = tmp_path / "ai.json"
    assert ai_switch.enabled(2, f)
    ai_switch.set_enabled(2, False, f)
    assert not ai_switch.enabled(2, f) and ai_switch.enabled(3, f)
    ai_switch.set_enabled(2, True, f)
    assert ai_switch.enabled(2, f)


def test_switched_off_bot_does_not_vote(tmp_path, monkeypatch):
    f = tmp_path / "ai.json"
    ai_switch.set_enabled(2, False, f)
    monkeypatch.setattr(ai_switch, "STATE", f)
    monkeypatch.setattr(ai_switch, "enabled", lambda i, path=f: ai_switch.load(path).get(i, True))
    pr, human, bots = make([OPEN, OPEN, PICKED, PICKED, VOTED], [OPEN, OPEN, VOTED])
    pr.follow_vote()
    by_index = {b.index: b for b in bots}
    assert by_index[2].taps == []                       # you have that one
    assert by_index[0].taps and by_index[3].taps
    assert any("AI is off" in e for e in pr.events)


def test_impostor_switches_off_and_back(tmp_path):
    f, a = tmp_path / "ai.json", tmp_path / "auto.json"
    assert ai_switch.impostor_off(1, f, a) and not ai_switch.enabled(1, f)
    assert ai_switch.crewmate_again(1, f, a) and ai_switch.enabled(1, f)
    # one you switched off yourself is never switched back on
    ai_switch.set_enabled(2, False, f, auto=a)
    assert not ai_switch.impostor_off(2, f, a)
    assert not ai_switch.crewmate_again(2, f, a) and not ai_switch.enabled(2, f)
    # your click after an automatic switch-off wins too
    ai_switch.impostor_off(3, f, a)
    ai_switch.set_enabled(3, False, f, auto=a)
    assert not ai_switch.crewmate_again(3, f, a)


def test_tool_switching_keeps_the_impostor_mark(tmp_path):
    """A test tool turning the AI off and back on (by_user=False) must not make an Impostor's
    automatic switch-off look like yours: next match as crewmate it comes back on."""
    f, a = tmp_path / "on.json", tmp_path / "auto.json"
    ai_switch.impostor_off(2, f, a)
    ai_switch.set_enabled(2, False, f, by_user=False, auto=a)
    ai_switch.set_enabled(2, False, f, by_user=False, auto=a)
    assert ai_switch.crewmate_again(2, f, a) and ai_switch.enabled(2, f)
