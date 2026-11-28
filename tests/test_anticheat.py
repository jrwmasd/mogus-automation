from datetime import datetime
from pathlib import Path

from core.device import Device
from core.lobby import anticheat_dropped

LOG = (Path(__file__).parent / "fixtures" / "prtcreo_anticheat.log").read_text(encoding="utf-8-sig")


def fake_device(monkeypatch) -> Device:
    d = Device(2, "prtcreo", r"C:\LDPlayer\LDPlayer14")
    monkeypatch.setattr(d, "_adb", lambda *a, **k: ("--------- beginning of main\n" + LOG).encode())
    return d


def test_detects_anticheat_drop_after_run_start(monkeypatch):
    d = fake_device(monkeypatch)
    assert anticheat_dropped(d.game_log(datetime(2026, 11, 24, 22, 38, 0)))


def test_ignores_drops_from_before_the_run(monkeypatch):
    d = fake_device(monkeypatch)
    assert not anticheat_dropped(d.game_log(datetime(2026, 11, 24, 22, 39, 30)))


def test_normal_join_is_not_flagged():
    lines = [l for l in LOG.splitlines() if "Client joining game" in l]
    assert lines and not anticheat_dropped(lines)
