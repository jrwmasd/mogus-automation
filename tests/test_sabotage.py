"""Sabotages: reading them off the task list, the repair screens, and who goes to fix them."""
from pathlib import Path

import cv2

from core import crew, sabotage

M = Path(__file__).parent / "fixtures" / "match"
img = lambda name: cv2.imread(str(M / name))


def test_sabotage_lines():
    assert sabotage.active(img("play_crew2.jpg")) is None             # normal task list
    assert sabotage.active(img("play_impostor.jpg")) is None          # "Sabotage and kill everyone"
    assert sabotage.active(img("lights_sabotage.png")) == "lights"    # yellow "Fix Lights"
    assert sabotage.active(img("comms_sabotage.png")) == "comms"
    assert sabotage.active(img("sabotage_crew.jpg")) == "reactor"     # also a ghost's screen
    assert sabotage.is_dead(img("sabotage_crew.jpg"))
    assert not sabotage.is_dead(img("play_crew2.jpg"))


def test_crew_roles_from_play():
    from core.practice import role_in_play
    assert role_in_play(img("play_impostor.jpg")) == "impostor"
    assert role_in_play(img("play_crew2.jpg")) == "crewmate"


def test_repair_screens():
    lights, comms = img("lights_switches.png"), img("comms_dial.png")
    assert sabotage.lights_open(lights) and sabotage.lights_off(lights) == [641, 750, 858]
    assert sabotage.comms_open(comms) and not sabotage.keypad_open(comms)
    assert not sabotage.lights_open(img("lights_sabotage.png"))       # in play, panel not open
    for code in ("63689", "34938"):
        pad = img(f"o2_keypad_{code}.png")
        assert sabotage.keypad_open(pad) and sabotage.read_o2_code(pad) == code


class Dev:
    def __init__(self, index, name):
        self.index, self.name, self.last_frame = index, name, None


def test_nearest_free_crewmates_get_the_consoles(monkeypatch):
    monkeypatch.setattr(crew.ai_switch, "enabled", lambda i: i != 3)    # you took instance 3
    devs = [Dev(i, f"d{i}") for i in range(4)]
    pr = crew.Practice(devs, roles={0: "crewmate", 1: "impostor", 2: "crewmate", 3: "crewmate"})
    pr.positions = {0: (1080, 360), 2: (400, 300), 3: (1100, 270)}
    pr.on_sabotage("o2")              # keypads: Admin (1088,367), O2 room (1103,270)
    assert pr.jobs == {0: 0, 2: 1}    # 3 is nearest the O2 keypad but switched off
    pr.on_sabotage(None)
    assert pr.jobs == {}


def test_missing_icon_is_dead_only_when_the_screen_says_so(monkeypatch):
    monkeypatch.setattr(crew.walk, "close_map", lambda d: None)
    monkeypatch.setattr(crew.time, "sleep", lambda s: None)

    class Dev:
        def __init__(self, index, frame):
            self.index, self.name, self.frame = index, f"bot{index}", frame
            self.serial, self.pushed = f"emulator-{index}", []

        def screenshot(self):
            return self.frame

    monkeypatch.setattr(crew.walk, "push_joystick", lambda d, dx, dy, s: d.pushed.append((dx, dy)))
    ghost, comms, plain = Dev(0, img("sabotage_crew.jpg")), Dev(2, img("comms_sabotage.png")), Dev(3, img("play_crew2.jpg"))
    pr = crew.Practice([ghost, comms, plain], roles={0: "crewmate", 2: "crewmate", 3: "crewmate"})
    pr.stop.wait = lambda t=None: None
    assert pr.icon_lost(ghost) and pr.dead == {0}
    assert not pr.icon_lost(comms) and pr.sabotage == "comms"     # comms hides the icon
    crew.walk.LAST_POS[plain.serial] = (955, 363)                   # on a task marker
    assert not pr.icon_lost(plain) and pr.dead == {0}
    assert plain.pushed and plain.serial not in crew.walk.LAST_POS  # stepped off, will re-find it


def test_bots_frames_catch_a_sabotage_and_brief_misses_do_not_end_it(monkeypatch):
    import time
    monkeypatch.setattr(crew.ai_switch, "enabled", lambda index, path=None: True)

    class Dev:
        def __init__(self, index, frame):
            self.index, self.name, self.last_frame, self.last_frame_at = index, f"d{index}", frame, time.monotonic()

    you, bot = Dev(0, img("play_impostor.jpg")), Dev(1, img("comms_sabotage.png"))
    pr = crew.Practice([you, bot], roles={0: "impostor", 1: "crewmate"})
    pr.check_sabotage(you.last_frame)                  # your screen misses it; the bot's shows it
    assert pr.sabotage == "comms" and pr.jobs == {1: 0}
    bot.last_frame = img("play_crew2.jpg")
    pr.check_sabotage(you.last_frame)                  # not seen for a moment (alarm flash): still on
    pr.check_sabotage(you.last_frame)
    assert pr.sabotage == "comms" and pr.jobs == {1: 0}
    pr.missing_since -= crew.SAB_GONE_S + 1            # not seen for longer than SAB_GONE_S: over
    pr.check_sabotage(you.last_frame)
    assert pr.sabotage is None


def test_red_alarm_flash_and_the_local_match_screens():
    assert sabotage.red_alarm(img("reactor_flash_map.png"))           # peak of the flash
    assert sabotage.red_alarm(img("sabotage_map.jpg"))                # flash fading
    for name in ("reactor_map_pink.png", "play_crew2.jpg", "play_impostor.jpg", "end_local_victory.png",
                 "lights_sabotage.png", "comms_sabotage.png"):
        assert not sabotage.red_alarm(img(name)), name
    from core import vision
    assert vision.find(img("voting_results.png"), "meeting_proceed")
    assert crew.match_over(img("end_local_victory.png"))
    assert not crew.match_over(img("voting_results.png"))


def test_icon_is_washed_out_in_the_flash():
    flash = img("reactor_flash_map.png")
    assert crew.walk.own_position(flash, (179, 79, 199)) is None       # the icon is washed out


def test_reactor_stays_on_while_the_alarm_flashes(monkeypatch):
    monkeypatch.setattr(crew.ai_switch, "enabled", lambda index, path=None: True)

    class Dev:
        def __init__(self, index):
            self.index, self.name, self.last_frame, self.last_frame_at = index, f"d{index}", None, 0.0

    pr = crew.Practice([Dev(0), Dev(1)], roles={0: "impostor", 1: "crewmate"})
    pr.on_sabotage("reactor")
    pr.missing_since = 0.0                                             # "not read" for ages...
    pr.check_sabotage(img("reactor_flash_map.png"))                    # ...but the screen flashes red
    assert pr.sabotage == "reactor" and pr.missing_since is None


def test_folded_task_list_is_noticed():
    assert sabotage.tasks_collapsed(img("tasks_collapsed.png"))
    for name in ("play_crew2.jpg", "play_impostor.jpg", "sabotage_crew.jpg", "voting_results.png"):
        assert not sabotage.tasks_collapsed(img(name)), name


def test_sharp_turn_at_speed_brakes():
    assert crew.walk.sharp_turn((60, 0), (0, 1)) and not crew.walk.sharp_turn((60, 0), (1, 0.2))
    assert not crew.walk.sharp_turn((10, 0), (0, 1))            # slow anyway: no need


def test_reactor_hand_scanner_is_recognised_not_the_task_panel():
    assert sabotage.panel_open("reactor", img("reactor_scanner.png"))
    assert not sabotage.panel_open("reactor", img("reactor_manifolds_task.png"))   # a task next to it
    assert not sabotage.panel_open("reactor", img("play_crew2.jpg"))


def test_o2_code_read_under_the_red_alarm():
    assert sabotage.read_o2_code(img("o2_keypad_00217_red.png")) == "00217"


def test_voted_out_bot_reads_as_dead():
    """Ejected in a meeting: a ghost in space, no map icon. Its screen says so."""
    frame = img("ghost_after_vote.png")
    assert sabotage.is_dead(None, sabotage.warm_text(frame))
