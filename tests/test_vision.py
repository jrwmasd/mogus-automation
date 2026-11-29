"""Offline vision regression: every template matches exactly the screens it should.

Fixtures are real 1718x678 screenshots from Among Us v19a (0_* from ises, 1_* from jrw).
If a game update changes a screen, recapture the template and the fixture together.
"""
from pathlib import Path

import cv2
import pytest

from core.vision import LOBBY_CODE, find, read_text, template_dir

FIX = Path(__file__).parent / "fixtures"
SCREENS = {p.stem: cv2.imread(str(p)) for p in sorted(FIX.glob("*.png"))}

MENU_BEHIND = {"0_menu", "0_play", "0_online", "1_enter_code", "1_code_typed", "0_popup_inactive",
               "3_enter_full"}
MAPS = ("skeld", "mira", "polus", "airship", "fungle")
MAP_SHOTS = {f"0_map_{m}" for m in MAPS}     # Create Game screen with each map selected

# template -> fixtures it must match; it must NOT match any other fixture
EXPECTED = {
    "menu_logo": MENU_BEHIND,
    "menu_play": MENU_BEHIND - {"0_popup_inactive"},              # covered by the message box
    "menu_settings": MENU_BEHIND,
    "play_header": {"0_play"},
    "play_online": {"0_play"},
    "online_header": {"0_online"},
    "online_create": {"0_online"},
    "online_enter_code": {"0_online"},
    "online_back": {"0_online", "1_enter_code", "1_code_typed", "3_enter_full"},   # same BACK button
    "create_header": {"0_create", "0_confirm", *MAP_SHOTS},        # visible behind the dialog
    "create_confirm": {"0_create", *MAP_SHOTS},
    "confirm_header": {"0_confirm"},
    "confirm_button": {"0_confirm"},
    "lobby_room_code": {"0_lobby", "0_lobby_rqtqdg", "0_lobby_public", "1_lobby_menu",
                        "0_local_lobby", "1_local_lobby"},          # LOCAL LOBBY counts (alias)
    "lobby_gear": {"0_lobby", "0_lobby_rqtqdg", "0_lobby_public", "0_edit", "0_gamesettings",
                   "0_local_lobby", "1_local_lobby"},
    "gs_title": {"0_edit", "0_gamesettings"},
    "lobby_edit": {"0_lobby", "0_lobby_rqtqdg", "0_lobby_public", "0_local_lobby"},  # host only (joiners get VIEW)
    "menu_leave_game": {"1_lobby_menu"},
    # LOCAL lobbies (PLAY > LOCAL)
    "play_local": {"0_play"},
    "local_header": {"0_local", "1_local_list"},
    "local_create_classic": {"0_local", "1_local_list"},
    "local_lobby_title": {"0_local_lobby", "1_local_lobby"},
    # in-match screens: checked in test_practice.py against recorded match frames
    "lobby_start": {"0_lobby_public"},   # host with 4+ players (others show WAITING FOR PLAYERS)
    "lobby_full_15": set(),   # checked in test_start.py (full vs 11/15)
    "end_continue": set(),
    "end_game_complete": set(),
    "fix_o2_keypad": set(),     # sabotage repair screens: checked in test_sabotage.py
    "fix_comms_panel": set(),  # Game Complete (XP/beans) screen; not in the lobby fixtures    # Victory/Defeat screen; not in the lobby fixtures
    "lobby_starting": set(),  # countdown button, only shows for a moment
    "meeting_proceed": set(), # host's PROCEED on Voting Results (v19a); checked in test_sabotage.py
    "end_play_again": set(),  # LOCAL end screen; checked in test_sabotage.py
    "freeplay_skeld": set(),  # PLAY > PRACTICE map picker; used by tools/walk_bench.py
    "fix_reactor_hand": set(),  # "HOLD TO STOP MELTDOWN"; checked in test_sabotage.py
    "map_close": set(),       # map overlay X; checked in test_walk.py
    "skeld_walkable": set(),  # floor mask, not a button
    "skeld_rooms": set(),     # room mask, not a button
    "hud_notes": set(),       # in-match task-list button; checked in test_practice.py
    "vote_confirm": set(),    # voting tick; checked in test_practice.py
    "emergency_table": set(), # cafeteria emergency button (in-match)
    "hud_joystick": {"0_lobby", "0_lobby_public", "0_lobby_rqtqdg", "1_lobby_menu", "0_local_lobby", "1_local_lobby"},  # also in play; hud_notes rules the lobby out
    "role_crewmate": set(),
    "meeting_title": set(),
    "meeting_skip": set(),
    "hud_use": set(),
    "hud_report_lit": set(),  # lit REPORT (a body in sight); checked in test_crew.py with its own threshold
    # task mini-games (in-match); checked on tests/fixtures/tasks in test_tasks.py
    **{t: set() for t in ("task_download", "task_upload", "task_data_frame", "task_divert",
                          "task_align", "task_accept_power", "task_swipe", "task_wiring",
                          "task_manifolds", "task_shields", "task_steering", "task_lever",
                          "task_scan", "task_fuel", "task_chart", "task_vent", "task_calibrate",
                          "task_o2filter", "task_asteroids", "task_inspect", "task_reactor")},
    "enter_header": {"1_enter_code", "1_code_typed", "3_enter_full"},
    "enter_join_disabled": {"1_enter_code", "3_enter_full"},      # no code yet / lobby full
    "enter_join": {"1_code_typed"},
    "enter_code_valid": {"1_code_typed", "3_enter_full"},
    "popup_okay": {"0_popup_inactive"},
    # Create Game previews: each map label only on its own screenshot
    **{f"map_{m}": {f"0_map_{m}"} | ({"0_create", "0_confirm"} if m == "skeld" else set())
       for m in MAPS},
}


def test_every_template_is_covered():
    on_disk = {p.stem for p in template_dir().glob("*.png")}
    assert on_disk == set(EXPECTED), f"untested templates: {on_disk - set(EXPECTED)}"


# see-through HUD pieces: the floor behind them lowers the score on matching screens
MIN_SCORE = {"hud_joystick": 0.9}


def test_templates_match_only_their_screens():
    """Every template against every fixture screenshot, as one test: lists all mismatches."""
    from concurrent.futures import ThreadPoolExecutor
    pairs = [(t, s) for t in sorted(EXPECTED) for s in sorted(SCREENS)]
    with ThreadPoolExecutor(16) as pool:          # OpenCV releases the GIL: ~16x faster
        hits = list(pool.map(lambda ts: find(SCREENS[ts[1]], ts[0]), pairs))
    bad = []
    for (template, screen), hit in zip(pairs, hits):
        if screen in EXPECTED[template]:
            if hit is None or hit.score <= MIN_SCORE.get(template, 0.95):
                bad.append(f"{template} missing on {screen}")
        elif hit is not None:
            bad.append(f"{template} false positive on {screen} (score {hit.score:.2f})")
    assert not bad, chr(10).join(bad)


@pytest.mark.parametrize("screen,box,expected", [
    ("0_menu", (205, 652, 180, 24), "v19a (build num: 7492)"),
    ("0_menu", (1100, 20, 230, 40), "6 NEW REQUESTS!"),
    ("0_lobby", (1462, 155, 190, 40), "FBSHDG"),                    # room code
    ("0_confirm", (708, 305, 170, 32), "Europe"),
    ("0_confirm", (708, 358, 170, 32), "Free Chat"),
    ("0_confirm", (1022, 358, 110, 32), "None"),
    ("0_confirm", (985, 220, 125, 34), "CLASSIC"),
])
def test_ocr(screen, box, expected):
    upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if expected.isalpha() and expected.isupper() else None
    assert read_text(SCREENS[screen], box, whitelist=upper) == expected


@pytest.mark.parametrize("screen,code", [("0_lobby", "FBSHDG"), ("0_lobby_rqtqdg", "RQTQDG")])
def test_room_code_o_vs_q(screen, code):
    from core.lobby import LOBBY_CODE_BOX, UPPER, fix_o_q
    raw = read_text(SCREENS[screen], LOBBY_CODE_BOX, whitelist=UPPER)
    assert fix_o_q(SCREENS[screen], raw) == code


@pytest.mark.parametrize("screen,state", [("0_lobby", "PRIVATE"), ("0_lobby_public", "PUBLIC")])
def test_privacy_button(screen, state):
    from core.lobby import PRIVACY_BOX
    assert read_text(SCREENS[screen], PRIVACY_BOX).upper() == state


def test_o_q_variants():
    from core.lobby import o_q_variants
    assert set(o_q_variants("ROTODG")) == {"RQTODG", "ROTQDG", "RQTQDG"}


def test_lobby_code_pattern():
    assert LOBBY_CODE.match("QWERTY")
    assert not LOBBY_CODE.match("QWERT1")


def test_map_objects_are_searched_on_the_whole_screen():
    """The emergency button moves with the camera: a learned HUD region would miss it
    (it did: the stand-in Impostor never found the button)."""
    import cv2
    from pathlib import Path
    img = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "impostor_spawn.png"))
    hit = find(img, "emergency_table", 0.6)
    assert hit is not None and abs(hit.x - 808) < 10 and abs(hit.y - 116) < 10
