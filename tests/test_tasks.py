"""Task finding and solving pieces, on real Freeplay screenshots (tests/fixtures/tasks)."""
from pathlib import Path

import cv2
import pytest

from core import tasks, vision

FIX = Path(__file__).parent / "fixtures" / "tasks"


def shot(name):
    return cv2.imread(str(FIX / f"{name}.png"))


# which task screen each screenshot shows: its template must match there and nowhere else
OPEN = {"download_open": "task_download", "upload_open": "task_upload", "divert_open": "task_divert",
        "align_open": "task_align", "accept_open": "task_accept_power", "swipe_open": "task_swipe",
        "wiring_open": "task_wiring", "manifolds_open": "task_manifolds", "shields_open": "task_shields",
        "steering_open": "task_steering", "garbage_open": "task_lever", "chute_open": "task_lever",
        "scan_open": "task_scan", "fuel_open": "task_fuel", "chart_open": "task_chart",
        "vent_open": "task_vent", "clean_vent_list": "task_vent", "calibrate_open": "task_calibrate",
        "o2filter_open": "task_o2filter", "asteroids_open": "task_asteroids",
        "asteroids_open_2": "task_asteroids", "inspect_open": "task_inspect",
        "reactor_open": "task_reactor", "reactor_flash": "task_reactor"}


@pytest.mark.parametrize("screen", sorted(p.stem for p in FIX.glob("*.png")))
def test_task_screens(screen):
    img = shot(screen)
    for template in {t for t, _ in tasks.SOLVERS.values()}:
        hit = vision.find(img, template)
        if OPEN.get(screen) == template:
            assert hit is not None and hit.score > 0.95, template
        else:
            assert hit is None, f"{template} on {screen}"


def test_railings_are_not_outlines():
    """Upper Engine: the orange railing is a hollow frame too, but only the console counts."""
    for screen, console in (("railing_1", (601, 359)), ("railing_2", (525, 360))):
        found = [c for c, _ in tasks.outlines(shot(screen))]
        assert len(found) == 1 and abs(found[0][0] - console[0]) + abs(found[0][1] - console[1]) < 20, found


def test_align_handle():
    x, y = tasks.align_handle(shot("align_open"))
    assert abs(x - 1058) < 15 and abs(y - 506) < 15


def test_read_tasks():
    lines = tasks.read_tasks(shot("list_after"))
    todo = [(t["room"], t["task"], t["state"]) for t in lines if t["state"] != "done"]
    assert todo == [("Admin", "Swipe Card", "todo"),
                    ("Lower Engine", "Align Engine Output", "doing"),
                    ("Security", "Accept Diverted Power", "doing")]
    assert ("Upper Engine", "Accept Diverted Power", "done") in [(t["room"], t["task"], t["state"]) for t in lines]


def test_solver_names():
    assert tasks.solver_for("Divert Power to Security")[0] == "task_divert"
    assert tasks.solver_for("Accept Diverted Power")[0] == "task_accept_power"
    assert tasks.supported("Fix Wiring")
    assert tasks.supported("Clear Asteroids") and not tasks.supported("Buy Beverage")


def test_read_tasks_on_a_bright_background():
    """Lower Engine's white engine shows through the list: lines must still be read."""
    lines = {(t["room"], t["task"]): t["state"] for t in tasks.read_tasks(shot("list_bright_behind"))}
    assert lines.get(("Security", "Accept Diverted Power")) == "doing"
    assert lines.get(("Admin", "Swipe Card")) == "done"


def test_read_tasks_in_a_match():
    """In a match the letters render thicker (hollow with the narrow mask): still read."""
    lines = [(t["room"], t["task"]) for t in tasks.read_tasks(shot("list_match_engine"))]
    assert ("Navigation", "Download Data") in lines


def test_use_lit():
    assert tasks.use_lit(shot("use_lit"))
    assert not tasks.use_lit(shot("use_dim"))      # the template still matches the dim button


def test_stand_point():
    """Electrical's wiring marker sits where the game won't let you stand: walk to the corner."""
    assert tasks.stand_point((722, 392)) == (768, 400)
    assert tasks.stand_point((699, 385)) == (768, 400)        # seen with Divert Power also listed
    from core import walk
    assert tasks.stand_point((1065, 417)) == (1082, 424)       # Admin's card reader: east of the table
    assert tasks.stand_point((1157, 540)) == walk.on_floor((1157, 540))


def test_clean_vent_is_not_mistaken_for_wiring():
    """"Electrical: Clean Vent" (no solver) was once snapped to "Electrical: Fix Wiring"."""
    lines = [(t["room"], t["task"]) for t in tasks.read_tasks(shot("clean_vent_list"))]
    assert ("Electrical", "Clean Vent") in lines and ("Electrical", "Fix Wiring") not in lines
    assert tasks.supported("Clean Vent")             # has its own solver now


def test_manifold_order():
    """Buttons 1..10 on the captured panel: 1 3 6 7 4 / 9 2 10 5 8."""
    xs, ys = (666, 762, 858, 954, 1050), (290, 388)
    layout = [1, 3, 6, 7, 4, 9, 2, 10, 5, 8]
    cells = [(x, y) for y in ys for x in xs]
    want = [cells[layout.index(n)] for n in range(1, 11)]
    assert tasks.manifold_order(shot("manifolds_open")) == want


def test_red_hexes():
    assert tasks.red_hexes(shot("shields_open")) == [(985, 258), (858, 338), (998, 420)]


def test_steering_target():
    x, y = tasks.steering_target(shot("steering_open"))
    assert abs(x - 951) < 6 and abs(y - 197) < 6


def test_new_solvers_are_listed():
    for t in ("Unlock Manifolds", "Prime Shields", "Stabilize Steering", "Empty Garbage", "Empty Chute",
              "Submit Scan", "Fuel Engines"):
        assert tasks.supported(t)


def test_harder_task_readers():
    assert tasks.chart_points(shot("chart_open")) == [(610, 297), (735, 409), (858, 270), (982, 460), (1105, 277)]
    assert len(tasks.leaves(shot("o2filter_open"))) >= 4
    angles = [tasks.ring_angle(shot("calibrate_open"), c) for c in tasks.CAL_RINGS]
    assert all(a is not None for a in angles)
    assert abs(angles[0] - (-1.8)) < 0.3                    # ring 1's notch near the top
    assert tasks.reactor_lit(shot("reactor_flash")) == 6     # bottom-left square flashing
    assert tasks.reactor_lit(shot("reactor_open")) is None
    assert tasks._start_lit(shot("inspect_open")) and tasks.odd_tube(shot("inspect_open")) is None
