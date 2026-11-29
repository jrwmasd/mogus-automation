"""Walking on The Skeld: reading the map capture and planning routes (offline)."""
import math
import time
from pathlib import Path

import cv2

from core import walk

MAP = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "map_open_jrw.png"))
PLAY = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "play_crewmate.jpg"))


def test_map_open_detection():
    assert walk.map_is_open(MAP)
    assert not walk.map_is_open(PLAY)


def test_own_position_is_the_icon_in_cafeteria():
    x, y = walk.own_position(MAP)
    assert math.dist((x, y), (884, 134)) < 6
    assert walk.room_at(x, y) == "Cafeteria"


def test_task_markers():
    marks = sorted(walk.task_markers(MAP))
    assert len(marks) == 2
    assert math.dist(marks[0], (648, 303)) < 8 and math.dist(marks[1], (721, 382)) < 8


def test_every_room_reachable_from_cafeteria_on_floor():
    floor = walk.walkable()
    t = time.monotonic()
    for name, goal in walk.ROOMS.items():
        route = walk.plan_route(walk.ROOMS["Cafeteria"], goal)
        assert route, name
        assert math.dist(route[-1], goal) < 2 * walk.GRID, name
        assert all(floor[y, x] for x, y in route), name
        assert all(math.dist(a, b) < 80 for a, b in zip(route, route[1:])), name
    assert time.monotonic() - t < 5                 # fast enough to re-plan every step


def test_route_goes_through_the_door_not_the_wall():
    """Cafeteria -> Security must go round via Upper Engine (no wall shortcut through MedBay)."""
    route = walk.plan_route(walk.ROOMS["Cafeteria"], walk.ROOMS["Security"])
    assert any(walk.room_at(*p) == "Upper Engine" or p[0] < 540 for p in route)


SABOTAGE = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "map_open_sabotage.png"))


def test_map_reading_under_sabotage_red_tint():
    """A sabotage tints everything red: rooms purple, corridors pink, markers orange."""
    assert walk.map_is_open(SABOTAGE)
    x, y = walk.own_position(SABOTAGE)
    assert math.dist((x, y), (902, 134)) < 10 and walk.room_at(x, y) == "Cafeteria"
    marks = sorted(walk.task_markers(SABOTAGE))
    assert len(marks) == 2
    assert walk.room_at(*marks[0]) == "Cafeteria" and walk.room_at(*marks[1]) == "Admin"


def test_walls_between_rooms_are_not_floor():
    floor = walk.walkable()
    for p in [(952, 419), (950, 440), (1111, 368), (600, 200)]:     # Storage/Admin gap, etc.
        assert not floor[p[1], p[0]], p


def test_grey_task_markers_are_not_the_icon():
    """Task markers also come as a grey disc with a yellow "!" (no ring); their bodies must not
    be taken for the icon, and an icon next to one must still be found."""
    img = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "map_grey_markers.png"))
    assert sorted(walk.task_markers(img)) == sorted([(1065, 417), (1068, 272)])
    x, y = walk.own_position(img)
    assert math.dist((x, y), (763, 150)) < 8


class _FakeDev:
    index, serial, adb_exe = 9, "fake", "adb"


def _stick(monkeypatch):
    s = walk.Stick(_FakeDev())
    sent = []
    monkeypatch.setattr(s, "_send", lambda cmd: sent.append((time.monotonic(), cmd)))
    return s, sent


def _angle(cmd):
    x, y = map(int, cmd.split()[-2:])
    return math.degrees(math.atan2(y - walk.JOYSTICK[1], x - walk.JOYSTICK[0]))


def test_stick_holds_one_touch_and_turns_smoothly(monkeypatch):
    s, sent = _stick(monkeypatch)
    s.steer(1, 0)                          # right
    time.sleep(0.4)
    s.steer(math.cos(math.radians(40)), -math.sin(math.radians(40)))   # gentle bend: gradual
    time.sleep(0.6)
    s.release()
    cmds = [c for _, c in sent]
    assert cmds[0].endswith(f"DOWN {walk.JOYSTICK[0]} {walk.JOYSTICK[1]}")
    assert sum("DOWN" in c for c in cmds) == 1 and cmds[-1].split()[2] == "UP"   # one press
    angles = [_angle(c) for c in cmds if " MOVE " in c]
    assert abs(angles[0]) < 2 and abs(angles[-1] + 40) < 2
    turning = [a for a in angles if -37 < a < -3]
    assert len(turning) >= 1                                      # passed through, no snap
    assert all(abs(b - a) < 32 for a, b in zip(angles, angles[1:]))   # (one missed tick on a busy CPU is ok)


def test_sharp_turn_is_quick(monkeypatch):
    s, sent = _stick(monkeypatch)
    s.steer(1, 0)
    time.sleep(0.3)
    t = time.monotonic()
    s.steer(-1, 0.01)                      # reverse: no slow half-circle into a wall
    time.sleep(0.4)
    s.release()
    late = [(ts, _angle(c)) for ts, c in sent if ' MOVE ' in c and ts > t]
    assert any(abs(a) > 170 for ts, a in late if ts - t < 0.45)    # ~0.2 s; slack for a busy CPU


def test_paused_stick_is_never_pressed(monkeypatch):
    s, sent = _stick(monkeypatch)
    walk.release_all(pause=True)
    try:
        s.steer(1, 0)
        time.sleep(0.1)
        assert not s.held and sent == []
    finally:
        walk.resume()


def test_stuck_walk_backs_off_then_gives_up(monkeypatch):
    here = walk.ROOMS["Cafeteria"]
    pushes = []

    class Dev:
        serial = "fake-stuck"

        def screenshot(self):
            return None

    class FakeStick:
        held = True

        def steer(self, dx, dy, fast=False, power=1.0):
            pass

        def release(self):
            pass

    monkeypatch.setitem(walk.ICON_COLOURS, "fake-stuck", (1, 2, 3))
    monkeypatch.setattr(walk, "map_is_open", lambda img: True)
    monkeypatch.setattr(walk, "own_position", lambda img, colour=None, last=None: here)
    monkeypatch.setattr(walk, "icon_colour", lambda img, pos: None)
    monkeypatch.setattr(walk, "task_markers", lambda img: [])
    monkeypatch.setattr(walk, "close_map", lambda dev: None)
    monkeypatch.setattr(walk, "_save_debug", lambda *a: None)
    monkeypatch.setattr(walk, "push_joystick", lambda dev, dx, dy, s: pushes.append((dx, dy)))
    monkeypatch.setattr(walk, "UNSTICK_AFTER", 0.1)
    monkeypatch.setattr(walk.time, "sleep", lambda s: None)
    res = walk._walk(Dev(), FakeStick(), "Admin", lambda: True, 0.45, 22, 10)
    assert not res.reached and res.reason.startswith("stuck at")
    assert len(pushes) == 2 * walk.UNSTICK_TRIES          # back off + sideways, each try


def test_icon_found_with_the_anchor_colour_after_a_bad_relearn():
    img = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "reactor_map_pink.png"))
    polluted, anchor = (122, 120, 214), (179, 79, 199)    # red-tinted look-alike vs prtcreo's pink
    assert walk.own_position(img, polluted) is None
    pos, colour = walk.find_me(img, polluted, anchor, None)
    assert pos == (1209, 335) and colour == anchor


def test_off_floor_targets_snap_to_the_nearest_floor():
    m = walk.walkable()
    for spot in [(395, 255), (395, 400)]:                # the old Reactor estimates: off the floor
        x, y = walk.on_floor(spot)
        assert m[y, x] and math.dist((x, y), spot) < 15
    assert walk.on_floor((1058, 589)) == (1058, 589)     # Comms desk: already on the floor


def test_straight_line_aim_across_rooms_not_through_walls():
    caf = walk.ROOMS["Cafeteria"]
    assert walk.in_sight((1000, 165), (1100, 165))             # along the corridor to Weapons
    assert not walk.in_sight(caf, walk.ROOMS["Admin"])         # through the wall below
    assert not walk.in_sight((840, 170), (958, 170))           # through the Emergency table
    route = walk.plan_route(walk.ROOMS["Weapons"], walk.ROOMS["MedBay"], step_px=walk.GRID)
    far = walk.furthest_in_sight(walk.ROOMS["Weapons"], route)
    assert far is not None and math.dist(far, walk.ROOMS["Weapons"]) > 4 * walk.LOOKAHEAD


def test_eased_stick_pushes_less_far(monkeypatch):
    s, sent = _stick(monkeypatch)
    s.steer(1, 0, power=walk.APPROACH_POWER)
    time.sleep(0.35)
    s.release()
    reach = [int(c.split()[-2]) - walk.JOYSTICK[0] for _, c in sent if " MOVE " in c]
    assert reach and max(reach) <= walk.JOY_RADIUS * walk.APPROACH_POWER + 2


def test_map_counts_as_open_over_reactors_bright_core():
    img = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "map_over_reactor.png"))
    assert walk.map_is_open(img)


def test_known_icon_on_a_fixed_map_detail_is_still_found():
    img = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "icon_on_fixed_spot.png"))
    assert walk.own_position(img) is None                          # blind: fixed spots are skipped
    pos = walk.own_position(img, (57, 210, 75), (745, 440))        # jrw's green, was right here
    assert pos is not None and math.dist(pos, (748, 435)) < 8
    assert walk.own_position(img, (57, 210, 75), (1000, 200)) is None   # never a jump onto it


def test_reactor_doorway_entered_straight_not_cut_diagonally():
    pos, goal, aims = (470, 280), walk.ROOMS["Reactor"], []
    for _ in range(6):                                          # follow the aims to Reactor
        route = walk.plan_route(pos, goal, step_px=walk.GRID, blocked=walk.STATIC_BLOCKS)
        pos = walk.furthest_in_sight(pos, route)
        aims.append(pos)
        if math.dist(pos, goal) < 5:
            break
    assert (484, 335) in aims                                   # down the corridor to the junction
    assert all(y >= 325 for x, y in aims if x < 470)            # only then west, level with the door


def test_icon_found_when_it_reads_darker_over_a_room_edge():
    img = cv2.imread(str(Path(__file__).parent / "fixtures" / "match" / "icon_dark_edge.png"))
    assert walk.own_position(img, (179, 79, 199)) == (728, 514)        # prtcreo's pink, reads (142,60,142)
    assert not walk.same_colour((74, 74, 61), (179, 79, 199))          # a grey map detail
    assert not walk.same_colour((122, 120, 214), (179, 79, 199))       # the red alarm tint


def test_blocks_that_cut_the_start_off_give_no_route():
    """MedBay with its only door blocked: no route (the walk then drops the blocks), never one
    that starts across the wall in Electrical (a bot pushed into the wall for 30 s, 2026-11-28)."""
    assert walk.plan_route((682, 263), (675, 476), blocked=[(670, 195), (690, 195)]) == []
    plain = walk.plan_route((682, 263), (675, 476))
    assert plain and plain[1][1] < 263                  # out through the door, north first
