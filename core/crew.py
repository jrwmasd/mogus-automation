"""Practice mode crewmate AI: your own accounts only.

One match, your accounts in a lobby that holds nobody else (checked by lobby_gate before the
match and meeting_gate at every meeting). The account the reveal makes Impostor is yours to
play; every account whose reveal said CREWMATE is driven here:
  * normal play: walk to a room with a task marker (or a random room), wait there a few
    seconds as if doing the task, pick the next one
  * meetings: wait for your vote; once the Impostor account has confirmed it (the tick it
    showed is gone and its SKIP VOTE button with it), every living crewmate votes the same
    player, or skips. If you never vote, they don't either.
Stops on its own when the match ends, and drops an account the moment it shows Impostor signs.
"""
from __future__ import annotations

import logging
import os
import random
import threading
import time
from dataclasses import dataclass, field

from . import ai_switch, options, sabotage, tasks, vision, walk
from .device import Device
from .practice import (cast_vote, impostor_signs, in_normal_play, lobby_gate, meeting_gate,
                       panel_signature, pending_choice, role_from_reveal, role_in_play, vote_panels)

log = logging.getLogger(__name__)


SAB_GONE_S = 8.0           # a sabotage is over once it hasn't been seen for this long
# Test drills only (tools/practice_cycle.sh drill): keep the bots to some rooms, short task stops
DRILL_ROOMS = [r.strip() for r in os.environ.get("MOGUS_DRILL_ROOMS", "").split(",") if r.strip()]
DO_TASKS = os.environ.get("MOGUS_TASKS", "1") != "0"      # really do the tasks it can (0: just walk)
TASK_TRIES = 2                                               # failures before a task is left alone
LAST_POS_FALLBACK = (900, 300)                               # (Cafeteria-ish, if its icon isn't found)


def _dist(a, b) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


TASK_PAUSE = tuple(float(x) for x in os.environ.get("MOGUS_TASK_PAUSE", "3,8").split(","))
# Reporting bodies: REPORT lights up when a body is in sight (~300 screen px). It's hidden while
# the map is open, and bots walk with the map open: so they glance (close the map, look, open it
# again: ~1 s) every BODY_GLANCE_S of walking, and look at every stop with the map closed.
REPORT_BUTTON = (1513, 600)
REPORT_LIT_MIN = 0.92        # template score: lit >= 0.96, dim <= 0.86 (measured 2026-11-27)
BODY_GLANCE_S = float(os.environ.get("MOGUS_BODY_GLANCE", "8"))
REPORT_QUIET_S = 12.0        # after one bot reports, the others don't (the meeting is starting)


def report_lit(img) -> bool:
    """REPORT is lit: a body is in sight."""
    import cv2
    t = vision.load_template("hud_report_lit")
    return float(cv2.matchTemplate(img[500:678, 1400:1640], t, cv2.TM_CCOEFF_NORMED).max()) >= REPORT_LIT_MIN


PROCEED_AFTER_S = 5.0      # Voting Results: give you this long to read it before the AI proceeds


def in_meeting(img) -> bool:
    return vision.find(img, "meeting_title", 0.8) is not None


def match_over(img) -> bool:
    return vision.find_any(img, ["lobby_room_code", "menu_logo", "end_continue", "end_play_again",
                                 "local_header"]) is not None   # local_header: left a LOCAL game


@dataclass
class Practice:
    devs: list[Device]
    roles: dict[int, str] = field(default_factory=dict)
    human_index: int | None = None                 # fixed once roles are read
    stop: threading.Event = field(default_factory=threading.Event)
    events: list[str] = field(default_factory=list)
    sabotage: str | None = None                    # the sabotage on right now (core/sabotage.py)
    jobs: dict[int, int] = field(default_factory=dict)   # bot index -> which console of it
    positions: dict[int, tuple[int, int]] = field(default_factory=dict)  # last map position
    dead: set[int] = field(default_factory=set)    # ghosts can't fix sabotages
    lock: threading.Lock = field(default_factory=threading.Lock)
    missing_since: float | None = None             # when the active sabotage was last not seen
    told_collapsed: bool = False                   # said once that your task list is folded
    last_glance: dict[int, float] = field(default_factory=dict)   # bot -> when it last looked for bodies
    claims: dict[int, tuple[int, int]] = field(default_factory=dict)  # bot -> task console it's heading for
    reported_at: float = 0.0                       # when a bot last pressed REPORT
    unverified: bool = False                       # started mid-match (`practice --now`): nobody
                                                   # has counted the players yet; the first
                                                   # meeting must show only our accounts

    def note(self, msg: str) -> None:
        log.info(msg)
        self.events.append(f"{time.strftime('%H:%M:%S')} {msg}")

    @property
    def human(self) -> Device | None:
        if self.human_index is None:
            imps = [d for d in self.devs if self.roles.get(d.index) == "impostor"]
            if len(imps) != 1:
                return None
            self.human_index = imps[0].index
        return next(d for d in self.devs if d.index == self.human_index)

    @property
    def bots(self) -> list[Device]:
        return [d for d in self.devs if self.roles.get(d.index) == "crewmate"]

    # --- roles ------------------------------------------------------------------------------
    def read_roles(self, timeout: float = 40) -> None:
        """CREWMATE on the reveal = crewmate. Other roles (Judge, Engineer, Shapeshifter...) have
        their own reveal, so after it the team is read from play: the same answer from
        role_in_play on two frames in a row. Anything unclear stays Impostor (never driven)."""
        end = time.monotonic() + timeout
        seen: dict[int, str | None] = {}
        while time.monotonic() < end and len(self.roles) < len(self.devs):
            for d in self.devs:
                if d.index in self.roles:
                    continue
                img = d.screenshot()
                if role_from_reveal(img):
                    self.roles[d.index] = "crewmate"
                    continue
                r = role_in_play(img)
                if r is not None and seen.get(d.index) == r:
                    self.roles[d.index] = r
                seen[d.index] = r
            time.sleep(0.2)
        for d in self.devs:
            self.roles.setdefault(d.index, "impostor")      # unsure = never drive it
        self.note("roles: " + ", ".join(f"{d.name}={self.roles[d.index]}" for d in self.devs))
        for d in self.devs:                                 # keep the overlay switches in step
            if self.roles[d.index] == "impostor" and ai_switch.impostor_off(d.index):
                self.note(f"{d.name}: Impostor this match; its AI switch is now OFF")
            elif self.roles[d.index] == "crewmate" and ai_switch.crewmate_again(d.index):
                self.note(f"{d.name}: crewmate again; its AI switch is back ON")

    # --- walking ----------------------------------------------------------------------------
    def wander(self, d: Device) -> None:
        recent: list[str] = []
        failed: dict[tuple[str, str], int] = {}  # (room, task) -> failed tries this match
        after_meeting = self.unverified         # check for "You're dead" once a meeting ends (or
                                                # at once when taking over a running match)
        checked = False                         # in-play Impostor signs: checked once, early
        lost = 0                                # walks in a row that couldn't find my icon
        while not self.stop.is_set() and self.roles.get(d.index) == "crewmate":
            if not ai_switch.enabled(d.index):       # you've taken this account over
                time.sleep(0.3)
                continue
            if walk.PAUSED.is_set():                 # a meeting is on: wait it out
                after_meeting = True
                time.sleep(0.5)
                continue
            if d.index in self.jobs:                 # a sabotage to fix comes first
                self.fix(d)
                continue
            img = d.screenshot()
            if match_over(img):
                return
            if not (in_normal_play(img) or walk.map_is_open(img)):
                time.sleep(0.5)
                continue
            if not walk.map_is_open(img) and self.report_if_body(d, img):
                continue                                 # a meeting is starting
            if sabotage.tasks_collapsed(img):            # sabotage lines are only on the open list
                d.tap(*sabotage.TASKS_TAB)
                self.note(f"{d.name}: its task list was folded away; opened it again")
                time.sleep(0.5)
                continue
            # Only once, at the first normal-play frame: later a dead crewmate's red "You're dead"
            # text or a meeting's red frame would look like Impostor signs.
            if after_meeting:                        # voted out? then it's a ghost: no map icon
                after_meeting = False
                if sabotage.is_dead(None, sabotage.warm_text(img)):
                    self.dead.add(d.index)
                    self.note(f"{d.name}: was voted out (its screen says it's dead); stops walking")
                    return
            first, checked = not checked, True
            if first and impostor_signs(img) and all(
                    time.sleep(0.5) is None and impostor_signs(d.screenshot()) for _ in range(2)):
                self.roles[d.index] = "impostor"
                ai_switch.impostor_off(d.index)
                self.note(f"{d.name}: shows Impostor signs; no longer driven (AI switch OFF)")
                walk.close_map(d)
                return
            if DO_TASKS and not DRILL_ROOMS and self.real_task(d, img, failed):
                continue
            m = walk.open_map(d)
            if m is None:
                time.sleep(0.5)
                continue
            rooms = DRILL_ROOMS or list(walk.ROOMS)
            targets = [walk.room_at(*p) for p in walk.task_markers(m)]
            targets = [t for t in targets if t and t in rooms and t not in recent[-2:]]
            here = walk.room_at(*(walk.own_position(m) or (0, 0)))
            goal = random.choice(targets or [r for r in rooms if r != here and r not in recent[-2:]])
            t0 = time.monotonic()
            # the walk itself stops (and a sabotage job interrupts it) when the map won't stay open (meeting, match over)
            res = walk.walk_to(d, goal, keep_going=lambda: not self.stop.is_set()
                               and not walk.PAUSED.is_set() and ai_switch.enabled(d.index)
                               and d.index not in self.jobs and not self.glance(d))
            if res.position:
                self.positions[d.index] = res.position
            trail = "" if res.reached or not res.trail else                 f" (trail: {' '.join(f'{x},{y}' for x, y in res.trail[-6:])})"
            took = time.monotonic() - t0
            path = sum(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
                       for a, b in zip(res.trail or [], (res.trail or [])[1:]))
            self.note(f"{d.name}: walk to {goal}: {'arrived' if res.reached else res.reason} "
                      f"in {took:.1f}s, {path:.0f} map px ({path / max(took, 0.1):.0f} px/s){trail}")
            lost = lost + 1 if res.reason.startswith("own icon not found") else 0
            if lost >= 3:
                lost = 0
                if self.icon_lost(d):
                    return
            if res.reason == "stopped by the caller" and not ai_switch.enabled(d.index):
                walk.close_map(d)                    # hand it over with the map closed
                self.note(f"{d.name}: AI switched off; you have it")
                continue
            walk.close_map(d)
            if res.reason == "stopped by the caller":
                continue                             # meeting, sabotage or match end
            recent.append(goal)
            if res.reached:
                self.pause(d, random.uniform(*TASK_PAUSE))    # "doing the task"

    def real_task(self, d: Device, img, failed: dict) -> bool:
        """Do one task from its list that has a solver (core/tasks.py). False when there's none
        to do (then it wanders and stands at markers as before)."""
        if walk.map_is_open(img):                        # the map hides the task list
            walk.close_map(d)
            time.sleep(0.3)
            img = d.screenshot()
        now = time.monotonic()
        todo = [t for t in tasks.read_tasks(img) if t["state"] != "done" and tasks.supported(t["task"])
                and failed.get((t["room"], t["task"]), 0) < TASK_TRIES and t["room"] in walk.ROOMS
                and now >= tasks.WAIT_UNTIL.get((d.serial, t["task"]), 0.0)]   # Inspect Sample's 60 s
        if not todo:
            return False
        m = walk.open_map(d)
        if m is None:
            return False
        me = walk.LAST_POS.get(d.serial) or walk.own_position(m) or LAST_POS_FALLBACK
        marks = [(p, walk.room_at(*p)) for p in walk.task_markers(m)]
        spots = {}
        for room in {t["room"] for t in todo}:
            # a console on a room's edge can sit just outside its room mask (Security's Accept
            # Diverted Power, at (607,270), is nearer MedBay's centre): unplaced markers near it
            near = ([p for p, r in marks if r == room]
                    or [p for p, r in marks if r is None and _dist(walk.ROOMS[room], p) < 110])
            if near:
                spots[room] = min(near, key=lambda p: _dist(p, me))
        todo = [t for t in todo if t["room"] in spots]   # a marker there: also rules out an OCR
        if not todo:                                     # slip ("Upper" read as "Lower" Engine)
            return False                                 # (map left open: wander uses it next)
        taken = {sp for i, sp in self.claims.items() if i != d.index}
        # the nearest first, but not a console another bot is already heading for (two at one
        # panel get in each other's way: 2026-11-28, Admin's wiring)
        t = min(todo, key=lambda t: (any(_dist(spots[t["room"]], sp) < 12 for sp in taken), _dist(walk.ROOMS[t["room"]], me)))
        self.claims[d.index] = spots[t["room"]]
        key, t0 = (t["room"], t["task"]), time.monotonic()
        tasks.LAST_FAIL.pop(d.serial, None)
        try:
            done = tasks.do_task(d, t["room"], keep_going=lambda: not self.stop.is_set()
                                 and not walk.PAUSED.is_set() and ai_switch.enabled(d.index)
                                 and d.index not in self.jobs and not self.glance(d),
                                 spot=spots.get(t["room"]))
        finally:
            self.claims.pop(d.index, None)               # free the console even if it went wrong
        walk.close_map(d)
        if done:
            # the task actually solved: a room can have two (Electrical: Fix Wiring and Calibrate)
            self.note(f"{d.name}: did {t['room']}: {done if isinstance(done, str) else t['task']} "
                      f"in {time.monotonic() - t0:.1f}s")
        elif not (self.stop.is_set() or walk.PAUSED.is_set() or d.index in self.jobs
                  or not ai_switch.enabled(d.index)
                  # the map closed under it: a meeting starting, not the task's fault
                  or tasks.LAST_FAIL.get(d.serial, "").startswith("map would not open")):
            if tasks.LAST_FAIL.get(d.serial, "").startswith("own icon not found"):
                self.step_aside(d)                   # not the task's fault either: try it again
                failed[key] = failed.get(key, 0) + 1 / 3     # (but not forever)
                self.note(f"{d.name}: lost its icon on the way to {t['room']}: {t['task']}; "
                          "stepped aside, will try again")
                return True
            failed[key] = failed.get(key, 0) + 1
            self.note(f"{d.name}: couldn't do {t['room']}: {t['task']} "
                      f"(try {failed[key]}/{TASK_TRIES}) after {time.monotonic() - t0:.1f}s")
        return True

    # --- bodies -----------------------------------------------------------------------------
    def report_if_body(self, d: Device, img) -> bool:
        """With the map closed: REPORT lit means a body in sight; press it (ghosts can't, and an
        account you've taken over is yours to decide). True if it reported."""
        if not options.get("report_bodies"):
            return False
        if d.index in self.dead or not ai_switch.enabled(d.index) or self.roles.get(d.index) != "crewmate":
            return False
        if walk.PAUSED.is_set() or not report_lit(img):
            return False
        with self.lock:
            if time.monotonic() - self.reported_at < REPORT_QUIET_S:
                return False                       # another bot just reported it
            self.reported_at = time.monotonic()
        walk.release(d)                             # not holding the joystick while reporting
        d.tap(*REPORT_BUTTON)
        self.note(f"{d.name}: found a body and reported it")
        return True

    def glance(self, d: Device) -> bool:
        """During a walk (map open), every BODY_GLANCE_S: close the map, look for a lit REPORT,
        open the map again. True if it reported (the walk should stop). Without the map open
        (the walk has ended) it just looks."""
        now = time.monotonic()
        if now - self.last_glance.get(d.index, 0.0) < BODY_GLANCE_S or not options.get("report_bodies"):
            return False                           # (switched off: no glances, no time lost)
        self.last_glance[d.index] = now
        img = d.screenshot()
        was_open = walk.map_is_open(img)
        if was_open:
            walk.close_map(d)
            img = d.screenshot()
        if self.report_if_body(d, img):
            return True
        if was_open:
            walk.open_map(d)
        return False

    def pause(self, d: Device, seconds: float) -> None:
        """Stand still for a while, but leave at once for a sabotage job or a meeting."""
        end = time.monotonic() + seconds
        next_look = 0.0
        while time.monotonic() < end and not self.stop.is_set() and d.index not in self.jobs                 and not walk.PAUSED.is_set():
            if time.monotonic() >= next_look:            # someone may be killed in sight meanwhile
                next_look = time.monotonic() + 1.0
                if self.report_if_body(d, d.screenshot()):
                    return
            time.sleep(0.2)

    @staticmethod
    def step_aside(d: Device) -> None:
        """Most often a task marker's "!" covers its icon (it stopped on one). Forget the icon
        and step away: the next walk finds it again by which icon moves with the joystick."""
        walk.close_map(d)
        for store in (walk.ICON_COLOURS, walk.ICON_ANCHORS, walk.LAST_POS):
            store.pop(d.serial, None)
        dx, dy = random.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
        walk.push_joystick(d, dx, dy, 0.6)

    def icon_lost(self, d: Device) -> bool:
        """Its map icon has been missing for 3 walks. Dead only if its own screen says so
        ("You're dead"); a sabotage (comms hides the icons) or anything else: keep playing.
        Returns True if it is dead."""
        walk.close_map(d)
        time.sleep(0.5)
        lines = sabotage.warm_text(d.screenshot())
        if sabotage.is_dead(None, lines):
            self.dead.add(d.index)
            self.note(f"{d.name}: is dead (its screen says so); stops walking")
            return True
        now = sabotage.active(None, lines)
        if now is not None:
            self.note(f"{d.name}: icon hidden by the {now} sabotage; keeps going")
            if self.sabotage is None:
                self.on_sabotage(now)
        else:
            self.step_aside(d)
            self.note(f"{d.name}: can't find its icon but isn't dead; stepped aside, will find it again")
            self.stop.wait(1.0)
        return False

    # --- sabotages ---------------------------------------------------------------------------
    def check_sabotage(self, human_img) -> None:
        """Your (the Impostor's) screen shows the sabotage line too. Bots that show "You're
        dead" are marked as ghosts (they can't fix anything)."""
        if sabotage.tasks_collapsed(human_img) and not self.told_collapsed:
            self.told_collapsed = True                   # your screen: tell you, don't touch it
            self.note("your task list is folded away: sabotages are read from the bots' screens only")
        now = sabotage.active(human_img) or self.sabotage_on_bots()
        if now is None and self.sabotage in sabotage.CRITICAL and self.alarm_flashing(human_img):
            now = self.sabotage                  # its line is washed out by the flash, but it's on
        t = time.monotonic()
        if now is None and self.sabotage is not None:
            # the Reactor/O2 alarm flashes the screen red and hides the line for seconds at a time
            if self.missing_since is None:
                self.missing_since = t
            if t - self.missing_since < SAB_GONE_S:
                return
        self.missing_since = None
        self.on_sabotage(now)
        if self.sabotage is not None:
            for d in self.bots:
                if d.index not in self.dead and d.last_frame is not None                         and sabotage.is_dead(d.last_frame):
                    self.dead.add(d.index)
                    self.note(f"{d.name}: is a ghost; leaves sabotages to the others")

    def alarm_flashing(self, human_img, max_age: float = 2.0) -> bool:
        """The red Reactor/O2 flash on your screen or any bot's fresh frame (map open or not)."""
        frames = [human_img] + [d.last_frame for d in self.bots
                                if getattr(d, "last_frame", None) is not None
                                and time.monotonic() - getattr(d, "last_frame_at", 0.0) <= max_age]
        return any(sabotage.red_alarm(f) for f in frames)

    def sabotage_on_bots(self, max_age: float = 2.0) -> str | None:
        """The sabotage line as the bots see it: their latest frames, if fresh and showing the
        task list (an open map or a meeting covers it)."""
        for d in self.bots:
            img = getattr(d, "last_frame", None)
            if img is None or time.monotonic() - getattr(d, "last_frame_at", 0.0) > max_age:
                continue
            if walk.map_is_open(img) or in_meeting(img):
                continue
            now = sabotage.active(img)
            if now is not None:
                return now
        return None

    def on_sabotage(self, now: str | None) -> None:
        """Called when the sabotage seen on screen changes: hand out the consoles."""
        with self.lock:
            if now == self.sabotage:
                return
            self.sabotage = now
            self.jobs.clear()
            if now is None:
                self.note("sabotage over")
                return
            spots = sabotage.SPOTS[now]
            free = [d for d in self.bots if d.index not in self.dead and ai_switch.enabled(d.index)]
            for k, spot in enumerate(spots):             # nearest free crewmate to each console
                if not free:
                    break
                d = min(free, key=lambda b: _dist(walk.LAST_POS.get(getattr(b, "serial", None))
                                                  or self.positions.get(b.index), spot))   # live position
                free.remove(d)
                self.jobs[d.index] = k
            if now in sabotage.CRITICAL and free and len(spots) > 1:
                # a third crewmate backs up the console whose crewmate is furthest away
                far = max(range(len(spots)), key=lambda k: max(
                    (_dist(walk.LAST_POS.get(getattr(b, "serial", None)) or self.positions.get(b.index),
                           spots[k]) for b in self.bots if self.jobs.get(b.index) == k), default=0))
                d = min(free, key=lambda b: _dist(walk.LAST_POS.get(getattr(b, "serial", None))
                                                  or self.positions.get(b.index), spots[far]))
                self.jobs[d.index] = far
            who = ", ".join(f"{d.name}" for d in self.bots if d.index in self.jobs) or "nobody free"
            self.note(f"sabotage: {now}; fixing it: {who}")

    def fix(self, d: Device) -> None:
        which, k = self.sabotage, self.jobs.get(d.index)
        if which is None or k is None:
            return
        spot = sabotage.SPOTS[which][k]
        on_job = lambda: (not self.stop.is_set() and not walk.PAUSED.is_set()
                          and ai_switch.enabled(d.index) and self.sabotage == which
                          and self.jobs.get(d.index) == k)
        t0, ev = time.monotonic(), []
        res = walk.walk_to(d, spot, keep_going=on_job, arrive_px=18, events=ev)   # USE search does the rest
        if res.reached:
            bumps = ", ".join(f"{kind} at {p[0]},{p[1]}" for kind, p, _ in ev) or "no bumps"
            self.note(f"{d.name}: reached the {which} console in {time.monotonic() - t0:.1f}s ({bumps})")
        if res.position:
            self.positions[d.index] = res.position
        walk.close_map(d)
        lean = sabotage.WALL_PUSH.get(which, [None] * (k + 1))[k]
        if res.reached and lean:
            walk.push_joystick(d, *lean, 0.6)            # right up against the console's wall
            time.sleep(0.3)
        if not on_job():
            return
        if not res.reached:
            tail = " ".join(f"{x},{y}" for x, y in (res.trail or [])[-5:])
            self.note(f"{d.name}: couldn't reach the {which} console: {res.reason} (last: {tail or 'none'})")
            time.sleep(1.0)                           # try again from here (job stays)
            return
        if not sabotage.open_console(d, which):
            self.note(f"{d.name}: at the {which} console but couldn't open it")
            time.sleep(1.0)
            return
        if which == "lights":
            ok = sabotage.fix_lights(d)
        elif which == "comms":
            ok = sabotage.fix_comms(d)
        elif which == "o2":
            ok = sabotage.fix_o2(d)
        else:
            ok = sabotage.fix_reactor(d, lambda: self.sabotage == "reactor" and on_job())
            ok = ok and not self.stop.is_set()          # the match ending (a meltdown) is no repair
        self.note(f"{d.name}: {which} console: {'fixed' if ok else 'FAILED'}")
        if ok:
            with self.lock:
                if self.jobs.get(d.index) == k:
                    del self.jobs[d.index]
        else:
            d.back()                                  # close the panel, try again
            time.sleep(0.6)

    # --- meetings ---------------------------------------------------------------------------
    def follow_vote(self) -> None:
        """During one meeting: copy the Impostor account's confirmed vote onto every bot."""
        human = self.human
        if human is None:
            self.note("meeting: not exactly one Impostor among your accounts; bots don't vote")
            return
        gate = meeting_gate(human.screenshot(), len(self.devs))
        if not gate.ok and self.unverified:
            self.note(f"meeting: {gate.reason}; this match was never checked, so the AI stops")
            self.stop.set()
            return
        if not gate.ok:
            self.note(f"meeting: {gate.reason}; bots don't vote")
            return
        if self.unverified:
            self.unverified = False
            self.note("meeting: only your accounts are in this match; checked")
        # Name images of every panel now, before anything is selected: once you select a
        # player, the tick and cross are drawn over their name.
        first = human.screenshot()
        sigs = {p.slot: panel_signature(first, p) for p in vote_panels(first)}
        choice = None                                        # last thing the human had selected
        while not self.stop.is_set():
            img = human.screenshot()
            if not in_meeting(img):
                self.note("meeting ended without a vote from you; bots didn't vote")
                return
            pend = pending_choice(img)
            if pend is not None:
                choice = "skip" if isinstance(pend, str) else sigs.get(pend.slot)
            elif choice is not None and vision.find(img, "meeting_skip", 0.8) is None:
                break                                        # tick gone and voting closed: confirmed
            elif choice is not None:
                choice = None                                # tick gone, can still vote: cancelled
            time.sleep(0.25)
        what = "skip" if isinstance(choice, str) else "the same player"
        for d in self.bots:
            if not ai_switch.enabled(d.index):
                self.note(f"{d.name}: AI is off; left the vote to you")
                continue
            if vision.find(d.screenshot(), "meeting_skip", 0.8) is None:
                continue                                     # dead or already voted
            ok = cast_vote(d, choice)
            self.note(f"{d.name}: voted {what} as you did: {'done' if ok else 'FAILED'}")

    def press_proceed(self) -> None:
        """Voting Results waits for PROCEED (v19a). Pressed on the AI's accounts, never on yours."""
        for d in self.bots:
            if not ai_switch.enabled(d.index):
                continue
            m = vision.find(d.screenshot(), "meeting_proceed")
            if m:
                d.tap(*m.center)
                self.note(f"{d.name}: pressed PROCEED on Voting Results")

    # --- whole match ------------------------------------------------------------------------
    def run(self, timeout_minutes: float = 30) -> None:
        walk.ICON_COLOURS.clear()                  # colours can change between matches
        walk.ICON_ANCHORS.clear()
        walk.LAST_POS.clear()
        walk.TEMP_BLOCKS.clear()
        walk.LEARNED_BLOCKS.clear()                # players who blocked a path last match moved
        walk.resume()
        if not self.roles:                         # tests may pass roles already known
            self.read_roles()
        if self.human is None:
            self.note("not exactly one Impostor among your accounts; practice mode does nothing")
            return
        threads = [threading.Thread(target=self.wander, args=(d,), daemon=True) for d in self.bots]
        for t in threads:
            t.start()
        end = time.monotonic() + timeout_minutes * 60
        voted_meeting = False
        next_sab_check = 0.0
        results_since: float | None = None                   # Voting Results (PROCEED) shown since
        while time.monotonic() < end and not self.stop.is_set():
            img = self.human.screenshot()
            if match_over(img):
                self.note("match over")
                break
            results = vision.find(img, "meeting_proceed") is not None
            if in_meeting(img) or results:
                if not walk.PAUSED.is_set():
                    walk.release_all(pause=True)             # every stick up for the meeting
                if results:
                    results_since = results_since or time.monotonic()
                    if time.monotonic() - results_since >= PROCEED_AFTER_S:
                        self.press_proceed()
                elif not voted_meeting and vision.find(img, "meeting_skip", 0.8):
                    voted_meeting = True
                    try:
                        self.follow_vote()
                    except Exception as e:                   # never let one meeting stop the AI
                        log.exception("vote copying failed")
                        self.note(f"meeting: vote copying failed: {e}")
            else:
                voted_meeting = False
                results_since = None
                if walk.PAUSED.is_set():                 # a meeting just ended: everyone was moved
                    walk.LAST_POS.clear()                # to Cafeteria, old positions are wrong
                walk.resume()
                if time.monotonic() >= next_sab_check:
                    next_sab_check = time.monotonic() + 1.0
                    self.check_sabotage(img)
            time.sleep(0.5)
        self.stop.set()
        walk.release_all(pause=True)
        for t in threads:
            t.join(timeout=60)
        walk.release_all()
        walk.resume()


def _dist(a, b) -> float:
    return float("inf") if a is None else ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def start_practice(devs: list[Device], public_ok: bool = True) -> Practice | None:
    """Check the gate in the lobby; None (and nothing happens) unless only your accounts are in.

    `public_ok` also allows a PUBLIC lobby (the count check still requires exactly your accounts).
    """
    gate = lobby_gate(devs, public_ok=public_ok)
    if not gate.ok:
        log.error("practice mode is off: %s", gate.reason)
        return None
    log.info("practice mode on: %s", gate.reason)
    return Practice(devs)
