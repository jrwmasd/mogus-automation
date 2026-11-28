"""Sabotage drills and match endings for private/LOCAL test matches (your own accounts only).

    python tools/end_by_sabotage.py IMPOSTOR_INDEX [--wait-near] [--sabotage reactor|o2|lights|comms] [--leave]

The Impostor account sabotages (Reactor by default). With --wait-near it first waits (up to 2 min)
until enough crewmates are close to the repair console(s): two for Reactor and O2, one for Lights
and Comms. It reports whether the AI repaired it ("RESULT: ..."), then makes sure the match ends:
a Reactor meltdown with the AI switched off, or, if an unrepaired Lights/Comms sabotage blocks
that, every account leaves the LOCAL game. The AI switches are restored afterwards.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import ai_switch, sabotage, walk     # noqa: E402
from core.device import Device                 # noqa: E402
from core.vision import find_any               # noqa: E402
from core.practice import in_normal_play       # noqa: E402

LD = r"C:\LDPlayer\LDPlayer14"
SABOTAGE_BUTTON = (1405, 605)
ON_SABOTAGE_MAP = {"reactor": (366, 330), "o2": (1078, 300), "lights": (745, 443), "comms": (1020, 610)}
NEAR_PX = 350                                  # map px from a repair console that counts as "near"
END_SCREENS = ["end_continue", "end_play_again", "lobby_room_code", "menu_logo", "local_header"]
GEAR, LEAVE_GAME = (1573, 52), (858, 545)

args = sys.argv[1:]
imp = int(args[0])
wait_near = "--wait-near" in args
leave = "--leave" in args                     # LOCAL: end by everyone leaving (no penalties)
kind = args[args.index("--sabotage") + 1] if "--sabotage" in args else "reactor"
d, host = Device(imp, "imp", LD), Device(0, "host", LD)
bots = [Device(i, str(i), LD) for i in range(4) if i != imp]
spots = sabotage.SPOTS[kind]


def say(*a):
    print(time.strftime("%H:%M:%S"), "[sabotage]", *a, flush=True)


def ended() -> bool:
    return find_any(host.screenshot(), END_SCREENS) is not None


seen: dict[int, tuple[float, tuple[int, int]]] = {}    # bot -> (time, map position) last read


def bots_near(memory: float = 10.0) -> list[int]:
    """Bots close to a repair console. A bot's position can only be read while its map is open,
    and the AI closes it for a few seconds at each "task" stop, so a recent reading still counts."""
    now = time.time()
    for b in bots:
        img = b.screenshot()
        if walk.map_is_open(img):
            p = walk.own_position(img)
            if p:
                seen[b.index] = (now, p)
    return [i for i, (t, p) in seen.items()
            if now - t <= memory and min(walk.math.dist(p, s) for s in spots) < NEAR_PX]


def on_now() -> str | None:
    img = d.screenshot()
    if sabotage.tasks_collapsed(img):          # the sabotage line is only on the open task list
        d.tap(*sabotage.TASKS_TAB)
        time.sleep(0.6)
        img = d.screenshot()
    return "reactor" if sabotage.red_alarm(img) and kind == "reactor" else sabotage.active(img)


def do_sabotage(which: str) -> bool:
    for _ in range(10):                        # the button is greyed out while on cooldown
        d.tap(*SABOTAGE_BUTTON); time.sleep(1.2); d.tap(*ON_SABOTAGE_MAP[which]); time.sleep(0.8)
        walk.close_map(d); time.sleep(1.5)
        if on_now() == which:
            return True
        time.sleep(3)
    return False


def wait_end(seconds: float) -> bool:
    t = time.time()
    while time.time() - t < seconds:
        if ended():
            say(f"match ended after {time.time() - t:.0f}s")
            return True
        time.sleep(3)
    return False


def wait_repaired(seconds: float) -> float | None:
    """Seconds until the sabotage was off for 4 s in a row (its line can flicker), else None."""
    t, off_since = time.time(), None
    while time.time() - t < seconds:
        if ended():
            return None
        if on_now() == kind:
            off_since = None
        else:
            off_since = off_since or time.time()
            if time.time() - off_since >= 4:
                return off_since - t
        time.sleep(1.5)
    return None


def leave_all() -> None:
    """Everyone at once, the host a moment after the others (its leaving ends the game)."""
    import threading

    def go(dev):
        walk.close_map(dev)
        dev.tap(*GEAR); time.sleep(1.0); dev.tap(*LEAVE_GAME)

    others = [Device(i, str(i), LD) for i in range(4) if i != host.index]
    threads = [threading.Thread(target=go, args=(o,)) for o in others]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    time.sleep(1.0)
    go(host)


for _ in range(60):
    if in_normal_play(d.screenshot()):
        break
    time.sleep(1)
need = len(spots)
if wait_near:
    t = time.time()
    while time.time() - t < 120:
        near = bots_near()
        if len(near) >= need:
            say(f"crewmates {near} are near the {kind} console(s)")
            break
        time.sleep(2)
    else:
        say(f"fewer than {need} crewmate(s) came near the {kind} console(s) in 2 min; sabotaging anyway")
if not do_sabotage(kind):
    say(f"couldn't sabotage {kind}")
    sys.exit(1)
say(f"{kind} sabotaged")

saved = {b.index: ai_switch.enabled(b.index) for b in bots}
try:
    took = wait_repaired(75)
    if took is not None:
        say(f"RESULT: {kind} repaired by the AI after {took:.0f}s")
    elif ended():
        say(f"RESULT: {kind} NOT repaired (the match ended)")
        sys.exit(0)
    else:
        say(f"RESULT: {kind} NOT repaired within 75 s")
    for b in bots:                             # end the match the normal way
        ai_switch.set_enabled(b.index, False, by_user=False)   # not your click: keeps the Impostor auto-off marks
    time.sleep(2)
    if leave:
        say("everyone leaves the LOCAL game")
        leave_all()
        sys.exit(0 if wait_end(30) else "match did not end")
    if on_now() in ("lights", "comms"):
        say("a sabotage is still on, so no Reactor: everyone leaves the LOCAL game")
        leave_all()
        sys.exit(0 if wait_end(30) else "match did not end")
    if not ended():
        say("AI off; sabotaging Reactor to end the match")
        do_sabotage("reactor")
        if not wait_end(90):
            sys.exit("match did not end")
finally:
    for i, on in saved.items():
        ai_switch.set_enabled(i, on, by_user=False)
