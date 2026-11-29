# Mogus automation

One click takes four LDPlayer 14 emulators from off to one Among Us lobby:

1. **Launch** instances 0–3 and start Among Us. LDPlayer's ad windows and nags are closed automatically.
2. **Tile** the windows 2×2 across the main monitor. On 3440×1440, each game fills a quarter of the screen.
3. **Lobby:** the host (instance 0) creates the lobby, and the other three type the room code and join. The code is copied to your clipboard.
4. **Settings:** account settings are applied to all four accounts, and game options to the host (joiners get the host's game options with the lobby). Every value is read back from the screen. Accounts keep their settings, so this step is skipped when the profile hasn't changed since the settings were last applied; add `--settings` to apply them anyway.

A cold start takes about 1½ minutes. A summary prints at the end.

## Use it

The easiest way: double-click **Mogus** on the desktop (or `Mogus Control.bat` here). One window has every everyday action as a button: start a lobby, press START, a practice match, restart or close the emulators, re-tile. It also shows each account with its AI ON/OFF switch and the live log, with a Stop button.

Or double-click **Mogus 4x Among Us** on the desktop, or `Mogus.bat` in this folder, to just run everything.

Before you start, **close anything that uses a lot of memory**, for example a local AI model server (`llama-server` / Ollama). The four VMs need about 8 GB of memory. If it isn't available, the tool stops before launching instead of letting the emulators crash.

### Other commands

Run these from this folder: `.venv\Scripts\python.exe mogus.py <command>`

| Command | What it does |
|---|---|
| `run` | Everything: launch, tile, lobby, settings (what the shortcut runs) |
| `lobby` | Create the lobby and join it. If the host is already in one, that lobby is reused |
| `settings` | Apply the profile's settings (all four must be in a lobby) |
| `capture` | Save one emulator's current settings into the profile (`--instance N`, default the host) |
| `read-settings` | Print all four instances' current settings, without saving |
| `layout` | Re-tile the windows |
| `start` | Tap START on the host once the lobby is full, so nobody joins mid-countdown and gets dropped (retries if the countdown is cancelled) |
| `practice` | Practice match with only your accounts: you play whichever account the loading screen makes Impostor; the AI drives the others as crewmates (see below). `--start` taps START for you |
| `record` | Save screenshots of every account during the next match (read-only, never taps) |
| `overlay` | The per-account **AI ON / AI OFF** switches on the emulator windows (started automatically by `run` and `practice`) |
| `leave` | Everyone leaves the lobby (host last) |
| `quit` | Close all four emulators |
| `ads` | Close LDPlayer ad windows now |

Add `--profile path\to\other.yaml` to use another profile.

## Practice mode (crewmate AI)

For practising as Impostor with only your own four accounts. The account the loading screen makes Impostor is yours to play; the other three are driven by the tool:

- **They do real tasks** where they can: Download/Upload Data, Divert Power, Accept Diverted Power, Align Engine Output, Swipe Card, Fix Wiring, Unlock Manifolds, Prime Shields, Stabilize Steering, Empty Garbage, Empty Chute, Submit Scan, Fuel Engines, Chart Course, Clean O2 Filter, Inspect Sample (both visits: it comes back after the 60 s analysis and picks the odd tube), Calibrate Distributor (it times each ring's tap from the notch's speed and learns the tap delay from any miss), Clear Asteroids, Start Reactor and Clean Vent. A bot reads its task list, walks to the task's "!" on the map, steps up to the yellow-outlined console, presses USE and plays the mini-game. A task that fails twice is left alone for the rest of the match. `MOGUS_TASKS=0` turns this off.
- **Otherwise they walk** between rooms on The Skeld (task rooms first), using the in-game map, and pause in each room as if doing a task.
- **In meetings they vote exactly as you do.** Once you confirm your vote, they vote for the same player within a few seconds; if you skip, they skip. If you don't vote, they don't either.
- **They report bodies.** When a body is in sight (REPORT lights up), a bot presses REPORT: at once when it's standing still, and while walking it looks every 8 s (`MOGUS_BODY_GLANCE`), since the open map hides the button. Only one bot reports; ghosts and accounts switched to AI OFF never do. **To turn it off:** untick *Bots report bodies* in the Mogus control window (takes effect at once, even mid-match; saved in `state\practice_options.json`), or run `mogus.py practice --no-report`, or set `MOGUS_REPORT_BODIES=0`.
- **They fix sabotages.** Lights, Comms and O2 are fixed by the nearest crewmates (O2 needs both keypads: Admin and O2). Reactor sends two crewmates to the two hand scanners, but this part hasn't been tested live yet. Ghosts don't fix anything.
- **Any crew role works.** Judge, Engineer, Scientist and the rest count as crewmates, by the colour of their name in play. An account the tool isn't sure about is never driven.

### Taking over an account

Each emulator window has a small **AI ON** switch in the middle of its title bar. Click it to switch that account to **AI OFF** and play it yourself: the AI lets go of the joystick within a fraction of a second, closes the map if it had it open, and leaves that account alone (no walking, no votes, no sabotage fixing) until you click it back on. Switches stay as you left them between matches, and the overlay closes itself once all the emulators are closed.

It only ever acts when the lobby holds just your four accounts: that's checked before the match (and every 2 s until it starts) and again at every meeting. In a lobby with anyone else in it, it does nothing.

1. Set up a lobby with 1 impostor (4 players allow only one). For now the practice profile makes a LOCAL lobby on your own network (see "Temporary rule" below):
   ```
   .venv\Scripts\python.exe mogus.py run --profile profiles\practice.yaml
   ```
2. Start practice mode, then press START on the host (or add `--start` to have it pressed for you):
   ```
   .venv\Scripts\python.exe mogus.py practice
   ```
   Already in a match? `.venv\Scripts\python.exe mogus.py practice --now` takes it over. There's no lobby to count players in, so running it is your word that only your accounts are in the match; each account's role is read from play (name colour, Impostor buttons), and the first meeting's voting screen must show only your accounts, or the AI stops for the rest of the match. Until that meeting, nothing has been checked.
3. Play the account that shows **IMPOSTOR** on the loading screen. When the match ends, the tool prints what each crewmate did.
4. Back to normal afterwards: `mogus.py run` (your default profile: public, 3 impostors).

The practice lobby can be public: `start_practice` (and the `practice` command) accept `public_ok=True`, so the bots run even when the lobby is public — the count check still requires the lobby to hold exactly your accounts, so a stranger joining blocks practice until the lobby is private again.

Only The Skeld is supported. Failed walks save their map screenshots to `captures\walk_debug\`.

### For development: testing practice mode

> **Temporary rule (from 2026-11-25): live tests use LOCAL lobbies only (PLAY > LOCAL).** A LOCAL
> lobby is hosted by the ises emulator on your own network, so nothing goes through Innersloth's
> online servers or their anti-cheat. Seven accounts were removed by the online anti-cheat
> during testing, two of them in private lobbies, so online lobbies are off limits for testing
> until further notice. Normal play (`mogus.py run`, `start`) is unchanged.
>
> **How it's set up:** `profiles\practice.yaml` has `lobby.mode: local`, so `mogus.py run
> --profile profiles\practice.yaml`, `practice_cycle.sh` and the control window's Practice
> buttons all use a LOCAL lobby. The host taps PLAY > LOCAL > Create Classic, and the others join the
> game from "Available Games". There's no room code: the summary shows `LOCAL`. Practice mode's
> gate accepts a LOCAL lobby like a private one (still only your four accounts).
>
> **Network bridging (done 2026-11-25):** LOCAL games are only visible to emulators on the same
> network. By default each LDPlayer instance has its own private virtual network and they can't
> reach each other, so instances 0-3 are bridged onto the home Wi-Fi
> (`networkSettings.networkSwitching: true`, interface "Intel(R) Wi-Fi 6E AX210 160MHz"; the
> old configs are in `backups\`). They get addresses 192.168.1.192-195 from the router. This
> needs LDPlayer's bridge driver (installed once with administrator rights: LDPlayer
> Settings > Network > Network bridging > Install). If the PC changes network adapter, update
> the interface name in each `vms\config\leidianN.config` while the emulators are closed.
>
> To go back to online testing later, remove the `mode: local` line from `practice.yaml`.

These drive your own accounts; don't use them in a public lobby.

- `sh tools/practice_cycle.sh [skip]`: one full test match: practice lobby, `practice --start`, a stand-in for you (`tools/sim_impostor.py`) calls a meeting and votes (or skips), then the Impostor sabotages the Reactor once two crewmates are near, and the practice log is printed. It reuses the running emulators (restarting them only if the lobby setup fails).
- `sh tools/practice_cycle.sh drill [reactor|o2|lights|comms]`: a fast sabotage repair drill (about 1.5 min): no meeting, the bots keep to the rooms near that sabotage with 1-2 s task stops (test-only settings `MOGUS_DRILL_ROOMS`, `MOGUS_TASK_PAUSE`), the Impostor sabotages as soon as enough crewmates are close, a `RESULT:` line says whether the AI repaired it, and everyone then leaves the LOCAL game (no penalties without a server). `[time]` lines show how long each step took.
- `python tools/task_probe.py [--solve] [--minutes N]`: every emulator plays its own Freeplay game (single-player) at once. Without `--solve` it captures the screens of tasks no solver handles yet to `captures	ask_probe\` (a new Freeplay game whenever its random task list has none left); with `--solve` it runs the real task code on tasks that have a solver and prints a `RESULT` line for each. A task that needs a second visit (Inspect Sample) is waited out in the same game and its second step reported as `(step 2)`.
- `python tools/walk_score.py [--start X,Y] [--end X,Y] [--runs N]`: how close real walking comes to perfect. Draws The Skeld's walkable floor (`captures\walk_score\walkable.png`), finds the geometrically shortest path a body fits along (1 px grid search, pulled tight round corners), measures the character's top speed in Freeplay, then times real walks: score = perfect time / real time x 100. Default route Cafeteria -> Admin's card reader (~340 px). Scored 52-58 on 2026-11-28 before tuning, 63-72 after (raw screenshots, no braking at every turn, fewer forced waypoints).
- `sh tools/practice_cycle.sh tasks [seconds]`: the quickest check of the task AI (about 2 min). A LOCAL match with no meeting and no sabotage: the bots do real tasks for that long (default 75 s), then everyone leaves (`tools/leave_match.py`). It prints each task done or failed. Screens USE opened that weren't a known task are saved in `captures\tasks_unknown\`.
- `sh tools/practice_cycle.sh bench [minutes]`: the walking benchmark in a LOCAL match, at the match's player speed (1.5x; Freeplay is always 1x). It presses START, the Impostor account stands still, the three crewmates tour every room and sabotage console, and everyone leaves at the end. Same results and heat map as below. Refuses to run unless the lobby is LOCAL.
- `tools/walk_bench.py [--minutes 1]`: walking benchmark in Freeplay (all four bots, every room and sabotage console): speed, bumps and a heat map in `captures\walk_bench`.
- **Adding a task:** in Freeplay, walk up to the task, press USE and screenshot. Then crop a template of the open mini-game into `templates\v19a_1718x678\`, write a solver in `core\tasks.py` and add it to `SOLVERS`. Put the screenshot in `tests\fixtures\tasks\` and list it in `OPEN` in `tests\test_tasks.py`. Add the template to `EXPECTED` in `tests\test_vision.py`, then run `python tools\learn_regions.py`.
- `tools/walk_test.py INSTANCE ROOM [ROOM ...]`: walk one account through rooms during a match, with a log and map screenshots.
- `tools/end_by_sabotage.py IMPOSTOR_INDEX`: end a private match the normal way (Reactor sabotage).
- `tools/build_skeld_mask.py`: rebuild the Skeld floor map used for walking from the two map captures in `tests\fixtures\match\`.
- **Walking learns as it goes.** The map draws rooms as plain shapes, but the real floor is smaller: desks, consoles and crates stand along the walls. Every walk that arrives adds the floor it crossed without bumping to `state\walked_floor.png`, and every bump is counted per 20 px cell in `state\bumps.json`.
  - Routes keep to the middle of the walked lanes, not of the map's shapes: the map draws some corridors up to twice their real width, so its middle can be a real wall. Floor no bot has walked yet costs 3× more.
  - A bump this match blocks that spot for every bot, unless avoiding it would make the route over 1.5× longer. That means it was a clipped corner in a passage, and the long way round costs more.
  - "Progress" means the route left getting shorter, so circling an obstacle counts as stuck. A walk that went round in circles isn't learned from.
  - A bot whose icon disappears under a task marker's "!" steps away from it and looks again.
  - Straight-line shortcuts stay on those lanes, or well away from walls.
  - Cells bumped into 3 or more times cost more to route through and allow no shortcuts. They're never forbidden, because a doorway can be one of them.
  - Each run loads what's been learned once, at its first walk.
  - `tools/learn_floor.py --fresh` rebuilds both files from the saved benchmark runs in `captures\walk_bench\`. Delete the two files to start over.
  - Tests use the plain map (`MOGUS_NO_LEARNED_FLOOR=1`, set in `tests\conftest.py`).

Older one-off test scripts are in `tools\old\`.

## Change the lobby and settings

The easiest way is the **Mogus settings** shortcut on the desktop (`gui.py`). It opens a window with three tabs: Lobby, All accounts, and Game options (host).

- **(leave)** or a blank box means the tool won't touch that setting.
- **Save** checks the values with the same rules the tool uses. If something is out of range, it tells you which field and doesn't save.
- **Save + Run everything** starts the full run in a new window. **Save + Apply settings** applies settings to a lobby that's already up.

Or edit `profiles\default.yaml` directly; the window keeps its comments when saving. Per-instance `overrides:` are only in the YAML file.

### Set it up in the game, then save it

You can set everything up by hand in one emulator and save it as the default:

1. Start **ises** (instance 0) in LDMultiPlayer and open Among Us.
2. Go to **PLAY > ONLINE > CREATE GAME** and create a lobby. Game options can only be set by the host of a lobby.
3. Set things up the way you want:
   - **Gear button:** controls, volumes and toggles.
   - **EDIT > Game Settings:** impostors, cooldowns, tasks and the rest.
4. Press **Capture from emulator** in the Mogus settings window, or run `mogus.py capture`.

That emulator's account settings and game options are written into `profiles\default.yaml`. The previous version is copied to `backups\` first, and the window shows exactly which values changed. Every later run applies those settings to all four accounts.

- **Another emulator:** use `mogus.py capture --instance 2`.
- **Not the host:** an emulator that isn't hosting the lobby only saves its account settings. Each line has its allowed values next to it. Remove a line to leave that setting as it is.

- `lobby:` sets the map, capacity, game type, tag, and whether the lobby is **public**. `mode: local` makes a LOCAL lobby instead (PLAY > LOCAL, your own network only, no room code; public/private doesn't apply). Public is the default, so anyone can find and join it; set `public: false` to keep it to people with the code.
- `account:` holds settings for all four accounts: controls, volumes and toggles. `overrides:` changes them for one instance only.
- `game_options:` holds host-only options: impostors, cooldowns, vision, speed, meetings and tasks.

The profile is checked before anything runs, so a typo or misplaced line is reported straight away.

## When something goes wrong

- **The summary** says which step failed. Screenshots of every instance are saved to `logs\failures\`, and the full log is in `logs\`.
- **"not enough memory to start instances"**: close memory-heavy apps (see above), or lower instance memory.
- **An account gets "kicked from the room":** this is usually Among Us' own server anti-cheat, not the host. The game log says `Server > Client DC because Hacking`, about 15 s after that account joined. These drops add to the account's ban points, so the tool **does not rejoin** an account the anti-cheat removed. The summary marks it "REMOVED by Among Us anti-cheat" and the other accounts carry on. Innersloth doesn't say why an account was flagged; if you think it's a mistake, their support is the only place to ask. Drops for any other reason are rejoined (up to 3 times) until the lobby has held for 20 s. If a public lobby has filled up with other players, there's no free slot to rejoin, and the summary says "lobby … is full".
- **Other players leave when you press START:** in a public lobby, strangers often leave or disconnect ("left the game due to error") as the game starts. Each departure can stop the countdown. Players who join during the countdown have no character yet and are dropped as the match begins. The host drops them at once ("A player without a character disconnected"). Use `mogus.py start`: it waits until the lobby is full (no one can join mid-countdown) and the last joiner has loaded, then taps START.
- **A green, nameless character flashes when you press START, and the countdown cancels:** an Among Us host bug. A player who joins and leaves within a fraction of a second leaves the host with a half-built character (the game log says `WHAT!? child net obj on spawn ... IsClientCharacter is now null`). START removes it, the player count changes, and the game cancels the countdown. `mogus.py start` spots these in the log: its first press clears them, and it presses again once the lobby is clean. Every cancelled countdown is written up in the log (badge count, "left the game" notices, joins and broken characters since the tap) with its screenshots in `captures\start_cancels\`.
- **The host drops to the menu with "Timeout while waiting for player ID assignment"** and everyone "left the game due to error": someone joined while a START countdown was running, the host never set them up, and about 30 s later the server disconnected the host. Pressing START repeatedly in a lobby that isn't full causes it. Use `mogus.py start` instead, then run `lobby` again if it already happened.
- **A joiner's LOCAL screen lists no games:** after being dropped from a LOCAL lobby, Among Us can stop seeing LAN games. The tool restarts just the Among Us app on that emulator (a few seconds) and joins again. Only if that also fails does the practice cycle restart the emulators.
- **"The server closed the room due to inactivity"**: Among Us closes a lobby that's been idle for about 10 minutes. Run `lobby` again; the message is dismissed automatically.
- **LDPlayer asks "resolution not recommended → Modify"**: the tool dismisses this. Never press Modify, because it undoes the 1718×678 resolution that fills the screen.
- **WASD doesn't move the character:** click once inside the game window first, so it has keyboard focus. LDPlayer picks key mappings by resolution; the 1718×678 one is `C:\LDPlayer\LDPlayer14\vms\customizeConfigs\com.innersloth.spacemafia_1718x678.kmp`, shared by all four instances. If you change `launch.resolution`, make a new mapping: open the keymap editor from the emulator's side toolbar, drag the WASD pad onto the joystick, and save. The pad's centre must sit exactly on the joystick's centre, (98.5, 578.5) at 1718×678. It's stored in the file as origin x=573, y=8532, in units of 1/10000 of the screen. Placing it by eye, even 3 px off, makes A/D drift diagonally.
- **Don't close the emulators during a match.** Among Us counts it as leaving on purpose: about 2 minutes before that account can join again, plus ban points. The tool waits out that cooldown automatically if it hits it.
- **After an Among Us update a button isn't found**: recapture that button's image from a live instance.
  ```
  .venv\Scripts\python.exe tools\capture_template.py <name> X Y W H --instance 0
  ```
  Templates live in `templates\v19a_1718x678\`. The failure screenshot shows where the button is now. After recapturing a template (and its test screenshot), run `.venv\Scripts\python.exe tools\learn_regions.py`: it records where on screen each template appears (`regions.json`), so searches only look there (about 2-5 ms instead of 25-30 ms per search). Things drawn on the map rather than the HUD (the emergency button) move with the camera: list them in `ANYWHERE` in that script so they're always searched on the whole screen.

## Setup notes (already done on this PC)

- **Emulators:** LDPlayer 14 at `C:\LDPlayer\LDPlayer14`, with instances 0–3 each signed in to their own Among Us account.
- **Instance settings:** 1718×678 at 240 dpi, 2 GB memory, ADB debugging on. The original configs are in `backups\`.
- **Software:** Python 3.12 in `.venv` (`pip install -r requirements.txt`), and Tesseract OCR at `C:\Program Files\Tesseract-OCR`.
- **Tests:** offline checks run with `.venv\Scripts\python.exe -m pytest` (in parallel via pytest-xdist, about 16 s; settings in `pytest.ini`).
