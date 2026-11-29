#!/bin/sh
# One full practice-mode test cycle (private/LOCAL lobby, own accounts only).
#   sh tools/practice_cycle.sh          meeting with a vote, then Reactor
#   sh tools/practice_cycle.sh skip     meeting where you skip, then Reactor
#   sh tools/practice_cycle.sh drill [reactor|o2|lights|comms] [anywhere]   one sabotage repair drill
#       (anywhere: bots spread over the whole map and the sabotage comes after 15 s, as in a match)
#   sh tools/practice_cycle.sh bench [minutes]   walking benchmark in a LOCAL match (match speed)
#   sh tools/practice_cycle.sh tasks [seconds]   quick task check: no meeting, no sabotage; the bots
#       do real tasks for that long (default 75 s), then everyone leaves the LOCAL game
# set up the practice lobby (restarting the emulators only if that fails), run `mogus.py practice --start`, let the stand-in "you"
# play the Impostor (vote, or skip with $1=skip), let the crewmates walk a while more, then end
# the match with the Impostor's Reactor sabotage and print the practice log.
# Stops before playing if the anti-cheat removed any account at the join.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
OUT=${TMP:-/tmp}/practice_cycle_$$.txt
T0=$(date +%s.%N)
mark() { echo "[time] $(awk "BEGIN{printf \"%6.1f\", $(date +%s.%N) - $T0}")s  $1"; }
mark "start"
# Reuse the running emulators. Only if the lobby can't be set up (e.g. "User is not logged in",
# a frozen app) are they closed and started again, once.
if ! $PY mogus.py run --profile profiles/practice.yaml --restart-if-low 2>&1 | grep -E "DONE|FINISHED|Lobby code|   - |^  ok |^  ERR "         | awk '{ print; print > "/dev/stderr"; fflush() }' | grep -q "^ DONE"; then
    echo "lobby setup failed: restarting the emulators once"
    $PY mogus.py quit >/dev/null 2>&1; sleep 15
    $PY mogus.py run --profile profiles/practice.yaml 2>&1 | grep -E "DONE|FINISHED|Lobby code|   - "
fi
if grep -q "anti-cheat" "$(ls -t logs/*.log | head -1)"; then echo "STOP: anti-cheat removed an account"; exit 2; fi
mark "lobby ready"
if [ "$1" = bench ]; then
    # walking benchmark in a LOCAL match (player speed as in the match settings): no AI, no sabotage
    $PY -u tools/walk_bench.py --match --minutes ${2:-2} $3 2>&1 | grep -vE " DEBUG | INFO "   # $3: --doors
    mark "benchmark done"
    exit 0
fi
SAB=reactor
if [ "$1" = tasks ]; then
    $PY -u mogus.py practice --start > "$OUT" 2>&1 &
    sleep 3
    SIM=$($PY -u tools/sim_impostor.py --no-meeting 2>&1 | awk '{ print; print > "/dev/stderr"; fflush() }' | grep "I am" | sed 's/.*I am //')
    mark "roles known (match running)"
    sleep ${2:-75}
    $PY tools/leave_match.py
    mark "left the match"
    wait
    mark "practice mode finished"
    sed -n '/Practice match log/,$p' "$OUT" | grep -E "roles:|did |couldn't do|walk to the|voted out|stepped aside"
    exit 0
fi
if [ "$1" = drill ]; then
    # Sabotage drill (reactor, o2, lights or comms): bots keep to the rooms near that sabotage's
    # console(s) with short task stops, no meeting, and the Impostor sabotages as soon as enough
    # crewmates are close (about 1.5 min instead of 5)
    SAB=${2:-reactor}
    case "$SAB" in
        reactor) ROOMS="Upper Engine,Lower Engine,Security,Reactor,MedBay,Electrical";;
        o2)      ROOMS="O2,Admin,Weapons,Navigation,Cafeteria,Shields";;
        lights)  ROOMS="Electrical,Storage,Lower Engine,Security,MedBay";;
        comms)   ROOMS="Communications,Storage,Shields,Admin";;
        *) echo "unknown sabotage: $SAB (reactor, o2, lights, comms)"; exit 1;;
    esac
    export MOGUS_DRILL_ROOMS="$ROOMS"
    export MOGUS_TASK_PAUSE="1,2"
    NEAR=--wait-near
    if [ "$3" = anywhere ]; then         # like a real match: bots anywhere, sabotage right away
        unset MOGUS_DRILL_ROOMS; export MOGUS_TASK_PAUSE="2,5"; NEAR=""; PAUSE_ANY=15
    fi
    SIM_ARGS=--no-meeting; PAUSE=${PAUSE_ANY:-0}
else
    SIM_ARGS=$1; PAUSE=60
fi
$PY -u mogus.py practice --start > "$OUT" 2>&1 &
sleep 3
SIM=$($PY -u tools/sim_impostor.py $SIM_ARGS 2>&1 | awk '{ print; print > "/dev/stderr"; fflush() }' | grep "I am" | sed 's/.*I am //')
mark "roles known (match running)"
sleep $PAUSE
case "$SIM" in ises) I=0;; jrw) I=1;; prtcreo) I=2;; LDPlayer-3) I=3;; *) I=;; esac
[ -n "$I" ] && $PY tools/end_by_sabotage.py $I ${NEAR---wait-near} --sabotage $SAB --leave   # LOCAL: leaving is free
mark "sabotage done, match ending"
wait
mark "practice mode finished"
sed -n '/Practice match log/,$p' "$OUT"
