"""Measure lobby availability delay from run logs.

For every lobby the host created, and every joiner:
  typed    = joiner submitted the code     (tap on the code field + 1.2 s keyboard wait + type)
  accepted = game showed the green tick    (just before 'tapped enter_join')
  joined   = joiner showed the same code in its lobby panel
All times are seconds after the host's lobby appeared ('hosting lobby XXXXXX').

    python tools/lobby_timing.py [logs/*.log]
"""
import glob
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})")
DEV = re.compile(r"Device\((\d) ")


def t(line: str) -> datetime:
    return datetime.strptime(TS.match(line).group(1), "%Y-%m-%d %H:%M:%S,%f")


def analyse(path: Path) -> list[dict]:
    lines = [l for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if TS.match(l)]
    rows, host_t, code = [], None, None
    typed: dict[str, datetime] = {}
    for line in lines:
        m = re.search(r"hosting lobby ([A-Z]{6})", line)
        if m:
            host_t, code, typed = t(line), m.group(1), {}
            continue
        if host_t is None:
            continue
        d = DEV.search(line)
        if not d:
            continue
        dev = d.group(1)
        if "tap 1180,255" in line:                       # code field tapped; code typed 1.2 s later
            typed[dev] = t(line)
        elif "tapped enter_join" in line and dev in typed:
            rows.append({"log": path.name, "code": code, "dev": dev,
                         "typed": (typed[dev] - host_t).total_seconds() + 1.2,
                         "accepted": (t(line) - host_t).total_seconds()})
        elif f"joined {code}" in line:
            for r in rows:
                if r["code"] == code and r["dev"] == dev and "joined" not in r:
                    r["joined"] = (t(line) - host_t).total_seconds()
        elif "was not accepted" in line:
            rows.append({"log": path.name, "code": code, "dev": dev, "rejected": True,
                         "typed": (typed.get(dev, host_t) - host_t).total_seconds() + 1.2})
    return rows


def main() -> None:
    files = sys.argv[1:] or sorted(glob.glob(str(Path(__file__).resolve().parent.parent / "logs" / "*.log")))
    rows = [r for f in files for r in analyse(Path(f))]
    print(f"{'code':7} {'inst':4} {'typed':>6} {'tick':>6} {'lookup':>7} {'joined':>7}")
    for r in rows:
        if r.get("rejected"):
            print(f"{r['code']:7} {r['dev']:>4} {r['typed']:6.1f}   REJECTED")
            continue
        print(f"{r['code']:7} {r['dev']:>4} {r['typed']:6.1f} {r['accepted']:6.1f} "
              f"{r['accepted'] - r['typed']:7.1f} {r.get('joined', float('nan')):7.1f}")
    ok = [r for r in rows if not r.get("rejected")]
    if ok:
        def s(k):
            v = [r[k] for r in ok if k in r]
            return f"median {statistics.median(v):.1f}s, min {min(v):.1f}s, max {max(v):.1f}s"
        print(f"\n{len(ok)} joins over {len({r['code'] for r in ok})} lobbies, "
              f"{sum(1 for r in rows if r.get('rejected'))} rejected")
        print("code typed  :", s("typed"))
        print("code accepted (tick):", s("accepted"))
        lookups = [r["accepted"] - r["typed"] for r in ok]
        print(f"lookup (typed -> tick): median {statistics.median(lookups):.1f}s, "
              f"min {min(lookups):.1f}s, max {max(lookups):.1f}s")
        print("joined      :", s("joined"))


if __name__ == "__main__":
    main()
