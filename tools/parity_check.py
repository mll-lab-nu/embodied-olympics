#!/usr/bin/env python3
"""tools/parity_check.py: the platform-parity rows (core 0.4.7, core/parity.py; core/testkit t_parity, part of
tools/check stage 2) for many sports at once, each in its own image (the assembled sim, bounded container).

    python3 tools/parity_check.py [SPORT ...] [--all] [--jobs N] [--json OUT]

Every format with a platform opponent x level x action level plays a short in-process match of the reference
players; a row fails on an advantage of the platform side (it acts sooner than the seat's D + L, sees fresher than the
seat's latency, or reads the truth) or an unmeasured platform side that sport.toml [[asymmetry]] does not declare.
Before core/parity.py GATE's date the rows of a sport that does not meet the rule are warnings (WARN, exit 0); an
action-timing advantage fails at once. Exit 0 iff every row passed (warnings included).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402
import sportlib  # noqa: E402


def one(sport: str) -> dict:
    try:
        r = check.in_image(sport, ["parity", "/srv/sport/plugin.py", "--json", "/out/res.json"])
        rows = r.rows or [{"name": "parity ran", "ok": False, "detail": (r.stderr or r.stdout)[-800:]}]
    except Exception as exc:  # noqa: BLE001
        rows = [{"name": "parity ran", "ok": False, "detail": f"{type(exc).__name__}: {exc}"}]
    return {"sport": sport, "rows": rows, "ok": all(x["ok"] for x in rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sports", nargs="*")
    ap.add_argument("--all", action="store_true", help="every sport with a format that has a platform opponent")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    sports = a.sports or ([p.name for p in sorted(sportlib.SPORTS.iterdir())
                           if (p / "sport.toml").exists() and not p.name.startswith("_")] if a.all else [])
    if not sports:
        ap.error("name sports or --all")
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        res = list(ex.map(one, sports))
    for r in res:
        for x in r["rows"]:
            tag = ("WARN" if x.get("warn") else "ok  ") if x["ok"] else "FAIL"
            print(f"{tag} {r['sport']} {x['name']}: {str(x['detail'])[:400]}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0 if all(r["ok"] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
