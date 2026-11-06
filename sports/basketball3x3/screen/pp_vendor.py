"""The practice player's vendored program (the owner 2026-11-04: the practice player may be the same program as an
official level, as soccer_ssl's Sumatra is its level 4's, declared in README.md and the PR; repackaged in its own
directory so that framework/task/practice.py's digest and import checks hold: no file of practice_player/ has an
official file's content or imports an official module).

    python3 sports/basketball3x3/screen/pp_vendor.py           # (re)write practice_player/reference_play.py, levels.py
    python3 sports/basketball3x3/screen/pp_vendor.py --check   # exit 1 if they differ from what the sources give

  practice_player/reference_play.py  = builtin_players.py (the reference's players, its data embedded) + a header
  practice_player/levels.py          = coach.py up to robot_player (OnTime, ShootNow, Level3: the levels' players) +
                                       a header, `import builtin_players as BP` -> `import reference_play as BP`, without
                                       `from core import parity` (the brain's, not the players')
tests/test_practice.py checks that the files are what this script writes from the current sources (the practice player
is official level 3's program, never a fork of it). Not part of the simulator (tools/sportlib.py leaves screen/ out).
"""
from __future__ import annotations

import sys
from pathlib import Path

SPORT = Path(__file__).resolve().parents[1]
OUT = SPORT / "practice_player"
HEADER = ('# Vendored by sports/basketball3x3/screen/pp_vendor.py from sports/basketball3x3/{src} (the practice player\n'
          '# is official level 3\'s program, repackaged: README.md, the practice player). Do not edit: rerun the script.\n')


def reference_play(src: str) -> str:
    return HEADER.format(src="builtin_players.py") + src


def levels(src: str) -> str:
    cut = src.index("\ndef robot_player(")
    body = src[:cut].rstrip() + "\n"
    for old, new in (("import builtin_players as BP\n", "import reference_play as BP\n"),
                     ("from core import parity\n", "")):
        if body.count(old) != 1:
            raise SystemExit(f"coach.py: expected one {old.strip()!r}")
        body = body.replace(old, new)
    import ast

    if any(isinstance(n, ast.Name) and n.id == "parity" for n in ast.walk(ast.parse(body))):
        raise SystemExit("coach.py: the levels' players use core.parity (vendor the brain too, or keep it out)")
    return HEADER.format(src="coach.py") + body


def outputs() -> dict:
    return {"reference_play.py": reference_play((SPORT / "builtin_players.py").read_text()),
            "levels.py": levels((SPORT / "coach.py").read_text())}


def main(argv) -> int:
    bad = []
    for name, text in outputs().items():
        f = OUT / name
        if "--check" in argv:
            if not f.is_file() or f.read_text() != text:
                bad.append(name)
        else:
            f.write_text(text)
            print(f"wrote {f.relative_to(SPORT.parents[1])} ({len(text)} bytes)")
    if bad:
        print("out of date (rerun sports/basketball3x3/screen/pp_vendor.py): " + ", ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
