"""The practice player's strength check (sport.toml [devworld.practice_player] strength): in-process games (core/local.py,
every player observing every 2 control steps: the practice player's and the reference's 50 Hz), seeds 1-10.

  practice_player  the practice player (sport.toml [devworld.practice_player] player; g1tt-12: refpartner.RefPartner,
                   our reference program reading the ball's true position, state.robot.practice_truth: the games run
                   with the practice world's params so that its seat gets it, as in a practice world)
  partner          the practice player up to g1tt-11 (partner.Partner, cameras only)
  reference        the camera-only reference player (builtin_players.OpenReference)

  PP=partner python3 ... runs the old practice player in the practice player's place; WHO=reference python3 ... L1 ...
  plays the camera reference on A against the level instead (the reference's own strength, the same games).

    python3 sports/tabletennis_g1/screen/practice_player_hooks.py L1 OUT.json [seeds]          the partner (seat A, format match)
                                                                                   against the platform's opponent L1
    python3 sports/tabletennis_g1/screen/practice_player_hooks.py reference OUT.json [seeds]    format duel: the reference on A,
                                                                                   the partner on B, the first server
                                                                                   alternating (odd seeds A)
    python3 sports/tabletennis_g1/screen/practice_player_hooks.py --summary OUT.json ...

(run from the repository root in the sport's image; seeds "1-10" or "1,3,5"). make_player / wants_images / summary
are tools/screen/play.py's hooks for the same two variants.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
for _p in (SPORT / "practice_player", SPORT / "sim", SPORT, REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FORMAT = "match"
ACTION_LEVEL = "low"
EVERY = 2


def make_player(variant, spec, seat, seed, delay, opts):
    if variant == "practice_player" and os.environ.get("PP", "refpartner") == "refpartner":
        import refpartner
        return refpartner.RefPartner(spec, seat, seed)
    if variant in ("practice_player", "partner"):
        import partner
        return partner.Partner(spec, seat, seed)
    if variant == "reference":
        import builtin_players
        return builtin_players.OpenReference(spec, seat, seed)
    raise ValueError(f"variant {variant!r}: practice_player or reference")


def wants_images(player, m, seat):
    return True


def summary(res, players):
    return {s: getattr(p, "log", [])[-40:] for s, p in players.items() if hasattr(p, "log")}


def play(vs: str, seed: int) -> dict:
    """One game: the partner against `vs` (L1 / L2 / L3: format match, the partner on A; reference: format duel, the
    reference on A, the partner on B)."""
    from core import local
    from core.sport import MatchConfig
    import plugin
    S, path = plugin.SPORT, str(SPORT / "plugin.py")
    if vs.startswith("L"):
        cfg = MatchConfig(sport=S.name, format="match", seats=("A",), seed=seed, first="A", level=int(vs[1:]),
                          action_level=ACTION_LEVEL)
        roles = {"A": os.environ.get("WHO", "practice_player")}
        if roles["A"] == "practice_player":
            cfg = dataclasses.replace(cfg, params={"practice": {"opponent": "practice_player", "practice_player": "A"}})
    else:
        cfg = MatchConfig(sport=S.name, format="duel", seats=("A", "B"), seed=seed, first="A" if seed % 2 else "B",
                          action_level=ACTION_LEVEL)
        roles = {"A": vs, "B": "practice_player"}
        cfg = dataclasses.replace(cfg, params={"practice": {"opponent": "practice_player", "seat": "A",
                                                             "practice_player": "B"}})
    m0 = S.build(cfg)
    players = {s: make_player(v, local.seat_spec(S, cfg, s, m0, path), s, seed, 1, {}) for s, v in roles.items()}
    del m0
    t0 = time.time()
    res = local.play(S, cfg, players, render=True, plugin=path, every=EVERY)
    ff = res["final_fields"]
    pp = "A" if vs.startswith("L") else next(s for s, v in roles.items() if v == "practice_player")
    sc = res["scores"]
    other = next(s for s in sc if s != pp)
    serves = [x for x in ff.get("serves") or [] if x.get("server") == ("A" if pp == "A" else "B")]
    return {"who": roles.get("A") if vs.startswith("L") else "practice_player", "vs": vs, "seed": seed, "first": cfg.first, "finished": res["finished"], "pp_won": res["winner"] == pp,
            "points": [sc[pp], sc[other]], "k": res["k"], "wall_s": round(time.time() - t0),
            "pp_serves": [x.get("verdict") or "?" for x in serves],
            "pp_serve_codes": [x.get("code") for x in serves if x.get("verdict") != "good"],
            "hows": [p["how"][:80] for p in ff["points"]], "robots": ff.get("robots")}


def seeds_of(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def report(paths) -> None:
    for p in paths:
        rows = json.loads(Path(p).read_text())
        if not rows:
            continue
        won = sum(r["pp_won"] for r in rows)
        pts = [sum(r["points"][0] for r in rows), sum(r["points"][1] for r in rows)]
        sv = [v for r in rows for v in r["pp_serves"]]
        print(f"{p}: partner vs {rows[0]['vs']}: games {won}/{len(rows)}, points {pts[0]}:{pts[1]}, its serves good "
              f"{sv.count('good')}/{len(sv)}, unfinished {sum(not r['finished'] for r in rows)}")


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        report(sys.argv[2:])
        sys.exit(0)
    vs, out = sys.argv[1], Path(sys.argv[2])
    rows = json.loads(out.read_text()) if out.is_file() else []
    done = {r["seed"] for r in rows}
    for sd in seeds_of(sys.argv[3] if len(sys.argv) > 3 else "1-10"):
        if sd in done:
            continue
        r = play(vs, sd)
        rows.append(r)
        out.write_text(json.dumps(rows, default=float))
        print(json.dumps({k: r[k] for k in ("vs", "seed", "pp_won", "points", "pp_serves", "wall_s")}), flush=True)
    report([out])
