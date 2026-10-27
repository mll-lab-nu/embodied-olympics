"""The practice partner's strength check (sport.toml [devworld.npc] strength): in-process games (core/local.py, the
match's boundary step with the declared reaction delay D = 1, every player observing every 2 control steps: the
partner's and the reference's 50 Hz), seeds 1-10.

  npc         the practice partner (npc/partner.py), the black-box practice NPC
  reference   the camera-only reference player (builtin_players.OpenReference)

    python3 sports/tabletennis_g1/screen/npc_hooks.py L1 OUT.json [seeds]          the partner (seat A, format match)
                                                                                   against the platform's opponent L1
    python3 sports/tabletennis_g1/screen/npc_hooks.py reference OUT.json [seeds]    format duel: the reference on A,
                                                                                   the partner on B, the first server
                                                                                   alternating (odd seeds A)
    python3 sports/tabletennis_g1/screen/npc_hooks.py --summary OUT.json ...

(run from the repository root in the sport's image; seeds "1-10" or "1,3,5"). make_player / wants_images / summary
are tools/screen/play.py's hooks for the same two variants.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
for _p in (SPORT / "npc", SPORT / "sim", SPORT, REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

FORMAT = "match"
ACTION_LEVEL = "low"
EVERY = 2


def make_player(variant, spec, seat, seed, delay, opts):
    if variant == "npc":
        import partner
        return partner.Partner(spec, seat, seed)
    if variant == "reference":
        import builtin_players
        return builtin_players.OpenReference(spec, seat, seed)
    raise ValueError(f"variant {variant!r}: npc or reference")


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
        roles = {"A": "npc"}
    else:
        cfg = MatchConfig(sport=S.name, format="duel", seats=("A", "B"), seed=seed, first="A" if seed % 2 else "B",
                          action_level=ACTION_LEVEL)
        roles = {"A": vs, "B": "npc"}
    m0 = S.build(cfg)
    players = {s: make_player(v, local.seat_spec(S, cfg, s, m0, path), s, seed, 1, {}) for s, v in roles.items()}
    del m0
    t0 = time.time()
    res = local.play(S, cfg, players, render=True, plugin=path, every=EVERY)
    ff = res["final_fields"]
    npc = next(s for s, v in roles.items() if v == "npc")
    sc = res["scores"]
    other = next(s for s in sc if s != npc)
    serves = [x for x in ff.get("serves") or [] if x.get("server") == ("A" if npc == "A" else "B")]
    return {"vs": vs, "seed": seed, "first": cfg.first, "finished": res["finished"], "npc_won": res["winner"] == npc,
            "points": [sc[npc], sc[other]], "k": res["k"], "wall_s": round(time.time() - t0),
            "npc_serves": [x.get("verdict") or "?" for x in serves],
            "npc_serve_codes": [x.get("code") for x in serves if x.get("verdict") != "good"],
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
        won = sum(r["npc_won"] for r in rows)
        pts = [sum(r["points"][0] for r in rows), sum(r["points"][1] for r in rows)]
        sv = [v for r in rows for v in r["npc_serves"]]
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
        print(json.dumps({k: r[k] for k in ("vs", "seed", "npc_won", "points", "npc_serves", "wall_s")}), flush=True)
    report([out])
