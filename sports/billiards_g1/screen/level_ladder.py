"""The opponent ladder of format eightball (the unified level rule, 11-06): the official levels against each other and
the truth reference against each level, one rack per call, in process (no services), in the repository's layout.

    python3 sports/billiards_g1/screen/level_ladder.py duel --a LA --b LB --seed S --breaker P --out FILE
        level LA as player 0 against level LB as player 1 on the rack of seed S, player P (0 / 1) breaking. Each player
        decides exactly as the scripted opponent decides its turns in a match (eightball.Match.decide, written here for
        either player): its view (a peer's four looks with the players' head camera and the platform's detector; the
        privileged level's true table, its trial strokes and its reading of the other player's aim errors), its
        re-decisions after strokes the platform cannot play, its draws (numpy default_rng([seed, 104729, k]) at shot
        k); both stroke through the platform's skill (plugin.OpponentProgram's strokes) with the table's execution
        scatter (eightball.scatter) on top. Run both breakers of a seed for a paired comparison.
    python3 sports/billiards_g1/screen/level_ladder.py ref --level L --seed S --out FILE [--variant reference_truth]
        the truth reference (screen/hooks.py's variant, stage 5's reference check) against level L, format eightball,
        the seed's coin toss breaking (turn_play.py's loop in the repository's layout)
    python3 sports/billiards_g1/screen/level_ladder.py summary FILE...
        wins with Wilson 95 % intervals per pair (a draw at the shot limit counts half), ball shares

The practice player against each level: screen/practice_player_strength.py --pp-vs L<k>. Each call appends one JSON
line to FILE. In the sport's image (pooltool, MuJoCo, osmesa) with the repository at its own path."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT_DIR))
for d in (ROOT, os.path.join(ROOT, "framework"), SPORT_DIR, HERE):
    if d not in sys.path:
        sys.path.insert(0, d)

PLUGIN = os.path.join(SPORT_DIR, "plugin.py")


def _kit_on_path() -> None:
    """The sport's code imports the shared kit as `kit` (sports/_kit, mounted as kit/ in the simulator): a link to it
    in a temporary directory on sys.path when the repository's layout has no `kit` package."""
    try:
        import kit  # noqa: F401
        return
    except ImportError:
        pass
    import tempfile
    t = tempfile.mkdtemp(prefix="kitlink-")
    os.symlink(os.path.join(ROOT, "sports", "_kit"), os.path.join(t, "kit"))
    sys.path.insert(0, t)


_kit_on_path()


def _plugin_module():
    from core.episode import load_plugin
    sport = load_plugin(PLUGIN)                      # sets eightball's hooks (REACH, PERCEIVE, V_RANGE, the table)
    return sport, type(sport).build.__globals__


def decide(g, p: int, level: int, seed: int, read, playable) -> dict:
    """eightball.Match.turn_decision + decide for player p (the match has them for player 1 only)."""
    import numpy as np
    import eightball_opponent as O
    lv = O.LEVELS[level]
    privileged = bool(lv.get("privileged"))
    view = O.view_of(g, level)
    rng = np.random.default_rng([seed, 104729, g.k])
    O.REFUSED.clear()
    try:
        for i in range(O.REDECIDE + 1):
            d = O.opponent_decision(view, p, level, rng, read)
            if view is not g:
                d = legal(g, p, dict(d, view=dict(view.pos)))
            elif privileged:
                d = dict(d, rehearse=lv.get("rehearse", True))
            if privileged or i == O.REDECIDE:
                return d
            seen = dict(d["view"]) if "view" in d else g.table_for(d)
            placed = g.placement(d)
            if placed is not None:
                seen["cue"] = (float(placed[0]), float(placed[1]))
            if "cue" not in seen or playable(p, seen, d) is None:
                return d
            O.REFUSED.append((seen["cue"], float(d["aim_deg"])))
    finally:
        O.REFUSED.clear()


def legal(g, p: int, d: dict) -> dict:
    """eightball.Match.legal for player p."""
    if g.check(p, d) and "cue_xy" in d:
        d = {k: v for k, v in d.items() if k != "cue_xy"}
    if g.check(p, d) and d.get("call") not in (None, "safety"):
        d = dict(d, call="safety")
    return d


def shares(g) -> dict:
    def left(q):
        return len(g.left_in_group(q)) if g.group[q] else 7

    def done(q):
        return (7 - left(q)) + (1 if g.done and g.winner == q else 0)
    a, b = done(0), done(1)
    return {"left": [left(0), left(1)], "share0": round(a / (a + b), 4) if a + b else 0.5}


def duel(la: int, lb: int, seed: int, breaker: int) -> dict:
    sport, mod = _plugin_module()
    import eightball as E8
    import eightball_opponent as O
    prog = mod["OpponentProgram"]()
    g = E8.Game(seed, breaker)
    g.execute = prog.execute
    levels = {0: la, 1: lb}
    reads = {p: ([] if O.LEVELS[levels[p]].get("privileged") else None) for p in (0, 1)}
    t = {0: 0.0, 1: 0.0}
    while not g.done:
        p = g.turn
        t0 = time.time()
        dec = decide(g, p, levels[p], seed, reads[p], prog.playable)
        table = g.table_for(dec)
        rec = g.shoot(p, dec)
        t[p] += time.time() - t0
        q = 1 - p
        if reads[q] is not None:                        # the privileged level reads the other player's aim error
            e = O.read_error(table, rec)
            if e is not None:
                reads[q].append(e)
    return {"mode": "duel", "a": la, "b": lb, "seed": seed, "breaker": breaker, "winner": g.winner,
            "result": g.result, "shots": dict(g.n_shots), "fouls": [sum(1 for s in g.shots if s["player"] == q
                                                                       and s.get("foul")) for q in (0, 1)],
            "decide_s": [round(t[0], 1), round(t[1], 1)], **shares(g)}


def ref(level: int, seed: int, variant: str) -> dict:
    sport, mod = _plugin_module()
    import hooks as H
    from core import local
    from core import spec as spec_mod
    from core.sport import FINISHED, MatchConfig, Refused, parse_action
    cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=seed, first="A",
                      action_level="low", level=level)
    m = sport.build(cfg)
    layer = sport.action_layer("low")
    seat = "A"
    player = H.make_player(variant, local.seat_spec(sport, cfg, seat, plugin=PLUGIN), seat, seed, 0, {})
    views = local.Views(sport, cfg, m, spec_mod.load(PLUGIN), bool(H.wants_images(player, m, seat)), PLUGIN)
    refused = acts = 0
    while m.phase().state != FINISHED:
        v = views.view(seat, {"phase": "play", "turn": "you", "your_turn": True, "done": False})
        H.augment_view(v, m, seat, player)
        try:
            cmd = parse_action(layer, seat, player.act(v), m, {"clock_left_s": {seat: 3600.0}})
        except Refused:
            refused += 1
            if refused > local.MAX_REFUSED:
                raise
            continue
        m.apply(seat, layer.lower(seat, cmd, None, m)[0])
        acts += 1
    g = m.g
    return {"mode": "ref", "variant": variant, "level": level, "seed": seed, "breaker": g.breaker,
            "winner": g.winner, "result": g.result, "shots": dict(g.n_shots), "refused": refused, **shares(g)}


def wilson(k: float, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def summary(paths) -> list:
    rows = [json.loads(x) for p in paths for x in open(p) if x.strip()]
    groups: dict = {}
    for r in rows:
        if r.get("error"):
            key = ("error", r.get("mode"))
        elif r["mode"] == "duel":
            hi, lo = max(r["a"], r["b"]), min(r["a"], r["b"])
            key = ("duel", hi, lo)
        else:
            key = ("ref", r["level"])
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if key[0] == "error":
            out.append({"errors": len(rs), "mode": key[1]})
            continue
        if key[0] == "duel":
            hi = key[1]
            w = sum(1.0 if r["winner"] is not None and (r["a"] if r["winner"] == 0 else r["b"]) == hi else
                    0.5 if r["winner"] is None else 0.0 for r in rs)
            sh = [r["share0"] if r["a"] == hi else 1 - r["share0"] for r in rs]
            brk = sum(1 for r in rs if (r["a"] if r["breaker"] == 0 else r["b"]) == hi)
            out.append({"pair": f"L{hi} v L{key[2]}", "n": len(rs), "higher_wins": w, "rate": round(w / len(rs), 3),
                        "wilson95": wilson(w, len(rs)), "higher_breaks": brk,
                        "higher_ball_share": round(sum(sh) / len(sh), 3),
                        "draws": sum(1 for r in rs if r["winner"] is None)})
        else:
            w = sum(1.0 if r["winner"] == 0 else 0.5 if r["winner"] is None else 0.0 for r in rs)
            out.append({"ref_vs": f"L{key[1]}", "n": len(rs), "ref_wins": w, "rate": round(w / len(rs), 3),
                        "wilson95": wilson(w, len(rs)),
                        "ref_ball_share": round(sum(r["share0"] for r in rs) / len(rs), 3)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("duel")
    d.add_argument("--a", type=int, required=True)
    d.add_argument("--b", type=int, required=True)
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--breaker", type=int, choices=[0, 1], required=True)
    d.add_argument("--out", required=True)
    r = sub.add_parser("ref")
    r.add_argument("--level", type=int, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--variant", default="reference_truth")
    r.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.cmd == "summary":
        for line in summary(a.files):
            print(json.dumps(line))
        return
    t0 = time.time()
    try:
        row = duel(a.a, a.b, a.seed, a.breaker) if a.cmd == "duel" else ref(a.level, a.seed, a.variant)
    except Exception as e:  # noqa: BLE001  (one rack's crash is recorded)
        import traceback
        traceback.print_exc()
        row = {"mode": a.cmd, "seed": a.seed, "error": repr(e)[:400],
               **({"a": a.a, "b": a.b, "breaker": a.breaker} if a.cmd == "duel" else {"level": a.level})}
    row["wall_s"] = round(time.time() - t0, 1)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
