"""The practice player's strength (sport.toml [devworld.practice_player] strength): the platform's reference program
(builtin_players "reference": camera-only, low level through its engineer library) plays seed after seed

  --vs practice_player   in the practice world (core/practice.py PracticeWorld, opponent practice_player, the practice
                         player in process: core/practice_player.py Local), the reference on seat A, who breaks
                         alternating with the seed (first: you on even seeds, opponent on odd)
  --vs L1                in the match (format eightball, level 1: the official scripted opponent), as a comparison

and writes one JSON line per game (seed, winner, shots, balls left, the practice player's faults and refusals). In
the sport's image (pooltool) with the repository at its own path and the seat's toolkit on PYTHONPATH (kit/, bodies/):

    python3 sports/billiards_g1/screen/practice_player_strength.py --vs practice_player --seeds 1-40 --out pp.jsonl
    python3 sports/billiards_g1/screen/practice_player_strength.py --vs L1 --seeds 1-40 --out l1.jsonl
    python3 sports/billiards_g1/screen/practice_player_strength.py --summary pp.jsonl l1.jsonl
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SPORT_DIR))
for d in (ROOT, os.path.join(ROOT, "framework"), SPORT_DIR, os.path.join(SPORT_DIR, "practice_player")):
    if d not in sys.path:
        sys.path.insert(0, d)

PLUGIN = os.path.join(SPORT_DIR, "plugin.py")
CLOCK = 3600.0


class PracticeViews:
    """core.local.Views's view() over a practice world's seat (builtin_players.observer() finds it as `views`)."""

    def __init__(self, w):
        self.w = w

    def view(self, seat, extra, query=None):
        o = self.w.observe_seat(seat, {} if query is None else {"query": query})
        return {"state": {**o["now"], **extra}, "observation": o["observation"]}


def _ranges(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def vs_practice_player(seed, spec_of):
    from core import practice, taskspec
    from core.sport import MatchConfig
    import builtin_players as bp
    os.environ["PRACTICE_PLAYER_LOCAL"] = "pp_player:Player"
    taskspec.reset()
    cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=seed, first="A",
                      action_level="low", level=1)
    w = practice.PracticeWorld(PLUGIN, cfg, "A", "practice_player", seed, first="you" if seed % 2 == 0 else "opponent")
    seat = "A"
    views = PracticeViews(w)                                  # noqa: F841  (builtin_players.observer() finds it)
    ref = bp.PLAYERS["reference"](spec_of(w.sport, cfg, seat), seat, seed)
    r, acts, refused = {}, 0, 0
    while not w.done if hasattr(w, "done") else True:
        if w.m.phase().state == "finished":
            break
        if w.on_turn != seat:                                # the practice player is down: ask again
            r = w.step({"acts": []})
            if r.get("done"):
                break
            if w.on_turn != seat and r["practice_player"]["faults"] > 20:
                break
            continue
        v = views.view(seat, {"phase": "play", "turn": "you", "your_turn": True, "done": False})
        r = w.step({"acts": [ref.act(v)]})
        acts += 1
        if r["results"] and "error" in r["results"][0]:
            refused += 1
            if refused > 20:
                break
        if r.get("done"):
            break
    g = w.m.g
    out = {"vs": "practice_player", "seed": seed, "first": "you" if seed % 2 == 0 else "opponent",
           "finished": bool(r.get("done")), "winner": (r.get("result") or {}).get("winner"),
           "scores": w.m.scores(), "shots": g.k, "reference_acts": acts, "reference_refused": refused,
           "practice_player": r.get("practice_player"),
           "pp_fouls": sum(1 for s in g.shots if s["player"] == 1 and s.get("foul")),
           "pp_shots": sum(1 for s in g.shots if s["player"] == 1),
           "pp_pots": sum(len(s.get("potted") or []) for s in g.shots if s["player"] == 1 and not s.get("foul"))}
    w.close()
    return out


def vs_level(seed, level, spec_of):
    from core.episode import load_plugin
    from core.sport import FINISHED, MatchConfig, parse_action
    from core import local
    from core import spec as spec_mod
    import builtin_players as bp
    sport = load_plugin(PLUGIN)
    cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=seed, first="A",
                      action_level="low", level=level)
    m = sport.build(cfg)
    layer = sport.action_layer("low")
    seat = "A"
    ref = bp.PLAYERS["reference"](spec_of(sport, cfg, seat), seat, seed)
    views = local.Views(sport, cfg, m, spec_mod.load(PLUGIN), True, PLUGIN)
    acts = refused = 0
    while m.phase().state != FINISHED:
        v = views.view(seat, {"phase": "play", "turn": "you", "your_turn": True, "done": False})
        try:
            cmd = parse_action(layer, seat, ref.act(v), m, {"clock_left_s": {seat: CLOCK}})
        except Exception:  # noqa: BLE001
            refused += 1
            if refused > 20:
                break
            continue
        m.apply(seat, layer.lower(seat, cmd, None, m)[0])
        acts += 1
    g = m.g
    return {"vs": f"L{level}", "seed": seed, "finished": m.phase().state == FINISHED,
            "winner": ("A" if g.winner == 0 else "OPPONENT") if m.phase().state == FINISHED else None,
            "scores": m.scores(), "shots": g.k, "reference_acts": acts, "reference_refused": refused}


def summary(paths):
    for p in paths:
        rows = [json.loads(x) for x in open(p) if x.strip()]
        done = [r for r in rows if r["finished"]]
        won = sum(1 for r in done if r["winner"] == "A")
        line = {"file": p, "games": len(rows), "finished": len(done), "reference_won": won,
                "reference_win_rate": round(won / max(1, len(done)), 3)}
        if rows and rows[0]["vs"] == "practice_player":
            pp = [r for r in rows if r.get("pp_shots")]
            line.update(pp_shots=sum(r["pp_shots"] for r in pp), pp_fouls=sum(r["pp_fouls"] for r in pp),
                        pp_pots=sum(r["pp_pots"] for r in pp),
                        pp_faults=sum((r.get("practice_player") or {}).get("faults", 0) for r in pp),
                        pp_refused=sum((r.get("practice_player") or {}).get("refused", 0) for r in pp))
        print(json.dumps(line))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vs", choices=["practice_player", "L1", "L2", "L3"])
    ap.add_argument("--seeds", default="1-40")
    ap.add_argument("--out")
    ap.add_argument("--summary", nargs="*")
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)
    from core import local
    spec_of = lambda sport, cfg, seat: local.seat_spec(sport, cfg, seat, plugin=PLUGIN)  # noqa: E731
    for seed in _ranges(a.seeds):
        t0 = time.time()
        try:
            row = vs_practice_player(seed, spec_of) if a.vs == "practice_player" else \
                vs_level(seed, int(a.vs[1:]), spec_of)
        except Exception as e:  # noqa: BLE001  (one game's crash is recorded, the next goes on)
            row = {"vs": a.vs, "seed": seed, "finished": False, "winner": None, "error": repr(e)[:400]}
        row["wall_s"] = round(time.time() - t0, 1)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
