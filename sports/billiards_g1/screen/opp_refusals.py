"""The scripted opponent's refused strokes (screening; not in the simulator): one eightball match of the reference
(seat A, the low level) against a level, with every stroke the platform refuses the opponent recorded. A refusal is
the platform's stroke skill finding no stroke for the opponent's decision (plugin.BilliardsMatch.execute: no bridge
plans it: skill.Infeasible), which the shot then fouls on the shot clock (WPA 3.14); since the re-decision
(eightball.Match.decide) a peer first re-decides without the refused stroke (`redecided`).

  python3 sports/billiards_g1/screen/opp_refusals.py LEVEL SEED OUT.json      (the sport's image, repo root)

OUT.json: {"level", "seed", "result", "opponent_shots", "refusal_fouls", "redecided", "refusals": [{"k", "why", "aim",
"speed", "call", "placed", "reach", "final"}], "opponent_s": {"mean", "max"} (wall seconds per opponent shot)}.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "sports" / "billiards_g1"), str(REPO / "framework"), str(REPO)]
try:
    import kit  # noqa: F401  (the simulator's copy of sports/_kit)
except ImportError:                                 # the repository: sports/_kit as `kit`
    _k = tempfile.mkdtemp()
    os.symlink(REPO / "sports" / "_kit", os.path.join(_k, "kit"))
    sys.path.insert(0, _k)

from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(REPO / "sports" / "billiards_g1" / "plugin.py")
SPORT = load_plugin(PLUGIN)
G = type(SPORT).build.__globals__
import eightball as E8  # noqa: E402
import skill  # noqa: E402

LOG: list = []
SHOTS: list = []
TIMES: list = []


def _record(match, p, pos, dec, st, final):
    if p != 1 or "rehearse" in dec:
        return
    seen = dec.get("view") or pos
    cue = seen.get("cue")
    if final:
        SHOTS.append(match.g.k)
    if st.get("infeasible") is not None:
        LOG.append({"k": match.g.k, "why": str(st["infeasible"])[:160], "aim": round(dec["aim_deg"], 3),
                    "speed": round(dec["speed"], 3), "call": dec.get("call"), "placed": "cue_xy" in dec,
                    "reach": None if cue is None else bool(skill.reachable(cue, dec["aim_deg"], seen)),
                    "final": final})


def main(level: int, seed: int, out: Path) -> None:
    M = G["BilliardsMatch"]
    execute = M.execute

    def logged_execute(self, p, pos, dec):
        st = execute(self, p, pos, dec)
        _record(self, p, pos, dec, st, True)
        return st
    M.execute = logged_execute
    check = getattr(M, "playable", None)               # the re-decision's check (after billiards_g1-3's fix)
    if check is not None:
        def logged_check(self, p, pos, dec):
            why = check(self, p, pos, dec)
            if why is not None:
                _record(self, p, pos, dec, {"infeasible": why}, False)
            return why
        M.playable = logged_check
    follow = E8.Match.follow

    def timed_follow(self):
        t, n = time.perf_counter(), len(SHOTS)
        recs = follow(self)
        if len(SHOTS) > n:
            TIMES.extend([(time.perf_counter() - t) / (len(SHOTS) - n)] * (len(SHOTS) - n))
        return recs
    E8.Match.follow = timed_follow
    cfg = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=seed, first="A",
                      action_level="low", level=level)
    players = local.make_players(SPORT, cfg, {"A": "reference"}, plugin=PLUGIN)
    t = time.time()
    res = local.play(SPORT, cfg, players, render=True, plugin=PLUGIN)
    ff = res["final_fields"]
    fouls = [r for r in LOG if r["final"]]
    row = {"level": level, "seed": seed, "result": ff["result"], "winner": res.get("winner"),
           "opponent_shots": len(SHOTS), "refusal_fouls": len(fouls),
           "redecided": sum(1 for r in LOG if not r["final"]), "refusals": LOG,
           "opponent_s": {"mean": round(sum(TIMES) / max(len(TIMES), 1), 2), "max": round(max(TIMES, default=0.0), 2)},
           "match_s": round(time.time() - t, 1)}
    out.write_text(json.dumps(row, indent=1) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k != "refusals"}))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
