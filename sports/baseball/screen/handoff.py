"""The official opponent's leg hand-offs to its walker (g1team.Players.legs_to_walker: the open-control arbiter's walk,
a player's path, once the robot is steady; HANDOFF_*), measured in matches.

    python3 sports/baseball/screen/handoff.py LEVEL SEED STEPS OUT.json [off]

The truth reference (seat A, the high level) against LEVEL for STEPS control steps; `off`: every hand-off at once
(no steadiness condition). OUT.json: each gated hand-off (robot, step asked, steps waited, timed out, the pelvis tilt
and turn rate when asked), the opponent's falls (robot, step, steps since its last hand-off), the runner's standing
posture (pelvis tilt and turn rate every 10 steps of a robot whose legs walk a command under 0.05), and the opponent's
batter-runners (steps from the contact to the legs walking, to 0.5 m from the box, to first base reached).
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "framework")]
from core.episode import load_plugin  # noqa: E402

load_plugin(str(SPORT / "plugin.py"))
import numpy as np  # noqa: E402

import builtin_players as BP  # noqa: E402
import g1team  # noqa: E402
import plugin as P  # noqa: E402
import reference_check as RC  # noqa: E402
from core import local  # noqa: E402
from core.sport import MatchConfig  # noqa: E402


def run(level: int, seed: int, steps: int, off: bool = False) -> dict:
    if off:
        g1team.HANDOFF_TILT = g1team.HANDOFF_OMEGA = math.inf
        g1team.HANDOFF_STEPS = 0
    cfg = MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, action_level="high", level=level)
    out = {"falls": [], "standing": [], "batter_runners": [], "level": level, "seed": seed, "off": off}
    rec = RC._Recorded(P.SPORT)

    class Probe:
        def __getattr__(self, name):
            return getattr(rec, name)

        def build(self, cfg):
            m = rec.build(cfg)
            step = m.step
            state = {"fell": set(), "br": None, "last": {}}

            def probed():
                ev = step()
                W, T, opp = m.W, m.W.team, m.scripted.side
                for h in T.handoff_log[len(state["last"].get("log", [])):]:
                    state["last"][h[0]] = h[1] + h[2]
                state["last"]["log"] = list(T.handoff_log)
                mine = set(m.on_field(opp).values())
                for i in set(W.fell) - state["fell"]:
                    if i in mine:
                        k0 = state["last"].get(i)
                        out["falls"].append([i, m.k, None if k0 is None else m.k - k0])
                state["fell"] = set(W.fell)
                if m.k % 10 == 0:
                    for i in mine:
                        a = T.arbs[i]
                        if a.owner["legs"] == "walk" and np.abs(a.cmd).max() < 0.05 and i not in W.fell:
                            out["standing"].append([round(v, 3) for v in T.steadiness(i)])
                br = state["br"]
                log = m.game.log
                for d in log[state.get("n_log", 0):]:          # a new batter-runner of the opponent's: its run
                    if d["kind"] == "batter_runner" and m.batting() == opp and d["who"] in m.slots:
                        s = m.slots[d["who"]]
                        state["br"] = br = {"rid": d["who"], "slot": s, "k0": m.k, "xy": T.pos(s), "walk": None,
                                            "move": None, "first": None, "unit": m.n_unit}
                state["n_log"] = len(log)
                if br is not None:
                    s = br["slot"]
                    r = next((r for r in m.game.runners() if r["rid"] == br["rid"]), None)
                    if br["walk"] is None and T.arbs[s].owner["legs"] == "walk":
                        br["walk"] = m.k - br["k0"]
                    if br["move"] is None and math.dist(T.pos(s), br["xy"]) > 0.5:
                        br["move"] = m.k - br["k0"]
                    if r is not None and r["base"] >= 1 and br["first"] is None:
                        br["first"] = m.k - br["k0"]
                    if br["first"] is not None or r is None or m.n_unit != br["unit"]:
                        out["batter_runners"].append({k: br[k] for k in ("k0", "walk", "move", "first")} |
                                                     {"out": r is None and br["first"] is None})
                        state["br"] = None
                return ev
            m.step = probed
            return m

    plugin = P.HERE + "/plugin.py"
    spec = local.seat_spec(P.SPORT, cfg, "A", plugin=plugin)
    ref = BP.Reference(spec, "A", seed, eye=RC.TruthEye(lambda: rec.match.W.ball_pos()))
    r = local.play(Probe(), cfg, {"A": ref}, render=False, plugin=plugin, max_steps=steps)
    out["handoffs"] = [list(h) for h in rec.match.W.team.handoff_log]
    out["k"], out["scores"] = r["k"], r["scores"]
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    res = run(int(a[0]), int(a[1]), int(a[2]), len(a) > 4 and a[4] == "off")
    Path(a[3]).write_text(json.dumps(res))
    h = np.array([x[2] for x in res["handoffs"]]) if res["handoffs"] else np.zeros(0)
    print(len(res["handoffs"]), "hand-offs, waited p50/max", (np.median(h) if len(h) else None),
          (h.max() if len(h) else None), "falls", len(res["falls"]), "batter-runners", res["batter_runners"][:5])
