"""tennis_g1's level calibration (screen/: not part of a task's simulator): in-process games of tennis_g1 (format duel world, the sport's own referee) between two trained players
(sports/tennis_g1/trained/g1player.py) at a SEAT's timing: every 2 control steps each robot decides on the
observation a seat would get at that step (Match.observe: state latency 0) and the camera frames a seat's observe
delivers then (the newest taken camera_latency_steps = 6 before; frames drawn with the sport's own View, MuJoCo
EGL here), or (truth) the true ball; its commands take effect --latency control steps later (default: the trained
players' own timing since tennis_g1-6, sim/platform_side.py LEVELS delay_steps = 2 and builtin_players.TrainedReference
.DELAY_STEPS: their commands 2 steps after the state they answer, as fine-tuned; 0 = the platform's rule without a wall
clock, e = r + L with L = 0); the ball each plays is flown on --lead steps (default: the levels' ball_lead_steps = 2,
the effect step; a player spec's lead=N overrides it).

    MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 python -B sports/tennis_g1/screen/duel.py --A cam:rally_c3 --B cam:rally_c1 \
        --points 20 --seed 21 --out OUT.json        (then: python3 sports/tennis_g1/screen/levels.py record OUT.json ...)
      player spec: (cam|truth):<rally weights id>[:serve weights id][:lead=N][:aim=P][:noise=S]   (lead: the ball flown on N
      steps, default --lead; aim / noise: a level's style, trained/g1player.Player aim_corner_p / ball_noise_m)
The output has the B9 driver's shape (tests/b9.py game_numbers reads it) plus per-point winners by robot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

SPORT = Path(__file__).resolve().parents[1]
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(SPORT), str(SPORT / "sim"), str(SPORT / "trained"), str(SPORT / "seat" / "lib")]

import numpy as np  # noqa: E402
import mujoco as mj  # noqa: E402

import plugin as P  # noqa: E402
import g1world as GW  # noqa: E402
import referee as RF  # noqa: E402
import g1player as GP  # noqa: E402
import g1_robot_sim as RS  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

CAM_LAT = int(P.DECL["observation"]["latency_steps"])
D = 0                                               # the decision -> effect steps (set by --latency; core 0.5.0: no D)
LEAD = 0                                            # the ball flown on (set by --lead: the levels' ball_lead_steps)


def parse_player(s):
    parts = s.split(":")
    mode, rally = parts[0], parts[1]
    serve, lead = "serve_s1c2", LEAD                # the ball flown on LEAD steps (the levels': to the effect step)
    style: dict = {}
    for x in parts[2:]:
        if x.startswith("lead="):
            lead = int(x[5:])
        elif x.startswith("aim="):
            style["aim_corner_p"] = float(x[4:])
        elif x.startswith("noise="):
            style["ball_noise_m"] = float(x[6:])
        elif x:
            serve = x
    return dict(mode=mode, rally=rally, serve=serve, lead=lead, spec=s, style=style)


def run(a):
    global D, LEAD
    D, LEAD = int(a.latency), int(a.lead)
    specs = {"A": parse_player(a.A), "B": parse_player(a.B)}
    kin = GP.Kin(mj.MjModel.from_xml_string(RS.robot_xml()))
    views = {s: P.View(s) for s in ("A", "B") if specs[s]["mode"] == "cam"}
    points, games, first = [], 0, "A" if a.seed % 2 else "B"
    diag = {s: {"none": 0, "dp": [], "dv": []} for s in ("A", "B")}
    t0w = time.time()
    while len(points) < a.points:
        first = "B" if first == "A" else "A"
        cfg = MatchConfig(sport="tennis_g1", format="duel", seats=("A", "B"), seed=a.seed + games, first=first,
                          action_level="low")
        m = P.TennisG1(cfg)
        g = m.g
        games += 1
        spec = P.SPORT.spec(cfg, "A", m)
        pl = {s: GP.Player(spec, rally=specs[s]["rally"], serve=specs[s]["serve"], seed=a.seed * 10 + games
                           + (0 if s == "A" else 5), kin=kin, ball_lead_steps=specs[s]["lead"], **specs[s]["style"])
              for s in ("A", "B")}
        due: list = []                                      # (effect step, seat, cmd)
        track = {"ev": [], "self": {"A": 0.0, "B": 0.0}, "falls": {"A": 0, "B": 0}}
        seen = {s: set() for s in ("A", "B")}

        def hook():
            for s in ("A", "B"):
                track["self"][s] = max(track["self"][s], g.W.robots[s].f_self)
        g.W.substep_hook = hook
        orig_scan = g._scan

        def scan_log(events, orig_scan=orig_scan):
            for e in events:
                if e.get("kind") != "net_touch":
                    track["ev"].append({k: e.get(k) for k in ("kind", "side", "t", "x", "y", "z", "pos", "speed",
                                                              "racket_speed", "v_out", "spin_out") if k in e} |
                                       ({"v_in": float(np.linalg.norm(e["v_in"]))} if "v_in" in e else {}))
            return orig_scan(events)
        g._scan = scan_log
        n_pts0 = 0
        while not g.done and len(points) < a.points:
            k = g.k
            if k % 2 == 0:
                for s in ("A", "B"):
                    st = m.observe(s)
                    sp = specs[s]
                    frames, truth, parked = None, None, False
                    if sp["mode"] == "cam":
                        hist = [h for h in g.hist if h["k"] <= k - CAM_LAT]
                        if hist:
                            sel = [hist[max(0, len(hist) - 1 - b)] for b in reversed(RF.VIEW_BACK)]
                            frames = []
                            for h in sel:
                                if h["k"] in seen[s]:
                                    continue
                                seen[s].add(h["k"])
                                text = f"k={h['k']} t={(h['k'] - h['played_k']) * P.DT:.2f}s"
                                frames.append((h["k"], [views[s].tile(ci, h["qpos"], h["ball"], text)
                                                        for ci in range(len(P.CAMS))]))
                    else:
                        if g.W.b_mode == "parked":
                            parked = True
                        else:
                            p, v, _w = g.W.ball()
                            truth = (GW.own(s, p), GW.own(s, v))
                    for c in pl[s].decide(k, st, frames=frames, truth=truth, truth_parked=parked):
                        due.append((k + D, s, c))
                    if sp["mode"] == "cam" and g.W.b_mode == "live" and st.get("ball_state") == "coming to you":
                        p, v, _w = g.W.ball()
                        tp, tv = GW.own(s, p), GW.own(s, v)
                        e = pl[s].last_est
                        if e is None:
                            diag[s]["none"] += 1
                            diag[s].setdefault("none_tsp", []).append(round(float(st.get("t_since_played") or 0), 2))
                        else:
                            diag[s]["dp"].append(float(np.linalg.norm(e[0] - tp)))
                            diag[s]["dv"].append(float(np.linalg.norm(e[1] - tv)))
                            diag[s].setdefault("rows", []).append((float(st.get("t_since_played") or 0),
                                                                   diag[s]["dp"][-1], diag[s]["dv"][-1],
                                                                   float(tp[2]), float(tv[2]), float(tp[1])))
            now = [x for x in due if x[0] <= k]            # after this step's decisions: a command decided at k with
            due = [x for x in due if x[0] > k]             # latency 0 takes effect at k (before the step), as the core's
            for _e, s, c in now:
                if c["type"] == "toss":
                    g.toss(s, c["pos"], c["height"])
                else:
                    g.install(s, c)
            for s in ("A", "B"):
                if g.W.robots[s].fallen:
                    track["falls"][s] = 1
            npts = len(g.points)
            snap_self, snap_falls = dict(track["self"]), dict(track["falls"])
            g.step()
            if len(g.points) > npts:
                p = g.points[-1]
                due = []                                    # a point's queued commands never carry over
                sl = [x for x in g.serve_log if x.get("point") == p["point"] - 1]
                rec = dict(game=games, **{kk: p[kk] for kk in ("point", "winner", "loser", "how", "hits", "server",
                                                               "half", "let", "net_touches")},
                           serves=[dict(serve_no=x.get("serve_no"), half=x.get("half", p["half"]),
                                        verdict=x.get("verdict"), code=x.get("code"), why=x.get("why"))
                                   for x in sl],
                           falls=[s for s in ("A", "B") if p["robots"][s]["fallen"] or snap_falls[s]],
                           self_peak={s: round(max(snap_self[s], track["self"][s]), 1) for s in ("A", "B")},
                           serve_in=any(x.get("verdict") == "good" for x in sl), events=list(track["ev"]),
                           first=first)
                track.update(ev=[], self={"A": 0.0, "B": 0.0}, falls={"A": 0, "B": 0})
                for s in ("A", "B"):
                    seen[s] = {x for x in seen[s] if x > g.k - 40}
                points.append(rec)
                print(f"point {len(points):2d} g{games} srv {p['server']} win {p['winner']} hits {p['hits']:2d} "
                      f"{[(x.get('serve_no'), x.get('verdict'), x.get('code')) for x in sl]} | {p['how'][:70]} | "
                      f"falls {rec['falls']}", flush=True)
        print(f"game {games} over={g.done}: score {g.score} winner {getattr(g, 'winner', None)} "
              f"({getattr(g, 'decided_by', None)}) stats A {pl['A'].stats} B {pl['B'].stats}", flush=True)
        if g.done:
            gw = getattr(g, "winner", None)
            points[-1]["game_over"] = {"winner": gw, "score": dict(g.score), "decided_by": getattr(g, "decided_by", None),
                                       "level": bool(getattr(g, "level", False))}   # level: never a win
    serves = [s for p in points for s in p["serves"]]
    summ = dict(venue={kk: (list(v) if isinstance(v, tuple) else v) for kk, v in P.CO.V.items()},
                players=specs, program_latency_steps=D, camera_latency_steps=CAM_LAT, points=len(points),
                hits_per_point=float(np.mean([p["hits"] for p in points])),
                serves_total=len([s for s in serves if s["verdict"] in ("good", "fault")]),
                serves_good=len([s for s in serves if s["verdict"] == "good"]),
                lets=sum(1 for p in points if p["let"]), falls=sum(1 for p in points if p["falls"]),
                self_peak_max=max([max(p["self_peak"].values()) for p in points] or [0.0]),
                won={s: sum(1 for p in points if p["winner"] == s) for s in ("A", "B")},
                games=[p["game_over"] for p in points if p.get("game_over")],
                hows=dict(Counter(p["how"][:60] for p in points)), wall_s=round(time.time() - t0w, 1),
                ball_error={s: {"coming_decisions_without_estimate": diag[s]["none"],
                                "pos_m_p50_p90": [round(float(np.percentile(diag[s]["dp"], q)), 3) for q in (50, 90)]
                                if diag[s]["dp"] else None,
                                "vel_ms_p50_p90": [round(float(np.percentile(diag[s]["dv"], q)), 3) for q in (50, 90)]
                                if diag[s]["dv"] else None, "n": len(diag[s]["dp"]),
                                "none_t_since_played": dict(Counter(diag[s].get("none_tsp", [])))} for s in ("A", "B")})
    if os.environ.get("DIAG_ROWS"):
        Path(a.out + ".rows.json").write_text(json.dumps({s: diag[s].get("rows", []) for s in ("A", "B")}))
    Path(a.out).write_text(json.dumps(dict(args=vars(a), summary=summ, points=points), indent=1, default=float))
    print(json.dumps({k: v for k, v in summ.items() if k != "venue"}, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", required=True)
    ap.add_argument("--B", required=True)
    ap.add_argument("--points", type=int, default=20)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--out", required=True)
    import platform_side as PS
    ap.add_argument("--latency", type=int, default=PS.LEVELS[3]["delay_steps"],
                    help="steps from a decision to its effect (default: the trained players' own timing, 2; 0: the platform's no-clock rule)")
    ap.add_argument("--lead", type=int, default=PS.LEVELS[3]["ball_lead_steps"],
                    help="steps the ball is flown on past the decision (default: the levels' ball_lead_steps, 2)")
    run(ap.parse_args())
