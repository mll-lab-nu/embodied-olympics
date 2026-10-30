"""The practice player's strength check (sport.toml [devworld.practice_player] strength): in-process matches of the practice coach
(practice_player/coach.py) through the plugin's observation and action layer, as the practice service plays it (core/practice.py
pp_step: it observes every `every` = 5 control steps when it has no act in flight, its act takes effect at e = r + L
(core 0.5.0, L = 0 here: at once; --latency N simulates a program's own latency of N steps); the camera tiles drawn by the task's renderer from the plugin's scene, as a seat gets them).

  --opp L1 / L2 / L3   format match: the coach on seat A (blue) against the scripted team of that level (official
                       code, here only as the measuring opponent; the coach never imports it)
  --opp reference      format duel: the coach on seat B, the reference player (builtin_players, screen/hooks.py
                       "reference") on seat A at the same timing; the reference reads the truth (perception "truth",
                       as plugin.reference_match: no images drawn for it)
  --opp idle           format duel: the other team never moves (a check of the coach's own attack)
  --eyes truth         development only: the coach's perception replaced by the world's state of the camera frame
                       (40 ms old: what a perfect detector reads), no images drawn
  --half S             the halves' playing time (default 120 s); level after two halves: a draw here (no shoot-out)

    python3 sports/soccer_ssl/screen/practice_player_run.py --opp L1 --seed 1 [--half 120] [--eyes camera] [--out R.json]

Runs in the sport's image (mujoco) with the repository at the working directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(SPORT))
for p in (REPO, os.path.join(REPO, "framework"), SPORT, os.path.join(SPORT, "practice_player"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
PLUGIN = os.path.join(SPORT, "plugin.py")


class TruthEyes:
    """development only: the ball and the other team as the camera frame shows them (world frame), read from the
    world's recorded state VISION_DELAY steps ago."""

    def __init__(self, hist):
        self.hist = hist

    def see(self, obs, them_colour):
        fr = obs.get("_truth")
        if fr is None:
            return None, None
        return fr["ball"], fr[them_colour]


def record(m, hist, keep):
    w = m.w
    fr = {"ball": (float(w.ball.pos[0]), float(w.ball.pos[1])), "blue": [], "yellow": []}
    if float(w.ball.pos[2]) > 0.2:
        fr["ball"] = None
    for rid in w.ids:
        if w.on_field[rid]:
            p, _ = w.robot_pose(rid)
            fr[rid[0]].append((float(p[0]), float(p[1])))
    hist[w.k] = fr
    hist.pop(w.k - keep, None)


def run(opp, seed, half=120.0, eyes="camera", every=5, max_steps=None, first=None, log=False, log_every=1.0,
        division="A", latency=0):
    import numpy as np
    from core import local
    from core import spec as spec_mod
    from core.episode import load_plugin
    from core.sport import FINISHED, UNIT_OVER, MatchConfig, Refused, parse_action
    import coach as C
    for kv in (os.environ.get("PP_SET") or "").split(","):       # screening variants: NAME=VALUE of coach.py
        if "=" in kv:
            k, v = kv.split("=", 1)
            setattr(C, k, float(v))

    sport = load_plugin(PLUGIN)
    decl = spec_mod.load(PLUGIN)
    D = int(latency or 0)                    # a simulated program latency (control steps; the rule itself: e = r + L, L = 0)
    duel = not (opp.startswith("L") and opp[1:].isdigit())
    sfx = "" if division.upper() == "A" else "_b"
    if duel:
        seats, pp_seat, level, fmt = ("A", "B"), "B", None, "duel" + sfx
    else:
        seats, pp_seat, level, fmt = ("A",), "A", int(opp[1:]), "match" + sfx
    first = first or ("A" if seed % 2 else "B")
    cfg = MatchConfig(sport=sport.name, format=fmt, seats=seats, seed=int(seed), action_level="high", level=level,
                      first=first)
    m = sport.build(cfg)
    m.w.referee.half_s = float(half)
    layer = sport.action_layer("high")
    views = local.Views(sport, cfg, m, decl, eyes == "camera", PLUGIN)
    spec = local.seat_spec(sport, cfg, pp_seat, m, PLUGIN)
    spec["action"] = {"layer_delay_steps": 0}
    hist: dict = {}
    vd = int(m.w.vision_delay)
    players = {pp_seat: C.Coach(spec, pp_seat, seed, eyes=TruthEyes(hist) if eyes == "truth" else None)}
    if duel and opp != "idle":               # idle: the other team never moves (a check of the coach's attack)
        import hooks
        ospec = local.seat_spec(sport, cfg, "A", m, PLUGIN)
        players["A"] = hooks.make_player(opp, ospec, "A", seed, D, {})
    team_of = {s: m.team_of_seat(s) for s in seats}
    pp_team = team_of[pp_seat]
    pending: dict = {}
    zone = [0, 0, 0]
    perr: list = []
    perr_near: list = []
    kick_watch: list = []
    kicks = {"n": 0, "fwd": 0, "side": 0, "back": 0, "speed": 0.0}                          # the ball's third while running (practice player frame: own, middle, attacking)
    refused = {s: 0 for s in players}
    acts = {s: 0 for s in players}
    t0 = time.time()
    limit = int(max_steps or 10 ** 8)
    while m.phase().state != FINISHED and m.k < limit:
        if m.phase().state == UNIT_OVER:
            pending.clear()
            m.resume()
        if eyes == "truth":
            record(m, hist, vd + 3)
        for s in list(pending):
            if pending[s][0] <= m.k:
                _, cmd = pending.pop(s)
                low, _ = layer.lower(s, cmd, None, m)
                if "rejected" in (m.apply(s, low) or {}):
                    refused[s] += 1
        for s, pl in players.items():
            if s in pending or m.k % every:
                continue
            extra = {"phase": "running", "world": "running", "step": m.k, "t_sim": m.k * m.dt, "done": False}
            views.render = eyes == "camera" and s == pp_seat
            v = views.view(s, extra)
            if s == pp_seat and eyes == "truth":
                v["observation"] = {"_truth": hist.get(max(0, m.k - vd)) or hist[min(hist)]}
                (v["state"].get("vision") or {}).pop("packets", None)     # the truth, not SSL-Vision's detections
            if s != pp_seat:
                v["state"]["truth"] = m.w.truth_view(team_of[s])
            body = pl.act(v)
            if s == pp_seat and getattr(pl, "b", None) is not None and m.w.referee.state == "RUNNING":
                tb = m.w.truth_view(pp_team)["ball"]["pos"]          # the coach's ball now vs the truth now
                perr.append(math.hypot(pl.b[0] - tb[0], pl.b[1] - tb[1]))
                if any(math.hypot(r["pose"][0] - tb[0], r["pose"][1] - tb[1]) < 0.35
                       for r in m.w.truth_view(pp_team)["us"].values() if r["on_field"]):
                    perr_near.append(perr[-1])
                    if os.environ.get("PP_ERR_LOG") and perr[-1] > 0.08:
                        tv = m.w.truth_view(pp_team)["ball"]
                        print("ERR", round(m.k * m.dt, 2), round(perr[-1], 3), "est", [round(c, 3) for c in pl.b],
                              "true", [round(c, 3) for c in tv["pos"][:3]], "tv", [round(c, 2) for c in tv["vel"][:2]],
                              "bv", [round(c, 2) for c in pl.bv], "age", round(pl.last_cap - (pl.ball.t or 0), 3),
                              "lastcap_lag", round(m.k * m.dt - pl.last_cap, 3), flush=True)
            if log and os.environ.get("PP_BODY_AT") and abs(m.k * m.dt - float(os.environ["PP_BODY_AT"])) < 0.03 \
                    and s == pp_seat:
                print("BODY", json.dumps(body), flush=True)
            if body is None:
                continue
            acts[s] += 1
            try:
                cmd = parse_action(layer, s, body, m, {})
            except Refused as exc:
                refused[s] += 1
                if log:
                    print("refused", s, m.k, exc, json.dumps(body)[:300], flush=True)
                continue
            if D:
                pending[s] = (m.k + D, cmd)
            else:                                # e = r + L, L = 0: it takes effect at this boundary
                low, _ = layer.lower(s, cmd, None, m)
                if "rejected" in (m.apply(s, low) or {}):
                    refused[s] += 1
        if m.k % 10 == 0 and m.w.referee.state == "RUNNING":
            bx = float(m.w.ball.pos[0]) * m.w.sign(pp_team)
            zone[0 if bx < -2 else 1 if bx < 2 else 2] += 1
        n_ev, n_wev = len(m.w.referee.events), len(m.w.events)
        m.step()
        for e in m.w.events[n_wev:]:
            if e.get("type") == "robot_event" and e.get("event") == "kicked" and e.get("ball") and \
                    str(e.get("robot", "")).startswith(pp_team):
                kick_watch.append(m.k + 10)
        while kick_watch and kick_watch[0] <= m.k:
            kick_watch.pop(0)
            bv = m.w.ball.vel
            sp = math.hypot(float(bv[0]), float(bv[1]))
            vx = float(bv[0]) * m.w.sign(pp_team)
            kicks["n"] += 1
            kicks["fwd" if vx > 0.3 * sp else "back" if vx < -0.3 * sp else "side"] += 1
            kicks["speed"] += sp
        if log:
            for e in m.w.referee.events[n_ev:]:
                if e.get("type") not in ("BALL_IN_PLAY",):
                    extra = ""
                    rb = str(e.get("robot") or "")
                    if rb.startswith(pp_team):
                        c = players[pp_seat]
                        n = int(rb[len(pp_team):])
                        extra = f" role={'winner' if c.winner == n else c.slot_of.get(n)} sent={c.sent.get(n)}"
                    print(round(m.k * m.dt, 2), m.w.referee.state, {k: v for k, v in e.items() if k != "t"}, extra,
                          flush=True)
            for e in m.w.events[n_wev:]:
                if e.get("type") == "robot_event" and str(e.get("robot", "")).startswith(pp_team) and \
                        e.get("event") in ("kicked", "kick_expired", "kicker_not_ready"):
                    print(round(m.k * m.dt, 2), "  own", e.get("robot"), e.get("event"), e.get("ball"), flush=True)
            for rid in m.w.ids:
                if rid[0] == pp_team and m.w.on_field[rid] and os.environ.get("PP_SPEED_LOG"):
                    pv = m.w.robot_pose(rid)[1]
                    if math.hypot(pv[0], pv[1]) > 2.4 and m.k % 10 == 0:
                        c = players[pp_seat]
                        os_ = m.w.own_state(rid)
                        print(round(m.k * m.dt, 2), "FAST", rid, round(math.hypot(pv[0], pv[1]), 2), "sent",
                              c.sent.get(rid[1]), "target", os_.get("target"), "eta", os_.get("eta"),
                              "role", c.slot_of.get(rid[1]), c.winner, flush=True)
            if m.k % int(log_every / m.dt) == 0:
                c = players[pp_seat]
                tb = m.w.truth_view(pp_team)["ball"]["pos"]
                print(round(m.k * m.dt, 2), m.w.referee.state, "ball", [round(x, 2) for x in tb[:2]], "est",
                      [round(x, 2) for x in getattr(c, "b", (0, 0))], "dbg", getattr(c, "dbg", None), flush=True)
                bw = m.w.ball.pos
                near = {f"{rid[0][0]}{rid[1]}": [round(float(x), 3) for x in m.w.robot_pose(rid)[0]] for rid in m.w.ids
                        if m.w.on_field[rid] and math.hypot(m.w.robot_pose(rid)[0][0] - bw[0],
                                                            m.w.robot_pose(rid)[0][1] - bw[1]) < 0.35}
                if near:
                    print("      near ball (world)", [round(float(x), 3) for x in bw[:3]], near, flush=True)
    ref = m.w.referee
    other = "yellow" if pp_team == "blue" else "blue"
    cost = np.array(players[pp_seat].cost) * 1e3
    ev = ref.events
    plc = {t: {k: sum(1 for e in ev if e.get("type") == typ and e.get("team") == t)
               for k, typ in (("asked", "BALL_PLACEMENT"), ("ok", "PLACEMENT_SUCCEEDED"),
                              ("failed", "PLACEMENT_FAILED"))} for t in ("blue", "yellow")}
    fouls = {t: {} for t in ("blue", "yellow")}
    for e in ev:
        if e.get("foul") and e.get("team") in fouls:
            fouls[e["team"]][e["type"]] = fouls[e["team"]].get(e["type"], 0) + 1
    res = dict(opp=opp, seed=seed, format=fmt, half=half, eyes=eyes, first=first, pp_team=pp_team,
               score={"practice_player": ref.score[pp_team], "opp": ref.score[other]},
               goal_diff=ref.score[pp_team] - ref.score[other], stage=ref.stage, k=int(m.k),
               wall_s=round(time.time() - t0, 1),
               fouls={"practice_player": ref.fouls[pp_team], "opp": ref.fouls[other]},
               foul_types={"practice_player": fouls[pp_team], "opp": fouls[other]},
               cards={"practice_player": dict(ref.cards_given[pp_team]), "opp": dict(ref.cards_given[other])},
               placements={"practice_player": plc[pp_team], "opp": plc[other]},
               refused=refused, acts=acts, ball_thirds=[round(z / max(1, sum(zone)), 3) for z in zone],
               ball_err_m=dict(p50=round(float(np.median(perr)), 3), p90=round(float(np.percentile(perr, 90)), 3),
                               over_0_3=round(float(np.mean(np.array(perr) > 0.3)), 3),
                               near_p50=round(float(np.median(perr_near)), 3) if perr_near else None,
                               near_p90=round(float(np.percentile(perr_near, 90)), 3) if perr_near else None)
               if perr else None,
               pp_arms=dict(getattr(players[pp_seat], "stats", {})),
               pp_kicks=dict(kicks, speed=round(kicks["speed"] / max(1, kicks["n"]), 2)),
               pp_cost_ms=dict(n=int(len(cost)), mean=round(float(cost.mean()), 2) if len(cost) else None,
                                p50=round(float(np.median(cost)), 2) if len(cost) else None,
                                p95=round(float(np.percentile(cost, 95)), 2) if len(cost) else None,
                                max=round(float(cost.max()), 1) if len(cost) else None))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--opp", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--half", type=float, default=120.0)
    ap.add_argument("--eyes", default="camera", choices=("camera", "truth"))
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--first", default=None)
    ap.add_argument("--division", default="A", help="A (11 v 11) or B (5 v 5: formats match_b / duel_b)")
    ap.add_argument("--latency", type=int, default=0, help="a simulated program latency in control steps (default 0)")
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--log-every", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.opp, a.seed, a.half, a.eyes, a.every, a.max_steps, a.first, a.log, a.log_every, a.division,
              latency=a.latency)
    s = json.dumps(res, default=str)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(s)
    print(s, flush=True)


if __name__ == "__main__":
    main()
