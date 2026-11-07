"""The practice player's strength check (sport.toml [devworld.practice_player] strength): in-process matches of the
black-box practice player (practice_player/team.py) against the official scripted levels, the truth reference and the
camera reference players, with the practice service's act timing for the practice player (it observes every `every`
control steps and sends one act; a joint-level seat reads its state every step and its camera images every 5 steps,
delivered 5 steps late).

    python3 screen/practice_player_strength.py --pp strong --vs L3 --seed 1 [--half-s 300]

  --pp     tactic4 (PPTRAIN-HSL3 11-04: tactic.py with line B's champion tactic4.json on tactic3's gait), tactic3 (PPTRAIN-HSL3 11-03: tactic.py with the continual search's parameters tactic3.json on its gait
           loco_nat_pp3.npz), tactic2 (PPTRAIN-HSL2 11-02: tactic's plan with the continual league search's parameters, tactic2.json, on
           its own push-robust practice-world gait loco_nat_pp2.npz), tactic (PPTRAIN 11-02: the strong plan with team play and learned decision parameters, tactic.py /
           tactic.json, on the true state and the nat gait), strong (the default mode, soccer-rc-14: the truth reference's plan on the declared true state, its team on the
           scripted levels' nat gait, as the practice world builds it), strong_loco (screening only: the same plan on the
           skill layer's Loco gait), camera (the camera-only practice team, mode "camera", on Loco); strong_nat = strong
           (the name of the first strong-mode batch, measured before the practice world gave the gait)
  --vs     L1 .. L3         the official scripted level (in the world; the practice player is team A, match format;
                            soccer-rc-30: L1-L3 = the former L2-L4)
           tref             the truth reference (coach level "reference", in the world, on the skill layer's Loco gait)
           ecam             the Engineer camera reference JointCamCoach (team A, joint level; the practice player is
                            team B at the high level: the Engineer practice world)
           acam             the Athlete camera reference CamCoach (team A, high level, the skill library)
Run in the simulator image from the sport directory (PYTHONPATH=.:<repo>). Prints one JSON line.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
for p in (SPORT_DIR, os.path.dirname(os.path.dirname(SPORT_DIR)), os.path.join(SPORT_DIR, "practice_player")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pp", default="strong", choices=("strong", "strong_loco", "camera", "strong_nat", "tactic", "tactic2", "tactic3", "tactic4"))
    ap.add_argument("--vs", default="L3")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default=None, help="A | B (default: A on odd seeds, B on even)")
    ap.add_argument("--half-s", type=float, default=None)
    ap.add_argument("--every", type=int, default=None, help="the practice player's every (default sport.toml's)")
    ap.add_argument("--cam-every", type=int, default=5)
    ap.add_argument("--latency", type=int, default=5)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    nat = a.pp in ("strong", "strong_nat", "tactic", "tactic2", "tactic3", "tactic4")
    if a.half_s:
        os.environ["SOCCER_HALF_S"] = str(a.half_s)
    if a.vs == "tref":
        os.environ["SOCCER_SCRIPTED_GAIT"] = "v1"          # the truth reference on Loco (the skill layer's gait)
    first = a.first or ("A" if a.seed % 2 else "B")
    from core import spec as spec_mod
    from core.local import Views, seat_spec
    from core.observe import filter_fields
    from core.sport import FINISHED, UNIT_OVER, MatchConfig, Refused, parse_action
    import builtin_players as bp
    import plugin as P
    import team as pp_team

    sport = P.SPORT
    plugin_path = os.path.join(SPORT_DIR, "plugin.py")
    decl = spec_mod.load(plugin_path)
    every = a.every or int(decl["devworld"]["practice_player"]["every"])
    scripted = a.vs.startswith("L") or a.vs == "tref"
    if scripted:
        cfg = MatchConfig(sport="soccer_hsl", format="match", seats=("A",), seed=a.seed, first=first,
                          level=3 if a.vs == "tref" else int(a.vs[1:]), action_level="high")
        levels, pp_seat = {"A": "high"}, "A"
    else:
        low = a.vs == "ecam"
        cfg = MatchConfig(sport="soccer_hsl", format="duel", seats=("A", "B"), seed=a.seed, first=first,
                          action_level="low" if low else "high",
                          params={"practice": {"opponent": "practice_player", "seat": "A", "levels": {"B": "high"},
                                               "mode": a.pp if a.pp in ("tactic", "tactic2", "tactic3", "tactic4") else "strong" if nat else "camera" if a.pp == "camera" else "loco"}})
        levels, pp_seat = {"A": "low" if low else "high", "B": "high"}, "B"
    m = sport.build(cfg)
    if a.vs == "tref":                                     # the truth reference in the scripted team's place
        import coach
        import core.parity as parity
        m.w.coaches["B"] = c = coach.make_coach("B", "reference")
        m.w.scripted["B"] = "reference"
        c.link = parity.PlatformLink(parity.seat_timing(cfg, P.DECL), "B")
    import nat_gait as NG
    on_nat = all(isinstance(m.w.skl[r]["loco"], NG.NatSwitch) for r in m.w.rob if r[0] == pp_seat[0])
    if nat and not on_nat:                                 # the match format (team A): as the practice world builds B
        gv = P.PRACTICE_GAIT.get(a.pp)                     # tactic2: its own practice-world gait (PPTRAIN-HSL2)
        assert m.w.use_nat_gait(pp_seat[0], "own@" + gv if gv and P._has_nat_gait(gv) else "own"), "no nat gait for this body"
    assert nat == all(isinstance(m.w.skl[r]["loco"], NG.NatSwitch) for r in m.w.rob if r[0] == pp_seat[0])
    views = Views(sport, cfg, m, decl, True, plugin_path, None)
    layers = {s: sport.action_layer(lv) for s, lv in levels.items()}

    def spec_for(s):
        sp = seat_spec(sport, dataclasses.replace(cfg, action_level=levels[s]), s, m=m, plugin=plugin_path)
        if s == pp_seat:
            sp["practice_player"] = {"mode": "camera" if a.pp == "camera" else a.pp if a.pp in ("tactic", "tactic2", "tactic3", "tactic4") else "strong"}
        return json.loads(json.dumps(sp, default=float))

    players = {pp_seat: pp_team.Practice(spec_for(pp_seat), pp_seat, a.seed)}
    if not scripted:
        players["A"] = (bp.JointCamCoach if a.vs == "ecam" else bp.CamCoach)(spec_for("A"), "A", a.seed)
    pending = {s: [] for s in players}
    refused = {s: 0 for s in players}
    t0 = time.time()
    pp_wall = 0.0

    def apply(s, body):
        for one in body.get("acts", [body]):
            try:
                cmd = parse_action(layers[s], s, one, m, {})
            except Refused:
                refused[s] += 1
                continue
            low, _ = layers[s].lower(s, cmd, None, m)
            m.apply(s, low)

    while m.phase().state != FINISHED:
        if m.phase().state == UNIT_OVER:
            for s in players:
                pending[s].clear()
            m.resume()
            continue
        k = m.k
        for s, pl in players.items():
            core = {"phase": "running", "world": "running", "step": k, "t_sim": k * m.dt, "done": False}
            if s == pp_seat:
                if k % every:
                    continue
                if a.pp == "camera":
                    view = views.view(s, core)
                else:                                      # the declared true state needs no image
                    state, _ = filter_fields(m.observe(s), views.allowed)
                    view = {"state": {"seat": s, **core, **state}, "observation": {}}
                    view["state"]["referee"] = dict(view["state"]["referee"],
                                                    practice_truth=P.practice_player_truth(m.w, s[0]))
                w0 = time.time()
                body = pl.act(view)
                pp_wall += time.time() - w0
            elif levels[s] == "low":
                if k % a.cam_every == 0:
                    pending[s].append((k + a.latency, views.view(s, core)["observation"]))
                obs = {}
                while pending[s] and pending[s][0][0] <= k:
                    obs = pending[s].pop(0)[1]
                state, _ = filter_fields(m.observe(s), views.allowed)
                body = pl.act({"state": {"seat": s, **core, **state}, "observation": obs})
            elif k % a.cam_every == 0:
                body = pl.act(views.view(s, core))
            else:
                body = None
            if body is not None:
                apply(s, body)
        m.step()
    w = m.w
    st = w.stats
    pt = pp_seat[0]
    ot = "B" if pt == "A" else "A"
    out = {"pp": a.pp, "vs": a.vs, "seed": a.seed, "first": first, "half_s": float(os.environ.get("SOCCER_HALF_S", 600)),
           "every": every, "scores": dict(w.score), "pp_goals": w.score[pt], "opp_goals": w.score[ot],
           "pp_won": w.winner == pt, "opp_won": w.winner == ot, "winner": w.winner, "end": w.end_reason, "k": m.k,
           "pp_team": pt, "refused": refused, "wall_s": round(time.time() - t0, 1), "pp_wall_s": round(pp_wall, 2),
           "falls": {t: sum(int(v.get("falls", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "penalties": {t: sum(int(v.get("penalties", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "kicks": {t: sum(int(v.get("kicks", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "pp_stats": players[pp_seat].stats}
    print(json.dumps(out, default=str), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, default=str)
    return out


if __name__ == "__main__":
    main()
