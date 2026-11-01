"""World-level matches between scripted teams (no cameras drawn, the true world): the opponent ladder's screening
(L1-L3: the official levels, on the camera observation model coach.CamView since soccer-rc-2; "1t"-"3t" the same
plans on the true state, the retired levels of soccer-rc-1; "reference" the truth reference). Team A plays `--a`, team B `--b`.

    python3 screen/ladder.py --a 1 --b 1t --seed 1 [--first A] [--half-s 600] [--gait-a nat|v1] [--gait-b nat|v1] [--json OUT]
(--gait-*: the team's walking skill; default soccer.SCRIPTED_GAIT for L1-L3, v1 for the others)
Run in the simulator image from the sport directory (PYTHONPATH=.:<repo>). Prints one JSON line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPORT_DIR = os.path.dirname(HERE)
for p in (SPORT_DIR, os.path.dirname(os.path.dirname(SPORT_DIR))):
    if p not in sys.path:
        sys.path.insert(0, p)


def cam_latency(given=None) -> int:
    """The players' camera latency (sport.toml [observation] latency_steps), or the one given."""
    if given is not None:
        return int(given)
    import tomllib
    with open(os.path.join(SPORT_DIR, "sport.toml"), "rb") as f:
        return int(tomllib.load(f)["observation"]["latency_steps"])


def level(x):
    return int(x) if x.isdigit() else x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--first", default="A")
    ap.add_argument("--half-s", type=float, default=None)
    ap.add_argument("--gait-a", default=None)
    ap.add_argument("--gait-b", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--latency", type=int, default=None,
                    help="the scripted teams' camera latency in steps (default: the players', sport.toml [observation] "
                         "latency_steps, as core/parity.py gives it in a match; soccer-rc-10: 2)")
    ap.add_argument("--remote-b", action="store_true",
                    help="core 0.5.6 (SCRIPTSEAT): team B decides as a platform seat does: coach.CoachProgram fed "
                         "coach.snapshot() after every step (the world does not ask its coach), its commands applied "
                         "at the next boundary (or --seat-latency steps later); with latency 0 the match is the inline "
                         "one bit for bit")
    ap.add_argument("--seat-latency", default=None,
                    help="with --remote-b: the steps from an observation to its reply's receipt, a distribution "
                         "'0:0.9,1:0.1' drawn per reply from the seed (the platform seat's measured receipt steps at x1)")
    a = ap.parse_args(argv)
    if a.half_s:
        os.environ["SOCCER_HALF_S"] = str(a.half_s)
    import soccer as S
    t0 = time.time()
    lv = {"A": level(a.a), "B": level(a.b)}
    dflt = {t: S.SCRIPTED_GAIT if lv[t] in S.SCRIPTED_LEVELS else "v1" for t in "AB"}
    gait = {"A": a.gait_a or dflt["A"], "B": a.gait_b or dflt["B"]}
    w = S.World(seed=a.seed, first_kickoff=a.first, scripted=lv,
                nat_gait={t: "own" for t, g in gait.items() if g == "nat"}, remote=("B",) if a.remote_b else ())
    lat = cam_latency(a.latency)
    for c in w.coaches.values():                 # the levels see what a player sees, as late (core/parity.py)
        c.cam_latency = lat
    import hashlib
    cmd_h = hashlib.sha256()
    prog = held = dist = rng = None
    if a.remote_b:
        import numpy as np
        import coach as C
        prog = C.CoachProgram("B", lv["B"], lat)
        held = []                                # [receipt step, seq, robot, cmd]
        if a.seat_latency:
            dist = [(int(x.split(":")[0]), float(x.split(":")[1])) for x in a.seat_latency.split(",")]
            rng = np.random.default_rng([a.seed, 5150])
    seq = 0
    n_cmd = [0]
    _set = w._set_prog

    def _rec(name, cmd):                         # team B's commands as they take effect (step, robot, command)
        if name[0] == "B":
            n_cmd[0] += 1
            cmd_h.update(json.dumps([w.k, name, cmd], sort_keys=True, default=float).encode())
        return _set(name, cmd)
    w._set_prog = _rec
    while not w.done:
        if w.stopped:
            w.resume()
            held = [] if held is not None else None       # a reply for an ended unit is dropped (core/platform_seat)
            continue
        if prog is not None:                     # the platform seat: observe step k, reply received at k + lag
            got = prog.decide({"k": w.k, "unit": 0, "obs": C.snapshot(w, "B", w.coaches["B"].lv["every"])})
            if got["commands"]:
                lag = 0
                if dist is not None:
                    u, acc = float(rng.random()), 0.0
                    for v, pv in dist:
                        acc += pv
                        if u < acc:
                            lag = v
                            break
                for c in got["commands"]:
                    seq += 1
                    held.append([w.k + lag, seq, c["robot"], c["cmd"]])
            due = sorted((x for x in held if x[0] <= w.k), key=lambda x: (x[0], x[1]))
            held = [x for x in held if x[0] > w.k]
            for _e, _s, r, c in due:
                w._set_prog(r, c)
        w.advance()
    st = w.stats
    out = {"a": a.a, "b": a.b, "seed": a.seed, "first": a.first, "scores": dict(w.score), "winner": w.winner,
           "end": w.end_reason, "pso": w.pso_score() if w.pso else None, "k": w.k,
           "falls": {t: sum(int(v.get("falls", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "penalties": {t: sum(int(v.get("penalties", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "touches": {t: sum(int(v.get("touches", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "kicks": {t: sum(int(v.get("kicks", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "kicks_cancelled": {t: sum(int(v.get("kicks_cancelled", 0)) for r, v in st.items() if r[0] == t) for t in "AB"},
           "gait": gait, "latency_steps": lat, "wall_s": round(time.time() - t0, 1),
           "state_sha": w.state_sha(), "b_cmds": n_cmd[0], "b_cmd_sha": cmd_h.hexdigest(), "remote_b": bool(a.remote_b), "seat_latency": a.seat_latency}
    print(json.dumps(out), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f)
    return out


if __name__ == "__main__":
    main()
