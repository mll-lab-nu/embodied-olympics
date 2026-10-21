"""B9 for tabletennis_g1 (the feasibility gate: an upper-bound receiver under the real limits must return >= 90 % of
the legal serves): the upper-bound receiver of the G1 study (review-notes/screening/g1_tt_zh.md) replayed in THIS
sport's world and joint interface.

The receiver knows the serve's true flight (the tip state 30 ms after the server's strike) and holds the robust stroke
options of the study (contacts on the true flight whose paddle state returns the ball in the contact lab, robust >=
0.75, HITTER's blade velocity along the face normal); it tries them in the planner's order (rank: as little over the
table as possible, reachable base travel, not low over the table, the blade disc clear of the table) up to K per serve
and stance until one returns. Each try is a full play in g1world.World: the G1 standing still at the stance, the
learned striker (sim/striker.py) driving all 29 joints through the robot's joint interface (OpenArbiter, the striker's
own gains, targets saturated at the speed limits) at 50 Hz, its command taking effect DELAY control steps after the
state it read (the network's latency), the execution scatter of the table-tennis family on the racket command (1 cm,
1.5 deg, 5 %), the reflexes, the fall and self-collision physical. Strict (the Franka rule): a self-collision above
20 N or a fall anywhere in the play fails the try. Returned = after the blade contact the ball's next table contact is
on the server's half (nothing else first).

    python3 screen/b9.py SET.json OUT.json [part n]   env: STANCES (mid_c,left_c,right_c), K (4), DELAY (0), SCAT (1),
                                                        MIN_DEPTH (0: every serve; the summary reports each depth)
    python3 screen/b9.py --summary OUT_DIR             the rate per serve depth rule (best fixed stance, Wilson CI)
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parent / "sim"
REF = HERE.parent / "lowlevel" / "reference"
for _p in (SIM, REF):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STANCE = {"mid_c": (0.0, -1.52), "left_c": (-0.30, -1.52), "right_c": (0.30, -1.52),
          "mid": (0.0, -1.65), "left": (-0.30, -1.65), "right": (0.30, -1.65)}
K = int(os.environ.get("K", "4"))
DELAY = int(os.environ.get("DELAY", "0"))          # control steps from the state the striker read to its command
LEAD = 0.03                                         # the command 30 ms after the serve strike (the study's timeline)
STRICT = os.environ.get("STRICT", "1") == "1"
SELFCOL_N = 20.0
CLEAR = float(os.environ.get("CLEAR", "0.02"))
POLICY_EVERY = int(os.environ.get("POLICY_EVERY", "2"))   # control steps between the striker's commands (50 Hz)
END_Y = -1.37


def over_table(p):
    return p[1] > END_Y and abs(p[0]) < 0.7625


def rank(opts, stance, t_e, S):
    """The study's planner order (b9.py rank)."""
    st = np.asarray(stance, float)

    def cost(o):
        p = np.asarray(o["p"], float)
        T = o["t"] - t_e
        over = max(0.0, p[1] - (END_Y - 0.05))
        travel = float(np.linalg.norm(S.base_for(p, st) - st))
        low = max(0.0, 0.10 - p[2]) if p[1] > END_Y else 0.0
        nz = o["n"][2] / max(np.linalg.norm(o["n"]), 1e-9)
        clear = p[2] - 0.075 * math.sqrt(max(0.0, 1.0 - nz * nz)) if over_table(p) else 9.0
        return (o["robust"] < 0.75, clear < CLEAR, round(3.0 * over + max(0.0, travel - 0.45 * T) + 2.0 * low, 4))
    srt = sorted(opts, key=cost)
    out, seen = [], {}
    for o in srt:
        c = seen.get(o["i"], 0)
        if c < 3:
            out.append(o)
            seen[o["i"]] = c + 1
    return out + [o for o in srt if o not in out]


def scatter(p, n, v, rng, sc=(0.01, 1.5, 0.05)):
    p = p + rng.normal(0, sc[0], 3)
    ax = np.cross(n, rng.normal(size=3))
    ax /= max(np.linalg.norm(ax), 1e-12)
    ang = np.radians(rng.normal(0, sc[1]))
    n = n * math.cos(ang) + np.cross(ax, n) * math.sin(ang)
    return p, n / np.linalg.norm(n), v * (1 + rng.normal(0, sc[2]))


class Play:
    """One robot (side A) and the ball in the sport's world, driven by the striker."""

    def __init__(self, striker_path=None):
        import g1world as GW
        import striker as SK
        self.GW = GW
        self.W = GW.World(("A",))
        self.R = self.W.robots["A"]
        self.S = SK.Striker(striker_path or REF / "g1tt_striker.npz")

    def run(self, tip, stance, hit, tip_t=0.03, rng=None, scat=True, t_max=3.0, after=1.0):
        GW, W, R, S = self.GW, self.W, self.R, self.S
        p, n, v = (np.asarray(hit[k], float) for k in ("p", "n", "v"))
        n = n / np.linalg.norm(n)
        if scat and rng is not None:
            p, n, v = scatter(p, n, v, rng)
        R.home = np.asarray(stance, float)                  # A's own frame = the world
        import mujoco as mj
        mj.mj_resetData(W.m, W.d)                           # every play from the same state (history-free)
        W.place_all(ball=tuple(np.asarray(x, float) for x in tip))
        W.d.time = 0.0                                      # d.time = serve time - tip_t
        R.selfcol_peak, R.n_reflex, R.falls = 0.0, 0, 0     # this play's records (the match keeps them per match)
        S.reset()
        stance = np.asarray(stance, float)
        rest = S.rest_command(stance, 0.0)
        hit_cmd, queue, events, touch = None, [], [], {}
        outcome, why, t_end, track = None, None, None, None
        sc_peak, fell_t = 0.0, None

        def scan(contacts):
            t = W.d.time
            for kind, _c in contacts:
                last = touch.get(kind)
                if last is None or t - last > GW.MERGE_GAP_S + 1e-9:
                    ev = {"t": round(float(t + tip_t), 4), "kind": kind}
                    if kind == "paddle_A":
                        ev["blade"] = W.d.site_xpos[R.site].round(4).tolist()
                    events.append(ev)
                touch[kind] = t
        k = 0
        while W.d.time < t_max:
            ts = W.d.time + tip_t                           # since the serve strike
            if hit_cmd is None and ts >= LEAD - 1e-9:
                hit_cmd = {"base": S.base_for(p, R.state(W.d)["pelvis"][:2]), "p": p, "v": v, "n": n,
                           "t_strike": float(hit["t"]) - tip_t, "rest": 0}
            if hit_cmd is not None and W.d.time > hit_cmd["t_strike"] + 0.02 and not hit_cmd.get("done"):
                hit_cmd["done"] = True
                rest = S.rest_command(hit_cmd["base"], W.d.time)
            if k % POLICY_EVERY == 0:
                cmd = rest if (hit_cmd is None or hit_cmd.get("done")) else hit_cmd
                if cmd is rest:
                    rest["t_strike"] = max(rest["t_strike"], W.d.time + 0.5)
                out = S(R.state(W.d), cmd, W.d.time)
                queue.append((k + DELAY, out))
            while queue and queue[0][0] <= k:
                _, out = queue.pop(0)
                R.command(W.d, q=out["q"], kp=out["kp"], kd=out["kd"])
            W.step(scan)
            k += 1
            sc_peak = max(sc_peak, R.selfcol_peak)
            if R.fallen and fell_t is None:
                fell_t = round(float(W.d.time + tip_t), 3)
            if outcome is None:
                outcome, why = judge(events, W.d.qpos[2])
                if outcome is not None:
                    t_end = W.d.time
            if outcome is not None and W.d.time > t_end + after:
                break
        ret = outcome == "returned"
        if ret and STRICT and sc_peak > SELFCOL_N:
            ret, why = False, f"self-collision {sc_peak:.0f} N"
        if ret and STRICT and fell_t is not None:
            ret, why = False, "fell"
        pe = next((e for e in events if e["kind"] == "paddle_A"), None)
        info = dict(events=[(e["t"], e["kind"]) for e in events][:8], reflex=R.reflex, reflexes=R.n_reflex, fell=fell_t,
                    selfcol_peak_n=round(sc_peak, 1), cmd=dict(t=hit["t"], p=np.round(p, 4).tolist()),
                    saturation={k_: sum(v_.values()) for k_, v_ in R.arb.saturation().items()})
        if pe is not None:
            info["contact_err_m"] = round(float(np.linalg.norm(np.array(pe["blade"]) - p)), 4)
            info["contact_dt"] = round(pe["t"] - float(hit["t"]), 4)
        return ret, why or "undecided", info


def judge(events, ball_z):
    ev = [e["kind"] for e in events]
    if "paddle_A" in ev:
        for kind in ev[ev.index("paddle_A") + 1:]:
            if kind == "table_B":
                return "returned", "returned onto the server's half"
            if kind in ("table_A", "floor", "robot_A", "table_side", "net_robot"):
                return "fail", f"after the paddle: {kind}"
            if kind == "paddle_A":
                return "fail", "double hit"
        return None, None
    if "robot_A" in ev:
        return "fail", "the ball touched the robot (not the blade)"
    if ev.count("table_A") >= 2 or "floor" in ev:
        return "fail", "missed (second bounce / floor)"
    if ball_z < -0.5:
        return "fail", "ball below the table"
    return None, None


def main(argv):
    if argv[0] == "--summary":
        return summary(argv[1:])
    sset, outp = Path(argv[0]), Path(argv[1])
    part, nparts = (int(argv[2]), int(argv[3])) if len(argv) > 3 else (0, 1)
    items = json.loads(sset.read_text())
    md = float(os.environ.get("MIN_DEPTH", "0"))
    items = [it for it in items if abs(it["bounce_xy"][1]) >= md]
    if os.environ.get("SEL"):
        sel = set(os.environ["SEL"].split(","))
        items = [it for it in items if it["id"] in sel]
    items = items[part::nparts]
    P = Play(os.environ.get("STRIKER"))
    stances = {s: STANCE[s] for s in os.environ.get("STANCES", "mid_c,left_c,right_c").split(",")}
    scat = os.environ.get("SCAT", "1") == "1"
    rows, t0 = [], time.time()
    for it in items:
        per = {}
        for sname, st in stances.items():
            order = rank(it["opts"], st, LEAD, P.S)
            tries, ok = [], False
            for j, o in enumerate(order[:(len(order) if K <= 0 else K)]):
                rng = np.random.default_rng(zlib.crc32(f"{it['id']}/{sname}/{j}".encode()))
                ret, how, info = P.run(it["tip"], st, o, it["tip_t"], rng, scat)
                tries.append(dict(i=o["i"], t=o["t"], returned=ret, how=how, **info))
                if ret:
                    ok = True
                    break
            per[sname] = dict(returned=ok, tries=tries)
        rows.append(dict(id=it["id"], cls=it.get("cls"), bounce_xy=it["bounce_xy"],
                         returnable=any(x["returned"] for x in per.values()), per=per))
        print(it["id"], {k: (v["returned"], [t["how"][:24] for t in v["tries"]][:2]) for k, v in per.items()},
              round(time.time() - t0), flush=True)
        outp.write_text(json.dumps(rows, default=float))
    return 0


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def summary(dirs):
    for d in dirs:
        R = []
        for f in glob.glob(str(Path(d) / "*.json")):
            R += json.loads(Path(f).read_text())
        if not R:
            continue
        st = list(R[0]["per"])
        print(d, len(R), "serves", st)
        for X in (0.2, 0.3, 0.4):
            sel = [r for r in R if abs(r["bounce_xy"][1]) >= X]
            if not sel:
                continue
            best = max(st, key=lambda s: sum(r["per"][s]["returned"] for r in sel))
            k = sum(r["per"][best]["returned"] for r in sel)
            print(f"  depth >= {X}: {k}/{len(sel)} = {100 * k / len(sel):.1f} % {wilson(k, len(sel))} stance {best}; "
                  f"any stance {sum(r['returnable'] for r in sel)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
