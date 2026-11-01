"""The low level's reference serves braced (builtin_players.OpenReference: no walking policy is given, so its server
holds its legs at the runner's stance at BRACE_KP x / BRACE_KD x the runner's gains, the waist held at the platform's
gains, the arms at OPEN_KP until the service's rows): servefit.py's search and table with that server in place of
servefit's (FALCON on the legs). A braced trunk turns and leans with the left arm's toss (about 0.13 rad of yaw by the
contact), which servefit's stroke track (the left arm still) leaves out: here the contact and the toss are found again
RETRACK times on the right palm's track with the toss made. Its recipes: serves_brace_opt.json; its table: the rows
legal in at least servefit.ROBUST of their services -> lowlevel/reference/serves.json (every row: serves_brace.json).

    python3 servefit_brace.py opt CASE ITERS POP JOBS SEED --out FILE   servefit.opt (the plain objective) -> FILE
    python3 servefit_brace.py table JOBS [OUT] [--src serves_brace_opt.json]
    python3 servefit_brace.py eval JOBS TABLE...                         servefit.evaluate, served braced
(in the sport's directory, the repository and its framework on the path)"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

import builtin_players as bp
import plugin as PL
import servefit as SFT
import world as W

OPT = SFT.HERE / "serves_brace_opt.json"
TABLE = SFT.HERE / "lowlevel" / "reference" / "serves.json"
ALL = SFT.HERE / "serves_brace.json"            # every row of the table (the players' file keeps the robust ones)
RETRACK = 2                     # the contact and the toss found again this many times on the track with the toss


def base(control: str, j: int = 0) -> W.World:
    """servefit.base with the braced server (no walking policy, as the reference's robots)."""
    if (control, 0) not in SFT._W:
        w = W.World(PL.S, [0.0, 0.0, 0.0], [], looks=False, n=1, open_robots=(0,), walkerless=(0,))
        w.place(0, *SFT.SERVER, 0.0, PL.SERVER_ARMS)
        mujoco.mj_forward(w.model, w.data)
        w.hold(0)
        run = bp.own_module("runner")
        pol = run.Runner(cap=run.CAP)
        arb = w.arbs[0]
        q = np.r_[pol.default, arb.q_b[12:15], PL.SERVER_ARMS]
        kp = np.r_[pol.kp * bp.BRACE_KP, arb.open_kp[12:15], bp.OPEN_KP]
        kd = np.r_[pol.kd * bp.BRACE_KD, arb.open_kd[12:15], bp.OPEN_KD]
        why = w.command(0, {"type": "joints", "q": q.tolist(), "kp": kp.tolist(), "kd": kd.tolist()})
        if why:
            raise RuntimeError(why)
        for k in range(max(SFT.SETTLES)):
            w.step()
            if k + 1 in SFT.SETTLES:
                SFT._W[(control, SFT.SETTLES.index(k + 1))] = w.copy()
    return SFT._W[(control, j)]


def track_toss(control: str, p, k_toss: int, v_toss):
    """The right palm's track (as servefit.track's) of the stroke with the left arm's toss made (the ball taken away
    once it leaves the palm), or None."""
    w = SFT.base(control).copy()
    Q, QD, why = SFT.rows(w, control, p, k_toss, v_toss)
    if why:
        return None
    SFT.command(w, control, Q, QD)
    d, g = w.data, w.palms[0][1]
    out = []
    for k in range(1, len(Q) + 1):
        w.step()
        if w.ball.held is None:
            w.ball.p, w.ball.v = np.array([0.0, 50.0, 10.0]), np.zeros(3)
        if SFT.N_WINDUP + SFT.N_HOLD <= k:
            c, n, v, om, me = w.palm_state(1)
            out.append((k, c, d.geom_xmat[g].reshape(3, 3).copy(), v, om, me))
    return out


_recipe = SFT.recipe


def recipe(case: str, x, control: str = SFT.CONTROL, alpha: float = 1.0):
    """servefit.recipe, then its contact and toss found again RETRACK times on the palm's track with the toss."""
    got = _recipe(case, x, control, alpha)
    if len(got) == 2:
        return got
    p, k_c, k_toss, v_robot, at, aim = got
    R, rest = SFT.frame(control)[1], SFT.base(control).ball.p
    for _ in range(RETRACK):
        trk = track_toss(control, p, k_toss, R @ np.asarray(v_robot))
        c = SFT.contact_step(trk, rest, aim, SFT.spot(case)) if trk else None
        if c is None:
            return -3.0, "no fast palm (with the toss)"
        j, B, pre, far = c
        if far > 0.0:
            return -2.0 + 0.2 * pre, "no contact within the toss's reach (with the toss)"
        k_c = trk[j][0]
        k_toss, v_toss, at = SFT.aim_toss(control, p, k_c, B, aim[2])
        if k_toss is None:
            return -1.5, v_toss
        v_robot = R.T @ v_toss
    return p, int(k_c), int(k_toss), v_robot, at, aim


SFT.base, SFT.recipe = base, recipe


def table(jobs: int, out=TABLE, src=OPT):
    have = json.loads(Path(src).read_text())
    todo = [(c, v["x"], SFT.CONTROL, a) for c, v in have.items() for a in SFT.ALPHA]
    with Pool(jobs) as pool:
        got = [r for r in pool.map(SFT.entry, todo, chunksize=1) if r]
    mine = [r for r in got if r["robust"] >= SFT.ROBUST]
    Path(out).write_text("[\n" + ",\n".join(json.dumps(r) for r in mine) + "\n]\n")
    ALL.write_text("[\n" + ",\n".join(json.dumps(r) for r in got) + "\n]\n")
    print("rows", len(got), "of", len(todo), "; players'", len(mine),
          {c: max([r["robust"] for r in got if r["case"] == c], default=None) for c in have}, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    src = OPT
    if "--src" in a:
        i = a.index("--src")
        src = Path(a[i + 1])
        del a[i:i + 2]
    if a[0] == "opt":
        out = a.pop(a.index("--out") + 1)
        a.remove("--out")
        SFT.opt(a[1], *(int(x) for x in a[2:6]), out=out)
    elif a[0] == "table":
        table(int(a[1]), a[2] if len(a) > 2 else TABLE, src)
    elif a[0] == "eval":
        SFT.evaluate(int(a[1]), a[2:])
