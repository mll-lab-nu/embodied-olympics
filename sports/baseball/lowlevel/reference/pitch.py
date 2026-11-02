"""baseball's low-level reference skills (robot and mode rule 4): pitch(speed, elevation, azimuth), swing(t, height,
y) and bail() from the toolkit only, the way a low-level player would, under open robot control (the waist and arms at
the platform's PD gains with their torques as target offsets, the placed legs' hold kept; no platform skill).

The tables (tables.json.gz, beside this file): the pitcher's hand throws and the batter's swings calibrated offline on
the match's world (our calibration, sports/baseball/calibrate.py: a base throwing motion stretched, pitched and turned
over a grid, every physics step's release recorded; the platform's grid of swings, heights by places across the plate,
each optimised for its contact with its legs' offsets from the stance), trimmed to the releases that keep the ball in
the hand. At run time the joint interface only: a pitch is the cell and release nearest the request; a swing blends
the stored swings around its contact (their rows and their legs' offsets alike). The
rows are joined to where the arms' targets are, with their speeds, and the upper body's gravity and velocity torques
(the toolkit's kinematics library on this robot's model: /opt/ro/g1_batter.xml, g1_fielder.xml) asked for as target
offsets at the platform's gains (no gravity compensation on the joints the player commands: a target off the posture
is how a player asks for torque). The batter and the pitcher are placed with their legs the player's, held at the
stance's targets with the caps' gains and the stance's static torques (/spec open_control placing): a motion keeps
that hold (the targets, gains and torques in force: state gains, tau_ff) in a plan of every group, a swing's legs
at the held targets plus its offsets (within the joints' ranges and speed limits), and hands the legs to the walker
(FALCON) after its rows (a pitch's LEGS_BACK after the opening); legs on the walker stay on it (no offsets). A pitch's plan carries `open` (the hand's opening).
The tables were measured on the match's world under open robot control (calibrate.py reference). numpy + mujoco +
the toolkit. bail(): the batter's legs' offsets from the stance (the pelvis back from the plate and down, the feet
where they stand) and the waist's lean as calibrated (calibrate.py bail), held, the arms where they are."""
from __future__ import annotations

import gzip
import json
import math
import os
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEAT = Path("/opt/ro/toolkit.toml").is_file()             # the seat (/opt/ro, the robot library /opt/robot) or the
ROOT = Path("/opt/robot") if SEAT else HERE.parents[3]     # repository (its root; the models in sports/baseball/seat)
MODELS = Path("/opt/ro") if SEAT else HERE.parents[1] / "seat"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bodies.control.kinematics import Kinematics  # noqa: E402  (the toolkit's kinematics library)

T = json.load(gzip.open(HERE / ("tables_2ms.json.gz" if (os.environ.get("RCB_BB_PHYS_MS") or "2").strip() == "2"
                                 else "tables.json.gz"), "rt"))   # the 2 ms tables by default (the platform's RCB_BB_PHYS_MS)
BODY = tomllib.loads((ROOT / "bodies" / "unitree_g1" / "body.toml").read_text())
DT, SUB = 0.01, T["sub"]
LEGS_BACK = 20                                  # control steps after a pitch's release its legs go back to the walker
SLACK = 30                                      # rows holding the arms before a swing's (its command's lateness)
JOIN = 0.8                                      # rows joining a motion to the targets: this share of the speed limit
UPPER = slice(12, 29)                           # the waist and the arms (the joint order of /spec robot joints)
L = BODY["limits"]
SPEED = np.r_[L["waist"]["speed_rad_s"], L["arm"]["speed_rad_s"], L["arm"]["speed_rad_s"]].astype(float)
C = BODY["controller"]
KP = np.r_[C["kp"]["waist"], C["kp"]["arm"], C["kp"]["arm"]].astype(float)   # the platform's gains (/spec open_control)
KD = np.r_[C["kd"]["waist"], C["kd"]["arm"], C["kd"]["arm"]].astype(float)
MAX_ROWS = int(BODY["lowlevel"]["max_rows"])
KIN = {"pitcher": Kinematics(MODELS / "g1_fielder.xml"), "batter": Kinematics(MODELS / "g1_batter.xml")}
LO, HI = KIN["batter"].lo[UPPER], KIN["batter"].hi[UPPER]
LEG_SPEED = np.tile(L["leg"]["speed_rad_s"], 2).astype(float)                  # the 12 leg joints (left, right)
LEG_LO, LEG_HI = KIN["batter"].lo[:12], KIN["batter"].hi[:12]


def _rounded(Q, now, speed=SPEED, lo=LO, hi=HI) -> np.ndarray:
    """Rows to 0.1 mrad as a command sends them, within the joints' ranges and one step's move of the speed limits
    from `now` and row to row (the waist's and arms' by default)."""
    lim = np.floor(speed * DT * 1e4) / 1e4 - 1e-4
    lo, hi = np.ceil(lo * 1e4) / 1e4, np.floor(hi * 1e4) / 1e4
    out, prev = np.empty_like(Q), now
    for r, q in enumerate(Q):
        prev = out[r] = np.clip(np.round(prev + np.clip(q - prev, -lim, lim), 4), lo, hi)
    return out


def _joined(now, rows) -> np.ndarray:
    """Rows of the 17 waist and arm targets joined from `now` (rows at JOIN of the speed limits first)."""
    Q = np.asarray(rows, float)
    n = int(math.ceil(np.max(np.abs(Q[0] - now) / (JOIN * SPEED * DT))))
    if n > 0:
        Q = np.vstack([now + (Q[0] - now) * np.arange(1, n + 1)[:, None] / n, Q])
    return Q


def lead_in(now, rows, seconds: float | None = None) -> tuple[np.ndarray, int]:
    """Rows starting exactly where the targets are (`now`) and joining `rows` from there (as fast as JOIN allows; or
    a minimum-jerk move over `seconds`, which a held ball survives): all the rows and how many come before `rows`."""
    rows, now = np.asarray(rows, float), np.asarray(now, float)
    if seconds is None:
        Q = np.vstack([now, _joined(now, rows)])
    else:
        n = max(1, int(round(seconds / DT)))
        s = np.arange(1, n + 1) / n
        s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        Q = np.vstack([now, now + (rows[0] - now) * s[:, None], rows[1:]])
    return Q, len(Q) - len(rows)


def _torques(role, state, Q, QD) -> np.ndarray:
    """The waist's and arms' gravity and velocity torques along the rows (the kinematics library's bias on this
    robot's model, the implement included; the pelvis as it stands now)."""
    K = KIN[role]
    q = np.asarray(state["joints"], float)
    out = np.empty_like(Q)
    for r, (qu, qdu) in enumerate(zip(Q, QD)):
        q[UPPER] = qu
        dq = np.zeros(29)
        dq[UPPER] = qdu
        K.set_state((0.0, 0.0, 0.8), state["pelvis_quat"], q, dq=dq)
        out[r] = K.bias()[UPPER]
    return out


def _walker(spec) -> bool:
    """Does the seat's robot have a walking policy to give its legs back to (/spec actions release group: legs)?"""
    rel = ((spec or {}).get("actions") or {}).get("release") or {}
    return "legs" in ((rel.get("group") or {}).get("values") or ())


def _batch(role, state, rows, k0: int, open_s: float | None = None, back: int | None = None, legs=None,
           walker: bool = True) -> dict:
    """The rows (17 waist and arm targets from where they are now) as a plan from step k0 (with `open`), the torques
    as target offsets at the platform's gains: of the waist and arms (the legs on the walker), or of every group with
    the legs held as they are held now (their targets, gains and feed-forward torques in force; `legs`, the 12 leg
    angles' offsets per row of rows, added to the held targets, the last kept after them) and their release to the
    walker at step `back` (default: after the rows); with no walker (walker False: the seat has no walking policy,
    [seat.low] policies = []) the legs stay on the plan, held at its last row."""
    now = np.asarray(state["targets"], float)[UPPER]
    Q = _rounded(np.asarray(rows, float)[:MAX_ROWS], now)
    QD = np.clip(np.round(np.diff(np.vstack([now, Q]), axis=0) / DT, 3), -SPEED, SPEED)
    Qc = _rounded(Q + _torques(role, state, Q, QD) / KP, now)
    n = len(Qc)
    if (state.get("owners") or {}).get("legs") != "plan":              # the legs on the walker: it stands them
        plan = {"type": "plan", "groups": ["waist", "arms"], "k0": int(k0), "q": Qc.tolist(), "qd": QD.tolist()}
        if open_s is not None:
            plan["open"] = round(open_s, 3)
        return plan
    held = np.asarray(state["targets"], float)[:12]
    off = np.zeros((n, 12)) if legs is None else np.asarray(legs, float)[:n]
    QL = _rounded(held + np.vstack([off, np.repeat(off[-1:], n - len(off), axis=0)]), held, LEG_SPEED, LEG_LO, LEG_HI)
    QDL = np.clip(np.round(np.diff(np.vstack([held, QL]), axis=0) / DT, 3), -LEG_SPEED, LEG_SPEED)
    tau = np.asarray(state["tau_ff"], float)[:12]
    plan = {"type": "plan", "groups": ["legs", "waist", "arms"], "k0": int(k0),
            "q": np.round(np.c_[QL, Qc], 4).tolist(),
            "qd": np.c_[QDL, QD].tolist(),
            "tau": np.c_[np.repeat(tau[None], n, axis=0), np.zeros((n, 17))].tolist(),
            "kp": [*state["gains"]["kp"][:12], *KP.tolist()], "kd": [*state["gains"]["kd"][:12], *KD.tolist()]}
    if open_s is not None:
        plan["open"] = round(open_s, 3)
    if not walker:
        return plan
    return {"type": "batch", "cmds": [plan, {"type": "release", "group": "legs",
                                             "k0": int(k0) + n if back is None else int(back)}]}


# ------------------------------------------------------------------ pitch
def _choose(speed, elevation, azimuth):
    """The cell and release nearest (speed, elevation, azimuth from the facing)."""
    w, best = T["weights"], None
    for c in T["pitch"]["cells"]:
        S = np.asarray(c["releases"], float)
        err = ((S[:, 1] - speed) / w["speed"]) ** 2 + ((S[:, 2] - elevation) / w["elevation"]) ** 2 + \
            ((S[:, 3] - azimuth) / w["azimuth"]) ** 2
        j = int(np.argmin(err))
        if best is None or err[j] < best[0]:
            best = (float(err[j]), c, int(S[j, 0]))
    return best[1], best[2]


def _motion(c) -> np.ndarray:
    """The base motion's rows with its swing stretched by 1 / scale, the waist pitched by tilt and turned by yaw from
    the wind-up on."""
    P = T["pitch"]
    B = np.asarray(P["base"], float)
    wind, sw = B[:P["swing_row"]], B[P["swing_row"]:]
    t = np.linspace(0.0, len(sw) - 1, int(round(len(sw) / c["scale"])))
    sw = np.array([np.interp(t, np.arange(len(sw)), sw[:, j]) for j in range(B.shape[1])]).T
    Q = np.vstack([wind, sw])
    ramp = np.r_[np.linspace(0.0, 1.0, len(wind)), np.ones(len(sw))]
    Q[:, 2] += c["tilt"] * ramp
    Q[:, 0] += c["yaw"] * ramp
    return Q


def pitch(speed, elevation, azimuth, *, state, spec):
    rel = (azimuth - math.degrees(state["yaw"]) + 180.0) % 360.0 - 180.0
    c, n = _choose(speed, elevation, rel)
    Q, lead = lead_in(np.asarray(state["targets"], float)[UPPER], _motion(c), T["pitch"]["lead_s"])
    m, k0 = lead * SUB + n, state["k"] + T["still"]              # the release: m physics steps after the rows' start
    return _batch("pitcher", state, Q, k0, m * DT / SUB, k0 - (-m // SUB) + LEGS_BACK, walker=_walker(spec))


# ------------------------------------------------------------------ swing
def _bilinear(C, u):
    n, m = C.shape[:2]
    i, j = (min(int(u[k]), size - 2) if size > 1 else 0 for k, size in enumerate((n, m)))
    a, b = u[0] - i, u[1] - j
    i1, j1 = min(i + 1, n - 1), min(j + 1, m - 1)
    return (1 - a) * (1 - b) * C[i, j] + a * (1 - b) * C[i1, j] + (1 - a) * b * C[i, j1] + a * b * C[i1, j1], \
        (i, j, a, b)


def _solve(f, target, hi):
    lo = 0.0
    if hi <= 0.0 or target <= f(lo):
        return lo
    if target >= f(hi):
        return hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return 0.5 * (lo + hi)


def _blend(height, y):
    """The stored swings around the contact (height, y) blended row by row, their legs' offsets alike (a swing
    without them: zeros; None if none has them), and its time from row 0."""
    G = T["swing"]
    C = np.array([[(s["contact"]["z"], s["contact"]["y"]) for s in row] for row in G])
    n, m = C.shape[:2]
    u = [0.0, 0.0]
    for _ in range(6):
        u[0] = _solve(lambda a: _bilinear(C, (a, u[1]))[0][0], height, n - 1)
        u[1] = _solve(lambda b: _bilinear(C, (u[0], b))[0][1], y, m - 1)
    _, (i, j, a, b) = _bilinear(C, u)
    ws = [(G[min(i + di, n - 1)][min(j + dj, m - 1)], w) for di, dj, w in
          ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)) if w > 1e-9]
    R = [np.asarray(s["rows"], float) for s, _ in ws]
    Lg = [np.asarray(s["legs"], float) if s.get("legs") else np.zeros((len(r), 12)) for (s, _), r in zip(ws, R)]
    k = max(len(r) for r in R)

    def pad(X):
        return np.vstack([X, np.repeat(X[-1:], k - len(X), axis=0)])
    legs = sum(w * pad(x) for (_, w), x in zip(ws, Lg)) if any(s.get("legs") for s, _ in ws) else None
    return sum(w * pad(r) for (_, w), r in zip(ws, R)), legs, sum(w * s["contact"]["t"] for s, w in ws)


def swing(t, height, y, *, state, spec):
    """The blended swing timed for its contact at match time t (started at the next step at the latest: a swing asked
    too late meets the pitch late), its rows led by SLACK rows holding the arms where they are: a command that arrives
    up to SLACK steps after its row 0 (the world runs on while the request travels) skips only those, and the swing
    keeps its timing. Its legs' offsets from the swing's first row (none before it)."""
    rows, legs, t_contact = _blend(height, y)
    now = np.asarray(state["targets"], float)[UPPER]
    Q, lead = lead_in(now, rows)
    k0 = max(int(round((t - t_contact) / DT)) - lead, int(state["k"]) + 1)
    off = None if legs is None else np.vstack([np.zeros((SLACK + lead, 12)), legs])
    return _batch("batter", state, np.vstack([np.repeat(now[None], SLACK, axis=0), Q]), k0 - SLACK, legs=off,
                  walker=_walker(spec))


def bail(*, state, spec):
    """The batter out of the pitch's way from the next step: the arms held where they are, the waist's pitch along the
    table's lean and the legs' offsets along its rows, both held its `hold` s, then the legs to the walker."""
    b = T["bail"]
    now = np.asarray(state["targets"], float)[UPPER]
    lean = np.asarray(b["lean"], float)
    rows = np.repeat(now[None], len(lean) + int(round(b["hold"] / DT)), axis=0)
    rows[:, 2] += np.r_[lean, np.full(len(rows) - len(lean), lean[-1])]
    return _batch("batter", state, rows, int(state["k"]) + 1, legs=np.asarray(b["legs"], float), walker=_walker(spec))
