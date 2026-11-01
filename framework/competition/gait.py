"""The gait score of the round-robin standings (Chi 10-30; decision "自然度（改 10-29）"): `gaitnat12-match@1`.

Only the Engineer track's legged events use it (framework/task/season.py: gait_tiebreak), and only as the last
tiebreak before lots in the round-robin standings (framework/competition/league.py). It never decides a match and is
never shown to a seat beyond the rules text of `game rules`. The twelve items are the GAITNAT measure (screening report
`gaitnat`, 10-29) frozen here; the items stay observations everywhere else (analysis, video), with no ranking of
their own.

The measure, frozen (a change is a new version, never an edit):

    Sampling        every control step of the replayed match, every robot of the side.
    Usable sample   the match is in play (the referee's playing state), the robot is upright (not fallen, not getting
                    up), on the field (not serving a penalty) and not held by the referee after a placement.
    Walking         a usable sample whose 1 s centred moving averages give a forward speed (along the trunk's heading)
                    >= 0.20 m/s, a sideways speed <= 0.20 m/s and a yaw rate <= 0.50 rad/s in magnitude.
    Segment         a run of consecutive walking samples lasting >= 3.0 s; its first 1.0 s is left out (settling), so
                    every segment gives >= 2.0 s of analysed samples.
    Items           the twelve items of HUMAN below, each computed per segment exactly as GAITNAT computed it per
                    forward-walking window (gaitnat model-runs tools/metrics.py); an item a segment cannot give (fewer
                    than 4 touchdowns for step length and cadence, less than 0.5 m walked for the cost of transport,
                    no touchdowns on both feet for the asymmetry, no arm joints for the two arm items) is left out of
                    that segment.
    Side value      per item, the mean over all the side's segments in the match weighted by their analysed seconds.
    Match count     the number of the twelve items whose side value lies in the human range (bounds included); an item
                    the side has no value for counts as outside. A side with less than 5.0 s of analysed walking in
                    the match has no measurable walking: its count for that match is 0.
    Gait score      the mean of the match counts over the side's round-robin matches (the matches its points come
                    from; a match without a gait record counts 0), a fraction from 0 to 12, higher is better.

Leg length L (the Froude scaling of the human step length and cadence): LEG_LENGTH_M for a body in the table (the
Booster T1: 0.60 m, its hip height with straight legs, GAITNAT), else the trace's own estimate (the median vertical
distance from the hip pitch joint to the foot over the usable samples), recorded with its source.

Pure numpy: runs in a sport's simulator image (framework/competition/gait_replay.py) and on the host (tests, tools).
"""
from __future__ import annotations

import math

import numpy as np

MEASURE = "gaitnat12-match@1"
G = 9.81

# ---- the walking-segment rule (frozen) ------------------------------------------------------------------------------
SMOOTH_S = 1.0                  # centred moving average of the trunk's velocity
WALK_FWD_MIN = 0.20             # m/s along the heading
WALK_SIDE_MAX = 0.20            # m/s across the heading
WALK_YAW_MAX = 0.50             # rad/s
SEGMENT_MIN_S = 3.0             # a run of walking samples at least this long
SETTLE_S = 1.0                  # left out at the start of each segment
MEASURABLE_MIN_S = 5.0          # a side's analysed walking per match below this: no measurable walking (count 0)

LEG_LENGTH_M = {"booster_t1": 0.60, "booster_t1_23dof": 0.60}   # the T1's hip height with straight legs (GAITNAT; rest
                                                                 # crouch 0.56 m): the lower body and the full body

# ---- the twelve items and their human ranges (GAITNAT, frozen) ------------------------------------------------------
HUMAN = {   # item: ((lo, hi), source)
    "duty": ((0.58, 0.70), "Perry & Burnfield 2010: stance ~60-62 % of the cycle at self-selected speed, more when slower"),
    "double_support": ((0.16, 0.40), "= 2 x duty - 1 for the duty range above (Perry & Burnfield 2010: ~20-24 % at normal speed)"),
    "slip_mm_per_step": ((0.0, 5.0), "human stance foot does not slip (heel-to-toe roll only)"),
    "step_time_asym": ((0.0, 0.06), "Patterson et al. 2010: step-time symmetry ratio <= 1.06 in healthy gait"),
    "trunk_pitch_rms": ((0.5, 2.5), "Thorstensson et al. 1984; Krebs et al. 1992: trunk pitch/roll oscillation a few deg"),
    "trunk_roll_rms": ((0.5, 2.5), "same"),
    "knee_range": ((55.0, 70.0), "Perry & Burnfield 2010; Winter 1991: knee flexion ~60 deg peak in swing"),
    "arm_range": ((20.0, 45.0), "Meyns, Bruijn & Duysens 2013: shoulder flexion-extension ~30-40 deg"),
    "arm_leg_corr": ((-1.0, -0.5), "arms swing in anti-phase with the ipsilateral leg (Meyns et al. 2013)"),
    "cot_mech": ((0.03, 0.08), "Collins et al. 2005 (Science): human mechanical cost of transport ~0.05; ASIMO ~1.6"),
    "step_len_ratio": ((0.8, 1.25), "Alexander 1984: stride length / L = 2.3 (v^2/gL)^0.3 (dynamic similarity)"),
    "cadence_ratio": ((0.8, 1.25), "same (cadence = v / step length)"),
}
ITEMS = tuple(HUMAN)

# ---- the trace a sport's replay adapter records per robot (gait_replay.py) ------------------------------------------
# Arrays sampled after every control step (n samples); `shoulder_pitch` may be absent (a body without arms).
TRACE_ARRAYS = {
    "ok": "(n,) bool: a usable sample (in play, upright, on the field, not held)",
    "pos": "(n, 3) the trunk (root) position, world frame, m",
    "quat": "(n, 4) the trunk orientation, w x y z",
    "vel": "(n, 3) the trunk linear velocity, world frame, m/s",
    "wz": "(n,) the trunk yaw rate about the world z axis, rad/s",
    "hip_pitch": "(n, 2) left, right hip pitch, rad",
    "knee": "(n, 2) left, right knee, rad",
    "shoulder_pitch": "(n, 2) left, right shoulder pitch, rad (optional)",
    "contact": "(n, 2) left, right foot touching the ground",
    "foot_pos": "(n, 2, 3) left, right foot sites, world frame, m",
    "work_pos": "(n,) positive joint work done during the step that ends at the sample, J",
}
TRACE_SCALARS = {"dt": "control step, s", "mass": "the robot's mass, kg", "leg_length": "L, m",
                 "leg_length_source": "table | estimated"}


def human_step(v: float, leg: float) -> tuple[float, float]:
    """(step length m, cadence steps/s) of a human of leg length `leg` at speed v (Alexander 1984, Froude scaling)."""
    fr = v * v / (G * leg)
    stride = 2.3 * fr ** 0.3 * leg
    return stride / 2.0, v / (stride / 2.0)


def _rp(q: np.ndarray) -> np.ndarray:
    """(n, 2) roll, pitch in degrees of w x y z quaternions."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    return np.degrees(np.stack([roll, pitch], 1))


def _yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def heading_velocity(tr: dict) -> np.ndarray:
    """(n, 2) forward, sideways trunk speed in the trunk's heading frame."""
    yaw = _yaw(np.asarray(tr["quat"], float))
    v = np.asarray(tr["vel"], float)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], 1)


def _centred_mean(x: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average over k samples (shorter at the ends)."""
    if k <= 1:
        return x.astype(float)
    c = np.concatenate([[0.0], np.cumsum(x, dtype=float)])
    n, h = len(x), k // 2
    lo = np.clip(np.arange(n) - h, 0, n)
    hi = np.clip(np.arange(n) - h + k, 0, n)
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


def walking_segments(tr: dict) -> list[tuple[int, int]]:
    """[(i0, i1)) index ranges of the analysed part of every walking segment (the settle already left out)."""
    dt = float(tr["dt"])
    ok = np.asarray(tr["ok"], bool)
    n = len(ok)
    if n == 0:
        return []
    vh = heading_velocity(tr)
    k = max(1, int(round(SMOOTH_S / dt)))
    fwd, side = _centred_mean(vh[:, 0], k), _centred_mean(vh[:, 1], k)
    wz = _centred_mean(np.asarray(tr["wz"], float), k)
    walk = ok & (fwd >= WALK_FWD_MIN) & (np.abs(side) <= WALK_SIDE_MAX) & (np.abs(wz) <= WALK_YAW_MAX)
    out, i = [], 0
    need, settle = int(round(SEGMENT_MIN_S / dt)), int(round(SETTLE_S / dt))
    while i < n:
        if not walk[i]:
            i += 1
            continue
        j = i
        while j < n and walk[j]:
            j += 1
        if j - i >= need:
            out.append((i + settle, j))
        i = j
    return out


def segment_items(tr: dict, i0: int, i1: int) -> dict:
    """The twelve items of one analysed segment [i0, i1) (None: the segment cannot give the item), plus its length."""
    dt = float(tr["dt"])
    fc = np.asarray(tr["contact"], bool).astype(int)
    fp = np.asarray(tr["foot_pos"], float)
    n = len(fc)
    w = np.zeros(n, bool)
    w[i0:i1] = True
    idx = np.arange(i0, i1)
    dur = (i1 - i0) * dt
    out: dict = {"seconds": dur}
    tds = []                                             # touchdowns (0 -> 1) inside the window
    for k in (0, 1):
        for i in idx[1:]:
            if fc[i, k] == 1 and fc[i - 1, k] == 0:
                tds.append((i * dt, k))
    tds.sort()
    out["duty"] = float(fc[w].mean())
    out["double_support"] = float((fc[w].sum(1) == 2).mean())
    dxy = np.zeros((n, 2))
    dxy[1:] = np.sqrt((np.diff(fp[:, :, :2], axis=0) ** 2).sum(2))
    firm = np.zeros((n, 2), bool)
    if n >= 3:
        firm[1:-1] = (fc[:-2] == 1) & (fc[1:-1] == 1) & (fc[2:] == 1)
    out["slip_mm_per_step"] = float((dxy[w] * firm[w]).sum()) * 1000.0 / max(len(tds), 1)
    iv = {0: [], 1: []}
    for (ta, ka), (tb, kb) in zip(tds, tds[1:]):
        if ka != kb:
            iv[kb].append(tb - ta)
    out["step_time_asym"] = None
    if iv[0] and iv[1]:
        a, b = float(np.mean(iv[0])), float(np.mean(iv[1]))
        out["step_time_asym"] = abs(a - b) / (0.5 * (a + b))
    rp = _rp(np.asarray(tr["quat"], float)[w])
    out["trunk_roll_rms"] = float(np.sqrt(((rp[:, 0] - rp[:, 0].mean()) ** 2).mean()))
    out["trunk_pitch_rms"] = float(np.sqrt(((rp[:, 1] - rp[:, 1].mean()) ** 2).mean()))
    knee = np.degrees(np.asarray(tr["knee"], float)[w])
    out["knee_range"] = float(np.mean(np.percentile(knee, 98, 0) - np.percentile(knee, 2, 0)))
    out["arm_range"] = out["arm_leg_corr"] = None
    sh = tr.get("shoulder_pitch")
    if sh is not None:
        sh = np.asarray(sh, float)[w]
        shd = np.degrees(sh)
        out["arm_range"] = float(np.mean(np.percentile(shd, 98, 0) - np.percentile(shd, 2, 0)))
        hp = np.asarray(tr["hip_pitch"], float)[w]
        cs = [float(np.corrcoef(sh[:, k], hp[:, k])[0, 1]) for k in (0, 1)
              if sh[:, k].std() > 1e-3 and hp[:, k].std() > 1e-3]
        out["arm_leg_corr"] = float(np.mean(cs)) if cs else None
    pos = np.asarray(tr["pos"], float)
    step = np.zeros(n)
    step[1:] = np.sqrt((np.diff(pos[:, :2], axis=0) ** 2).sum(1))
    dist = float(step[w].sum())
    out["dist_m"] = dist
    wp = float(np.asarray(tr["work_pos"], float)[w].sum())          # NaN: the work was not recorded
    out["cot_mech"] = wp / (float(tr["mass"]) * G * dist) if dist > 0.5 and math.isfinite(wp) else None
    out["step_len_ratio"] = out["cadence_ratio"] = None
    if len(tds) >= 4:
        vf = heading_velocity(tr)[w, 0]
        v = max(float(vf.mean()), 0.05)
        sl = float(vf.sum()) * dt / len(tds)
        hs, hc = human_step(v, float(tr["leg_length"]))
        out["step_len_ratio"] = sl / hs
        out["cadence_ratio"] = (len(tds) / dur) / hc
    out["touchdowns"] = len(tds)
    return out


def in_range(item: str, v) -> bool:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return False
    lo, hi = HUMAN[item][0]
    return lo <= v <= hi


def side_match(traces: list[dict]) -> dict:
    """One side in one match: its robots' traces -> {measured, walking_s, segments, items, in_range, count}."""
    segs = []
    for tr in traces:
        for i0, i1 in walking_segments(tr):
            segs.append(segment_items(tr, i0, i1))
    total = float(sum(s["seconds"] for s in segs))
    items = {}
    for k in ITEMS:
        vals = [(s[k], s["seconds"]) for s in segs if s.get(k) is not None]
        wsum = sum(wt for _, wt in vals)
        items[k] = (sum(v * wt for v, wt in vals) / wsum) if vals and wsum > 0 else None
    measured = total >= MEASURABLE_MIN_S
    inside = {k: (measured and in_range(k, items[k])) for k in ITEMS}
    return {"measure": MEASURE, "measured": measured, "walking_s": round(total, 3), "segments": len(segs),
            "items": {k: (None if v is None else round(float(v), 6)) for k, v in items.items()},
            "in_range": inside, "count": int(sum(inside.values())) if measured else 0}


def gait_score(counts: list) -> float | None:
    """The mean of a side's per-match counts (a match without a gait record: pass 0). None: no matches."""
    return (sum(counts) / len(counts)) if counts else None


__all__ = ["MEASURE", "HUMAN", "ITEMS", "LEG_LENGTH_M", "walking_segments", "segment_items", "side_match",
           "gait_score", "human_step", "in_range", "heading_velocity"]
