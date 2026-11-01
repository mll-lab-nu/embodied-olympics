"""Measure the twin's contact numbers in the official world and write calib.json (params.load reads it).

    python3 -m ssltwin.parity official REF.json            # the official world's scenario records (match python)
    /opt/train/bin/python -m ssltwin.calib REF.json        # fit and write ssltwin/calib.json

Measured directly from the official records:
  e_ground  the carpet's restitution: the first bounce of a ball dropped from 0.5 m (apex ratio, ball_drop)
  e_wall    a rolling ball off the wall (ball_roll_6: the speed just after / just before)
  e_hull    a rolling ball off a robot's back (hull_bounce)
  hull_stick the share of the tangential slip a hull contact takes out (fitted on hull_oblique_*, hull_drive_*, hull_spin_*)
Read from the official model (calib.json "model": python3 -m ssltwin.official model): the base's mass, centre of mass
and yaw inertia, the hull's friction.
Fitted (grid search, the twin's ball-position RMS against the official records):
  mu_bounce  the friction impulse of a bounce on the carpet (ball_drop, chip_3, chip_5.5)
  chip_spin  the chip shovel's backspin (chip_3, chip_5.5)
  spin_keep  the share of its spin towards a wall / robot a ball keeps at the contact (ball_roll_6, ball_wall,
             hull_bounce)
MuJoCo's soft contacts at 1 ms give restitutions a little above the damped-spring formula (0.506 from the ball's
solref; measured 0.53-0.60) and a bounce friction below mu (1 + e) v; these are what the twin copies.
"""
from __future__ import annotations

import itertools
import json
import math
import sys

from . import params as P
from . import parity as PA


def _apex_ratio(rec, r):
    z = [s["ball"][2] for s in rec]
    land = next(i for i in range(1, len(z)) if z[i] < z[i - 1] and z[i] < r + 0.003)
    k = land
    while k + 1 < len(z) and not (z[k + 1] < z[k] and z[k] > r + 0.01):
        k += 1
    return math.sqrt(max(z[land:land + 200]) - r) / math.sqrt(z[0] - r)


def _bounce_ratio(rec, axis=0):
    v = [s["bv"][axis] for s in rec]
    i = next(k for k in range(1, len(v)) if v[k] * v[0] < 0 and abs(v[k]) > 0.05)
    before = max(abs(x) for x in v[max(0, i - 6):i - 1])
    after = abs(v[i + 2])
    return after / before


def _stick(rec):
    """the share of the tangential velocity an oblique hull contact takes out of the ball (the robot at rest at the
    origin): the tangential impulse over the incoming tangential speed, in the contact's frame (the normal from the
    robot's centre to the ball where it is closest)"""
    v = [s["bv"][:2] for s in rec]
    i = next(k for k in range(1, len(v)) if math.hypot(v[k][0] - v[k - 1][0], v[k][1] - v[k - 1][1]) > 0.3)
    c = min(range(i - 1, min(i + 3, len(rec))), key=lambda k: math.hypot(*rec[k]["ball"][:2]))
    a, b = rec[i - 1], rec[min(i + 4, len(rec) - 1)]
    nx, ny = rec[c]["ball"][0], rec[c]["ball"][1]
    d = math.hypot(nx, ny)
    nx, ny = nx / d, ny / d
    vt = -a["bv"][0] * ny + a["bv"][1] * nx
    jt = -(b["bv"][0] - a["bv"][0]) * ny + (b["bv"][1] - a["bv"][1]) * nx
    return -jt / vt


def _err(ref, rec):
    return sum(r["ball_pos_rms_m"] for r in PA.compare(ref, rec))


def fit(ref):
    p0 = P.load(use_calibration=False)
    vals = {}
    vals["e_ground"] = round(_apex_ratio(ref["ball_drop"]["rec"], p0.ball_r), 4)
    vals["e_wall"] = round(_bounce_ratio(ref["ball_roll_6"]["rec"]), 4)
    vals["e_hull"] = round(_bounce_ratio(ref["hull_bounce"]["rec"]), 4)
    # the friction at a hull contact: the share of the tangential slip it takes out, matched to the official
    # world's contacts (a ball off a still robot's back off its centre line, a moving and turning robot batting a
    # ball at rest); a rigid solid sphere that ends rolling on the surface: 2/7
    if p0.hull_soft:      # the hull's own soft contact (calib.json "model"): its friction is Coulomb, no share to measure
        gh = {}
    else:
        gh = {k: ref[k] for k in ref if k.startswith(("hull_oblique", "hull_drive", "hull_spin"))}
    cands = []
    for hs in ([] if not gh else [0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.2857]):
        p = P.load(use_calibration=False, overrides=dict(vals, hull_stick=hs))
        cands.append((_err(gh, PA.twin_records(p, names=set(gh))), hs))
    if gh:
        eh, hs = min(cands)
        vals["hull_stick"] = hs
    best = {}
    g1 = {k: ref[k] for k in ("ball_drop", "chip_3", "chip_5.5")}
    cands = []
    for mb, cs in itertools.product([0.10, 0.14, 0.17, 0.2, 0.24, 0.3, 0.35], [0.0, 0.1, 0.2, 0.3, 0.45, 0.6]):
        p = P.load(use_calibration=False, overrides=dict(vals, mu_bounce=mb, chip_spin=cs))
        cands.append((_err(g1, PA.twin_records(p, names=set(g1))), mb, cs))
    e, mb, cs = min(cands)
    best.update(mu_bounce=mb, chip_spin=cs, fit_err_bounce=round(e, 4))
    g2 = {k: ref[k] for k in ("ball_roll_6", "ball_wall", "hull_bounce")}
    cands = []
    for sk in [1.0, 0.85, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]:
        p = P.load(use_calibration=False, overrides=dict(vals, mu_bounce=mb, chip_spin=cs, spin_keep=sk))
        cands.append((_err(g2, PA.twin_records(p, names=set(g2))), sk))
    e2, sk = min(cands)
    best.update(spin_keep=sk, fit_err_spin=round(e2, 4))
    vals.update(mu_bounce=mb, chip_spin=cs, spin_keep=sk)
    return vals, best


if __name__ == "__main__":
    ref = json.load(open(sys.argv[1]))
    vals, info = fit(ref)
    p0 = P.load(use_calibration=False)
    model = json.load(open(sys.argv[sys.argv.index("--model") + 1])) if "--model" in sys.argv else \
        (P.calibration() or {}).get("model")      # python3 -m ssltwin.official model > MODEL.json (the match's image)
    out = dict(values=vals, fit=info, model=model, official=dict(body_revision=p0.sources["body_revision"]),
               note="measured by ssltwin.calib from the official world's parity records (ssltwin.parity official)")
    P.CALIB.write_text(json.dumps(out, indent=1) + "\n") if "--write" in sys.argv else None
    print(json.dumps(out, indent=1))
