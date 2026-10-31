"""DIAG (capability diagnostics, 2026-10-14): the impaired camera-reference variants of the validity matrix
(review-notes/capability_measurement_zh.md §2; review screening/diag_ssl_zh.md). Screening only: nothing in the
match path imports this file; the variants are the camera reference (builtin_players.TeamPlayer, perception from
the overhead images) with exactly ONE ability impaired, through options builtin_players.Reference already has.

Rows (one strength each, chosen from step ④'s weak / strong pairs, hooks.py):
  ref, rep1, rep2   the unimpaired camera reference and two decorative copies (move targets nudged by 0.1 / 0.2 mm:
                    nothing a decision sees; the match diverges chaotically) = the baseline (3 copies)
  ctrl              the control: nothing impaired, a different noise stream (the team's own generator seeded
                    differently: the kick-off pass side)
  a1                A1 seeing: Gaussian noise of 2 cm on the detected ball position (velocity from 0.1 s differences of
                    the noisy positions, what a player without filtering computes)
  a2                A2 ball dynamics: a wrong ball-friction model (rolling deceleration 0.9 m/s^2 instead of 0.45 and no
                    sliding phase) in every ball prediction (interceptions, pass speeds, lanes)
  a4                A4 latency: deciding on the world 0.1 s older than the images show (lag 0.06 s on top of the 40 ms
                    vision delay) with no compensation (no look-ahead)
  b2                B2 reading opponents: passes, shots, spots and markers ignore the opponents
  b3np              B3 teamwork: never passes (the value-type necessity of step ④)
  b3sw              B3 teamwork: no roles, every field robot goes for the ball
Second strengths: a1s 5 cm noise; a2w rolling deceleration 0.675 (+50 %) with the sliding phase; a4s 0.2 s old (lag
0.16 s); b2w only the support spots ignore the opponents; b3rnd the ball-getter drawn at random every 2 s.
"""
from __future__ import annotations

ROWS = {
    "ref": dict(),
    "rep1": dict(target_eps=1e-4),
    "rep2": dict(target_eps=2e-4),
    "ctrl": dict(seed_offset=100003),
    "a1": dict(ball_noise=0.02),
    "a2": dict(roll_dec=0.9, model_slide=False),
    "a4": dict(lag=0.06, lookahead=0.0),
    "b2": dict(read_opp=False),
    "b3np": dict(passing=False),
    "b3sw": dict(roles="swarm"),
    # second strengths (E3 metrics only, 15 seeds): does a metric pass at both strengths (framework §2: △ otherwise)
    "a1s": dict(ball_noise=0.05),
    "a2w": dict(roll_dec=0.675),
    "a4s": dict(lag=0.16, lookahead=0.0),
    "b2w": dict(read_opp="passes"),
    "b3rnd": dict(roles="random", role_period=2.0),
    # A1 seeing, a systematic error (coordinator 10-14, after the table-tennis finding that a camera calibration bias
    # looks like a physics bias): the player's calibration of every overhead camera tilted by 0.6 / 1.2 deg towards the
    # field centre (4 m high: detections 4.2 / 8.4 cm off, towards the field centre, jumping between quadrants)
    "cal": dict(cam_tilt_deg=0.6),
    "cals": dict(cam_tilt_deg=1.2),
}
BASELINE = ["ref", "rep1", "rep2"]
CONTROL = "ctrl"
TARGET = {"a1": "A1", "a2": "A2", "a4": "A4", "b2": "B2", "b3np": "B3", "b3sw": "B3",
          "a1s": "A1", "a2w": "A2", "a4s": "A4", "b2w": "B2", "b3rnd": "B3", "cal": "A1", "cals": "A1"}
MAIN = ["ref", "rep1", "rep2", "ctrl", "a1", "a2", "a4", "b2", "b3np", "b3sw"]     # 40 seeds per level
SECOND = ["a1s", "a2w", "a4s", "b2w", "b3rnd"]                                     # 15 seeds per level
CALIB = ["cal", "cals"]                                                            # 40 / 15 seeds per level
EVERY = 8          # control steps between observations: effect 2 steps after the observation (the former D), then the camera
                   # reference observes again 6 steps later (the service timing measured at x10, worldrun.py
                   # ServiceLatency: effect 2, wait 6)


def make_player(row, spec, seat, seed):
    """the camera reference of `row` as an act(view) player (core/local.py)."""
    import builtin_players as BP  # noqa: PLC0415

    opts = dict(ROWS[row])
    seed = int(seed) + int(opts.pop("seed_offset", 0))
    tilt = float(opts.pop("cam_tilt_deg", 0.0))
    if tilt:
        spec = tilted(spec, tilt)
    return BP.TeamPlayer("reference", spec=spec, seat=seat, seed=seed, **opts)


def tilted(spec, deg):
    """a copy of the seat's spec whose overhead cameras look `deg` degrees further towards the field centre (only the
    player's belief: the images are drawn by the true cameras)."""
    import copy  # noqa: PLC0415
    import math  # noqa: PLC0415

    spec = copy.deepcopy(spec)
    cams = spec.get("cameras") or (spec.get("camera") or {}).get("cameras") or []
    for c in cams:
        x, y, z = c["pos"]
        r = math.hypot(x, y)
        if r < 1e-6:
            continue
        d = (z - c["lookat"][2]) * math.tan(math.radians(deg))
        c["lookat"] = [c["lookat"][0] - d * x / r, c["lookat"][1] - d * y / r, c["lookat"][2]]
    return spec
