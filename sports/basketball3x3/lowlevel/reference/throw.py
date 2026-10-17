"""Our low-level throw (the reference solution of the low level, robot and mode rule 4) as the deliverable, developed
only with the low-level toolkit:

  * the reference player's throw (builtin_players.ThrowSkill: aim with FALCON's waist, a wind-up that holds the legs
    and turns the waist by the last aim correction, an underhand swing, the hand opening at the requested elevation;
    its calibration table from the practice simulator, calibrate.py), a copy of the sport's builtin_players.py beside
    this file (tests check that it is the same file);
  * refined by rehearsal: from the wind-up on, the legs and the waist are held by the skill's own plans (FALCON is
    out of the loop), so what follows depends only on the robot's state and the plans: before it sends the wind-up,
    the skill sets the toolkit's practice simulator to the robot's observed state (g1_practice.Practice.sync),
    rehearses the wind-up and the swing, and corrects the shoulder speed w (to the requested speed), the waist's turn
    (to the requested azimuth) and the release time (to the requested elevation); at most five rehearsals, the best one kept.

    throw(speed, elevation_deg, azimuth_deg, *, state, spec) -> a low-level command or None
    step(*, state, spec) -> a low-level command or None      (every 20 ms after throw(), until 0.5 s after the release)
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("bb3_reference_players", _HERE / "builtin_players.py")
_bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bp)
for _lib in (Path("/opt/ro/lib"), _HERE.parents[1] / "seat" / "lib"):
    if (_lib / "g1_practice.py").is_file():
        sys.path.insert(0, str(_lib))
        break
from g1_practice import Practice  # noqa: E402

REHEARSALS = 5
MAX_TURN = 0.5  # rad: the largest waist correction the rehearsals may settle on
TRACE_S = 0.4  # the swing rehearsed this long


class RehearsedThrow(_bp.ThrowSkill):
    def __init__(self):
        super().__init__()
        self.P = Practice()

    def _rehearse(self, state, spec, delta, w):
        """(t_e, speed, elevation, azimuth relative to the heading at the call) of the release at the requested
        elevation in a rehearsal of the wind-up (waist turned by delta) and the swing at w; None if never reached."""
        P = self.P
        P.sync(state)
        wind = _bp.wind_plan(state, spec, delta)
        if P.act(wind):
            return None
        P.step(int(round(len(wind["q"]) * spec["robot"]["plan"]["row_dt_s"] / 0.02)) + 1)
        st = P.state()
        sw = _bp.swing_plan(st, w, spec, t_e=None, carry=self.req["carry"])
        n0 = P.n
        if P.act(sw):
            return None
        rec = []

        def each(p):
            _, v = p.ball()
            rec.append(
                (
                    (p.n - n0) * 0.001,
                    float(np.linalg.norm(v)),
                    math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))),
                    math.degrees(math.atan2(v[1], v[0])),
                )
            )

        P.step(int(TRACE_S / 0.02), each=each)
        e = self.req["elevation"]
        for a, b in zip(rec, rec[1:]):
            if a[2] < e <= b[2] and a[1] > 0.5:
                f = (e - a[2]) / max(b[2] - a[2], 1e-9)
                if P.release is not None and P.release["t"] - n0 * 0.001 <= a[0] + 0.005:
                    return None  # slipped before
                az = (a[3] + f * (b[3] - a[3]) - math.degrees(self.req["yaw0"]) + 180.0) % 360.0 - 180.0
                return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), e, az
        return None

    def throw(self, speed, elevation_deg, azimuth_deg, *, state, spec):
        cmd = super().throw(speed, elevation_deg, azimuth_deg, state=state, spec=spec)
        if self.req is not None:
            self.req["yaw0"] = float(state["pose"]["yaw"])
        return cmd

    def step(self, *, state, spec):
        r = self.req
        if r is None or r["phase"] != "aim":
            return super().step(state=state, spec=spec)
        cmd = super().step(state=state, spec=spec)  # the table's guess when the aim is settled
        if cmd is None or r["phase"] != "wind":
            return cmd
        delta, w = r["delta"], r["w"]
        want_az = math.degrees(r["heading"] - r["yaw0"])
        best, prev = None, None
        for _ in range(REHEARSALS):
            got = self._rehearse(state, spec, delta, w)
            if got is None:
                if best is None:
                    break
                _, delta, w, _ = best  # back to the best so far, a smaller step next
                delta, w = delta + 0.5 * (delta - prev[0]) if prev else delta, w
                continue
            t_e, s, _, az = got
            score = max(abs(s - r["speed"]) / (0.1 + 0.02 * r["speed"]), abs(az - want_az) / 2.0)
            if best is None or score < best[0]:
                best = (score, delta, w, t_e)
            if score < 0.25:
                break
            gain = 1.25  # rad of waist per rad of azimuth (measured below 1:1)
            if prev is not None and abs(az - prev[2]) > 0.2 and abs(delta - prev[0]) > 1e-4:
                gain = float(np.clip((delta - prev[0]) / math.radians(az - prev[2]), 0.5, 2.5))
            prev = (delta, w, az)
            w = float(np.clip(w * r["speed"] / max(s, 0.3), 2.0, 37.0))
            delta = float(np.clip(delta + gain * math.radians(want_az - az), -MAX_TURN, MAX_TURN))
        if best is not None:
            _, delta, w, t_e = best
            r.update(w=w, t_e=t_e, delta=delta)
            cmd = _bp.wind_plan(state, spec, delta)
            r["wind_s"] = len(cmd["q"]) * spec["robot"]["plan"]["row_dt_s"]
        return cmd


_SKILL = RehearsedThrow()


def throw(speed, elevation_deg, azimuth_deg, *, state, spec):
    return _SKILL.throw(speed, elevation_deg, azimuth_deg, state=state, spec=spec)


def step(*, state, spec):
    return _SKILL.step(state=state, spec=spec)
