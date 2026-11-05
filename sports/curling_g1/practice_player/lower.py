"""The practice player's hands: one deliver command for a release it wants, built from the seat's toolkit only
(/opt/robot of the low level; beside this file in its container: robot/lib/slide.py, robot/slide.json; in a checkout
the sport's seat/).

The motion: the push at the toolkit's top acceleration (slide.push_rows), the hand lets go when the declared slide
brings the stone's centre to y = 8.5 m (slide's Rehearsal.time_to_y). The handle turn is the right arm through the
arm configurations of slide.json's lift_table (right_arm over psi_deg, the handle's turn): pre-turned to PSI_START[spin]
(minimum jerk, PRE_S long), then turned the spin's way (psi up = ccw) at TURN_RATE, reached over RAMP_S, in the last
TURN_S before the release and on to the end of the release's 20 ms row; then the arm lifts the hand off the handle
by the table's lift (minimum jerk over lift_s). The waist and the left arm keep the pose's targets. The plan's
feed-forward is the arms' gravity torques (Rehearsal.gravity_tau); the waist gets none (with the waist's gravity
torque the robot falls in the toolkit's rehearsal).
The release this gives (data.json, made by make_data.py from the toolkit's rehearsal): per spin, at delivery angles
ANGLES and push speeds PUSH, the stone's speed, its direction minus the delivery angle, its x minus y tan(angle), and
its y at the release.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _toolkit_lib() -> Path:
    for p in (HERE / "robot" / "lib", HERE.parent / "seat" / "lib"):     # its container (/srv/robot), a checkout
        if (p / "slide.py").is_file():
            return p
    raise ImportError("the seat's toolkit (lib/slide.py) is not here: [devworld.practice_player] toolkit = true")


sys.path.insert(0, str(_toolkit_lib()))
import slide  # noqa: E402  (the seat's toolkit)
sys.path.pop(0)

K = slide.K
LT = K["lift_table"]
PSI = np.array(LT["psi_deg"], float)
ARM = np.array(LT["right_arm"], float)
LIFT = np.array(LT["lift"], float)
POSE = np.array(K["pose_targets"], float)
ROW_DT = float(K["row_dt_s"])
LIFT_S = float(K["lift_s"])
PUSH_MAX = float(K["push_off_max_m_s"])
RELEASE_Y = 8.5
SPIN_SIGN = {"ccw": 1.0, "cw": -1.0}
PSI_START = {"ccw": -40.0, "cw": 0.0}     # deg: the handle before the turn
TURN_RATE = 1.0                            # rad/s at the release (the spin rule needs 0.5)
TURN_S, RAMP_S = 0.5, 0.2
PRE_S, GAP_S = 0.6, 0.2                    # the pre-turn, and the pause between it and the turn
DATA = HERE / "data.json"
START_X = 0.05                             # m: the deliver command's start along the hack, at most
ANGLE_MAX = 5.0                            # deg: the delivery angle, at most


def minjerk(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def arm(psi: float) -> np.ndarray:
    return np.array([np.interp(psi, PSI, ARM[:, j]) for j in range(7)])


class Hands:
    def __init__(self):
        self.R = slide.Rehearsal()
        self.data = json.loads(DATA.read_text()) if DATA.is_file() else None

    # ------------------------------------------------------------------ the command
    def plan(self, release_s: float, spin: str):
        """(k0, rows, tau) of the handle turn for a release at release_s."""
        sg, psi0 = SPIN_SIGN[spin], PSI_START[spin]
        t_turn = release_s - TURN_S
        t_pre = t_turn - GAP_S - PRE_S
        k0 = max(0, int(math.floor(t_pre / ROW_DT)) - 1)
        t_stop = (math.floor(release_s / ROW_DT) + 1) * ROW_DT        # the end of the release's row

        def psi_at(t):
            if t < t_turn:
                return psi0 * minjerk((t - t_pre) / PRE_S)
            tt = min(t, t_stop) - t_turn
            turned = TURN_RATE * (tt - RAMP_S / 2) if tt > RAMP_S else TURN_RATE * tt * tt / (2 * RAMP_S)
            return psi0 + sg * math.degrees(turned)

        psi_stop = psi_at(t_stop)
        lift = LIFT[int(np.argmin(np.abs(PSI - psi_stop)))]
        rows, i = [], 0
        while True:
            t = (k0 + i + 1) * ROW_DT                                  # row i is reached at the end of its 20 ms
            a = arm(psi_at(t)) if t <= t_stop else arm(psi_stop) + minjerk((t - t_stop) / LIFT_S) * lift
            row = POSE.copy()
            row[10:] = a
            rows.append([round(float(v), 6) for v in row])
            i += 1
            if t > t_stop + LIFT_S + 2 * ROW_DT:
                break
        tau = np.array(self.R.gravity_tau(rows))
        tau[:, :3] = 0.0
        return k0, rows, [[round(float(v), 6) for v in r] for r in tau]

    def command(self, push: float, angle: float, spin: str, start_x: float = 0.0, scatter=(0.0, 0.0)) -> dict:
        """The deliver act: the push to `push` m/s, the delivery angle, the release at y = 8.5 m, the turn of `spin`.
        scatter (dv, da): the execution scatter the match will add to this command (its push rows scaled to their
        speed + dv, its angle + da; sport.toml execution_noise_1sigma draw), cancelled: the command's push is
        push - dv and its angle angle - da, so the stone leaves at `push` and `angle`; the release time is the
        executed push's."""
        dv, da = scatter
        accel = slide.push_rows(min(max(push - dv, 0.1), PUSH_MAX))
        f = (slide.push_speed(accel) + dv) / slide.push_speed(accel)
        release_s = self.R.time_to_y([a * f for a in accel], angle, RELEASE_Y)
        k0, rows, tau = self.plan(release_s, spin)
        return {"type": "deliver", "accel": [round(float(a), 6) for a in accel],
                "angle": round(float(min(ANGLE_MAX, max(-ANGLE_MAX, angle - da))), 6),
                "release_s": round(float(release_s), 6), "start_x": round(float(start_x), 6),
                "plan": {"k0": k0, "rows": rows, "tau": tau}}

    def rehearse(self, cmd: dict, scatter=(0.0, 0.0)) -> dict:
        """The toolkit's rehearsal of `cmd` as the match executes it with the execution scatter (dv, da): the stone at
        the release (x, y, speed, direction_deg, spin, fault)."""
        dv, da = scatter
        accel = [float(a) for a in cmd["accel"]]
        v = slide.push_speed(accel)
        f = max(v + dv, 0.0) / v if v > 0.0 else 1.0
        pl = cmd["plan"]
        return self.R.run([a * f for a in accel], cmd["angle"] + da, rows=pl["rows"], k0=pl["k0"], tau=pl["tau"],
                          release_s=cmd["release_s"], start_x=cmd.get("start_x", 0.0), after_s=0.0)

    # ------------------------------------------------------------------ the release model (data.json)
    def _table(self, spin: str, key: str, angle: float) -> np.ndarray:
        d = self.data
        A = d["angles"]
        T = np.array(d[spin][key], float)                              # [angle node][push node]
        a = min(max(angle, A[0]), A[-1])
        j = min(int(np.searchsorted(A, a, side="right")) - 1, len(A) - 2)
        f = (a - A[j]) / (A[j + 1] - A[j])
        return (1 - f) * T[j] + f * T[j + 1]

    def release(self, push: float, angle: float, spin: str) -> dict:
        """The stone at the release for this push and delivery angle: x, y, speed, direction_deg."""
        P = self.data["push"]
        get = lambda key: float(np.interp(push, P, self._table(spin, key, angle)))   # noqa: E731
        y = get("y")
        return {"x": y * math.tan(math.radians(angle)) + get("x_off"), "y": y, "speed": get("speed"),
                "direction_deg": angle + get("dir_off"), "dir_off": get("dir_off")}

    def for_release(self, speed: float, direction: float, spin: str, reach: float = 30.0, scatter=None,
                    refine: int = 0) -> dict:
        """The deliver command whose stone leaves at `speed` along `direction` (deg) from the point where the ray at
        that direction from the hack crosses y = 8.5 m (refplan.release_point: where the reference's planner puts the
        release): the delivery angle for the direction, the push for the speed, start_x (at most START_X) for the
        point; what start_x cannot move, the direction turns so that the stone passes the same point `reach` m on.
        scatter (dv, da): the match's execution scatter of this throw, cancelled (command). refine: that many
        rehearsals (rehearse), each correcting the push, the angle and start_x by the release's error against the
        model."""
        sc = tuple(scatter or (0.0, 0.0))
        P = self.data["push"]
        xt = RELEASE_Y * math.tan(math.radians(direction))
        bias = {"speed": 0.0, "dir": 0.0, "x": 0.0}               # the rehearsed release less the model's
        cmd = None
        for it in range(refine + 1):
            angle, push = direction, None
            for _ in range(4):
                push = self.push_for(speed - bias["speed"], angle, spin)
                if push is None:                               # out of the push's range: its nearest end
                    push = P[0] if speed < self.release(P[0], angle, spin)["speed"] else P[-1]
                angle = direction - self.release(push, angle, spin)["dir_off"] - bias["dir"]
            rel = self.release(push, angle, spin)
            dx = xt - rel["x"] - bias["x"]
            sx = min(START_X, max(-START_X, dx))
            angle = min(ANGLE_MAX, max(-ANGLE_MAX, angle + math.degrees((dx - sx) / reach)))
            cmd = self.command(push, angle, spin, start_x=sx, scatter=sc)
            if it == refine:
                break
            r = self.rehearse(cmd, sc)
            if r.get("fault") or r.get("spin") != spin:
                break
            model = self.release(push, angle, spin)
            xa = r["x"] + (RELEASE_Y - r["y"]) * math.tan(math.radians(r["direction_deg"]))   # its line at y = 8.5
            bias = {"speed": r["speed"] - model["speed"], "dir": r["direction_deg"] - model["direction_deg"],
                    "x": xa - (model["x"] + sx)}
        return cmd

    def push_for(self, speed: float, angle: float, spin: str) -> float | None:
        """The push speed that releases the stone at `speed` (None: out of the push's range)."""
        P, V = self.data["push"], self._table(spin, "speed", angle)
        if not V[0] <= speed <= V[-1]:
            return None
        return float(np.interp(speed, V, P))
