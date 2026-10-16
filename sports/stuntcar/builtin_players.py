"""stuntcar's built-in players (same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  the reference program (high level, Agent as Athlete). Before each jump it plans the run-up speed and the
             boost length with a point-mass model of the take-off (the kicker from /spec, the lift's published thrust
             at 80 % effectiveness, fitted once to the platform's flights): the lowest-air plan that clears the row with
             0.5 m to spare (0.5 m more for a roll) and lands where it should (flat deck: beyond its start; landing
             hill: crossing its steep part; precision: at the pad's centre; slopestyle: each jump in turn). In the run
             it drives, starts the boost when its own INS says the car left the lip, rolls if the trick asks for it,
             engages the platform's landing law and brakes after the last landing (slopestyle: drives on to the next
             kicker); the side nozzles hold the centre line (precision: the pad's line). bigair: practice straight +
             roll, scored straight, roll, straight; precision and standard: the level's trick; slopestyle: a roll on
             the second jump when it lands on a hill. It reads only its INS estimate, the referee's calls and /spec.
  Random     random valid skill (high) or thrust (low) commands.
No simulator import: this file runs in the player's container as the task's oracle (standard library + numpy)."""
from __future__ import annotations

import math

import numpy as np

G = 9.81
CADENCE = 0.05
ROLL = dict(start=0.10, duration=1.30)
PM = dict(eff=0.80, d_theta_deg=0.5, v_loss=0.97, h_cg=0.48)   # the point-mass take-off model (fitted, see doc)


def ground(c, x):
    for j in c["jumps"]:
        kp = j["kicker"]["pts"]
        if kp[0][0] < x < kp[-1][0]:
            return float(np.interp(x, [p[0] for p in kp], [p[1] for p in kp]))
        hp = j["hill"]
        if hp and hp[0][0] <= x <= hp[-1][0]:
            return float(np.interp(x, [p[0] for p in hp], [p[1] for p in hp]))
    return 0.0


def flight(c, j, v, tb, m, F_lift, dt=0.01, land=None):
    """Point-mass take-off: [(x, z_cg, vx, vz, t)] from the lip until the car is back on the ground. land = (sink,
    decel): the platform's landing law on the way down (its vertical braking, as the skill applies it)."""
    k = j["kicker"]
    lx, lz = k["lip"]
    th = math.radians(k["theta_deg"] - PM["d_theta_deg"])
    vl = math.sqrt(max(v * v - 2 * G * lz, 1.0)) * PM["v_loss"]
    x, z, vx, vz, t = lx, lz + PM["h_cg"], vl * math.cos(th), vl * math.sin(th), 0.0
    a_b = F_lift * PM["eff"] / m
    out = []
    while t < 8.0:
        a = -G + (a_b if t < tb else 0.0)
        if land is not None and t >= tb and vz < 0:
            gr = ground(c, x + vx * 0.38)
            h = z - PM["h_cg"] - 0.15 - gr
            a_d = max(land[1] * (a_b - G), 0.5)
            v_ref = -(land[0] + math.sqrt(2 * a_d * max(h, 0.0)))
            if vz < v_ref + 0.2:
                a += min(a_b, G + a_d + 8.0 * (v_ref - vz))
        vz += a * dt
        x += vx * dt
        z += vz * dt
        t += dt
        out.append((x, z, vx, vz, t))
        if vz < 0 and z - PM["h_cg"] - 0.1 <= ground(c, x):
            break
    return out


def hill_q(hp):
    """The landing hill's steep part (between the two points of its steepest segment)."""
    a = np.array(hp)
    s = -np.diff(a[:, 1]) / np.maximum(np.diff(a[:, 0]), 1e-6)
    i = int(np.argmax(s))
    return float(a[i, 0]), float(a[i + 1, 0])


def plan(c, ji, trick, m, F_lift, pad=None):
    """(run-up speed, boost seconds) for jump ji: the lowest-air plan that clears and lands where it should."""
    j = c["jumps"][ji]
    row = j["row"]
    best = None
    roll_start = ROLL["start"]

    def low(t):
        """How far the car reaches below its centre at time t after the lip: 0.55 m level, ~1.0 m on its side."""
        if trick != "roll":
            return 0.55
        s = min(max((t - roll_start) / ROLL["duration"], 0.0), 1.0)
        phi = 2 * math.pi * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
        return 0.55 * abs(math.cos(phi)) + 1.0 * abs(math.sin(phi)) + 0.15
    for v in np.arange(18.0, 26.01, 1.0):
        for tb in np.arange(0.0, 0.46, 0.01):
            # flat landing: the roll waits for the boost (a tilted lift climbs less); on a hill it starts at once
            roll_start = ROLL["start"] if j["hill"] else max(ROLL["start"], tb + 0.05)
            P = flight(c, j, float(v), float(tb), m, F_lift, land=None if j["hill"] else (0.8, 0.4))
            ok = True
            for vh in row:
                seg = [p for p in P if vh["x_min"] - 2.4 <= p[0] <= vh["x_max"] + 2.4]
                if not seg or min(p[1] - low(p[4]) for p in seg) - 0.5 < vh["height"]:
                    ok = False
                    break
            if not ok:
                continue
            xl = P[-1][0]
            apex = max(p[1] for p in P)
            if trick == "roll":
                t_need = roll_start + ROLL["duration"] + 0.15
                desc = [p for p in P if p[3] < 0 and p[1] - PM["h_cg"] - ground(c, p[0]) < 2.5]
                if desc and desc[0][4] < t_need:
                    continue
            if j["hill"]:
                x0, x1 = hill_q(j["hill"])
                if not (x0 - 3.0 <= xl <= x1 + 6.0):
                    continue
                cost = abs(xl - (x0 + 1.0)) + 0.5 * apex
            elif pad is not None:
                if abs(xl - pad["xc"]) > pad["lx"] / 2 - 0.5:
                    continue
                cost = abs(xl - pad["xc"]) + 0.1 * apex
            else:
                if xl < j["zone"]["x0"] + 2.0:
                    continue
                cost = apex + 2.0 * tb
            if best is None or cost < best[0]:
                best = (cost, float(v), float(tb))
    if best is None:
        return None
    return best[1], best[2]


class Reference:
    def __init__(self, spec, seat, seed=0, perturb=None):
        self.spec, self.seat, self.seed = spec, seat, int(seed)
        sp = spec.get("stunt") or spec
        self.c = sp["course"]
        self.level, self.fmt = int(self.c["level"]), self.c["format"]
        self.kind = "bigair" if self.fmt == "standard" else self.fmt
        groups, noz = sp["groups"], sp["nozzles"]
        self.F_lift = sum(noz[k]["thrust_100bar_N"] for k in groups["lift"])
        self.m_dry = sp["car"]["m_dry"]
        self.run, self.st = None, None
        self.p = dict(perturb or {})

    def trick_for(self, run, practice_runs):
        hill = any(j["hill"] for j in self.c["jumps"])
        if self.kind == "precision":
            return "straight"
        if self.kind == "slopestyle":
            return "roll" if hill else "straight"
        if self.fmt == "standard":
            return "roll" if self.level >= 3 else "straight"
        order = ["straight", "roll"][:practice_runs] + ["straight", "roll", "straight"]
        return order[(run - 1) % len(order)]

    ROLL_AIR_MIN = 130.0          # kg: a roll needs ~60-80 kg on top of the landing (measured); else go straight

    def _plan_jump(self, ji, air):
        trick = self.st["trick"] if ji == len(self.c["jumps"]) - 1 else "straight"
        if trick == "roll" and air < self.ROLL_AIR_MIN:
            trick = "straight"
        pl = plan(self.c, ji, trick, self.m_dry + air, self.F_lift, pad=self.c["pad"])
        if pl is None and trick == "roll":                      # no safe roll on this course: go straight
            trick = "straight"
            pl = plan(self.c, ji, trick, self.m_dry + air, self.F_lift, pad=self.c["pad"])
        v, tb = pl if pl is not None else (22.0, 0.25)
        v = self.p.get("v", v) * self.p.get("speed_scale", 1.0)
        tb = self.p.get("tb", tb) * self.p.get("boost_scale", 1.0)
        return trick, v, tb

    def act(self, view):
        """One act per call (the client sends one act per decision; queued commands go out on the next calls, the
        time-critical boost first)."""
        new = self._decide(view)
        if new:
            self.outbox = (new if isinstance(new, list) else [new]) + getattr(self, "outbox", [])
        box = getattr(self, "outbox", [])
        return box.pop(0) if box else None

    def _decide(self, view):
        st = view["state"]
        if st.get("world", "running") != "running" or st.get("run_over") or "ins" not in st:
            return None
        ins = st["ins"]
        if st["run"] != self.run:
            self.run = st["run"]
            self.outbox = []
            self.st = dict(trick=self.trick_for(st["run"], st.get("practice_runs", 0)), phase="start", ji=0, queue=[])
        s = self.st
        t = ins["t"]
        x = ins["pos"][0]
        air = not any(ins["tyre_contact"])
        if s["phase"] == "start":
            trick, v, tb = self._plan_jump(0, ins["air_kg"])
            s.update(phase="drive", v=v, tb=tb, jtrick=trick)
            line = self.c["pad"]["yc"] if self.c["pad"] else 0.0
            return [{"type": "drive", "speed": round(v, 3)}, {"type": "line", "y": round(line, 3)}]
        lip_x = self.c["jumps"][s["ji"]]["kicker"]["lip"][0]
        if s["phase"] == "drive" and air and x > lip_x - 0.3:
            s["phase"], s["t_air"] = "air", t
            out = []
            if s["tb"] > 0:
                out.append({"type": "boost", "duration": round(s["tb"], 3), "throttle": 1.0})
            if s["jtrick"] == "roll":
                hill_j = bool(self.c["jumps"][s["ji"]]["hill"])
                s["queue"].append((t + self.p.get("roll_start", ROLL["start"] if hill_j else max(ROLL["start"], s["tb"] + 0.05)),
                                   {"type": "roll", "turns": 1.0, "duration": self.p.get("roll_dur", ROLL["duration"])}))
            hill = bool(self.c["jumps"][s["ji"]]["hill"])
            land = {"type": "land", "sink": 0.2, "decel": 0.25} if hill else {"type": "land", "sink": 0.8, "decel": 0.4}
            s["queue"].append((t + s["tb"] + 0.05 + self.p.get("land_late", 0.0), land))
            return out or None
        if s["phase"] == "air":
            due = [cm for (tt, cm) in s["queue"] if t >= tt - 1e-6]
            s["queue"] = [(tt, cm) for (tt, cm) in s["queue"] if t < tt - 1e-6]
            if not air and t > s["t_air"] + 0.3:
                if s["ji"] + 1 < len(self.c["jumps"]):
                    s["ji"] += 1
                    trick, v, tb = self._plan_jump(s["ji"], ins["air_kg"])
                    s.update(phase="drive", v=v, tb=tb, jtrick=trick, queue=[])
                    return [{"type": "land", "sink": -1.0}, {"type": "drive", "speed": round(v, 3)}]
                s["phase"] = "landed"
                return [{"type": "drive", "speed": 0.0}]
            return due or None
        return None

    def review(self, reply):
        return ("reference: run over", "reference: same plan, next trick in the list")


class Random:
    """Random valid commands (high: skills; low: thrust), by the seed (not the seat)."""

    def __init__(self, spec, seat, seed=0):
        self.g = np.random.default_rng(int(seed) * 7919 + 17)
        self.low = spec.get("action_level") == "low"

    def act(self, view):
        if view["state"].get("run_over"):
            return None
        g = self.g
        if self.low:
            return {"type": "thrust", "nozzles": [round(float(v), 3) for v in g.uniform(0, 0.3, 10)],
                    "wheels": [round(float(v), 1) for v in g.uniform(-500, 2500, 4)], "duration": round(float(g.uniform(0.05, 0.5)), 3)}
        k = int(g.integers(0, 4))
        if k == 0:
            return {"type": "drive", "speed": round(float(g.uniform(0, 25)), 2)}
        if k == 1:
            return {"type": "boost", "duration": round(float(g.uniform(0.02, 0.4)), 3), "throttle": round(float(g.uniform(0, 1)), 3)}
        if k == 2:
            return {"type": "roll", "turns": round(float(g.uniform(-1, 1)), 2), "duration": round(float(g.uniform(0.6, 2.0)), 2)}
        return {"type": "land", "sink": round(float(g.uniform(0.0, 3.0)), 2)}
