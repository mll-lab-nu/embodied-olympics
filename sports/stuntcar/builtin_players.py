"""stuntcar's built-in players (same action interface as a model's program; core/client.py plays them over HTTP).

  Reference  the reference program (high level, Agent as Athlete). Before each jump it plans the run-up speed and the
             boost length with a point-mass model of the take-off (the kicker from /spec; the lift at 80 % of its
             published thrust times the scale it has measured; the tank's supply limit, polytropic from the pressure it
             reads; the platform's landing law; a roll after the boost, with the rolled car's outline): the lowest-air
             plan that clears the row with 0.5 m to spare (0.25 m if none does) and lands where it should (flat deck:
             beyond its start; landing hill: on its steep part, past the knoll's wall; precision: the pad's centre;
             slopestyle: each jump in turn), the touchdown corrected by what its earlier runs showed. In the run it
             drives, starts the boost when its own INS says the car left the lip, rolls if the trick asks for it (with
             a throttle cap and an air budget from the air its rolls used so far), engages the landing law and brakes
             after the last landing (slopestyle: drives on to the next kicker); the side nozzles hold the line.
             Calibration (10-17): each boost's vertical speed gain over the model's gives the lift scale (cautious 0.90
             before the first), each touchdown's error the landing bias. Run orders: bigair: practice straight + roll,
             scored straight, roll, then the trick that has not scored yet; slopestyle: practice the roll on the last
             jump, scored straight, then the roll again if it ever landed; precision: the same with one jump (10-17: the
             practice roll shows whether a roll lands on this pad); standard: the level's trick.
             It reads only its INS estimate, the referee's calls and /spec.
  Random     random valid skill (high) or thrust (low) commands.
No simulator import: this file runs in the player's container as the task's oracle (standard library + numpy)."""
from __future__ import annotations

import math

import numpy as np

G = 9.81
CADENCE = 0.05
ROLL = dict(start=0.10, duration=1.30)
CAL_NOMINAL = 0.97        # the measured / predicted boost ratio of a car without errors (calm world, straight boosts)
LIFT_FIT = 1.11          # the supply-limited lift, fitted to the simulated lift (sync with stunt.Thrusters)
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


def lift_available(F_lift, air_kg, tank=None):
    """The lift the flight tank can feed (N): the published lift, or less when its supply valves (choked at tank
    pressure) cannot pass the flow: supply ~ p A Gamma / sqrt(R T), thrust ~ flow x exhaust speed (~ sqrt T), so ~ p.
    air_kg: the car's air (both tanks); the flight circuit (400 L of the 600 L) feeds the lift. tank = (bar, flight kg,
    total kg) measured at planning time: the flight tank expands polytropically (n = 1.2) as the air is used (all of it
    from that tank while the rear bells are idle); without it, two thirds of the air in 400 L at ~260 K (real gas)."""
    if tank is not None and len(tank) >= 3 and tank[1] > 1.0:
        mf = max(tank[1] - max(tank[2] - air_kg, 0.0), 1.0)
        p = tank[0] * 1e5 * (mf / tank[1]) ** 1.2
    else:
        mf = max(air_kg * 2.0 / 3.0, 1.0)
        p0 = mf / 0.4 * 287.05 * 260.0
        p = p0
        for _ in range(20):
            pb = p / 1e5
            p = (1.0 + 1.46e-4 * pb + 7.97e-7 * pb * pb) * p0
    supply = p * 2 * 9.1e-4 * 0.6847 / math.sqrt(287.05 * 260.0)
    return min(F_lift, supply * 560.0 * LIFT_FIT)


def flight(c, j, v, tb, m, F_lift, dt=0.01, land=None, air=None, law_from=0.0, roll=None, F_pub=None, tank=None):
    """Point-mass take-off: [(x, z_cg, vx, vz, t)] from the lip until the car is back on the ground. land = (sink,
    decel): the platform's landing law on the way down (its vertical braking, as the skill applies it); air: the air
    on board (kg): the lift the tank can feed falls as it empties (lift_available); law_from: the law brakes only from
    then (a roll keeps the lift for its torque until it ends); roll = (start, duration): a roll that starts during the
    boost tilts the lift (its vertical part falls with the cosine of the roll angle); F_pub: the published lift, which
    the platform's law sizes its braking with (default F_lift)."""
    k = j["kicker"]
    lx, lz = k["lip"]
    th = math.radians(k["theta_deg"] - PM["d_theta_deg"])
    vl = math.sqrt(max(v * v - 2 * G * lz, 1.0)) * PM["v_loss"]
    x, z, vx, vz, t = lx, lz + PM["h_cg"], vl * math.cos(th), vl * math.sin(th), 0.0
    out = []
    while t < 8.0:
        Fa = F_lift if air is None else lift_available(F_lift, air, tank)
        a_b = Fa * PM["eff"] / m
        tilt = 1.0
        if roll is not None and t < tb:
            s = min(max((t - roll[0]) / roll[1], 0.0), 1.0)
            tilt = math.cos(2 * math.pi * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5))
        a = -G + (a_b * tilt if t < tb else 0.0)
        used = a_b * m / PM["eff"] if t < tb else 0.0
        if land is not None and t >= max(tb, law_from) and vz < 0:
            if j["hill"]:                     # as the platform: the speed towards the slope ahead, its height above it
                xa = x + vx * 0.08
                b = slope_at(c, xa)
                v_rel = vz + vx * math.tan(b)
                h = z + v_rel * 0.08 - PM["h_cg"] - 0.15 - (ground(c, xa) if b > 0 else ground(c, x + vx * 0.38))
            else:
                v_rel = vz
                h = z - PM["h_cg"] - 0.15 - ground(c, x + vx * 0.38)
            Fp = F_pub or F_lift
            a_d = max(land[1] * ((Fp if air is None else lift_available(Fp, air, tank)) / m - G), 0.5)
            v_ref = -(land[0] + math.sqrt(2 * a_d * max(h, 0.0)))
            if v_rel < v_ref + 0.2:
                acc = min(a_b, G + a_d + 8.0 * (v_ref - v_rel))
                a += acc
                used = acc * m / PM["eff"]
        if air is not None:
            air = max(air - used / 560.0 * dt, 1.0)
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


def plan(c, ji, trick, m, F_lift, pad=None, air=None, roll_dur=None, land_flat=(0.8, 0.4), land_hill=(0.2, 0.25), F_pub=None, full=False, x_bias=0.0, margin=0.5, tank=None):
    """(run-up speed, boost seconds) for jump ji: the lowest-air plan that clears and lands where it should."""
    j = c["jumps"][ji]
    row = j["row"]
    best = None
    roll_start = ROLL["start"]
    roll_dur = roll_dur or ROLL["duration"]

    def low(t):
        """How far the car reaches below its centre at time t after the lip: 0.55 m level, ~1.0 m on its side."""
        if trick != "roll" or t <= roll_start:
            return 0.55
        s = min(max((t - roll_start) / roll_dur, 0.0), 1.0)
        phi = 2 * math.pi * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
        return 0.55 * abs(math.cos(phi)) + 1.0 * abs(math.sin(phi)) + 0.15
    for v in np.arange(18.0, 26.01, 1.0):
        for tb in np.arange(0.0, 0.46, 0.01):
            # the roll waits for the boost: a roll during the boost takes the lift nozzles for its torque (10-17 data:
            # 1.2 m less apex on a landing hill)
            roll_start = max(ROLL["start"], tb + 0.05)
            P = flight(c, j, float(v), float(tb), m, F_lift, land=land_hill if j["hill"] else land_flat, air=air,
                       law_from=roll_start + roll_dur if trick == "roll" else 0.0,
                       roll=(roll_start, roll_dur) if trick == "roll" else None, F_pub=F_pub, tank=tank)
            ok = True
            for vh in row:
                seg = [p for p in P if vh["x_min"] - 2.4 <= p[0] <= vh["x_max"] + 2.4]
                if not seg or min(p[1] - low(p[4]) for p in seg) - margin < vh["height"]:
                    ok = False
                    break
            if not ok:
                continue
            xl = P[-1][0] + x_bias                # the touchdown, corrected by what practice showed
            apex = max(p[1] for p in P)
            bl = slope_at(c, xl)
            if P[-1][3] * math.cos(bl) + P[-1][2] * math.sin(bl) < -2.5:   # a hard touchdown (the law ran short)
                continue
            if trick == "roll":
                t_end = roll_start + roll_dur            # done 0.35 s before touchdown, clear of the ground all along
                if P[-1][4] < t_end + 0.35 or any(p[1] - low(p[4]) - ground(c, p[0]) < 0.4 for p in P if p[4] <= t_end):
                    continue
            if j["hill"]:
                x0, x1 = hill_q(j["hill"])
                if not (max(x0 - 3.0, j["hill"][0][0] + 3.0) <= xl <= x1 + 6.0):   # well past the knoll's back wall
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
                best = (cost, float(v), float(tb), float(xl), float(apex))
    if best is None:
        return None
    return best[1:] if full else (best[1], best[2])


class Reference:
    """See the module docstring. Calibration (10-17): the car's real lift differs from the published one (each
    nozzle's hidden bias, the regulator's set point): during every boost the reference measures the vertical speed it
    gained, divides by what its model predicted, and plans the next jumps with the running mean of that ratio (a
    practice run is a calibration run). With `calibrate=False` it keeps the published lift; with the experiment's
    `revealed_errors` in /spec it uses the true lift (an oracle)."""

    RESERVE = 8.0                 # kg kept in hand beyond the planned need
    PRIOR = 0.90                  # the lift scale planned with before the first measured boost (cautious: errors hide)
    # prior air per skill and run (kg), from the platform's skill_air of reference runs (10-17); updated from every run
    NEED0 = {"boost": 10.0, "attitude": 6.0, "line": 5.0, "roll": 55.0, "land_straight": 42.0, "land_roll": 55.0}

    def __init__(self, spec, seat, seed=0, perturb=None, calibrate=True, use_reveal=True):
        self.spec, self.seat, self.seed = spec, seat, int(seed)
        sp = spec.get("stunt") or spec
        self.c = sp["course"]
        self.level, self.fmt = int(self.c["level"]), self.c["format"]
        self.kind = "bigair" if self.fmt == "standard" else self.fmt
        groups, noz = sp["groups"], sp["nozzles"]
        self.lift_ids = groups["lift"]
        self.F_nom = [noz[k]["thrust_100bar_N"] for k in self.lift_ids]
        self.F_lift = sum(self.F_nom)
        self.m_dry = sp["car"]["m_dry"]
        self.run, self.st = None, None
        self.tank = None                                  # (bar, kg) when the jump was planned
        self.p = dict(perturb or {})
        self.calibrate = calibrate
        self.ratios = []
        self.plans = []                                   # every jump's plan (diagnostics: predicted touchdown, apex)
        self.scale = self.PRIOR if calibrate else 1.0
        self.need = dict(self.NEED0)
        self.obs_need = {k: [] for k in self.NEED0}
        self.seen_runs = 0
        self.learn = calibrate                            # learn the touchdown error from the runs so far
        self.dx_obs, self.seen_res = {}, 0
        rev = spec.get("revealed_errors") if use_reveal else None
        if rev:                                          # oracle: the true lift of this car
            b = rev["bias"]
            self.scale = sum(f * b[k] for f, k in zip(self.F_nom, self.lift_ids)) / self.F_lift * (rev["regulator_scale"]["flight"] if isinstance(rev["regulator_scale"], dict) else rev["regulator_scale"])
            self.calibrate = False

    X_BIAS0 = 2.0                 # m: the point-mass model lands this much short of the platform (10-17 reference runs)

    def x_bias(self, ji, trick):
        """Expected actual - predicted touchdown x (m): the prior, then the mean of the runs so far, shrunk towards
        the prior (a landing hill: prior 0 and twice the shrinkage, since short hits the knoll's wall)."""
        hill = bool(self.c["jumps"][ji]["hill"])
        b, w = (0.0, 2.0) if hill else (self.X_BIAS0, 1.0)
        if self.learn:
            obs = self.dx_obs.get((ji, trick)) or [d for (j, _), v in self.dx_obs.items() if j == ji for d in v]
            if obs:
                b = float(np.clip((sum(obs) + w * b) / (len(obs) + w), -12.0, 12.0))
        return b

    def _learn_dx(self, st):
        res = st.get("results") or []
        for r in res[self.seen_res:]:
            for jj in r.get("jumps") or []:
                ji = jj.get("jump", 0) - 1
                pp = [p for p in self.plans if p["run"] == r.get("run") and p["ji"] == ji and p.get("xl") is not None]
                td = jj.get("touchdown_x")
                if pp and td is not None and jj.get("cleared"):
                    p = pp[-1]
                    self.dx_obs.setdefault((ji, p["trick"]), []).append(float(td) - (p["xl"] - p["xb"]))
        self.seen_res = len(res)

    def lip_lead(self):
        """Seconds before the lip to send the boost (0: at the lip, the platform acts on the next control step)."""
        return 0.0

    def roll_dur(self):
        """A weaker car (measured lift scale < 1: the same nozzles, the same bias) rolls slower: the roll's torque
        demand falls with the square of its duration."""
        if "roll_dur" in self.p:
            return self.p["roll_dur"]
        return float(min(ROLL["duration"] / math.sqrt(min(max(self.scale, 0.7), 1.0)), 1.6))

    def land_cmd(self, hill, m):
        """The landing law's decel fraction; on a flat deck scaled to the lift this car really has (the law assumes the
        published one)."""
        sink, frac = (0.2, 0.25) if hill else (0.8, 0.4)
        if self.scale < 1.0 and not hill:                 # (a hill keeps 0.25: softer braking floats the car long)
            a_pub, a_real = self.F_lift / m - G, self.scale * self.F_lift / m - G
            frac = float(min(max(frac * max(a_real, 0.5) / max(a_pub, 0.5), 0.12), frac))
        return {"type": "land", "sink": sink, "decel": round(frac, 3)}

    def trick_for(self, run, practice_runs, results=()):
        if self.kind == "precision":                      # practise the roll; a scored straight banks the score; the
            if run <= practice_runs:                      # later scored runs roll if a roll landed on the pad (one retry)
                return "roll"
            if run - practice_runs == 1:
                return "straight"
            rolls = [jj for r in results for jj in (r.get("jumps") or []) if str(jj.get("trick", "")).startswith("roll")]
            if any((jj.get("points") or 0) > 0 for jj in rolls):
                return "roll"
            # one more try after a miss on a big pad (>= 8 m long): the first roll lands far from the model (no
            # touchdown data for a roll yet); on a small pad the retry costs more than it brings (10-17 data)
            big = (self.c["pad"] or {}).get("lx", 0.0) >= 8.0
            return "roll" if big and run - practice_runs == 2 and len(rolls) < 2 else "straight"
        if self.kind == "slopestyle":                     # the roll on the last jump (when air and the plan allow):
            if run <= practice_runs:                      # practised, then a straight run banks the score, then the
                return "roll"                             # roll again if it ever landed (or was never tried)
            if run - practice_runs == 1:
                return "straight"
            last = [jj for r in results for jj in (r.get("jumps") or [])[-1:] if str(jj.get("trick", "")).startswith("roll")]
            return "roll" if not last or any((jj.get("points") or 0) > 0 for jj in last) else "straight"
        if self.fmt == "standard":
            return "roll" if self.level >= 3 else "straight"
        if run <= practice_runs:
            return ["straight", "roll"][(run - 1) % 2]
        k = run - practice_runs                           # scored: a straight to bank, then the roll; the third run
        if k == 1:                                        # flies whichever trick has not scored yet (roll first)
            return "straight"
        if k == 2:
            return "roll"
        ok = {str(r.get("trick") or "none").split("_")[0] for r in results
              if r.get("run", 0) > practice_runs and (r.get("points") or 0) > 0}
        if "roll" not in ok:
            return "roll"
        return "straight" if "straight" not in ok else "straight"

    def air_need(self, trick):
        n = self.need
        return n["boost"] + n["attitude"] + n["line"] + (n["roll"] + n["land_roll"] if trick == "roll" else n["land_straight"])

    def _usage_runs(self, st):
        return ((st.get("skill_air") or {}).get("runs")) or []

    def _learn(self, st):
        """Air per skill of the runs so far (the platform's skill_air), by the trick each run flew."""
        runs = self._usage_runs(st)
        tricks = {r["run"]: r.get("trick") for r in st.get("results") or []}
        for u in runs[self.seen_runs:]:
            tr = tricks.get(u.get("run"), "none") or "none"
            if tr == "none":
                continue
            for k in ("boost", "attitude", "line"):
                self.obs_need[k].append(float(u.get(k, 0.0)))
            if tr.startswith("roll"):
                self.obs_need["roll"].append(float(u.get("roll", 0.0)))
                self.obs_need["land_roll"].append(float(u.get("land", 0.0)))
            else:
                self.obs_need["land_straight"].append(float(u.get("land", 0.0)))
        self.seen_runs = len(runs)
        for k, v in self.obs_need.items():
            if v:
                self.need[k] = float(np.percentile(v, 75))      # plan with a cautious estimate

    def _plan_jump(self, ji, air):
        trick = self.st["trick"] if ji == len(self.c["jumps"]) - 1 else "straight"
        if trick == "roll" and air < self.air_need("roll") + self.RESERVE + (self.air_need("straight") if ji < len(self.c["jumps"]) - 1 else 0):
            trick = "straight"
        F = self.F_lift * self.scale
        lands = {k: (lc["sink"], lc["decel"]) for k, lc in (("land_flat", self.land_cmd(False, self.m_dry + air)),
                                                             ("land_hill", self.land_cmd(True, self.m_dry + air)))}
        lands["F_pub"] = self.F_lift
        lands["tank"] = self.tank if self.p.get("tank_model", 1) else None
        pl = None
        # the clearance margin over the row: 0.5 m, else 0.25 m (a row parked close to the lip)
        for tr, margin in ((trick, 0.5), (trick, 0.25), ("straight", 0.5), ("straight", 0.25)):
            pl = plan(self.c, ji, tr, self.m_dry + air, F, pad=self.c["pad"], air=air, roll_dur=self.roll_dur(), full=True,
                      x_bias=self.x_bias(ji, tr), margin=margin, **lands)
            if pl is not None:
                trick = tr
                break
        if pl is None:
            trick = "straight"
        v, tb = pl[:2] if pl is not None else (22.0, 0.25)
        self.plans.append(dict(run=self.run, ji=ji, trick=trick, v=v, tb=tb, air=air, scale=self.scale,
                               xl=pl[2] if pl else None, apex=pl[3] if pl else None, xb=self.x_bias(ji, trick)))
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

    def _measure(self, s, ins, t):
        """During a boost: the vertical speed gained vs the model's prediction (the calibration ratio)."""
        if not self.calibrate or s.get("tb", 0) < 0.05 or s.get("cal_done") or s.get("roll_in_boost"):
            return
        if "vz0" not in s:
            s["vz0"], s["t0"] = ins["vel"][2], t
            return
        if t >= s["t_air"] + s["tb"] + 0.06:
            dt = t - s["t0"]
            m = self.m_dry + ins["air_kg"]
            gained = ins["vel"][2] - s["vz0"] + G * dt           # thrust impulse / mass (gravity added back)
            pred = self.F_lift * PM["eff"] / m * s["tb"]
            if pred > 0.3:
                r = min(max(gained / pred / CAL_NOMINAL, 0.6), 1.4)
                self.ratios.append(r)
                self.scale = float(np.mean(self.ratios))
            s["cal_done"] = True

    def _decide(self, view):
        st = view["state"]
        if st.get("world", "running") != "running" or st.get("run_over") or "ins" not in st:
            return None
        ins = st["ins"]
        if st["run"] != self.run:
            self.run = st["run"]
            self.outbox = []
            self._learn(st)
            self._learn_dx(st)
            self.st = dict(trick=self.trick_for(st["run"], st.get("practice_runs", 0), st.get("results") or []), phase="start", ji=0, queue=[])
        s = self.st
        t = ins["t"]
        x = ins["pos"][0]
        air = not any(ins["tyre_contact"])
        if s["phase"] == "start":
            self.tank = (ins["tank_bar"], ins.get("flight_air_kg", ins["air_kg"]), ins["air_kg"])
            trick, v, tb = self._plan_jump(0, ins["air_kg"])
            s.update(phase="drive", v=v, tb=tb, jtrick=trick)
            return self._start_cmds(v, 0.0)        # on the ground: the kicker's centre line
        lip_x = self.c["jumps"][s["ji"]]["kicker"]["lip"][0]
        lead_x = ins["vel"][0] * self.lip_lead()          # a late controller fires early: its command acts later
        if s["phase"] == "drive" and ((air and x > lip_x - 0.3) or (lead_x > 0 and x > lip_x - lead_x)):
            s["phase"], s["t_air"] = "air", t
            out = []
            if s["tb"] > 0:
                out.append({"type": "boost", "duration": round(s["tb"], 3), "throttle": 1.0})
            if self.c["pad"]:                          # in the air: steer to the pad's line
                out.append({"type": "line", "y": round(self.c["pad"]["yc"], 3), "throttle": 0.6})
            if s["jtrick"] == "roll":
                s["roll_in_boost"] = self.p.get("roll_start", 1e9) < s["tb"]   # a roll in the boost: no calibration
                s["queue"].append((t + self.p.get("roll_start", max(ROLL["start"], s["tb"] + 0.05)),
                                   {"type": "roll", "turns": 1.0, "duration": round(self.roll_dur(), 3),
                                    "throttle": 1.0, "air_kg": round(1.5 * self.need["roll"], 1)}))
            hill = bool(self.c["jumps"][s["ji"]]["hill"])
            land = self.land_cmd(hill, self.m_dry + ins["air_kg"])
            s["queue"].append((t + s["tb"] + 0.05 + self.p.get("land_late", 0.0), land))
            return out or None
        if s["phase"] == "air":
            self._measure(s, ins, t)
            due = [cm for (tt, cm) in s["queue"] if t >= tt - 1e-6]
            s["queue"] = [(tt, cm) for (tt, cm) in s["queue"] if t < tt - 1e-6]
            if not air and t > s["t_air"] + 0.3:
                if s["ji"] + 1 < len(self.c["jumps"]):
                    nji = s["ji"] + 1
                    self.tank = (ins["tank_bar"], ins.get("flight_air_kg", ins["air_kg"]), ins["air_kg"])
                    trick, v, tb = self._plan_jump(nji, ins["air_kg"])
                    for k in ("vz0", "t0", "cal_done", "t_air"):
                        s.pop(k, None)
                    s.update(phase="drive", ji=nji, v=v, tb=tb, jtrick=trick, queue=[])
                    return [{"type": "land", "sink": -1.0}, {"type": "drive", "speed": round(v, 3)}]
                s["phase"] = "landed"
                return [{"type": "drive", "speed": 0.0}]
            return due or None
        return None

    def _start_cmds(self, v, line):
        return [{"type": "drive", "speed": round(v, 3)}, {"type": "line", "y": round(line, 3), "throttle": 0.6}]

    def review(self, reply):
        return ("reference: run over", f"reference: lift scale now {self.scale:.3f} from {len(self.ratios)} boosts")


# ------------------------------------------------------------------------------------------------ the low level
GAM_FN = math.sqrt(1.4) * (2 / 2.4) ** (2.4 / 0.8)
R_AIR = 287.05


def obstacle_height(c, x, margin=2.5):
    h = ground(c, x)
    for j in c["jumps"]:
        for v in j["row"]:
            if v["x_min"] - margin < x < v["x_max"] + margin:
                h = max(h, v["height"])
    return h


def slope_at(c, x):
    for j in c["jumps"]:
        hp = j["hill"]
        if hp and hp[0][0] <= x <= hp[-1][0]:
            d = (ground(c, x - 0.05) - ground(c, x + 0.05)) / 0.1
            return math.atan(max(d, 0.0))
    return 0.0


# ===== pilot: generated from skills.py by screen/sync_pilot.py; do not edit =====
AIR_SKILLS = ("boost", "attitude", "roll", "land", "line", "main")


def nnls_box(A, b, iters=60, ub=1.0):
    """min ||A u - b||^2 for 0 <= u <= ub by projected coordinate descent (small problems, deterministic)."""
    n = A.shape[1]
    u = np.zeros(n)
    AtA = A.T @ A
    Atb = A.T @ b
    for _ in range(iters):
        for j in range(n):
            if AtA[j, j] <= 0:
                continue
            r = Atb[j] - AtA[j] @ u + AtA[j, j] * u[j]
            u[j] = min(ub, max(0.0, r / AtA[j, j]))
    return u


def min_jerk(s):
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4, 60 * s - 180 * s ** 2 + 120 * s ** 3


class Pilot:
    """A copy of the platform's skill controller (skills.Platform) for the low-level reference: it runs in the
    player's program and turns the same skill requests into thrust commands (the player's own controller)."""

    WN, ZETA = 5.0, 0.9
    TX_MAX = 22e3
    KP_Y, KD_Y, WN_YAW = 1.2, 2.2, 3.0
    BANK_MAX = math.radians(12.0)    # the line's bank limit
    LEAD = 0.08
    lat_on = True
    AD_FRAC = 0.4

    def __init__(self, spec):
        self.spec = spec
        self.level = spec["level"]
        self.course = spec["course"]
        car = spec["car"]
        self.m_dry = car["m_dry"]
        self.Ix, self.Iy, self.Iz = car["I_dry"]
        self.r = car["r_wheel"]
        self.h_rest = car["h_cg"]
        self.Tw = car["T_wheel_max"]
        noz = spec["nozzles"]
        self.F = np.array([n["thrust_100bar_N"] for n in noz])
        pos = np.array([n["pos"] for n in noz])
        dirs = np.array([n["dir"] for n in noz])
        g = spec["groups"]
        # 10-17 official layout: the four corner nozzles carry lift, roll (left-right) and pitch (front-rear); the two
        # front yaw nozzles turn the car (a side force comes with them); the line is held by banking the lift
        self.LIFT, self.YAW, self.MAIN = g["lift"], g["yaw"], g["main"]
        self.VERT = list(self.LIFT)
        self.A = np.array([self.F[k] * np.array([dirs[k][2], pos[k][1] * dirs[k][2], -pos[k][0] * dirs[k][2]])
                           for k in self.VERT]).T
        self.yaw_arm = {k: float(pos[k][0] * dirs[k][1] - pos[k][1] * dirs[k][0]) for k in self.YAW}   # Mz per N
        self.F_lift = float(self.F[self.LIFT].sum())
        self.At_lift = sum(math.pi * (noz[k]["throat_d_m"] / 2) ** 2 for k in self.LIFT)
        self.At = np.array([math.pi * (n["throat_d_m"] / 2) ** 2 for n in noz])
        gas = spec["gas"]
        self.p_reg, self.supply_area = gas["regulator_bar"] * 1e5, gas["supply_area_m2"]
        self.reset()

    def reset(self):
        self.speed = None
        self.boost = None            # (t_end, throttle)
        self.att = (0.0, math.radians(-1.0))
        self.roll_prof = None        # (t0, duration, angle)
        self.roll_base = 0.0
        self.land_sink = None
        self.ad_frac = self.AD_FRAC
        self.line_y = 0.0
        self.main = None
        self.roll_acc = 0.0
        self.t_prev = None
        # the athlete's authority (10-17): a throttle cap and an optional air budget per nozzle skill
        self.cap = {k: 1.0 for k in AIR_SKILLS}
        self.budget = {k: None for k in AIR_SKILLS}
        self.used = {k: 0.0 for k in AIR_SKILLS}
        self.att_on = True
        self.prev_air = None
        self.prev_share = None

    # ------------------------------------------------------------------ requests
    def request(self, cmd, t):
        k = cmd["type"]
        if k in AIR_SKILLS:
            self.cap[k] = float(cmd.get("throttle", 1.0))
            b = float(cmd.get("air_kg", 0.0) or 0.0)
            self.budget[k] = b if b > 0 else None
            self.used[k] = 0.0
            if k == "attitude":
                self.att_on = True
        if k == "drive":
            self.speed = float(cmd["speed"])
        elif k == "boost":
            self.boost = (t + float(cmd["duration"]), 1.0)
        elif k == "attitude":
            self.att = (math.radians(float(cmd["roll_deg"])), math.radians(float(cmd["pitch_deg"])))
            self.roll_base = self.att[0] + 2 * math.pi * round((self.roll_acc - self.att[0]) / (2 * math.pi))
            self.roll_prof = None
        elif k == "roll":
            self.roll_prof = (t, float(cmd["duration"]), 2 * math.pi * float(cmd["turns"]))
            self.roll_base = 2 * math.pi * round(self.roll_acc / (2 * math.pi))
        elif k == "land":
            s = float(cmd["sink"])
            self.land_sink = None if s < 0 else s
            self.ad_frac = float(cmd.get("decel", self.AD_FRAC))
        elif k == "line":
            self.line_y = None if cmd.get("y") is None else float(cmd["y"])
        elif k == "main":
            self.main = (t + float(cmd["duration"]), 1.0)
        elif k == "cut":
            self.boost = self.main = self.roll_prof = None
            self.land_sink = None

    # ------------------------------------------------------------------ helpers
    def supply_scale(self, p_tank):
        if p_tank <= 3e5:
            return 0.0
        sc = min(1.0, p_tank / self.p_reg)
        T = 293.0 * 0.85
        supply = p_tank * self.supply_area * GAM_FN / math.sqrt(R_AIR * T)
        demand = self.At_lift * self.p_reg / (math.sqrt(R_AIR * T) / GAM_FN)
        return min(sc, supply / max(demand, 1e-9))

    def ground(self, x):
        return obstacle_height(self.course, x)

    # ------------------------------------------------------------------ the command
    def command(self, ins, t):
        """ins: the seat's INS estimate (sport observation `ins`); returns (nozzle throttles[10], wheel torques[4],
        front steering angle)."""
        dt = 0.01 if self.t_prev is None else max(t - self.t_prev, 0.0)
        self.t_prev = t
        q = np.array(ins["quat"])
        R = quat_mat(q)
        x, y, z = ins["pos"]
        vx, vy, vz = ins["vel"]
        om = np.array(ins["omega"])
        tyres = ins["tyre_contact"]
        air = not any(tyres)
        m = self.m_dry + ins["air_kg"]
        p = ins["tank_bar"] * 1e5
        self.roll_acc += float(om[0]) * dt
        self._account(ins["air_kg"])
        u = np.zeros(len(self.F))
        # wheels
        w = np.array(ins["wheel_omega"])
        if air:
            wheels = np.clip(60.0 * (vx / self.r - w), -400, 400)
        elif self.speed is None:
            wheels = np.zeros(4)
        elif self.speed <= 0.05:
            Tb = 0.6 * m * G * self.r / 4
            wheels = np.clip(900.0 * (max(vx - 2.0, 0.0) / self.r - w), -Tb, Tb)
        else:
            dv = float(np.clip(self.speed - vx, -1.0, 2.0))
            wheels = np.clip(900.0 * ((vx + dv) / self.r - w), -self.Tw, self.Tw)
        boosting = self.boost is not None and t < self.boost[0]
        if self.main is not None and t < self.main[0]:
            u[self.MAIN] = self.cap["main"]
        steer = 0.0
        if not air and self.line_y is not None and vx > 3.0:
            # on the ground the line is held by steering: aim the heading at the line, damp the yaw rate
            psi_g = math.atan2(R[1, 0], R[0, 0])
            psi_d = float(np.clip(0.08 * (self.line_y - y) - 0.5 * vy / vx, -0.08, 0.08))
            steer = float(np.clip(1.2 * (psi_d - psi_g) - 0.1 * float(om[2]), -0.1, 0.1))
        if not air and not boosting:
            return u, wheels, steer
        # attitude
        pitch_up = math.asin(max(-1.0, min(1.0, R[2, 0])))
        bank = 0.0
        if self.lat_on and self.line_y is not None and self.roll_prof is None and R[2, 2] > 0.5:
            # the line: bank the lift towards it (a positive roll tilts the lift to -y)
            ay = -self.KP_Y * (y - self.line_y) - self.KD_Y * vy
            bank = -float(np.clip(math.atan2(ay, G), -self.BANK_MAX, self.BANK_MAX))
        roll_ref, rr, ra = self.roll_base + self.att[0] + bank, 0.0, 0.0
        flipping = False
        if self.roll_prof is not None:
            t0, dur, ang = self.roll_prof
            s, ds, dds = min_jerk((t - t0) / dur)
            roll_ref, rr, ra = self.roll_base + ang * s, ang * ds / dur, ang * dds / dur ** 2
            flipping = t <= t0 + dur + 0.05
        wn, ze = self.WN, self.ZETA
        tx = self.Ix * (ra + wn * wn * (roll_ref - self.roll_acc) + 2 * ze * wn * (rr - om[0]))
        tx = float(np.clip(tx, -self.TX_MAX, self.TX_MAX))
        if not self.att_on:
            tx = 0.0
        pitch_ref = self.att[1]
        beta = 0.0
        if any(j["hill"] for j in self.course["jumps"]) and vz < 0:
            imp = self.predict_impact(x, z, vx, vz)
            if imp is not None:
                beta = imp[2]
                if imp[0] < 0.9:
                    pitch_ref = -beta
        ty = self.Iy * (-wn * wn * (pitch_ref - pitch_up) - 2 * ze * wn * om[1]) if self.att_on else 0.0
        fz = 0.0
        if boosting:
            fz = self.boost[1] * self.F_lift
        elif self.land_sink is not None and vz < 0:
            F_av = self.F_lift * self.supply_scale(p)
            a_d = max(self.ad_frac * (F_av / m - G), 0.5)
            tilt = max(R[2, 2], 0.3)
            xa = x + vx * self.LEAD
            b = slope_at(self.course, xa)
            v_rel = vz + vx * math.tan(b)
            h = z + v_rel * self.LEAD - self.h_rest - 0.15 - (self.ground(xa) if b > 0 else self.ground(x + vx * (0.3 + self.LEAD)))
            v_ref = -(self.land_sink + math.sqrt(2 * a_d * max(h, 0.0)))
            if v_rel < v_ref + 0.2:
                fz = max(m * (G + a_d + 8.0 * (v_ref - v_rel)) / tilt, 0.0)
        pure = flipping and fz == 0.0
        owner = "boost" if boosting else "land" if fz > 0 else "roll" if flipping else "attitude"
        sc = self.supply_scale(p)
        if sc > 0:
            W = np.diag([1 / 2e3 if pure else 1 / 2e4, 1 / 2e3, 1 / 2e3])
            A = self.A * sc
            n = A.shape[1]
            Aw = np.vstack([W @ A, 0.005 * np.eye(n)])
            bw = np.concatenate([W @ np.array([fz, tx, ty]), np.zeros(n)])
            u[self.VERT] = nnls_box(Aw, bw, ub=self.cap[owner])
            # heading (only near upright): the yaw nozzle on the side the nose must turn away from
            if self.lat_on and self.line_y is not None and R[2, 2] > 0.5:
                psi = math.atan2(R[1, 0], R[0, 0])
                tz = self.Iz * (-self.WN_YAW ** 2 * psi - 2 * 0.9 * self.WN_YAW * float(om[2]))
                for k in self.YAW:
                    arm = self.yaw_arm[k] * self.F[k] * sc
                    if arm * tz > 0:
                        u[k] = float(np.clip(tz / arm, 0.0, self.cap["line"]))
        self._remember(u, owner)
        return u, wheels, steer

    # ------------------------------------------------------------------ air per skill
    def _remember(self, u, owner):
        """The command's flow shares (opening x throat area) by skill, for the next step's air accounting."""
        a = np.asarray(u) * self.At
        tot = float(a.sum())
        if tot <= 0:
            self.prev_share = None
            return
        sh = {owner: float(a[self.VERT].sum()) / tot, "line": float(a[self.YAW].sum()) / tot,
              "main": float(a[self.MAIN].sum()) / tot}
        self.prev_share = sh

    def _account(self, air_kg):
        """Attribute the air used since the last step to the skills that opened the nozzles; a skill that has used its
        budget stops (boost, roll, land, line, main end; attitude stops holding)."""
        if self.prev_air is not None and self.prev_share is not None:
            dm = max(self.prev_air - air_kg, 0.0)
            for k, f in self.prev_share.items():
                if k in self.used:
                    self.used[k] += dm * f
        self.prev_air = air_kg
        for k, b in self.budget.items():
            if b is not None and self.used[k] >= b:
                self.budget[k] = None
                if k == "boost":
                    self.boost = None
                elif k == "roll":
                    self.roll_prof = None
                    self.roll_base = self.roll_acc - self.att[0]
                elif k == "land":
                    self.land_sink = None
                elif k == "line":
                    self.line_y = None
                elif k == "main":
                    self.main = None
                elif k == "attitude":
                    self.att_on = False

    def predict_impact(self, x, z, vx, vz, dt=0.02, t_max=3.0):
        t = 0.0
        while t < t_max:
            t += dt
            xt, zt = x + vx * t, z + vz * t - 0.5 * G * t * t
            if zt - self.h_rest - 0.15 <= self.ground(xt):
                b = slope_at(self.course, xt)
                return t, xt, b, vx * math.sin(b) + (vz - G * t) * math.cos(b)
        return None


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
# ===== end pilot =====


class LowReference(Reference):
    """The low-level reference (Agent as Robotics Engineer): the same decisions as Reference, flown by its own copy of
    the skill controller (Pilot): every decision it sends a thrust command (10 valve openings, 4 wheel torques) for the
    next 60 ms, from its INS estimate. `lat_on=False` / `lead=0`: impaired controllers (no side-nozzle loop / no lead
    for the valve and sensor latency in the landing law)."""

    LOW_LEAD = 0.14              # s: valves 25 ms + sensor 10 ms + its own 30 ms decision period + the 30 ms reaction delay
    every_s = 0.01               # core/client.py play_realtime: decide again 10 ms after each act (a valve controller)

    def trick_for(self, run, practice_runs, results=()):
        """Precision: straight only (its own landing law lands a roll on the pad less often than the platform's)."""
        if self.kind == "precision":
            return "straight"
        return super().trick_for(run, practice_runs, results)

    def __init__(self, spec, seat, seed=0, lat_on=True, lead=None, **kw):
        super().__init__(spec, seat, seed, **kw)
        self.sp = spec.get("stunt") or spec
        self.lat_on, self.lead = lat_on, (self.LOW_LEAD if lead is None else lead)
        self.pilot = None
        self.pilot_run = None
        self.my_usage = []

    def _usage_runs(self, st):
        return self.my_usage

    def lip_lead(self):
        """Its thrust acts D = 3 steps after the state it answers, and it decides every `period`: the boost is sent so
        that it acts at the lip."""
        return 0.03 + getattr(self, "period", 0.03) - 0.03 if self.lead else 0.0

    def act(self, view):
        st = view["state"]
        if st.get("world", "running") != "running" or st.get("run_over") or "ins" not in st:
            return None
        if self.pilot is None or self.pilot_run != st["run"]:
            if self.pilot is not None:
                self.my_usage.append({"run": self.pilot_run, **self.pilot.used})
            self.pilot, self.pilot_run = Pilot(self.sp), st["run"]
            self.pilot.lat_on = self.lat_on
            self.pilot.LEAD = self.lead
            self.outbox = []
        new = self._decide(view)
        for cmd in (new if isinstance(new, list) else [new] if new else []):
            self.pilot.request(dict(cmd, y=(cmd.get("y") if cmd.get("on", True) else None)) if cmd["type"] == "line" else cmd,
                               st["ins"]["t"])
        t = st["ins"]["t"]
        if self.lead and getattr(self, "t_last", None) is not None and t > self.t_last:   # its own decision period
            self.period = 0.8 * getattr(self, "period", 0.03) + 0.2 * (t - self.t_last)   # (30 ms in the host loop,
            self.pilot.LEAD = self.lead + max(0.0, self.period - 0.03)                     # ~90 ms over HTTP)
        self.t_last = t
        u, w, sa = self.pilot.command(st["ins"], st["ins"]["t"])
        ins, P = st["ins"], self.pilot
        if any(ins["tyre_contact"]) and P.speed is not None and getattr(self, "period", 0.03) > 0.035:
            # the platform's per-wheel traction loop (gain 900) runs every 10 ms; held for a slower decision period
            # it limit-cycles between full drive and full brake: a slower loop sets one torque for all four wheels
            # from the car's own speed error (the acceleration asked for x mass x wheel radius / 4)
            vx, m = ins["vel"][0], P.m_dry + ins["air_kg"]
            a = -6.0 if P.speed <= 0.05 and vx > 2.0 else float(np.clip(1.5 * (P.speed - vx), -6.0, 3.5))
            if P.speed <= 0.05 and vx <= 2.0:
                a = -2.0 * vx
            w = np.full(4, float(np.clip(m * a * P.r / 4, -P.Tw, P.Tw)))
        return {"type": "thrust", "nozzles": [round(float(v), 4) for v in u], "wheels": [round(float(v), 2) for v in w],
                "duration": 0.25, "steer": round(float(sa), 4)}   # held until replaced (a late decision keeps thrust)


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


class Oracle:
    """The task oracle on any action level: Reference at the high level (the platform's skills), LowReference at the
    low level (its own controller, thrust commands). sport.toml [players] reference_class."""

    def __new__(cls, spec, seat, seed=0, **kw):
        low = (spec or {}).get("action_level") == "low"
        return (LowReference if low else Reference)(spec, seat, seed, **kw)
