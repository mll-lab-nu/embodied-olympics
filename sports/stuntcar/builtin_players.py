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
  FlatReference  (gen-2, formats trick and distanceflight; the open Engineer tasks' oracle) its own flight controller
             (FlatPilot, a copy of replica.StuntPlatform without the fan). Live (play, 11-01): by the network path
             alone and without images, a thrust command at every control step from the state in the last act's reply,
             rolled forward over the measured steps from that state to the effect, held four loop intervals (0.1-0.3
             s); in-process (act): held 0.1 s, rolled forward by /spec action.layer_delay_steps (0 at its level).
             trickopen (the FIS Big Air rule, 11-01): practice a straight hop and a roll, then scored a left roll, a
             yaw 360, then a retry of the one that did not land, else the right roll; trick: practice the same, then
             scored a right roll, a left roll and an air 180 if both landed, else the roll that did not; distanceflight: a creep on the wheels, the rear bells lit late and closed-loop to 15 m/s
             right before the take-off line, a 6 m hop over the row and a powered landing (replica S6). `plan` forces
             one trick (measurement: straight, roll, roll_left, yaw180, roll2, bigjump).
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
R_AIR = 296.8                # the gas constant of the medium: nitrogen (11-01; was air, 287.05)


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


def bang(s):
    """stuntcar-17: a bang-bang profile (constant acceleration to half way, then constant deceleration) -> s, ds, dds."""
    s = min(max(s, 0.0), 1.0)
    return (2 * s * s, 4 * s, 4.0) if s < 0.5 else (1 - 2 * (1 - s) ** 2, 4 * (1 - s), -4.0)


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
        self.drv = np.array(car.get("driven", (1, 1, 1, 1)), float) * (4.0 / max(sum(car.get("driven", (1, 1, 1, 1))), 1))   # rear-wheel drive (11-01): the four-wheel torque on the driven wheels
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
            return u, np.clip(wheels * self.drv, -self.Tw, self.Tw), steer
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
        return u, np.clip(wheels * self.drv, -self.Tw, self.Tw), steer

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

    LOW_LEAD = 0.14              # s: valves 25 ms + sensor 10 ms + its own 30 ms decision period + its own act latency
                                 # (tuned at the former reaction delay D = 30 ms; kept as the program's own estimate)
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
        """Its thrust acts about 3 steps after the state it answers (its own latency estimate), and it decides every `period`: the boost is sent so
        that it acts at the lip."""
        return 0.03 + getattr(self, "period", 0.03) - 0.03 if self.lead else 0.0

    def act(self, view, lead=None, hold=None):
        """One thrust command for the state in view (in-process: the act takes effect at once, lead = /spec
        action.layer_delay_steps x dt; live: play() passes the measured lead and the command's hold)."""
        st = view["state"]
        if st.get("world", "running") != "running" or st.get("run_over") or "ins" not in st:
            return None
        if lead is not None:
            self.lead = float(lead)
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
            w = np.clip(np.full(4, float(m * a * P.r / 4)) * P.drv, -P.Tw, P.Tw)
        return {"type": "thrust", "nozzles": [round(float(v), 4) for v in u], "wheels": [round(float(v), 2) for v in w],
                "duration": 0.25, "steer": round(float(sa), 4)}   # held until replaced (a late decision keeps thrust)


# ------------------------------------------------------------------------------------------------ gen-2: the flat formats
DT = 0.01


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class FlatPilot:
    """The flight controller (a copy of replica.StuntPlatform without the fan): skill-like requests -> the low-level
    command every decision. Uses only the seat's INS estimate and /spec."""
    WN, ZETA = 6.0, 0.9       # attitude loop (rad/s; replica 8: 6 holds the line with the 30-60 ms loop latency)
    ZEM_MIN_H = 0.0           # m: below this CG height the descent's line guidance falls back to PD (gen-2 latency)
    WZ = 1 / 2e4              # the allocator's weight on the wanted lift (vs 1/2e3 on the torques)
    TX_MAX = 26e3
    K_V = 6.0                 # 1/s vertical speed loop
    H_TD = -0.07              # m: the wheels hang ~0.07 m lower in the air (spring sag), so they touch at h ~ +0.07
    KP_Y, KD_Y = 3.0, 3.5     # the line (y = line_y): wanted side acceleration per m and per m/s
    WN_YAW = 3.0              # rad/s heading loop (front yaw nozzles)
    YAW_A_FRAC = 0.8          # stuntcar-12 yaw_turn: brake at this share of the yaw acceleration measured while spinning up
    YAW_KR = 8.0              # 1/s: the yaw turn's rate loop
    YAW_A_NOM = 2.0           # rad/s^2: the front jets' yaw acceleration assumed until it is measured
    YAW_CAL_SEQ = ((0.4, 1.0, 0.0), (0.8, 0.0, 1.0), (0.4, 1.0, 0.0))   # stuntcar-13: left, right, left (net rate ~0)
    YAW_CAL_SKIP = 0.08       # s: the valve lag at each phase's start, left out of the fit
    YAW_CAL_FRAC = 0.7        # brake at this share of the braking jet's calibrated acceleration (the corners' landing
                              # brake disturbs the yaw late in the turn: 0.8 over-turned 15-30 deg on weak-jet seeds)
    BANK_MAX = math.radians(40.0)  # the line's lift tilt limit
    TILT_H = 1.0              # m: below this the tilt limit falls to 8 deg at touchdown

    def __init__(self, spec):
        car = spec["car"]
        self.m_dry = car["m_dry"]
        self.Ix, self.Iy, self.Iz = car["I_dry"]
        self.r, self.h_rest, self.Tw = car["r_wheel"], car["h_cg"], car["T_wheel_max"]
        self.drv = np.array(car.get("driven", (1, 1, 1, 1)), float) * (4.0 / max(sum(car.get("driven", (1, 1, 1, 1))), 1))   # rear-wheel drive (11-01): the four-wheel torque on the driven wheels
        noz = spec["nozzles"]
        self.F = np.array([n["thrust_100bar_N"] for n in noz])
        # the arms from the centre of mass with a 250 kg fill (/spec car cg_full_body, 11-01: the 400 L tank in the
        # passenger seat puts it right of the centreline)
        pos = np.array([n["pos"] for n in noz]) - np.array(car.get("cg_full_body") or [0.0, 0.0, 0.0])
        dirs = np.array([n["dir"] for n in noz])
        g = spec["groups"]
        self.LIFT, self.YAW, self.MAIN = g["lift"], g["yaw"], g["main"]
        self.A = np.array([self.F[k] * np.array([dirs[k][2], pos[k][1] * dirs[k][2], -pos[k][0] * dirs[k][2]]) for k in self.LIFT]).T
        self.yaw_arm = {k: float(pos[k][0] * dirs[k][1] - pos[k][1] * dirs[k][0]) for k in self.YAW}
        self.main_py = np.array([pos[k][1] for k in self.MAIN])     # stuntcar-17: the rear bells' arms (yaw)
        self.yaw_name = {noz[k]["name"]: k for k in self.YAW}
        self.At = np.array([math.pi * (n["throat_d_m"] / 2) ** 2 for n in noz])
        self.At_lift = float(self.At[self.LIFT].sum())
        gas = spec["gas"]
        self.p_reg, self.supply_area = gas["regulator_bar"] * 1e5, gas["supply_area_m2"]
        self.obst = [v for j in spec["course"]["jumps"] for v in j["row"]]
        self.speed = None
        self.fan_kg = 0.0
        self.vert = None            # dict(mode="hop"|"land", ...)
        self.land = None
        self.roll_prof = None       # (t0, duration, angle)
        self.roll_acc = 0.0
        self.roll_base = 0.0
        self.push = None            # (t_end, throttle)
        self.yawj = None            # (t_end, left, right)
        self.yawt = None            # stuntcar-12: a closed-loop yaw turn to the course axis (yaw_turn)
        self.yawc = None            # stuntcar-13: the yaw-jet calibration in flight (yaw_cal)
        self.cal = {}               # its result: {jet index: yaw acceleration (rad/s^2) from that jet alone}
        self.reorient_after = None  # (t, duration)
        self.roll_pending = None    # a roll that starts at the top of the climb
        self.pitch_prof = None      # (11-01, measurement tricks) a flip: (t0, duration, angle) on the integrated body-y rate
        self.pitch_acc = self.pitch_base = 0.0
        self.pitch_pending = None
        self.tilt = None            # a held bank: dict(deg, dur, at_vz, t0)
        self.seq = None             # stuntcar-17: an attitude sequence (rotations about body axes and holds), see "moves"
        self.seq_pending = None
        self.roll_drift = None      # its predicted side drift (y(t), v(t))
        self.roll_sy = None
        self.main = None            # the rear bells: (t_end, throttle)
        self.n_free = 0             # control steps without tyre contact
        self.debug = None           # a list to log (t, y_ref, ay, roll error, lift accel) into
        self.t_prev = None
        self.line_y = 0.0           # the lateral line held in the air (None = off)
        self.airborne_once = False
        self.descent = False
        self.events = []

    # ------------------------------------------------------------------ requests
    def request(self, cmd, t):
        k = cmd["type"]
        self.events.append(dict(t=round(t, 3), **cmd))
        if k in ("drive", "climb"):
            self.speed = None if cmd.get("speed") is None else float(cmd["speed"])     # None: wheels free
        elif k == "fan":
            self.fan_kg = max(0.0, float(cmd["downforce_kg"]))
        elif k == "fan_off":
            self.fan_kg = 0.0
        elif k == "hop":
            self.vert = dict(mode="hop", H=float(cmd["height"]), v_up=float(cmd.get("v_up", 7.3)), t0=t)
        elif k == "land":
            self.land = dict(sink=float(cmd.get("sink", 1.0)), v_down=float(cmd.get("v_down", 6.0)), decel=float(cmd.get("decel", 3.0)),
                             slow=float(cmd.get("slow", 0.0)), slow_h=float(cmd.get("slow_h", 0.0)),
                             brake_x=bool(cmd.get("brake_x", False)))
        elif k == "roll":
            side = cmd.get("side", "right")
            sgn = -1.0 if side == "right" else 1.0          # the right side rises: a negative rotation about body x
            ang = sgn * 2 * math.pi * float(cmd.get("turns", 1.0))
            dur = float(cmd.get("duration", 1.8))
            # the roll's own side push (the corners that turn the car push along the turning body z) moves the car
            # sideways by a predictable amount (~1 m, the same for any duration): aim off by it beforehand and follow
            # the predicted drift during the roll, so that the car ends the roll on its line
            self.roll_drift = self._roll_drift(ang, dur)
            self.roll_sy = None
            if cmd.get("at_vz") is not None:               # start at the top of the climb (vz falls below at_vz)
                self.roll_pending = dict(ang=ang, dur=dur, at_vz=float(cmd["at_vz"]), vz_top=-1e9)
            else:
                self._start_roll(t, ang, dur)
        elif k == "yaw_jets":
            self.yawj = (t + float(cmd.get("duration", 0.3)), float(cmd.get("left", 0.0)), float(cmd.get("right", 0.0)))
            if cmd.get("at_vz") is not None:            # (11-01) open them at the top of the climb, like a roll
                self.yawj = None
                self.yaw_pending = dict(cmd, vz_top=-1e9)
        elif k == "yaw_turn":                          # stuntcar-12: turns x 360 deg about the vertical, ending on the
            sgn = -1.0 if cmd.get("side", "right") == "right" else 1.0   # course axis (forward or switch), from lift-off
            self.yawt = dict(ang=sgn * 2 * math.pi * float(cmd.get("turns", 1.0)), frac=float(cmd.get("a_frac", self.YAW_A_FRAC)),
                             t0=None, psi=None, psi_u=None, target=None, r0=0.0, a=None,
                             a_brake=None if cmd.get("a_brake") is None else float(cmd["a_brake"]))
        elif k == "yaw_cal":                           # stuntcar-13: from the climb's top, each front jet alone in turn
            self.yawc = dict(seq=[tuple(x) for x in cmd.get("seq", self.YAW_CAL_SEQ)],   # (seconds, left, right)
                             at_vz=float(cmd.get("at_vz", 99.0)), vz_top=-1e9, t0=None, samples=[])   # 99: as soon as
                                                                         # the kick is over (the corners off, coasting)
        elif k == "flip":                              # (11-01, measurement) front (nose down) or back, at the climb's top
            sgn = 1.0 if cmd.get("side", "front") == "front" else -1.0
            self.pitch_pending = dict(ang=sgn * 2 * math.pi * float(cmd.get("turns", 1.0)), dur=float(cmd.get("duration", 1.4)),
                                      at_vz=float(cmd.get("at_vz", 6.0)), vz_top=-1e9)
        elif k == "tilt":                              # (11-01, measurement) hold a bank of deg for dur from the climb's top
            self.tilt = dict(deg=float(cmd.get("deg", 30.0)), dur=float(cmd.get("duration", 1.0)),
                             at_vz=float(cmd.get("at_vz", 3.0)), t0=None, vz_top=-1e9)
        elif k == "moves":                             # stuntcar-17 (STUNTHOLD): from the climb's top (vz below at_vz,
            # past its top speed) a sequence of moves on a reference attitude: ("rot", body axis (3), deg, seconds): a
            # minimum-jerk rotation about the axis (the body axis at the move's start); ("hold", seconds): the attitude
            # held. Tracked on all three axes (the corners: roll and pitch; the front yaw nozzles: yaw), the wheels free
            mv = []
            for m_ in cmd["moves"]:
                if m_[0] == "hold":                     # ("hold", seconds[, "hover"]): hover = the rear bells hold the
                    mv.append(("hover" if len(m_) > 2 and m_[2] == "hover" else "hold", None, 0.0, float(m_[1])))  # height
                else:                                   # ("rot", axis, deg, seconds[, "bang"]): bang = a constant
                    a_ = np.asarray(m_[1], float)       # acceleration then deceleration (peak 4 x angle / T^2,
                    mv.append(("bang" if len(m_) > 4 and m_[4] == "bang" else "rot",   # min-jerk 5.77 x)
                               a_ / max(float(np.linalg.norm(a_)), 1e-9), math.radians(float(m_[2])), float(m_[3])))
            if cmd.get("aim") and getattr(self, "seq_aim", None) is None:
                self.seq_aim = self._seq_drift(mv)
            self.seq_pending = dict(moves=mv, at_vz=float(cmd.get("at_vz", 6.0)), vz_top=-1e9, t0=None,
                                    keep_vx=bool(cmd.get("keep_vx", False)), support=bool(cmd.get("support", False)),
                                    kick=bool(cmd.get("kick", False)))
        elif k == "release":
            self.fan_kg = 0.0
            self.speed = None
            ps = float(cmd.get("push_s", 0.15))
            self.push = (t + ps, float(cmd.get("push", 0.35)))
            self.reorient_after = (t + float(cmd.get("reorient_at", 0.0)), float(cmd.get("duration", 1.1)))
        elif k == "reorient":
            self.reorient_after = (t, float(cmd.get("duration", 1.1)))
        elif k == "main":
            self.main = (t + float(cmd.get("duration", 1.0)), float(cmd.get("throttle", 1.0)))
        elif k == "cut":
            self.vert = self.land = self.roll_prof = self.push = self.yawj = self.main = self.yawt = None
            self.seq = self.seq_pending = None

    # ------------------------------------------------------------------ helpers
    def supply_scale(self, p_tank):
        if p_tank <= 3e5:
            return 0.0
        sc = min(1.0, p_tank / self.p_reg)
        T = 293.0 * 0.85
        supply = p_tank * self.supply_area * GAM_FN / math.sqrt(R_AIR * T)
        demand = self.At_lift * self.p_reg / (math.sqrt(R_AIR * T) / GAM_FN)
        return min(sc, supply / max(demand, 1e-9))

    def floor_under(self, x, vx):
        """The height the descent must stay above at x (and a little ahead): a parked vehicle's top + 0.6 m while the
        car's outline (half length 2.2 m + 0.4 m) is over it, the floor (0) elsewhere."""
        h = 0.0
        for xx in (x, x + 0.4 * vx):
            for v in self.obst:
                if v["x_min"] - 2.8 <= xx <= v["x_max"] + 3.0:
                    h = max(h, v["height"] + 0.8)
        return h

    def _vref_down(self, L, hh):
        vs = L["sink"] if L["slow"] <= 0 else L["sink"] + (L["slow"] - L["sink"]) * min(hh / max(L["slow_h"], 1e-3), 1.0)
        hb = max(hh - L["slow_h"], 0.0) if L["slow"] > 0 else hh
        return min(L["v_down"], math.sqrt(vs * vs + 2 * L["decel"] * hb))

    def time_to_go(self, h, vz, dt=0.05):
        """Time to touchdown along the descent law from height h (CG above rest) and vertical speed vz."""
        L = self.land
        if L is None:
            return None
        hh, v, t = max(h + self.H_TD, 0.0), vz, 0.0
        while hh > 0.0 and t < 8.0:
            vr = self._vref_down(L, hh)
            v = max(v - G * dt, -vr) if v > -vr else -vr
            hh += v * dt
            t += dt
        return t

    ROLL_IX_SCALE = 1.15      # the roll inertia with the tanks / the published dry value (est.)
    AIM_OFF = False           # (option, off: tried 10-18 b) aim off by the predicted roll drift and follow it
    ROLL_EXTRA = True         # during a roll, add an even push when the turning lift points the way the line needs
    AY_MAX = 6.0              # m/s^2 side acceleration the line may ask for

    def _roll_drift(self, ang, dur, dt=0.01):
        """Predicted side drift (world y, heading +x) of a pure minimum-jerk roll: one side's corners give the torque,
        their push along body z (tilted by the roll) accelerates the car sideways; -> arrays y(t), v(t)."""
        Ix, m = self.Ix * self.ROLL_IX_SCALE, self.m_dry + 250.0
        n = int(round(dur / dt))
        y = v = 0.0
        ys, vs = [0.0], [0.0]
        for k in range(1, n + 1):
            s, ds, dds = min_jerk(k * dt / dur)
            f = abs(Ix * ang * dds / dur ** 2) / 0.70
            v += f * (-math.sin(ang * s)) / m * dt
            y += v * dt
            ys.append(y)
            vs.append(v)
        return np.array(ys), np.array(vs)

    def _start_roll(self, t, ang, dur):
        self.roll_base = self.roll_acc
        self.roll_prof = (t, dur, ang)
        self.roll_pending = None

    def _seq_drift(self, moves, dt=0.02):
        """stuntcar-17 (aim): the side drift (course frame, from wheels-down along +x) the corners' own push gives an
        attitude sequence: every torque about body x / y comes with a push along body z of at least |tx| / 0.7 m +
        |ty| / 1.41 m (one side's / one end's corners) -> (y(t), vy(t)) at dt."""
        m = self.m_dry + 250.0
        q, ys, vs, y, v = np.array([1.0, 0.0, 0.0, 0.0]), [0.0], [0.0], 0.0, 0.0
        for kind, ax, ang, dur in moves:
            n = max(1, int(round(dur / dt)))
            for i in range(1, n + 1):
                if kind in ("rot", "bang"):
                    s_, ds, dds = min_jerk(i / n) if kind == "rot" else bang(i / n)
                    a = ang * s_
                    qq = quat_mul(q, np.concatenate([[math.cos(a / 2)], math.sin(a / 2) * ax]))
                    al = ax * ang * dds / dur ** 2
                    F = abs(self.Ix * self.ROLL_IX_SCALE * al[0]) / 0.70 + abs(self.Iy * al[1]) / 1.41
                    v += F * quat_mat(qq)[1, 2] / m * dt
                y += v * dt
                ys.append(y)
                vs.append(v)
            if kind in ("rot", "bang"):
                q = quat_mul(q, np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * ax]))
        return dict(ys=np.array(ys), vs=np.array(vs), dt=dt)

    def line_ref(self, t, R):
        """The lateral reference (y, vy) now: the line, aimed off before a planned roll, following the roll's drift."""
        if self.line_y is None:
            return None, 0.0
        sa = getattr(self, "seq_aim", None)
        if sa is not None and self.seq_pending is not None and self.airborne_once and abs(float(sa["vs"][-1])) > 0.3:
            return None, -0.5 * (1.0 if R[0, 0] >= 0 else -1.0) * float(sa["vs"][-1])   # the climb: side speed
        if sa is not None and "y_s" in sa:            # stuntcar-17 (aim): during the sequence along its predicted drift
            sy_ = 1.0 if R[0, 0] >= 0 else -1.0       # (from where it started); after it, back to the line
            if self.seq is not None:
                k = min(int((t - sa["t_s"]) / sa["dt"]), len(sa["ys"]) - 1)
                tau = t - sa["t_s"]
                return (sa["y_s"] + sa["vy_s"] * tau + sy_ * float(sa["ys"][k]), sa["vy_s"] + sy_ * float(sa["vs"][k]))
            self.line_y = sa.get("line0", 0.0)
            self.seq_aim = None
        dr = self.roll_drift
        if dr is None or not self.AIM_OFF:
            return self.line_y, 0.0
        if self.roll_prof is None and self.roll_pending is None:
            self.roll_drift = None
            return self.line_y, 0.0
        if self.roll_sy is None or self.roll_pending is not None:
            self.roll_sy = 1.0 if R[1, 1] >= 0 else -1.0  # the car's y axis vs the world's, taken wheels-down before
        ys, vs = dr[0] * self.roll_sy, dr[1] * self.roll_sy   # the roll (the drift was computed heading +x)
        if self.roll_pending is not None:
            return self.line_y - ys[-1], 0.0
        if self.roll_prof is not None:
            k = int((t - self.roll_prof[0]) / DT)
            if 0 <= k < len(ys):
                return self.line_y - ys[-1] + ys[k], vs[k]
        self.roll_drift = None
        return self.line_y, 0.0

    def _start_reorient(self, R, t, dur):
        phi = math.atan2(R[2, 1], R[2, 2])                 # roll from wheels-down, (-pi, pi]
        self.roll_base = self.roll_acc
        self.roll_prof = (t, dur, -phi)

    # ------------------------------------------------------------------ the command
    def command(self, ins, t):
        """-> (nozzle throttles[10], wheel torques[4], steer, fan set point kgf)."""
        dt = DT if self.t_prev is None else max(t - self.t_prev, 0.0)
        self.t_prev = t
        R = quat_mat(np.array(ins["quat"]))
        x, y, z = ins["pos"]
        vel = np.array(ins["vel"])
        vz = float(vel[2])
        om = np.array(ins["omega"])
        tyres = ins["tyre_contact"]
        # airborne: no tyre contact for 3 control steps in a row (a wheel bouncing off a bump is not a flight)
        self.n_free = self.n_free + 1 if not any(tyres) else 0
        air = self.n_free >= 3
        m = self.m_dry + ins["air_kg"]
        self.roll_acc += float(om[0]) * dt
        self.pitch_acc += float(om[1]) * dt
        u = np.zeros(len(self.F))
        if self.main is not None and t < self.main[0]:
            u[self.MAIN] = self.main[1]                      # the rear bells (open loop)
        # ---- wheels: speed along body x, gravity feed-forward (on the wall gravity acts along the car)
        w = np.array(ins["wheel_omega"])
        vbx = float((R.T @ vel)[0])
        if air:
            self.airborne_once = True
            wheels = np.clip(60.0 * (vbx / self.r - w), -400, 400)
        elif self.speed is None:
            wheels = np.zeros(4)
        else:
            T_ff = m * G * R[2, 0] * self.r / 4
            dv = float(np.clip(self.speed - vbx, -1.0, 1.5))
            wheels = np.clip(T_ff + 900.0 * ((vbx + dv) / self.r - w), -self.Tw, self.Tw)
        # ---- steering (any surface): hold the line y = line_y; the car's x axis in the surface stays along it
        steer = 0.0
        if not air and self.line_y is not None and abs(vbx) > 0.5:
            psi = math.asin(max(-1.0, min(1.0, R[1, 0])))   # the heading off the line (body x towards +y)
            vy_ref = float(np.clip(0.4 * (self.line_y - y), -0.6, 0.6))
            psi_d = math.asin(float(np.clip(vy_ref / vbx, -0.15, 0.15)))
            steer = float(np.clip(math.atan(2.75 * 2.5 * (psi_d - psi) / vbx), -0.15, 0.15))
        # ---- reorient / release scheduling
        if self.reorient_after is not None and t >= self.reorient_after[0]:
            self._start_reorient(R, t, self.reorient_after[1])
            self.reorient_after = None
        pushing = self.push is not None and t < self.push[0]
        if self.roll_pending is not None and air:
            rp = self.roll_pending
            rp["vz_top"] = max(rp["vz_top"], vz)
            if rp["vz_top"] > 3.0 and vz <= min(rp["at_vz"], rp["vz_top"] - 0.3):   # past the climb's top speed
                self._start_roll(t, rp["ang"], rp["dur"])
        yc = self.yawc
        if yc is not None and air and yc["t0"] is None:      # stuntcar-13: the yaw-jet calibration, at the climb's top
            yc["vz_top"] = max(yc["vz_top"], vz)
            if yc["vz_top"] > 3.0 and vz <= min(yc["at_vz"], yc["vz_top"] - 0.3):
                yc["t0"] = t
        if self.seq_pending is not None and air:             # stuntcar-17: the attitude sequence, at the climb's top
            sp_ = self.seq_pending
            sp_["vz_top"] = max(sp_["vz_top"], vz)
            go = (vz >= sp_["at_vz"]) if sp_.get("kick") else (sp_["vz_top"] > 3.0 and vz <= min(sp_["at_vz"], sp_["vz_top"] - 0.3))
            if go:                                           # (kick: in the climb, once vz reaches at_vz)
                self._vx_now = float(vel[0])
                if getattr(self, "seq_aim", None) is not None:
                    self.seq_aim.update(y_s=float(y), vy_s=float(vel[1]), t_s=t)
                psi0 = 0.0 if R[0, 0] >= 0 else math.pi      # from wheels-down along the course axis (forward or
                self._start_seq(t, np.array([math.cos(psi0 / 2), 0.0, 0.0, math.sin(psi0 / 2)]))   # switch)
        for nm in ("pitch_pending", "yaw_pending", "tilt"):  # (11-01) the measurement tricks, at the climb's top
            pp = getattr(self, nm, None)
            if pp is None or not air or pp.get("t0") is not None:
                continue
            pp["vz_top"] = max(pp["vz_top"], vz)
            if pp["vz_top"] > 3.0 and vz <= min(pp["at_vz"], pp["vz_top"] - 0.3):
                if nm == "pitch_pending":
                    self.pitch_base, self.pitch_prof, self.pitch_pending = self.pitch_acc, (t, pp["dur"], pp["ang"]), None
                elif nm == "yaw_pending":
                    self.yawj = (t + float(pp.get("duration", 0.3)), float(pp.get("left", 0.0)), float(pp.get("right", 0.0)))
                    self.yaw_pending = None
                else:
                    pp["t0"] = t
        # ---- vertical
        h = z - self.h_rest                                  # CG above its rest height over the flat floor
        fz = None                                            # world-vertical force wanted (N), None = no vertical law
        v = self.vert
        if v is not None and v["mode"] == "hop":
            H = v["H"]
            vb = math.sqrt(2 * G * max(H - h, 0.0))
            if vb < v["v_up"]:
                vref, aref = vb, -G
            else:
                vref, aref = v["v_up"], 0.0
            fz = max(m * (G + aref + self.K_V * (vref - vz)), 0.0)
            if air and (vz <= 0.0 or h >= H):              # apex (or the height reached): the descent law
                self.vert = None
                self.descent = True
                fz = None
        # (gen-2) once past the apex the descent law stays on (also at vz >= 0: otherwise the lift is free there and a
        # late controller bounces back up on the allocator's free lift)
        if self.vert is None and self.land is not None and (air or self.airborne_once) and (vz < 0.0 or self.descent):
            L = self.land
            fl = self.floor_under(x, float(vel[0]))
            hh = max(h + self.H_TD - fl, 0.0)
            if fl > 0:                                       # over a vehicle: brake to a stop above it (no sink)
                L = dict(L, sink=0.0, slow=0.0)
            vs = L["sink"] if L["slow"] <= 0 else L["sink"] + (L["slow"] - L["sink"]) * min(hh / max(L["slow_h"], 1e-3), 1.0)
            hb = max(hh - L["slow_h"], 0.0) if L["slow"] > 0 else hh
            vmag = math.sqrt(vs * vs + 2 * L["decel"] * hb)
            if vmag >= L["v_down"]:
                vref, aref = -L["v_down"], 0.0
            else:
                vref = -vmag
                if hb > 0:
                    aref = L["decel"] * (-vz) / max(vmag, 0.3)
                else:
                    aref = (L["slow"] - L["sink"]) / max(L["slow_h"], 1e-3) * (-vz) if L["slow"] > 0 else 0.0
            fz = max(m * (G + aref + self.K_V * (vref - vz)), 0.0)
            if not air and self.airborne_once:
                fz = None
        # ---- translation (world frame, 10-18 b): the line y = line_y and the heading are held all the time in the air.
        # The only side force is the lift tilted (the yaw nozzles give a side push with a yaw couple, so they hold the
        # heading): outside a roll the lift is tilted towards the wanted force (bank / pitch); during a roll the corners
        # add an even push whenever the turning lift points the way the line needs (projection of the wanted side force
        # on the body z axis), so the roll's own side push is taken out while it happens.
        self._seq_hover = False
        seq_ref = self._seq_ref(t, R) if self.seq is not None else None
        rolling = (self.roll_prof is not None and t <= self.roll_prof[0] + self.roll_prof[1]) or (
            self.pitch_prof is not None and t <= self.pitch_prof[0] + self.pitch_prof[1]) or seq_ref is not None
        heading = 1.0 if R[0, 0] >= 0 else -1.0
        sy = 1.0 if R[1, 1] >= 0 else -1.0
        ay = 0.0
        y_ref, vy_ref = self.line_ref(t, R)
        if y_ref is None and vy_ref != 0.0 and (air or self.vert is not None):   # stuntcar-17 (aim): side speed only
            ay = float(np.clip(self.KD_Y * (vy_ref - float(vel[1])), -self.AY_MAX, self.AY_MAX))
        elif y_ref is not None and (air or self.vert is not None):
            vy = float(vel[1])
            T = self.time_to_go(h, vz) if (self.vert is None and self.land is not None and vz < 0 and not rolling) else None
            if T is not None and T > 0.35 and h > self.ZEM_MIN_H:
                # descending: land on the line with no side speed (zero-effort-miss / zero-effort-velocity guidance)
                ay = 6.0 * (y_ref - y - vy * T) / (T * T) + 2.0 * (vy_ref - vy) / T
            else:
                ay = self.KP_Y * (y_ref - y) + self.KD_Y * (vy_ref - vy)
            ay = float(np.clip(ay, -self.AY_MAX, self.AY_MAX))
        ax = 0.0
        if (self.land is not None and self.land["brake_x"] and self.vert is None and fz is not None and fz > 0
                and self.floor_under(x, float(vel[0])) == 0.0 and h > 2.0):
            ax = float(np.clip(-0.9 * vel[0], -0.17 * G, 0.17 * G))     # the descent also brakes the run along x
        tilt_max = self.BANK_MAX if h > self.TILT_H else math.radians(8.0) + (self.BANK_MAX - math.radians(8.0)) * max(h, 0.0) / self.TILT_H
        Fz = fz                       # no extra lift for the line: it is held while the lift works anyway
        # ---- attitude: roll profile (on the integrated body-x rate), else the tilt the wanted force asks for
        roll_ref, rr, ra = None, 0.0, 0.0
        pitch_ref = math.radians(-1.0)
        if self.roll_prof is not None:
            t0, dur, ang = self.roll_prof
            s, ds, dds = min_jerk((t - t0) / dur)
            roll_ref, rr, ra = self.roll_base + ang * s, ang * ds / dur, ang * dds / dur ** 2
            err = roll_ref - self.roll_acc
            if t > t0 + dur and R[2, 2] > 0.7:            # done: back to the absolute attitude (level + the line's bank)
                self.roll_prof = None
        else:
            # the lift the tilt is sized for: in the descent the braking lift (g + decel) even while still coasting, so
            # the car is not over-tilted when the brake comes on; otherwise the lift now (>= 1 g)
            g_brake = G + self.land["decel"] if (self.land is not None and self.vert is None) else G
            gz = max((Fz / m) if Fz else 0.0, g_brake)
            # a positive roll tilts the lift to the car's -y side; nose up tilts it backwards; near the ground <= 8 deg
            bank = -float(np.clip(math.atan2(ay, gz), -tilt_max, tilt_max)) * sy
            tl = self.tilt
            if tl is not None and tl.get("t0") is not None:
                if t <= tl["t0"] + tl["dur"]:
                    bank = math.radians(tl["deg"])           # (11-01, measurement) the held bank
                else:
                    self.tilt = None
            if ax != 0.0:
                pitch_ref = -heading * float(np.clip(math.atan2(ax, gz), -tilt_max, tilt_max))
            if self.yawt is not None and R[2, 2] > 0.5:  # stuntcar-12: during a yaw turn the wanted side force is
                psi = math.atan2(R[1, 0], R[0, 0])     # taken into the turning body (bank on body y, pitch on body x);
                aby = -math.sin(psi) * ax + math.cos(psi) * ay   # the plain bank above assumes the car along the course
                abx = math.cos(psi) * ax + math.sin(psi) * ay
                bank = -float(np.clip(math.atan2(aby, gz), -tilt_max, tilt_max))
                pitch_ref = -float(np.clip(math.atan2(abx, gz), -tilt_max, tilt_max)) + math.radians(-1.0) * math.cos(psi)
            err = bank - math.atan2(R[2, 1], R[2, 2]) if R[2, 2] > 0.0 else 0.0
        wn, ze = self.WN, self.ZETA
        tx = float(np.clip(self.Ix * (ra + wn * wn * err + 2 * ze * wn * (rr - om[0])), -self.TX_MAX, self.TX_MAX))
        if self.debug is not None:
            self.debug.append((round(t, 2), y_ref, round(ay, 2), round(math.degrees(err), 1), None if Fz is None else round(Fz / m, 1)))
        pitch_up = math.asin(max(-1.0, min(1.0, R[2, 0])))
        if self.pitch_prof is not None:                  # (11-01, measurement) a flip on the integrated body-y rate
            t0p, durp, angp = self.pitch_prof
            sp_, dsp, ddsp = min_jerk((t - t0p) / durp)
            ty = self.Iy * (angp * ddsp / durp ** 2 + wn * wn * (self.pitch_base + angp * sp_ - self.pitch_acc)
                            + 2 * ze * wn * (angp * dsp / durp - om[1]))
            if t > t0p + durp and R[2, 2] > 0.7:
                self.pitch_prof = None
        elif R[2, 2] > 0.5:
            ty = self.Iy * (-wn * wn * (pitch_ref - pitch_up) - 2 * ze * wn * om[1])
        else:
            ty = -self.Iy * 2 * ze * wn * om[1]
        self._seq_tz = None
        if seq_ref is not None:                          # stuntcar-17: the attitude sequence on all three axes
            qr, wr, ar = seq_ref
            q = np.array(ins["quat"], float)
            if self._seq_hover and self.line_y is not None:   # hovering: the bells' thrust tilted towards the line
                ay_w = float(np.clip(self.KP_Y * (self.line_y - y) - self.KD_Y * float(vel[1]), -2.0, 2.0))
                dl = float(np.clip(-ay_w / G, -math.radians(1.0), math.radians(1.0)))   # about the course axis
                qr = quat_mul(np.array([math.cos(dl / 2), math.sin(dl / 2), 0.0, 0.0]), qr)
            qe = quat_mul(np.array([qr[0], -qr[1], -qr[2], -qr[3]]), q)     # the error rotation, body frame
            e = 2.0 * qe[1:] * (1.0 if qe[0] >= 0 else -1.0)
            I = np.array([self.Ix * self.ROLL_IX_SCALE, self.Iy, self.Iz])
            wn2, kd = self.SEQ_WN ** 2, 2 * self.ZETA * self.SEQ_WN
            tau = I * (ar - wn2 * e - kd * (om - wr)) + np.cross(om, I * om)
            tx = float(np.clip(tau[0], -self.TX_MAX, self.TX_MAX))
            ty = float(tau[1])
            self._seq_tz = float(tau[2])
            wheels = np.zeros(4)                           # the wheels free (their reaction torque would pitch the car)
        active = air or pushing or (fz is not None and fz > 0) or (self.vert is not None)
        if not active:
            self._yaw(u, R, om, t, air)
            return u, np.clip(wheels * self.drv, -self.Tw, self.Tw), steer, self.fan_kg
        if Fz is not None and (not rolling or (seq_ref is not None and self.vert is not None)) and R[2, 2] > 0.5:
            fzb, wz = Fz / R[2, 2], self.WZ
        elif rolling and self.line_y is not None and self.ROLL_EXTRA:
            zb = R[:, 2]
            extra = float(np.array([m * ax, m * ay, 0.0]) @ zb) if zb[2] > -0.3 else 0.0
            fzb, wz = (extra, 1 / 2e4) if extra > 0 else (0.0, 1 / 1e6)
        else:
            fzb, wz = 0.0, 1 / 1e6                           # "pure" attitude: the torque first, the net lift is free
        sc = self.supply_scale(ins["tank_bar"] * 1e5)
        if sc > 0:
            W = np.diag([wz, 1 / 2e3, 1 / 2e3])
            A = self.A * sc
            n = A.shape[1]
            Aw = np.vstack([W @ A, 0.005 * np.eye(n)])
            bw = np.concatenate([W @ np.array([fzb, tx, ty]), np.zeros(n)])
            u[self.LIFT] = nnls_box(Aw, bw)
        if pushing:
            u[self.LIFT] = np.maximum(u[self.LIFT], self.push[1])
        if seq_ref is not None and air:                  # stuntcar-17: the rear bells in an attitude sequence
            T_main = 0.0
            if (self._seq_hover or self.seq.get("support")) and R[2, 0] > 0.3:   # a hover hold, nose up: they hold
                T_main = m * (G + self.K_V * (0.0 - vz)) / R[2, 0]                # the height (vz = 0)
            elif self.seq.get("keep_vx") and R[0, 0] > 0.3:  # rotating: they keep the run's speed along the course
                T_main = m * 4.0 * (self.seq["vx0"] - float(vel[0])) / R[0, 0]
            if T_main > 0.0:
                sc_m = min(1.0, ins.get("main_tank_bar", 690.0) * 1e5 / self.p_reg)
                Fm = self.F[self.MAIN] * sc_m
                pm = self.main_py
                A = np.vstack([Fm / 2e4, -pm * Fm / 2e3, 0.01 * np.eye(len(Fm))])
                b = np.concatenate([[T_main / 2e4, (self._seq_tz or 0.0) / 2e3], np.zeros(len(Fm))])
                um = nnls_box(A, b)
                u[self.MAIN] = um
                self._seq_tz = (self._seq_tz or 0.0) + float(pm @ (Fm * um))   # the rest to the yaw nozzles
        self._yaw(u, R, om, t, air)
        return u, np.clip(wheels * self.drv, -self.Tw, self.Tw), steer, self.fan_kg

    SEQ_WN = 6.0              # rad/s: the attitude sequence's loop (all three axes)

    def _start_seq(self, t, q0):
        """stuntcar-17: the sequence's reference: each move's start attitude, from the attitude at its start."""
        sp_, qs, t_ = self.seq_pending, [q0 / np.linalg.norm(q0)], t
        plan = []
        for kind, ax, ang, dur in sp_["moves"]:
            plan.append((t_, dur, kind, ax, ang, qs[-1]))
            if kind in ("rot", "bang"):
                qs.append(quat_mul(qs[-1], np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * ax])))
            t_ += dur
        self.seq = dict(plan=plan, t_end=t_, q_end=qs[-1], keep_vx=sp_["keep_vx"], vx0=self._vx_now,
                        support=sp_["support"])
        self.seq_pending = None
        if not sp_.get("kick"):                          # the rest of the climb is ballistic (no hop law while tilted;
            self.vert, self.descent = None, True        # kick: the hop law's lift goes on while the car is within
                                                        # 60 deg of wheels-down, the rotation starts in the kick)

    def _seq_ref(self, t, R):
        """-> (reference attitude, body rate, body acceleration) of the sequence now, or None once it is over (after
        its last move, when the car is within 45 deg of wheels-down: the normal attitude law takes over)."""
        sq = self.seq
        if t >= sq["t_end"]:
            if R[2, 2] > 0.7:
                self.seq = None
                return None
            return sq["q_end"], np.zeros(3), np.zeros(3)
        for t0, dur, kind, ax, ang, q0 in sq["plan"]:
            if t0 <= t < t0 + dur:
                if kind in ("hold", "hover"):
                    self._seq_hover = kind == "hover"
                    return q0, np.zeros(3), np.zeros(3)
                s, ds, dds = min_jerk((t - t0) / dur) if kind == "rot" else bang((t - t0) / dur)
                a = ang * s
                return (quat_mul(q0, np.concatenate([[math.cos(a / 2)], math.sin(a / 2) * ax])), ax * ang * ds / dur,
                        ax * ang * dds / dur ** 2)
        return sq["q_end"], np.zeros(3), np.zeros(3)

    def _yaw(self, u, R, om, t, air):
        """The front yaw nozzles: a requested opening (yaw_jets) or, in the air, the heading held along the track axis
        (the nearer of +x / -x; wheels-down: PD on the heading, otherwise rate damping)."""
        if getattr(self, "_seq_tz", None) is not None and air:     # stuntcar-17: the attitude sequence's yaw torque
            for k in self.YAW:
                arm = self.yaw_arm[k] * self.F[k]
                u[k] = float(np.clip(self._seq_tz / arm, 0.0, 1.0)) if arm * self._seq_tz > 0 else 0.0
            return
        if self.yawj is not None and t < self.yawj[0]:
            u[self.yaw_name["yaw_l"]] = self.yawj[1]
            u[self.yaw_name["yaw_r"]] = self.yawj[2]
            return
        if not air:
            if self.yawc is not None and self.yawc["t0"] is not None:
                self._yaw_cal_finish()
            return
        if self.yawc is not None and self.yawc["t0"] is not None and self._yaw_cal(u, R, om, t):
            return
        if self.yawt is not None and R[2, 2] > 0.5 and self._yaw_turn(u, R, om, t):
            return
        w = self.WN_YAW
        if R[2, 2] > 0.5:
            psi = math.atan2(R[1, 0], R[0, 0])
            psi = psi if abs(psi) <= math.pi / 2 else (psi - math.pi if psi > 0 else psi + math.pi)
            tz = self.Iz * (-w * w * psi - 2 * 0.9 * w * float(om[2]))
        else:
            tz = -self.Iz * 2 * 0.9 * w * float(om[2])
        for k in self.YAW:
            arm = self.yaw_arm[k] * self.F[k]
            if arm * tz > 0:
                u[k] = float(np.clip(tz / arm, 0.0, 1.0))

    def _yaw_cal(self, u, R, om, t):
        """stuntcar-13: the calibration sequence (each front jet alone at full, YAW_CAL_SEQ) with the heading rate from
        the INS; at its end each jet's yaw acceleration = the least-squares slope of the rate over its phases (the first
        YAW_CAL_SKIP s of each left out), into self.cal {jet index: rad/s^2}. -> True while it holds the jets."""
        yc = self.yawc
        wz = float((R @ np.asarray(om, float))[2])
        el, i = t - yc["t0"], 0
        while i < len(yc["seq"]) and el >= yc["seq"][i][0]:
            el -= yc["seq"][i][0]
            i += 1
        if i >= len(yc["seq"]) or R[2, 2] < 0.5:
            self._yaw_cal_finish()
            return False
        dur, l_, r_ = yc["seq"][i]
        if el >= self.YAW_CAL_SKIP:
            yc["samples"].append((i, t, wz))
        u[self.yaw_name["yaw_l"]] = l_
        u[self.yaw_name["yaw_r"]] = r_
        return True

    def _yaw_cal_finish(self):
        """The calibration's fits (also when the car touches down before the sequence is over)."""
        yc = self.yawc
        fits = {}
        for ph, (dur, l_, r_) in enumerate(yc["seq"]):
            pts = [(tt, w) for (p_, tt, w) in yc["samples"] if p_ == ph]
            if len(pts) >= 5:
                ts = np.array([q[0] for q in pts])
                ws = np.array([q[1] for q in pts])
                k = self.yaw_name["yaw_l"] if l_ > 0 else self.yaw_name["yaw_r"]
                fits.setdefault(k, []).append(abs(float(np.polyfit(ts, ws, 1)[0])))
        self.cal = {k: float(np.mean(v)) for k, v in fits.items()}
        self.yawc = None

    def _yaw_turn(self, u, R, om, t):
        """stuntcar-12 (EXPLOIT-STUNT #1: the open-loop yaw jets of the old yaw 360 landed 48 of 89 jumps crosswise): the
        turn's heading tracked to the course axis + turns x 360 deg from lift-off: full jets up to the rate from which the
        car still stops on the target at YAW_A_FRAC of the yaw acceleration measured while spinning up, then that rate
        down to the target (the heading hold takes over once it is reached). -> True while the turn has the jets."""
        yt = self.yawt
        psi = math.atan2(R[1, 0], R[0, 0])
        wz = float((R @ np.asarray(om, float))[2])      # the heading rate (world vertical)
        if yt["psi_u"] is None:
            yt.update(t0=t, psi=psi, psi_u=psi, r0=wz, target=round(psi / math.pi) * math.pi + yt["ang"])
        else:
            yt["psi_u"] += (psi - yt["psi"] + math.pi) % (2 * math.pi) - math.pi
            yt["psi"] = psi
        e = yt["target"] - yt["psi_u"]
        if yt["a"] is None and t - yt["t0"] >= 0.4:      # spun up at full jets for 0.4 s (the valve lag included)
            yt["a"] = max(0.5, abs(wz - yt["r0"]) / (t - yt["t0"]))
        # stuntcar-13: the braking jet's own yaw acceleration, measured in a practice run (yaw_cal), when given
        a = (self.YAW_CAL_FRAC * yt["a_brake"]) if yt["a_brake"] else yt["frac"] * (yt["a"] or self.YAW_A_NOM)
        if abs(e) < math.radians(2.0) and abs(wz) < 0.15:
            self.yawt = None
            return False
        r_d = math.copysign(min(math.sqrt(2 * a * abs(e)), 3.0 * abs(e) + 1e-9), e)
        tz = self.Iz * self.YAW_KR * (r_d - wz)
        for k in self.YAW:
            arm = self.yaw_arm[k] * self.F[k]
            if arm * tz > 0:
                u[k] = float(np.clip(tz / arm, 0.0, 1.0))
        return True




# ------------------------------------------------------------------------------------------------ the player
TRICKS = {     # the scripted tricks: hop height H (CG rise, m), climb speed, roll (side, turns, duration, start vz),
               # yaw (front-jet seconds), landing law, planned airtime (for the run-up plan)
    # 11-01 (retuned for the 250 kg fill of Tesla's demo, kept for the final 690 bar fill: less gas per hop, the flips
    # and double rolls stay within the budget): ballistic hops (BALLISTIC): the corners kick
    # the car up at full thrust (v_up above the speed that reaches H), it coasts and brakes late and hard (v_down 14,
    # decel 12); the former slow hops (v_up 7.3, descent capped at 5.7 m/s, ~1 g of lift for ~3 s) emptied the flight
    # tank before touchdown with 250 kg
    "straight": dict(H=None, v_up=13.0, roll=None, yaw=None, land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    "roll": dict(H=6.0, v_up=13.0, roll=("right", 1.0, 1.6, 6.0), yaw=None, land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    "roll_left": dict(H=6.0, v_up=13.0, roll=("left", 1.0, 1.6, 6.0), yaw=None, land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    "yaw180": dict(H=5.0, v_up=13.0, roll=None, yaw=1.0, land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    # roll2 (10-23 sweep, before the 250 kg fill): a lower, slower double roll; not in the event plans
    "roll2": dict(H=7.0, v_up=10.5, roll=("right", 2.0, 2.0, 8.0), yaw=None, land=dict(sink=0.9, v_down=5.7, decel=4.5), t_air=4.0),
    # 11-01 tricks of the repertoire study (250 kg vs a 690 bar fill; screening/stuntx1_1101_zh.md, the best variants):
    # yaw360 flies the trickopen plan, the others are measurement only; flip = (side, turns, duration, start vz), tilt = (bank deg, seconds, start vz), yaw_at = (s, start vz)
    "roll2b": dict(H=9.0, v_up=14.0, roll=("right", 2.0, 2.0, 9.0), yaw=None, land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    # yaw360 (11-01, STEP1: 63/94 live jumps scored 0, ~50 deg past 360 and ~10 g at touchdown): a 1 m higher hop, so the
    # heading loop catches the rotation before touchdown (in-process, a 1-step lead, trickopen L1-L3 x seeds 1-20: the
    # yaw jumps land 54/71, was 46/78; event mean 37.3, was 32.5; >= 19 in 18 / 19 / 18 of 20 events; H 9 m with 1.8 s
    # of the jet drifted out of the corridor at L1, H 8 m with a harder brake landed less)
    # stuntcar-12 (Chi 11-02, the heading at touchdown judged; EXPLOIT-STUNT: the open-loop 2.0 s jet above landed 48 of
    # 89 jumps more than 45 deg across): the turn tracked from lift-off to the course axis + 360 deg (FlatPilot
    # yaw_turn); "yaw360_open" keeps the old open-loop jet (measurement only)
    "yaw360": dict(H=9.0, v_up=13.0, roll=None, yaw=None, yaw_turn=("right", 1.0), land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    # yaw180t (stuntcar-12): the tracked half turn, landing switch (backwards along the course); the retry after a
    # yaw 360 that did not land (the 360 needs most of the ~4 s flight with the front jets' ~1.3-2.1 rad/s^2: on the
    # seeds whose jets are weak it over- or under-turns, a half turn lands)
    "yaw180t": dict(H=9.0, v_up=13.0, roll=None, yaw=None, yaw_turn=("right", 0.5), land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    # straight_cal (stuntcar-13): the straight practice hop flown as high as the yaw 360 (9 m), long enough in the coast
    # for the yaw-jet calibration (FlatPilot yaw_cal: each front jet alone, 1.6 s)
    "straight_cal": dict(H=9.0, v_up=13.0, roll=None, yaw=None, land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    "yaw360_open": dict(H=9.0, v_up=13.0, roll=None, yaw=2.0, land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    "roll_yaw": dict(H=6.5, v_up=13.0, roll=("right", 1.0, 1.6, 6.0), yaw=None, yaw_at=(1.0, 6.0), land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    "flip": dict(H=7.0, v_up=13.0, roll=None, yaw=None, flip=("front", 1.0, 1.6, 7.0), land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    "flip_back": dict(H=7.0, v_up=13.0, roll=None, yaw=None, flip=("back", 1.0, 1.6, 7.0), land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    "tilt30": dict(H=5.0, v_up=13.0, roll=None, yaw=None, tilt=(30.0, 1.0, 3.0), land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
    # hold80 (stuntcar-17, STUNTHOLD 11-03): a held attitude, nose up 80 deg ("rocket"): from vz 5 m/s in the climb the
    # nose comes up over 1.2 s, the rear bells hold the height for 1.6 s (they point down at that attitude and also push
    # the car on along the course; a nose-down or banked hold has no lift and falls, see screening/stunthold_1103), then
    # the nose comes down over 1.2 s and the car lands from ~8 m as after a straight hop. Moves (FlatPilot "moves"):
    # (start vz, [moves], keep_vx, support, aim). In-process L1-L3 x seeds 1-6 (run 1): 18/18 landed, every one a
    # substantial hold (>= 1.0 s at >= 75 deg), ~27.5 points, ~266 kg of the ~330 kg fill
    "hold80": dict(H=8.0, v_up=13.0, roll=None, yaw=None, moves=(5.0, [("rot", (0.0, 1.0, 0.0), -80.0, 1.2), ("hold", 1.6, "hover"),
                                                                    ("rot", (0.0, 1.0, 0.0), 80.0, 1.2)], 0, 0, 0),
                   land=dict(sink=0.9, v_down=14.0, decel=12.0), t_air=None, ballistic=True),
}
S6 = dict(v0=4.0, v_to=15.0, a_burn=8.0, post_throttle=0.2, post_s=1.3, H=6.0, v_up=7.3, F_main=84e3)


class FlatReference:
    """See the module docstring. One thrust command per decision, held HOLD_S (a later one replaces it)."""

    every_s = 0.01               # core/client.py play_realtime (a loop without play()): decide again 10 ms after each act
    HOLD_S = 0.10                # a command's hold in-process; live (play): HOLD_LOOPS x the loop interval, at least
    HOLD_LOOPS, HOLD_MAX_S = 4.0, 0.30   # HOLD_S, at most HOLD_MAX_S (a later command replaces it)
    DRIVE_K, DRIVE_A = 3.0, 5.0  # the run-up: m/s^2 per m/s of speed error, at most (11-01: the rear motors' 5,880 N m;
                                 # was 1.5 and 3.5 with the 8 m/s cap of the slow hops)
    HOLD_PLAN = True             # stuntcar-17: the trick show's plan with the nose-up hold (False: the stuntcar-16 plan)
    AIM_MAX = 1.8                # m: stuntcar-17 (aim): the most the run-up line may be off the centreline
    CALIBRATE = True             # stuntcar-13: the straight practice hop measures each front yaw jet (FlatPilot yaw_cal)
    LEAD = None                  # s: the state is rolled forward by the act's lead before the controller sees it; None:
                                 # /spec action.layer_delay_steps x control dt (core 0.5.0, e = r + L; it was the
                                 # declared reaction delay D = 30 ms, now removed)

    def __init__(self, spec, seat, seed=0, plan=None, lead=None, tune=None):
        self.tune = dict(tune or {})
        self.sp = spec.get("stunt") or spec
        self.c = self.sp["course"]
        self.fmt, self.level = self.c["format"], int(self.c["level"])
        self.row = [v for j in self.c["jumps"] for v in j["row"]]
        self.m_dry = self.sp["car"]["m_dry"]
        self.plan = plan
        if lead is None and self.LEAD is None:
            act, tm = (spec or {}).get("action") or {}, (spec or {}).get("timing") or {}
            lead = int(act.get("layer_delay_steps") or 0) * float(tm.get("control_dt") or DT)
        self.lead = float(self.LEAD if lead is None else lead)
        self.run, self.pilot, self.st = None, None, None
        self.yaw_cal = None          # stuntcar-13: {front jet index: yaw acceleration (rad/s^2)}, from a practice run
        self.flown = {}              # stuntcar-17: {run: the trick flown}

    # ------------------------------------------------------------------ the event's plan
    def trick_for(self, run, practice_runs, results):
        if self.plan:
            return self.plan
        if self.fmt == "distanceflight":
            return "bigjump"
        if run <= practice_runs:
            return ("straight", "roll")[(run - 1) % 2]
        landed = {r.get("trick") for r in results if not r.get("practice") and not r.get("fail") and r.get("points", 0) > 0}
        k = run - practice_runs
        flown = {self.flown.get(r.get("run")) for r in results if not r.get("practice") and not r.get("fail") and r.get("points", 0) > 0}
        if self.fmt == "trickopen" and self.HOLD_PLAN:
            # stuntcar-17 (STUNTHOLD, Chi 11-03: a long hold is worth ~1-1.5 turns and a substantial hold is part of the
            # trick in novelty): a left roll, the nose-up hold (hold80; full novelty against the roll), then the one that
            # did not land, else the yaw 360 (a third different trick; it counts if it scores more than one of the two)
            if k == 1:
                return "roll_left"
            if k == 2:
                return "hold80"
            if "roll_left" not in flown:
                return "roll_left"
            if "hold80" not in flown:
                return "hold80"
            return "yaw360"
        if self.fmt == "trickopen":                 # Chi 11-01 (FIS Big Air): 3 scored runs, the best two different
            # tricks count (novelty: a roll and a yaw rotation are far apart; a left-right mirror is the same trick): a
            # left roll (it lands softer than the right one with the centre of mass right of the centreline), a yaw 360,
            # then a retry of the one that did not land (stuntcar-12: a yaw 360 that did not land is retried as a
            # tracked half turn, yaw180t), else the right roll (it replaces the left only if it scores
            # more). The 690 bar fill (11-01, final): the air 180 often does not land at L1 (a short flight)
            if k == 1:
                return "roll_left"
            if k == 2:
                return "yaw360"
            if not landed & {"roll_right_1", "roll_left_1"}:
                return "roll_left"
            if not any(str(x).startswith(("yaw_right_3", "yaw_right_5", "yaw_left_3", "yaw_left_5")) for x in landed):
                return "yaw180t"                # stuntcar-12: the yaw 360 did not land (heading judged): a half turn
            return "roll"
        if k == 1:
            return "roll"
        if k == 2:
            return "roll_left"
        if "roll_right_1" in landed and "roll_left_1" in landed:
            return "yaw180"                     # two different tricks are in: try a third for a higher pair
        return "roll" if "roll_right_1" not in landed else "roll_left"

    def a_brake(self, side):
        """stuntcar-13: the yaw acceleration of the front jet that brakes a turn to `side`, as the practice run measured
        it (None before any calibration)."""
        if not self.yaw_cal:
            return None
        P = self.pilot
        sgn = -1.0 if side == "right" else 1.0
        k = next((k for k in P.YAW if P.yaw_arm[k] * sgn < 0), None)
        return self.yaw_cal.get(k)

    def _hop_plan(self, tr):
        """Where to lift off and how fast to run up (replica S3): the nose reaches each parked vehicle only once the
        underside is 1.0 m above its top; past the last vehicle before the last ~1.3 s of the descent."""
        hmax = max(v["height"] for v in self.row)
        H = tr["H"] if tr["H"] is not None else max(3.0, hmax + 1.6)
        H = max(H, hmax + 2.0)
        x1 = self.row[-1]["x_max"]
        v = 3.5
        if tr.get("ballistic"):
            # (11-01, the 250 kg fill) a ballistic hop: the corners kick the car up to the speed that carries it to H,
            # it coasts over the row and brakes only at the end; the run-up is fast enough that the car is past the
            # last vehicle (+ 3 m and the descent law's look-ahead) by the time it has fallen to the row's top + 1.3 m
            vb = math.sqrt(2 * G * H)
            a = 0.9 * 4 * self.sp["nozzles"][4]["thrust_100bar_N"] / (self.m_dry + 250.0) - G   # the kick's net accel
            t_b = vb / a
            h_b = 0.5 * a * t_b * t_b

            def t_rise(dh):                       # time to rise dh on the kick (full corners to vb, then ballistic)
                if dh <= h_b:
                    return math.sqrt(2 * max(dh, 0.0) / a)
                return t_b + (vb - math.sqrt(max(vb * vb - 2 * G * (dh - h_b), 0.0))) / G
            t_clear = 0.25 + vb / G + math.sqrt(2 * max(H - (hmax + 1.3), 0.2) / G)
            for _ in range(20):
                x_to = min(o["x_min"] - 2.2 - v * (0.3 + t_rise(o["height"] + 1.0 - 0.8)) for o in self.row)
                v = float(np.clip((x1 + 3.0 - x_to) / max(t_clear - 0.4, 0.3), 2.5, tr.get("v_max", 14.0)))
            return x_to, v, H
        t_air = tr["t_air"] or (2.0 + 0.3 * H)
        for _ in range(20):
            x_to = min(o["x_min"] - 2.2 - v * (0.35 + max(o["height"] + 1.0 - 1.2, 0.0) / 7.0) for o in self.row)
            v = float(np.clip((x1 + 2.7 - x_to) / (t_air - 1.3), 2.5, 8.0))
        return x_to, v, H

    def _s6_plan(self):
        p = S6
        tr = max(self.row, key=lambda o: o["height"])
        t_apex = 0.35 + max(p["H"] - p["v_up"] ** 2 / (2 * G) - 1.3, 0.0) / p["v_up"] + p["v_up"] / G
        a_post = p["post_throttle"] * p["F_main"] / (self.m_dry + 330.0)
        extra = a_post * p["post_s"] * (t_apex - p["post_s"] / 2)
        x_to = 0.5 * (tr["x_min"] + tr["x_max"]) - p["v_to"] * t_apex - extra
        line = self.c.get("takeoff_line")
        if line is not None:
            x_to = min(x_to, line - 3.0)          # the corners need ~0.2 s to unload the springs: lift off before the line
        x_ign = x_to - (p["v_to"] ** 2 - p["v0"] ** 2) / (2 * p["a_burn"])
        return x_ign, x_to

    # ------------------------------------------------------------------ scripts (requests to the pilot)
    def _script_hop(self, ins, t, s):
        P, tr = self.pilot, TRICKS[s["trick"]]
        x = ins["pos"][0]
        if s["phase"] == "start":
            s["x_to"], s["v"], s["H"] = self._hop_plan(tr)
            P.request({"type": "drive", "speed": s["v"]}, t)
            s["phase"] = "approach"
            mv = tr.get("moves")
            if mv and len(mv) > 4 and mv[4]:              # stuntcar-17 (aim): the run-up off the centreline by half the
                P.request({"type": "moves", "at_vz": 1e9, "moves": mv[1]}, t)      # sequence's predicted side drift
                P.seq_aim = P._seq_drift(P.seq_pending["moves"])
                P.seq_pending = None
                dv, T_ = float(P.seq_aim["vs"][-1]), (len(P.seq_aim["ys"]) - 1) * P.seq_aim["dt"]
                off = float(np.clip(-0.5 * (float(P.seq_aim["ys"][-1]) - 0.5 * dv * T_), -self.AIM_MAX, self.AIM_MAX))
                P.seq_aim["line0"] = P.line_y if P.line_y is not None else 0.0
                P.line_y = (P.line_y or 0.0) + off
        elif s["phase"] == "approach" and x >= s["x_to"] - self.lead * ins["vel"][0]:
            P.request({"type": "hop", "height": s["H"], "v_up": tr["v_up"]}, t)
            P.request({"type": "land", **tr["land"]}, t)
            if tr["roll"]:
                side, turns, dur, at_vz = tr["roll"]
                P.request({"type": "roll", "side": side, "turns": turns, "duration": dur, "at_vz": at_vz}, t)
            if tr.get("flip"):                          # (11-01) measurement tricks: (side, turns, duration, at_vz)
                side, turns, dur, at_vz = tr["flip"]
                P.request({"type": "flip", "side": side, "turns": turns, "duration": dur, "at_vz": at_vz}, t)
            if tr.get("tilt"):                          # (deg, duration, at_vz)
                deg, dur, at_vz = tr["tilt"]
                P.request({"type": "tilt", "deg": deg, "duration": dur, "at_vz": at_vz}, t)
            if tr.get("yaw_at"):                        # yaw jets from the climb's top: (seconds, at_vz)
                P.request({"type": "yaw_jets", "left": 1.0, "right": 0.0, "duration": tr["yaw_at"][0], "at_vz": tr["yaw_at"][1]}, t)
            if tr.get("yaw_turn"):                      # stuntcar-12: a closed-loop yaw turn from lift-off (side, turns)
                P.request({"type": "yaw_turn", "side": tr["yaw_turn"][0], "turns": tr["yaw_turn"][1],
                           "a_brake": self.a_brake(tr["yaw_turn"][0])}, t)
            if tr.get("moves"):                         # stuntcar-17: an attitude sequence (at_vz, [moves])
                P.request({"type": "moves", "at_vz": tr["moves"][0], "moves": tr["moves"][1],
                           "keep_vx": len(tr["moves"]) > 2 and bool(tr["moves"][2]),
                           "support": len(tr["moves"]) > 3 and bool(tr["moves"][3]),
                           "aim": len(tr["moves"]) > 4 and bool(tr["moves"][4]),
                           "kick": len(tr["moves"]) > 5 and bool(tr["moves"][5])}, t)
            if s.get("calibrate"):                      # stuntcar-13: the practice hop measures the yaw jets
                P.request({"type": "yaw_cal"}, t)
            s["phase"], s["t_hop"] = "launch", t
        elif s["phase"] == "launch" and not any(ins["tyre_contact"]):
            s["phase"], s["t_lo"] = "air", t
        if s["phase"] == "air":
            if tr["yaw"] and not s.get("yawed") and ins["vel"][2] < 2.0:
                P.request({"type": "yaw_jets", "left": 1.0, "right": 0.0, "duration": tr["yaw"]}, t)
                s["yawed"] = True
            if any(ins["tyre_contact"]) and t > s["t_lo"] + 0.3:
                P.request({"type": "cut"}, t)
                P.request({"type": "drive", "speed": 0.0}, t)
                s["phase"] = "stop"

    def _script_bigjump(self, ins, t, s):
        P, p = self.pilot, S6
        x, vx = ins["pos"][0], ins["vel"][0]
        if s["phase"] == "start":
            s["x_ign"], s["x_to"] = self._s6_plan()
            P.request({"type": "drive", "speed": p["v0"]}, t)
            s["phase"] = "creep"
        elif s["phase"] == "creep" and x >= s["x_ign"]:
            P.request({"type": "drive", "speed": None}, t)
            s["phase"] = "burn"
        if s["phase"] == "burn":
            v_ref = math.sqrt(p["v0"] ** 2 + 2 * p["a_burn"] * max(x - s["x_ign"], 0.0))
            m = self.m_dry + ins["air_kg"]
            thr = float(np.clip(m * p["a_burn"] / (0.95 * p["F_main"]) + 0.5 * (v_ref - vx), 0.15, 1.0))
            P.request({"type": "main", "throttle": thr, "duration": 0.05 + self.HOLD_S}, t)
            if x >= s["x_to"] - (self.lead + 0.03) * vx:
                P.request({"type": "main", "throttle": p["post_throttle"], "duration": p["post_s"] + 0.1}, t)
                P.request({"type": "hop", "height": p["H"], "v_up": p["v_up"]}, t)
                P.request({"type": "land", "sink": 0.9, "v_down": 5.7, "decel": 4.5}, t)
                s["phase"], s["t_hop"] = "launch", t
        elif s["phase"] == "launch" and not any(ins["tyre_contact"]):
            s["phase"], s["t_lo"] = "air", t
        elif s["phase"] == "air" and any(ins["tyre_contact"]) and t > s["t_lo"] + 0.3:
            P.request({"type": "cut"}, t)
            P.request({"type": "drive", "speed": 0.0}, t)
            s["phase"] = "stop"

    # ------------------------------------------------------------------ one decision
    def _predict(self, ins):
        """The state `lead` s ahead: the act takes effect after the act's lead (constant rates and velocity)."""
        L = self.lead
        if L <= 0:
            return ins
        out = dict(ins)
        om = np.array(ins["omega"])
        q = np.array(ins["quat"])
        ang = float(np.linalg.norm(om)) * L
        if ang > 1e-9:
            ax = om / np.linalg.norm(om)
            q = quat_mul(q, np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * ax]))   # body-frame rates
            q /= np.linalg.norm(q)
        air = not any(ins["tyre_contact"])
        out["quat"] = q.tolist()
        out["pos"] = (np.array(ins["pos"]) + np.array(ins["vel"]) * L).tolist()
        if air:
            v = np.array(ins["vel"], float)
            out["vel"] = v.tolist()
        out["t"] = ins["t"] + L
        return out

    def act(self, view, lead=None, hold=None):
        """One thrust command for the state in view (in-process: the act takes effect at once, lead = /spec
        action.layer_delay_steps x dt; live: play() passes the measured lead and the command's hold)."""
        st = view["state"]
        if st.get("world", "running") != "running" or st.get("run_over") or "ins" not in st:
            return None
        if lead is not None:
            self.lead = float(lead)
        ins = st["ins"]
        t = ins["t"]
        if self.pilot is None or self.run != st["run"]:
            if self.pilot is not None and self.pilot.cal:   # stuntcar-13: keep the yaw-jet calibration of the run
                self.yaw_cal = dict(self.pilot.cal)
            self.run = st["run"]
            self.pilot = FlatPilot(self.sp)
            for k_, v_ in self.tune.items():
                setattr(self.pilot, k_, v_)
            trick = self.trick_for(st["run"], st.get("practice_runs", 0), st.get("results") or [])
            self.flown[st["run"]] = trick
            cal = self.CALIBRATE and trick == "straight" and st["run"] <= st.get("practice_runs", 0)
            self.st = dict(trick="straight_cal" if cal else trick, phase="start", calibrate=cal)
        s = self.st
        if s["trick"] == "bigjump":
            self._script_bigjump(ins, t, s)
        else:
            self._script_hop(ins, t, s)
        pin = self._predict(ins)
        u, wheels, steer, _ = self.pilot.command(pin, pin["t"])
        brake = 0.0
        P = self.pilot
        if any(ins["tyre_contact"]) and not P.airborne_once or (any(ins["tyre_contact"]) and s["phase"] == "stop"):
            R = quat_mat(np.array(ins["quat"]))
            vbx = float((R.T @ np.array(ins["vel"]))[0])
            m = self.m_dry + ins["air_kg"]
            if P.speed is None:
                wheels = np.zeros(4)
            elif P.speed <= 0.05:
                wheels, brake = np.zeros(4), float(np.clip(0.3 + 0.15 * abs(vbx), 0.0, 1.0))
            else:
                a = float(np.clip(self.DRIVE_K * (P.speed - vbx), -6.0, self.DRIVE_A))
                wheels = np.clip(np.full(4, float(m * a * P.r / 4)) * P.drv, -P.Tw, P.Tw)
        return {"type": "thrust", "nozzles": [round(float(v), 4) for v in u], "wheels": [round(float(v), 2) for v in wheels],
                "brake": round(brake, 3), "duration": round(float(hold or self.HOLD_S), 3), "steer": round(float(steer), 4)}

    def review(self, reply):
        return ("reference: run over", f"reference: next trick by plan (format {self.fmt})")

    def play(self, c):
        """The live loop (core/client.py main calls it once the session is open and started), by the network path
        alone and without images: one thrust command per control step. Each act's reply carries the world's state at
        its effect step; the next command is computed from that state rolled forward over the measured steps from the
        state to the effect (lead: the act's effect_step minus the state's step, 1-10), and holds HOLD_LOOPS x the
        measured loop interval (at least HOLD_S, at most HOLD_MAX_S), so a slow call never lapses into the safe state
        and a lost program does within 0.3 s. `status` (no image) when a reply has no state; `wait` while frozen.
        Returns the final state."""
        import time as _time
        st, lead, gap, t_last = c.call("status"), 1, DT, None
        self.loop = {"acts": 0, "lead": {}}         # diagnostics: acts sent, how often each lead (steps) was measured
        while not st.get("done"):
            if st.get("http_status") or st.get("world") is None:
                _time.sleep(0.05)
                st = c.call("status")
                continue
            if st.get("world") == "frozen":
                if st.get("phase") == "review" and not (st.get("ready") or {}).get(c.seat):
                    why, plan = self.review(st)
                    c.call("ready", {"why": why, "plan": plan})
                st = c.call("wait", {"dt": 0.05}).get("now") or c.call("status")
                t_last = None
                continue
            hold = min(self.HOLD_MAX_S, max(self.HOLD_S, self.HOLD_LOOPS * gap))
            cmd = self.act({"state": st, "observation": {}}, lead=lead * DT, hold=hold)
            if cmd is None:                              # the run is over (the review follows): wait one step
                st = c.call("wait", {"dt": DT}).get("now") or c.call("status")
                continue
            rep = c.act(cmd)
            now_t = _time.monotonic()
            if t_last is not None:
                gap = 0.8 * gap + 0.2 * (now_t - t_last)
            t_last = now_t
            if rep.get("now") and rep.get("effect_step") is not None and not rep.get("http_status"):
                lead = min(max(1, int(rep["effect_step"]) - int(st.get("step", 0))), 10)
                self.loop["acts"] += 1
                self.loop["lead"][lead] = self.loop["lead"].get(lead, 0) + 1
                st = rep["now"]
                continue
            st = rep.get("now") or c.call("status")
        return st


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
        course = ((spec or {}).get("stunt") or spec or {}).get("course") or {}
        if course.get("flat"):                       # gen-2 flat formats (trick, distanceflight): the open-control reference
            return FlatReference(spec, seat, seed, **kw)
        return (LowReference if low else Reference)(spec, seat, seed, **kw)
