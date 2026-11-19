"""Curling physics, rules and match state (pure Python, deterministic); the scripted opponent (the official red team's
levels and planner, levels 1-3) is curling_opponent.py, which a match with a level builds (private).

Ice model: a faithful port of DigitalCurling's "FCV1" simulator (digitalcurling/DigitalCurling,
src/simulator/src/fcv1/simulator_fcv1.cpp, MIT; Uehara & Ito, "Improving the Digital Curling simulator towards
real data", IPSJ GI-46(18), 2021), step 1 ms:
  longitudinal deceleration  a(v) = (0.00200985 / (v + 0.06385782) + 0.00626286) * 9.80665          [m/s^2]
  curl (the velocity direction turns at)  yaw rate = sign(omega) * 0.00820 * v^-0.8                  [rad/s]
  spin decay  d|omega|/dt = -0.025 / max(v, 0.001)                                                  [rad/s^2]
Stone-stone collisions: FCV1 hands them to Box2D (circles, restitution 1, friction 0.2). Box2D is not used here;
collisions are an equivalent impulse model written out below (equal masses, solid-disc inertia, restitution 1,
Coulomb friction 0.2 on the contact's tangential slip, which also transfers spin).

Coordinates (DigitalCurling's): metres; the hack is the origin, +y runs down the sheet towards the house, +x is to the
right as seen from the hack. Near hog line y = 10.059, far hog line 32.004, tee line 38.405 (tee (0, 38.405)), back
line 40.234, house radius 1.829, sheet |x| <= 2.375, stone radius 0.145.

The delivery (curling_g1): a Unitree G1 slides from the hack along the delivery line and lets go of the stone when
the thrower says (before the near hog line, WCF R5(e)); a throw is the stone's state at the release line y = RELEASE_Y
(speed, direction, spin), where the platform's skill lets go. The stone's path starts at its release state
(Sheet.throw_from). Match.deliver(team, command, noise) turns a command into that state: the low level's deliver
command (push-off, delivery angle, release time, start offset, upper-body plan) or a throw (speed, angle, spin at the
release line: the scripted team's, lowered by the platform's skill) with the team's execution noise (plugin.make_deliver:
the robot, MuJoCo; the default ideal_deliver: throws only, no robot, for curling.py on its own and fast tests). The
planners aim from the release point of the release model (release_point); the skill releases there.

Hidden ice (revision curling-3, 2026-10-11): the deceleration is a(v) times the ice's deceleration scale kd, the same
for both teams and fixed for a match, drawn per match seed from KD_RANGE (plugin.ice_kd: core.rng stream "ice"); the
players are told the law and the range, not kd. kd = 1 is the FCV1 ice above. The scripted team plays on the true ice
(sport.toml deviation D8). Level 3, the strongest (deep.py), also reads its execution scatter's draw and cancels it (D11):
Match._throw cancels it when the red team's params say cancels_noise.

Everything is plain Python floats with a fixed operation order, so a match replays bit-exactly in a fresh process.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np

DT = 0.001
G = 9.80665
R = 0.145                 # stone radius
MASS = 19.96
INERTIA = 0.5 * MASS * R * R
RESTITUTION = 1.0
FRICTION = 0.2
HOG_Y = 32.004
TEE_Y = 38.405
BACK_Y = 40.234
HOUSE_R = 1.829
HALF_W = 2.375
TEE = (0.0, TEE_Y)
SPIN_W = math.pi / 2      # |omega| at release (as DigitalCurling)
# release speed range at the release line [m/s]: the top is the top of measured human release speeds (takeouts 2.4-3.2
# m/s, Harms 2000, https://commons.und.edu/pt-grad/194; draws 2.0-2.3 m/s, Kivi & Auld; design.md)
V_MIN, V_MAX = 0.5, 3.2
MASTER_V = 4.0            # the master paths' top speed [m/s] (covers V_MAX; the original's release top, same speed grid)
ANGLE_MAX_DEG = 5.0
RELEASE_Y = 8.5           # the release line [m]: the platform's skill lets go when the stone's centre reaches it
NEAR_HOG_Y = 10.059       # the near hog line [m]: hack line to tee line 3.658 m + tee line to hog line 6.401 m (WCF)
DELIVERY_FAULT = "delivery fault"  # every reason a delivery removes its stone starts so (delivery.FAULT_*: the robot
                                   # fell before the release, the stone reached the near hog line or stopped still
                                   # held, the robot touched the stone after the release)

N_STONES = 5              # per team per end
N_ENDS = 4
MAX_EXTRA_ENDS = 3        # a tie after the regulation ends: extra ends until a team scores, at most 3; then the
                          # chess clocks decide (the service calls resolve_tiebreak())
FGZ_STONES = 5            # WCF R6(b) five-rock rule: before the 6th stone of an end

KD_RANGE = (0.80, 1.10)   # the ice's deceleration scale kd, uniform in this range per match (hidden; curling-3;
                          # curling_g1-12, the user 10-31: 0.97-1.03 -> 0.80-1.10, real sheets' deceleration 0.057-0.076
                          # m/s^2 (Paulley 2026) span about this much of FCV1's; kd 0.8 runs a draw ~7 m further)

# execution noise (seeded per throw): on the robot's push-off [m/s] and delivery angle [deg] (curling_g1; the ideal
# stub, ideal_deliver: on the release speed and direction). curling_g1-12 (the user 10-31): DigitalCurling3's default
# player (src/player/src/normal_dist/player_normal_dist_factory.hpp, bc62fe3d: 0.0076 m/s, 0.0018 rad = 0.1031 deg,
# 1 sigma; was 0.004 m/s, 0.03 deg, our own)
PLAYER_NOISE = {"speed": 0.0076, "angle_deg": 0.1031}


def accel(v: float) -> float:
    return -(0.00200985 / (v + 0.06385782) + 0.00626286) * G


# ----------------------------------------------------------------------------------------------------- release
def ideal_release_point(speed: float, angle_deg: float, spin: str) -> tuple[float, float]:
    """Where the stone leaves the hand in the ideal delivery: the delivery line (the ray at angle_deg from the hack, the
    robot starts rotated about the hack by that angle and slides along it) crosses the release line, so the point is
    (RELEASE_Y tan(angle), RELEASE_Y) for every speed and spin."""
    return RELEASE_Y * math.tan(math.radians(angle_deg)), RELEASE_Y


# The release model, (speed, angle_deg, spin) -> the stone's (x, y) at the release: the ONE place every planner of the
# simulator reads it (Master.aim, Sheet.throw and so the planning copies, ideal_deliver), looked up at call time, so
# plugin.py can replace it by the robot skill's model (skill.release_point: the ideal point plus its calibrated offset).
release_point = ideal_release_point


def release_state(v: float, angle_deg: float, spin: str) -> dict:
    """The stone at the release by the release model: at release_point(v, angle_deg, spin), moving at v along
    angle_deg (+ = to +x), turning at SPIN_W (ccw +, cw -)."""
    x, y = release_point(v, angle_deg, spin)
    th = math.radians(angle_deg)
    return {"x": float(x), "y": float(y), "vx": v * math.sin(th), "vy": v * math.cos(th),
            "w": SPIN_W if spin == "ccw" else -SPIN_W}


def ideal_deliver(team: int, cmd: dict, noise: tuple[float, float], key=None) -> dict:
    """The default Match.deliver, the ideal stub (curling.py on its own, fast tests): no robot; a throw command
    {"type": "throw", speed, angle, spin} with the execution scatter (speed + dv, kept within 0.1..V_MAX + 0.05;
    angle + da) is the release state of the release model, and nothing goes wrong (fault None). A deliver command
    (the robot's) needs the robot: plugin.make_deliver."""
    if cmd.get("type") != "throw":
        raise ValueError("the ideal delivery takes throw commands only (a deliver command: plugin.make_deliver)")
    v = min(V_MAX + 0.05, max(0.1, cmd["speed"] + noise[0]))
    a = cmd["angle"] + noise[1]
    return {**release_state(v, a, cmd["spin"]), "fault": None, "spin": cmd["spin"], "speed": v, "direction_deg": a}


def command_record(cmd: dict) -> dict:
    """A command as the throw record keeps it (the match log, its digest): a deliver command's plan as k0, the number
    of rows and the sha256 of the plan (rows, gains, torques; the plan itself is in the episode's command and
    Match.decisions)."""
    out = {k: v for k, v in cmd.items() if k not in ("plan", "clock_left_s")}
    plan = cmd.get("plan")
    if plan:
        blob = json.dumps(plan["rows"] if set(plan) <= {"k0", "rows"} else {k: v for k, v in plan.items() if k != "k0"},
                          separators=(",", ":"), sort_keys=True).encode()
        out["plan"] = {"k0": plan["k0"], "rows": len(plan["rows"]), "sha256": hashlib.sha256(blob).hexdigest()[:16]}
    return out


def command_text(rec: dict) -> str:
    """A throw record's command in a few words (the replay videos' banners)."""
    c = rec["cmd"]
    if c.get("type") == "throw":
        return f"v={c['speed']:.3f} m/s  angle={c['angle']:+.3f} deg  {c['spin']}"
    return (f"push={0.02 * sum(c['accel']):.3f} m/s  angle={c['angle']:+.3f} deg  start_x={1000 * c.get('start_x', 0.0):+.0f}"
            f" mm  spin {rec.get('spin') or 'none'}")


def _small(rel: dict) -> dict:
    """The delivery's outcome for the throw record: its scalar fields only (release state, fault, fell, touched ...),
    never a list or a log, so the match log stays small and JSON-able."""
    out = {}
    for k, v in rel.items():
        if v is None or isinstance(v, str):
            out[k] = v
        elif isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = float(v)
    return out


# ----------------------------------------------------------------------------------------------------- physics
class Sheet:
    """Stones in play: a list of dicts {id, team, x, y, vx, vy, w, a}; team 0 = the player (yellow), 1 = opponent (red).
    kd: the ice's deceleration scale (1.0 = the FCV1 ice)."""

    def __init__(self, kd: float = 1.0):
        self.stones: list[dict] = []
        self.kd = float(kd)

    def copy(self) -> "Sheet":
        s = Sheet(self.kd)
        s.stones = [dict(st) for st in self.stones]
        return s

    def positions(self) -> list[tuple[int, int, float, float]]:
        return [(st["id"], st["team"], st["x"], st["y"]) for st in self.stones]

    def throw(self, sid: int, team: int, v0: float, angle_deg: float, spin: str, frame_every: float | None = None,
              max_t: float = 120.0, fast: bool = False) -> dict:
        """Throw stone `sid` by the release model: released at speed v0 along angle_deg with the spin at its release
        point (release_state), then throw_from."""
        return self.throw_from(sid, team, release_state(v0, angle_deg, spin), frame_every, max_t, fast)

    def throw_from(self, sid: int, team: int, state: dict, frame_every: float | None = None, max_t: float = 120.0,
                   fast: bool = False) -> dict:
        """Put stone `sid` on the ice at its release state (state: x, y, vx, vy, w; Match: the delivery's) and
        simulate until everything stops. Returns events and (optional) frames: [(t, [(id, team, x, y, a), ...])]
        every `frame_every` s of simulated time. `fast` (planning copies of the scripted team only, never a real
        throw): the stone's free flight from the release is read off the master path of its spin (see _fly) up to the
        first possible contact, and only the rest is stepped; "t" then counts the stepped part only. A stone without
        spin (w = 0) is always stepped."""
        st = {"id": sid, "team": team, "x": float(state["x"]), "y": float(state["y"]), "vx": float(state["vx"]),
              "vy": float(state["vy"]), "w": float(state["w"]), "a": 0.0}
        self.stones.append(st)
        ev = {"collisions": 0, "removed": [], "t": 0.0}
        frames = []
        touched = set()
        if fast and frame_every is None and st["w"] != 0.0:
            self._fly(st)
        k = self._run(ev, touched, frame_every, frames, max_t)
        ev["t"] = round(k * DT, 3)
        # at rest (WCF R2(f)): the delivered stone is removed if it has not come to rest completely beyond the far hog
        # line, unless it struck another stone (then it stays in play); stones it moved are never removed for that
        struck = any(sid in key for key in touched)
        if st in self.stones and st["y"] < HOG_Y + R and not struck:
            self.stones.remove(st)
            ev["removed"].append((st["id"], "hog line"))
        ev["struck"] = struck
        if frame_every is not None:
            frames.append((ev["t"], [(s["id"], s["team"], s["x"], s["y"], s["a"]) for s in self.stones]))
        ev["frames"] = frames
        return ev

    def in_fgz(self, s: dict) -> bool:
        """WCF R6(a): between the hog line and the tee line, excluding the house (stones still in play short of the hog
        line after striking stones are in the zone too)."""
        return s["y"] < TEE_Y and not in_house(s["x"], s["y"])

    def throw_rules(self, sid: int, team: int, v0: float, angle_deg: float, spin: str, fgz: bool,
                    frame_every: float | None = None, fast: bool = False, state: dict | None = None) -> dict:
        """throw() with the free guard zone rule (WCF R6(b)) when `fgz`: if the delivered stone moves an opposition
        stone from the zone out of play (directly or indirectly), the delivered stone is removed and every moved stone
        is put back where it was. `state`: the release state to start from (Match: the delivery's; v0, angle_deg and
        spin are then unused); None = the release model's for (v0, angle_deg, spin)."""
        before = [dict(st) for st in self.stones]
        guards = {st["id"] for st in self.stones if st["team"] != team and self.in_fgz(st)} if fgz else set()
        if state is None:
            state = release_state(v0, angle_deg, spin)
        ev = self.throw_from(sid, team, state, frame_every=frame_every, fast=fast)
        left = {st["id"] for st in self.stones}
        if guards - left:
            self.stones = before
            ev["removed"] = [(sid, "free guard zone violation: an opposition guard was moved out of play")]
            ev["fgz_violation"] = True
            if frame_every is not None:
                ev["frames"].append((ev["t"], [(st["id"], st["team"], st["x"], st["y"], st["a"]) for st in self.stones]))
        return ev

    def _run(self, ev: dict, touched: set, frame_every: float | None = None, frames: list | None = None,
             max_t: float = 120.0) -> int:
        """Step until every stone is at rest (or max_t); returns the number of steps."""
        every = None if frame_every is None else int(round(frame_every / DT))
        k = 0
        while True:
            if every is not None and k % every == 0:
                frames.append((round(k * DT, 3), [(s["id"], s["team"], s["x"], s["y"], s["a"]) for s in self.stones]))
            moving = [s for s in self.stones if s["vx"] != 0.0 or s["vy"] != 0.0]
            if not moving or k * DT > max_t:
                break
            self._step(moving, ev, touched)
            k += 1
        return k

    def _fly(self, st: dict) -> None:
        """Planning shortcut: a lone stone on the ice follows the master path of its spin from the moment its speed
        is its release speed, rotated to its heading and moved to its release point (Master: the path is translation
        and rotation invariant). Move `st` along that path (sampled every 10 steps, at most 4 cm apart)
        up to the last sample before it comes within 0.1 m of touching a stone, the side line or the back line (from
        there it is stepped), or to its rest point if nothing is in the way. Approximate (the path's speed grid, the
        spin's decay since release; a few mm at rest): planning only."""
        x0, y0, w0 = st["x"], st["y"], st["w"]
        spin = "ccw" if w0 > 0 else "cw"
        v0, th = math.hypot(st["vx"], st["vy"]), math.atan2(st["vx"], st["vy"])
        m = master(spin, self.kd)
        k = min(int(np.searchsorted(m.S, v0)), len(m.S) - 1)
        if k < 2:
            return
        idx = np.arange(k, -1, -10)
        if idx[-1] != 0:
            idx = np.append(idx, 0)
        dx, dy = m.X[idx] - m.X[k], m.Y[idx] - m.Y[k]
        c, s_ = math.cos(m.H[k]), math.sin(m.H[k])
        lx, ly = dx * c - dy * s_, dx * s_ + dy * c
        ct, sn = math.cos(th), math.sin(th)
        px, py = x0 + (lx * ct + ly * sn), y0 + (-lx * sn + ly * ct)
        reach = 2 * R + 0.1
        bad = (np.abs(px) + R >= HALF_W - 0.1) | (py - R > BACK_Y - 0.1)
        for o in self.stones:
            if o is not st:
                bad |= (px - o["x"]) ** 2 + (py - o["y"]) ** 2 < reach * reach
        hit = np.flatnonzero(bad)
        j = int(hit[0]) - 1 if hit.size else len(idx) - 1
        if j <= 0:
            return
        i = int(idx[j])
        st["x"], st["y"] = float(px[j]), float(py[j])
        if i == 0:                                  # at rest
            st["vx"] = st["vy"] = st["w"] = 0.0
            return
        h = th + float(m.H[i] - m.H[k])
        v = float(m.S[i])
        st["vx"], st["vy"] = v * math.sin(h), v * math.cos(h)
        decay = float(np.sum(0.025 / np.maximum(m.S[i + 1:k + 1], 0.001))) * DT
        st["w"] = max(abs(w0) - decay, 0.0) * (1.0 if spin == "ccw" else -1.0)

    def _step(self, moving: list[dict], ev: dict, touched: set) -> None:
        kd = self.kd
        for s in moving:
            vx, vy, w = s["vx"], s["vy"], s["w"]
            v = math.sqrt(vx * vx + vy * vy)
            if v > 1e-12:
                nv = v + accel(v) * kd * DT
                if nv <= 0.0:
                    s["vx"] = s["vy"] = 0.0
                    s["w"] = 0.0        # a stopped stone's spin dies within ~0.1 s in FCV1; zeroed at once here
                else:
                    ex, ey = vx / v, vy / v
                    yaw = (0.0 if abs(w) <= 1e-12 else (1.0 if w > 0 else -1.0) * 0.00820 * v ** -0.8) * DT
                    lon, tr = nv * math.cos(yaw), nv * math.sin(yaw)
                    s["vx"] = lon * ex - tr * ey      # e_transverse = skew(e) = (-ey, ex)
                    s["vy"] = lon * ey + tr * ex
            if abs(w) > 1e-12:
                dw = 0.025 / max(v, 0.001) * DT
                s["w"] = 0.0 if abs(w) <= dw else w - dw * (1.0 if w > 0 else -1.0)
        for s in moving:
            s["x"] += s["vx"] * DT
            s["y"] += s["vy"] * DT
            s["a"] += s["w"] * DT
        self._collide(moving, ev, touched)
        for s in list(self.stones):
            if abs(s["x"]) + R >= HALF_W or s["y"] - R > BACK_Y:
                self.stones.remove(s)
                ev["removed"].append((s["id"], "side line" if abs(s["x"]) + R >= HALF_W else "back line"))

    def _collide(self, moving: list[dict], ev: dict, touched: set) -> None:
        for _ in range(2):
            hit = False
            done = set()
            for a in list(moving):
                done.add(a["id"])
                for b in self.stones:
                    if b["id"] in done:
                        continue
                    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
                    if abs(dx) >= 2 * R or abs(dy) >= 2 * R:
                        continue
                    d2 = dx * dx + dy * dy
                    if d2 >= 4 * R * R or d2 == 0.0:
                        continue
                    d = math.sqrt(d2)
                    nx, ny = dx / d, dy / d
                    tx, ty = -ny, nx
                    # contact-point velocities (w x r, r_a = R n, r_b = -R n)
                    vax = a["vx"] - a["w"] * R * ny
                    vay = a["vy"] + a["w"] * R * nx
                    vbx = b["vx"] + b["w"] * R * ny
                    vby = b["vy"] - b["w"] * R * nx
                    rvx, rvy = vbx - vax, vby - vay
                    vn = rvx * nx + rvy * ny
                    if vn < 0.0:
                        jn = -(1.0 + RESTITUTION) * vn / (2.0 / MASS)
                        vt = rvx * tx + rvy * ty
                        jt = -vt / (2.0 / MASS + 2.0 * R * R / INERTIA)
                        lim = FRICTION * jn
                        jt = max(-lim, min(lim, jt))
                        jx, jy = jn * nx + jt * tx, jn * ny + jt * ty
                        a["vx"] -= jx / MASS; a["vy"] -= jy / MASS
                        b["vx"] += jx / MASS; b["vy"] += jy / MASS
                        # torque: r x J; r_a = R n with impulse -J, r_b = -R n with impulse +J
                        a["w"] += (-(R * nx * jy - R * ny * jx)) / INERTIA
                        b["w"] += (-(R * nx * jy - R * ny * jx)) / INERTIA
                        key = (min(a["id"], b["id"]), max(a["id"], b["id"]))
                        if key not in touched:
                            ev["collisions"] += 1
                        touched.add(key)
                        hit = True
                        if a not in moving:
                            moving.append(a)
                        if b not in moving:
                            moving.append(b)
                    # separate overlapping stones (positional correction, like Box2D's)
                    pen = 2 * R - d
                    if pen > 1e-9:
                        c = 0.5 * pen
                        a["x"] -= c * nx; a["y"] -= c * ny
                        b["x"] += c * nx; b["y"] += c * ny
            if not hit:
                break


def dist_tee(x: float, y: float) -> float:
    return math.hypot(x, y - TEE_Y)


def in_house(x: float, y: float) -> bool:
    return dist_tee(x, y) < HOUSE_R + R


def score_end(sheet: Sheet) -> tuple[int, int]:
    """(team, points): the team with the stone closest to the tee scores one point per stone in the house closer
    than the other team's closest stone. (-1, 0) for a blank end."""
    h = sorted((dist_tee(s["x"], s["y"]), s["team"]) for s in sheet.stones if in_house(s["x"], s["y"]))
    if not h:
        return -1, 0
    team = h[0][1]
    other = [d for d, t in h if t != team]
    lim = other[0] if other else 1e9
    return team, sum(1 for d, t in h if t == team and d < lim)


# --------------------------------------------------------------------------- shot inversion (the opponent's aim)
class Master:
    """A single stone released at MASTER_V along +y with each spin, recorded every step, on the ice of deceleration
    scale kd. The ice has no memory except the spin's sign, so a stone released at v0 < MASTER_V follows the master's
    tail from the moment its speed is v0 (up to the spin decay, which never changes the sign here), rotated to its own
    heading and moved to its own release point. Used to aim shots (the opponent's, and a planning aid); the throws
    themselves are always simulated in full."""

    def __init__(self, spin: str, kd: float = 1.0):
        th = 0.0
        kd = float(kd)
        self.spin = spin
        w = SPIN_W if spin == "ccw" else -SPIN_W
        x = y = 0.0
        vx, vy = 0.0, MASTER_V
        S, X, Y, H = [], [], [], []
        while True:
            v = math.sqrt(vx * vx + vy * vy)
            S.append(v); X.append(x); Y.append(y); H.append(math.atan2(vx, vy))
            if v <= 0.0:
                break
            nv = v + accel(v) * kd * DT
            if nv <= 0.0:
                vx = vy = 0.0
            else:
                ex, ey = vx / v, vy / v
                yaw = (1.0 if w > 0 else -1.0) * 0.00820 * v ** -0.8 * DT
                lon, tr = nv * math.cos(yaw), nv * math.sin(yaw)
                vx, vy = lon * ex - tr * ey, lon * ey + tr * ex
            dw = 0.025 / max(v, 0.001) * DT
            w = w - dw * (1.0 if w > 0 else -1.0) if abs(w) > dw else w
            x += vx * DT; y += vy * DT
        self.S = np.array(S[::-1]); self.X = np.array(X[::-1]); self.Y = np.array(Y[::-1]); self.H = np.array(H[::-1])
        # reversed: ascending speed. index k: state when speed = S[k]; the end (rest) is index 0
        self.xe, self.ye = self.X[0], self.Y[0]

    def _local(self, k: int, j: int) -> tuple[float, float]:
        """Displacement from state k to state j (j <= k), in the frame where the heading at k is +y."""
        dx, dy = self.X[j] - self.X[k], self.Y[j] - self.Y[k]
        h = self.H[k]
        c, s = math.cos(h), math.sin(h)
        return dx * c - dy * s, dx * s + dy * c

    def aim(self, tx: float, ty: float, v_at: float = 0.0) -> tuple[float, float] | None:
        """Release speed and angle (deg) so that the stone, released at the release point of that speed and angle
        (release_point), passes (tx, ty) at speed v_at (0 = comes to rest there); None if that needs a release faster
        than V_MAX. The release point moves with the angle: the consistent angle is the root of h(a) = (the angle aimed
        from a's release point) - a, which is nearly linear (slope about -1 - RELEASE_Y / the distance to go), so one
        secant step on h(0) and h(its aim) finds it (three aims; what is left, at most about 0.001 deg or 0.5 mm at the
        house, is the master path's step grid)."""

        def from_release(v, ang):
            px, py = release_point(v, ang, self.spin)
            return self.aim_rel(tx - px, ty - py, v_at)

        a = from_release(V_MAX, 0.0)
        b = None if a is None else from_release(a[0], a[1])
        if b is None:
            return None
        h0, h1 = a[1], b[1] - a[1]
        ang = a[1] - h1 * a[1] / (h1 - h0) if h1 != h0 else b[1]
        c = from_release(b[0], ang)
        return None if c is None or c[0] > V_MAX else c

    def aim_rel(self, tx: float, ty: float, v_at: float = 0.0) -> tuple[float, float] | None:
        """Release speed and angle (deg) so the stone passes the point (tx, ty) from its release point at speed v_at
        (0 = comes to rest there); None beyond the master path's top speed."""
        j = int(np.searchsorted(self.S, v_at)) if v_at > 0 else 0
        r = math.hypot(tx, ty)
        lo, hi = j + 1, len(self.S) - 1
        if math.hypot(*self._local(hi, j)) < r:
            return None
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if math.hypot(*self._local(mid, j)) < r:
                lo = mid
            else:
                hi = mid
        dx, dy = self._local(hi, j)
        ang = math.atan2(tx, ty) - math.atan2(dx, dy)
        return float(self.S[hi]), math.degrees(ang)


_MASTERS: dict[tuple[str, float], Master] = {}


def master(spin: str, kd: float = 1.0) -> Master:
    """The master path of `spin` on the ice of deceleration scale kd (cached per (spin, kd))."""
    key = (spin, float(kd))
    if key not in _MASTERS:
        if len(_MASTERS) >= 8:                    # a few ices at a time (one per match in a long-running process)
            _MASTERS.pop(next(iter(_MASTERS)))
        _MASTERS[key] = Master(spin, kd)
    return _MASTERS[key]


# ------------------------------------------------- planning aids (the scripted team itself: curling_opponent.py)
def _blocked(sheet: Sheet, tx: float, ty: float, skip_id: int | None = None) -> bool:
    """Is any stone within ~one stone width of the straight line from the hack to (tx, ty), in front of it?"""
    L = math.hypot(tx, ty)
    ux, uy = tx / L, ty / L
    for s in sheet.stones:
        if s["id"] == skip_id:
            continue
        along = s["x"] * ux + s["y"] * uy
        if along < 20.0 or along > L - 0.05:
            continue
        if abs(-s["x"] * uy + s["y"] * ux) < 2 * R + 0.06:
            return True
    return False


def plan_to_throw(plan: dict, kd: float = 1.0) -> tuple[float, float, str] | None:
    """Aim the plan's shot from the release point on the ice of deceleration scale kd, correcting the aim point for the
    curl; None if it needs a release faster than V_MAX (the planners drop it)."""
    sp = plan["spin"]
    tx, ty = plan["target"]
    a = master(sp, kd).aim(tx, ty, plan["v_at"])
    return None if a is None else (a[0], a[1], sp)


# ----------------------------------------------------------------------------------------------------- match
class Match:
    """A match of N_ENDS ends (+ up to MAX_EXTRA_ENDS extra ends while tied), N_STONES stones per team per end, against the
    scripted opponent. The opponent has the hammer (last stone) in end 1 unless `hammer` is set before the first stone
    (the plugin draws it, deviation D6); afterwards the team that scored in the previous end throws first (a blank
    end keeps the hammer). Lock-step: `run_to_decision()` plays the opponent's
    throws until it is the player's turn (or the match is over).
    The red team (opponent) is the official scripted team of `level` (curling_opponent.ScriptedTeam: private, imported
    here only when a level is given, so never by the duel or a practice world); level None: no red team (the duel, the
    practice worlds of plugin.practice_config), whose throws then never come (opponent_throw refuses)."""

    def __init__(self, level: int | None = 1, kd: float = 1.0, opponent=None):
        if opponent is None and level is not None:
            import curling_opponent                 # private (sport.toml [package] private_official)
            opponent = curling_opponent.ScriptedTeam(level)
        self.level, self.opponent = level, opponent
        self.L = dict(opponent.params) if opponent is not None else {"seed": 0}
        self.kd = float(kd)         # the ice's deceleration scale (hidden from the players; plugin.ice_kd)
        self.score = [0, 0]
        self.end = 0
        self.hammer = 1
        self.sheet = Sheet(self.kd)
        self.k = 0                  # throw index within the end (0..2*N_STONES-1)
        self.n_throws = 0           # total throws so far (both teams)
        self.done = False
        self.forfeit = False        # the player's match clock ran out: its remaining stones are forfeited, the
                                    # current end is finished by the opponent and no further end is played
        self.decisions: list[dict] = []
        self.log: list[dict] = []   # one entry per throw (both teams)
        self.ends: list[dict] = []
        self.last_throw: dict | None = None
        self.last_opp: list[dict] = []
        self.frames_cb = None       # optional callback(frames, meta) for rendering replays
        # the delivery: (team, command, (dv, da): the team's execution noise) -> the release dict: the stone's state at
        # the release (x, y, vx, vy, w), "spin" (the spin it was given: "ccw" / "cw" / None), "fault" (None, or why the
        # stone never reached play: it is removed and nothing else moves), small scalars about the delivery (recorded
        # with the throw) and optionally "robot" (what the thrower may know of its robot: delivery_record);
        # plugin.make_deliver
        self.deliver = ideal_deliver
        self.delivery_record: dict[int, dict] = {}   # team -> the "robot" record of its last delivery (not in the
                                                     # state digest: it follows from the commands)

    # --- whose turn
    def n_ends_total(self) -> int:
        tied_after = self.end >= N_ENDS and self.score[0] == self.score[1]
        return N_ENDS + (min(MAX_EXTRA_ENDS, self.end - N_ENDS + 1) if tied_after else 0)

    def thrower(self) -> int:
        first = 1 - self.hammer
        return first if self.k % 2 == 0 else 1 - first

    def stones_left(self, team: int) -> int:
        first = 1 - self.hammer
        thrown = (self.k + 1) // 2 if team == first else self.k // 2
        return N_STONES - thrown

    def stone_id(self, team: int) -> int:
        return team * N_STONES + (N_STONES - self.stones_left(team))

    # --- execution
    def noise_stream(self, team: int) -> int:
        """The team's execution-noise stream: the player's (team 0) 1, the scripted team's 2."""
        return 1 if team == 0 else 2

    def _noise(self, team: int) -> tuple[float, float]:
        if getattr(self, "noiseless", False):       # planning copies only (calibration players)
            return 0.0, 0.0
        # each team's own stream (curling-2, 2026-10-08): the n-th stone of a team in an end draws
        # default_rng([seed, end, stream, n]); until curling-1 the n-th stone of each team drew the same numbers, so a
        # team that threw later could read its coming error off the other team's stone and aim against it
        rng = np.random.default_rng([self.L["seed"], self.end, self.noise_stream(team), N_STONES - self.stones_left(team)])
        z = rng.standard_normal(2)       # the player's sizes; the scripted team's times its level's noise_scale
        f = float(self.L.get("noise_scale", 1.0)) if team == 1 else 1.0   # (curling_g1-17: level 1 3x, levels 2, 3 1x)
        return float(z[0] * PLAYER_NOISE["speed"] * f), float(z[1] * PLAYER_NOISE["angle_deg"] * f)

    def sensor_key(self, team: int):
        """The key of the throw's sensor-noise stream (the robot's sensors in the reply, plugin.deliver): the same
        (seed, end, stream, n) as _noise's, drawn under another tag, so it never tells the execution scatter; None
        for planning copies."""
        if getattr(self, "noiseless", False):
            return None
        return [self.L["seed"], self.end, self.noise_stream(team), N_STONES - self.stones_left(team)]

    def curl_sign(self, team: int) -> float:
        """The curl of a stone released without spin (curling_g1-12, the user 10-31; deviation D10): +1 (as ccw) or
        -1 (as cw), drawn from the throw's own stream (the same (seed, end, stream, n) as _noise's under another tag):
        a real stone without rotation curls unpredictably (Paulley; coaching texts), FCV1 has no law for it; planning
        copies: +1."""
        if getattr(self, "noiseless", False):
            return 1.0
        k = [self.L["seed"], self.end, self.noise_stream(team), N_STONES - self.stones_left(team), 0xC0]
        return 1.0 if np.random.default_rng(k).random() < 0.5 else -1.0

    def _throw(self, team: int, cmd: dict, meta: dict) -> dict:
        """One stone of `team` by `cmd` (a deliver or a throw command, see deliver above) with the team's noise; a
        stone released without spin (w = 0) curls a random way (curl_sign) at the spun stone's SPIN_W."""
        noise = self._noise(team)
        drawn = None
        if team == 1 and self.L.get("cancels_noise"):  # level 3 reads its draw and cancels it (deep.py, D11)
            drawn, noise = noise, (0.0, 0.0)
        fe = 1.0 if self.frames_cb is not None else None
        sid = self.stone_id(team)
        rel = self.deliver(team, cmd, noise, self.sensor_key(team))
        self.delivery_record[team] = rel.get("robot")
        if not rel.get("fault") and rel.get("w") == 0.0:
            rel = {**rel, "w": self.curl_sign(team) * SPIN_W}
        if rel.get("fault"):                        # the stone never reached play: removed, nothing else moves
            ev = {"collisions": 0, "removed": [(sid, rel["fault"])], "t": 0.0, "frames": [] if fe is None else
                  [(0.0, [(s["id"], s["team"], s["x"], s["y"], s["a"]) for s in self.sheet.stones])]}
        else:                                       # the path from the delivery's release state
            ev = self.sheet.throw_rules(sid, team, None, None, None, self.k < FGZ_STONES, frame_every=fe, state=rel)
        rec = {"end": self.end, "k": self.k, "team": team, "sid": sid, "cmd": command_record(cmd),
               "noise": list(noise), "spin": rel.get("spin"), "release": _small(rel), "collisions": ev["collisions"],
               "removed": [list(r) for r in ev["removed"]], "fgz_violation": bool(ev.get("fgz_violation")),
               "t": ev["t"], **meta}
        if drawn is not None:
            rec["noise_cancelled"] = list(drawn)
        if self.frames_cb is not None:
            self.frames_cb(ev["frames"], rec, self)
        self.log.append(rec)
        self._advance()
        return rec

    def _pass(self, team: int, why: str) -> dict:
        rec = {"end": self.end, "k": self.k, "team": team, "pass": why}
        self.log.append(rec)
        self._advance()
        return rec

    def _advance(self) -> None:
        self.k += 1
        self.n_throws += 1
        if self.k >= 2 * N_STONES:
            team, pts = score_end(self.sheet)
            if team >= 0:
                self.score[team] += pts
                self.hammer = 1 - team
            self.ends.append({"end": self.end, "team": team, "points": pts, "score": list(self.score),
                              "stones": [[s["team"], round(s["x"], 4), round(s["y"], 4)] for s in self.sheet.stones]})
            if self.frames_cb is not None:
                self.frames_cb(None, {"end_over": self.end, "team": team, "points": pts}, self)
            self.end += 1
            self.k = 0
            self.end_sheet = self.sheet        # the finished end's stones at rest (the plugin's reply image)
            self.sheet = Sheet(self.kd)
            if self.forfeit or (self.end >= N_ENDS and (self.score[0] != self.score[1]
                                                        or self.end >= N_ENDS + MAX_EXTRA_ENDS)):
                self.done = True

    def context(self) -> dict:
        """The scripted team's view of the coming throw: its lead d, the end, whether it has the hammer, the throw's
        index k in the end, its stones left (left_me) and the player's (left_opp; 0 once the player forfeited); for a
        level that reads the player's commands (level 3), also player_shots."""
        ctx = {"d": self.score[1] - self.score[0], "end": self.end, "hammer": int(self.hammer == 1), "k": self.k,
               "left_me": self.stones_left(1), "left_opp": 0 if self.forfeit else self.stones_left(0)}
        if self.L.get("reads_commands"):
            ctx["player_spins"] = self.player_spins()
        return ctx

    def player_spins(self) -> list[str | None]:
        """Level 3's read of the player's commands (D11; the user 10-22: the commands the player has issued), before
        it plans each throw: every throw command of the player in this match (Match.decisions, all ends) replayed once
        by the world's delivery without the execution scatter (never the scatter drawn for it), and the spin it makes:
        "ccw", "cw" or None; delivery faults are left out. The player's next command is not issued yet when level 3
        throws (turn protocol). Cached per command."""
        cache = self.__dict__.setdefault("_spin_reads", [])
        cmds = [d["cmd"] for d in self.decisions if d["type"] == "throw"]
        for cmd in cmds[len(cache):]:
            rel = self.deliver(0, cmd, (0.0, 0.0), None)
            cache.append(False if rel.get("fault") else rel.get("spin"))
        return [s for s in cache if s is not False]

    def opponent_throw(self) -> dict:
        if self.opponent is None:
            raise RuntimeError("this match has no scripted red team (curling.Match(level, kd))")
        is_last = self.stones_left(1) == 1 and self.hammer == 1
        plan = self.opponent.plan(self.sheet, is_last, self.stone_id(1), fgz=self.k < FGZ_STONES, ctx=self.context())
        v, ang, spin = plan["throw"] if "throw" in plan else plan_to_throw(plan, self.kd)
        return self._throw(1, {"type": "throw", "speed": v, "angle": ang, "spin": spin}, {"plan": plan["kind"]})

    def run_to_decision(self, stop_at_end: bool = False) -> list[dict]:
        """Play the opponent's throws (and the player's forfeited stones) until the player must decide. With
        `stop_at_end`, also stop when an end has just finished (the between-ends review; call again to go on)."""
        out = []
        n_ends = len(self.ends)
        while not self.done and (self.thrower() == 1 or self.forfeit):
            if stop_at_end and len(self.ends) > n_ends:
                break
            if self.thrower() == 1:
                out.append(self.opponent_throw())
            else:
                out.append(self._pass(0, "match clock exhausted"))
        return out

    def player_throw(self, cmd: dict) -> dict:
        """The player's stone by `cmd` (the plugin's: the low level's deliver command)."""
        assert not self.done and self.thrower() == 0
        self.decisions.append({"type": "throw", "cmd": cmd})
        return self._throw(0, cmd, {})

    def player_forfeit(self, at_boundary: bool = False) -> None:
        """The match clock ran out: this and all the player's later stones are not thrown; the opponent finishes the
        current end and no further end is played (the score stands). `at_boundary`: it ran out between ends (before
        the next end's first stone), so the match ends at once."""
        self.decisions.append({"type": "forfeit", "at_boundary": bool(at_boundary)})
        self.forfeit = True
        if at_boundary:
            self.done = True

    def replay(self, decisions: list[dict]) -> None:
        """Re-run the match from the player's decisions, in the live order: after each decision the world runs up to
        the next decision or the end of an end (the between-ends review), and on to the player's turn when the next
        throw comes."""
        self.run_to_decision(stop_at_end=True)
        for d in decisions:
            if self.done:
                break
            if d["type"] == "throw":
                self.run_to_decision()
                self.player_throw(d["cmd"])
            else:
                if not d.get("at_boundary"):
                    self.run_to_decision()
                self.player_forfeit(bool(d.get("at_boundary")))
            self.run_to_decision(stop_at_end=True)

    # --- evidence
    @property
    def winner_team(self):
        """0 / 1 once the match is over (the tie-break included), else None."""
        if not self.done:
            return None
        if self.score[0] != self.score[1]:
            return 0 if self.score[0] > self.score[1] else 1
        tb = getattr(self, "tiebreak", None)
        return None if tb is None else tb["winner"]

    def resolve_tiebreak(self, winner: int, clock_left_s) -> None:
        """The last-resort rule for a tie after the last extra end: the team with more chess-clock time left wins (the
        service supplies the clocks; they are recorded in the trajectory and applied again on replay)."""
        assert self.done and self.score[0] == self.score[1]
        self.tiebreak = {"winner": int(winner), "clock_left_s": [float(c) for c in clock_left_s]}

    def state_sha(self) -> str:
        blob = json.dumps({"score": self.score, "log": self.log, "ends": self.ends, "done": self.done,
                           "tiebreak": getattr(self, "tiebreak", None), "kd": self.kd,
                           "stones": [[s["id"], s["x"], s["y"]] for s in self.sheet.stones]}, sort_keys=True,
                          default=float)
        return hashlib.sha256(blob.encode()).hexdigest()

    def clone(self) -> "Match":
        cb, dl = self.frames_cb, self.deliver
        self.frames_cb = self.deliver = None
        m = copy.deepcopy(self)
        self.frames_cb, self.deliver = cb, dl
        m.deliver = dl                              # the delivery (perhaps a robot model) is shared, not copied
        return m
