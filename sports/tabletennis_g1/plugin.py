"""Table tennis on the Unitree G1 (tabletennis_g1), on the core's World plugin contract (core/sport.py, eo-world/1):
the Engineer track only (the joint layer: open robot control of the G1's 29 joints).

  world + referee  sim/g1duel.Game: two G1s at the two ends of the table (sim/g1world.World), the ITTF referee and
                   service judge (sim/serve.py), one game to 5. format match: seat A against the platform's opponent
                   (side "opponent" = robot B, sim/opponent.py: a peer G1 on the same joint interface, levels 1-3
                   and the BOSS level 4); format duel: seats A and B. step = Game.step(); a point end freezes the
                   world for the reviews.
  actions          the joint layer (no skill): joints {q (rows of 29 targets, or 17 of the waist and arms), kp, kd,
                   qd} through the robot's open-control arbiter (bodies/control/opencontrol.py:
                   targets saturated at the ranges and speed limits, the gains clipped at the simulator's stability
                   bound, the PD on the joint sensors' reading, the motors' torque-speed curves; no walking service: the legs are the program's from every point's start), toss {pos, height} (the
                   service); every position in the seat's own frame.
  observation      the robot's own sensors (joints, motor torques, the pelvis IMU), the pelvis's pose and velocity from
                   the venue's motion capture, the racket's pose, the robot's status (reflex, fall), score,
                   the serve, heard contacts; the cameras behind and beside the seat's robot (4 frames 40 ms apart,
                   drawn by the sport itself, the declared latency).
  practice         sim/devworld.py: the ball machine (opponent none), the practice player (opponent practice_player: the duel's
                   world with a non-official program of its own on the other robot, practice_player/partner.py in its own
                   container, core/practice_player.py) and, in format duel, both robots yours (self); never the official opponent.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import tomllib

import numpy as np

from core import parity
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused

HERE = Path(__file__).resolve().parent
SIM = HERE / "sim"
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

import g1world as GW  # noqa: E402

DECL = tomllib.loads((HERE / "sport.toml").read_text())
DT = GW.CONTROL_DT
SEATS = ("A", "B")
OPPONENT = "opponent"                                     # the platform side of format match (robot B)
REVISION = "g1tt-10+core-0.5"                             # = sport.toml revision
N_JOINTS = 29
N_UPPER = 17
MAX_ROWS = 300
IMAGE_LAYOUT = ("2 rows x 4 columns. Row 1: camera behind your robot looking down the table; row 2: camera at the side. "
                "Columns: four camera frames 40 ms apart, oldest left, latest right; each tile is stamped with its "
                "control step k and its time t since the current ball was played (observation.view_steps, "
                "view_times). Yellow marks every 0.25 m along the table edges. The side camera looks along +x: your "
                "robot is on the right.")
ACT_CALL = ("{'type':'joints','q':[29 targets] or [[29], ...] (rows, one per 10 ms step from the next) or 17 / rows of "
            "17 (waist and arms; the legs keep their last targets), optional 'kp', 'kd' (one number or one per column "
            "of q, any non-negative value; above limits.kp_max / kd_max, the simulator's stability bound, clipped to "
            "it), 'qd' (velocity targets, q's shape)} | {'type':'toss','pos':[x,y,z],'height':H} (your service)")
NO_WALK = ("no walking service in this task: your program drives the legs itself (joints with all 29 targets); walk "
           "is refused")


def _vec(n, doc):
    return {"type": "vector", "len": n, "doc": doc}


LOW_SCHEMA = {
    "joints": {"q": {"type": "list", "len": "29 or 17", "max_rows": MAX_ROWS,
                     "doc": "joint position targets (rad, the Unitree SDK order of spec joints): one row or rows of 29 "
                            "(all joints: the legs become yours) or of 17 (waist and arms), row i for control step "
                            "now + 1 + i, the last row held"},
               "kp": {"type": "number|vector", "default": None, "doc": "PD stiffness (N m/rad): one or one per column"},
               "kd": {"type": "number|vector", "default": None, "doc": "PD damping (N m s/rad): one or one per column"},
               "qd": {"type": "list", "default": None, "doc": "optional velocity targets (rad/s), q's shape"}},
    "toss": {"pos": _vec(3, "the toss point (your frame): behind your end line (y <= -1.39), 0.02 <= z <= 0.9, within "
                            "0.9 m of your pelvis horizontally"),
             "height": {"type": "number", "min": 0.16, "max": 1.0, "doc": "how far the ball rises above pos (m)"}}}


def _rows(x, widths, name, max_rows=MAX_ROWS):
    a = np.asarray(x, float)
    if a.ndim == 1:
        a = a[None]
    if a.ndim != 2 or a.shape[1] not in widths or not 1 <= len(a) <= max_rows or not np.all(np.isfinite(a)):
        raise Refused(f"{name}: one row or 1-{max_rows} rows of {' or '.join(map(str, widths))} finite numbers")
    return a


def validate(body: dict) -> dict:
    """A seat's act -> a low-level command (refused with the reason)."""
    if not isinstance(body, dict):
        raise Refused("an act is a JSON object: " + ACT_CALL)
    t = body.get("type")
    if t == "walk" or (t == "joints" and body.get("walk") is not None):
        raise Refused(NO_WALK)
    if t == "joints":
        bad = sorted(set(body) - {"type", "q", "kp", "kd", "qd", "request_id", "entity"})
        if bad:
            raise Refused(f"joints: unknown fields {bad}")
        if "q" not in body:
            raise Refused("joints needs q")
        try:
            q = _rows(body["q"], (N_JOINTS, N_UPPER), "q")
            out = {"type": "joints", "q": q.tolist()}
            for k in ("kp", "kd"):
                if body.get(k) is not None:
                    a = np.asarray(body[k], float)
                    if a.ndim > 1 or (a.ndim == 1 and len(a) != q.shape[1]) or not np.all(np.isfinite(a)):
                        raise Refused(f"{k}: one number or one per column of q")
                    out[k] = a.tolist()
            if body.get("qd") is not None:
                qd = _rows(body["qd"], (q.shape[1],), "qd")
                if len(qd) not in (1, len(q)):
                    raise Refused("qd: one row or one per row of q")
                out["qd"] = qd.tolist()
        except (TypeError, ValueError) as exc:
            raise Refused(f"joints: numbers only ({exc})")
        return out
    if t == "toss":
        try:
            p = np.asarray(body.get("pos"), float)
            h = float(body.get("height"))
        except (TypeError, ValueError):
            raise Refused("toss: {'type':'toss','pos':[x,y,z],'height':H}")
        if p.shape != (3,) or not np.all(np.isfinite(p)) or not np.isfinite(h):
            raise Refused("toss: {'type':'toss','pos':[x,y,z],'height':H}")
        return {"type": "toss", "pos": p.tolist(), "height": h}
    raise Refused("unknown act type; " + ACT_CALL)


def _serve_state(g, seat) -> dict:
    """The racket sports' common `serve` observation (phase waiting | open | tossed | done, opens_in_s, deadline_in_s,
    tossed_at_step) with table tennis's extras."""
    import serve as SV
    side = _side(g, seat)
    rs, sv = g.rs, g.rs["serve"]
    you = rs["server"] == side
    det = sv["phase"]
    if det == "ready" and g.k >= sv["open_k"]:
        det = "open"
    ph = {"ready": "waiting", "open": "open", "rest": "tossed", "toss": "tossed", "struck": "tossed"}.get(det, "done")
    det = {"rest": "toss resting", "toss": "toss rising/falling"}.get(det, det)
    out = {"phase": ph, "court": "any", "opens_in_s": round(max(0.0, (sv["open_k"] - g.k) * DT), 3),
           "deadline_in_s": round(max(0.0, (sv["deadline_k"] - g.k) * DT), 3) if ph in ("waiting", "open") else 0.0,
           "tossed_at_step": None if sv["toss"] is None else int(sv["toss"]["k"]),
           "server": "you" if you else "opponent", "detail": det}
    if you:
        out.update(delay_faults=g.delay_faults[side], delay_limit=SV.DELAY_LIMIT, lets_in_row=g.serve_lets,
                   let_limit=SV.LET_LIMIT)
        if sv["toss"] is not None:
            out["toss"] = {"pos": sv["toss"]["pos"], "height": sv["toss"]["height"],
                           "projected_at_step": int(sv["toss"]["k"]) + SV.TOSS_REST_STEPS}
    return out


def _side(g, seat):
    return "B" if seat in ("B", OPPONENT) else "A"


def _r(a, n=5):
    return [round(float(x), n) for x in np.asarray(a, float).ravel()]


class G1TT(MatchBase):
    """Both formats: match (seat A against the platform's opponent, side `opponent`) and duel (seats A and B); the
    practice worlds (sim/devworld.py) too."""

    def __init__(self, cfg):
        import g1duel
        self.cfg = cfg
        self.duel = len(cfg.seats) > 1
        pr = (cfg.params or {}).get("practice") or {}
        self.practice = pr.get("opponent")
        self.machine = None
        if self.practice == "none":                     # the ball machine; the other side is off the field
            import devworld
            self.g = g1duel.Game(seed=cfg.seed, first="A", sides=SOLO)
            self.machine = devworld.Machine(self.g, cfg.seed)
        elif self.duel:
            self.g = g1duel.Game(seed=cfg.seed, first=cfg.first or "A")
        else:
            lv = None
            if cfg.platform:
                c = next(iter(cfg.platform.values()), {}) or {}
                lv = c.get("level")
            level = int(str(lv).lstrip("L")) if lv else int(cfg.level or 1)
            self.level = level
            # g1tt-10 (core 0.5.6, v0.1 1.4): the opponent is a platform seat: its program (opponent.Program) in a
            # process of its own sees platform_observe() of every step at the seat's latencies and its commands come
            # back as a seat's acts (apply(OPPONENT, ...)). Without a platform seat (a config the Host did not set
            # up, an episode recorded before g1tt-10) the program runs in line in the world, with the same views
            self.g = g1duel.Game(seed=cfg.seed, first="A", opponent_level=level,
                                 opponent_timing=parity.seat_timing(cfg, DECL),
                                 opponent_inline=not getattr(cfg, "platform_seat", None))
        self.dt = DT
        self.reviewed = 0
        self.side_names = {"A": "A", "B": "B" if self.duel else OPPONENT}

    @property
    def k(self):
        return self.g.k

    # world + referee
    def step(self):
        g = self.g
        n = len(g.points)
        if self.machine is not None:
            self.machine.before_step()
        g.step()
        if len(g.points) > n:
            p = g.points[-1]
            return [{"kind": "point", **{k: v for k, v in p.items() if k != "robots"}}]
        return []

    def platform_seats(self):
        """core 0.5.6: format match's opponent is a platform seat (none in a duel or a practice world, or when its
        program runs in line)."""
        g = self.g
        return [OPPONENT] if g.opp_level is not None and g.opp is None and self.machine is None else []

    def platform_observe(self, side, k):
        """core 0.5.6, under the world's lock after step k: the opponent's view (sim/opponent.py view: its robot at
        the state latency, the ball at the camera latency, the referee's state, the contacts heard; the truth of
        TP1 / TP2 for levels 3-4)."""
        return self.g.opp_view() if side == OPPONENT else None

    def apply(self, seat, cmd):
        g = self.g
        if seat == OPPONENT:                            # the opponent's program (a platform seat): joints, toss
            return g.opp_command(cmd) if g.opp_level is not None else {"rejected": "no opponent"}
        side = _side(g, seat)
        if cmd.get("type") == "noop":
            return {}
        if cmd["type"] == "toss":
            if self.machine is not None:
                return {"rejected": "no service in the ball machine's world (it feeds every ball)"}
            return g.toss(side, cmd["pos"], cmd["height"])
        return g.install(side, cmd)

    def phase(self):
        g = self.g
        if g.done:
            return Phase(FINISHED, reason="match_over")
        if len(g.points) > self.reviewed:
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats), reason=g.points[-1]["how"])
        return Phase(PLAYING)

    def resume(self):
        self.reviewed = len(self.g.points)
        self.g.review_done()

    def unit(self):
        return len(self.g.points)

    def scores(self):
        s = self.g.score
        return {"A": s["A"], self.side_names["B"]: s["B"]}

    def tiebreaks(self):
        names = self.side_names
        return [("game", lambda m: names.get(m.g.winner) if m.g.winner else None)]

    def state_digest(self):
        h = hashlib.sha256(self.g.state_sha().encode())
        if self.machine is not None:
            h.update(self.machine.digest().encode())
        return h.hexdigest()

    # observation (the seat's own frame)
    def observe(self, seat, query=None):
        g = self.g
        side = _side(g, seat)
        other = GW.OTHER[side]
        R = g.W.robots[side]
        st = R.state(g.d)
        rs = g.rs
        o = {"point": rs["point"] + 1, "score": {"you": g.score[side], "opponent": g.score[other]},
             "ball": "serve" if rs["hits_in_point"] <= 1 else "return",
             "t_since_played": round((g.k - rs["played_k"]) * DT, 3),
             "serve_in_s": round(max(0.0, (rs["launch"] - g.k) * DT), 3), "ball_in_play": g.in_play(),
             "ball_state": ("your serve" if rs["server"] == side and rs["last_hitter"] is None else
                            "coming to you" if rs["expect"] == side else "going to the opponent"),
             "you_serve": rs["server"] == side, "you_receive_serve": rs["receiver"] == side,
             "serve": _serve_state(g, seat),
             "q": _r(st["q"]), "qd": _r(st["qd"], 4), "tau": _r(st["tau"], 3), "q_target": _r(st["target"]),
             "kp": _r(st["kp"], 3), "kd": _r(st["kd"], 3),
             "imu": {"quat": _r(st["quat"], 6), "gyro": _r(st["gyro"], 5), "gravity": _r(st["gravity"], 6)},
             "pelvis": {"pos": _r(st["pelvis"]), "vel": _r(st["pelvis_vel"], 4), "yaw": round(st["yaw"], 5)},
             "base_xy": _r(st["pelvis"][:2]),
             "paddle_pos": _r(st["paddle_pos"], 4), "paddle_normal": _r(st["paddle_normal"], 4),
             "robot": R.status(),
             "owners": dict(R.arb.owner),
             "command": copy.deepcopy(g.commands[side]),
             "points": [{k: v for k, v in p.items() if k in ("point", "winner", "how", "score")}
                        for p in g.points[-2:]],
             "heard": g.heard(side)}
        if side == "B" and o["points"]:
            for p in o["points"]:
                p["winner"] = {"A": "opponent", "B": "you"}.get(p["winner"], p["winner"])
        elif o["points"]:
            for p in o["points"]:
                p["winner"] = {"A": "you", "B": "opponent"}.get(p["winner"], p["winner"])
        return o

    def camera_job(self, seat):
        g = self.g
        reviewing = len(g.points) > self.reviewed and not g.done
        hist = list(g.review_hist if reviewing and hasattr(g, "review_hist") else g.hist)
        if not hist:
            hist = [g._snap()]
        sel = [hist[max(0, len(hist) - 1 - b)] for b in reversed(_VIEW_BACK())]
        snaps = [{"qpos": np.asarray(s["qpos"], float).copy(), "k": int(s["k"]), "played_k": int(s["played_k"])}
                 for s in sel]
        meta = dict(view_steps=[s["k"] for s in sel], view_points=[s["point"] + 1 for s in sel],
                    view_sim_times=[round(s["k"] * DT, 4) for s in sel],
                    view_times=[round((s["k"] - s["played_k"]) * DT, 3) for s in sel],
                    wall_mono=sel[-1].get("wall_mono", time.monotonic()), image_layout=IMAGE_LAYOUT)
        return {"seat": _side(g, seat), "snaps": snaps, "solo": self.machine is not None}, meta

    def render_state(self):
        return {"qpos": self.g.d.qpos.tolist()}

    def broadcast_frame(self):
        return {"q": self.g.d.qpos.round(5).tolist()}

    def final_fields(self):
        g = self.g
        W = g.W
        out = {"score": {self.side_names[s]: g.score[s] for s in GW.SIDES}, "points": g.points, "hits": g.hits,
               "robots_built": list(W.sides),
               "first_server": g.first, "serves": g.serve_log,
               "delay_faults": {self.side_names[s]: g.delay_faults[s] for s in GW.SIDES},
               "disqualified": self.side_names.get(g.disqualified) if g.disqualified else None,
               "rejected_acts": {self.side_names[s]: g.rejected[s] for s in GW.SIDES},
               "robots": {self.side_names[s]: dict(W.robots[s].status(),
                                                    selfcol_peak_n=round(W.robots[s].selfcol_peak, 1),
                                                    saturation=W.robots[s].arb.saturation(),
                                                    walker_usage=W.robots[s].arb.walker_usage())
                          for s in W.sides},
               "physics_steps": int(W.sim_steps_total)}
        if not self.duel and self.machine is None:
            out.update(level=self.level, seed=int(self.cfg.seed), won=g.winner == "A",
                       opponent=("platform seat" if g.opp is None else "in line"))
            if g.opp is not None:                       # the program in line: its decisions and planning
                out.update(opponent_decisions=g.opp.shots, opponent_timing=g.opp.timing_report())
        if self.machine is not None:
            out["machine"] = self.machine.summary()
        return out


def _VIEW_BACK():
    import g1duel
    return g1duel.VIEW_BACK


# ================================================================================================ the joint layer
class JointLayer:
    """The Engineer track's action layer (the joint layer): the seat's joint commands go straight to its robot."""
    level = "low"
    worker = None
    delay_steps = 0

    def schema(self, match, seat):
        return LOW_SCHEMA

    def parse(self, seat, body, match, ctx):
        cmd = validate(body if isinstance(body, dict) else {})
        if cmd["type"] == "toss":
            g = match.g
            if getattr(match, "machine", None) is not None:
                raise Refused("no service in the ball machine's world (it feeds every ball)", 409)
            bad = g.toss_check(_side(g, seat), cmd["pos"], cmd["height"])
            if bad:
                raise Refused(bad[0], bad[1])
            import serve as SV
            SV.vz_for_height(cmd["height"])
        return cmd

    def snapshot(self, seat, cmd, match, ordinal):
        return None

    def prepare(self, job):
        return None

    def lower(self, seat, cmd, prepared, match):
        return cmd, {}

    def reply(self, seat, cmd, info, match):
        return info


# ================================================================================================ the cameras
class View:
    """A seat's cameras (behind and beside its robot, in its own frame): 2 cameras x 4 frames, 480 x 360 tiles, with a
    tile cache (a tile is a pure function of its snapshot)."""

    def __init__(self, side, sides=None):
        import mujoco as mj
        import g1duel
        self.mj = mj
        self.m = GW.model(sides or GW.SIDES)        # a ball machine's world (opponent none): robot A only (SOLO)
        self.r = mj.Renderer(self.m, height=360, width=480)
        self.rd = mj.MjData(self.m)
        self.cams, self.cache = [], {}
        for lookat, dist, az, el in g1duel.CAMS:
            c = mj.MjvCamera()
            c.lookat[:] = lookat if side == "A" else GW.mir(lookat)
            c.distance, c.azimuth, c.elevation = dist, (az if side == "A" else az + 180.0), el
            self.cams.append(c)

    def _marks(self, scn):
        mj = self.mj

        def add(size, pos, rgba):
            if scn.ngeom >= scn.maxgeom:
                return
            mj.mjv_initGeom(scn.geoms[scn.ngeom], mj.mjtGeom.mjGEOM_BOX, np.asarray(size, float),
                            np.asarray(pos, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
            scn.ngeom += 1
        for y in np.arange(-1.25, 1.26, 0.25):
            for x in (-0.7625, 0.7625):
                add([0.03, 0.006, 0.002], [x, y, 0.002], [1, 0.9, 0.1, 1])
        for x in np.arange(-0.75, 0.76, 0.25):
            for y in (-1.37, 1.37):
                add([0.006, 0.03, 0.002], [x, y, 0.002], [1, 0.9, 0.1, 1])

    def tile(self, ci, qpos, text):
        from PIL import Image, ImageDraw
        key = (ci, text, np.asarray(qpos, float).tobytes())
        if key not in self.cache:
            mj = self.mj
            self.rd.qpos[:] = qpos
            mj.mj_forward(self.m, self.rd)
            self.r.update_scene(self.rd, camera=self.cams[ci])
            self._marks(self.r.scene)
            im = Image.fromarray(self.r.render())
            ImageDraw.Draw(im).text((6, 4), text, fill=(255, 255, 255))
            if len(self.cache) > 96:
                self.cache.clear()
            self.cache[key] = np.asarray(im)
        return self.cache[key]

    def draw(self, snaps):
        from core.observe import png
        rows = []
        for ci in range(len(self.cams)):
            row = []
            for sn in snaps:
                q = np.asarray(sn["qpos"], float).copy()
                row.append(self.tile(ci, q, f"k={sn['k']} t={(sn['k'] - sn['played_k']) * DT:.2f}s"))
            rows.append(np.concatenate(row, axis=1))
        return png(np.concatenate(rows, axis=0))


_LOCAL: dict = {}
SOLO = ("A",)                           # the robots of a ball machine's world (opponent none: robot B is not built)


def scene_sides(cfg) -> tuple:
    """The robots a world of cfg builds: both, or robot A alone in a practice world with opponent none (Chi 10-30:
    the other side is off the field, never a standing dummy)."""
    pr = (getattr(cfg, "params", None) or {}).get("practice") or {}
    return SOLO if pr.get("opponent") == "none" else GW.SIDES


# ================================================================================================ the sport
class TableTennisG1:
    name = "tabletennis_g1"
    protocol = "realtime"
    revision = REVISION
    source_dirs = [str(HERE)]
    workers = ("render",)

    def build(self, cfg):
        return G1TT(cfg)

    # the practice world's hooks (core/practice.py; sim/devworld.py)
    def practice_config(self, cfg, seat, opponent, seed, scene):
        import devworld
        return devworld.config(cfg, seat, opponent, seed, scene, refused=Refused)

    def practice_seats(self, cfg_p, seat):
        import devworld
        return devworld.seats(cfg_p, seat)

    def practice_scene(self, m, seat, scene):
        """/new's scene ({first: A | B} for opponent self) is applied by practice_config."""

    def practice_set(self, m, seat, body):
        import devworld
        if getattr(m, "machine", None) is None:
            raise Refused("/set loads the ball machine: only in a practice world with opponent none", 409)
        try:
            out = m.machine.load(body if isinstance(body, dict) else {})
        except devworld.Refused as e:
            raise Refused(*e.args)
        return {"ok": True, **out}

    def practice_truth(self, m, seat):
        """Package 1 (fully open practice): the practice world's ground truth (ball, both robots, score). Never in a
        match."""
        g = m.g
        p, v, w = g.W.ball()
        return {"t_sim": round(float(g.k * DT), 6), "ball": {"pos": p.tolist(), "vel": v.tolist(), "spin": w.tolist()},
                "qpos": g.d.qpos.tolist(), "qvel": g.d.qvel.tolist(), "score": dict(g.score),
                "rally": {k: g.rs.get(k) for k in ("state", "server", "expect", "last_hitter")}}

    def action_layer(self, level):
        if level not in ("low", "joint"):
            raise ValueError("tabletennis_g1 has one action layer: joint (the Engineer track)")
        return JointLayer()

    def platform_program(self, side, cfg):
        """core 0.5.6: the opponent's program (in its platform seat's process): its level, the match seed, the seat's
        camera latency and planning budget L (core/parity.py)."""
        import opponent
        c = next(iter((cfg.platform or {}).values()), {}) or {}
        lv = c.get("level")
        level = int(str(lv).lstrip("L")) if lv else int(cfg.level or 1)
        tm = parity.seat_timing(cfg, DECL)
        return opponent.Program("B", level, int(cfg.seed), int(tm.latency("camera") or 0), int(tm.lead()),
                                threaded=((getattr(cfg, "platform_seat", None) or {}).get("mode") != "inline"))

    def worker_init(self, kind, seat, cfg):
        v = View(_side(None, seat) if seat != OPPONENT else "B", sides=scene_sides(cfg))
        v.tile(0, v.rd.qpos.copy(), "warm-up")
        v.cache.clear()
        return v

    def worker_call(self, obj, kind, job):
        if obj is None:
            side, solo = job["seat"], bool(job.get("solo"))
            if (side, solo) not in _LOCAL:
                _LOCAL[(side, solo)] = View(side, sides=SOLO if solo else None)
            obj = _LOCAL[(side, solo)]
        return {"png": obj.draw(job["snaps"])}

    def scene(self, cfg):
        from renderers.base import Scene
        return Scene(xml=GW.scene_xml(scene_sides(cfg)), assets={})

    def players(self):
        import builtin_players as bp
        return {"reference": bp.OpenReference, "idle": bp.Idle, "stand": bp.Stand}

    def spec(self, cfg, seat, m):
        import g1duel
        import serve as SV
        g = m.g
        side = _side(g, seat)
        R = g.W.robots[side]
        cams = []
        for c in g1duel.CAM_INFO:
            cams.append(dict(c, fovy_deg=45.0, tile_px=[480, 360], focal_px=434.6, principal_point_px=[240, 180],
                             image_right="forward x up"))
        out = dict(
            robot=("Unitree G1 humanoid (29 joints; the robot library's g1-7: MuJoCo Menagerie's model, Unitree's armature per motor, the joint sensors' noise, Unitree's URDF "
                   "joint ranges, speeds and torques, the motors' torque-speed curves, physical self-collision) "
                   "holding a real racket (0.22 kg with its wrist connector) in its right hand; it stands behind your "
                   "end line facing +y"),
            joints=list(R.JOINTS), ready_pose=GW.READY_Q.tolist(),
            home=GW.HOME.tolist(),
            interface=dict({k: v for k, v in R.arb.spec().items() if k != "walker"},
                           walker="none: no walking service in this task (walk is refused); the legs are yours",
                           reflexes=dict(
                speed=f"a joint faster than {GW.REFLEX} x its speed limit stops the robot: its joints hold that pose "
                      f"for {GW.REFLEX_RECOVER_S} s (commands refused), then it holds it until your next command",
                table=f"the robot's links or racket pressing on the table with more than {GW.COLLISION_REFLEX_N} N: "
                      "the same", fall=f"the pelvis below {GW.FALL_Z} m above the floor or tilted more than 60 "
                      "degrees: the robot lies until the point ends"),
                each_point=("every point starts with both robots standing still in the ready pose at home; your "
                            "robot's legs are yours from that moment (held at the ready pose at the body's leg PD "
                            "until your first command: nothing else balances it) and the body holds the waist and arms "
                            "until you command them")),
            cameras=cams, image_layout=IMAGE_LAYOUT,
            frame=("your frame: x to your right, y towards the opponent, z up; table top z = 0, |x| <= 0.7625, "
                   "|y| <= 1.37, net at y = 0 (top z = 0.1525); your half y < 0; floor at z = -0.76; every position "
                   "you are given or send is in this frame (the duel's seat B too)"),
            serve=dict(toss="{'type':'toss','pos':[x,y,z],'height':H}", toss_rest_s=0.1, height_min=SV.H_MIN,
                       height_max=SV.H_MAX, court="any (singles)",
                       toss_point="behind your end line and above the table: y <= -1.39, 0.02 <= z <= 0.9, within "
                                  "0.9 m of your pelvis horizontally",
                       min_depth_m=SV.SERVE_MIN_DEPTH, max_off_centre_m=SV.SERVE_MAX_X,
                       opens_after_point_s=0.8, toss_within_s=SV.SERVE_CLOCK_S, delay_faults_to_lose=SV.DELAY_LIMIT,
                       lets_in_a_row_max=SV.LET_LIMIT - 1),
            calls={"observe": "{} -> the state + the newest camera frames (observation.image_png_b64)",
                   "act": ACT_CALL, "wait": "{'dt': game seconds, 0 < dt <= 1}"},
            match=dict(win_points=g1duel.WIN_POINTS, win_by=g1duel.WIN_BY, cap_points=g1duel.CAP_POINTS,
                       expedite_returns=g1duel.EXPEDITE_RETURNS, point_limit_s=g1duel.POINT_LIMIT_S,
                       max_points_with_lets=g1duel.MAX_POINTS_WITH_LETS,
                       first_server="you" if g.first == side else "opponent",
                       serves="the first server serves 2 points, the other 2, ...; from 4:4 one each"))
        if not m.duel and m.machine is None:
            out["match"]["opponent_level"] = m.level
        if m.machine is not None:
            out["match"]["opponent"] = ("none (a practice world: the other side is off the field, robot B is not built; "
                                        "the ball machine behind the far end line feeds every ball)")
        return out


SPORT = TableTennisG1()
