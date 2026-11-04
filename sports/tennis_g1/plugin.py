"""Tennis on the Unitree G1 (tennis_g1), on the core's World plugin contract (core/sport.py, eo-world/1): the Engineer
track only (the joint layer: open robot control of the G1's 29 joints). Structure of tabletennis_g1 (PR #293).

  world + referee  sim/referee.Game: two G1s with rackets at the two ends of the court (sim/g1world.World, the venue of
                   sim/court.py: default the ITF red court with the stage 3 ball), the ITF referee, one tie-break game to 7.
                   format match: seat A against the platform's side (side "opponent" = robot B, driven through the same
                   joint interface by sim/platform_side.py: its commands are planned off the world thread and handed over
                   through Match.platform_commands); format duel: seats A and B. A point end freezes the world.
  actions          the joint layer (no skill): joints {q (rows of 29 targets, or 17 of the waist and arms), kp, kd,
                   qd, walk} and walk {v} through the robot's open-control arbiter (bodies/control/opencontrol.py),
                   toss {pos, height} (the service's toss device); every position in the seat's own frame.
  observation      the robot's own sensors (joints, motor torques, the pelvis IMU), the pelvis's pose and velocity (the
                   venue's motion capture), the racket's pose, the robot's status, score, the serve, heard contacts;
                   two cameras (behind and beside the seat's robot, 4 frames 40 ms apart, drawn by the sport).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused

HERE = Path(__file__).resolve().parent
DECL = tomllib.loads((HERE / "sport.toml").read_text())   # the declared timing (core/parity.py seat_timing's fallback)
SIM = HERE / "sim"
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

import court as CO  # noqa: E402
import g1world as GW  # noqa: E402
import nothing as NG  # noqa: E402  (tennis_g1-7, B5: nothing given for a seat's robot)

DT = GW.CONTROL_DT
SEATS = ("A", "B")
OPPONENT = "opponent"                                     # the platform side of format match (robot B)
_PP = (DECL.get("devworld") or {}).get("practice_player") or {}
PP_NAMES = ("practice_player", *[str(v) for v in (_PP.get("variants") or {})])   # the practice player and its variants
#                                            (core 0.5.17): practice opponents served by its own container
PP_TRUTH = {n for n in PP_NAMES if ({**_PP, **((_PP.get("variants") or {}).get(n) or {})}).get("truth_state")}
RETEST_LEVELS = tuple(int(x) for x in _PP.get("platform_levels") or ())   # tennis_g1-9 (GROWTH2): format match's
#                                            retest-only levels (tools/sportlib.retest_levels), never offered to a seat:
#                                            robot B is the practice player (sim/platform_side.py RETEST)
#                                            tennis_g1-9: the practice opponents that read their own seat's truth
#                                            (declared: [devworld.practice_player] truth_state; state.robot.practice_truth)
REVISION = "tennis_g1-9+core-0.5.25"                       # = sport.toml revision
N_JOINTS = 29
N_UPPER = 17
MAX_ROWS = 300
TILE = (640, 480)
FOVY = 45.0
FOCAL = round(TILE[1] / 2 / math.tan(math.radians(FOVY / 2)), 1)
# the seat's cameras (its own frame): (lookat, distance, azimuth, elevation) of mujoco's free camera
CAMS = (([0.0, -0.5, 0.4], CO.COURT_Y + 5.5, 90.0, -22.0),     # behind and above your baseline, down the court
        ([0.0, 0.0, 0.6], 2 * CO.COURT_X + 8.0, 0.0, -12.0))    # beside the court (x < 0), looking along +x at the
                                                                # net: both baselines and 1.5 m behind them in view
IMAGE_LAYOUT = ("2 rows x 4 columns. Row 1: camera behind your baseline looking down the court; row 2: camera beside "
                "the court (on your left, looking along +x). Columns: four camera frames 40 ms apart, oldest left, "
                "latest right; each tile is stamped with its control step k and its time t since the current ball "
                "was played (observation.view_steps, view_times). The ball is drawn at its true size.")
ACT_CALL = ("{'type':'joints','q':[29 targets] or [[29], ...] (rows, one per 10 ms step from the next) or 17 / rows of "
            "17 (waist and arms; the legs keep their owner), optional 'kp', 'kd' (one number or one per column of q, "
            "any non-negative values; a kp above interface.pd.kp_max, the simulator's stability bound, is clipped), "
            "'qd' (velocity targets, q's shape), 'walk':[vx,vy,wz]} | "
            "{'type':'walk','v':[vx,vy,wz]} (the walking service on the legs) | "
            "{'type':'toss','pos':[x,y,z],'height':H} (your service)")


def _vec(n, doc):
    return {"type": "vector", "len": n, "doc": doc}


def _low_schema():
    import referee as RF
    return {
        "joints": {"q": {"type": "list", "len": "29 or 17", "max_rows": MAX_ROWS,
                         "doc": "joint position targets (rad, the Unitree SDK order of spec joints): one row or rows of "
                                "29 (all joints: the legs become yours) or of 17 (waist and arms), row i for control "
                                "step now + 1 + i, the last row held"},
                   "kp": {"type": "number|vector", "default": None, "doc": "PD stiffness (N m/rad): one or per column"},
                   "kd": {"type": "number|vector", "default": None, "doc": "PD damping (N m s/rad): one or per column"},
                   "qd": {"type": "list", "default": None, "doc": "optional velocity targets (rad/s), q's shape"},
                   "walk": _vec(3, "optional: the walking service's command [vx, vy, wz] (the legs to the walker)")},
        "walk": {"v": _vec(3, "the walking service's velocity command [vx (m/s), vy (m/s), wz (rad/s)] in the robot's "
                              "frame; the legs go to the walker (FALCON) from the next step")},
        "toss": {"pos": _vec(3, f"the toss point (your frame): behind your baseline (y <= {-CO.COURT_Y - 0.04:.2f}), "
                                f"{RF.TOSS_Z[0]} <= z <= {RF.TOSS_Z[1]}, within {RF.TOSS_REACH} m of your pelvis "
                                "horizontally"),
                 "height": {"type": "number", "min": RF.TOSS_H[0], "max": RF.TOSS_H[1],
                            "doc": "how far the ball rises above pos (m; 0: released from rest)"}}}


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
    if t == "joints":
        bad = sorted(set(body) - {"type", "q", "kp", "kd", "qd", "walk", "request_id", "entity"})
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
            if body.get("walk") is not None:
                w = np.asarray(body["walk"], float)
                if w.shape != (3,) or not np.all(np.isfinite(w)):
                    raise Refused("walk: [vx, vy, wz]")
                out["walk"] = w.tolist()
        except (TypeError, ValueError) as exc:
            raise Refused(f"joints: numbers only ({exc})")
        return out
    if t == "walk":
        try:
            v = np.asarray(body.get("v"), float)
        except (TypeError, ValueError):
            v = np.zeros(0)
        if v.shape != (3,) or not np.all(np.isfinite(v)):
            raise Refused("walk: {'type':'walk','v':[vx, vy, wz]}")
        return {"type": "walk", "v": v.tolist()}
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


def _side(seat):
    return "B" if seat in ("B", OPPONENT) else "A"


def _r(a, n=5):
    return [round(float(x), n) for x in np.asarray(a, float).ravel()]


def pp_truth(g, side) -> dict:
    """The ball's true state in `side`'s frame at this step, as the practice player's seat reads it
    (state.robot.practice_truth; sport.toml [devworld.practice_player] truth_state): position, velocity (unrounded, as
    the BOSS reads them), whether it is parked (no ball in the court) and the step."""
    p, v, _w = g.W.ball()
    return {"ball_pos": [float(x) for x in GW.own(side, p)], "ball_vel": [float(x) for x in GW.own(side, v)],
            "parked": g.W.b_mode == "parked", "step": int(g.k)}


def serve_state(g, side) -> dict:
    """The racket sports' common `serve` observation (phase waiting | open | tossed | done, opens_in_s, deadline_in_s,
    tossed_at_step) with tennis's extras (half, serve_no)."""
    import referee as RF
    rs, sv = g.rs, g.rs["sv"]
    you = rs["server"] == side
    det = sv["phase"]
    ph = {"waiting": "waiting", "open": "open", "rest": "tossed", "toss": "tossed"}.get(det, "done")
    if rs["state"] == "live" or not rs["serve_phase"]:
        ph = "done"
    out = {"phase": ph, "server": "you" if you else "opponent", "half": rs["half"], "serve_no": rs["serve_no"],
           "opens_in_s": round(max(0.0, (sv["open_k"] - g.k) * DT), 3),
           "deadline_in_s": round(max(0.0, (sv["deadline_k"] - g.k) * DT), 3) if ph in ("waiting", "open") else 0.0,
           "tossed_at_step": None if sv["toss"] is None else int(sv["toss"]["k"]),
           "spot": list(RF.spot("server" if you else "receiver", rs["half"])),
           "method": "drop" if RF.DROP_SERVE else "toss"}
    if you:
        out.update(delay_faults=g.delay_faults[side], delay_limit=RF.DELAY_LIMIT, lets_in_point=rs["lets"],
                   let_limit=RF.LET_LIMIT)
        if sv["toss"] is not None:
            out["toss"] = {"pos": sv["toss"]["pos"], "height": sv["toss"]["height"],
                           "projected_at_step": int(sv["toss"]["projected_k"])}
    return out


class TennisG1(MatchBase):
    """Both formats: match (seat A against the platform's side, robot B) and duel (seats A and B)."""

    def __init__(self, cfg):
        import referee as RF
        self.cfg = cfg
        self.duel = len(cfg.seats) > 1
        if self.duel and cfg.level is not None and str(cfg.level).lstrip("L").isdigit() \
                and int(str(cfg.level).lstrip("L")) in RETEST_LEVELS:
            raise ValueError(f"opponent level {cfg.level}: a retest-only level of format match")
        fixed = (cfg.params or {}).get("server")      # practice only (practice_config, [devworld] none_server)
        # tennis_g1-7 (B5, the owner's release scope of 11-01): nothing is given for a seat's robot (sim/nothing.py): no
        # walking policy is built for it (g1world.Robot mode "none": a seat's practice sandbox holds none of FALCON's
        # files), no walk act; every placement holds it by plain joint PD at the interface's default gains. The platform
        # side's robot and the practice player's keep their walker; a practice world's robot that nobody drives
        # (opponent none) is held stiff without one (mode "held"; practice_config names both)
        wo = (cfg.params or {}).get("walk_off_seats")   # (a test of the world's own mechanics may pass [])
        self.walk_off = set(cfg.seats if wo is None else wo)
        held = set((cfg.params or {}).get("held_seats") or ())
        self.pp_truth_seats = set((cfg.params or {}).get("pp_truth_seats") or ())   # practice only (practice_config): the
        #                                    practice player's seat reads the ball's true state (declared truth_state)
        modes = {**{_side(s): "held" for s in held}, **{_side(s): "none" for s in self.walk_off}}
        self.g = RF.Game(seed=cfg.seed, first=(cfg.first or "A") if self.duel else "A",
                         fixed_server=fixed if fixed in SEATS else None, modes=modes,
                         level_to=None if self.duel else "B")   # D14 (c): in format match a level game is the level's
        self.platform = None
        self.level = None
        if not self.duel:
            lv = None
            if cfg.platform:
                c = next(iter(cfg.platform.values()), {}) or {}
                lv = c.get("level")
            self.level = int(str(lv).lstrip("L")) if lv else int(cfg.level or 1)
            import platform_side
            from core import parity          # core 0.4.7 / 0.5.0: the platform side acts at the seat's r + L and sees
            tm = parity.seat_timing(cfg, DECL)   # its cameras at the seat's camera latency
            self.platform = platform_side.PlatformSide(self, "B", self.level, cfg.seed, lead=tm.lead(),
                                                       cam_latency=tm.latency("camera"))
            if getattr(cfg, "slowdown", None):          # a real-time match: the level's processes boot before t0
                self.platform.warm_up()
        self.dt = DT
        self.reviewed = 0
        self.side_names = {"A": "A", "B": "B" if self.duel else OPPONENT}
        self._feed = None                  # tilepool.CaptureFeed, or False (no tiles at capture here)

    @property
    def k(self):
        return self.g.k

    # world + referee
    def step(self):
        g = self.g
        n = len(g.points)
        g.step()
        if self.platform is not None:
            self.platform.after_step()
        if self._feed is not False:        # each new camera snapshot to the seats' render workers (tiles at capture)
            self._capture()
        if len(g.points) > n:
            p = g.points[-1]
            return [{"kind": "point", **{k: v for k, v in p.items() if k != "robots"}}]
        return []

    def _capture(self):
        """The newest camera snapshot to the seats' render workers, which draw its tiles at once (sim/tilepool.py
        CaptureFeed: a datagram, never waiting; the game is unchanged). At x1 an observation's 8 tiles drawn only when
        it is asked for missed the frame deadline (c + 6 steps) on 58 % of the frames (2026-11-02, the official layout)."""
        if self._feed is None:
            import tilepool
            self._feed = tilepool.CaptureFeed(sorted({_side(s) for s in self.cfg.seats})) if tilepool.capture_on() \
                else False
            if self._feed is False:
                return
        if self.g.hist:
            self._feed.push(self.g.hist[-1])

    def platform_commands(self, k, wait=True):
        if self.platform is None:
            return []
        return [(OPPONENT, c) for c in self.platform.due(k, wait)]

    def apply(self, seat, cmd):
        g = self.g
        side = _side(seat)
        if cmd.get("type") == "noop":
            return {}
        if seat == OPPONENT and self.platform is not None:
            self.platform.applied(cmd)
        if cmd["type"] == "toss":
            return g.toss(side, cmd["pos"], cmd["height"])
        return g.install(side, {k: v for k, v in cmd.items() if k not in ("late_steps", "job")})

    def failsafe(self, seat, mode="hold"):
        """The safe action (eo-world/1), never zero torque: a seat's robot (nothing given) holds its last joint targets
        by plain PD at the gains in force (nothing balances it); the platform's robot stands on the walker (FALCON, a
        zero walking command; its waist and arms keep their last targets)."""
        if seat in self.walk_off:
            arb = self.g.W.robots[_side(seat)].arb
            kp, kd = arb.kp.copy(), arb.kd.copy()
            for grp, ix in arb.GROUPS.items():                  # (each group's own plan's gains: in force from its step)
                if grp in arb.plans:
                    kp[ix], kd[ix] = arb.plans[grp]["kp"], arb.plans[grp]["kd"]
            return {"type": "joints", "q": arb.q_b.tolist(), "kp": kp.tolist(), "kd": kd.tolist()}
        return {"type": "walk", "v": [0.0, 0.0, 0.0]}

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
        if self.platform is not None:
            self.platform.new_unit()

    def unit(self):
        return len(self.g.points)

    def scores(self):
        s = self.g.score
        return {"A": s["A"], self.side_names["B"]: s["B"]}

    def tiebreaks(self):
        """game (D1 / D8: the winner of the tie-break; in format match a level game is the platform's level's, D14
        option (c), the owner 2026-11-04: referee.Game level_to = "B"; None when a duel ended level: 10:10, or a level
        score at a D8 bound) -> coin_toss (the last resort: a fair coin from the match seed, referee.coin_toss). A fixture that
        allows a draw (MatchConfig.draws = "game", sport.toml [tiebreaks] draw_after; core 0.5.2) ends a level game
        as a draw instead (core/outcome.py never asks the coin then)."""
        names = self.side_names
        return [("game", lambda m: names.get(m.g.winner) if m.g.winner else None),
                ("coin_toss", lambda m: names[m.g.coin_toss()])]

    def level_end(self) -> dict | None:
        """The record of a game that ended level (None otherwise): the score, why (10:10 | points | game_time), what
        decided it (format match: level_to_opponent, D14 (c); format duel: draw where the fixture allows one, else
        coin_toss, the last resort, with its winner). Analyses count such a game as level, never as a win (final.json
        level_end; core decided_by "game" in format match, "draw" or "coin_toss" in format duel)."""
        g = self.g
        if not g.level:
            return None
        draws = bool(getattr(self.cfg, "draws", None))
        if g.level_to is not None:              # D14 (c): format match, the platform's level takes a level game
            return {"score": {self.side_names[s]: g.score[s] for s in GW.SIDES}, "why": g.level_why,
                    "result": "level_to_opponent", "coin_toss_winner": None}
        return {"score": {self.side_names[s]: g.score[s] for s in GW.SIDES}, "why": g.level_why,
                "result": "draw" if draws else "coin_toss",
                "coin_toss_winner": None if draws else self.side_names[g.coin_toss()]}

    def state_digest(self):
        return hashlib.sha256(self.g.state_sha().encode()).hexdigest()

    # observation (the seat's own frame)
    def observe(self, seat, query=None):
        g = self.g
        side = _side(seat)
        other = GW.OTHER[side]
        R = g.W.robots[side]
        st = R.state(g.d)
        rs = g.rs
        o = {"point": rs["point"] + 1, "score": {"you": g.score[side], "opponent": g.score[other]},
             "ball": "serve" if rs["serve_phase"] else "return",
             "t_since_played": round((g.k - rs["played_k"]) * DT, 3), "ball_in_play": g.in_play(),
             "ball_state": ("your serve" if rs["server"] == side and rs["serve_phase"] and rs["last_hitter"] is None
                            else "coming to you" if rs["expect"] == side and g.in_play() else
                            "going to the opponent" if g.in_play() else "dead"),
             "you_serve": rs["server"] == side, "you_receive_serve": rs["receiver"] == side,
             "serve": serve_state(g, side),
             "q": _r(st["q"]), "qd": _r(st["qd"], 4), "tau": _r(st["tau"], 3), "q_target": _r(st["target"]),
             "kp": _r(st["kp"], 3), "kd": _r(st["kd"], 3),
             "imu": {"quat": _r(st["quat"], 6), "gyro": _r(st["gyro"], 5), "gravity": _r(st["gravity"], 6)},
             "pelvis": {"pos": _r(st["pelvis"]), "vel": _r(st["pelvis_vel"], 4), "yaw": round(st["yaw"], 5)},
             "racket_pos": _r(st["racket_pos"], 4), "racket_normal": _r(st["racket_normal"], 4),
             "racket_shaft": _r(st["racket_shaft"], 4),
             "robot": R.status(),
             "walker": ({"active": False, "available": False} if seat in self.walk_off else
                        {"active": R.arb.owner["legs"] == "walk", "cmd": _r(R.arb.cmd, 4),
                         "targets": _r(R.arb.walker_q)}),
             "owners": dict(R.arb.owner),
             "command": copy.deepcopy(g.commands[side]),
             "points": [{k: v for k, v in p.items() if k in ("point", "winner", "how", "score")}
                        for p in g.points[-2:]],
             "heard": g.heard(side)}
        for p in o["points"]:
            p["winner"] = {side: "you", other: "opponent"}.get(p["winner"], "let")
            p["score"] = {"you": p["score"][side], "opponent": p["score"][other]}
        if seat in self.pp_truth_seats:          # tennis_g1-9: the practice player's own seat only (never yours), in a
            o["robot"]["practice_truth"] = pp_truth(g, side)   # practice world against it (declared truth_state)
        return o

    def camera_job(self, seat):
        import referee as RF
        g = self.g
        reviewing = len(g.points) > self.reviewed and not g.done
        hist = list(g.review_hist if reviewing and g.review_hist else g.hist)
        if not hist:
            hist = [g._snap()]
        sel = [hist[max(0, len(hist) - 1 - b)] for b in reversed(RF.VIEW_BACK)]
        snaps = [{"qpos": np.asarray(s["qpos"], float).copy(), "ball": tuple(float(x) for x in s["ball"]),
                  "k": int(s["k"]), "played_k": int(s["played_k"])} for s in sel]
        meta = dict(view_steps=[s["k"] for s in sel], view_points=[s["point"] + 1 for s in sel],
                    view_sim_times=[round(s["k"] * DT, 4) for s in sel],
                    view_times=[round((s["k"] - s["played_k"]) * DT, 3) for s in sel],
                    wall_mono=sel[-1].get("wall_mono", time.monotonic()), image_layout=IMAGE_LAYOUT)
        return {"seat": _side(seat), "snaps": snaps}, meta

    def render_state(self):
        return {"qpos": self.g.d.qpos.tolist(), "mocap_pos": self.g.d.mocap_pos.tolist()}

    def broadcast_frame(self):
        return {"q": self.g.d.qpos.round(5).tolist(), "ball": [round(float(x), 4) for x in self.g.W.b_p]}

    def final_fields(self):
        g = self.g
        W = g.W
        out = {"score": {self.side_names[s]: g.score[s] for s in GW.SIDES}, "points": g.points, "hits": g.hits,
               "first_server": self.side_names[g.first], "serves": g.serve_log, "decided_by": g.decided_by,
               "level_end": self.level_end(),
               "venue": CO.describe(), "game_time_s": round(g.k * DT, 3),
               "delay_faults": {self.side_names[s]: g.delay_faults[s] for s in GW.SIDES},
               "disqualified": self.side_names.get(g.disqualified) if g.disqualified else None,
               "rejected_acts": {self.side_names[s]: g.rejected[s] for s in GW.SIDES},
               "max_racket_speed_at_hit": {self.side_names[s]: round(g.max_racket[s], 3) for s in GW.SIDES},
               "robots": {self.side_names[s]: dict(W.robots[s].status(),
                                                    selfcol_peak_n=round(W.robots[s].selfcol_peak, 1),
                                                    saturation=W.robots[s].arb.saturation(),
                                                    gain_clipping=W.robots[s].arb.gain_clipping(),
                                                    walker_usage=W.robots[s].arb.walker_usage())
                          for s in GW.SIDES},
               "physics_steps": int(W.sim_steps_total)}
        if not self.duel:
            out.update(level=self.level, seed=int(self.cfg.seed), won=g.winner == "A",   # won: the game, never a coin
                       opponent=self.platform.report() if self.platform else {})
        return out


# ================================================================================================ the joint layer
class JointLayer:
    """The Engineer track's action layer (the joint layer): the seat's joint commands go straight to its robot."""
    level = "low"
    worker = None
    delay_steps = 0

    def schema(self, match, seat):
        s = _low_schema()
        if seat in getattr(match, "walk_off", ()):     # tennis_g1-7 (B5): no walk for a seat's robot
            s = copy.deepcopy(s)
            s.pop("walk", None)
            s["joints"].pop("walk", None)
        return s

    def parse(self, seat, body, match, ctx):
        if seat in getattr(match, "walk_off", ()):
            if isinstance(body, dict) and (body.get("type") == "walk" or body.get("walk") is not None):
                raise Refused(NG.WHY, 400)
            try:
                cmd = validate(body if isinstance(body, dict) else {})
            except Refused as e:
                if ACT_CALL in str(e):
                    raise Refused(str(e).replace(ACT_CALL, NG.ACT_CALL), e.code) from None
                raise
        else:
            cmd = validate(body if isinstance(body, dict) else {})
        if cmd["type"] == "toss":
            import referee as RF
            g = match.g
            side = _side(seat)
            rs = g.rs
            if g.done or rs["server"] != side or rs["sv"]["phase"] not in ("waiting", "open"):
                raise Refused("no toss now: it is not your service, or the ball is already tossed", 409)
            why = RF.toss_problem(cmd["pos"], cmd["height"], g.pelvis_own(side)[:2])
            if why:
                raise Refused(why, 400)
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
def cam_pose(lookat, dist, az, el):
    a, e = math.radians(az), math.radians(el)
    fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    up = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
    return np.asarray(lookat, float) - dist * fwd, fwd, up


def cam_info():
    out = []
    for name, c in zip(("behind", "side"), CAMS):
        pos, fwd, up = cam_pose(*c)
        out.append({"name": name, "position": _r(pos, 4), "forward": _r(fwd, 4), "up": _r(up, 4),
                    "fovy_deg": FOVY, "tile_px": list(TILE), "focal_px": FOCAL,
                    "principal_point_px": [TILE[0] // 2, TILE[1] // 2], "image_right": "forward x up"})
    return out


def _tile_job(ci, sn):
    """(cache key, View.tile arguments) of camera ci's tile of snapshot sn (a camera_job snap)."""
    text = f"k={sn['k']} t={(sn['k'] - sn['played_k']) * DT:.2f}s"
    qpos = np.asarray(sn["qpos"], float)
    ball = tuple(sn["ball"])
    return (ci, text, qpos.tobytes(), ball), (ci, qpos, ball, text)


class View:
    """A seat's cameras (its own frame): 2 cameras x 4 frames of TILE, with a tile cache (a tile is a pure function of
    its snapshot)."""

    def __init__(self, side):
        import mujoco as mj
        import tilepool
        tilepool.renderer_env()            # llvmpipe's threads (the pixels are the same at any count)
        self.mj = mj
        self.pool = None                   # a tilepool.TilePool drawing missing tiles in parallel (render worker)
        self.capture = None                # a tilepool.CaptureCache: the tiles drawn at capture (render worker)
        self.m = GW.model(GW.SIDES)
        self.r = mj.Renderer(self.m, height=TILE[1], width=TILE[0])
        self.rd = mj.MjData(self.m)
        self.ball = int(self.m.body_mocapid[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, "ball")])
        self.cams, self.cache = [], {}
        for lookat, dist, az, el in CAMS:
            c = mj.MjvCamera()
            c.lookat[:] = lookat if side == "A" else GW.mir(lookat)
            c.distance, c.azimuth, c.elevation = dist, (az if side == "A" else az + 180.0), el
            self.cams.append(c)

    def tile(self, ci, qpos, ball, text):
        from PIL import Image, ImageDraw
        key = (ci, text, np.asarray(qpos, float).tobytes(), tuple(ball))
        if key not in self.cache:
            mj = self.mj
            self.rd.qpos[:] = qpos
            self.rd.mocap_pos[self.ball] = ball
            mj.mj_kinematics(self.m, self.rd)
            self.r.update_scene(self.rd, camera=self.cams[ci])
            im = Image.fromarray(self.r.render())
            ImageDraw.Draw(im).text((6, 4), text, fill=(255, 255, 255))
            if len(self.cache) > 96:
                self.cache.clear()
            self.cache[key] = np.asarray(im)
        return self.cache[key]

    def draw(self, snaps):
        from core.observe import png
        want = [[_tile_job(ci, sn) for sn in snaps] for ci in range(len(self.cams))]
        got, waits = {}, {}
        if self.capture is not None:       # the tiles drawn when the world took the snapshot
            for row in want:
                for key, _job in row:
                    if key not in got and key not in waits:
                        im, r = self.capture.lookup(key)
                        if im is not None:
                            got[key] = im
                        elif r is not None:
                            waits[key] = r
        drawn = {}
        if self.pool is not None:          # the missing tiles drawn in parallel (the same pixels)
            jobs = {}
            for row in want:
                for key, job in row:
                    if key not in got and key not in waits and key not in self.cache:
                        jobs.setdefault(key, job)
            if len(jobs) > 1:
                drawn = dict(zip(jobs, self.pool.submit(list(jobs.values()))))
        for key, r in waits.items():       # being drawn since its capture
            try:
                got[key] = r.get(timeout=10)
            except Exception:  # noqa: BLE001  (drawn here below)
                pass
        if drawn:
            if len(self.cache) + len(drawn) > 96:
                self.cache.clear()
            for key, r in drawn.items():
                self.cache[key] = r.get()
        rows = []
        for row in want:
            rows.append(np.concatenate([got[key] if key in got else self.tile(*job) for key, job in row], axis=1))
        return png(np.concatenate(rows, axis=0))


_LOCAL: dict = {}


# ================================================================================================ the sport
class TennisG1Sport:
    name = "tennis_g1"
    protocol = "realtime"
    revision = REVISION
    source_dirs = [str(HERE)]
    workers = ("render",)

    def build(self, cfg):
        return TennisG1(cfg)

    def action_layer(self, level):
        if level not in ("low", "joint"):
            raise ValueError("tennis_g1 has one action layer: joint (the Engineer track)")
        return JointLayer()

    def worker_init(self, kind, seat, cfg):
        v = View(_side(seat))
        v.tile(0, v.rd.qpos.copy(), (0.0, 0.0, -5.0), "warm-up")
        v.cache.clear()
        import tilepool                    # the seat's renderer processes; its tiles drawn at capture (live only)
        n = int(tilepool.KNOBS.get("view_render_procs") or 1)
        cap = kind == "render" and tilepool.capture_on()
        if kind == "render" and (n > 1 or cap):
            v.pool = tilepool.TilePool(_side(seat), n)
            v.pool.map([(0, v.rd.qpos.copy(), (0.0, 0.0, -5.0), f"warm-up {i}") for i in range(n)])
        if cap:                            # the world's snapshots drawn as they come
            try:
                v.capture = tilepool.CaptureCache(_side(seat), v.pool, len(v.cams), _tile_job)
            except OSError as exc:         # (another worker of this world has the address: draw at observe)
                print(f"tennis_g1 capture_tiles off: {exc!r}", file=sys.stderr)
        return v

    def worker_call(self, obj, kind, job):
        if obj is None:
            side = job["seat"]
            if side not in _LOCAL:
                _LOCAL[side] = View(side)
            obj = _LOCAL[side]
        return {"png": obj.draw(job["snaps"])}

    def scene(self, cfg):
        from renderers.base import Scene
        return Scene(xml=GW.scene_xml(GW.SIDES), assets={})

    def players(self):
        import builtin_players as bp
        return {"reference": bp.TrainedReference, "baseline": bp.OpenReference, "idle": bp.Idle, "stand": bp.Stand}

    # the practice world's hooks (core/practice.py; sport.toml [devworld])
    def practice_config(self, cfg, seat, opponent, seed, scene, first=None):
        """Public practice opponents only (decided 10-21): none (the other robot stands at its spots: nobody drives
        it; with [devworld] none_server = "seat", the default, the seat serves every point, so the game never ends
        on the absent robot's undue delays), practice_player (the practice partner, sport.toml [devworld.practice_player], in its own container, drives it) and, in format
        duel, self (both robots yours). Always the duel's world (robot A and robot B, no platform side): format match's
        platform opponent is official at every level and never built here. first: you | opponent | A | B (who serves
        the first point; default: the task's)."""
        import dataclasses

        if opponent not in ("none", *PP_NAMES, "self"):
            raise Refused(f"unknown practice opponent {opponent!r}: none, {', '.join(PP_NAMES)} or (format duel) self; "
                          "the official opponent is never a practice opponent")
        if opponent == "self" and len(cfg.seats) < 2:
            raise Refused("opponent self: format duel only (both robots yours); here: none or practice_player")
        me = seat if seat in SEATS else "A"
        if first in ("you", "opponent"):
            first = me if first == "you" else ("B" if me == "A" else "A")
        if first is not None and first not in SEATS:
            raise Refused("first must be you, opponent, A or B")
        params = dict(cfg.params or {})
        params["walk_off_seats"] = list(SEATS) if opponent == "self" else [me]   # B5: the practising seats' robots
        params["held_seats"] = [s for s in SEATS if s != me] if opponent == "none" else []   # nobody drives it
        if opponent == "none" and (DECL.get("devworld") or {}).get("none_server", "seat") == "seat":
            params["server"] = me                    # nobody drives the other robot: the seat serves every point
        if opponent in PP_TRUTH:                     # tennis_g1-9: the practice player's seat reads the true ball
            params["pp_truth_seats"] = [s for s in SEATS if s != me]
        return dataclasses.replace(cfg, format="duel", seats=SEATS, sides=None, level=None, platform=None,
                                   first=first or cfg.first or "A", params=params)

    def practice_truth(self, m, seat):
        """Package 1: the practice world's ground truth in the seat's frame: the ball (position, velocity, spin, mode)
        and both robots' pelvis positions."""
        side = _side(seat)
        p, v, w = m.g.W.ball()
        return {"ball": {"p": _r(GW.own(side, p), 4), "v": _r(GW.own(side, v), 4), "w": _r(GW.own(side, w), 3),
                         "mode": m.g.W.b_mode},
                "robots": {("you" if s == side else "opponent"): _r(m.g.pelvis_own(side) if s == side else
                                                                     GW.own(side, m.g.d.qpos[m.g.W.robots[s].root_q:
                                                                                             m.g.W.robots[s].root_q + 3]), 4)
                           for s in SEATS}}

    def spec(self, cfg, seat, m):
        import ball as BL
        import referee as RF
        g = m.g
        side = _side(seat)
        R = g.W.robots[side]
        out = dict(
            robot=("Unitree G1 humanoid (1.32 m; 29 joints; the robot library's g1-7: MuJoCo Menagerie's model, "
                   "Unitree's armature per motor, Unitree's URDF joint ranges, speeds and torques, the motors' torque-speed curves, physical "
                   f"self-collision) holding a tennis racket ({GW.RACKET['name']}) rigidly on its right wrist; it "
                   "stands behind your baseline facing +y"),
            joints=list(R.JOINTS), ready_pose=GW.READY_Q.tolist(),
            racket=dict(hand=GW.HAND, strings_centre_from_wrist_m=GW.RACKET["centre"],
                        strung_half_axes_m=[BL.STRUNG_A, BL.STRUNG_B], frame_half_axes_m=[BL.FRAME_A, BL.FRAME_B],
                        mass_kg=GW.RACKET["mass"], e_strings=BL.E_STRINGS, mu=BL.MU_RACKET,
                        offcentre_loss=BL.OFFCENTRE_LOSS,
                        face_normal="racket_normal (local +x of the racket: the face's normal)",
                        law=("a two-body impact along the strings' normal: the robot's effective mass at the contact "
                             f"point, the strings' restitution {BL.E_STRINGS} (falling by up to "
                             f"{int(BL.OFFCENTRE_LOSS * 100)} % towards the frame), friction {BL.MU_RACKET}; the "
                             "reaction impulse acts on your racket and arm")),
            interface=dict(R.arb.spec(), reflexes=dict(
                speed=f"a joint faster than {GW.REFLEX} x its speed limit stops the robot: its joints hold that pose "
                      f"for {GW.REFLEX_RECOVER_S} s (commands refused), then it holds it until your next command",
                net=f"the robot pressing on the net or a post with more than {GW.COLLISION_REFLEX_N} N: the same",
                fall=f"the pelvis below {GW.FALL_Z} m above the court or tilted more than 60 degrees: the robot lies "
                     "until the point ends"),
                each_point=("every point starts with both robots standing still in the ready pose at their spots "
                            "(serve.spot), the walker holding them standing and the body holding the waist and arms "
                            "until you command them")),
            cameras=cam_info(), image_layout=IMAGE_LAYOUT,
            court=CO.describe(),
            frame=(f"your frame: x to your right, y towards the opponent, z up; the court surface z = 0; the singles "
                   f"court |x| <= {CO.COURT_X:.4f}, |y| <= {CO.COURT_Y:.4f} (lines are in); the net at y = 0, its "
                   f"cord {CO.NET_H} m high at the centre and {CO.NET_POST_H} m at the posts (x = +-{CO.NET_POST:.3f}); "
                   f"the service lines at |y| = {CO.SERVICE_Y:.3f}; your half y < 0; every position you are given or "
                   "send is in this frame"),
            ball=dict(radius_m=BL.BALL_R, mass_kg=BL.BALL_M, drag_cd=BL.C_D, court_restitution=BL.E_COURT,
                      court_friction=BL.MU_COURT, tangent_retention=BL.RETENTION, kind=CO.V["ball"]),
            serve=dict(toss="{'type':'toss','pos':[x,y,z],'height':H}", toss_rest_s=RF.TOSS_REST_STEPS * DT,
                       height_range=[0.0, 0.0] if RF.DROP_SERVE else list(RF.TOSS_H),   # D13: released from rest
                       toss_z=list(RF.TOSS_Z), toss_reach_m=RF.TOSS_REACH,
                       opens_after_placement_s=RF.READY_STEPS * DT, toss_within_s=RF.SERVE_CLOCK_S,
                       next_serve_after_s=RF.SECOND_GAP_STEPS * DT, delay_faults_to_lose=RF.DELAY_LIMIT,
                       lets_in_point_max=RF.LET_LIMIT - 1, pelvis_still_m=RF.SERVE_STILL_M,
                       at_rest_m_s=RF.AT_REST_M_S, swing_m_s=RF.SWING_M_S,
                       method="drop (D13: height 0, one bounce behind the baseline, then strike)" if RF.DROP_SERVE
                       else "toss (struck before it hits the ground)",
                       spots={"server": list(RF.SERVE_SPOT), "receiver": list(RF.RECEIVE_SPOT)}),
            calls={"observe": "{} -> the state + the newest camera frames (observation.image_png_b64)",
                   "act": ACT_CALL, "wait": "{'dt': game seconds, 0 < dt <= 1}"},
            match=dict(win_points=RF.WIN_POINTS, win_by=RF.WIN_BY, level_at=[RF.LEVEL_AT, RF.LEVEL_AT],
                       level=("the game ends level at 10:10 (each player has served 10 points) and at a level score "
                              "when a bound ends it (max_points_played, max_game_time_s; ahead, the player ahead "
                              "wins): a draw where this fixture allows one (result.draws), otherwise the last "
                              "resort, a fair coin toss fixed for this match before it starts"),
                       max_points_played=RF.MAX_UNITS, max_game_time_s=RF.MAX_SIM_S, point_cap_s=RF.UNIT_CAP_S,
                       first_server="you" if g.first == side else "opponent",
                       serves="the tie-break order: the first server serves point 1, then two each, from alternate "
                              "halves (the first from the right)"))
        if not m.duel:
            out["match"]["opponent_level"] = m.level
        if seat in m.walk_off:                          # tennis_g1-7 (B5): nothing given for your robot
            out["calls"] = dict(out["calls"], act=NG.ACT_CALL)
            other = [s for s in SEATS if s != side]
            them = ("the opponent's robot is held the same way until its program commands it"
                    if other and other[0] in m.walk_off else
                    "the opponent's robot is held by its walker until its program commands it")
            kp, kd = NG.hold_gains(R.arb)
            out["interface"] = dict(out["interface"], walker=NG.WALKER,
                                    each_point=("every point starts with both robots standing still in the ready pose "
                                                "at their spots (serve.spot); " + NG.HOLD + "; " + them),
                                    placement_hold={"law": "plain joint PD at the ready pose, no gravity compensation, "
                                                           "no feed-forward", "kp": kp.tolist(), "kd": kd.tolist()})
        return out


SPORT = TennisG1Sport()
