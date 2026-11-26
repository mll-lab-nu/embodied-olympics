"""Table tennis on the Unitree G1 (tabletennis_g1), on the core's World plugin contract (core/sport.py, eo-world/1):
the Engineer track only (the joint layer: open robot control of the G1's 29 joints).

  world + referee  sim/g1duel.Game: two G1s at the two ends of the table (sim/g1world.World), the ITTF referee and
                   service judge (sim/serve.py), one game to 11. format match: seat A against the platform's opponent
                   (side "opponent" = robot B: a G1 like the seat's on the same joint interface, levels 1-3);
                   format duel: seats A and B. step = Game.step(); a point end freezes the
                   world for the reviews.
  actions          the joint layer (no skill): joints {q (rows of 29 targets, or 17 of the waist and arms), kp, kd,
                   qd} through the robot's open-control arbiter (bodies/control/opencontrol.py:
                   targets saturated at the ranges and speed limits, the gains clipped at the simulator's stability
                   bound, the PD on the joint sensors' reading, the motors' torque-speed curves; no walking service: the legs are the program's from every point's start), toss {pos, height} (the
                   service); every position in the seat's own frame.
  observation      the robot's own sensors (joints, motor torques, the pelvis IMU), the pelvis's pose and velocity from
                   the venue's motion capture, the racket's pose, the robot's status (reflex, fall), score,
                   the serve, heard contacts; the cameras behind and beside the seat's robot (g1tt-10: a frame every
                   control step, L = 2 steps old, drawn by the sport itself in the background: core/stream.py).
  practice         sim/devworld.py: the ball machine (opponent none), the practice player (opponent practice_player: the duel's
                   world with a non-official program of the platform's on the other robot in its own container,
                   core/practice_player.py) and, in format duel, both robots yours (self); never the official opponent.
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

try:                                  # the native PD step (bodies/control/native_pd.py; opt-in)
    from bodies.control import native_pd  # noqa: F401,E402
except ImportError:
    pass

DECL = tomllib.loads((HERE / "sport.toml").read_text())
DT = GW.CONTROL_DT
SEATS = ("A", "B")
OPPONENT = "opponent"                                     # the platform side of format match (robot B)
REVISION = "g1tt-13+core-0.5"                             # = sport.toml revision
N_JOINTS = 29
N_UPPER = 17
MAX_ROWS = 300
IMAGE_LAYOUT = ("1 row x 2 tiles: one camera frame (the frame of control step k - L, observation.view_steps), its "
                "two cameras side by side: left the camera behind your robot looking down the table, right the camera "
                "at the side. The tiles are stamped with the frame's control step k and its time t since the current "
                "ball was played (view_times). The cameras take a frame every control step: observe every step to see "
                "every frame. Yellow marks every 0.25 m along the table edges. The side camera looks along +x: your "
                "robot is on the right.")
REQUEST_LAYOUT = ("2 rows x 4 columns. Row 1: camera behind your robot looking down the table; row 2: camera at the "
                  "side. Columns: four camera frames 40 ms apart, oldest left, latest right; each tile is stamped with "
                  "its control step k and its time t since the current ball was played (observation.view_steps, "
                  "view_times). Yellow marks every 0.25 m along the table edges. The side camera looks along +x: your "
                  "robot is on the right.")      # the request camera (core/local.py in-process play, the tools)
STREAM = (DECL.get("observation") or {}).get("camera_model") == "stream"
PP_EVERY = int(((DECL.get("devworld") or {}).get("practice_player") or {}).get("every") or 1)   # its decisions: every n steps
PP_TRUTH = bool(((DECL.get("devworld") or {}).get("practice_player") or {}).get("truth_state"))
RETEST_LEVELS = tuple(int(x) for x in ((DECL.get("devworld") or {}).get("practice_player") or {}).get("platform_levels")
                      or ())            # format match's retest-only levels (tools/sportlib.retest_levels): never offered
#                                         to a seat; the opponent is then the platform's practice player (opponent.PARTNERS)
PP_TRUTH_BACK = (2, 4, 6, 8)            # g1tt-12: the practice player's truth frames, control steps back (the cameras'
                                        # latency L = 2, then a frame every 20 ms: what its cameras would show)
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
    """The robot a seat plays. SEATVAR (11-11): in format match with the seat on robot B (run parameter seat_side,
    Game.opp_side == "A") seat A plays robot B and the opponent robot A."""
    if g is not None and getattr(g, "opp_side", "B") == "A":
        return "A" if seat == OPPONENT else "B"
    return "B" if seat in ("B", OPPONENT) else "A"


def seat_side(cfg) -> str:
    """Format match (SEATVAR 11-11): the robot the seat plays, run parameter `seat_side` (RO_PARAMS {"seat_side":
    "A" | "B"}): A (the default, as before) or B (the duel's seat B: the other end of the table); the platform's
    opponent plays the other robot. Each robot sees and acts in its own frame, so the rules, the frames and the
    opponent are the same at either end. Only a format-match world against the platform's opponent reads it: a
    practice world (params practice, also the ball machine's) and a duel keep their robots."""
    params = getattr(cfg, "params", None) or {}
    if len(cfg.seats) > 1 or params.get("practice"):
        return "A"
    v = str(params.get("seat_side") or "A").strip().upper()
    if v not in SEATS:
        raise ValueError(f"seat_side must be A or B, not {v!r}")
    return v


def match_first(cfg, me: str) -> str:
    """Format match (SEATVAR 11-11): the robot that serves the first 2 points, run parameter `first` (RO_PARAMS
    {"first": "A" | "B"}: robot A or robot B, the duel's meaning of [formats.duel] first); none: the seat's own robot
    (as before: format match's seat serves first, D11)."""
    v = (getattr(cfg, "params", None) or {}).get("first")
    if v in (None, ""):
        return me
    v = str(v).strip().upper()
    if v not in SEATS:
        raise ValueError(f"first must be A or B, not {v!r}")
    return v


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
        self.partner = False                            # the opponent is the practice player (a retest-only level)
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
            me = seat_side(cfg)                         # SEATVAR (11-11): the seat's robot (default A, as before)
            self.seatvar = me != "A" or (cfg.params or {}).get("first") not in (None, "")
            self.g = g1duel.Game(seed=cfg.seed, first=match_first(cfg, me), opponent_level=level,
                                 opponent_timing=parity.seat_timing(cfg, DECL),
                                 opponent_inline=not getattr(cfg, "platform_seat", None),
                                 opponent_side=GW.OTHER[me])
            if level in RETEST_LEVELS:                  # the practice player on robot B: its seat's view (partner_view)
                import opponent
                self.partner = True
                self.g.opp_viewer = self.partner_view
                if not getattr(cfg, "platform_seat", None):
                    self.g.opp = opponent.PartnerProgram(level, int(cfg.seed), self.partner_spec(), validate,
                                                         PP_EVERY)
        self.dt = DT
        self.reviewed = 0
        self.side_names = {"A": "A", "B": "B" if self.duel else OPPONENT}
        if getattr(self.g, "opp_side", "B") == "A":     # SEATVAR: robot -> side name (seat A on robot B)
            self.side_names = {"A": OPPONENT, "B": "A"}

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
        the state latency, the ball at the camera latency, the referee's state, the contacts heard; the declared
        exceptions of sport.toml [spec] opponent)."""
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
            # g1tt-11 (A4.3, STANDARDS 11-02): a let (a service let, D7's simultaneous faults) scores nothing and
            # opens no review window: a server could otherwise buy up to 2 reviews a point with deliberate net
            # services (D12). The next point's serve follows on the world's clock; a scored point after lets
            # reviews them all.
            if all(p.get("let") for p in g.points[self.reviewed:]):
                return Phase(PLAYING)
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats), reason=g.points[-1]["how"])
        return Phase(PLAYING)

    def resume(self):
        self.reviewed = len(self.g.points)
        self.g.review_done()

    def unit(self):
        return len(self.g.points)

    def scores(self):
        s = self.g.score
        if self.side_names["A"] != "A":                 # SEATVAR: seat A on robot B (the seat's score first)
            return {"A": s["B"], OPPONENT: s["A"]}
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
        pr = (self.cfg.params or {}).get("practice") or {}
        if PP_TRUTH and (self.practice == "practice_player" and seat == pr.get("practice_player")
                         or seat == OPPONENT and self.partner) \
                and o["ball_state"] == "coming to you" and o["ball_in_play"]:
            # g1tt-12 (declared: sport.toml [devworld.practice_player] truth_state): the practice player's own seat,
            # never the practising seat, reads the ball's true position at its frames' steps (practice worlds only;
            # in state.robot, a whitelisted field, as badminton_g1's)
            o["robot"] = dict(o["robot"], practice_truth={"ball": [
                [int(k), _r(GW.own(side, g.ball_hist[k][1]), 5)] for k in sorted(g.k - b for b in PP_TRUTH_BACK)
                if k in g.ball_hist and g.ball_hist[k][0]]})
        if side == "B" and o["points"]:
            for p in o["points"]:
                p["winner"] = {"A": "opponent", "B": "you"}.get(p["winner"], p["winner"])
        elif o["points"]:
            for p in o["points"]:
                p["winner"] = {"A": "you", "B": "opponent"}.get(p["winner"], p["winner"])
        return o

    def partner_view(self) -> dict:
        """A retest level's opponent view, as the practice player's practice world gives it (realtime_images = false):
        the whitelisted state of robot B with the ball's true frames (state.robot.practice_truth), no images
        (opponent.PartnerProgram)."""
        from core import spec as spec_mod
        from core.observe import filter_fields
        if "whitelist" not in _LOCAL:
            _LOCAL["whitelist"] = spec_mod.whitelist(DECL)
        st, _ = filter_fields(self.observe(OPPONENT), _LOCAL["whitelist"])
        core = {"seat": "B", "phase": "running", "done": False, "world": "running", "step": int(self.g.k),
                "t_sim": self.g.k * DT}
        return json.loads(json.dumps({"state": {**core, **st}, "observation": {}}, default=float))

    def partner_spec(self) -> dict:
        """The practice player's /spec at a retest level (the joint layer, robot B; opponent.PartnerProgram)."""
        return json.loads(json.dumps({"seat": "B", "side": 1, "protocol": "realtime", "revision": REVISION,
                                      "action_level": "low", "play": self.cfg.play, "format": self.cfg.format,
                                      **SPORT.spec(self.cfg, OPPONENT, self)}, default=float))

    def camera_job(self, seat):
        g = self.g
        if getattr(self, "camera_model", None) == "stream":     # core 0.5.5: the current step's frame only (its two
            sn = {"qpos": g.d.qpos.copy(), "k": int(g.k), "played_k": int(g.rs["played_k"])}   # cameras in a row)
            meta = dict(view_steps=[sn["k"]], view_points=[int(g.rs["point"]) + 1],
                        view_sim_times=[round(sn["k"] * DT, 4)],
                        view_times=[round((sn["k"] - sn["played_k"]) * DT, 3)], wall_mono=time.monotonic(),
                        image_layout=IMAGE_LAYOUT)
            return {"seat": _side(g, seat), "snaps": [sn], "layout": "row", "solo": self.machine is not None}, meta
        reviewing = self.phase().state == UNIT_OVER     # g1tt-11: a let opens no review (phase)
        hist = list(g.review_hist if reviewing and hasattr(g, "review_hist") else g.hist)
        if not hist:
            hist = [g._snap()]
        sel = [hist[max(0, len(hist) - 1 - b)] for b in reversed(_VIEW_BACK())]
        snaps = [{"qpos": np.asarray(s["qpos"], float).copy(), "k": int(s["k"]), "played_k": int(s["played_k"])}
                 for s in sel]
        meta = dict(view_steps=[s["k"] for s in sel], view_points=[s["point"] + 1 for s in sel],
                    view_sim_times=[round(s["k"] * DT, 4) for s in sel],
                    view_times=[round((s["k"] - s["played_k"]) * DT, 3) for s in sel],
                    wall_mono=sel[-1].get("wall_mono", time.monotonic()), image_layout=REQUEST_LAYOUT)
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
            out.update(level=self.level, seed=int(self.cfg.seed), won=g.winner == _side(g, "A"),
                       opponent=("platform seat" if g.opp is None else "in line"))
            if getattr(self, "seatvar", False):         # SEATVAR: only with the run parameters (rc4 fields unchanged)
                out.update(seat_robot=_side(g, "A"), opponent_robot=g.opp_side)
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
def camera_lod() -> dict:
    """sport.toml [observation.camera_lod] (core 0.5.4's camera-only simplification, honoured by this sport's own
    View): meshes (a directory of this sport's: mesh files replacing the G1 meshes of the same file name), plane_grid
    ({plane geom: render grid spacing in m}), msaa (offscreen multisampling; 0 = off)."""
    from core.observe import camera_lod as lod_of
    return lod_of(DECL)


_VIEW_MODELS: dict = {}
STAMP_H, STAMP_W = 24, 240                    # a tile's time stamp corner ("k=123456 t=12.34s": 16 x 100 px)


def mark_boxes() -> list:
    """The yellow marks every 0.25 m along the table edges ((half sizes, centre) of each box, table frame)."""
    out = [([0.03, 0.006, 0.002], [x, y, 0.002]) for y in np.arange(-1.25, 1.26, 0.25) for x in (-0.7625, 0.7625)]
    return out + [([0.006, 0.03, 0.002], [x, y, 0.002]) for x in np.arange(-0.75, 0.76, 0.25) for y in (-1.37, 1.37)]


def _marks_mesh(spec):
    """The marks as ONE static mesh geom of the view model (a draw call costs llvmpipe ~0.1 ms: 36 boxes ~3 ms a
    tile); visual only (no contact, no mass), the same boxes and colour as the scene's mjv boxes they replace."""
    import mujoco as mj
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    vert, face = [], []
    for size, pos in mark_boxes():
        v = corners * np.asarray(size) + np.asarray(pos)
        for q in quads:                                   # 4 vertices per side: flat normals
            b = len(vert)
            vert.extend(v[list(q)])
            face.extend([(b, b + 1, b + 2), (b, b + 2, b + 3)])
    me = spec.add_mesh(name="view_marks")
    me.uservert = np.asarray(vert, float).ravel()
    me.userface = np.asarray(face, int).ravel()
    me.inertia = mj.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(name="view_marks", type=mj.mjtGeom.mjGEOM_MESH, meshname="view_marks",
                            rgba=[1, 0.9, 0.1, 1], contype=0, conaffinity=0, group=1, density=0)


def view_model(sides, lod: dict):
    """The model the players' cameras draw: the world's (GW.model: the same bodies, joints and qpos layout) with the
    table's marks as one mesh and the camera-only simplification `lod` (drawing only: the kinematics are the
    world's)."""
    import mujoco as mj
    lod = dict(lod or {})
    key = (tuple(sides), repr(sorted(lod.items())))
    if key not in _VIEW_MODELS:
        GW.model(sides)                                      # the scene's XML (cached by g1world)
        spec = mj.MjSpec.from_string(GW._MODEL_CACHE[(tuple(sides), True)])
        if lod.get("meshes"):
            d = HERE / str(lod["meshes"])
            files = {f.name: f for f in d.iterdir() if f.suffix.lower() in (".stl", ".obj")}
            n = 0
            for me in spec.meshes:
                f = files.get(Path(me.file).name)
                if f is not None:
                    me.file = str(f)
                    n += 1
            if not n:
                raise ValueError(f"camera_lod: no file in {d} names a mesh of the view scene")
        for name, spacing in (lod.get("plane_grid") or {}).items():
            gm = spec.geom(str(name))
            if gm is None or gm.type != mj.mjtGeom.mjGEOM_PLANE:
                raise ValueError(f"plane_grid: no plane geom named {name!r} in the view scene")
            gm.size = [gm.size[0], gm.size[1], float(spacing)]
        if lod.get("msaa") is not None:
            spec.visual.quality.offsamples = int(lod["msaa"])
        _marks_mesh(spec)
        _VIEW_MODELS[key] = spec.compile()
    return _VIEW_MODELS[key]


class View:
    """A seat's cameras (behind and beside its robot, in its own frame), 480 x 360 tiles: layout "row" (the
    every-step camera: one frame, its 2 cameras side by side) or the request grid (2 cameras x the frames). lod: the
    camera-only simplification (default sport.toml [observation.camera_lod]); procs > 1: the tiles of a job drawn by
    that many processes (this one and procs - 1 helpers, _TilePool: pixel-identical). The request grid keeps a tile
    cache (a tile is a pure function of its snapshot)."""

    def __init__(self, side, sides=None, lod=None, procs=1):
        import mujoco as mj
        import g1duel
        self.mj = mj
        self.side, self.sides = side, tuple(sides or GW.SIDES)    # a ball machine's world: robot A only (SOLO)
        self.lod = camera_lod() if lod is None else dict(lod)
        self.m = view_model(self.sides, self.lod)
        self.r = mj.Renderer(self.m, height=360, width=480)
        self.rd = mj.MjData(self.m)
        self.cams, self.cache, self.font = [], {}, None
        for lookat, dist, az, el in g1duel.CAMS:
            c = mj.MjvCamera()
            c.lookat[:] = lookat if side == "A" else GW.mir(lookat)
            c.distance, c.azimuth, c.elevation = dist, (az if side == "A" else az + 180.0), el
            self.cams.append(c)
        self.pool = _TilePool(side, self.sides, self.lod, int(procs) - 1) if int(procs) > 1 else None

    def _draw_tile(self, ci, qpos, text):
        from PIL import Image, ImageDraw, ImageFont
        mj = self.mj
        self.rd.qpos[:] = qpos
        mj.mj_kinematics(self.m, self.rd)            # the poses (and the lights') are all a picture needs
        mj.mj_camlight(self.m, self.rd)
        self.r.update_scene(self.rd, camera=self.cams[ci])
        img = self.r.render()                        # a new array each call
        if self.font is None:                        # Pillow's default font, loaded once (per call: 1.5 ms)
            self.font = ImageFont.load_default()
        stamp = Image.fromarray(img[:STAMP_H, :STAMP_W])                # the stamp's corner only (a whole-tile
        ImageDraw.Draw(stamp).text((6, 4), text, fill=(255, 255, 255), font=self.font)   # copy cost 1.3 ms)
        img[:STAMP_H, :STAMP_W] = np.asarray(stamp)
        return img

    def tile(self, ci, qpos, text, cache=True):
        if not cache:
            return self._draw_tile(ci, qpos, text)
        key = (ci, text, np.asarray(qpos, float).tobytes())
        if key not in self.cache:
            if len(self.cache) > 96:
                self.cache.clear()
            self.cache[key] = self._draw_tile(ci, qpos, text)
        return self.cache[key]

    @staticmethod
    def stamp(sn):
        return f"k={sn['k']} t={(sn['k'] - sn['played_k']) * DT:.2f}s"

    def tiles(self, snaps, cache=True) -> dict:
        """{(camera, frame): tile} of every camera x snapshot, split over the pool's processes."""
        tasks = [(ci, j) for ci in range(len(self.cams)) for j in range(len(snaps))]
        mine = tasks
        if self.pool is not None:
            mine = self.pool.send(snaps, tasks, cache)
        out = {(ci, j): self.tile(ci, np.asarray(snaps[j]["qpos"], float), self.stamp(snaps[j]), cache)
               for ci, j in mine}
        if self.pool is not None:
            out.update(self.pool.recv())
        return out

    def draw(self, snaps, layout=None):
        from core.observe import png
        if layout == "row":                          # one frame, its cameras side by side (no cache: never redrawn)
            t = self.tiles(snaps[-1:], cache=False)
            return png(np.concatenate([t[(ci, 0)] for ci in range(len(self.cams))], axis=1))
        t = self.tiles(snaps)
        return png(np.concatenate([np.concatenate([t[(ci, j)] for j in range(len(snaps))], axis=1)
                                   for ci in range(len(self.cams))], axis=0))

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool = None


def _tile_proc(conn, side, sides, lod):
    """A _TilePool helper: its own View (procs 1); draws its share of each job's tiles."""
    os.dup2(2, 1)                                    # stray prints go to stderr
    try:
        v = View(side, sides=sides, lod=lod, procs=1)
        conn.send(("ready", None))
    except Exception as exc:  # noqa: BLE001
        conn.send(("error", repr(exc)))
        return
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        if job is None:
            return
        snaps, idx, cache = job
        try:
            conn.send(("ok", {(ci, j): v.tile(ci, np.asarray(snaps[j]["qpos"], float), v.stamp(snaps[j]), cache)
                              for ci, j in idx}))
        except Exception as exc:  # noqa: BLE001
            conn.send(("error", repr(exc)))


class _TilePool:
    """helpers processes, each with its own View: task i of a job (a camera x frame) is drawn by process i % (helpers
    + 1) (this one is process 0); spawned (a fork of a process that already draws hangs llvmpipe), they inherit this
    process's environment (LP_NUM_THREADS), CPU affinity and nice level (badminton_g1's pattern)."""

    def __init__(self, side, sides, lod, helpers):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        # the child finds _tile_proc in the module "plugin" (the sport's directory is on its sys.path: core's
        # load_plugin loads this file as ro_plugin, a name a spawned child cannot import)
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        target = _tile_proc if _tile_proc.__module__ == "plugin" else __import__("plugin")._tile_proc
        self.helpers, self.busy = [], []
        for _ in range(max(0, int(helpers))):
            a, b = ctx.Pipe()
            p = ctx.Process(target=target, args=(b, side, tuple(sides), dict(lod)), daemon=True)
            p.start()
            b.close()
            self.helpers.append((p, a))
        for p, a in self.helpers:
            kind, why = a.recv()
            if kind != "ready":
                self.close()
                raise RuntimeError(f"a tile process failed to start: {why}")

    def send(self, snaps, tasks, cache) -> list:
        m = len(self.helpers) + 1
        self.busy = []
        for h, (p, a) in enumerate(self.helpers, start=1):
            idx = tasks[h::m]
            if idx:
                a.send((snaps, idx, cache))
                self.busy.append(a)
        return tasks[0::m]

    def recv(self) -> dict:
        out = {}
        for a in self.busy:
            kind, val = a.recv()
            if kind != "ok":
                raise RuntimeError(f"a tile process failed: {val}")
            out.update(val)
        self.busy = []
        return out

    def close(self):
        for p, a in self.helpers:
            try:
                a.send(None)
                a.close()
            except OSError:
                pass
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
        self.helpers = []


_LOCAL: dict = {}
SOLO = ("A",)                           # the robots of a ball machine's world (opponent none: robot B is not built)


def scene_sides(cfg) -> tuple:
    """The robots a world of cfg builds: both, or robot A alone in a practice world with opponent none (10-30:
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
        if level in RETEST_LEVELS:                      # the practice player (its /spec from a world of this config)
            return opponent.PartnerProgram(level, int(cfg.seed), SPORT.build(cfg).partner_spec(), validate,
                                           PP_EVERY)
        return opponent.Program(GW.OTHER[seat_side(cfg)], level, int(cfg.seed), int(tm.latency("camera") or 0),
                                int(tm.lead()),
                                threaded=((getattr(cfg, "platform_seat", None) or {}).get("mode") != "inline"))

    def worker_init(self, kind, seat, cfg):
        from core import taskspec
        me = seat_side(cfg)                             # SEATVAR: the robot whose cameras this seat sees
        v = View({"A": me, OPPONENT: GW.OTHER[me]}.get(seat, "B"), sides=scene_sides(cfg),
                 procs=int(taskspec.setting("RO_CAMERA_PROCS") or 1))     # sport.toml [observation] render_procs
        v.tile(0, v.rd.qpos.copy(), "warm-up", cache=False)
        return v

    def worker_call(self, obj, kind, job):
        if obj is None:
            side, solo = job["seat"], bool(job.get("solo"))
            if (side, solo) not in _LOCAL:
                _LOCAL[(side, solo)] = View(side, sides=SOLO if solo else None)
            obj = _LOCAL[(side, solo)]
        return {"png": obj.draw(job["snaps"], job.get("layout"))}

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
            cameras=cams, image_layout=IMAGE_LAYOUT if STREAM else REQUEST_LAYOUT,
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
                       serves="the first server serves 2 points, the other 2, ...; from 10:10 one each"))
        if not m.duel and m.machine is None:
            out["match"]["opponent_level"] = m.level
        if m.machine is not None:
            out["match"]["opponent"] = ("none (a practice world: the other side is off the field, robot B is not built; "
                                        "the ball machine behind the far end line feeds every ball)")
        return out


SPORT = TableTennisG1()
