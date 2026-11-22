"""badminton_g1: robot singles badminton with Unitree G1 humanoids (the main badminton configuration since 2026-10-21;
sports/badminton, the Franka Panda on a gantry, stays as a test bed). The four groups of contract ② (core/sport.py):

  world + referee  match.G1Match: two G1s with rackets (world.py, one MuJoCo model each, in lockstep; FALCON on the
                   legs), the shuttle and its impact with the strings (rally.py, contact.py: no gain), the BWF referee
                   with this sport's deviations (sport.toml). Format match: your seat (A) against the
                   platform's reference G1, a peer with the same skill layer at your timing and information
                   (opponent.py; a platform side that plans off the world thread: Match.platform_commands). Format duel: two seats. A point's end
                   freezes the world for the reviews; the next point starts on resume.
  actions          skill layer (Athlete, `high`): act / move / toss / none (act.py: an act is planned in the seat's plan
                   worker on a copy of its robot at the act's effect step and lowered to ONE `stroke` command); joint
                   layer (Engineer, `low`): the robot's own commands: plan (waist and arm joint rows with optional
                   velocities, torques and gains, checked by the robot library's arbiter against Unitree's limits),
                   walk (the walking policy's velocity command), walk_to (the walking service's navigation to a
                   point), release, toss, none. The episode holds low-level commands only.
  observation      observe(): the score, the serve, what was heard, your robot (pelvis, joints, racket), the command in
                   force; camera_job(): your robot's two head cameras x 4 frames 60 ms apart (scene.py).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from core import spec as spec_mod  # noqa: E402
from core.rng import stream  # noqa: E402
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchBase, Phase, Refused  # noqa: E402

import act as ACT  # noqa: E402
import contact as CT  # noqa: E402
import court as C  # noqa: E402
import match as M  # noqa: E402
import plan as PL  # noqa: E402
import rally as RL  # noqa: E402
import robot as RB  # noqa: E402
import skill_api as SA  # noqa: E402
import world as W  # noqa: E402
import glsel  # noqa: E402

WORLD_GL = glsel.select() if __name__ != "__main__" and "RO_PLUGIN" in __import__("os").environ else None   # the
#                                    world's renderer (glsel.py): only where the plugin runs as a world (the Host sets
#                                    RO_PLUGIN); tools and tests keep their own MUJOCO_GL

DECL = spec_mod.load(str(HERE))
REVISION = DECL["sport"]["revision"]
DT = W.DT
OPPONENT = "opponent"
VIEW_BACK = (0, 3, 6, 9)                # hist entries (20 ms apart) back from the newest: 0, 60, 120, 180 ms
IMAGE_LAYOUT = ("2 rows x 4 columns of 480 x 360 tiles. Row 1: your robot's left head camera (head_left), row 2 its "
                "right head camera (5 cm to the right): the G1's head stereo pair, fixed to the torso, remounted "
                "tilted up 23 degrees (the factory mount looks 47.6 degrees down). Columns: four frames 60 ms apart, oldest left (view_steps, view_sim_times; each frame's two "
                "camera poses in your frame: view_cameras). The shuttle is drawn enlarged: an orange cork (12 cm ball, "
                "evenly lit, centred on the shuttle's position) with a thin white skirt behind it. The other robot is "
                "the red-accented G1 across the net.")

IMAGE_LAYOUT_STREAM = ("1 row x 2 columns of 480 x 360 tiles, one camera frame (the every-step camera: the frame taken "
                       "latency_steps control steps before the observation): left your robot's left head camera "
                       "(head_left), right its right head camera (5 cm to the right): the G1's head stereo pair, fixed to "
                       "the torso, remounted tilted up 23 degrees (the factory mount looks 47.6 degrees down); the "
                       "frame's step view_steps, its two camera poses in your frame view_cameras. The shuttle is drawn "
                       "enlarged: an orange cork (12 cm ball, evenly lit, centred on the shuttle's position) with a thin "
                       "white skirt behind it. The other robot is the red-accented G1 across the net.")


def _clean(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def act_lead(slowdown, level: str = "high") -> int:
    """The act's lead (core 0.5.0): L of sport.toml [timing] (the Host sets the layer's lead_steps to it)."""
    return spec_mod.layer_delay(DECL, level) or 0


def toss_winner(cfg, named: int) -> int:
    """The side that wins the toss for service (badminton-g1-8, BWF Law 6 / D7): a coin toss drawn from the match seed
    (core.rng stream "coin_toss"), as curling's hammer and billiards' break: the side named first (cfg.first; format
    match: you) wins when it falls 0, the other side when it falls 1. It depends on the seed only, so the two orders of
    a seed mirror each other and over seeds each side wins it half the time (before, the side named first always
    served). The winner chooses to serve or receive first (G1Match.choose_service; no choice: it serves); ends are not
    offered (the hall's two halves are identical). Practice worlds keep their own rule (practice_config)."""
    toss = int(stream(cfg, "coin_toss").integers(2))
    return named if toss == 0 else 1 - named


def court_of(cfg) -> C.Court:
    return C.COURT


PP_LEVEL = str(((DECL.get("devworld") or {}).get("practice_player") or {}).get("level") or "high")
PP_TRUTH = bool(((DECL.get("devworld") or {}).get("practice_player") or {}).get("truth_state")) or \
    os.environ.get("RO_PP_TRUTH") == "1"         # PPTRAIN-G1: the practice player reads the shuttle's true state
RETEST_LEVELS = tuple(int(x) for x in ((DECL.get("devworld") or {}).get("practice_player") or {}).get("platform_levels")
                      or ())               # format match's retest-only levels (tools/sportlib.retest_levels): never offered
#                                            to a seat; the opponent is then the platform's practice player


JOINT_LEVELS = (1, 2, 3)                    # format match's official levels at the Engineer track (the joint layer, x1):
#                                             the opponent plays robot B at the joint layer (opponent.CAMERA_LEVELS: at
#                                             your information, the camera model); at the Athlete track (the skill layer,
#                                             x20) every level is a style of the reference G1 (opponent.LEVELS)


def seat_side(cfg) -> int:
    """Format match (SEATVAR 11-11): the robot the seat plays, run parameter `seat_side` (RO_PARAMS {"seat_side": "A" | "B"}):
    A (robot 0, the default: as before) or B (robot 1, as seat B of the duel); the platform's opponent plays the other
    robot. Each side sees its own half as y < 0, so the rules, frames and the opponent are the same on either robot.
    Only a format-match world with an opponent level reads it (practice and machine worlds keep the seat on robot A)."""
    v = str((cfg.params or {}).get("seat_side") or "A").strip().upper()
    if v not in ("A", "B"):
        raise ValueError(f"seat_side must be A or B, not {v!r}")
    return 0 if v == "A" else 1


def match_first(cfg, me: int) -> int:
    """Format match (SEATVAR 11-11): the side named first for the toss (toss_winner), run parameter `first`
    (RO_PARAMS {"first": "A" | "B"}: robot A or robot B, the duel's meaning of [formats.duel] first); none: the seat's
    own side (as before)."""
    v = (cfg.params or {}).get("first")
    if v in (None, ""):
        return me
    v = str(v).strip().upper()
    if v not in ("A", "B"):
        raise ValueError(f"first must be A or B, not {v!r}")
    return 0 if v == "A" else 1


def retest_level(cfg) -> bool:
    return cfg.level is not None and len(cfg.seats) == 1 and int(cfg.level) in RETEST_LEVELS


ENGINEER_LEVELS_READ = str((DECL.get("platform_seat") or {}).get("engineer_levels_read") or "camera")   # BMFIX


def truth_level(cfg) -> bool:
    """An official level at the Engineer track that reads the shuttle's true state (sport.toml [platform_seat]
    engineer_levels_read = "truth", declared asymmetry OP3; BMFIX 11-13)."""
    return ENGINEER_LEVELS_READ == "truth" and cfg.level is not None and len(cfg.seats) == 1 and \
        int(cfg.level) in JOINT_LEVELS and cfg.action_level == "low"


def joint_level(cfg) -> bool:
    """Format match against a joint-layer opponent on robot B: an official level at the Engineer track or a
    retest-only level."""
    return cfg.level is not None and len(cfg.seats) == 1 and (
        int(cfg.level) in RETEST_LEVELS or int(cfg.level) in JOINT_LEVELS and cfg.action_level == "low")


def side_modes(cfg, duel: bool, practice: dict) -> tuple:
    """Each side's control (world.MODES): the Engineer track's seats (the joint layer) "joint": every joint the
    program's, no walking policy (10-30, "nothing given"); the Athlete track's seats, the platform's reference G1
    and the practice player "falcon" (FALCON on the legs); robot B of the practice machine (opponent none) at the joint
    layer "frozen" (a prop); the practice opponent none: robot B is off the field ("absent": not built, 10-30;
    the machine plays the shuttle), on either track."""
    if practice.get("opponent") == "none":
        return ("joint" if cfg.action_level == "low" else "falcon", "absent")
    if not duel and joint_level(cfg):                           # Engineer levels and the retest-only levels: robot B
        return ("joint" if cfg.action_level == "low" else "falcon", "joint")   # at the joint layer
    if practice.get("opponent") == "practice_player" and PP_LEVEL == "low":   # the practice player (the
        mine = practice.get("seat") or cfg.seats[0]                            # Engineer reference) at the joint layer
        own = "joint" if cfg.action_level == "low" else "falcon"
        return tuple(own if seat == mine else "joint" for seat in cfg.seats[:2])
    if cfg.action_level != "low":
        return ("falcon", "falcon")
    if not duel:
        return ("joint", "frozen" if cfg.level is None else "falcon")
    if practice.get("opponent") == "practice_player":           # the practice player plays the seat that is not yours
        mine = practice.get("seat") or cfg.seats[0]
        return tuple("joint" if seat == mine else "falcon" for seat in cfg.seats[:2])
    return ("joint", "joint")


# ---------------------------------------------------------------------------------------------- the match
class BadmintonG1(MatchBase):
    camera_model = "request"                # core 0.5.5 sets "stream" (the every-step camera): a camera job is then the
                                            # current step's frame only (1 row x 2 tiles), else the 2 x 4 history

    def __init__(self, cfg, replay: bool = False):
        practice = (cfg.params or {}).get("practice") or {}
        if practice.get("opponent") == "none" and len(cfg.seats) > 1:
            import dataclasses
            cfg = dataclasses.replace(cfg, seats=(cfg.seats[0],), level=None)
        self.cfg = cfg
        self.dt = DT
        self.duel = len(cfg.seats) > 1
        if self.duel and cfg.level is not None and int(cfg.level) in RETEST_LEVELS:
            raise ValueError(f"opponent level {cfg.level}: format match only")
        self.partner = joint_level(cfg)         # the opponent plays robot B at the joint layer (Engineer levels, 21 / 22)
        self.partner_truth = retest_level(cfg) or truth_level(cfg)   # ... reading the shuttle's true state (the
        #                                         practice player: 21 / 22; the Engineer levels under OP3)
        self.court = court_of(cfg)
        self.practice = (cfg.params or {}).get("practice") or {}
        if self.duel:
            self.side_of = {cfg.seats[0]: 0, cfg.seats[1]: 1}
            named = 0 if cfg.first in (None, cfg.seats[0]) else 1
        else:
            me = 0                              # SEATVAR: the seat's robot (seat_side), the opponent on the other one;
            #                                     the opponent keeps role 1 (its random streams and player seed as on
            #                                     robot B) on either robot, so seat B mirrors seat A exactly
            if not self.practice and cfg.level is not None:
                me = seat_side(cfg)
            elif (cfg.params or {}).get("seat_side") not in (None, "", "A", "a"):
                raise ValueError("seat_side B: format match with an opponent level only")
            self.side_of = {cfg.seats[0]: me, OPPONENT: 1 - me}
            named = match_first(cfg, me) if not self.practice else 0
        tw = None if self.practice else toss_winner(cfg, named)   # Law 6 (D7): the toss's winner serves unless it
        first = named if tw is None else tw                       # chooses to receive (service)
        self.names = {v: k for k, v in self.side_of.items()}
        modes = side_modes(cfg, self.duel, self.practice)        # (the seat's, the opponent's) in format match
        if not self.duel and self.side_of[cfg.seats[0]] == 1:
            modes = (modes[1], modes[0])
        self.g = M.G1Match(first=first, court=self.court, modes=modes, toss_winner=tw)
        self.level_ = None if self.duel else (cfg.level if cfg.level is not None else None)
        self.opp = None
        self.machine = None
        if not self.duel and self.level_ is not None and replay:
            self.OPP = _ReplayOpponent           # a replay world (core 0.5.19): its commands are the recorded rows
        elif not self.duel and self.level_ is not None:
            import opponent                    # the official opponent (private: never in a practice sandbox)
            from core import parity
            self.OPP = opponent
            seat = parity.seat_timing(cfg, DECL)    # the seat's timing (core 0.5.0): L, the camera latency
            if self.partner:
                self.opp = opponent.PartnerOpponent(int(self.level_), int(cfg.seed), self, side=self.side_of[OPPONENT],
                                                    timing=seat, role=1)
            else:
                self.opp = opponent.Opponent(opponent.LEVELS[int(self.level_)], int(cfg.seed), side=self.side_of[OPPONENT], role=1,
                                             court=self.court, timing=seat, lead=max(seat.lead(), act_lead(None, "high")))
            if getattr(cfg, "slowdown", None):          # a real-time match (eo): start its planners before t0 and
                self.opp.wall_step = DT * float(cfg.slowdown)   # give its plans their wall-clock budget
                self.opp.warm_up()
        elif not self.duel:
            self.machine = Machine(int(cfg.seed), self.court, **((cfg.params or {}).get("machine") or {}))
            self.machine.setup(self.g)
        if getattr(cfg, "slowdown", None):              # real time: load the camera code now (lazily, at the second
            import scene as SC                          # step, it cost 2.7-4.6 s on a network file system, 10-28)
            SC.camera_poses(self.g.worlds[0].data.qpos, self.court)
        self.rng = {s: np.random.default_rng([int(cfg.seed), 31, s]) for s in (0, 1)}   # each side's scatter stream
        self.n_acts = {0: 0, 1: 0}
        self.reviewed = 0
        self.rejected = {s: 0 for s in cfg.seats}
        self.last_act = {0: None, 1: None}
        self.heard = {0: [], 1: []}

    @property
    def k(self):
        return self.g.k

    def sides(self):
        return [self.names[0], self.names[1]]

    # ------------------------------------------------------------------ world + referee
    def step(self):
        g = self.g
        n0, h0 = len(g.points), len(g.shots)
        ev = g.step()
        for sh in g.shots[h0:]:
            for s in (0, 1):
                self.heard[s].append({"k": int(sh["k"]), "who": "you" if sh["side"] == s else "opponent",
                                      "what": "serve" if sh["serve"] else "hit"})
        if self.opp is not None and not g.done:
            self.opp.tick(g)
        if self.machine is not None and not g.done:
            self.machine.tick(g)
        out = [e for e in ev if e.get("kind") != "point"]
        if len(g.points) > n0:
            p = g.points[-1]
            out.append({"kind": "unit_over", "unit": len(g.points), "why": p["how"],
                        "extra": _clean({k: p[k] for k in ("winner", "how", "score", "let")})})
            if g.done:
                out.append({"kind": "match_over", "why": p["how"]})
        return out

    def platform_commands(self, k, wait=True):
        """The opponent's decisions (core 0.4.1 / 0.4.7): planned in its own process from the snapshot of their decision
        step, each with its decided_step and info_steps (the core holds it until decided + L)."""
        if self.opp is None:
            return []
        return [(OPPONENT, c) for c in self.opp.due(k, wait)]

    def platform_report(self):
        """core 0.4.7: the opponent's in-world channels (its PlatformLink: the camera model's latency)."""
        return {OPPONENT: self.opp.report()} if self.opp is not None else {}

    def state_digest(self):
        h = hashlib.sha256()
        for a in self.g.digest_parts():
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(json.dumps({"sh": [self.g.sh.p, self.g.sh.v], "score": self.g.score,
                             "points": [(p["winner"], p["how"]) for p in self.g.points]},
                            sort_keys=True, default=float).encode())
        return h.hexdigest()

    def phase(self):
        g = self.g
        if g.done:
            return Phase(FINISHED, reason="match_limit" if g.points and g.points[-1].get("cap") else "match_over")
        if len(g.points) > self.reviewed:
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats), reason=g.points[-1]["how"])
        return Phase(PLAYING)

    def resume(self):
        self.reviewed = len(self.g.points)
        if self.opp is not None:
            self.opp.unit_over()
        self.g.next_point()
        if self.machine is not None:
            self.machine.setup(self.g)
        for s in (0, 1):
            self.heard[s] = []
            self.last_act[s] = None

    def unit(self):
        return len(self.g.points)

    def scores(self):
        return {self.names[0]: int(self.g.score[0]), self.names[1]: int(self.g.score[1])}

    def tiebreaks(self):
        def score(m):
            a, b = m.g.score
            return None if a == b else m.names[0 if a > b else 1]

        def last_point(m):
            won = [p["winner"] for p in m.g.points if p["winner"] is not None]
            return m.names[won[-1]] if won else None
        return [("score", score), ("last_point", last_point), ("first_receiver", lambda m: m.names[1 - m.g.first])]

    def failsafe(self, seat, mode="hold"):
        return {"type": "none"}

    # ------------------------------------------------------------------ actions
    def schema(self, seat):
        return LOW_SCHEMA if self.cfg.action_level == "low" else HIGH_SCHEMA

    def apply(self, seat, cmd):
        g = self.g
        if seat == OPPONENT and not self.partner:
            return self.OPP.install(g, self.side_of[OPPONENT], cmd)
        s = self.side_of[seat]
        typ = cmd.get("type")
        if typ == "stroke":
            out = {"took_effect_step": int(g.k)}
            for c in ACT.stroke_commands(cmd, g.k):
                why = g.command(s, c)
                if why:
                    self.rejected[seat] += 1
                    return {"rejected": f"the robot refused the stroke's commands: {why}"}
            self.last_act[s] = dict(cmd.get("info") or {}, k_eff=int(g.k))
            return out
        if typ == "toss":
            bad = g.toss_problem(s, cmd["pos"], cmd.get("height", 0.0))
            if bad:
                return {"rejected": f"toss: {bad[0]}"}
            g.toss(s, cmd["pos"], cmd.get("height", 0.0))
            return {"tossed_step": int(g.k)}
        if typ == "stance":                     # the receiver's stance per service court
            return g.set_stance(s, {k: cmd[k] for k in ("right", "left") if k in cmd})
        if typ == "service":                    # badminton-g1-8 (Law 6, D7): the toss's winner serves or receives first
            return g.choose_service(s, cmd["choice"] == "serve")
        if typ in ("move", "walk_to"):
            why = g.command(s, ACT.move_command(cmd.get("base") or cmd.get("goal")))
            return {"rejected": why} if why else {"command": f"walking to {cmd.get('base') or cmd.get('goal')}"}
        if typ == "none":
            if self.cfg.action_level == "low":
                return {}
            why = g.command(s, ACT.none_command(g.worlds[s]))
            self.last_act[s] = None
            return {"rejected": why} if why else {"command": "the arms return to the ready posture"}
        if typ == "walk":
            why = g.command(s, {"type": "walk", "v": [float(x) for x in cmd["v"]]})
            return {"rejected": why} if why else {}
        if typ == "plan":
            c = {"type": "plan", "groups": list(cmd["groups"]), "q": cmd["q"], "k0": int(g.k)}
            for key in ("qd", "tau", "kp", "kd"):
                if cmd.get(key) is not None:
                    c[key] = cmd[key]
            why = g.command(s, c)
            return {"rejected": why} if why else {"rows": len(cmd["q"])}
        if typ == "release":
            why = g.command(s, {"type": "release", "group": cmd["group"]})
            return {"rejected": why} if why else {}
        return {"rejected": f"unknown command {typ!r}"}

    # ------------------------------------------------------------------ observation
    def observe(self, seat, query=None):
        g = self.g
        s = self.side_of[seat]
        w = g.worlds[s]
        st = w.robot_state(0)
        c, n, v = w.racket()
        r = lambda x, d=3: [round(float(y), d) for y in x]
        leg = g.leg
        state = leg.get("state")
        mine = leg.get("turn") == s and state in ("served", "rally", "tossed")
        o = {"score": {"you": int(g.score[s]), "opponent": int(g.score[1 - s])}, "point": len(g.points) + 1,
             "serve": g.serve_view(s), "you_serve": leg.get("server") == s,
             "ball_in_play": bool(g.sh.live), "ball_state": (
                 "not yet served" if state == "held" else "tossed" if state == "tossed" else
                 ("coming to you" if mine else "going to the opponent") if state in ("served", "rally") else "dead"),
             "t_since_played": None if leg.get("last_k") is None else round((g.k - leg["last_k"]) * DT, 3),
             "heard": [{"what": h["what"], "who": h["who"], "t_ago_s": round((g.k - h["k"]) * DT, 3)}
                       for h in self.heard[s][-4:]],
             "robot": {"x": round(st["x"], 4), "y": round(st["y"], 4), "yaw": round(st["yaw"], 4),
                       "z": round(st["z"], 4), "roll": round(st["roll"], 4), "pitch": round(st["pitch"], 4),
                       "vx": round(st["vx"], 3), "vy": round(st["vy"], 3), "wz": round(st["wz"], 3),
                       "joints": r(st["joints"], 4), "joint_speeds": r(st["joint_speeds"], 3),
                       "arm_targets": r(st["arm_targets"], 4), "walk": r(st["walk"], 3), "fallen": st["fallen"],
                       **({"joint_layer": {**_clean(w.joint_view()), "down": bool(g.down[s])}}
                          if g.modes[s] == "joint" else {})},
             "racket_pos": r(c), "racket_normal": r(n), "racket_vel": r(v),
             "last_points": [{"winner": None if p["winner"] is None else ("you" if p["winner"] == s else "opponent"),
                              "how": p["how"], "score": [p["score"][s], p["score"][1 - s]]} for p in g.points[-3:]]}
        la = self.last_act[s]
        if la and la.get("contact_in_steps") is not None:
            kc = la["k_eff"] + la["contact_in_steps"]
            o["command"] = {"contact_in_s": round((kc - g.k) * DT, 3) if kc >= g.k else "passed",
                            **{k: la.get(k) for k in ("pos", "normal", "vel", "stance", "pos_err_m", "normal_err_deg",
                                                      "vel_err_mps")}}
        else:
            o["command"] = "none"
        if self.cfg.format != "duel":            # the format's keys in every world of it (PCAM 11-03): a duel task's
            o["opponent_level"] = self.level_    # machine world (one seat) has none, a match task's practice-player
                                                 # world (two robots) has it (null: no scripted level there)
        pr = (self.cfg.params or {}).get("practice") or {}
        if PP_TRUTH and pr.get("opponent") == "practice_player" and seat != (pr.get("seat") or self.cfg.seats[0]) \
                or seat == OPPONENT and self.partner_truth:   # PPTRAIN-G1: the practice player's own seat (never yours) reads
            o["robot"]["practice_truth"] = {"shuttle_pos": r(RL.to_side(s, g.sh.p), 4),   # the shuttle's true state
                                            "shuttle_vel": r(RL.to_side(s, g.sh.v), 4),   # (declared: sport.toml
                                            "live": bool(g.sh.live), "step": int(g.k)}   # truth_state)
        return o

    def partner_view(self) -> dict:
        """Robot B's joint-layer player's view as the practice player's practice world gives it (core/practice.py
        pp_view, realtime_images = false): the whitelisted state of its robot, no images, with the shuttle's true state
        at the retest-only levels (opponent.PartnerOpponent; at the Engineer levels it puts its camera fit there)."""
        from core.observe import filter_fields
        if "whitelist" not in _LOCAL:
            _LOCAL["whitelist"] = spec_mod.whitelist(DECL)
        st, _ = filter_fields(self.observe(OPPONENT), _LOCAL["whitelist"])
        core = {"seat": "B", "phase": "running", "done": False, "world": "running", "step": int(self.g.k),
                "t_sim": self.g.k * DT}
        return json.loads(json.dumps({"state": {**core, **st}, "observation": {}}, default=float))

    def partner_spec(self) -> dict:
        """The practice player's /spec (the joint layer, robot B; opponent.PartnerOpponent)."""
        import dataclasses
        c = dataclasses.replace(self.cfg, action_level="low")
        return json.loads(json.dumps({"seat": "B", "side": 1, "protocol": "realtime", "revision": REVISION,
                                      "action_level": "low", "play": c.play, "format": c.format,
                                      **SPORT.spec(c, OPPONENT, self), "action": {"layer_delay_steps": 0}},
                                     default=float))

    def partner_parse(self, body) -> dict:
        """The practice player's act body -> the joint layer's command for robot B (Refused as a seat's)."""
        return JointLayer().parse(OPPONENT, body, self, {})

    def _snaps(self):
        g = self.g
        reviewing = len(g.points) > self.reviewed and not g.done
        if self.camera_model == "stream":    # the every-step camera: this step's frame (a review: the point's last)
            return [g.review_hist[-1] if reviewing and g.review_hist else g.snapshot_view()]
        hist = list(g.review_hist if reviewing and g.review_hist else g.hist) or [g.snapshot_view()]
        return [hist[max(0, len(hist) - 1 - b)] for b in reversed(VIEW_BACK)]

    def camera_job(self, seat):
        import scene as SC
        s = self.side_of[seat]
        snaps = self._snaps()
        frames = [{"k": int(x["k"]), "qpos": [np.asarray(q, float).copy() for q in x["qpos"]],
                   "sh": tuple(float(v) for v in x["sh"]), "shv": tuple(float(v) for v in x["shv"]),
                   "live": bool(x["live"])} for x in snaps]
        meta = {"view_steps": [f["k"] for f in frames], "view_sim_times": [round(f["k"] * DT, 4) for f in frames],
                "view_cameras": [SC.camera_poses(f["qpos"][s]) for f in frames],
                "image_layout": IMAGE_LAYOUT_STREAM if self.camera_model == "stream" else IMAGE_LAYOUT,
                "wall_mono": time.monotonic()}
        return {"side": s, "snaps": frames, "scale": self.court.scale,
                **({"layout": "row"} if self.camera_model == "stream" else {})}, meta

    def render_state(self):
        return {"qpos": [q.tolist() for q in self.g.snapshot_view()["qpos"]]}

    def spectator_state(self):
        """The spectators' video (core/spectator.py): both robots in the court's frame (B turned from its own) and
        the shuttle, the state of Sport.scene(cfg). Spectator output only: the match never calls it."""
        import scene as SC
        v = self.g.snapshot_view()
        return {"qpos": np.r_[v["qpos"][0], SC.turned(v["qpos"][1])],
                "mocap_pos": np.asarray(v["sh"] if v["live"] else (0.0, 0.0, -5.0), float),
                "mocap_quat": SC.shuttle_quat(v["shv"])}

    def final_fields(self):
        g = self.g
        sc = {self.names[s]: _clean(g.worlds[s].rig.self_collisions()) for s in (0, 1)}
        return {"level": self.level_, "score": {self.names[0]: g.score[0], self.names[1]: g.score[1]},
                "won": bool(g.done and g.winner == self.side_of[self.cfg.seats[0]]), "winner": None if g.winner is None else self.names[g.winner],
                "match_limit": bool(g.points and g.points[-1].get("cap")), "hits": int(g.hits),
                "points": _clean(g.points), "shots": _clean(g.shots), "falls": {self.names[s]: g.falls[s] for s in (0, 1)},
                "feet_moved_m": _clean(g.feet_moved), "rejected_acts": dict(self.rejected),
                "control": {self.names[s]: g.modes[s] for s in (0, 1)},
                **({"getting_up": {self.names[s]: {"got_up": g.getups[s], "down_s": round(g.down_steps[s] * DT, 2)}
                                   for s in (0, 1) if g.modes[s] not in ("frozen", "absent")}} if not g.lift else {}),
                "self_collision": sc, "court": self.court.describe(),
                **({"opponent_decisions": _clean(self.opp.log)} if self.opp is not None else {}),
                **({"toss_refused": _clean(g.toss_refused)} if g.toss_refused else {})}


# ---------------------------------------------------------------------------------------------- practice machine
class Machine:
    """Practice opponent `none` (public): robot B is off the field (not built) and a shuttle machine above B's half feeds one
    shuttle per point to your half (its launch drawn from a public distribution, seeded by the practice seed and the
    point); your return is judged as in the match (in: your point, else the machine's). You never serve."""

    PRESETS = {                            # depth / x: of the half's length / width; speed m/s; angle above the horizontal
        "standard": {"depth": (0.45, 0.95), "x": (-0.8, 0.8), "speed": (5.0, 9.0), "angle": (25.0, 55.0)},
        # high lobs (apex about 4.5 m) that give a walking G1 time to cover 1-2 m on the x0.4 court:
        # the shuttle falls through 1.1 m 1.5-1.8 s after the launch (standard: 0.8-1.1 s)
        "high": {"depth": (0.45, 0.95), "x": (-0.8, 0.8), "speed": (5.0, 15.0), "angle": (65.0, 80.0)},
        # and higher still (apex about 5.5 m, the contact 1.7-2.0 s after the launch): room for moves of 1-2 m
        "lob": {"depth": (0.45, 0.95), "x": (-0.8, 0.8), "speed": (5.0, 18.0), "angle": (70.0, 82.0)},
    }

    def __init__(self, seed, court, preset="standard", balls=None, scenes=None):
        if preset not in self.PRESETS:
            raise ValueError(f"machine preset must be one of {sorted(self.PRESETS)}")
        self.rng = np.random.default_rng([int(seed), 99])
        self.court = court
        self.preset = preset
        self.params = dict(self.PRESETS[preset])
        self.balls = None if balls is None else int(balls)
        self.launches = []
        self.scenes = []                           # /set's queued scenes, one per point
        self.cur = None                            # the scene of the point being played
        if scenes:
            self.load(scenes)

    def setup(self, g):
        g.leg.update(server=1, receiver=0, machine=True)
        if self.balls is not None:
            g.balls_cap = self.balls               # the drill ends after this many feeds (not at 11 points)
        self.cur = self.scenes.pop(0) if self.scenes else None
        if self.cur is not None:
            self._stage(g)

    def _stage(self, g):
        """The scene's start: your robot placed at its stance (standing, the joints at their ready pose)."""
        st = self.cur.get("stance")
        if st is not None:
            g.worlds[0].place(0, float(st[0]), float(st[1]), float(st[2]))
        elif self.cur.get("right") is not None and g.stance[0].get("right" if self.cur["right"] else "left"):
            xy = g.receive_spot(0, bool(self.cur["right"]))   # a serve scene: the receiver's chosen stance
            g.worlds[0].place(0, float(xy[0]), float(xy[1]), W.FACE)

    # ---- /set: scenes for receive drills without whole points
    KINDS = {                               # the opponent's serve kinds: launch angles tried (deg, in this order), the
        "high": ((70, 66, 62, 58, 54, 50), "deep"),     # default landing (your frame: the depth of your service court)
        "flick": ((44, 40, 36, 48, 52), "deep"),        # (the flattest angle that clears the net by 15 cm for
        "drive": (tuple(range(10, 47, 3)), "mid"),      # drive and short: the contact, 1.10 m, is below the
        "short": (tuple(range(16, 61, 3)), "short"),    # 1.52 m net, so even a drive rises)
    }

    def load(self, body):
        """Queue scenes from /set (or /new's scene): {"scenes": [scene, ...]} or one scene's fields, with "repeat": n
        (copies of it) and "clear": true (drop the queue first). Returns the number queued."""
        if not isinstance(body, dict):
            raise Refused("/set takes a JSON object")
        if body.get("clear"):
            self.scenes = []
        items = body.get("scenes")
        if items is None:
            items = [{k: v for k, v in body.items() if k not in ("clear", "repeat")}] if \
                any(k in body for k in ("serve", "launch", "stance")) else []
            items = items * int(_num(body, "repeat", 1, 50, default=1))
        if not isinstance(items, list) or len(items) + len(self.scenes) > 200:
            raise Refused("scenes: a list, at most 200 queued")
        new = [self.scene(x) for x in items]
        self.scenes += new
        return len(new)

    def scene(self, x):
        """One scene -> {"p0", "v0" (the match's frame), "stance", "delay_k", "kind"}. Your frame is the match's: you
        on y < 0 facing +y, the net at y = 0."""
        if not isinstance(x, dict):
            raise Refused("a scene is a JSON object")
        unknown = set(x) - {"serve", "court", "land", "launch", "stance", "delay_s"}
        if unknown:
            raise Refused(f"unknown scene fields: {sorted(unknown)}")
        c = self.court
        out = {"delay_k": int(round(_num(x, "delay_s", 0.0, 3.0, default=0.3) / DT))}
        if x.get("stance") is not None:
            raw = x["stance"]
            st = _vec(x, "stance", len(raw) if isinstance(raw, (list, tuple)) and len(raw) in (2, 3) else 2)
            if len(st) not in (2, 3):
                raise Refused("stance: [x, y] or [x, y, yaw] (your pelvis, m; yaw rad, 0 = facing the net)")
            if not (abs(st[0]) <= c.X + 0.5 and -c.Y - 0.5 <= st[1] <= -0.3):
                raise Refused(f"stance: in your half (|x| <= {c.X + 0.5:.2f}, {-c.Y - 0.5:.2f} <= y <= -0.3)")
            out["stance"] = [st[0], st[1], W.FACE + (st[2] if len(st) == 3 else 0.0)]
        if (x.get("serve") is None) == (x.get("launch") is None):
            raise Refused("a scene has a serve (kind) or a launch (the shuttle's state), not both")
        if x.get("launch") is not None:
            L = x["launch"]
            if not isinstance(L, dict):
                raise Refused("launch: {\"pos\": [x, y, z], \"vel\": [vx, vy, vz]} (your frame, m, m/s)")
            p, v = _vec(L, "pos", 3), _vec(L, "vel", 3)
            if not (abs(p[0]) <= c.X + 1.0 and abs(p[1]) <= c.Y + 1.0 and 0.2 <= p[2] <= 8.0):
                raise Refused("launch pos: over the court (|x| <= X + 1, |y| <= Y + 1, 0.2 <= z <= 8 m)")
            if float(np.linalg.norm(v)) > 80.0:
                raise Refused("launch vel: at most 80 m/s")
            out.update(p0=[float(a) for a in p], v0=[float(a) for a in v], kind="launch")
            return out
        kind = str(x["serve"])
        if kind not in self.KINDS:
            raise Refused(f"serve: one of {sorted(self.KINDS)}")
        right = str(x.get("court", "right")) == "right"
        if str(x.get("court", "right")) not in ("right", "left"):
            raise Refused("court: right | left (your service court the serve goes to)")
        thetas, depth = self.KINDS[kind]
        if x.get("land") is not None:
            land = _vec(x, "land", 2)
            if not (abs(land[0]) <= c.X and -c.Y <= land[1] <= -0.05):
                raise Refused("land: on your half [x, y] (|x| <= X, -Y <= y < 0)")
        else:
            sx = 0.5 * c.X * (1 if right else -1)
            y = {"deep": -(c.Y - 0.15), "mid": -(c.SHORT + 0.6 * (c.Y - c.SHORT)), "short": -(c.SHORT + 0.12)}[depth]
            land = [sx + float(self.rng.uniform(-0.25, 0.25)) * c.X, y + float(self.rng.uniform(-0.08, 0.08))]
        # the server at its spot in its own service court diagonal to yours, the contact 1.10 m high (Law 9.1.6)
        sp = c.spot(right)
        p0 = RL.to_side(1, np.array([sp[0] + 0.2, sp[1] + 0.35, 1.10]))
        sols = C.solve_launch(p0, np.array(land), list(thetas), vmax=40.0, net_top=c.NET_TOP)
        if not sols:
            raise Refused(f"no {kind} serve reaches {[round(a, 2) for a in land]} over the net")
        out.update(p0=[float(a) for a in p0], v0=[float(a) for a in sols[0][2]], kind=kind,
                   land=[round(float(a), 3) for a in land], right=right)
        return out

    def tick(self, g):
        leg = g.leg
        sc = self.cur
        if sc is not None:
            if leg.get("state") == "held" and g.k >= leg["ready"] + sc["delay_k"]:
                self.launches.append({"k": int(g.k), "point": len(g.points), "p0": sc["p0"], "v0": sc["v0"],
                                      "target": sc.get("land"), "scene": sc["kind"]})
                g.sh.launch(np.array(sc["p0"]), np.array(sc["v0"]), hitter=0)
                leg.update(state="rally", turn=0, last_hitter=1, last_k=g.k, delivered_k=g.k)
                g.feet0 = None
            return
        if leg.get("state") == "held" and g.k >= leg["ready"] + 30:
            c = self.court
            for _ in range(20):
                p0 = np.array([self.rng.uniform(-0.5, 0.5) * c.X, -(0.6 + 0.3 * self.rng.uniform()) * c.Y, 1.6])
                tgt = np.array([self.rng.uniform(*self.params["x"]) * c.X, self.rng.uniform(*self.params["depth"]) * c.Y])
                sols = C.solve_launch(p0, tgt, [self.rng.uniform(*self.params["angle"])], vmax=self.params["speed"][1],
                                      net_top=c.NET_TOP)
                if sols:
                    v = sols[0][2]
                    self.launches.append({"k": int(g.k), "point": len(g.points), "p0": [round(float(x), 4) for x in p0],
                                          "v0": [round(float(x), 4) for x in v], "target": [round(float(x), 4) for x in tgt]})
                    g.sh.launch(RL.to_side(1, p0), RL.to_side(1, v), hitter=0)
                    leg.update(state="rally", turn=0, last_hitter=1, last_k=g.k, delivered_k=g.k)
                    g.feet0 = None
                    return


# ---------------------------------------------------------------------------------------------- action layers
NONE = {"none": {}}
HIGH_SCHEMA = {**SA.ACT.request_schema(), **SA.TOSS.request_schema(), **SA.MOVE.request_schema(), **NONE, **SA.STANCE,
               **SA.SERVICE}
LOW_SCHEMA = SA.LOW_SCHEMA


def _vec(body, key, n):
    v = body.get(key)
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise Refused(f"{key} must be a list of {n} numbers")
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise Refused(f"{key} must hold {n} finite numbers")
        out.append(float(x))
    return out


def _num(body, key, lo=None, hi=None, default=None):
    x = body.get(key, default)
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise Refused(f"{key} must be a finite number")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise Refused(f"{key} must be in [{lo}, {hi}]")
    return float(x)


def parse_toss(seat, body, match, lead):
    pos = _vec(body, "pos", 3)
    h = _num(body, "height", 0.0, C.TOSS_H_MAX, 0.0)
    bad = match.g.toss_problem(match.side_of[seat], pos, h, match.k + lead)
    if bad:
        raise Refused(f"toss refused: {bad[0]}", bad[1])
    return {"type": "toss", "pos": pos, "height": h}


def parse_stance(body):
    """The stance command: {"type": "stance", "right": [x, y] | null, "left": [x, y] | null} (each optional)."""
    extra = sorted(set(body) - {"type", "right", "left"})
    if extra:
        raise Refused(f"unknown field(s) {extra} for stance")
    if "right" not in body and "left" not in body:
        raise Refused("stance needs right and/or left: your pelvis [x, y] when you receive in that service court")
    return {"type": "stance", **{k: (None if body[k] is None else _vec(body, k, 2)) for k in ("right", "left")
                                 if k in body}}


def parse_service(body):
    """badminton-g1-8 (Law 6, D7): {"type": "service", "choice": "serve" | "receive"}: the toss's winner's choice."""
    extra = sorted(set(body) - {"type", "choice"})
    if extra:
        raise Refused(f"unknown field(s) {extra} for service")
    if body.get("choice") not in ("serve", "receive"):
        raise Refused("service needs choice: serve or receive (the toss's winner, before the first serve opens)")
    return {"type": "service", "choice": body["choice"]}


def parse_base(body, key="base"):
    b = _vec(body, key, 2)
    if not (abs(b[0]) <= SA.MOVE_X and SA.MOVE_Y[0] <= b[1] <= SA.MOVE_Y[1]):
        raise Refused(f"{key} out of range: |x| <= {SA.MOVE_X:g}, {SA.MOVE_Y[0]:g} <= y <= {SA.MOVE_Y[1]:g}")
    return b


class SkillLayer:
    """The skill layer (Athlete): act / move / toss / none take effect lead_steps (L) control steps after the
    request's step; an act is planned in the seat's plan worker from a snapshot of its robot at that step."""
    level = "high"
    worker = "plan"
    lead_steps = 0                             # L: set by the Host's queue (core/acts.py, core 0.5.0)

    def __init__(self, lead):
        self.lead = lead
        self.ctx = None

    def effective_lead(self) -> int:
        return max(int(self.lead), int(self.lead_steps or 0))

    def schema(self, match, seat):
        return HIGH_SCHEMA

    def parse(self, seat, body, match, ctx):
        if not isinstance(body, dict):
            raise Refused("the action must be a JSON object")
        typ = body.get("type")
        if typ not in HIGH_SCHEMA:
            raise Refused(f"unknown action type {typ!r}; one of {sorted(HIGH_SCHEMA)}")
        extra = sorted(set(body) - set(HIGH_SCHEMA[typ]) - {"type"})
        if extra:
            raise Refused(f"unknown field(s) {extra} for {typ}")
        if typ == "none":
            return {"type": "none"}
        if typ == "stance":
            return parse_stance(body)
        if typ == "service":
            return parse_service(body)
        if typ == "move":
            return {"type": "move", "base": parse_base(body)}
        if typ == "toss":
            return parse_toss(seat, body, match, self.effective_lead())
        T = _num(body, "t", 0.0, SA.T_MAX_S)
        if T <= 0.0:
            raise Refused(f"t must be in (0, {SA.T_MAX_S:g}] s from when the act takes effect")
        pos, nrm, vel = _vec(body, "pos", 3), _vec(body, "normal", 3), _vec(body, "vel", 3)
        if np.linalg.norm(nrm) < 1e-6:
            raise Refused("normal must be a non-zero vector")
        if not (abs(pos[0]) <= SA.ACT_X and SA.ACT_Y[0] <= pos[1] <= SA.ACT_Y[1] and SA.ACT_Z[0] <= pos[2] <= SA.ACT_Z[1]):
            raise Refused(f"pos out of range: |x| <= {SA.ACT_X:g}, {SA.ACT_Y[0]:g} <= y <= {SA.ACT_Y[1]:g}, "
                          f"{SA.ACT_Z[0]:g} <= z <= {SA.ACT_Z[1]:g}")
        if np.linalg.norm(vel) > SA.VEL_MAX:
            raise Refused(f"vel too large: |vel| <= {SA.VEL_MAX:g} m/s")
        out = {"type": "act", "t": T, "pos": pos, "normal": nrm, "vel": vel}
        if body.get("base") is not None:
            out["base"] = parse_base(body)
        return out

    def snapshot(self, seat, cmd, match, ordinal):
        job = {"k_req": int(match.k), "lead": self.effective_lead()}
        if cmd["type"] != "act":
            return dict(job, none=True)
        s = match.side_of[seat]
        match.n_acts[s] += 1
        return dict(job, snap=match.g.worlds[s].snapshot(), act=cmd, seed=[int(match.cfg.seed), 31, s,
                                                                             match.n_acts[s]])

    def prepare(self, job):
        if job.get("none"):
            return {"k_effect": int(job["k_req"]) + int(job["lead"]), "status": "ok"}
        if self.ctx is None:
            self.ctx = PlanCtx()
        return self.ctx.plan(job)

    def lower(self, seat, cmd, prepared, match):
        k0 = max(int(prepared["k_effect"]), int(match.k))
        info = {"effect_step": k0}
        if cmd["type"] in ("none", "toss", "move", "stance"):
            return dict(cmd), info
        if prepared.get("status") != "ok":
            return {"type": "none"}, dict(info, notes=prepared.get("why", "not executed"), executed=False)
        if int(prepared["k_effect"]) < int(match.k):
            return {"type": "none"}, dict(info, executed=False, notes="planned too late for its effect step: not executed")
        low = _clean(dict(prepared["stroke"], info=prepared["info"]))
        return low, dict(info, stroke=_clean(prepared["info"]), executed=True)

    def reply(self, seat, cmd, info, match):
        return info


class PlanCtx:
    """The seat's plan worker: its own World (restored from each act's snapshot) and the planner's kinematics, built
    on the first stroke it plans (the skill layer's): a joint-layer seat never plans one, so its worker never builds
    FALCON's robot and an Engineer seat's practice sandbox needs no walking weights (weights isolation, 10-30)."""

    def __init__(self):
        self.w = self.body = None

    def plan(self, job):
        t0 = time.monotonic()
        k0 = int(job["k_req"]) + int(job["lead"])
        if self.w is None:
            self.w = W.World(M.robot_spec())
            self.body = PL.Body(M.robot_spec())
        w = self.w
        w.restore(job["snap"])
        for _ in range(int(job["lead"])):
            w.step()
        got = ACT.lower(w, self.body, job["act"], np.random.default_rng(job["seed"]))
        got["k_effect"] = k0
        if got.get("info") is not None:
            got["info"]["plan_s"] = round(time.monotonic() - t0, 2)
        return got


class JointLayer:
    """The joint layer (Engineer; 10-30 "nothing given"): plan rows for any of the robot's 29 joints (groups legs,
    waist, arms), toss, none, at the next control step (no planning on the platform's side; your program's computing
    time counts). No walking policy, walking service or hold service: walk, walk_to and release are not commands here."""
    level = "low"
    worker = None
    delay_steps = 0

    def schema(self, match, seat):
        return LOW_SCHEMA

    def snapshot(self, seat, cmd, match, ordinal):
        return None

    def prepare(self, job):
        return None

    def parse(self, seat, body, match, ctx):
        if not isinstance(body, dict):
            raise Refused("the action must be a JSON object")
        typ = body.get("type")
        if typ not in LOW_SCHEMA:
            raise Refused(f"unknown action type {typ!r}; one of {sorted(LOW_SCHEMA)}")
        if typ == "none":
            return {"type": "none"}
        if typ == "toss":
            return parse_toss(seat, body, match, 1)
        if typ == "stance":
            return parse_stance(body)
        if typ == "service":
            return parse_service(body)
        groups = body.get("groups")
        if not isinstance(groups, list) or not groups or any(g not in SA.GROUP_WIDTH for g in groups) or \
                len(set(groups)) != len(groups) or groups != sorted(groups, key=list(SA.GROUP_WIDTH).index):
            raise Refused("groups must be a list of distinct names among legs, waist, arms, in that order")
        width = sum(SA.GROUP_WIDTH[g] for g in groups)
        out = {"type": "plan", "groups": groups}
        for key in ("q", "qd", "tau"):
            rows = body.get(key)
            if rows is None:
                if key == "q":
                    raise Refused("q (rows of joint targets) is required")
                continue
            if not isinstance(rows, list) or not rows or len(rows) > SA.MAX_ROWS or \
                    any(not isinstance(r, list) or len(r) != width for r in rows):
                raise Refused(f"{key} must be 1-{SA.MAX_ROWS} rows of {width} numbers ({' + '.join(groups)})")
            arr = np.asarray(rows, float)
            if not np.all(np.isfinite(arr)):
                raise Refused(f"{key} must hold finite numbers")
            out[key] = arr.round(6).tolist()
        if "qd" in out and len(out["qd"]) != len(out["q"]) or "tau" in out and len(out["tau"]) != len(out["q"]):
            raise Refused("qd and tau need as many rows as q")
        for key in ("kp", "kd"):
            v = body.get(key)
            if v is None:
                continue
            if isinstance(v, list):
                if len(v) != width:
                    raise Refused(f"{key} must be one number or {width} numbers (one per joint of the groups)")
                out[key] = [_num({key: x}, key, 0.0) for x in v]      # #417 4': the world refuses only gains beyond
            else:                                                       # the simulator's stability bound
                out[key] = _num(body, key, 0.0)
        return out

    def lower(self, seat, cmd, prepared, match):
        return cmd, {}

    def reply(self, seat, cmd, info, match):
        return info


# ---------------------------------------------------------------------------------------------- images
def camera_lod() -> dict:
    """sport.toml [observation.camera_lod] (core 0.5.4's camera-only simplification, honoured by this sport's own
    views): meshes, plane_grid, msaa (scene.model)."""
    from core import spec as spec_mod
    from core.observe import camera_lod as lod_of
    return lod_of(spec_mod.load(str(HERE / "plugin.py")))


class Views:
    """The players' head-camera images. Request path: 2 cameras x 4 frames; the every-step camera (job layout "row"):
    one frame, its 2 cameras side by side, optionally drawn in 2 processes (procs: pixel-identical)."""

    def __init__(self, court=None, lod=None, procs=1):
        import scene as SC
        self.SC = SC
        self.eyes = {}
        self.lod = camera_lod() if lod is None else dict(lod)
        self.pool = _TilePool(self.lod, procs - 1) if int(procs) > 1 else None

    def eyes_for(self, sc, n):
        if (sc, n) not in self.eyes:
            self.eyes[sc, n] = self.SC.Eyes(C.Court(sc), robots=n, lod=self.lod)
        return self.eyes[sc, n]

    @staticmethod
    def _snap(f):
        return {"qpos": f["qpos"], "sh": f["sh"], "shv": f["shv"], "live": f["live"]}

    def draw(self, job):
        sc = job.get("scale", C.COURT.scale)
        n = 1 if job["snaps"] and len(job["snaps"][0]["qpos"][1]) == 0 else 2   # robot B off the field: one robot
        if job.get("layout") == "row":
            return png(np.hstack(self.row(sc, n, self._snap(job["snaps"][-1]), job["side"])))
        e = self.eyes_for(sc, n)
        cols = [e.frame(self._snap(f), job["side"])[0] for f in job["snaps"]]
        rows = [np.hstack([c[i] for c in cols]) for i in (0, 1)]
        return png(np.vstack(rows))

    def row(self, sc, n, snap, side) -> list:
        k = len(self.SC.CAMS)
        if self.pool is None:
            return self.eyes_for(sc, n).frame(snap, side)[0]
        mine = self.pool.send((sc, n, snap, side), k)
        e = self.eyes_for(sc, n)
        out = {i: e.tile(snap, side, i) for i in mine}
        out.update(self.pool.recv())
        return [out[i] for i in range(k)]

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool = None


def _tile_proc(conn, lod):
    os.dup2(2, 1)
    try:
        v = Views(lod=lod, procs=1)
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
        (sc, n, snap, side), idx = job
        try:
            e = v.eyes_for(sc, n)
            conn.send(("ok", {i: e.tile(snap, side, i) for i in idx}))
        except Exception as exc:  # noqa: BLE001
            conn.send(("error", repr(exc)))


class _TilePool:
    """helpers processes, each with its own Views: camera i of a frame is drawn by process i % (helpers + 1) (this one
    is process 0); they inherit this process's environment (LP_NUM_THREADS), CPU affinity and nice level."""

    def __init__(self, lod, helpers):
        import multiprocessing as mp
        # spawn (a fork of a process that already draws hangs llvmpipe); the child finds _tile_proc in the module
        # "plugin" (the sport's directory is on sys.path: core.episode.load_plugin loads this file as ro_plugin, a
        # name a spawned child cannot import)
        ctx = mp.get_context("spawn")
        target = _tile_proc if _tile_proc.__module__ == "plugin" else __import__("plugin")._tile_proc
        self.helpers, self.busy = [], []
        for _ in range(max(0, int(helpers))):
            a, b = ctx.Pipe()
            p = ctx.Process(target=target, args=(b, lod), daemon=True)
            p.start()
            b.close()
            self.helpers.append((p, a))
        for p, a in self.helpers:
            kind, why = a.recv()
            if kind != "ready":
                self.close()
                raise RuntimeError(f"a tile process failed to start: {why}")

    def send(self, frame, k) -> list:
        m = len(self.helpers) + 1
        self.busy = []
        for j, (p, a) in enumerate(self.helpers, start=1):
            idx = list(range(j, k, m))
            if idx:
                a.send((frame, idx))
                self.busy.append(a)
        return list(range(0, k, m))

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


def png(img: np.ndarray) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(img).save(b, format="PNG", compress_level=1)
    return b.getvalue()


_LOCAL = {}


class _ReplayOpponent:
    """The official opponent's command installation in a world built with replay=True (no program of its own:
    opponent.py is private): the same steps as opponent.install (kept identical). Core 0.5.24 removed the seats'
    replay worlds, its only user; the world option stays for offline tools."""

    @staticmethod
    def install(m, side: int, cmd: dict) -> dict:
        out = {}
        k_eff = int(cmd.get("k_eff", m.k))
        if cmd.get("stroke"):
            for c in ACT.stroke_commands(cmd["stroke"], k_eff):
                why = m.command(side, c)
                if why:
                    out.setdefault("refused", []).append(why)
        if cmd.get("cmd"):
            why = m.command(side, cmd["cmd"])
            if why:
                out.setdefault("refused", []).append(why)
        if cmd.get("toss"):
            pos, rel = cmd["toss"]
            m.pending_toss[side] = (k_eff + int(rel), pos)
        return out


class BadmintonG1Sport:
    name = "badminton_g1"
    protocol = "realtime"
    revision = REVISION
    source_dirs = [str(HERE)]
    workers = ("plan", "render")

    def build(self, cfg):
        return BadmintonG1(cfg)

    def action_layer(self, level):
        level = {"skill": "high", "joint": "low"}.get(level, level)
        return SkillLayer(act_lead(None)) if level == "high" else JointLayer()

    def worker_init(self, kind, seat, cfg):
        if kind == "plan":
            return PlanCtx()
        from core import taskspec
        return Views(procs=int(taskspec.setting("RO_CAMERA_PROCS") or 1))   # sport.toml render_procs

    def worker_call(self, obj, kind, job):
        if kind == "plan":
            if job.get("none"):
                return {"k_effect": int(job["k_req"]) + int(job["lead"]), "status": "ok"}
            return (obj or _LOCAL.setdefault("plan", PlanCtx())).plan(job)
        if obj is None:
            obj = _LOCAL.setdefault("views", Views())
        return {"png": obj.draw(job)}

    def scene(self, cfg):
        from renderers.base import Scene
        import scene as SC
        none = ((cfg.params or {}).get("practice") or {}).get("opponent") == "none"   # robot B off the field
        return Scene(xml=SC.scene_xml(court_of(cfg), robots=1 if none else 2))

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "idle": bp.Idle}

    # the practice world (core/practice.py): opponents none (the shuttle machine), practice_player (the practice player, its own
    # container: sport.toml [devworld.practice_player]) and self (format duel); the world seed 1 000 000 + the practice seed
    def practice_config(self, cfg, seat, opponent, seed, scene, first=None):
        import dataclasses
        from core.practice import SEED_BASE
        if type(seed) is not int or seed < 0:
            raise Refused("seed must be a non-negative integer")
        base = dict(seed=SEED_BASE + int(seed), level=None)
        if opponent in (None, "none"):
            params = dict(cfg.params or {}, practice={"opponent": "none"})
            if scene:                                # /new's scene: the same as /set (queued scenes)
                params["machine"] = dict((cfg.params or {}).get("machine") or {}, scenes=scene, balls=10 ** 6)
            return dataclasses.replace(cfg, seats=(seat,), first=None, **base, params=params)
        if opponent == "practice_player":                   # the duel's world: you on your seat, the partner on the other robot
            seats = ("A", "B")
            mine = seat if seat in seats else "A"
            other = "B" if mine == "A" else "A"
            # who serves first: /new's "first" (you / opponent / A / B), else by the practice seed: you
            # on even seeds, the practice player on odd ones (with you always first, a seat that wins on its serve
            # never received in practice)
            if first in (None, ""):
                f = mine if int(seed) % 2 == 0 else other
            elif first in ("you", mine):
                f = mine
            elif first in ("opponent", other):
                f = other
            else:
                raise Refused("first must be you, opponent, A or B")
            return dataclasses.replace(cfg, seats=seats, first=f, **base,
                                       params=dict(cfg.params or {}, practice={"opponent": "practice_player", "seat": mine}))
        if opponent == "self" and len(cfg.seats) > 1:
            return dataclasses.replace(cfg, **{k: v for k, v in base.items() if k != "level"})
        raise Refused("practice opponents here: none (the shuttle machine), practice_player (the practice player)"
                      f"{' and self' if len(cfg.seats) > 1 else ''}")

    def practice_set(self, m, seat, body):
        """/set: queue receive scenes for the shuttle machine (opponent none): the opponent's serve of
        a kind (high, flick, drive, short) to your service court or a landing you choose, or any shuttle state
        (a mid-rally shot), with your robot at a stance. One scene per point, in order; a scene set while a point
        waits for its feed starts that point. The reply holds no shuttle state."""
        mc = getattr(m, "machine", None)
        if mc is None:
            raise Refused("/set queues scenes for the shuttle machine: only in a practice world with opponent none", 409)
        n = mc.load(body if isinstance(body, dict) else {})
        g = m.g
        if n:                                    # a scene drill: no game end (11 points) or point guard; the world
            g.balls_cap = 10 ** 6                # runs until you close it (the machine's own feeds after the queue)
        if mc.cur is None and mc.scenes and g.leg.get("state") == "held" and not g.done:
            mc.cur = mc.scenes.pop(0)            # the waiting point plays the first scene
            mc._stage(g)
        return {"ok": True, "queued": n, "waiting": len(mc.scenes) + (mc.cur is not None)}

    def practice_seats(self, cfg_p, seat):
        pr = (cfg_p.params or {}).get("practice") or {}
        if pr.get("opponent") == "practice_player":
            return (pr.get("seat") or seat,)
        return tuple(cfg_p.seats)

    def practice_truth(self, m, seat):
        g = m.g
        return {"t_sim": round(g.k * DT, 4), "shuttle": {"pos": list(g.sh.p), "vel": list(g.sh.v), "live": g.sh.live},
                "qpos": [w.data.qpos.tolist() for w in g.worlds], "score": list(g.score),
                "leg": {k: g.leg.get(k) for k in ("point", "state", "server", "turn")}}

    def spec(self, cfg, seat, m):
        rs = M.robot_spec()
        lead = act_lead(cfg.slowdown, cfg.action_level)
        f = 0.5 * 360 / math.tan(math.radians(RB.CAM_FOVY) / 2)
        c = court_of(cfg)
        out = {
            "robot": DECL["spec"]["robot"], "walking": rs["walking"],
            "joints": [{k: j[k] for k in ("name", "range", "speed_rad_s")} for j in rs["joints"]],
            "ready_arms": [float(x) for x in W.World.ready_arms()],
            "court": c.describe(),
            "frame": "your own: x to your right, y towards the opponent, z up; your half y < 0; the robot faces +y",
            "shuttle": {"model": "point mass, gravity 9.81 + quadratic drag: dv/dt = g - K |v| v",
                        "K_per_m": round(C.K_DRAG, 4), "terminal_speed_mps": C.V_TERM, "mass_kg": CT.M_SHUTTLE,
                        "bounce": "none: the rally ends when it reaches the floor"},
            "racket_contact": {"law": DECL["spec"]["racket_contact"], "restitution_centre": CT.E_CENTRE,
                               "restitution_edge_loss": CT.E_EDGE_LOSS, "friction": CT.MU, "radius_m": CT.R_HEAD,
                               "nominal_effective_mass_kg": CT.M_NOMINAL},
            "match": {"win_points": M.WIN_POINTS, "cap_points": M.CAP_POINTS, "max_hits": M.MAX_HITS,
                      "max_points_played": M.MAX_POINTS, "opponent_level": m.level_ if not m.duel else None,
                      "first_server": m.names[m.g.first],
                      "toss": None if m.g.coin is None else {
                          "winner": m.names[m.g.coin["winner"]],
                          "rule": "BWF Law 6: the toss is drawn from the match seed; its winner chooses to serve or "
                                  "receive first with {'type':'service','choice':'serve'|'receive'} before the first "
                                  "point's serve opens (1 s after the start; state.serve.toss: won, choice, "
                                  "choose_until_s); without a choice it serves first. The choice of ends is not offered: "
                                  "the hall's two halves are identical"}},
            "serve": {"spot_right_court_xy": c.spot(True).tolist(), "spot_left_court_xy": c.spot(False).tolist(),
                      "feet_tolerance_m": {"horizontal": M.FOOT_TOL, "sole_contact": M.FOOT_CONTACT,
                                           "judged_on": "the heel and toe points under each sole: at least one on "
                                                        "the court, every one on the court within the horizontal "
                                                        "tolerance of its place (Law 9.1.4)"},
                      "window_s": round(C.SERVE_WINDOW_STEPS * DT, 3), "ready_s": round(C.READY_STEPS * DT, 3),
                      "toss_z_m": list(C.TOSS_Z), "toss_reach_m": C.TOSS_REACH, "toss_height_m": [0.0, C.TOSS_H_MAX],
                      "max_contact_z_m": C.SERVE_MAX_Z},
            "cameras": [{"name": name, "width": 480, "height": 360, "tile_px": [480, 360], "fovy_deg": RB.CAM_FOVY,
                         "focal_px": round(f, 2), "principal_point_px": [240, 180], "baseline_m": 0.05,
                         "tilt_up_deg": round(-math.degrees(RB.HEAD_PITCH), 1), "image_right": "forward x up",
                         "mount": "the G1's head (fixed to the torso)",
                         "poses": "per frame in observation.view_cameras: pos, forward, up (your frame)"}
                        for name in ("head_left", "head_right")],
            "image": ("1 row: head_left (left), head_right (right), one camera frame (the every-step camera, "
                      "latency_steps old); tile 480 x 360" if getattr(m, "camera_model", "request") == "stream" else
                      "2 rows (head_left, head_right) x 4 columns (frames 60 ms apart, oldest left); tile 480 x 360"),
        }
        if cfg.action_level == "low":
            out["joint_layer"] = SA.low_describe()
        else:
            out["act"] = {"lead_steps": lead, "lead_game_s": round(lead * DT, 4), "T_max_s": SA.T_MAX_S,
                          "rule": f"an act (and move, toss, none) takes effect {lead} control steps after the step at "
                                  "which it arrives (the stroke is planned meanwhile); t counts from the effect step"}
            out["skill_contract"] = {"act": SA.ACT.describe(), "toss": SA.TOSS.describe(), "move": SA.MOVE.describe()}
        return out


SPORT = BadmintonG1Sport()
