"""athletics: the straight sprints for humanoid robots (docs/ARCHITECTURE.md §2, §4, §7). Two events on one world
(track.World), chosen by the format: `100m` / `110mh` (one seat alone against the success line) and `100m-duel` /
`110mh-duel` (two seats in lanes 4 and 5). A single meeting is three attempts (races; the mean time counts, a failed race at its time limit), a duel meeting three races; each race is
one unit, reviewed by every seat.

Robot: the robot library's Unitree G1 (bodies/unitree_g1, 29 joints, real limits) through the library's joint-group
arbiter (bodies/control/arbiter.py). Two action levels (§6.3; sport.toml [modes]):
  low   Agent as Robotics Engineer: {"type": "plan", "groups": [...], "q": rows of joint targets (10 ms each), ...};
        no walking policy: the gait, the start, steering and the hurdles are the player's own skill
  high  Agent as Athlete (100 m): {"type": "run", "vx", "vy", "wz"}: the platform's running policy (run_policy.py);
        the player sees, reacts to the gun, chooses the speed (above about 4 m/s the robot falls) and keeps its
        lane. Mixed: the player may also send its own `plan` (the low level's command, the same checks) for any
        joint groups at any time (a start posture, a hurdle step): those groups leave the running policy until the
        plan's rows run out or the next `run`, then the policy drives them again. The 110 m hurdles has no high
        level (the platform's run has no hurdle skill: README): there the high level refuses every command but
        withdraw (so the built-in placeholder's meeting ends instead of running each race to its time limit)
Both: {"type": "withdraw"}. The world's commands (Match.apply, the log) are plan / run / withdraw; the low level's
layer admits plan / withdraw (no run: the gait is the player's), the high level's run / plan / withdraw.

The four groups of contract ②:
  world        AthleticsMatch.step() = World.advance() (one 10 ms control step); state_digest() = World.state_sha()
  actions      PlanLayer (low) / RunLayer (high); one act in flight per seat; applied at the next control step
  referee      phase(): each race's end is a unit end reviewed by every seat; resume() places the runners for the next
               race; tiebreaks(): races won -> best time -> best progress -> seeded draw (duel); solo: the mean
               time of the three attempts (a race without a valid finish counts its time limit); a meeting without
               any valid finish: the mean distance covered over the time limit
  observation  observe(): own robot's sensors (joint encoders, motor torques, two IMUs, the joint targets and who
               controls each joint group; no position or linear velocity), the starter's commands, the race clock, own
               referee calls, results of finished races; cameras(): the head camera of the own robot
"""
from __future__ import annotations

import gc
import math
import os
import threading
import tomllib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DECL = tomllib.loads(open(os.path.join(HERE, "sport.toml"), "rb").read().decode())
REVISION = DECL["sport"]["revision"]
SPEC = DECL["spec"]
os.environ.setdefault("LP_NUM_THREADS", "2")       # llvmpipe threads per render worker (the images are the same)

import track as T  # noqa: E402
from core.rng import stream  # noqa: E402
from core.sport import FINISHED, PLAYING, UNIT_OVER, LowLayer, MatchBase, Phase, Refused, check_command  # noqa: E402
from skill_api import RUN as RUN_CONTRACT  # noqa: E402

ROUNDS_SINGLE = tuple(f"race {i}" for i in range(1, 4))   # alone: three attempts, the mean time counts
                                                            # (athletics-9, 2026-10-31: the competition format's
                                                            # single-player event, 3 attempts ranked by their mean; was
                                                            # four races, the best valid time, athletics-8)
ROUNDS_DUEL = ("heat", "semi-final", "final")              # the duel: the first to win two races


def rounds_of(sides) -> tuple:
    return ROUNDS_DUEL if len(sides) == 2 else ROUNDS_SINGLE
RANGE_SLACK = 1e-4                                  # a value this close outside its range is clipped, not refused
BD = T.BODY.decl
LL = BD["lowlevel"]
GROUP_ORDER = ("legs", "waist", "arms")
MAX_ROWS = int(LL["max_rows"])


def event_of(fmt: str) -> str:
    ev = fmt.split("-")[0]
    if ev not in T.EVENTS:
        raise ValueError(f"unknown event format {fmt!r}")
    return ev


def _limits():
    """Joint ranges, speed limits, torque limits and the gains' stability bound in the arbiter's joint order (the
    published copy)."""
    m = T.build_model("100m", (4,))
    r = T.Runner(m, 4, "A")
    a = r.arb
    return dict(lo=a.lo.copy(), hi=a.hi.copy(), speed=a.speed.copy(), tau=a.tau_max.copy(), kp_max=a.kp_max.copy(),
                kd_max=a.kd_max.copy(), walk_kp=a.walk_kp.copy(), walk_kd=a.walk_kd.copy(),
                servo_kp=a.servo_kp.copy(), servo_kd=a.servo_kd.copy(), stand_kp=a.stand_kp.copy(),
                stand_kd=a.stand_kd.copy(), rest=a.rest.copy(), mass=float(m.body_subtreemass[r.rig.base_body]),
                fovy=float(m.cam_fovy[r.cam]))


LIM = _limits()

SCHEMA_LOW = {
    "plan": {
        "groups": {"type": "list", "doc": "the joint groups this plan drives, in order: some of "
                   "[\"legs\", \"waist\", \"arms\"]; the others keep their own plan or hold"},
        "q": {"type": "rows", "max_rows": MAX_ROWS, "unit": "rad",
              "doc": f"1..{MAX_ROWS} rows of joint position targets, one per 10 ms control step from the step the "
                     "plan takes effect, each row the groups' joints side by side in `joints` order (legs 12, "
                     "waist 3, arms 14); within each joint's range; row to row and from the group's current target "
                     "within the joint's speed limit x 10 ms; when the rows run out the last row is held"},
        "qd": {"type": "rows", "max_rows": MAX_ROWS, "unit": "rad / s",
               "doc": "optional joint velocity targets, q's shape (default 0)"},
        "tau": {"type": "rows", "max_rows": MAX_ROWS, "unit": "N m",
                "doc": "optional feed-forward torques, q's shape (default 0; a planned group gets no gravity "
                       "compensation from the platform)"},
        "kp": {"type": "vector", "unit": "N m / rad", "doc": "optional position gains, one per column (default: "
                                                             "`default_kp`; any >= 0, above `kp_max`, the "
                                                             "simulator's stability bound, clipped to it)"},
        "kd": {"type": "vector", "unit": "N m s / rad", "doc": "optional velocity gains, one per column (default: "
                                                               "`default_kd`; any >= 0, above `kd_max`, the "
                                                               "simulator's stability bound, clipped to it; "
                                                               "null in `kd_max`: no bound)"},
    },
    "withdraw": {},
}
SCHEMA_RUN = {**RUN_CONTRACT.request_schema(), "withdraw": {}}    # the skill API's request = the high level's act
SCHEMA_HIGH = {**SCHEMA_RUN, "plan": SCHEMA_LOW["plan"]}           # + the player's own plans (taking groups over)


def _num(name, x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise Refused(f"{name} must be a finite number")
    return float(x)


def validate_plan(body) -> dict:
    """A plan -> the clean command (shapes, finiteness, ranges and gain caps; the speed and continuity checks are the
    arbiter's at the effect step: a plan that fails them is logged and rejected, changing nothing)."""
    if not isinstance(body, dict):
        raise Refused("the action must be a JSON object")
    kind = body.get("type")
    if kind == "withdraw":
        if set(body) - {"type", "entity"}:
            raise Refused("withdraw takes no fields")
        return {"type": "withdraw"}
    if kind != "plan":
        raise Refused(f"unknown action type {kind!r}; one of ['plan', 'withdraw'] (low level: no run, the gait is "
                      "yours)")
    extra = sorted(set(body) - {"type", "groups", "q", "qd", "tau", "kp", "kd", "entity"})
    if extra:
        raise Refused(f"unknown field(s) {extra} for plan")
    groups = body.get("groups")
    if not isinstance(groups, list) or not groups or any(g not in GROUP_ORDER for g in groups) or \
            len(set(groups)) != len(groups) or list(groups) != sorted(groups, key=GROUP_ORDER.index):
        raise Refused(f"groups must be some of {list(GROUP_ORDER)}, in that order")
    ix = [i for g in groups for i in T.GROUPS[g]]
    n = len(ix)
    q = body.get("q")
    if not isinstance(q, list) or not 1 <= len(q) <= MAX_ROWS:
        raise Refused(f"plan needs q: 1..{MAX_ROWS} rows")
    lo, hi = LIM["lo"][ix], LIM["hi"][ix]
    rows = []
    for r_i, row in enumerate(q):
        if not isinstance(row, list) or len(row) != n:
            raise Refused(f"q[{r_i}] must be a list of {n} numbers (the joints of {groups})")
        out = []
        for c, x in enumerate(row):
            v = _num(f"q[{r_i}][{c}]", x)
            if not lo[c] - RANGE_SLACK <= v <= hi[c] + RANGE_SLACK:      # /spec publishes the ranges to 4 digits
                raise Refused(f"q[{r_i}][{c}] ({T.JOINTS[ix[c]]}) = {v:.4f} outside [{lo[c]:.4f}, {hi[c]:.4f}]")
            out.append(min(max(round(v, 6), float(lo[c])), float(hi[c])))
        rows.append(out)
    cmd = {"type": "plan", "groups": list(groups), "q": rows}
    for k, cap in (("qd", LIM["speed"]), ("tau", LIM["tau"])):
        if k in body:
            M = body[k]
            if not isinstance(M, list) or len(M) != len(rows) or any(not isinstance(r, list) or len(r) != n for r in M):
                raise Refused(f"{k} must have q's shape ({len(rows)} rows of {n})")
            cmd[k] = [[_capped(f"{k}[{i}][{c}]", x, float(cap[ix[c]])) for c, x in enumerate(r)]
                      for i, r in enumerate(M)]
    for k in ("kp", "kd"):
        if k in body:
            v = body[k]
            if not isinstance(v, list) or len(v) != n:
                raise Refused(f"{k} must be a list of {n} numbers (one per column)")
            vals = []                        # #417: any non-negative gain (the real LowCmd); the arbiter clips one
            for c, x in enumerate(v):        # above the simulator's stability bound (kp_max / kd_max) and counts it
                y = _num(f"{k}[{c}]", x)
                if y < -RANGE_SLACK:
                    raise Refused(f"{k}[{c}] ({T.JOINTS[ix[c]]}) must be >= 0")
                vals.append(max(round(y, 4), 0.0))
            cmd[k] = vals
    return cmd


def _capped(name, x, cap):
    v = _num(name, x)
    if abs(v) > cap + RANGE_SLACK:
        raise Refused(f"{name} = {v:g} beyond its limit {cap:g}")
    return min(max(round(v, 6), -cap), cap)


def mujoco_forward(w):
    """The world's derived quantities after a placement (/set): positions, contacts, sensors."""
    import mujoco
    mujoco.mj_forward(w.m, w.d)


def head_camera(m, d, cam_id: int) -> dict:
    pos, R = d.cam_xpos[cam_id], d.cam_xmat[cam_id].reshape(3, 3)       # MuJoCo camera: looks along -z, up = +y
    return {"name": "head", "pos": [float(x) for x in pos], "lookat": [float(x) for x in pos - R[:, 2]],
            "up": [float(x) for x in R[:, 1]], "fovy_deg": LIM["fovy"], "width": T.HEAD_CAM["width"],
            "height": T.HEAD_CAM["height"]}


class AthleticsMatch(MatchBase):
    def __init__(self, cfg):
        self.cfg = cfg
        self.event = event_of(cfg.format)
        self.level = cfg.action_level
        self.sides = cfg.side_list()
        first = cfg.first if cfg.first in self.sides else self.sides[0]
        order = [first] + [s for s in self.sides if s != first]
        lanes = {s: SPEC["lanes"][i] for i, s in enumerate(order)}
        self.rounds = rounds_of(self.sides)
        holds = [round(float(stream(cfg, f"gun/{r}").uniform(*T.GUN_HOLD_S)) / T.CONTROL_DT) * T.CONTROL_DT
                 for r in range(len(self.rounds))]
        self.w = T.World(self.event, lanes, int(cfg.seed), len(self.rounds), holds, self.level)
        if len(self.sides) == 2:                     # race 3's lanes: a draw fixed by the seed (TR 20.4 draws lanes)
            if stream(cfg, "lanes/3").uniform() < 0.5:
                a, b = order
                self.w.lane_plan[2] = {a: lanes[b], b: lanes[a]}
        self.dt = T.CONTROL_DT
        self.forfeited = None
        self._kin, self._kin_lock = None, threading.Lock()
        # x1 (athletics-10): the world built, its objects out of the collector's reach before the match. Python's first
        # full collection (core's reporter freezes the heap only every 10 s) walked them all about 5 s into the match
        # and held the world thread ~20 ms: one observation per match delivered a step late (a cluster node, 11-01)
        gc.collect()
        gc.freeze()

    @property
    def k(self):
        return self.w.k

    # ---------------------------------------------------------------- world
    def step(self):
        n = len(self.w.events)
        self.w.advance()
        return self.w.events[n:]

    def state_digest(self):
        return self.w.state_sha()

    def schema(self, seat):
        return SCHEMA_HIGH if self.level == "high" else SCHEMA_LOW

    def apply(self, seat, cmd):
        w = self.w
        if w.stopped or w.done:
            return {"rejected": "the race is over"}
        return w.command(self.cfg.side_of(seat), cmd)

    # ---------------------------------------------------------------- referee
    def phase(self):
        w = self.w
        if w.done:
            return Phase(FINISHED, reason="match_over")
        if w.stopped:
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats), reason="race_over")
        return Phase(PLAYING)

    def resume(self):
        self.w.resume()

    def unit(self):
        return len(self.w.results)

    def forfeit(self, seat, why):
        self.forfeited = (seat, why)
        return False

    def best_time(self, side):
        ts = [r[side]["time"] for r in self.w.results if r[side]["status"] == "finished"]
        return min(ts) if ts else None

    def best_progress(self, side):
        return max([r[side]["progress_m"] for r in self.w.results if r[side]["status"] != "dq"] or [0.0])

    def attempt_times(self, side):
        """Each race's time in s, in race order (athletics-9, owner 2026-10-31): the valid time, or the race's time limit
        (120 s / 150 s, the worst result) for a race without a valid finish (did not finish within the limit, disqualified,
        false start, withdrew); a race not run (the meeting ended early: a forfeit, the session's end) counts the limit
        too, so the list always has one entry per race and every entry is finite."""
        cap = float(T.EVENTS[self.event]["limit_s"])
        out = [float(r[side]["time"]) if r[side]["status"] == "finished" else cap for r in self.w.results]
        return out + [cap] * (len(self.rounds) - len(out))

    def mean_time(self, side):
        ts = self.attempt_times(side)
        return round(sum(ts) / len(ts), 6)

    def attempt_progress(self, side):
        """Each race's distance covered in m, in race order (athletics-11, the user 2026-11-06): the race distance for a
        valid finish, else the referee's progress_m (the farthest the torso's front got while running; a disqualified
        robot keeps what it covered up to the foul, a false start about nothing), 0 for a race not run."""
        dist = float(T.EVENTS[self.event]["distance"])
        out = [dist if r[side]["status"] == "finished" else min(float(r[side].get("progress_m") or 0.0), dist)
               for r in self.w.results]
        return out + [0.0] * (len(self.rounds) - len(out))

    def mean_progress(self, side):
        ps = self.attempt_progress(side)
        return round(sum(ps) / len(ps), 6)

    def scores(self):
        if len(self.sides) == 1:               # alone: distance / the mean time of the three attempts (m/s, larger is
            s = self.sides[0]                  # better; finite: a race without a valid finish counts its limit)
            ev = T.EVENTS[self.event]
            if self.best_time(s) is not None:
                return {s: round(ev["distance"] / self.mean_time(s), 6)}
            # no valid finish in the meeting: the mean distance covered over the race's time limit, below every
            # finisher's score (a finisher scores at least distance / limit, a non-finisher less than that)
            return {s: round(self.mean_progress(s) / float(ev["limit_s"]), 6)}
        return dict(self.w.race_wins())

    def continuous_score(self):
        """sport.toml [score] `performance`: alone, the race distance / the mean time of the three attempts (a race
        without a valid finish counts its time limit); the duel, the race distance / the best valid time (0 without)."""
        if len(self.sides) == 1:
            return self.scores()
        dist = T.EVENTS[self.event]["distance"]
        best = {s: self.best_time(s) for s in self.sides}
        return {s: 0.0 if t is None else round(dist / t, 6) for s, t in best.items()}

    def tiebreaks(self):
        if len(self.sides) == 1:
            return []
        a, b = self.sides

        def more(f, better):
            def rule(m):
                x, y = f(m, a), f(m, b)
                if x == y:
                    return None
                if x is None or y is None:
                    return a if y is None else b
                return a if better(x, y) else b
            return rule

        def draw(m):
            return a if stream(m.cfg, "draw").uniform() < 0.5 else b
        return [("races", more(lambda m, s: m.w.race_wins()[s], lambda x, y: x > y)),
                ("best_time", more(lambda m, s: m.best_time(s), lambda x, y: x < y)),
                ("progress", more(lambda m, s: m.best_progress(s), lambda x, y: x > y)),
                ("draw", draw)]

    # ---------------------------------------------------------------- observation
    def who(self, me, side):
        return "you" if side == me else "opponent"

    def observe(self, seat, query=None):
        w, me = self.w, self.cfg.side_of(seat)
        self._check_query(query)
        r = w.runner(me)
        st = r.st
        mine = {"status": st["status"], "time": st["time"], "reason": st["reason"],
                "hurdles_down": len(st["knocked"])}
        clock = w.clock()
        if w.stopped or w.done:
            clock = None
        robot = w.body_state(me)
        pr = (getattr(self.cfg, "params", None) or {}).get("practice") or {}
        if pr.get("opponent") == PP_NAME and seat != pr.get("seat"):
            # practice worlds only: the practice player's robot (a lane you do not run) reads its own true place
            # (declared, sport.toml [devworld.practice_player] truth_state); your seat's observation never does
            robot["practice_truth"] = practice_truth(w, me)
        return {"event": self.event, "race": w.race + 1, "races": len(self.rounds), "round": self.rounds[w.race],
                "lane": r.lane, "race_phase": w.command_phase(), "clock_s": None if clock is None else round(clock, 3),
                "race_t_s": round(w.race_t(), 3), "you": mine, "robot": robot,
                "events": self.events_for(me), "results": self.results_for(me)}

    def _check_query(self, query):
        if query is None:
            return
        bad = sorted(set(query) - {"images"})
        if bad or not isinstance(query.get("images", True), bool):
            raise Refused('query: {"images": true|false} only')

    def events_for(self, me):
        """The current race's referee events a runner perceives: the starter's commands and its own calls (finish,
        disqualification, down / up, its hurdles knocked down); not the opponent's."""
        w = self.w
        own = ("finish", "disqualified", "dnf", "down", "up", "hurdle_down")
        out = []
        for e in w.events:
            if e["race"] != w.race + 1:
                continue
            if e["ev"] in ("on_your_marks", "set", "gun"):
                out.append({"ev": e["ev"], "t": e["t"]})
            elif e["ev"] in own and e.get("side") == me:
                out.append({k: v for k, v in e.items() if k not in ("side", "k", "race")})
        return out[-30:]

    def results_for(self, me):
        out = []
        for i, res in enumerate(self.w.results):
            order = self.w.race_order(res)
            out.append({"race": i + 1, "round": self.rounds[i],
                        "places": [self.who(me, s) for s in order],
                        **{self.who(me, s): dict(v) for s, v in res.items()}})
        return out

    def cameras(self, seat, query=None):
        import mujoco
        self._check_query(query)
        if query is not None and query.get("images") is False:
            return []
        w = self.w
        with self._kin_lock:                         # /spec reads the cameras without the core's world lock
            if self._kin is None:
                self._kin = mujoco.MjData(w.m)
            d = self._kin
            d.qpos[:] = w.d.qpos
            mujoco.mj_kinematics(w.m, d)
            mujoco.mj_camlight(w.m, d)
            return [head_camera(w.m, d, w.runner(self.cfg.side_of(seat)).cam)]

    def render_state(self):
        return {"qpos": [float(x) for x in self.w.d.qpos]}

    def broadcast_frame(self):
        w = self.w
        return {"q": [round(float(x), 4) for x in w.d.qpos], "race": w.race + 1, "phase": w.command_phase(),
                "clock": None if w.clock() is None else round(w.clock(), 2)}

    def final_fields(self):
        w = self.w
        return {"event": self.event, "action_level": self.level, "rounds": list(self.rounds[:len(w.results)]),
                "results": w.results, "lane_plan": w.lane_plan,
                "race_wins": w.race_wins() if len(self.sides) == 2 else None,
                "best_time": {s: self.best_time(s) for s in self.sides},
                "best_progress_m": {s: self.best_progress(s) for s in self.sides},
                "attempt_times_s": ({s: self.attempt_times(s) for s in self.sides} if len(self.sides) == 1 else None),
                "mean_time_s": ({s: self.mean_time(s) for s in self.sides} if len(self.sides) == 1 else None),
                "countback_s": ({s: sorted(self.attempt_times(s)) for s in self.sides}     # equal means: the better
                                if len(self.sides) == 1 else None),                         # best, then second-best
                "attempt_progress_m": ({s: self.attempt_progress(s) for s in self.sides}   # no finish: the mean of
                                       if len(self.sides) == 1 else None),                # these over the limit
                "countback_progress_m": ({s: sorted(self.attempt_progress(s), reverse=True) for s in self.sides}
                                         if len(self.sides) == 1 else None),
                "world_revision": T.REVISION,
                "owner_switches": {r.side: r.arb.switches() for r in w.runners.values()},
                "forfeit": None if not self.forfeited else {"seat": self.forfeited[0], "why": self.forfeited[1]}}


class PlanLayer(LowLayer):
    """Low level (Agent as Robotics Engineer): plans of joint targets for the joint groups (the arbiter's `plan`)."""

    def __init__(self):
        super().__init__(lambda seat, body, match, ctx: validate_plan(body))

    def schema(self, match, seat):
        return SCHEMA_LOW


class RunLayer(LowLayer):
    """High level (Agent as Athlete): the skill API's `run` (skill_api.py), executed by the platform's running policy
    in the world (run_policy.py; the world applies and logs the command, as soccer's walk), and the player's own
    `plan` for any joint groups (validate_plan: the low level's checks), which takes them over from the run."""
    level = "high"

    def __init__(self):
        super().__init__(self._parse)

    @staticmethod
    def _parse(seat, body, match, ctx):
        if match.event != "100m":
            if isinstance(body, dict) and body.get("type") == "withdraw":
                return check_command(SCHEMA_RUN, body)   # leaving the race: so a meeting at this level can end
            raise Refused("the high level has no hurdle skill: the 110 m hurdles is offered at the low level only")
        if isinstance(body, dict) and body.get("type") == "plan":
            return validate_plan(body)                 # the player's own plan: the low level's checks
        return check_command(SCHEMA_RUN, body)

    def schema(self, match, seat):
        return SCHEMA_HIGH


PP_NAME = "practice_player"                         # sport.toml [devworld.practice_player] (core/practice_player.py)
PRACTICE_SEED0 = 1_000_000                          # a practice world plays the world seed 1 000 000 + S (core/practice.py)
PRACTICE_SEEDS = 1_000_000
PASS_M = 0.45                                       # a hurdle stays the next one until the pelvis is this far past it


def practice_truth(w, side) -> dict:
    """The practice player's declared truth (practice worlds only, its own robot only): the pelvis's true place along
    the track and from its lane's centre line (left +), and the next standing hurdle of its lane (the distance from
    the pelvis to its near face; a hurdle stays the next one until the pelvis is PASS_M past it, a knocked one is
    skipped; None: no hurdle ahead)."""
    r = w.runner(side)
    x, y = float(w.d.qpos[r.rq]), float(w.d.qpos[r.rq + 1])
    nxt = None
    for i, h in enumerate(w.hurdles[r.lane]):
        if h["x"] - x > -PASS_M and i not in r.st["knocked"] and abs(float(w.d.qpos[h["q"]])) < 0.3:
            nxt = round(h["x"] - x, 4)
            break
    return {"x_m": round(x, 4), "lane_offset_m": round(y - r.y0, 4), "next_hurdle_m": nxt}


def duel_format(fmt: str) -> str:
    """The format of the same event with two lanes (100m -> 100m-duel, 100m-practice -> 100m-duel-practice)."""
    ev = event_of(fmt)
    return f"{ev}-duel" + ("-practice" if fmt.endswith("-practice") else "")


def solo_format(fmt: str) -> str:
    """The format of the same event alone (100m-duel -> 100m, 100m-duel-practice -> 100m-practice)."""
    ev = event_of(fmt)
    return ev + ("-practice" if fmt.endswith("-practice") else "")


class Athletics:
    name, protocol, revision, source_dirs, workers = "athletics", "realtime", REVISION, [HERE], ("render",)

    def build(self, cfg):
        return AthleticsMatch(cfg)

    def action_layer(self, level):
        if level == "high":
            return RunLayer()
        if level == "low":
            return PlanLayer()
        raise ValueError(f"unknown action level {level!r}")

    def scene(self, cfg):
        from renderers.base import Scene
        ev = event_of(cfg.format)
        lanes = tuple(sorted(SPEC["lanes"][:len(cfg.side_list())]))
        return Scene(xml=T.camera_scene_xml(ev, lanes))   # the static scenery merged for drawing (athletics-10)

    def spec(self, cfg, seat, m):
        ev = T.EVENTS[m.event]
        me = cfg.side_of(seat)
        r4 = lambda a: [round(float(x), 4) for x in a]  # noqa: E731
        out = {
            "event": m.event, "event_title": ev["title"], "distance_m": ev["distance"],
            "hurdles_m": ev["hurdles"], "hurdle_height_m": T.HURDLE_H, "race_time_limit_s": ev["limit_s"],
            "races": list(m.rounds), "your_lanes": [p[me] for p in m.w.lane_plan],
            "opponent": "another player in the next lane" if len(m.sides) == 2 else None,
            "robot": {"name": "Unitree G1 (29 DOF)", "library": f"bodies/unitree_g1 revision {T.BODY.revision}",
                      "mass_kg": round(LIM["mass"], 2), "height_m": BD["body"]["height_m"],
                      "joints": T.JOINTS, "groups": {g: T.GROUPS[g] for g in GROUP_ORDER},
                      "joint_range_rad": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(LIM["lo"], LIM["hi"])],
                      "speed_limit_rad_s": r4(LIM["speed"]), "torque_limit_nm": r4(LIM["tau"]),
                      "motors": "every joint's torque goes through Unitree's actuator torque-speed curve (body.toml "
                                "[motors]) and its torque limit",
                      "stand_q": r4(LIM["rest"]),
                      "before_the_gun": "each robot stands on the stand gains (legs kp " + str(BD["lowlevel"]["handover"]
                                        ["stand_kp"]) + ", gravity support) until its first command"},
            "control": {"control_dt_s": T.CONTROL_DT, "physics_dt_s": T.PHYS_DT},
            "camera": {"name": "head", "tile_px": [T.HEAD_CAM["width"], T.HEAD_CAM["height"]],
                       "fovy_deg": round(LIM["fovy"], 2), "pitch_down_rad": T.HEAD_PITCH_RAD,
                       "mount": "the G1's head camera (head_left: 8 cm ahead of and 39 cm above torso_link, 2.5 cm to "
                                "the left), fixed to the torso (after the waist joints)"},
            "cameras": [{"name": "head", "width": T.HEAD_CAM["width"], "height": T.HEAD_CAM["height"],
                         "fovy_deg": round(LIM["fovy"], 2)}],    # the seat's cameras (framework/task/facts.py)
        }
        plan_info = {
            "row_dt_s": float(LL["row_dt_s"]), "max_rows": MAX_ROWS,
            "law": "every 1 ms: tau = kp (q_row - q) + kd (qd_row - qd) + tau_row through the motor curves; each "
                   "row held for its 10 ms step; the last row held when the rows run out",
            "checks": "rows within the joint ranges (HTTP 400 otherwise); row to row and from the group's current "
                      "target (robot.q_target) within speed limit x 10 ms (else the plan is rejected at its "
                      "effect step: logged, nothing changes)",
            "default_kp": r4(np.r_[LIM["walk_kp"], LIM["servo_kp"][12:]]),
            "default_kd": r4(np.r_[LIM["walk_kd"], LIM["servo_kd"][12:]]),
            # implicit PD (g1-7): no kd bound, kd_max = inf in the arbiter; JSON has no inf (the skill evaluator's
            # context and strict JSON clients refuse it), so a joint without a bound shows null
            "kp_max": r4(LIM["kp_max"]), "kd_max": [None if not np.isfinite(x) else round(float(x), 4) for x in LIM["kd_max"]],
            "gravity": "a group that is not planned holds its target with gravity compensation; a planned group "
                       "gets none (send tau)"}
        plan_act = ('{"type": "plan", "groups": ["legs", "waist", "arms"] (any of them, in order), "q": [[...], '
                    '...] (rows of joint targets, 10 ms each), "qd", "tau" (optional, q\'s shape), "kp", "kd" '
                    '(optional, one per column)}')
        if m.level == "high":
            out["act"] = ('{"type": "run", "vx": m/s, "vy": m/s, "wz": rad/s} (the running policy\'s velocity '
                          'command in the robot frame, held until the next; 0 <= vx <= 5, |vy| <= 0.12, |wz| <= 0.5) | '
                          + plan_act + ' (your own joint targets: these groups leave the running policy until the '
                          'rows run out or your next run) | {"type": "withdraw"} (leave this race: did not finish); '
                          f'one act in flight; at most one of your plans per {LL["min_plan_interval_steps"]} control '
                          'steps')
            out["skill_contract"] = RUN_CONTRACT.describe()
            out["running"] = {
                "policy": "a G1 running policy (C1801SYQ/g1_running, Apache-2.0: sport policy/NOTICE.md), 50 Hz, all 29 "
                          "joints, from the robot's own sensors; its targets go through the same plan interface and "
                          "limits as a low-level player's",
                "command": "rate-limited: the forward command changes at most 1.5 m/s per second, sideways 0.5, turn 1.0",
                "start": "the first run command starts the policy from the stand at once",
                "measured": "100 m in 27.1 s at vx 4.0, 30.2 s at 3.5, 34.5 s at 3.0 (heading held); at 5.1 the robot "
                            "falls within about 5 s; without steering it drifts out of its lane: keep it from the camera"}
            out["takeover"] = {
                "what": "your own plan for some joint groups replaces the running policy on those groups only (the "
                        "policy keeps stepping and drives the rest); for example a start posture, or the legs over a "
                        "hurdle while the policy keeps the arms and waist",
                "back": "a taken group goes back to the running policy when your plan's rows have run out (at the "
                        "policy's next 20 ms step, continuing from your last row) or at once with your next run",
                "see": "robot.control: who drives each group now (run, player, stand); robot.plans: your plans' "
                       "progress; the running policy starts from your targets (its plans obey the same speed limits)",
                "plan": plan_info}
        else:
            out["act"] = ('{"type": "plan", "groups": ["legs", "waist", "arms"] (any of them, in order), "q": [[...], '
                          '...] (rows of joint targets, 10 ms each), "qd", "tau" (optional, q\'s shape), "kp", "kd" '
                          '(optional, one per column)} | {"type": "withdraw"}; one act in flight; at most one plan '
                          f'per {LL["min_plan_interval_steps"]} control steps')
            out["plan"] = {**plan_info,
                           "no_walking_policy": "the low level has no walking or running controller: the gait is yours"}
            out["robot_model"] = ("/opt/robot/g1_robot_only.xml (+ meshes/): the robot alone on a flat floor with the "
                                  "match's physics options, motors taking joint torques, its IMU sensors and head camera")
            lo = DECL["modes"]["low"]
            out["skill_contract"] = RUN_CONTRACT.describe(lo["deliverable"])
            out["toolkit"] = {"manifest": lo["toolkit_path"], "practice_requests": lo["cases"]["practice_path"],
                              "tools": lo["tools"], "forbidden": lo["forbidden"]}
        return out

    # ------------------------------------------------------------------ the practice world (D1, core/practice.py)
    def practice_config(self, cfg, seat, opponent, seed, scene):
        """The practice world of an athletics task: the match's world (the same track, robot, physics, starter,
        referee and head camera) with the world seed 1 000 000 + S, S in [0, 1 000 000) (never a match seed). Opponents
        (sport.toml [devworld] opponents), whatever the task's format:

          none            your robot alone in lane 4: the event's single meeting (three races, each from the start)
          practice_player the event's duel (lanes 4 and 5, three races): you on your seat, the practice player
                          (sport.toml [devworld.practice_player], its own container: our strongest program of that event
                          and level) in the other lane; scene {"first": "you" | "opponent"}: who runs in lane 4 in race 1
                          (default you)
          self            the event's duel with both robots yours

        In a time trial (100m, 110mh) the practice player is a runner in the next lane to measure yourself against: the
        meeting's result is its own (the duel's race wins) and counts for nothing."""
        if opponent in (None, "none"):
            kind = "none"
        elif opponent in (PP_NAME, "self"):
            kind = opponent
        else:
            raise Refused(f"athletics practice opponents: none, {PP_NAME} and self")
        if type(seed) is not int or not 0 <= seed < PRACTICE_SEEDS:
            raise Refused(f"seed must be an integer in [0, {PRACTICE_SEEDS})")
        scene = dict(scene or {})
        allowed = {"first"} if kind != "none" else set()
        bad = sorted(set(scene) - allowed)
        if bad:
            raise Refused(f"scene: unknown keys {bad}" + (f" (only {', '.join(sorted(allowed))})" if allowed else
                                                          " (opponent none takes no scene)"))
        from dataclasses import replace
        me = seat if seat in ("A", "B") else "A"
        params = {k: v for k, v in (cfg.params or {}).items() if k != "practice"}
        if kind == "none":
            return replace(cfg, format=solo_format(cfg.format), seats=(me,), sides=None, first=me, level=None,
                           seed=PRACTICE_SEED0 + seed, params={**params, "practice": {"opponent": kind, "seat": me}})
        other = "B" if me == "A" else "A"
        first = scene.get("first", "you")
        if first not in ("you", "opponent"):
            raise Refused("scene first must be you or opponent")
        return replace(cfg, format=duel_format(cfg.format), seats=("A", "B"), sides=None,
                       first=me if first == "you" else other, level=None, seed=PRACTICE_SEED0 + seed,
                       params={**params, "practice": {"opponent": kind, "seat": me}})

    def practice_seats(self, cfg_practice, seat):
        """The robots the practising seat runs: its own; opponent self both."""
        pr = (cfg_practice.params or {}).get("practice") or {}
        if pr.get("opponent") == "self":
            return tuple(cfg_practice.seats)
        return (pr.get("seat") or cfg_practice.seats[0],)

    def practice_scene(self, match, seat, scene):
        """/new scene: already applied by practice_config (lane 4 in race 1 is part of the world's config)."""
        return None

    def practice_set(self, match, seat, body):
        """/set {"x": X} (optional "seat": a robot of yours, opponent self): your robot standing (the stand pose on the
        stand gains, at rest) in its lane with its pelvis at X m from the start line (-0.5 <= X <= the distance - 5),
        facing the finish, in the race under way; the hurdles behind it count as passed, its race status is reset
        (running after the gun, else waiting for it), its run command and its plans cleared. {"gun": "now"}: the gun
        fires at the next control step (any robot that moved since "set" is not a false start in practice). For
        example a hurdle clearance from 5 m before hurdle 3: {"x": 27.36 - 5, "gun": "now"} (110 m hurdles: hurdle k at
        13.72 + 9.14 (k - 1) m)."""
        if not isinstance(body, dict):
            raise Refused("/set takes a JSON object")
        bad = sorted(set(body) - {"x", "gun", "seat"})
        if bad:
            raise Refused(f"/set: unknown keys {bad} (x, gun, seat)")
        w = match.w
        if w.stopped or w.done:
            raise Refused("the race is over: /set works while a race is under way", 409)
        pr = (match.cfg.params or {}).get("practice") or {}
        mine = tuple(match.cfg.seats) if pr.get("opponent") == "self" else (pr.get("seat") or seat,)
        who = body.get("seat", mine[0])
        if who not in mine:
            raise Refused(f"seat must be one of yours: {list(mine)}")
        dist = float(w.ev["distance"])
        if "x" in body:
            x = body["x"]
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or \
                    not -0.5 <= float(x) <= dist - 5.0:
                raise Refused(f"x must be a number in [-0.5, {dist - 5.0:g}] (m from the start line)")
            r = w.runner(match.cfg.side_of(who))
            w._place(r, float(x))
            r.runp.reset()
            r.run_cmd, r.run_rejected, r.takeover = None, 0, []
            r.last_plan = {"run": -10 ** 9, "player": -10 ** 9}
            mujoco_forward(w)
            r.st.update(status="running" if w.k >= w.gun_k else "marks", time=None, reason=None, down_since=None,
                        start_move=w.k if w.k >= w.set_k else None, finish_k=None,
                        cleared=sum(1 for h in w.hurdles[r.lane] if float(x) > h["x"] + T.BAR["depth"]),
                        front=w.torso_front(r))
            r.st["progress"] = max(0.0, min(r.st["front"], dist))
            w.event("practice_set", side=r.side, x=round(float(x), 3))
        if "gun" in body:
            if body["gun"] != "now":
                raise Refused('gun must be "now"')
            if w.k < w.gun_k:
                w.gun_k = w.k + 1
                w.set_k = min(w.set_k, w.k)
                for r in w.runners.values():
                    r.st["start_move"] = w.k if r.st["start_move"] is None else r.st["start_move"]
        return {"ok": True}

    def practice_truth(self, match, seat):
        """Package 1 (/truth): your robots' true place (practice_truth's fields) and the race state."""
        w = match.w
        return {"robots": {s: practice_truth(w, match.cfg.side_of(s)) for s in match.cfg.seats},
                "race": w.race + 1, "race_phase": w.command_phase()}

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "stand": bp.Stand, "random": bp.Random}


SPORT = Athletics()
