"""The platform's side of format match (robot B): a G1 driven through the same joint interface as a player's, by a
program that plans OFF the world thread (core 0.4.1: Match.platform_commands). PLACEHOLDER: at every level the
scripted baseline of lowlevel/baseline/g1bot.py (FALCON walking + an IK swing, true state), not the planned peer
opponents L1-L3 (which need the trained whole-body controller; the research plan section 4).

Every EVERY control steps the world thread takes a snapshot of what the bot reads (its own robot, the ball's true
state: a declared privilege of the placeholder, sport.toml [[asymmetry]] TG1P1; the referee's serve and point) and
queues a job; a worker thread runs the bot on the snapshots in order; each job's commands take effect at the snapshot's
step + D + L (the seat's timing, core/parity.py seat_timing: as a player's act) and carry their decision step
(`decided_step`, `info_steps`: core 0.4.7, so the Host holds and measures them like a seat's acts). platform_commands(k, wait) hands the Host the commands due at k: wait=True (no wall
clock: core/local.py) waits for them, so the match is a function of its inputs; wait=False (real time) returns those
ready and names a late one's late_steps. A replay never plans (`planning` stays False): it applies the recorded
command rows.
"""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import g1world as GW
from g1world import CONTROL_DT, own

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "lowlevel" / "baseline"

EVERY = 2                    # the bot's loop: 50 Hz of game time
DELAY = 1                    # the default D + L (sport.toml [timing]); the match passes the seat's (core/parity.py)
LEVELS = (1, 2, 3)           # placeholder: the same bot at every level (it reads its level, changes nothing yet)


def snapshot(g, side) -> dict:
    """What the bot reads at this step (own frame): its robot, the ball's true state (the placeholder's privilege),
    the referee's serve and point. Plain data (a copy): the worker never touches the world."""
    o = GW.OTHER[side]
    rs, sv = g.rs, g.rs["sv"]
    R = g.W.robots[side]
    st = R.state(g.d)
    p, v, w = g.W.ball()
    rob = {k: (np.asarray(x, float).tolist() if isinstance(x, np.ndarray) else x) for k, x in st.items()}
    rob.update(fallen=R.fallen, blocked=R.blocked() is not None, legs=R.arb.owner["legs"])
    import referee as RF
    role = "server" if rs["server"] == side else "receiver"
    return {"k": int(g.k), "point": int(rs["point"]), "role": role, "spot": list(RF.spot(role, rs["half"])),
            "half": rs["half"], "score": {"you": g.score[side], "opponent": g.score[o]},
            "serve_phase": bool(rs["serve_phase"]), "state": rs["state"],
            "serve": {"phase": sv["phase"], "open_k": int(sv["open_k"]), "deadline_k": int(sv["deadline_k"]),
                      "serve_no": int(rs["serve_no"]), "struck": sv["struck"] is not None,
                      "toss": None if sv["toss"] is None else {"pos": list(sv["toss"]["pos"]),
                                                               "height": sv["toss"]["height"],
                                                               "projected_k": int(sv["toss"]["projected_k"])}},
            "expect": "you" if rs["expect"] == side else "opponent",
            "last_hitter": None if rs["last_hitter"] is None else ("you" if rs["last_hitter"] == side else "opponent"),
            "ball_id": int(rs["ball_id"]), "played_k": int(rs["played_k"]),
            "ball": {"p": own(side, p).tolist(), "v": own(side, v).tolist(), "w": own(side, w).tolist(),
                     "mode": g.W.b_mode, "k": int(g.k)},
            "robot": rob}


class PlatformSide:
    def __init__(self, game, side: str, level: int, seed: int, lead: int = DELAY):
        if int(level) not in LEVELS:
            raise ValueError(f"opponent level {level} not in {list(LEVELS)}")
        self.g, self.side, self.level, self.seed = game, side, int(level), int(seed)
        self.lead = int(lead)                # the seat's D + L: a decision at k takes effect at k + lead
        self.jobs: list[dict] = []
        self.n_jobs = 0
        self.planning = False
        self.pool = None
        self.bot = None
        self.timing = {"installed": 0, "late": 0, "late_steps": [], "rejected": 0, "dropped": 0}

    def _bot(self):
        if self.bot is None:
            if str(BASE) not in sys.path:
                sys.path.insert(0, str(BASE))
            import g1bot
            self.bot = g1bot.Bot(level=self.level, seed=self.seed, privileged=True)
        return self.bot

    # ------------------------------------------------------------------ the world thread: snapshots only
    def after_step(self):
        g = self.g
        if g.done or g.k % EVERY:
            return
        self.n_jobs += 1
        job = {"id": self.n_jobs, "k": int(g.k), "k_eff": int(g.k + self.lead), "snap": snapshot(g, self.side),
               "fut": None}
        self.jobs.append(job)
        if self.planning:
            self._start(job)

    def _start(self, job):
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tennis_g1_platform")
        bot = self._bot()
        job["fut"] = self.pool.submit(bot.decide, job["snap"])

    def due(self, k, wait):
        self.planning = True
        for j in self.jobs:
            if j["fut"] is None:
                self._start(j)
        out = []
        while self.jobs and self.jobs[0]["k_eff"] <= k:
            j = self.jobs[0]
            if not j["fut"].done() and not wait:
                break
            cmds = j["fut"].result() or []
            self.jobs.pop(0)
            late = int(k - j["k_eff"])
            for c in cmds:                  # decided_step / info_steps: core 0.4.7 (the core strips them)
                out.append(dict(c, job=int(j["id"]), decided_step=int(j["k"]),
                                info_steps={"truth": int(j["k"]), "state": int(j["k"])},
                                **({"late_steps": late} if late > 0 else {})))
        return out

    def applied(self, cmd):
        self.timing["installed"] += 1
        if cmd.get("late_steps"):
            self.timing["late"] += 1
            self.timing["late_steps"].append(int(cmd["late_steps"]))

    def new_unit(self):
        self.timing["dropped"] += len(self.jobs)
        self.jobs = []                      # a unit's plans never carry over (a job still running finishes unused)

    def report(self) -> dict:
        b = self.bot.report() if self.bot is not None else {}
        return {"kind": "placeholder: the scripted baseline (lowlevel/baseline/g1bot.py), true state, every level",
                "level": self.level, "timing": {k: v for k, v in self.timing.items() if k != "late_steps"},
                "late_steps_max": max(self.timing["late_steps"] or [0]), "bot": b}

    def digest(self) -> str:
        return hashlib.sha256(json.dumps([self.level, self.seed]).encode()).hexdigest()
