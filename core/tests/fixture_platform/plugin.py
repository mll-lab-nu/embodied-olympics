"""The realtime fixture (core/tests/fixture) with a platform side that plans (core 0.4.1, Match.platform_commands): a
scripted controller "P" decides every EVERY steps from the world's state, its planner (a thread here, a process in a
real sport) answers after FIXTURE_PLAN_SLEEP seconds, and the decision takes effect BUDGET steps after it was made
(its planning budget) or, in real time, at the first boundary after the plan arrived (late_steps). Its position enters
the state digest, so a replay that installed a stroke at another step than the live match would disagree. The replay
never plans (`planning` stays False: only the Host calls platform_commands)."""
import importlib.util
import os
import time
from concurrent.futures import ThreadPoolExecutor

from core.sport import sha_json

_BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixture", "plugin.py")
_spec = importlib.util.spec_from_file_location("ro_fixture_base", _BASE)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

PLATFORM = "P"
BUDGET, EVERY = 3, 7


class PlanWorld(base.World):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.ppos, self.pvel = 0.0, 0.0
        self.jobs, self.n_jobs, self.pool = [], 0, None
        self.planning = False                          # set by the Host's first platform_commands call
        self.submitted = 0                             # plans started (a replay starts none)
        self.sleep = float(os.environ.get("FIXTURE_PLAN_SLEEP", "0") or 0)

    def step(self):
        if self.k % EVERY == 0:                         # its decision, a function of the state
            self.n_jobs += 1
            job = {"id": self.n_jobs, "k_eff": self.k + BUDGET, "v": round(0.01 * ((self.k * 7919) % 13 - 6), 6),
                   "fut": None}
            self.jobs.append(job)
            if self.planning:
                self._start(job)
        self.ppos = round(self.ppos + self.pvel, 6)
        return super().step()

    def _start(self, job):
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=1)
        self.submitted += 1
        sleep, v = self.sleep, job["v"]
        job["fut"] = self.pool.submit(lambda: (time.sleep(sleep), v)[1])

    def platform_commands(self, k, wait=True):
        self.planning = True
        for j in self.jobs:
            if j["fut"] is None:
                self._start(j)
        out = []
        for j in self.jobs:
            if j["k_eff"] > k:
                break
            if not j["fut"].done() and not wait:
                break
            late = k - j["k_eff"]
            out.append((PLATFORM, {"type": "plan", "job": j["id"], "v": j["fut"].result(),
                                   **({"late_steps": late} if late > 0 else {})}))
        return out

    def apply(self, seat, cmd):
        if seat == PLATFORM:
            job = next((j for j in self.jobs if j["id"] == cmd["job"]), None)
            if job is None:
                return {"rejected": "no such plan"}
            self.jobs.remove(job)
            self.pvel = cmd["v"]
            return {}
        return super().apply(seat, cmd)

    def resume(self):
        super().resume()
        self.jobs.clear()                               # a unit's plans never carry over

    def state_digest(self):
        return sha_json({"base": super().state_digest(), "p": self.ppos})


class PlanFixture(base.Fixture):
    name = "fixture_platform"
    source_dirs = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(_BASE)]

    def build(self, cfg):
        return PlanWorld(cfg)


SPORT = PlanFixture()
