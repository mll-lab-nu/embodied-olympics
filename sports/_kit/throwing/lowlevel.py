"""The low level's post-match evaluation of a throwing event (framework/skilleval/evaluate.py hooks; each event's
lowlevel/evaluator.py is this, for its sport directory):

skill_spec()                  what every call of the skill receives as `spec`: the low-level seat's game spec
platform()                    our implementation of throw (the high level's HighLayer) as a low-level skill: throw()
                              stands the robot where the library's nearest throw is thrown from (turned for the
                              heading), the next step() sends its one plan; the reference row of the API test
api_case(case, skill)         one hidden request: the player's first trial of a final in still air with no gripper
                              timing error, the robot standing ready where a trial starts (sport.READY); throw(...) at once, then step()
                              every STEP_EVERY control steps until the trial ends, every command through the low
                              level's parse and apply; measured at the release (the event's contract, skill_api.py)
competition_match(skill, s)   our fixed reference strategy (builtin_players.Reference at the high level: the library's
                              throw of its standing technique, its aim corrected by the heading it measured last), each
                              request delivered by the skill: the single-format final against the level-3 scripted
                              robots, seed s
make_reference()              lowlevel/reference/data.json: the techniques and their releases for the reference skill
make_cases()                  lowlevel/cases/: the API-test requests (hidden, public)
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from core import local
from core.episode import load_plugin
from core.observe import filter_fields
from core.spec import load, whitelist
from core.sport import FINISHED, PLAYING, UNIT_OVER, MatchConfig, Refused
from kit.throwing import library
from skilleval import cases as C
from skilleval.sandbox import InProcessSkill

COMPETITION_SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]
COMPETITION_LEVEL = 1                 # the tasks' setting (robot and mode rule 9: our reference wins it)
CASE_SEEDS = range(1001, 1009)        # the reference player's matches the API-test headings come from
CASE_HEADINGS = 12                    # of them, this many spread over their range
MAX_TRIED, MAX_CASES = 300, 60        # requests measured, cases kept: at most, evenly over the library (the test's time)
STEP_EVERY = 2                        # control steps between step() calls (20 ms: the arbiter's plan interval)


class Platform:
    """Our implementation as a low-level skill: the high level's HighLayer (the library's nearest throw from its own
    stance turned for the heading): throw() stands the robot there, the next step() sends the throw's one plan."""

    def __init__(self, sport):
        self.high, self.plan = sport.action_layer("high"), None

    def throw(self, speed, angle, heading, *, state=None, spec=None):
        cmd = {"type": "throw", "speed": speed, "angle": angle, "heading": heading}
        if self.high.nearest(cmd)[2] > library.FAR:
            return None
        low, _ = self.high.lower("A", cmd, None, None)
        self.plan = {k: v for k, v in low.items() if k != "stance"}
        return {"type": "stance", **low["stance"]}

    def step(self, *, state=None, spec=None):
        plan, self.plan = self.plan, None
        return plan


def spread(items: list, n: int) -> list:
    """At most n of the items, evenly over them in their order (all of them if there are no more)."""
    if len(items) <= n:
        return list(items)
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


class Evaluation:
    def __init__(self, sport_dir):
        self.dir = Path(sport_dir)
        self.plugin = str(self.dir / "plugin.py")
        self.sport = load_plugin(self.plugin)
        self.ev = self.sport.ev
        self.decl = load(self.plugin)
        self.name = self.decl["sport"]["name"]
        self.allowed = whitelist(self.decl)
        self.contract = self.ev.contract
        self.contracts = {self.contract.name: self.contract}
        spec = importlib.util.spec_from_file_location(f"{self.name}_builtin_players", self.dir / "builtin_players.py")
        self.bp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.bp)

    def cfg(self, seed: int, level: str = "low", field: int = 1) -> MatchConfig:
        """The single format (the throwing events have no other): seat A against the scripted robots of `field`."""
        return MatchConfig(sport=self.name, format="single", seats=("A",), seed=seed, first="A", action_level=level,
                           level=field)

    # ------------------------------------------------------------------ the hooks
    def skill_spec(self) -> dict:
        return self.sport.skill_spec()

    def platform(self) -> Platform:
        return Platform(self.sport)

    def platform_skill(self) -> InProcessSkill:
        return InProcessSkill(self.platform(), context={"spec": self.skill_spec()})

    def api_case(self, case: dict, skill) -> dict:
        m, seat = self.still_trial()
        refused = self.deliver(m, seat, skill, case["request"])
        return self.measure(case["request"], m.W.out, refused)

    def competition_match(self, skill, seed: int) -> dict:
        """The single-format final against the level-3 scripted robots: our reference strategy picks each request,
        the skill delivers it."""
        m = self.sport.build(self.cfg(seed, "low", COMPETITION_LEVEL))
        refused = self.play(m, skill, seed)
        me = m.bib["A"]
        return {"seed": seed, "success": int(m.series.ranking()[0] == me), "best_m": m.series.best(me) or 0.0,
                "valid": sum(x is not None for x in m.series.marks[me]), "refused": refused}

    # ------------------------------------------------------------------ playing a request
    def state_of(self, m, seat) -> dict:
        """What a skill call gets as `state`: the seat's whitelisted observation and the control step."""
        return {**filter_fields(m.observe(seat), self.allowed)[0], "step": m.k}

    def deliver(self, m, seat, skill, request: dict) -> int:
        """The athlete on turn delivers `request` with the skill: throw(...) now, then step() every STEP_EVERY control
        steps until its trial ends, each command through the low level's parse and apply. Returns how many commands
        were refused (parse) or rejected (apply)."""
        low, refused, c = self.sport.action_layer("low"), 0, self.contract

        def send(cmd):
            nonlocal refused
            if cmd is None:
                return
            try:
                refused += "rejected" in (m.apply(seat, low.parse(seat, cmd, m, {})) or {})
            except Refused:
                refused += 1
        send(skill.call(c.name, *c.args_of(request), state=self.state_of(m, seat)))
        n, k0 = len(m.trials), m.k
        while len(m.trials) == n and m.phase().state == PLAYING:
            m.step()
            if len(m.trials) == n and (m.k - k0) % STEP_EVERY == 0 and skill.has("step"):
                send(skill.call("step", state=self.state_of(m, seat)))
        return refused

    def play(self, m, skill, seed: int) -> int:
        """A single-format match of seat A: our reference strategy's requests, delivered by the skill."""
        ref = self.bp.Reference(local.seat_spec(self.sport, self.cfg(seed, "high", m.cfg.level), "A",
                                                plugin=self.plugin), "A", seed)
        refused, requests = 0, []
        while m.phase().state != FINISHED:
            if m.on_turn("A"):
                _, facing, entry = ref.choose(m.observe("A"))
                requests.append(self.bp.throw(entry, facing))
                refused += self.deliver(m, "A", skill, requests[-1])
            elif m.phase().state == PLAYING:
                m.step()
            if m.phase().state == UNIT_OVER:
                m.resume()
        self.requests = requests
        return refused

    def still_trial(self, seed: int = 1):
        """The player's first trial of a final, in still air with no gripper timing error: (match, its seat)."""
        m = self.sport.build(self.cfg(seed))
        m.winds = [np.zeros(3) for _ in m.winds]
        m.jitters = {b: [0.0] * len(js) for b, js in m.jitters.items()}
        m.begin()
        return m, "A"

    @staticmethod
    def measure(request: dict, out: dict, refused: int) -> dict:
        """The contract's measurement of a trial (World.out): the release against the request; the robot's fouls
        (stepped out, fell, no release, unstable), not where the implement lands."""
        rel = out["release"]
        fouls = int(bool(out["unstable"] or out["fell"] or out["overstep"] >= 0 or rel is None))
        m = {"measured": rel is not None, "refused": refused, "fouls": fouls, "speed": request["speed"]}
        if rel is not None:
            m.update(speed_err_m_s=round(abs(rel["speed"] - request["speed"]), 4),
                     angle_err_deg=round(abs(rel["angle"] - request["angle"]), 4),
                     heading_err_deg=round(abs(library.wrap(rel["heading"] - request["heading"])), 4),
                     release={k: rel[k] for k in ("speed", "angle", "heading")})
        return m

    # ------------------------------------------------------------------ the data
    def make_reference(self) -> int:
        """lowlevel/reference/data.json: the event's techniques (techniques.json: our search in the event's world,
        which the toolkit rebuilds bit for bit) and their releases (throws.json), as the reference skill reads them."""
        tech = {n: {"keys": [list(k) for k in t.keys], "times": list(t.times), "release_s": t.release_s, "x": t.x,
                    "y": t.y, "facing": t.facing} for n, t in sorted(self.ev.techniques.items())}
        entries = [{k: e[k] for k in ("technique", "shift_ms", "speed", "angle", "heading")} for e in self.ev.throws]
        (self.dir / "lowlevel" / "reference" / "data.json").write_text(
            json.dumps({"venue": self.ev.venue.kind, "techniques": tech, "entries": entries}) + "\n")
        return len(entries)

    def make_cases(self, share: float = 0.3) -> tuple[int, int]:
        """Requests from our reference player's own matches (CASE_SEEDS, single format, high level): every library
        throw at CASE_HEADINGS of the headings the reference asked for. Kept if feasible under the real limits: the
        platform delivers it within the contract's tolerances."""
        headings = []
        for seed in CASE_SEEDS:
            self.play(self.sport.build(self.cfg(seed)), self.platform_skill(), seed)
            headings += [round(r["heading"], 1) for r in self.requests]
        hs = sorted(set(headings))
        hs = sorted({hs[round(i * (len(hs) - 1) / max(1, CASE_HEADINGS - 1))] for i in range(min(CASE_HEADINGS,
                                                                                                len(hs)))})
        rows, tried = [], [(e, h) for e in self.ev.throws for h in hs]
        for e, h in spread(tried, MAX_TRIED):
            req = {"speed": e["speed"], "angle": e["angle"], "heading": h}
            if self.contract.valid_request(req):
                continue
            m, seat = self.still_trial()
            refused = self.deliver(m, seat, self.platform_skill(), req)     # before reading W.out: a stance
            got = self.measure(req, m.W.out, refused)                     # starts the trial's record afresh
            if self.contract.judge(got)["success"]:
                rows.append({"id": f"{e['technique']}{e['shift_ms']:+d}-h{h:+.1f}", "request": req,
                             "reference": {k: got[k] for k in ("speed_err_m_s", "angle_err_deg", "heading_err_deg")}})
        public, hidden = C.split(spread(rows, MAX_CASES), share)
        C.write(self.dir / "lowlevel" / "cases" / "hidden.jsonl", hidden)
        C.write(self.dir / "lowlevel" / "cases" / "public.jsonl", [C.practice_view(r) for r in public])
        return len(hidden), len(public)

    def main(self, argv) -> None:
        if argv[:1] == ["make-reference"]:
            print("reference entries:", self.make_reference())
        elif argv[:1] == ["make-cases"]:
            print("hidden, public:", self.make_cases())
        else:
            print(__doc__)
