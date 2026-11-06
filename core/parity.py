"""Platform parity (core 0.4.7: "the opponent and the player get the same latency and information"): a platform side (a scripted, searched or
trained opponent that the platform runs inside the world) plays under the seat's timing and the seat's information.

    action       its commands follow a seat's act's rule (core 0.5.0): a command the core receives at step
                 r takes effect at e = r + L (core/acts.py; a side inside the world: r = its decision step; the turn
                 protocol: at once, on its turn); the time its own planner takes before the core receives a command
                 is its program latency, as a seat program's is (measured: effect step - decision step, final.json
                 reaction.platform; never a plan miss); slower by design (a level's reaction delay, a decision every
                 few steps) is a level's choice
    observation  it reads the world only through the seat's channels with the seat's latency: "state" (what
                 Match.observe gives a seat now: sensors.state latency_steps, 0) and "camera" (what the seat's cameras
                 give: sensors.cameras[].latency_steps, the frame of step c delivered at c + L_cam), with the seat's
                 rate and noise; "truth" names information a seat never gets (the true course, the other robot's true
                 state): always an asymmetry
    exceptions   only INFORMATION may differ, and only declared (a difficulty lever: the truth, the true course,
                 exact poses; guidance: L1 / L2 at parity where possible, privileged information mainly at L3 and
                 above; since 11-01 declared privileged information is an allowed lever at L1-L3 too). ACTION
                 TIMING never differs: a platform side's commands always take effect at r + L, the seat's rule,
                 whatever a sport declares (what = action_delay is not declarable; t_parity fails a side that
                 acts sooner than the seat, and one whose commands carry no decision step). The declarations: sport.toml
                 [[asymmetry]] (id, what = observation | unmeasured, channel, levels, formats, tracks, text: what
                 differs and why; unmeasured: a side with nothing to time, e.g. open-loop throws or a turn-based
                 opponent that reads only public facts, and why); the instruction (framework/task/instruction.py),
                 `game rules` and the level text of /spec slots print them
    gate         GATE (below): the t_parity rows of a sport that does not meet the rule are warnings until a date,
                 then failures (one value: "warn_until YYYY-MM-DD", "warn" or "fail"; "warn" since 11-01, revisited
                 at the v0.1 freeze); an action-timing advantage of a measured side fails at once, in every mode

The mechanism, one for every sport (the core names none):

  SeatTiming     the seat's declared numbers: L (TaskSpec action, else sport.toml [timing]), the camera latency
                 (TaskSpec sensors, else sport.toml [observation] latency_steps) and the state latency. The Host puts
                 them in MatchConfig.timing before it builds the match (Service, core/local.py, the practice worlds), so
                 a replay builds the same platform side from the episode header; seat_timing(cfg, decl) reads them
                 (a config without them, e.g. an old episode: the sport's declarations)
  PlatformLink   a platform side inside the world (Match.step): sense(channel, k, snapshot) keeps every step's
                 snapshot and returns the one the seat's channel delivers at k (taken at k - latency); submit(k, cmds)
                 queues the commands decided at k for k + L; due(k) returns those in effect at k (in order);
                 clear() drops the queued ones when the unit ends (a seat's acts are dropped then too); report() is
                 the measured timing (Match.platform_report)
  platform_commands  a platform side that plans off the world thread (core 0.4.1, Match.platform_commands) gives each
                 command its decision step (`decided_step`, and `info_steps` {channel: step}); core/acts.ActionQueue
                 holds it until decided_step + L like a seat's act, strips the two fields before Match.apply, and
                 measures it the same way
  compare        the measured report against the seat's timing and the declarations: every difference, its
                 direction (advantage | handicap) and the declaration that covers it; core/testkit t_parity runs every
                 sport x format x level x track and fails on an undeclared advantage or an unmeasured platform side;
                 final.json integrity.platform[side].parity carries the same for every match
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

CHANNELS = ("state", "camera", "truth")
WHAT = ("observation", "unmeasured")           # what a sport may declare: information only, never action timing
NOT_DECLARABLE = {"action_delay": "a platform opponent's commands always take effect at the seat's L; only "
                                  "information may differ: fix the opponent's timing (PlatformLink / decided_step)"}
# The t_parity gate (core/testkit): "warn_until YYYY-MM-DD" (rows of a sport that does not meet the rule are warnings
# before that day, failures from it), "warn" (always warnings) or "fail" (failures now). An action-timing advantage of
# a measured platform side fails in every mode.
# "warn" since 11-01 (core 0.5.12): the 10-24 date expired; privileged information for the official levels L1-L3
# is an allowed difficulty lever when it is declared (sport.toml [[asymmetry]]), and the other parity rows stay
# warnings until the v0.1 freeze, where the gate is decided again. Action timing is unchanged: an action-timing
# advantage fails at once (timing_violations).
GATE = "warn"
TIMING_KEYS = ("decided_step", "info_steps")     # the fields a platform command carries for the core (stripped)

RULE = ("A platform opponent plays under your timing and your information: its commands always take effect "
        "{lead} after the world state they answer, as your actions do (no exception), and it sees the world only "
        "through what your seat gets ({channels}), with the same latency{rate}; a declared exception concerns "
        "information only.")


@dataclass(frozen=True)
class SeatTiming:
    """The seat's declared timing in control steps (realtime) or none (turn: an act takes effect on its turn)."""
    plan: int = 0                    # L
    camera: int | None = None        # the camera latency (None: not declared, i.e. delivered when drawn: 0)
    state: int = 0                   # the state's latency (observation fields)
    protocol: str = "realtime"

    def lead(self) -> int:
        """L: the steps from a decision (a seat: the act's receipt) to its effect; 0 in the turn protocol (core 0.5.0:
        no reaction delay D)."""
        return 0 if self.protocol == "turn" else int(self.plan)

    def latency(self, channel: str) -> int | None:
        """The seat's latency of a channel in control steps; None: a channel the seat does not have (truth)."""
        if channel == "camera":
            return int(self.camera or 0)
        if channel == "state":
            return int(self.state or 0)
        return None

    def to_json(self) -> dict:
        return {"layer_delay_steps": int(self.plan),
                "camera_latency_steps": None if self.camera is None else int(self.camera),
                "state_latency_steps": int(self.state), "protocol": self.protocol}

    @staticmethod
    def from_json(d: dict) -> "SeatTiming":
        """An episode header's timing; one recorded before core 0.5.0 may carry reaction_delay_steps D: its platform
        side played at D + L, so the replay keeps that lead (the recorded commands are replayed as they were)."""
        cam = d.get("camera_latency_steps")
        return SeatTiming(plan=int(d.get("layer_delay_steps") or 0) + int(d.get("reaction_delay_steps") or 0),
                          camera=None if cam is None else int(cam), state=int(d.get("state_latency_steps") or 0),
                          protocol=str(d.get("protocol") or "realtime"))


def host_timing(decl: dict, action_level: str | None, ts=None, protocol: str = "realtime") -> SeatTiming:
    """The Host's numbers for a seat: the TaskSpec's (`ts`, core/taskspec.TaskSpec), else the sport's declarations
    (sport.toml [timing] layer_delay_steps by layer; [observation] latency_steps)."""
    from . import spec as spec_mod
    if protocol == "turn":
        return SeatTiming(protocol="turn")
    spec_mod.check_removed(decl)
    lay = spec_mod.layer_delay(decl, action_level)
    plan = ts.layer_delay(lay) if ts is not None else int(lay or 0)
    cam = getattr(ts, "camera_latency_steps", None) if ts is not None else None
    if cam is None:
        cam = (decl.get("observation") or {}).get("latency_steps")
    st = ((getattr(ts, "sensors", None) or {}).get("state") or {}).get("latency_steps") if ts is not None else None
    return SeatTiming(plan=int(plan or 0), camera=None if cam is None else int(cam),
                      state=int(st or 0), protocol=protocol)


def with_timing(cfg, decl: dict, ts=None, protocol: str = "realtime"):
    """cfg with MatchConfig.timing set to the Host's seat timing (unchanged when it has one already, and for a match
    without a platform side: no platform controller in the slots and no opponent level, so its records stay as
    they were)."""
    if getattr(cfg, "timing", None):
        return cfg
    if not getattr(cfg, "platform", None) and getattr(cfg, "level", None) is None:
        return cfg
    return replace(cfg, timing=host_timing(decl, cfg.action_level, ts, protocol).to_json())


def seat_timing(cfg, decl: dict | None = None, protocol: str | None = None) -> SeatTiming:
    """The seat timing a platform side of this match must use: MatchConfig.timing (the Host's), else the sport's
    declarations (`decl`, sport.toml; an episode recorded before core 0.4.7), else none (0 steps)."""
    t = getattr(cfg, "timing", None)
    if t:
        return SeatTiming.from_json(t)
    return host_timing(decl or {}, getattr(cfg, "action_level", None), None, protocol or "realtime")


class Dist:
    """A distribution of whole steps (a Counter): min, p50, p90 (nearest rank), max, n."""

    def __init__(self):
        self.c = Counter()

    def add(self, v: int, n: int = 1):
        self.c[int(v)] += n

    def merge(self, other: "Dist"):
        self.c.update(other.c)

    def report(self) -> dict | None:
        n = sum(self.c.values())
        if not n:
            return None
        xs = sorted(self.c)

        def rank(q):
            want, run = max(1, -(-q * n // 100)), 0
            for x in xs:
                run += self.c[x]
                if run >= want:
                    return x
            return xs[-1]
        return {"min": xs[0], "p50": rank(50), "p90": rank(90), "max": xs[-1], "n": n}


class ParityStats:
    """The measured timing of a platform side: per command the steps from its decision to its effect, per decision
    and channel the age of the information it answered (decision step - the step the snapshot was taken)."""

    def __init__(self):
        self.delay, self.age = Dist(), {}
        self.decisions = self.commands = self.untimed = self.dropped = self.held = 0
        self.models: dict = {}

    def decision(self, k: int, info: dict | None):
        self.decisions += 1
        for ch, step in (info or {}).items():
            if step is not None:
                self.age.setdefault(str(ch), Dist()).add(int(k) - int(step))

    def effect(self, decided: int | None, k: int):
        self.commands += 1
        if decided is None:
            self.untimed += 1
        else:
            self.delay.add(int(k) - int(decided))

    def merge(self, other: "ParityStats"):
        self.delay.merge(other.delay)
        for ch, d in other.age.items():
            self.age.setdefault(ch, Dist()).merge(d)
        for f in ("decisions", "commands", "untimed", "dropped", "held"):
            setattr(self, f, getattr(self, f) + getattr(other, f))
        self.models.update(other.models)

    def report(self) -> dict:
        return {"decisions": self.decisions, "commands": self.commands, "untimed": self.untimed,
                "dropped": self.dropped, "action_delay_steps": self.delay.report(),
                "observation_age_steps": {ch: d.report() for ch, d in sorted(self.age.items())},
                **({"channel_models": dict(self.models)} if self.models else {})}


class PlatformLink:
    """A platform side's path to the world with the seat's timing (module text). Deterministic: no clock."""

    def __init__(self, timing: SeatTiming, side: str = "opponent"):
        self.timing, self.side = timing, str(side)
        self.lead = timing.lead()
        self.pending: list = []                  # [effect_k, seq, cmd, decided_k]
        self.seq = 0
        self.rings: dict = {}                    # channel -> [(k, snapshot)], oldest first
        self.last: dict = {}                     # channel -> the step of the snapshot sense() returned last
        self.stats = ParityStats()

    def model(self, channel: str, how: str):
        """Name how a channel is produced (report only), e.g. state: "Match.observe(seat)", camera: "the task's
        renderer" or "a geometric camera model (field of view, range, hit rates)", truth: "the true course"."""
        self.stats.models[str(channel)] = str(how)

    def sense(self, channel: str, k: int, snapshot):
        """Keep this step's snapshot of `channel` and return the one the seat's channel delivers at step k: the
        newest taken at or before k - latency (None while there is none: the seat has nothing yet either). truth
        (no seat channel): the snapshot of now. Call it at every step (a skipped step only makes the view older)."""
        lat = self.timing.latency(channel)
        lat = 0 if lat is None else lat
        ring = self.rings.setdefault(channel, [])
        ring.append((int(k), snapshot))
        cut = int(k) - lat
        best = None
        for i, (kk, _snap) in enumerate(ring):
            if kk <= cut:
                best = i
        if best is None:
            return None
        del ring[:best]                          # older ones are never delivered again
        self.last[channel] = ring[0][0]
        return ring[0][1]

    def step_of(self, channel: str) -> int | None:
        """The step of the snapshot of `channel` that sense() returned last."""
        return self.last.get(channel)

    def reset_views(self):
        """A new unit whose world restarts (a new heat): forget the snapshots (the seat's camera starts again too)."""
        self.rings.clear()
        self.last.clear()

    def submit(self, k: int, cmds, info: dict | None = None):
        """The commands decided at step k (on the information of `info` = {channel: step}; default: the steps of the
        snapshots sense() returned last) take effect at k + L, in this order."""
        self.stats.decision(int(k), dict(self.last) if info is None else info)
        for c in cmds or ():
            self.seq += 1
            self.pending.append([int(k) + self.lead, self.seq, c, int(k)])
        self.pending.sort(key=lambda x: (x[0], x[1]))

    def due(self, k: int) -> list:
        """The commands in effect at the boundary before step k (decided at k - L or earlier), in order."""
        out = []
        while self.pending and self.pending[0][0] <= int(k):
            _e, _s, c, decided = self.pending.pop(0)
            self.stats.effect(decided, int(k))
            out.append(c)
        return out

    def waiting(self) -> int:
        return len(self.pending)

    def clear(self, why: str = "unit_over") -> int:
        """The queued commands never take effect (the unit or the match is over), as a seat's acts."""
        n = len(self.pending)
        self.stats.dropped += n
        self.pending = []
        return n

    def report(self) -> dict:
        return {"side": self.side, "seat_timing": self.timing.to_json(), **self.stats.report()}


def split(low):
    """A platform command as Match.platform_commands returns it -> (the command without the core's timing fields,
    decided_step or None, info_steps or None)."""
    if not isinstance(low, dict) or not any(k in low for k in TIMING_KEYS):
        return low, None, None
    d, info = low.get("decided_step"), low.get("info_steps")
    return ({k: v for k, v in low.items() if k not in TIMING_KEYS}, None if d is None else int(d),
            dict(info) if isinstance(info, dict) else None)


# ---------------------------------------------------------------------------------------------- declarations
def checked(decl: dict) -> bool:
    """sport.toml [parity] checked = true: the sport's platform sides meet the rule (core/testkit t_parity passes with
    its [[asymmetry]] declarations), so the instruction, RULES.md and /spec state it; a sport without it states
    nothing (its opponents are not yet held to the rule)."""
    return bool((decl.get("parity") or {}).get("checked"))


def declarations(decl: dict) -> list[dict]:
    """sport.toml [[asymmetry]], each {id, what, channel?, levels?, formats?, tracks?, text}."""
    return [dict(a) for a in (decl.get("asymmetry") or []) if isinstance(a, dict)]


def problems(decl: dict) -> list[str]:
    """What is wrong with sport.toml [[asymmetry]] (tools/check stage 1)."""
    out, seen = [], set()
    raw = decl.get("asymmetry")
    if raw is None:
        return out
    if not isinstance(raw, list):
        return ["[[asymmetry]] must be an array of tables"]
    for i, a in enumerate(raw):
        where = f"[[asymmetry]] #{i + 1}"
        if not isinstance(a, dict):
            out.append(f"{where}: not a table")
            continue
        aid = a.get("id")
        if not isinstance(aid, str) or not aid:
            out.append(f"{where}: id (a short name) missing")
        elif aid in seen:
            out.append(f"{where}: id {aid!r} twice")
        seen.add(aid)
        if a.get("what") in NOT_DECLARABLE:
            out.append(f"{where}: what = {a.get('what')!r} is not declarable: {NOT_DECLARABLE[a.get('what')]}")
        elif a.get("what") not in WHAT:
            out.append(f"{where}: what must be one of {list(WHAT)}, not {a.get('what')!r}")
        if a.get("what") == "observation" and a.get("channel") not in CHANNELS:
            out.append(f"{where}: an observation asymmetry names its channel ({list(CHANNELS)})")
        for key in ("levels", "formats", "tracks"):
            v = a.get(key)
            if v is not None and not (isinstance(v, list) and v):
                out.append(f"{where}: {key} must be a non-empty list (or absent: every one)")
        for t in a.get("tracks") or []:
            if t not in ("athlete", "engineer"):
                out.append(f"{where}: track {t!r} (athlete | engineer)")
        if not isinstance(a.get("text"), str) or len(a.get("text", "")) < 20:
            out.append(f"{where}: text (what differs and why; printed in the instruction and the level text) missing")
    return out


def _level_key(v) -> str:
    s = str(v)
    return s[1:] if s[:1] in ("L", "l") and s[1:].isdigit() else s


def applies(a: dict, fmt: str | None, level, track: str | None) -> bool:
    """Does declaration `a` cover this format, level (int or "L2") and track?"""
    if a.get("formats") and fmt is not None and fmt not in a["formats"]:
        return False
    if a.get("levels") and level is not None and _level_key(level) not in {_level_key(x) for x in a["levels"]}:
        return False
    if a.get("tracks") and track is not None and track not in a["tracks"]:
        return False
    return True


def declared_for(decl: dict, fmt: str | None = None, level=None, track: str | None = None) -> list[dict]:
    return [a for a in declarations(decl) if applies(a, fmt, level, track)]


def track_of(cfg, decl: dict) -> str | None:
    """The match's track: MatchConfig.track, else the sport's [tracks] mapping of its action level."""
    if getattr(cfg, "track", None):
        return cfg.track
    tracks = decl.get("tracks") or {}
    lvl = str(getattr(cfg, "action_level", "") or "")
    for t, layer in tracks.items():
        if str(layer) == lvl or {"skill": "high", "joint": "low"}.get(str(layer)) == lvl:
            return t
    return {"high": "athlete", "low": "engineer"}.get(lvl)


def compare(report: dict | None, timing: SeatTiming, declared: list[dict]) -> list[dict]:
    """Every difference between a platform side's measured report and the seat's timing: [{what, channel?, opponent,
    seat, direction: advantage | handicap | unmeasured, declared: the id that covers it or None}]. An advantage (the
    opponent acts sooner or sees fresher or more than the seat) needs a declaration; a handicap is reported only."""
    out = []

    def cover(what, channel=None):
        for a in declared:
            if a.get("what") == what and (channel is None or a.get("channel") in (None, channel)):
                return a.get("id")
        return None

    if not report or not (report.get("commands") or report.get("decisions")):
        out.append({"what": "unmeasured", "opponent": None, "seat": None, "direction": "unmeasured",
                    "declared": cover("unmeasured"), "why": "the platform side reported no timing (core/parity.py: PlatformLink, or "
                                             "decided_step on Match.platform_commands)"})
        return out
    lead = timing.lead()
    ad = report.get("action_delay_steps")
    # action timing is never declarable (module text): no declaration covers an action_delay row
    if report.get("untimed"):
        out.append({"what": "action_delay", "opponent": f"{report['untimed']} commands without a decision step",
                    "seat": lead, "direction": "unmeasured", "declared": None})
    if ad:
        if ad["min"] < lead:
            out.append({"what": "action_delay", "opponent": ad, "seat": lead, "direction": "advantage",
                        "declared": None, "timing": True})
        elif ad["p50"] > lead:                   # core 0.5.0: its planner's own time, as a seat program's
            out.append({"what": "action_delay", "opponent": ad, "seat": lead, "direction": "program_latency",
                        "declared": None})
    for ch, age in (report.get("observation_age_steps") or {}).items():
        if not age:
            continue
        seat = timing.latency(ch)
        if seat is None:                         # truth: information the seat never gets
            out.append({"what": "observation", "channel": ch, "opponent": age, "seat": None,
                        "direction": "advantage", "declared": cover("observation", ch)})
        elif age["min"] < seat:
            out.append({"what": "observation", "channel": ch, "opponent": age, "seat": seat,
                        "direction": "advantage", "declared": cover("observation", ch)})
        elif age["p50"] > seat:
            out.append({"what": "observation", "channel": ch, "opponent": age, "seat": seat,
                        "direction": "handicap", "declared": cover("observation", ch)})
    return out


def undeclared(diffs: list[dict]) -> list[dict]:
    """The differences that fail the rule: an advantage or an unmeasured side without a declaration."""
    return [d for d in diffs if d["direction"] in ("advantage", "unmeasured") and not d.get("declared")]


def timing_violations(diffs: list[dict]) -> list[dict]:
    """The differences that fail in every gate mode: a measured platform side acting sooner than the seat."""
    return [d for d in diffs if d.get("what") == "action_delay" and d["direction"] == "advantage"]


def gate_mode(today=None, gate: str | None = None) -> str:
    """GATE today: "warn" or "fail"."""
    import datetime
    g = (gate if gate is not None else GATE).strip()
    if g in ("warn", "fail"):
        return g
    if g.startswith("warn_until"):
        day = datetime.date.fromisoformat(g.split()[1])
        return "warn" if (today or datetime.date.today()) < day else "fail"
    raise ValueError(f"core/parity.py GATE {g!r}: warn_until YYYY-MM-DD | warn | fail")


def rule_text(timing: SeatTiming, dt: float | None = None, channels: list[str] | None = None) -> str:
    """The parity rule in words for this task (the instruction and the level text)."""
    lead = timing.lead()
    if timing.protocol == "turn":
        when = "on its turn, as your actions do"
        return ("A platform opponent plays under your information: it acts " + when + ", and it sees the world only "
                "through what your seat gets.")
    n = f"{lead} control step{'' if lead == 1 else 's'}"
    if dt:
        n += f" ({lead * dt * 1000:g} ms)"
    chans = channels or ["your robot's state"] + (["your cameras"] if timing.camera else [])
    lat = f", your cameras' images {timing.camera} steps late" if timing.camera else ""
    return RULE.format(lead=n, channels=", ".join(chans), rate=lat)


def asymmetry_lines(decl: dict, fmt: str | None = None, track: str | None = None, level=None) -> list[str]:
    """The declared asymmetries of a format / track (every level, or one), one line each: 'L2, L3: text'."""
    out = []
    for a in declared_for(decl, fmt, level, track):
        lv = a.get("levels")
        who = ", ".join(f"L{_level_key(x)}" for x in lv) if lv else "every level"
        out.append(f"{who}: {a['text']}")
    return out


__all__ = ["SeatTiming", "PlatformLink", "ParityStats", "Dist", "host_timing", "with_timing", "seat_timing", "split",
           "checked", "declarations", "declared_for", "problems", "applies", "compare", "undeclared", "rule_text",
           "asymmetry_lines", "track_of", "timing_violations", "gate_mode", "CHANNELS", "WHAT", "NOT_DECLARABLE",
           "GATE", "TIMING_KEYS"]
