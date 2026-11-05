"""A throwing event as a RoboOlympics sport (contract ②, core/sport.py), in real time: the series of trials goes in
turns (series.py), and each trial of a player is a unit of play in which its robot is controlled step by step.

  world        Throws: the series and one World (world.py), stepped every control step during a player's trial; the
               round's wind is drawn by name (core.rng), the same for every athlete of a round; the gripper's timing
               error is each athlete's own (a stream per bib: rule 11); the scripted athletes' trials are thrown at once in a world of their own as the trial before
               them ends (the player's world stays as it ended for the review; the next trial starts on time)
  actions      low (PlanLayer), from the athlete on turn: {"type": "stance", x, y, facing} before the robot moves;
               {"type": "plan", groups, rows[, qd, tau, kp, kd, k0], release_s}: the robot library's joint arbiter's
               plan (bodies/control/arbiter.py: rows held over their control step, its limits; gains clipped only at
               the simulator's stability bound) of some
               joint groups, when the hand lets go, and the match's control step of the first row (a plan in parts
               joins exactly, as tabletennis's traj); {"type": "walk", vx, vy, wz}: the walking policy;
               {"type": "handback", group} (walk and the legs' handback only in an event that walks: ThrowEvent.walking). A command takes effect only in the trial it was sent in.
               high (HighLayer): a throw: the release the planner makes with the nearest throw of the event's library
               (library.py), from that throw's own stance (turned for the heading), one per trial
  referee      venue.py judges each trial (stepped out, fell, sector, tip first, measure); series.py ranks; tiebreaks;
               after a player's trial the world freezes for that player's review; if the event declares a power
               cap (ThrowEvent.power_cap, opt-in) its robot's whole-body power in each trial is recorded with it
               (world.PowerMeter; final.json power, not in the state digest): audited, not enforced unless the event
               opts in (ThrowEvent.power_foul: every athlete's trial over the cap is a foul)
  observation  observe: the series (standings by bib, round, order), the trial (yours or not, its time, moving,
               released), the robot's own sensors during your trial (World.sensors: encoders, IMU, fallen, holding,
               who controls each joint group), your last release;
               cameras: two views for the athlete on turn while its robot stands ready, on request (query
               {"images": true}) once it moves; windsocks in view, a peg at its last landing (opt-out: [observation]
               venue_cameras = false); and the robot's own cameras the event declares (opt-in, sport.toml
               [observation] robot_cameras: e.g. the G1's head camera, optionally moved on its link: mount, where the
               robot's head is in the state drawn). No wind number, no coordinate of a landing. /spec: the
               robot (joints, limits, MJCF), the cameras (a robot camera: its mount on its link, it moves with it).
Formats: single = the player + 7 scripted athletes (field.py, its levels; a boss level: the sport's own BOSS,
ThrowEvent.boss; success = winning the final), duel and multi = players only (multi ranks every side).
Platform seat (core 0.5.6, core/platform_seat.py; sport.toml [platform_seat], MatchConfig.platform_seat set): the
scripted athletes' trials are units of the match like the player's, thrown in the match's world in real time: their
program (fieldseat.FieldProgram, in a process of its own) observes the trial on turn (Throws.platform_observe: its bib,
round, the public standings; a BOSS also the truth it is allowed, field.py) with a seat's latency, and its stance and
plan come back through the act path (Throws.apply(FIELD, ...)), recorded and replayed as command rows. No review
follows a scripted athlete's trial. Without a platform seat (an event that declares none) they throw at once in a world
of their own (fieldproc), as before core 0.5.6.
Practice (core/practice.py, sport.toml [devworld]; ThrowSport.practice_config): no official opponent ever enters it.
Opponent none = the player's final alone (cfg.params alone = true: one seat, no scripted athlete; its marks, no
winner); the sport's practice player ([devworld.practice_player]) = a final of two seats, the player's and the practice player's (the players-only
path). Without `alone` a single format is the official final, unchanged.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import threading

import numpy as np

from core import parity
from core.rng import stream
from core.sport import FINISHED, PLAYING, UNIT_OVER, LowLayer, MatchBase, Phase, Refused, check_command, sha_json
from kit import timeline, wind as windmod
from kit.throwing import field as fieldmod, fieldproc, library, robot as R, scene, venue as rules
from kit.throwing.series import Series, compare
from kit.throwing.world import (GROUPS, HIDDEN, MAX_ROWS, RATE_HZ, READY_GAINS, TRIAL_CAP_S, WALKER, WALKERS, PowerMeter,
                                World, gain_bounds, player_model, world_xml)

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELD = "field"
TIEBREAKS = ("best", "next_best", "lot")
READY = {"circle": {"x": 0.0, "y": 0.0, "facing": 0.0},          # where the robot stands until the athlete says
         "arc": {"x": -12.0, "y": 0.0, "facing": 0.0}}
STANCE_M = 0.6                    # in a circle the robot stands ready within this of the centre (its feet inside)
WARM_READS = 2                    # a seat's camera reads at step 0 that get its warm-up job (Throws.warm_up)
ALONE = "alone"                   # cfg.params key: a practice final of the player alone (opponent none), no field


class Throws(MatchBase):
    dt = 1.0 / RATE_HZ
    stream = False                                    # ThrowSport.build: the task's camera model is "stream"

    def __init__(self, ev, cfg):
        self.ev, self.cfg, self.k = ev, cfg, 0
        self.W = World(ev, scene.dressing(ev.venue, event=ev.name, default=ev.scene))
        if ev.power_cap:                              # the players' robot's power, metered (recorded only)
            self.W.power = PowerMeter(self.W.vadr)
        self.power_log: dict = {}                     # side -> its trials' power (the match record, not the digest)
        sides = cfg.side_list()
        self.single = len(sides) == 1 and bool(ev.levels) and not (cfg.params or {}).get(ALONE)    # no field: an event
                                                      # without levels (the seat throws alone), or a practice final alone
        self.seated = self.single and bool(getattr(cfg, "platform_seat", None))  # the field plays as a platform seat
        self.field = None
        if self.single:
            me = int(stream(cfg, "draw").integers(1, fieldmod.SIZE + 1))
            self.who = {b: sides[0] if b == me else FIELD for b in range(1, fieldmod.SIZE + 1)}
            if not self.seated:                       # thrown here (or in fieldproc); seated: in its program
                self.field = fieldmod.Field(ev, int(cfg.level or 1))
        else:
            first = cfg.first if cfg.first in sides else sides[0]
            i = sides.index(first)
            self.who = {b + 1: s for b, s in enumerate(sides[i:] + sides[:i])}
            self.field = None
        self.bib = {s: b for b, s in self.who.items() if s != FIELD}
        self.scripted = [b for b, s in self.who.items() if s == FIELD]
        self.series = Series(len(self.who), [int(x) for x in stream(cfg, "lot").permutation(len(self.who))], ev.rounds)
        r = range(1, ev.rounds + 1)
        self.winds = [windmod.draw(cfg, f"round{n}", ev.wind_max) for n in r]
        self.jitters = {b: [float(np.clip(stream(cfg, f"jitter/{b}/round{n}").normal(0.0, ev.jitter_s),
                                          -3 * ev.jitter_s, 3 * ev.jitter_s)) for n in r] for b in self.who}
        self.trials: list[dict] = []
        self.sent: dict = {}                          # bib -> the commands its robot took in its last trial (World.sent)
        self.F = World(ev, scene.dressing(ev.venue, event=ev.name, default=ev.scene)) \
            if self.scripted and not self.seated else None     # the scripted athletes' world (not seated)
        timing = parity.seat_timing(cfg)
        self.lead = timing.lead()                     # the seat's L: no scripted athlete's plan starts sooner
        self.state_lag = timing.latency("state")      # seated: the field sees the state as a seat does, this late
        self.ring: dict = {}                          # seated: control step -> what the field saw then
        self.note: dict = {}                          # seated: unit -> what the field's program says it threw
        if self.F is not None:
            self.F.react = self.lead
        self.far = None                               # the field's process's measured BOSS timing (platform_report)
        self.current = self.thrown = None             # the trial on turn; the player's trial under review
        self.warmed: dict = {}                        # seat -> its camera reads at step 0 (warm_up)
        self.waiting = False
        self.pending = None                           # the scripted athletes' trials being thrown in a thread
        self.ahead = None                             # their process (fieldproc.Ahead: attach()), else this one
        self.asked: set = set()                       # the turns (round, bib) it was asked to throw ahead
        self.field_turns()
        self.begin()

    # ------------------------------------------------------------------ world
    def field_turns(self):
        """The scripted athletes' trials until a player is on turn (or the series ends), recorded in order: the ones
        thrown in the thread of later(), else thrown now. Seated: none here (each is a unit of its own)."""
        if self.seated:
            self.current = self.series.next()
            return
        if self.pending is None:
            done = self.field_throws(copy.deepcopy(self.series))
        else:
            thread, box = self.pending
            thread.join()
            self.pending = None
            if "error" in box:
                raise box["error"]
            done = box["done"]
        for nx, r, how in done:
            self.record(nx, r, how)
        self.current = self.series.next()
        if self.current is None and self.ahead is not None:     # the series is over: the field's process ends
            self.ahead.close()
            self.ahead = None

    def platform_report(self) -> dict:
        """Core 0.4.7 (core/parity.py): a BOSS's measured timing, as the field's side (Field.parity, here and in the
        field's process). A level without a BOSS reports none: its scripted athletes observe nothing and their
        open-loop throws have nothing to time (the sport declares them unmeasured)."""
        if self.field is None or self.field.boss is None:   # seated: measured by the core (the act path)
            return {}
        st = parity.ParityStats()
        st.merge(self.field.parity)
        if self.far is not None:
            st.merge(self.far)
        return {FIELD: {"side": FIELD, "seat_timing": parity.seat_timing(self.cfg).to_json(), **st.report()}}

    def attach(self, ahead) -> None:
        """The scripted athletes' trials thrown in their own process from now on (fieldproc.Ahead)."""
        self.ahead = ahead
        self.begin_ahead()

    def begin_ahead(self) -> None:
        """A player on turn in round r: the field's process throws ahead the rest of round r and round r + 1 (each
        turn once), the ones next due first."""
        if self.ahead is None or self.current is None:
            return
        rnd = self.current[0]
        turns = [(n, b) for n in (rnd, rnd + 1) if n <= self.ev.rounds for b in self.series.order(n)
                 if self.who[b] == FIELD and len(self.series.marks[b]) < n and (n, b) not in self.asked]
        self.asked.update(turns)
        self.ahead.prepare(turns)

    def later(self):
        """The scripted athletes' next trials thrown in a thread while the world is frozen for the player's review
        (core 0.4: nothing slow on the world thread); resume() records them (field_turns), so the final is the same."""
        series, box = copy.deepcopy(self.series), {}

        def run():
            try:
                box["done"] = self.field_throws(series)
            except BaseException as e:  # noqa: BLE001  (raised again on the world thread, in field_turns)
                box["error"] = e
        self.pending = (threading.Thread(target=run, name="field", daemon=True), box)
        self.pending[0].start()

    def field_throws(self, series) -> list:
        """The scripted athletes' turn on `series` (a copy of the final's; field_turn), in their process if attached,
        else in their world here."""
        sent = self.sent.get(next(iter(self.bib.values())))
        if self.ahead is not None:
            out = self.ahead.turn(series, sent)
            self.far = self.ahead.parity
            return out
        return field_turn(self.ev, series, self.who, sent, self.jitters,
                          lambda nx, i, behind, rival: self.field.throw(self.F, i, behind, *self.conditions(*nx), rival))

    def behind(self, bib: int, series=None) -> bool:
        return behind_in(self.series if series is None else series, bib)

    def begin(self):
        """The athlete on turn (a player; seated, a scripted athlete too): its robot stands ready and the trial's clock
        starts."""
        if self.current is not None:
            self.W.begin(start(READY[self.ev.venue.kind]), *self.conditions(*self.current))
            self.begin_ahead()

    def conditions(self, rnd, bib) -> tuple:
        """The round's wind (every athlete's) and the athlete's own gripper timing error: its stream is its bib's,
        and bib 1 is the match's first player, so the two matches of a duel pair swap the streams (rule 11)."""
        return self.winds[rnd - 1], self.jitters[bib][rnd - 1]

    def step(self):
        if self.waiting or self.current is None:
            return []
        end = self.W.step()
        self.k += 1
        if not end:
            return []
        rec = self.record(self.current, self.W.out, self.note.pop(self.unit(), None))
        self.waiting, self.thrown = True, self.current
        if self.seated:
            return [{"kind": "trial", **public(rec)}]
        if any(len(self.series.marks[b]) < self.ev.rounds for b in self.bib.values()):
            self.later()                              # thrown during the review, recorded at resume()
        else:
            self.field_turns()                        # the players are done: the final ends with the field's last trials
        return [{"kind": "trial", **public(rec)}]

    def record(self, nx, r, how: dict | None = None) -> dict:
        """The trial of turn nx with the world's result r, and what the record adds (field.Field.throw: a scripted
        athlete's bold technique, the BOSS's choice)."""
        rnd, bib = nx
        mark, foul = judge(self.ev, r)
        self.series.record(bib, mark)
        L = r["landing"]
        rec = {"round": rnd, "bib": bib, "mark": mark, "foul": foul, "release": r["release"],
               "landing": None if L is None else [round(L["pos"][0], 3), round(L["pos"][1], 3)],
               "part": None if L is None else L["geom"], "flight_s": None if L is None else L["t"],
               "self_collision": {k: {f: v[f] for f in SELF_FIELDS} for k, v in (r.get("self_collision") or {}).items()},
               **(how or {})}
        self.trials.append(rec)
        if self.who[bib] != FIELD:                    # a player's trial (the field's: their own world)
            self.sent[bib] = self.W.sent
        if self.W.power is not None and self.who[bib] != FIELD:
            self.power_log.setdefault(self.who[bib], []).append(self.W.power.summary())
        return rec

    def resume(self):
        if self.waiting:
            self.field_turns()
            self.waiting = False
            self.begin()

    def unit(self):
        """The trials thrown so far: a command of a trial that has ended is dropped."""
        return len(self.trials)

    def on_turn(self, seat) -> bool:
        return self.current is not None and not self.waiting and self.who[self.current[1]] == self.cfg.side_of(seat)

    # ------------------------------------------------------------------ the field as a platform seat (seated)
    def platform_seats(self) -> list:
        return [FIELD] if self.seated else []

    def platform_observe(self, side: str, k: int):
        """What the field's program sees at step k: the step state_lag before (as a seat sees the state), and only
        while a scripted athlete is on turn standing ready (its trial's unit, round, bib, its place in the field, and
        whether it is behind the leader: public; a BOSS also the truth field.py lets it read). None otherwise."""
        self.ring[k] = self.field_view(k)
        for old in [x for x in self.ring if x < k - self.state_lag]:
            del self.ring[old]
        return self.ring.get(k - self.state_lag)

    def field_view(self, k: int) -> dict | None:
        if self.current is None or self.waiting or self.who[self.current[1]] != FIELD or self.W.moving:
            return None
        rnd, bib = self.current
        out = {"k_seen": int(k), "unit": self.unit(), "round": rnd, "bib": bib, "i": self.scripted.index(bib),
               "behind": rnd >= fieldmod.BOLD_FROM and self.behind(bib)}
        if self.ev.levels[str(int(self.cfg.level or 1))].get("boss"):     # a BOSS's truth (D11; parity TP2)
            player = next(iter(self.bib.values()))
            wind, jitter = self.conditions(rnd, bib)
            out["truth"] = {"wind": [float(x) for x in wind], "jitter_s": float(jitter),
                            "rival": {"best": self.series.best(player), "trials": len(self.series.marks[player]),
                                      "sent": self.sent.get(player), "jitter_s": self.jitters[player][rnd - 1]}}
        return out

    def state_digest(self):
        return sha_json({"who": self.who, "marks": self.series.marks, "trials": self.trials, "k": self.k,
                         "q": [round(float(x), 6) for x in self.W.data.qpos],
                         "v": [round(float(x), 6) for x in self.W.data.qvel], "control": self.W.digest()})

    def schema(self, seat):
        return low_schema(self.ev)

    def apply(self, seat, cmd):
        if cmd["type"] == "noop":                     # a failed skill call in the loop: nothing changes
            return {"noop": True}
        if not self.on_turn(seat):                    # checked again here, under the world's lock
            return {"rejected": "it is not your trial"}
        if seat == FIELD and cmd.get("note"):         # seated: what the field's program threw (bold, the BOSS's
            self.note[self.unit()] = dict(cmd["note"])   # choice), for the trial's record
        stance = cmd if cmd["type"] == "stance" else cmd.get("stance")   # a high-level throw brings its own
        if stance:
            if self.W.moving:
                return {"rejected": "the robot has moved: the stance comes before the first plan"}
            self.W.place(start(stance))
            if cmd["type"] == "stance":
                return {"stance": [cmd["x"], cmd["y"], cmd["facing"]]}
        if not self.ev.walking and (cmd["type"] == "walk" or cmd.get("group") == "legs"):
            return {"rejected": "this event has no walking policy: the legs stay under a plan"}
        if cmd["type"] == "walk":
            why = self.W.walk((cmd["vx"], cmd["vy"], cmd["wz"]))
        elif cmd["type"] == "handback":
            why = self.W.handback(cmd["group"])
        else:
            delay = cmd["k0"] - self.k if "k0" in cmd else 0
            gains = (cmd.get("kp"), cmd.get("kd")) if "kp" in cmd else None
            why = self.W.set_plan(cmd["rows"], cmd["release_s"] if cmd["release_s"] >= 0 else None, gains, delay,
                                  cmd.get("qd"), cmd.get("tau"), cmd["groups"].split(","))
        return {"rejected": why} if why else {"effect_step": self.k}

    # ------------------------------------------------------------------ referee
    def phase(self):
        if self.series.next() is None:
            return Phase(FINISHED, reason="match_over")
        if self.waiting:
            return Phase(UNIT_OVER, review=tuple(self.cfg.seats_of(self.who[self.thrown[1]])), reason="trial")
        return Phase(PLAYING)

    def scores(self):
        return {s: self.series.best(b) or 0.0 for s, b in self.bib.items()}

    def mark_vs_reference(self):
        """Each side's best valid mark in units of the reference's mark in still air (ev.reference_m), 0 without a
        valid mark: the events' continuous score (sport.toml [score], their plugin's Match.continuous_score())."""
        ref = self.ev.reference_m or 1.0
        return {s: round((self.series.best(b) or 0.0) / ref, 4) for s, b in self.bib.items()}

    def rival(self, side) -> int:
        """The bib a side is compared with: the other side (duel), the best scripted athlete (single)."""
        if self.single:
            return next(b for b in self.series.ranking() if self.who[b] == FIELD)
        return next(b for s, b in self.bib.items() if s != side)

    def tiebreaks(self):
        if len(self.who) == 1:                        # a final alone (practice): its marks, no winner (core/outcome.py)
            return []

        def by(depth):
            def rule(m):
                side = m.cfg.side_list()[0]
                a, b = m.bib[side], m.rival(side)
                w = compare(m.series, a, b, depth)
                return None if w is None else m.who[w]
            return rule

        def lot(m):
            side = m.cfg.side_list()[0]
            return m.who[max(m.bib[side], m.rival(side), key=m.series.lots.get)]
        return list(zip(TIEBREAKS, (by(1), by(None), lot)))

    def ranking(self):
        return [self.who[b] for b in self.series.ranking() if self.who[b] != FIELD]

    # ------------------------------------------------------------------ observation
    def observe(self, seat, query=None):
        me = self.bib[self.cfg.side_of(seat)]
        nx = self.series.next()
        mine = [t for t in self.trials if t["bib"] == me]
        yours = self.on_turn(seat)
        out = {"round": nx[0] if nx else "over", "rounds": self.ev.rounds, "you": me,
               "to_throw": nx[1] if nx else None, "order": self.series.order(nx[0]) if nx else [],
               "attempts_left": self.ev.rounds - len(self.series.marks[me]),
               "standings": [dict(row, you=row["bib"] == me) for row in self.series.standings()],
               "trial": {"yours": yours, **({"t_s": round(self.W.clock_s, 2), "moving": self.W.moving,
                                             "released": self.W.out["release"] is not None} if yours else {})},
               "body": {"last_release": mine[-1]["release"] if mine else None,
                        **(self.W.sensors() if yours else {})}}
        if mine:
            out["last"] = public(mine[-1])
        return out

    def cameras(self, seat, query=None):
        """The athlete on turn: its two views (unless the event leaves them out: ThrowEvent.venue_cameras) and its
        robot's own cameras, if the event declares any (ThrowEvent.robot_cameras), where the robot is now: while its
        robot stands ready (to read the wind), on request once it moves (query {"images": true}: a program reading the
        sensors every step needs no images); at every step when the task's camera model is "stream" (core/stream.py:
        the head camera's frame of every control step, UPDATE_v0.1 1.2)."""
        wanted = self.stream or not self.W.moving or (query or {}).get("images")
        if not (self.on_turn(seat) and wanted) and not self.warm_up(seat):
            return []
        return venue_cameras(self.ev) + [robot_camera(self.W, c) for c in self.ev.robot_cameras]

    def warm_up(self, seat) -> bool:
        """The camera workers' warm-up job (core/realtime.py init_streams -> core/stream.py FrameStream warm_job): the
        seat's first camera job, asked once before the world's first step, is drawn by each of its K workers as it
        starts and never delivered. Off turn its cameras are otherwise empty, so no worker drew before the seat's first
        frame, and that frame built every worker's contexts at once (0.46 s each, 3 workers: frames up to 45 steps
        late at the first trial, the x1 finals' only late observation, 11-01). At step 0 only, a seat's first WARM_READS
        reads: core 0.5.15 reads every seat's cameras once when it builds the match (core/service.py spec_cameras),
        before init_streams asks the warm-up job; the next read is the world's first frame (off turn: none). With one
        read the build took the warm-up: 17 of 2499 frames late, up to 43 steps (11-02, x1 on AWS c8a)."""
        if not self.stream or self.k != 0:
            return False
        n = self.warmed[seat] = self.warmed.get(seat, 0) + 1
        return n <= WARM_READS

    def render_state(self):
        nx = self.series.next()
        rnd = nx[0] if nx else self.ev.rounds
        focus = nx[1] if nx else (self.trials[-1]["bib"] if self.trials else 1)
        mine = [t for t in self.trials if t["bib"] == focus and t["landing"]]
        pos, quat = [p for p in scene.poles(self.ev.venue)], [windmod.sock_quat(self.winds[rnd - 1])] * 2
        pos.append([*mine[-1]["landing"], 0.0] if mine else HIDDEN)
        quat.append([1.0, 0.0, 0.0, 0.0])
        return {"qpos": self.W.render_qpos(), "mocap_pos": pos, "mocap_quat": quat}

    def final_fields(self):
        return {"bibs": self.bib, "standings": self.series.standings(), "trials": self.trials,
                "winds": [[round(float(w[0]), 3), round(float(w[1]), 3)] for w in self.winds],
                "release_jitter_s": {b: [round(j, 5) for j in js] for b, js in self.jitters.items()},
                **({"field_level": int(self.cfg.level or 1)} if self.single else {}), "reference_m": self.ev.reference_m,
                "self_collision": {s: self_collision([t for t in self.trials if t["bib"] == b]) for s, b in self.bib.items()},
                **({"power": self.power_record()} if self.W.power is not None else {})}

    def power_record(self) -> dict:
        """Per side, its robot's whole-body power in each of its trials (world.PowerMeter: the largest 10 ms and 1 s
        means of the positive mechanical power, kW), the largest of them, the event's cap (ThrowEvent.power_cap) and
        how many trials went over it: audited, not enforced."""
        cap = self.ev.power_cap
        out = {}
        for s in self.bib:
            t = self.power_log.get(s, [])
            top = {k: max((x[k + "_kw"] for x in t), default=0.0) for k in cap}
            out[s] = {"cap_kw": dict(cap), **{k + "_kw": v for k, v in top.items()},
                      "over_cap": sum(any(x[k + "_kw"] > cap[k] for k in cap) for x in t), "trials": t}
        return out


SELF_FIELDS = ("events", "warnings", "peak_force_10ms_n", "max_depth_m")   # a trial's self-collision record (kept)


def self_collision(trials: list[dict]) -> dict:
    """A seat's self-collision record over its trials (bodies/selfcollision.py, recorded only): the robot on itself
    and the implement on the robot; events and warnings summed, the largest 10 ms mean force and depth."""
    out = {}
    for t in trials:
        for k, v in (t.get("self_collision") or {}).items():
            o = out.setdefault(k, dict.fromkeys(SELF_FIELDS, 0))
            o["events"] += v["events"]
            o["warnings"] += v["warnings"]
            o["peak_force_10ms_n"] = max(o["peak_force_10ms_n"], v["peak_force_10ms_n"])
            o["max_depth_m"] = max(o["max_depth_m"], v["max_depth_m"])
    return out


def start(stance) -> tuple[float, float, float]:
    """Where the robot stands ready: (x, y, facing in rad) from a stance command (facing in degrees)."""
    return stance["x"], stance["y"], float(np.radians(stance["facing"]))


def judge(ev, r) -> tuple[float | None, str | None]:
    """The referee: a valid mark, or a foul and why (one rule per check, venue.py)."""
    L = r["landing"]
    if r["unstable"]:
        return None, "the simulation blew up (a failure)"
    if rules.stepped_out(r["overstep"]):
        o = r["out"]
        return None, (f"the robot touched {line(ev.venue, o['on'])} with its {o['part']}"
                      + ("; it fell" if o["fell"] else ""))
    if rules.fell(r["fell"]):
        return None, "the robot fell: " + r["fell"].get("why", f"its {r['fell']['part']} touched the ground")
    if ev.power_foul and r.get("power"):
        over = [f"{k} {r['power'][k + '_kw']:.2f} kW (cap {cap:g})" for k, cap in ev.power_cap.items()
                if r["power"][k + "_kw"] > cap]
        if over:
            return None, "the robot's whole-body power went over the cap: " + ", ".join(over)
    if r["release"] is None:
        return None, f"no release within {TRIAL_CAP_S:g} s"
    if ev.style and (why := ev.style.judge(r["style"])):
        return None, why
    if L is None:
        return None, "the implement did not land"
    if not rules.first_part_ok(L["geom"], ev.implement.first_parts):
        return None, f"the {L['geom']} touched the ground before the tip"
    if not rules.beyond(ev.venue, L["pos"]):
        return None, "short: it landed " + ("behind the arc" if ev.venue.kind == "arc" else "inside the circle")
    if not rules.in_sector(ev.venue, L["pos"]):
        return None, "outside the sector"
    return rules.mark(ev.venue, L["pos"]), None


def field_turn(ev, series, who: dict, sent, jitters: dict, throw) -> list:
    """The scripted athletes throw until a player is on turn (or the series ends), each mark recorded on `series` as
    they go, so a bold technique sees the standings of its moment: [(the turn, the world's result, what the record
    adds: bold, the BOSS's choice)]. throw(turn, i, behind, rival) -> (result, how) throws scripted athlete i (Field:
    throw here, pick in the field's process); rival: what a BOSS may read of the player (field.py), with `sent` the
    commands its robot took in its last trial."""
    out = []
    scripted = [b for b, s in who.items() if s == FIELD]
    player = next(b for b, s in who.items() if s != FIELD)
    while (nx := series.next()) is not None and who[nx[1]] == FIELD:
        behind = nx[0] >= fieldmod.BOLD_FROM and behind_in(series, nx[1])
        rival = {"best": series.best(player), "trials": len(series.marks[player]), "sent": sent,
                 "jitter_s": jitters[player][nx[0] - 1]}
        r, how = throw(nx, scripted.index(nx[1]), behind, rival)
        series.record(nx[1], judge(ev, r)[0])
        out.append((nx, r, how))
    return out


def behind_in(series, bib: int) -> bool:
    """Is this athlete's best mark below the series' best so far (or has it none while someone has one)?"""
    best = {b: series.best(b) or 0.0 for b in series.marks}
    return best[bib] < max(best.values())


def line(v, on: str) -> str:
    """What the robot touched as the referee names it (`on`: "line" or "board", the stop board's top)."""
    if on == "board":
        return "the top of the stop board"
    return "the arc or the ground beyond it" if v.kind == "arc" else "the top of the rim or the ground beyond it"


def public(rec) -> dict:
    """A trial as the athletes learn it: the round, the bib, the mark or the foul and why."""
    out = {"round": rec["round"], "bib": rec["bib"]}
    out.update({"mark": rec["mark"]} if rec["foul"] is None else {"foul": rec["foul"]})
    return out


# ------------------------------------------------------------------------------------------------ actions
def low_schema(ev) -> dict:
    v = ev.venue
    num = {"type": "number", "digits": 4}
    face = 180.0                      # the circle: any way (the thrower turns in it)
    if v.kind == "circle":
        xy = {"min": -STANCE_M, "max": STANCE_M, "unit": "m"}
        x, y = dict(num, **xy, doc=f"where the robot's pelvis stands ready, from the circle's centre (within "
                                       f"{STANCE_M} m of it)"), dict(num, **xy, doc="likewise across (+ = left)")
    else:
        x = dict(num, min=-36.0, max=-1.0, unit="m", doc="where the robot's pelvis stands ready on the runway "
                                                         "(the arc crosses its middle at x = 0)")
        y = dict(num, min=-1.5, max=1.5, unit="m", doc="across the runway (+ = left)")
        face = 90.0                   # the runway: never with its back towards the arc (TR 38.3)
    out = {"stance": {"x": x, "y": y,
                      "facing": {**num, "min": -face, "max": face, "unit": "deg",
                                 "doc": "the way the robot faces: 0 = +x (the middle of the sector), + = left"}},
           "plan": plan_fields()}
    if not ev.walking:                # no walking policy: only the waist or the arms go back, to the body's hold
        out["handback"] = {"group": {"type": "enum", "values": [g for g in GROUPS if g != "legs"],
                                     "doc": "the waist or the arms back to the body's hold (where they are)"}}
        return out
    out["walk"] = {k: {**num, "min": -top, "max": top, "unit": u, "doc": doc} for k, top, u, doc in zip(
        ("vx", "vy", "wz"), WALK_MAX, ("m/s", "m/s", "rad/s"),
        ("forward (the robot's own frame)", "to the left", "turning, + = left"))}
    out["handback"] = {"group": {"type": "enum", "values": list(GROUPS),
                                 "doc": "the legs back to the walking policy, the waist or the arms to the body's "
                                        "hold (where they are)"}}
    return out


WALK_MAX = tuple(float(x) for x in R.BODY.decl["limits"]["walk"]["command_max"])
GROUP_SETS = [",".join(c) for c in (GROUPS, ["legs"], ["waist"], ["arms"], ["legs", "waist"], ["legs", "arms"],
                                    ["waist", "arms"])]


def columns(groups: str) -> int:
    return sum(len(R.GROUPS[g]) for g in groups.split(","))


def plan_fields() -> dict:
    """The fields of a low-level plan: the arbiter's plan (bodies/control/arbiter.py) of some joint groups, its
    rows starting at control step k0, and when the hand lets go."""
    lens = ", ".join(str(n) for n in sorted({columns(g) for g in GROUP_SETS}))
    rows = {"type": "rows", "len": lens, "max_rows": MAX_ROWS}
    gain = {"type": "vector", "len": lens, "min": 0.0, "optional": True}
    num = {"type": "number", "digits": 4}
    return {"groups": {"type": "enum", "values": GROUP_SETS, "default": GROUP_SETS[0],
                       "doc": "the joint groups the plan drives, in this order (legs 12, waist 3, arms 14 columns)"},
            "rows": {**rows, "unit": "rad", "doc": "row i: the groups' joint targets held over control step k0 + i "
                                                   "(zero-order hold); the last row holds when the rows run out"},
            "qd": {**rows, "optional": True, "unit": "rad/s", "doc": "optional: each row's joint speeds (velocity "
                                                                     "feed-forward; default 0)"},
            "tau": {**rows, "optional": True, "unit": "N m", "doc": "optional: each row's feed-forward torques"},
            "kp": {**gain, "unit": "N m/rad", "doc": "optional, with kd: the joints' stiffness from step k0 on "
                                                     "(default: the gains in force; any value >= 0, clipped at the "
                                                     "stability bound /spec robot.servo kp_max)"},
            "kd": {**gain, "unit": "N m s/rad", "doc": "optional, with kp: the joints' damping"},
            "k0": timeline.field(),
            "release_s": {**num, "min": -1.0, "max": MAX_ROWS / RATE_HZ, "unit": "s", "default": -1.0,
                          "doc": "when the hand lets go, from the start of step k0 (resolution 1 ms; at once if "
                                 "that is past; negative, the default: not in this plan)"}}


def no_entity(body: dict) -> None:
    """An athlete commands one robot: no `entity` (core keys one act in flight by it)."""
    if "entity" in body:
        raise Refused("a thrower commands one robot: leave out 'entity'")


def check_plan(body: dict, n: int, now: int) -> dict:
    """The rows, speeds, torques, gains and k0 of a plan of n columns, as numbers (rows to 4 decimals, speeds and
    torques to 3); the arbiter checks the rest (ranges, speed limits, continuity; gains above the simulator's stability
    bound clipped) as the plan is applied."""
    out = {}
    for key, digits in (("rows", 4), ("qd", 3), ("tau", 3)):
        if key not in body:
            if key == "rows":
                raise Refused("plan needs rows")
            continue
        v = body[key]
        if not (isinstance(v, list) and 0 < len(v) <= MAX_ROWS and all(isinstance(r, list) and len(r) == n for r in v)
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for r in v for x in r)):
            raise Refused(f"{key} must be 1 to {MAX_ROWS} rows of {n} numbers (the groups' joints)")
        a = np.round(np.asarray(v, float), digits)
        if not np.isfinite(a).all():
            raise Refused(f"{key} must be finite numbers")
        if key != "rows" and len(a) != len(out["rows"]):
            raise Refused(f"{key} needs a row for each row of rows")
        out[key] = a.tolist()
    if ("kp" in body) != ("kd" in body):
        raise Refused("kp and kd come together")
    for key in ("kp", "kd") if "kp" in body else ():
        g = body[key]
        if not (isinstance(g, list) and len(g) == n and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0 for x in g)):
            raise Refused(f"{key} must be {n} numbers >= 0 (the groups' joints)")
        out[key] = [float(x) for x in g]
    if "k0" in body:
        k0 = body["k0"]
        if isinstance(k0, float) and k0.is_integer():                      # 5.0 from a JSON client is step 5
            k0 = int(k0)
        if not isinstance(k0, int) or isinstance(k0, bool) or k0 < 0:
            raise Refused("k0 must be a control step (an integer >= 0)")
        if why := timeline.too_far(k0, now):
            raise Refused(why)
        out["k0"] = k0
    return out


class PlanLayer(LowLayer):
    """The low level: the stance before the robot moves, then plans of joint targets with an optional release."""

    def __init__(self, ev):
        super().__init__(None)
        self.ev = ev

    def schema(self, match, seat):
        return low_schema(self.ev)

    def parse(self, seat, body, match, ctx):
        if not match.on_turn(seat):
            raise Refused("it is not your trial", 409)
        spec = low_schema(self.ev)
        if not isinstance(body, dict) or body.get("type") not in spec:
            raise Refused(f"the action must be a JSON object of type {sorted(spec)}")
        no_entity(body)
        if body["type"] == "stance":
            cmd = check_command(spec, body)
            if self.ev.venue.kind == "circle" and np.hypot(cmd["x"], cmd["y"]) > STANCE_M:
                raise Refused(f"the robot stands ready within {STANCE_M} m of the circle's centre")
            if match.W.moving:
                raise Refused("the robot has moved: the stance comes before the first plan", 409)
            return cmd
        if body["type"] != "plan":
            return check_command(spec, body)
        fields = spec["plan"]
        simple = {k: f for k, f in fields.items() if f.get("type") in ("number", "enum")}
        cmd = check_command({"plan": simple}, {k: v for k, v in body.items() if k in simple or k == "type"})
        unknown = sorted(set(body) - set(fields) - {"type"})
        if unknown:
            raise Refused(f"unknown field(s) {unknown} for plan")
        return {**cmd, **check_plan(body, columns(cmd["groups"]), match.k)}


def high_schema(ev) -> dict:
    """The high level's act: the skill throw of the event's contract (its request = the act)."""
    return ev.contract.request_schema()


class HighLayer(LowLayer):
    """The high level: a throw, one per trial: a release (speed, angle, heading) the planner makes with the nearest
    throw of the event's library (library.nearest), from that throw's own stance turned for the heading
    (library.placed): one plan of joint targets with its release time and stance; refused when no throw is nearer than
    library.FAR (the message names the nearest)."""
    level = "high"

    def __init__(self, ev):
        super().__init__(None)
        self.ev = ev

    def schema(self, match, seat):
        return high_schema(self.ev)

    def parse(self, seat, body, match, ctx):
        spec = high_schema(self.ev)
        if not match.on_turn(seat):
            raise Refused("it is not your trial", 409)
        if not isinstance(body, dict) or body.get("type") not in spec:
            raise Refused(f"the action must be a JSON object of type {sorted(spec)} (the planner places the robot)")
        no_entity(body)
        cmd = check_command(spec, body)
        if match.W.moving:
            raise Refused("one throw per trial: the robot is already throwing", 409)
        e, stance, far = self.nearest(cmd)
        if far > library.FAR:
            raise Refused(f"no throw near that release; the nearest: {release(e, stance)}")
        return cmd

    def nearest(self, cmd) -> tuple[dict, dict, float]:
        return library.nearest(self.ev.throws, self.ev.techniques, self.ev.venue, cmd["speed"], cmd["angle"],
                               cmd["heading"])

    def lower(self, seat, cmd, prepared, match):
        e, stance, _ = self.nearest(cmd)
        plan = self.ev.techniques[e["technique"]].commands(self.ev.robot)[1]
        release_s = round(plan["release_s"] + e["shift_ms"] / 1000, 4)
        return ({"type": "plan", "groups": GROUP_SETS[0], "rows": plan["rows"], "qd": plan["qd"],
                 "release_s": release_s, "stance": stance}, {"throw": release(e, stance)})


def release(e: dict, stance: dict) -> dict:
    """A library entry as the release the robot will make from that stance."""
    heading = round(library.wrap(stance["facing"] + e["heading"]), 3)
    return {"speed": e["speed"], "angle": e["angle"], "heading": heading, "stance": stance}


# ------------------------------------------------------------------------------------------------ the sport
class ThrowSport:
    protocol, workers = "realtime", ("render",)      # the players' images in camera worker processes (core CAMERA_KIND)

    def __init__(self, here: str, ev, decl: dict):
        obs = decl.get("observation") or {}
        ev = dataclasses.replace(ev, scene=obs.get("scene", ev.scene),                      # its venue's look and its
                                 robot_cameras=tuple(obs.get("robot_cameras", ev.robot_cameras)),   # robot's cameras
                                 venue_cameras=bool(obs.get("venue_cameras", ev.venue_cameras)))
        self.ev, self.here, self.decl = ev, here, decl
        self.stream = obs.get("camera_model") == "stream"   # a frame at every step (core/stream.py), moving or not
        self.name, self.revision = decl["sport"]["name"], decl["sport"]["revision"]
        self.source_dirs = [here, KIT]
        self._inloop: dict = {}

    def build(self, cfg):
        """The match; a single final's scripted athletes throw in their own process (fieldproc), unless they play as a
        platform seat (seated: fieldseat, through the act path)."""
        m = self.match(self.ev, cfg)
        if m.field is not None:
            m.attach(fieldproc.Ahead(os.path.join(self.here, "plugin.py"), int(cfg.level or 1), m.who, m.scripted,
                                     m.winds, m.jitters, m.lead))
        m.stream = self.stream
        return m

    def platform_program(self, side: str, cfg):
        """Core 0.5.6: the scripted athletes' program (in the platform seat's process)."""
        from kit.throwing.fieldseat import FieldProgram
        return FieldProgram(self.ev, cfg)

    def action_layer(self, level):
        return HighLayer(self.ev) if level == "high" else (self.inloop_layer() or PlanLayer(self.ev))

    def inloop_layer(self):
        """The skill in the loop (sport.toml [modes.low.inloop], framework/skilleval/inloop.py) when the task names the seat's
        skill, else None: throw calls lowered by the player's own throw.py; a stance (where the robot stands ready, not
        a motion) at any time ([modes.low.inloop] free); plans, walks and handbacks only through the skill."""
        if "layer" not in self._inloop:
            from skilleval.inloop import layer_from_env
            self._inloop["layer"] = None           # while it is built, the spec it takes sees the plain low level
            self._inloop["layer"] = layer_from_env(
                PlanLayer(self.ev), {self.ev.contract.name: self.ev.contract}, self.decl, spec=self.skill_spec,
                control_dt=1.0 / RATE_HZ, seats=("A",), raw_allowed=lambda seat, match, cmd: False)
        return self._inloop["layer"]

    def skill_spec(self) -> dict:
        """What a skill call gets as `spec`, as in the API test (sports/_kit/throwing/lowlevel.py): the game spec at the low
        level."""
        from core import local
        from core.sport import MatchConfig
        cfg = MatchConfig(sport=self.name, format="single", seats=("A",), seed=1, first="A", action_level="low",
                          level=1)
        return local.seat_spec(self, cfg, "A", plugin=os.path.join(self.here, "plugin.py"))

    def scene(self, cfg, crew: bool = False):
        """The players' images' scene (the venue's lighter build: scene.dressing camera), or with `crew` the
        spectators' (spectator_scene)."""
        from renderers.base import Scene
        d = scene.dressing(self.ev.venue, event=self.ev.name, default=self.ev.scene, crew=crew, camera=not crew)
        return Scene(xml=world_xml(self.ev, d), assets=dict(d[2]))

    def spectator_scene(self, cfg):
        """The replay video's scene (core/spectator.py): the match scene and, in the open stadium, the competition's
        people and gear (scene._crew: spectators only, the players' images stay light)."""
        return self.scene(cfg, crew=True)

    def practice_config(self, cfg, seat, opponent, seed, scene, first=None):
        """A practice world's cfg (core/practice.py hook; sport.toml [devworld]); no scripted athlete in either, so an
        official opponent never enters practice. none: the player's final alone (cfg.params alone); the sport's practice
        player ([devworld.practice_player]): a final of two seats, yours and the practice player's ("B", or "A" if yours is B), you bib 1
        unless first = "opponent". No scene. core/practice.py sets the seed (1 000 000 + S)."""
        pp = (self.decl.get("devworld") or {}).get("practice_player")
        pp = "practice_player" if isinstance(pp, dict) else None
        if scene:
            raise Refused("scene: this sport takes none (first: you | opponent, with the practice player)")
        params = {k: v for k, v in (cfg.params or {}).items() if k != ALONE}
        base = dict(sides=None, level=None, platform=None)            # no platform side (the field) in practice
        if opponent == "none":
            if first not in (None, "you"):
                raise Refused("first: with opponent none you throw alone")
            return dataclasses.replace(cfg, seats=(seat,), first=seat, params={**params, ALONE: True}, **base)
        if pp is not None and opponent == pp:
            if first not in (None, "you", "opponent"):
                raise Refused("first must be you or opponent (who throws first in rounds 1-3)")
            other = "A" if seat == "B" else "B"
            return dataclasses.replace(cfg, format="duel", seats=(seat, other), first=other if first == "opponent"
                                       else seat, params=params, **base)
        raise Refused(f"opponent must be none{' or ' + pp if pp else ''}: an official opponent never enters practice")

    def spec(self, cfg, seat, match):
        """The structured part of /spec: the cameras (pose and intrinsics), the windsocks' mouths, the robot (joints,
        limits, geometry, home, the hold of the implement, and its MJCF standing on flat ground), the venue, the high
        level's throws (each with the stance it was measured from), the skill API's contract (skill_contract: at the low
        level with the deliverable and the practice requests)."""
        from renderers.base import CameraDef
        cams = venue_cameras(self.ev)
        lo = self.decl["modes"]["low"]
        low = cfg.action_level == "low"
        contract = self.ev.contract.describe(lo["deliverable"] if low else None)   # the skill API (both levels)
        if low:
            contract["practice_requests"] = lo["cases"]["practice_path"]
        return {"cameras": [dict(c, **CameraDef.from_dict(c).intrinsics()) for c in cams]
                           + [robot_camera_spec(match.W, c) for c in self.ev.robot_cameras],
                "windsocks": scene.poles(self.ev.venue), "robot": robot_spec(self.ev.robot, self.ev.robot_cameras,
                                                                            self.ev.walking),
                "venue": self.ev.venue.spec(), "skill_contract": contract,
                "throws": [dict(e, stance=library.own_stance(self.ev.techniques[e["technique"]]))
                           for e in self.ev.throws]}

    def players(self):
        import builtin_players as bp
        return {"reference": bp.Reference, "random": bp.Random}


PLAN_LAW = ("each row is held over its 10 ms control step (zero-order hold); every 1 ms a planned joint's motor torque "
            "is kp (q_row - q) + kd (qd_row - qd) + tau_row (qd_row and tau_row 0 unless given; no gravity "
            "compensation), within its torque-speed curve and peak torque; a row moving a joint faster than its speed "
            "limit (row to row, and the first row from the target in force, or from where the joints are when the "
            "plan takes them over from the walking policy) refuses the plan; one plan per 20 ms; the last row holds "
            "when the rows run out. Groups under no plan: the legs on the walking policy, the waist and the arms "
            "holding where they are (with gravity compensation)")
PLAN_LAW_STANDING = ("each row is held over its 10 ms control step (zero-order hold); every 1 ms a planned joint's motor "
                     "torque is kp (q_row - q) + kd (qd_row - qd) + tau_row (qd_row and tau_row 0 unless given; no "
                     "gravity compensation), within its torque-speed curve and peak torque; a row moving a joint faster "
                     "than its speed limit (row to row, and the first row from the target in force) refuses the plan; "
                     "one plan per 20 ms; the last row holds when the rows run out. Before your first plan every group "
                     "is under the sport's plan of the stand (/spec robot.stand at the gains kp, kd); a group your plans "
                     "do not drive stays on the last plan it had; a waist or arms handed back holds where it is (with "
                     "gravity compensation). There is no walking policy: the legs are always under a plan")
GAIN_BOUND = ("kp / kd: any values >= 0, as the real G1's LowCmd takes them; every torque still within the motor's "
              "torque-speed curve and peak torque. kp_max is only the simulator's numerical-stability bound (not a "
              "property of the real robot: the PD's damping is integrated implicitly, stable for any kd, so kd_max "
              "is null, no bound; its stiffness is explicit at the 1 ms step, stable while 1e-6 kp < 4 I, I the "
              "joint's effective inertia; kp_max = 4 I / h^2): a kp above it is clipped to it (the arbiter's event "
              "gain_clipped)")


def inside(lo: float, hi: float) -> list[float]:
    """A joint's range on the 4-digit grid, rounded inwards: every target within it is accepted."""
    return [float(np.ceil(lo * 1e4) / 1e4), float(np.floor(hi * 1e4) / 1e4)]


def venue_cameras(ev) -> list[dict]:
    """The venue's two views (scene.cameras), unless the event leaves them out (ThrowEvent.venue_cameras)."""
    return scene.cameras(ev.venue) if ev.venue_cameras else []


def robot_camera(W, c: dict) -> dict:
    """A robot camera (ThrowEvent.robot_cameras: camera, name, width, height) as the renderer draws it in the world's
    state now (World.camera: the robot model's camera)."""
    pos, Rc, fovy = W.camera(c["camera"])
    return {"name": c["name"], "pos": [float(x) for x in pos], "lookat": [float(x) for x in pos - Rc[:, 2]],
            "up": [float(x) for x in Rc[:, 1]], "fovy_deg": fovy, "width": int(c["width"]), "height": int(c["height"])}


def robot_camera_spec(W, c: dict) -> dict:
    """/spec of a robot camera: its image (size, vertical field of view, intrinsics) and its mount, the camera's pose
    in the frame of the link it is fixed on (the parent of its body); its world pose moves with that link."""
    from renderers.base import CameraDef
    m = W.model
    link = m.body(int(m.body_parentid[m.cam_bodyid[m.camera(c["camera"]).id]])).name
    pos, Rc, fovy = W.camera(c["camera"], frame=link)
    w, h = int(c["width"]), int(c["height"])
    r = lambda v: [round(float(x), 5) for x in v]
    return {"name": c["name"], "camera": c["camera"], "fovy_deg": fovy, "width": w, "height": h,
            **CameraDef(c["name"], (0, 0, 0), (1, 0, 0), fovy_deg=fovy, width=w, height=h).intrinsics(),
            "mount": {"link": link, "pos_m": r(pos), "forward": r(-Rc[:, 2]), "up": r(Rc[:, 1])},
            "moves": f"with the robot: the camera {c['camera']} of /spec robot.mjcf, fixed on its link {link}; in the "
                     f"link's frame it sits at mount.pos_m, looks along mount.forward with mount.up the image's up"}


def robot_spec(robot, cams=(), walking: bool = True) -> dict:
    """The robot as its maker would document it, from the robot library (bodies/unitree_g1): its joints in the
    arbiter's order (range, speed limit, peak torque, the motor's torque-speed curve), the joint groups (columns),
    the servo (the plan's law, the gains a plan runs at by default, the simulator's gain bound, the plan limits), the
    walking policy's command range (when the event walks: ThrowEvent.walking), the stand, where the implement is held,
    and its MJCF (the library's floating G1 without a hand, a site `grip` where the implement is held; its mesh files
    beside it in the seat)."""
    D = R.BODY.decl
    LL = D["lowlevel"]
    r4 = R.rounded
    out = {"robot": robot.name, "revision": R.BODY.revision, "mass_kg": D["body"]["mass_kg"],
           "joints": [{"name": j.name, "range": inside(j.lo, j.hi), "max_speed": j.speed, "max_torque": j.torque,
                       "motor": R.motor(j.name)} for j in robot.joints],
           "groups": {g: [int(i) for i in R.GROUPS[g]] for g in GROUPS},
           "servo": {"law": PLAN_LAW if walking else PLAN_LAW_STANDING, "kp": r4(READY_GAINS[0]),
                     "kd": r4(READY_GAINS[1]),
                     "kp_max": r4(gain_bounds()[0]),
                     "kd_max": None if np.isinf(gain_bounds()[1]).all() else r4(gain_bounds()[1]), "bound": GAIN_BOUND,
                     "max_rows": MAX_ROWS,
                     "plan_interval_steps": LL["min_plan_interval_steps"], "control_dt_s": 1.0 / RATE_HZ},
           "walk": {"command_max": list(WALK_MAX), "command_accel": D["limits"]["walk"].get("command_accel"),
                    "walker": WALKER, "policy": f"{WALKERS[WALKER]}; a walk command hands planned legs back to it "
                                                "first (0.3 s blend, then it holds still until the robot is stable)"},
           "stand": r4(robot.home), "hold": {"hand": robot.hand, "pos": list(robot.grip_pos),
                                             "quat": list(robot.grip_quat)},
           "fall_z_m": R.FALL_Z, "mjcf": player_model(robot, cams)}
    if not walking:
        out.pop("walk")
    return out


def make_sport(here: str, ev, match=Throws):
    """The event's sport; `match`: its match class (Throws or the plugin's subclass of it)."""
    from core.spec import load
    sport = ThrowSport(here, ev, load(here))
    sport.match = match
    return sport
