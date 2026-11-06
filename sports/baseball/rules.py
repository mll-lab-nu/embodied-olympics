"""Baseball rules engine for the 5-a-side robot game: referee events in, decisions out. A pure, deterministic,
JSON-serialisable state machine (standard library only, no physics): the world (referee.py) judges what happened on the
field and reports it here; this module applies the rules. Little League Baseball, Major Division (ages 9-12), 2026
("LL") where it differs from the MLB Official Baseball Rules 2026 ("OBR"); OBR otherwise; deviations D1-D16.

THE GAME
Two sides "A" and "B"; `first` bats in the top half of every inning (the visitors). Each side bats its `lineup` robots
(lineup ids 0..lineup-1 = the batting order) in turn (OBR 5.04(a)); a robot on base is that lineup member (real
runners). Runner ids (`rid`) are the batting side's lineup ids. Bases: 1, 2, 3 and 4 = home. A half-inning ends at 3
outs (OBR 5.09(e)), when the RUN_CAP-th run scores (D1), after its PITCH_CAP-th pitch (D15) or at its time limit (D13). INNINGS innings (D2);
level after them, up to EXTRA_INNINGS extra innings, each half begun with a runner on 2nd (D3); ahead after the top of
the last inning, home does not bat (7.01(g)(1)); home taking the lead in the bottom of the last inning (or of an extra
inning) ends the game at once, only the winning run counting except on a home run over the fence (7.01(g)(3)).
Level after the last extra inning: more hits, then fewer walks issued, then the lot (D3).

PHASES (`phase`)
  pitch  the pitcher has the ball; a pitch may be thrown. Runners may not leave their bases (LL 7.13).
  live   from the release: the pitch and the play after it (ball in play, runners may run once the pitch has
         reached the batter).
  dead   the ball is dead (a foul, a walk, a hit batter, an award, interference) or the half-inning is over.
The game starts in `pitch`. time() (the ball is back with the pitcher and no runner moves) ends a live play or a dead
ball and returns to `pitch` (also after a half-inning: the new half's first pitch). Game over: `over` (phase dead).

EVENTS IN (methods; the first argument is always t, match seconds, never decreasing)
  pitch_released(t)                    pitch -> live.
  no_pitch(t), balk(t)                 the ball slipped from the pitcher's hand and did not cross a foul line (D12):
                                       pitch -> dead; the bases empty no pitch, a runner on base a balk.
  delay(t, what)                       the fielding side ran out the pitch timer or dropped the ball (D14); report it
                                       before that pitch's events (none follow once it awarded the batter first).
  pitch_reached_batter(t)              runners may leave their bases from now (LL 7.13). Implied by pitch_result.
  runner_left_base(t, rid, base, overrun=False)
                                       rid stopped touching `base`. Before the pitch reached the batter: left early
                                       (LL 7.13). overrun=True: the batter-runner ran past 1st right after touching it
                                       (protected from tags until it touches a base, OBR 5.09(b)(4) Exception); report
                                       it again with overrun=False if it then attempts 2nd (5.09(b)(11)).
  pitch_result(t, kind, bunt=False, touched=False)
                                       kind: ball, called_strike, swinging_strike, foul, foul_tip (caught by
                                       definition), hbp, in_play (a batted ball, fair/foul still open). bunt: the
                                       batter bunted (a two-strike foul bunt is a strikeout; LL 7.13(c)). touched: the
                                       pitch touched the batter (a ball or a strike, no award; hbp: the award).
  catcher_caught(t, clean)             the catcher held the pitch (True) or not; decides a third strike.
  fair(t, infield=False)               the batted ball is fair; infield: it stayed in the infield (LL 7.13(c)).
  foul(t)                              the batted ball is foul (dead ball).
  fly_caught(t, fielder)               the batted ball was caught in flight (fair or foul): the batter is out.
                                       Report it at the first touch: runners touching their base then have tagged up.
  infield_fly(t)                       the umpire's infield-fly judgement (only when infield_fly_possible()).
  base_touched(t, rid, base)           rid touches `base` (4 = home).
  force_base(t, fielder, base)         a fielder holding the ball touches `base`: force outs and retouch appeals.
  tag(t, fielder, rid)                 a fielder holding the ball touches runner rid.
  out_of_play(t, kind, t_throw=None)   the ball left the field: kind "thrown" (2 bases from the base each runner
                                       last touched at t_throw, OBR 5.06(b)(4)(G)), "ground_rule_double" (a fair ball
                                       bouncing out: 2 bases from the pitch, 5.06(b)(4)(F)) or "home_run" (fair over
                                       the fence in flight: everyone scores, 5.05(a)(5), 5.06(b)(4)(A)).
  obstruction(t, rid, award)           rid obstructed: awarded base `award` (OBR 6.01(h)); rid = the batter at the
                                       plate: catcher's interference, the batter to 1st (6.01(c), 5.05(b)(3)).
  interference(t, rid, why=None, rule=None)
                                       rid interfered: out, ball dead (6.01(a)); the batter at the plate: 6.03(a)(3).
                                       why, rule: another interference's (the running lane 5.09(a)(11), the batter
                                       hitting out of its box 6.03(a)(1)).
  off_path(t, rid)                     rid ran more than 3 ft off its base path avoiding a tag: out, the ball live
                                       (5.09(b)(1)).
  time(t)                              the ball is back with the pitcher and no runner moves: the play ends.
  power(t, rid, role)                  a robot went over the power cap (D16; the world's meter): role "fielding"
                                       (any fielder; rid: its name, for the log), "batter" (the batter, or the
                                       batter-runner still holding its bat while its batted ball is in the air) or
                                       "runner" (rid on the field). Ignored while the ball is dead.
  time_limit(t)                        the half-inning's time limit is reached (the world measures the half's time):
                                       the ball is dead and the half is over (D13). Ignored when the half already
                                       ended (no pitch yet in the new half: the 3rd out, the cap in the same instant).
Runner events (runner_left_base, base_touched, tag, force_base, obstruction, interference, off_path) are ignored while
the ball is dead or the game is over; time() and time_limit() are taken in any phase and ignored after the game; the
others raise ValueError out of their phase and RuntimeError after the game.

DECISIONS OUT
Every event returns the list of decisions it caused; all are also kept in `log`. A decision is a dict
{"t", "inning", "top", "kind", "who", "rule", "text"} plus "base" where one is meant. Kinds:
  count (who = batter: the count after a pitch), out, run, run_void (a run that does not count), award (a base given),
  return (a runner sent back), batter_runner (the batter becomes a runner), left_early, retouch, infield_fly, hit,
  half_over (who = the side that batted), game_over (who = the winner; "tiebreak": runs, hits, walks or lot),
  placed_runner (who = the runner placed on 2nd at an extra half-inning's start: D3),
  power (who = the robot over the power cap: D16),
  no_pitch, balk (who = the batter), warning (who = the fielding side: D14).

QUERIES
  batting(), fielding(), batter (lineup id at the plate or None), next_batter(), bases() ([rid on 1st, 2nd, 3rd]),
  runners() (per runner: base last touched, start = base at the pitch, on a base, forced, must_retouch, protected,
  left_early, scored), forced(), must_retouch(), may_leave(rid), count() (balls, strikes, outs), infield_fly_possible(),
  over, winner(), tiebreak, state(log=True), Game.restore(state).

RULES (OBR unless marked LL)
  count: 4 balls = walk 5.05(b)(1); hit by pitch 5.05(b)(2), dead 5.06(c)(1) (a pitch touching the batter is dead also
    when it is a ball or a strike, 5.05(b)(2): the runners back, a strike held); 3 strikes 5.09(a)(2); a foul is a strike
    below 2 strikes, a bunted foul always (Definitions: Strike; two strikes: 5.09(a)(4)); a foul tip is a strike and
    the ball stays live (Definitions: Foul Tip); a foul is dead, runners return 5.06(c)(5).
  awards to the batter move only the forced runners 5.06(b)(3).
  dropped third strike (LL 6.09(b), OBR 5.05(a)(2)): the batter may run when 1st is unoccupied or there are 2 outs,
    otherwise out 5.09(a)(3).
  runners: LL 7.13 (may not leave until the pitch reaches the batter; penalty below); force 5.09(b)(6), removed when a
    following runner is put out; batter-runner 5.09(a)(10); tag off base 5.09(b)(4); overrunning 1st 5.09(b)(4)
    Exception, 5.09(b)(11); retouch after a caught fly 5.09(b)(5) and its appeal 5.09(c)(1); passing a preceding
    runner 5.09(b)(9); two runners on a base 5.06(a)(2); infield fly (Definitions, 5.09(a)(5)): 0-1 out, runners on
    1st and 2nd at the pitch, the batter out if fair, no force.
  awards: thrown out of play 5.06(b)(4)(G); ground-rule double 5.05(a)(6), 5.06(b)(4)(F); home run 5.05(a)(5);
    obstruction 6.01(h); interference 6.01(a), 6.03(a)(3); catcher's interference 6.01(c).
  runs 5.08(a) and the time play: no run scores on a play whose third out is made by the batter-runner before it
    touches 1st (the batter out included) or by a force out; any other third out (a tag, an appeal): the runs that
    crossed before it count. A run stays pending while such a third out is still possible. The third case, a
    preceding runner's appeal out (5.08(a)(3)), needs no code: a runner who must retouch cannot advance, and a runner
    getting past a preceding runner is out (5.09(b)(9)), so no following runner can have scored at that appeal.
  LL 7.13 (the 2026 text, as reproduced by baseballrulesacademy.com): the umpire flags the violation; the violation by
    one runner affects all runners; outs made on the play stand; (a) pitch not hit: runners not put out go back to
    the base held at the pitch; (b) pitch hit: runners not put out go back to that base or the nearest unoccupied
    base ahead of it, after the batter-runner keeps the base it reached; (c) a bunt, an infield hit or an uncaught
    third strike: no run can score (a runner pushed home is removed: no run, no out); if a base is open at the end,
    (a)/(b) apply. Implemented exactly so: all runs of a flagged play wait for its end (time() or the third out).

DEVIATIONS AND APPROXIMATIONS
  D1 Run cap: the half-inning also ends when the RUN_CAP-th run of the half counts; the play stops there and later runs
     of that play do not count (MLB and LL Majors: no limit; RUN_CAP = 5 is Little League's Minor Division five-run
     rule, the user's decision of 2026-11-03: "baseball can follow Little League").
  D2 INNINGS innings (LL 4.10: 6): compute and match length.
  D3 Extra innings as Little League's tournament tie-breaker (LL Tournament Rule 14, 2025: from the first extra
     inning each half begins with the player due to bat last in that half, the one before its leadoff batter, placed
     on 2nd; the user's decision of 2026-11-03), at most EXTRA_INNINGS of them for the match's length (OBR 7.01(b), LL:
     until decided); the placed runner is no hit and its run a run. Level after the last extra inning: more hits wins,
     then fewer walks issued (ball four: the pitching's control; the user's decision of 2026-10-31), then the lot drawn
     from the match seed before the game (no draws).
  D4 Ball four is a dead ball (OBR 5.05(b)(1): live): runners off base go back to the base they last touched, then
     the forced runners advance.
  D5 With 5 robots the due batter can be on base: it is skipped (its turn is lost) and the next robot bats.
  D6 time(): a batter-runner short of 1st and a runner still forced off its base are out (abandoning, 5.09(b)(2));
     of two runners holding one base the following one is out (5.06(a)(2)); any other runner off base returns to the
     base it last touched; retouch obligations lapse (appeals only while the ball is live: OBR 5.09(c) allows them
     until the next pitch). A runner who must retouch cannot advance until it has (so it never scores unretouched).
  D7 Bases are credited only in order: a touch that skips a base is ignored (no missed-base appeals needed).
  D8 A dead ball in a play (obstruction, interference, a throw out of play) ends the runners' liability: runners off
     base return to the base they last touched, a batter-runner short of 1st after a fair ball gets 1st, and runners
     sharing a base with a following runner are pushed one base (the forced advance). Approximates 6.01(h)(1) ("the
     bases they would have reached" is the world's `award` for the obstructed runner only). A batted ball still in
     the air at such a dead ball (or at time()) counts as fair.
  D9 LL 7.13 (b): the hit's base value is the base the batter-runner reached (LL 7.13 Note 2); the world says whether a
     fair ball stayed in the infield.
  D10 A thrown ball out of play awards 2 bases from the time of the throw always (5.06(b)(4)(G)'s first-throw-by-an-
     infielder case, from the time of the pitch, is not applied); retouch obligations lapse.
  D11 A hit: a fair ball (or home run / ground-rule double) on which the batter-runner touches 1st (or is still
     short of it when the play is stopped by the cap, a walk-off, a third out or the time limit) and no preceding
     runner is forced out (OBR 9.05 without the scorer's error judgement).
  D12 The only balk is the ball slipping from the pitcher's hand (OBR 6.02(a)(11); LL Majors' sources conflict on
     the others and the G1 makes no deceptive motions): not crossing a foul line (6.02(b) Comment: crossing one, a
     ball), with a runner on base a balk, each runner one base from its base at the pitch (6.02(a) Penalty), the
     bases empty no pitch; either way dead, the count unchanged. No pitched ball out of play (the backstop is a net).
  D13 A time limit per half-inning (new; MLB: none; the precedent: youth leagues' time limits): time_limit() makes the
     ball dead at once and ends the half. No further outs or advances: the runners hold where they are (no out for
     being off base or short of a base, no batter-runner out); a plate appearance not finished (a pending third
     strike included) is abandoned with no count change, so that batter leads off the side's next half (5.04(b)(2)).
     Every runner already across the plate scores (no third out can void it now; a play flagged under LL 7.13 is
     resolved as at its end), within the run cap (D1) and the walk-off (7.01(g)(3)). A batted ball not yet judged
     counts as fair (D8), except an infield fly: its plate appearance is abandoned too (no out, no hit). The hit:
     D11. Then the game goes on as after any half.
  D14 Delay of game (OBR 7.03(a)(2): a side's tactics palpably designed to delay the game forfeit it, the umpire
     warning first by custom; the numbers are ours): the fielding side running out the pitch timer (5.07(c)) or
     dropping the ball (D12) on DELAY_WARN pitches in a row in a half-inning is warned; from the DELAY_AWARD-th in a
     row on, each one awards the batter first base (the forced runners one base, dead) instead of the forfeit: the
     match is played to its end and still measures the batting (the user's decision of 2026-10-31). A pitch released
     in time ends the run.
  D15 A pitch cap per half-inning (new; the user's decision of 2026-10-31): the half also ends when the play of its
     PITCH_CAP-th pitch ends (pitch_released counts; a slipped ball does not). PITCH_CAP = 4 (RUN_CAP + 3) = 32 is 8
     walks: enough for a pitcher who walks every batter to force in the run cap's 5th run (D1), so a slow fielding
     side gains nothing by the clock (nor by walking every batter). A plate appearance not finished is abandoned as at the time limit (D13).
  D16 The power cap (new; the user's decision of 2026-10-31; robots.py POWER_PEAK_W over 10 ms, POWER_SUSTAINED_W over
     1 s: what the G1's battery can give): a robot over it commits a foul, judged as the pitcher's illegal acts are.
     The fielding side's: before the pitch is judged, the pitch is a ball and each runner advances one base from its
     base at the pitch (6.02(a) Penalty), the ball dead; after it (a play), the ball is dead and each runner, the
     batter-runner included, advances one base from the base it last touched. The batter's (or a batter-runner still
     holding the bat while its batted ball is in the air): the pitch is a strike (with two strikes a strikeout), the
     ball dead even if the bat met it, the runners back to their bases at the pitch. A runner's: out. Every side
     alike (the official opponent's levels and the BOSS too).
"""
from __future__ import annotations

import copy
import functools
import hashlib

SIDES = ("A", "B")
OTHER = {"A": "B", "B": "A"}
PITCH, LIVE, DEAD = "pitch", "live", "dead"
HOME = 4
INNINGS, RUN_CAP, LINEUP = 2, 5, 5
EXTRA_INNINGS = 2                         # D3: at most this many extra innings (LL Tournament Rule 14's runner on 2nd)
KINDS = ("ball", "called_strike", "swinging_strike", "foul", "foul_tip", "hbp", "in_play")
OUT_OF_PLAY = ("thrown", "ground_rule_double", "home_run")
DELAY_WARN, DELAY_AWARD = 2, 4           # D14: delays in a row in a half-inning: a warning, the batter to first
PITCH_CAP = 4 * (RUN_CAP + 3)            # D15: pitches per half-inning (8 walks: the run cap's 5th run forced in)
POWER_ROLES = ("fielding", "batter", "runner")   # D16
NULLIFY = ("batter", "force")            # third-out kinds after which no run of the play scores (5.08(a)(1)-(2))
FIELDS = ("innings", "run_cap", "lineup", "first", "lot", "t", "inning", "top", "outs", "balls", "strikes",
          "half_runs", "runs", "hits", "pa", "order", "batter", "pitched", "phase", "over", "win", "tiebreak",
          "on_field", "play", "halves", "delays", "walks", "half_pitches")


def draw_lot(seed) -> str:
    """The side the drawing of lots favours (D3's last resort), drawn from the match seed before the game."""
    return "AB"[int(hashlib.sha256(f"baseball-lot:{seed}".encode()).hexdigest(), 16) % 2]


def _event(over_ok: bool = False):
    """An event method: checks t, collects the decisions it causes and settles the runs it made final. over_ok: the
    event is ignored (returns []) after the game instead of raising RuntimeError."""
    def wrap(fn):
        @functools.wraps(fn)
        def run(self, t, *args, **kw):
            if t < self.t:
                raise ValueError(f"time goes backwards: {t} < {self.t}")
            if self.over:
                if over_ok:
                    return []
                raise RuntimeError("the game is over")
            self.t, self._new, halves = t, [], self.halves
            fn(self, *args, **kw)
            if not self.over and self.halves == halves:
                self._settle()
            return self._new
        return run
    return wrap


class Game:
    """One game. Report the referee's events (module docstring); read the queries and state()."""

    def __init__(self, innings: int = INNINGS, run_cap: int = RUN_CAP, lineup: int = LINEUP, first: str = "A", seed=0,
                 lot: str | None = None):
        if first not in SIDES or (lot is not None and lot not in SIDES) or lineup < 4 or innings < 1:
            raise ValueError("first/lot must be 'A' or 'B', lineup >= 4 (3 runners and a batter), innings >= 1")
        self.innings, self.run_cap, self.lineup, self.first = innings, run_cap, lineup, first
        self.lot = lot if lot is not None else draw_lot(seed)
        self.t = 0.0
        self.inning, self.top = 1, True
        self.outs = self.balls = self.strikes = self.half_runs = 0
        self.runs, self.hits, self.pa, self.walks = ({s: 0 for s in SIDES} for _ in range(4))   # walks: drawn by side
        self.order = {s: 0 for s in SIDES}              # the next batter's lineup id per side
        self.batter = None
        self.on_field: list[dict] = []
        self.play: dict = {}
        self.over, self.win, self.tiebreak, self.halves = False, None, None, 0
        self.log: list[dict] = []
        self._new: list[dict] = []
        self._start_half()
        self.phase = PITCH

    # ------------------------------------------------------------------ queries
    def batting(self) -> str:
        return self.first if self.top else OTHER[self.first]

    def fielding(self) -> str:
        return OTHER[self.batting()]

    def next_batter(self) -> int:
        """The lineup id at the plate, or the one due next (D5) between plate appearances."""
        return self.batter if self.batter is not None else self._due()

    def bases(self) -> list:
        """[rid on 1st, 2nd, 3rd] by the base each runner last touched (None: empty); of two on one base, the leader."""
        out = [None, None, None]
        for r in sorted(self._live(), key=lambda r: r["start"]):
            if 1 <= r["base"] <= 3:
                out[r["base"] - 1] = r["rid"]
        return out

    def runners(self) -> list[dict]:
        """The batting side's runners (the batter-runner has start 0): a JSON-able snapshot."""
        return [{"rid": r["rid"], "base": r["base"], "start": r["start"], "on_base": r["on"],
                 "forced": self._forced(r), "must_retouch": r["retouch"], "protected": r["protected"],
                 "left_early": r["early"], "scored": r["base"] == HOME} for r in self.on_field]

    def forced(self) -> list[int]:
        return [r["rid"] for r in self.on_field if self._forced(r)]

    def must_retouch(self) -> list[int]:
        return [r["rid"] for r in self.on_field if r["retouch"]]

    def may_leave(self, rid) -> bool:
        """LL 7.13: a runner may leave its base only once the pitched ball has reached the batter."""
        return self.phase == LIVE and self.play["reached"] and self._runner(rid) is not None

    def count(self) -> tuple[int, int, int]:
        return self.balls, self.strikes, self.outs

    def infield_fly_possible(self) -> bool:
        """Definitions: Infield Fly: a fair fly (not a bunt) with runners on 1st and 2nd (or loaded), 0 or 1 out."""
        p = self.play
        return (self.phase == LIVE and p["batted"] == "air" and not p["bunt"] and self.outs < 2
                and self._by_start(1) is not None and self._by_start(2) is not None)

    def winner(self) -> str | None:
        return self.win

    def state(self, log: bool = True) -> dict:
        """A JSON-serialisable snapshot (a copy): everything restore() needs; with the log if `log`."""
        s = {k: copy.deepcopy(getattr(self, k)) for k in FIELDS}
        if log:
            s["log"] = copy.deepcopy(self.log)
        return s

    @classmethod
    def restore(cls, state: dict) -> "Game":
        g = cls.__new__(cls)
        for k in FIELDS:
            setattr(g, k, copy.deepcopy(state[k]))
        g.log, g._new = copy.deepcopy(state.get("log", [])), []
        return g

    # ------------------------------------------------------------------ the pitch
    @_event()
    def pitch_released(self):
        self._release()

    def _release(self) -> None:
        if self.phase != PITCH:
            raise ValueError("a pitch needs phase 'pitch'")
        self.phase, self.pitched = LIVE, True
        self.half_pitches += 1                          # D15
        if not self.play["delay"]:
            self.delays = 0                             # D14: a pitch in time ends the run of delays

    @_event()
    def no_pitch(self):
        """D12: the ball slipped from the pitcher's hand, the bases empty: no pitch, the ball dead."""
        self._slipped()
        self._d("no_pitch", self.batter, "OBR 6.02(b) Comment (D12)", "the ball slipped from the pitcher's hand: no pitch")

    @_event()
    def balk(self):
        """D12: the ball slipped from the pitcher's hand, a runner on base: each runner one base, the ball dead."""
        self._slipped()
        self._d("balk", self.batter, "OBR 6.02(a)(11) (D12)", "the ball slipped from the pitcher's hand: a balk")
        for r in sorted(self.on_field, key=lambda r: -r["start"]):
            r["early"] = False                          # no pitch to leave early on
            self._set_base(r, r["start"] + 1, "OBR 6.02(a) Penalty", "balk: one base")
        self.play["early"] = False

    def _slipped(self) -> None:
        if self.phase != PITCH:
            raise ValueError("a slipped ball needs phase 'pitch'")
        self.phase, self.pitched = DEAD, True

    @_event()
    def delay(self, what: str):
        """D14: the fielding side ran out the pitch timer or dropped the ball (what: the umpire's words)."""
        if self.phase != PITCH:
            raise ValueError("a delay needs phase 'pitch'")
        self.delays += 1
        self.play["delay"] = True
        side = self.fielding()
        if self.delays >= DELAY_AWARD:
            self._award_batter(f"delay of game: {what}, {self.delays} pitches in a row", "D14 (OBR 7.03(a)(2))",
                               from_start=False)
        elif self.delays == DELAY_WARN:
            self._d("warning", side, "OBR 7.03(a)(2) (D14)", f"delay of game: {what}, {self.delays} pitches in a row "
                    f"(from the {DELAY_AWARD}th in a row in this half-inning each one awards the batter first base)")

    @_event()
    def pitch_reached_batter(self):
        self._need_live()
        self.play["reached"] = True

    @_event()
    def pitch_result(self, kind: str, bunt: bool = False, touched: bool = False):
        self._need_live()
        p = self.play
        if kind not in KINDS or p["judged"]:
            raise ValueError(f"one pitch result per pitch, one of {KINDS}")
        if touched and kind not in ("ball", "called_strike", "swinging_strike", "hbp"):
            raise ValueError(f"a pitch touching the batter is a ball, a strike or a hit by pitch, not {kind}")
        p["reached"] = p["judged"] = True
        p["bunt"] = bool(bunt)
        if touched and kind != "hbp":                   # dead at once, no award (5.05(b)(2), 5.06(c)(1)): the runners
            self._place_at_start("OBR 5.05(b)(2), 5.06(c)(1)")   # back; a strike held by definition (no dropped
            p["caught"] = True                                   # third strike)
        if kind == "ball":
            self.balls += 1
            self._count("ball")
            if self.balls == 4:
                self.walks[self.batting()] += 1         # D3: a tie goes to fewer walks issued
                self._award_batter("walk", "OBR 5.05(b)(1)", from_start=False)
        elif kind == "hbp":
            self._award_batter("hit by pitch", "OBR 5.05(b)(2), 5.06(c)(1)", from_start=True)
        elif kind == "foul":
            self._foul()
        elif kind == "in_play":
            p["batted"] = "air"
            self.on_field.append(self._new_runner(self.batter, 0))
        else:
            if kind == "foul_tip":
                p["caught"] = True
            if self.strikes < 2:
                self.strikes += 1
                self._count(kind.replace("_", " "))
            else:
                p["k_wait"] = True
                self._third_strike()

    @_event()
    def catcher_caught(self, clean: bool):
        self._need_live()
        p = self.play
        if p["caught"] is None:
            p["caught"] = bool(clean)
        if p["k_wait"]:
            self._third_strike()

    # ------------------------------------------------------------------ the batted ball
    @_event()
    def fair(self, infield: bool = False):
        self._need_batted()
        self._fair(infield)

    @_event()
    def foul(self):
        self._need_batted()
        self._foul()

    @_event()
    def fly_caught(self, fielder):
        self._need_batted()
        p = self.play
        p["batted"], p["force"] = "caught", False
        for r in self.on_field:
            if r["start"] >= 1 and not (r["on"] and r["base"] == r["start"]):
                r["retouch"], r["base"], r["on"], r["protected"] = True, r["start"], False, False
                r["touches"].append([self.t, r["start"]])
        rule = "OBR 5.09(a)(5) (infield fly)" if p["ifly"] else "OBR 5.09(a)(1)"
        self._remove_batter_runner()
        self._batter_out(f"fly ball caught by {fielder}", rule)

    @_event()
    def infield_fly(self):
        if not self.infield_fly_possible():
            raise ValueError("no infield fly here: 0-1 out, runners on 1st and 2nd, a batted ball in the air")
        self.play["ifly"] = True
        self._d("infield_fly", self.batter, "OBR Definitions: Infield Fly, 5.09(a)(5)",
                "infield fly, the batter is out if fair; runners are not forced")

    # ------------------------------------------------------------------ runners and fielders
    @_event(over_ok=True)
    def runner_left_base(self, rid, base: int, overrun: bool = False):
        r = self._runner(rid)
        if self.phase == DEAD or r is None or r["base"] == HOME:
            return
        p = self.play
        if not p["reached"] and r["start"] >= 1 and base == r["start"] and not r["early"]:
            r["early"] = p["early"] = True
            self._d("left_early", rid, "LL 7.13", "left the base before the pitch reached the batter (flagged)")
        if base == r["base"] and r["on"]:
            r["on"] = False
            if r["start"] == 0 and base == 1:
                r["protected"] = bool(overrun) and p["overrun_ok"]
                p["overrun_ok"] = False
        elif r["protected"] and base == 1 and not overrun:
            r["protected"] = False                      # turned towards 2nd: liable again (5.09(b)(11))

    @_event(over_ok=True)
    def base_touched(self, rid, base: int):
        r = self._runner(rid)
        if self.phase == DEAD or r is None or r["base"] == HOME or base not in (1, 2, 3, HOME):
            return
        if r["retouch"]:
            if base == r["start"]:
                r["retouch"], r["on"] = False, True
                r["touches"].append([self.t, base])
                self._d("retouch", rid, "OBR 5.09(b)(5)", f"retouched base {base}")
            return
        if base == r["base"]:
            r["on"], r["protected"] = True, False
            return
        if base not in (r["base"] + 1, r["base"] - 1) or base < max(1, r["start"]):
            return                                      # D7: bases are credited in order only
        r["base"], r["on"], r["protected"] = base, base < HOME, False
        r["touches"].append([self.t, base])
        if base == HOME:
            r["scored_t"] = self.t
        if r["start"] == 0 and base == 1:
            self.play["br_reached"] = self.play["overrun_ok"] = True
        self._check_passing()

    @_event(over_ok=True)
    def tag(self, fielder, rid):
        r = self._runner(rid)
        if self.phase == DEAD or r is None or r["base"] == HOME or r["protected"] or self.play["batted"] == "air":
            return                                      # (no fielder holds a ball in flight)
        if r["retouch"]:
            self._out(r, f"tagged by {fielder} before retouching after a caught fly", "OBR 5.09(b)(5)", "appeal")
        elif r["start"] == 0 and r["base"] == 0:
            self._out(r, f"batter-runner tagged by {fielder} before reaching 1st", "OBR 5.09(a)(10)", "batter")
        elif self._forced(r):
            self._out(r, f"forced runner tagged by {fielder}", "OBR 5.09(b)(6)", "force")
        elif not r["on"]:
            self._out(r, f"tagged by {fielder} off base", "OBR 5.09(b)(4)", "other")
        elif any(q is not r and q["on"] and q["base"] == r["base"] and q["start"] > r["start"] and not self._forced(q)
                 for q in self._live()):
            self._out(r, f"two runners on base {r['base']}: the following one, tagged by {fielder}",
                      "OBR 5.06(a)(2)", "other")

    @_event(over_ok=True)
    def force_base(self, fielder, base: int):
        if base not in (1, 2, 3, HOME):
            raise ValueError("base must be 1, 2, 3 or 4 (home)")
        if self.phase != LIVE or self.play["batted"] == "air":
            return
        halves = self.halves
        for r in [r for r in self.on_field if r["retouch"] and r["start"] == base]:
            self._out(r, f"appeal: {fielder} touched base {base} before the runner retouched", "OBR 5.09(c)(1)",
                      "appeal")
            if self.halves != halves:
                return
        for r in [r for r in self._live() if self._forced(r) and r["start"] + 1 == base]:
            if r["start"] == 0:
                self._out(r, f"{fielder} touched 1st before the batter-runner", "OBR 5.09(a)(10)", "batter")
            else:
                self._out(r, f"force out: {fielder} touched base {base}", "OBR 5.09(b)(6)", "force")

    # ------------------------------------------------------------------ dead balls and awards
    @_event()
    def out_of_play(self, kind: str, t_throw: float | None = None):
        self._need_live()
        p = self.play
        if kind not in OUT_OF_PLAY:
            raise ValueError(f"kind must be one of {OUT_OF_PLAY}")
        if kind == "thrown":
            if t_throw is None or t_throw > self.t or p["batted"] == "air":
                raise ValueError("a thrown ball out of play needs the throw's time t_throw <= t")
            for r in self._live():
                self._set_base(r, min(HOME, self._base_at(r, t_throw) + 2), "OBR 5.06(b)(4)(G)",
                               "thrown ball out of play: 2 bases from the time of the throw")
            self._dead_place(None, "OBR 5.06(b)(4)(G)")
            return
        if p["batted"] not in ("air", "fair") or p["ifly"]:
            raise ValueError("a batted ball out of play needs a fair (or still flying) batted ball")
        if p["batted"] == "air":
            self._fair(False)
        p["br_reached"], p["hr"] = True, kind == "home_run"
        gain, rule = (HOME, "OBR 5.05(a)(5), 5.06(b)(4)(A)") if kind == "home_run" else (2, "OBR 5.05(a)(6), "
                                                                                           "5.06(b)(4)(F)")
        for r in self._live():
            self._set_base(r, min(HOME, r["start"] + gain), rule, kind.replace("_", " "))
        self._dead_place(None, rule)

    @_event(over_ok=True)
    def obstruction(self, rid, award: int):
        if self.phase != LIVE:
            return
        halves = self.halves
        r = self._runner(rid)
        if r is None and rid == self.batter:
            self._award_batter("catcher's interference", "OBR 6.01(c), 5.05(b)(3)", from_start=True)
            return
        if r is None or r["base"] == HOME:
            return
        if not r["base"] < award <= HOME:
            raise ValueError("the award must be beyond the obstructed runner's last base")
        self._air_is_fair()
        if self.halves != halves or r not in self.on_field:
            return
        self._set_base(r, award, "OBR 6.01(h)", "obstructed")
        self._dead_place(None, "OBR 6.01(h) (D8)")

    @_event(over_ok=True)
    def interference(self, rid, why: str | None = None, rule: str | None = None):
        if self.phase != LIVE:
            return
        r = self._runner(rid)
        if r is None and rid == self.batter:
            rule = rule or "OBR 6.03(a)(3)"
            self._place_at_start(rule)
            self._batter_out(why or "batter's interference", rule)
            return
        if r is None or r["base"] == HOME:
            return
        halves = self.halves
        self._air_is_fair()
        if self.halves != halves or r not in self.on_field:
            return
        before_first = r["start"] == 0 and r["base"] == 0
        rule = rule or "OBR 6.01(a)"
        self._dead_place(r, f"{rule} (D8)")
        self._out(r, why or "interference", rule, "batter" if before_first else "other")

    @_event(over_ok=True)
    def off_path(self, rid):
        """5.09(b)(1): rid ran more than 3 ft from its base path to avoid a tag: out, the ball live."""
        r = self._runner(rid)
        if self.phase != LIVE or r is None or r["base"] == HOME or r["on"] or r["protected"]:
            return
        before_first = r["start"] == 0 and r["base"] == 0
        self._out(r, "more than 3 ft off its base path avoiding a tag", "OBR 5.09(b)(1)",
                  "batter" if before_first else "other")

    @_event(over_ok=True)
    def power(self, rid, role: str):
        """D16: a robot over the power cap (role: POWER_ROLES; module docstring)."""
        if role not in POWER_ROLES:
            raise ValueError(f"role must be one of {POWER_ROLES}")
        p = self.play
        if self.phase == DEAD:
            return
        if role == "runner":
            r = self._runner(rid)
            if self.phase != LIVE or r is None or r["base"] == HOME:
                return
            self._d("power", rid, "D16", "a runner over the power cap: out")
            self._out(r, "over the power cap", "D16", "batter" if r["start"] == 0 and r["base"] == 0 else "other")
            return
        if role == "batter":
            batting = rid == self.batter or (p["batted"] == "air" and any(r["rid"] == rid and r["start"] == 0
                                                                         for r in self.on_field))
            if not batting or (p["judged"] and p["batted"] != "air"):
                return
            if self.phase == PITCH:
                self._release()
            self._d("power", rid, "D16", "the batter over the power cap: a strike, the ball dead")
            p["batted"], p["ifly"], p["reached"], p["judged"] = None, False, True, True
            self._remove_batter_runner()
            self._place_at_start("D16")
            if self.strikes < 2:
                self.strikes += 1
                self._d("count", self.batter, "D16", f"strike (the power cap): {self.balls}-{self.strikes}, "
                        f"{self.outs} out")
            else:
                p["caught"] = True                      # a strike by penalty: no dropped third strike
                self._third_strike()
            return
        self._d("power", rid, "D16", "the fielding side over the power cap: one base to every runner"
                + ("" if p["judged"] else ", the pitch a ball"))
        if not p["judged"]:
            if self.phase == PITCH:
                self._release()
            p["reached"] = p["judged"] = True
            for r in sorted(self.on_field, key=lambda r: -r["start"]):
                r["early"] = False
                self._set_base(r, min(HOME, r["start"] + 1), "D16 (OBR 6.02(a) Penalty)", "one base")
            p["early"] = False
            self.phase = DEAD
            self.balls += 1
            self._d("count", self.batter, "D16", f"ball (the power cap): {self.balls}-{self.strikes}, {self.outs} out")
            if self.balls == 4:
                self.walks[self.batting()] += 1
                self._award_batter("walk", "OBR 5.05(b)(1)", from_start=False)
            return
        if p["k_wait"]:
            p["caught"] = True
            self._third_strike()
        halves = self.halves
        self._air_is_fair()
        if self.halves != halves:
            return
        for r in sorted(self._live(), key=lambda r: -r["base"]):
            self._set_base(r, min(HOME, r["base"] + 1), "D16", "one base")
        self._dead_place(None, "D16")

    @_event(over_ok=True)
    def time(self):
        if self.phase != PITCH:
            self._close_play()

    @_event(over_ok=True)
    def time_limit(self):
        """D13: the ball is dead, the runners hold, the runs across the plate count, the half is over."""
        if self.phase == DEAD and not self.pitched:
            return                                      # the half already ended; the new one has not begun
        p = self.play
        if p["batted"] == "air" and not p["ifly"]:
            self._fair(False)                           # D8: a batted ball not yet judged counts as fair
        if not self._score(self._play_runs()):
            self._end_half("time limit", "D13")

    # ------------------------------------------------------------------ the count and the batter
    def _count(self, what: str) -> None:
        self._d("count", self.batter, "OBR Definitions: Ball, Strike",
                f"{what}: {self.balls}-{self.strikes}, {self.outs} out")

    def _third_strike(self) -> None:
        p = self.play
        if p["caught"] is None:
            return                                      # wait for catcher_caught
        p["k_wait"], self.strikes = False, 3
        if p["caught"]:
            self._batter_out("strikeout", "OBR 5.09(a)(2)")
        elif self._by_start(1) is not None and self.outs < 2:
            self._batter_out("strikeout: third strike not caught, 1st occupied, fewer than 2 out",
                             "OBR 5.09(a)(3), LL 6.09(b)")
        else:
            b = self.batter
            self._d("batter_runner", b, "LL 6.09(b), OBR 5.05(a)(2)", "third strike not caught: the batter may run")
            self._end_pa()
            p["k_run"] = True
            self.on_field.append(self._new_runner(b, 0))
            self._force_on()

    def _fair(self, infield: bool) -> None:
        p = self.play
        p["batted"], p["infield"] = "fair", bool(infield)
        if p["ifly"]:
            self._remove_batter_runner()
            self._batter_out("infield fly, fair", "OBR 5.09(a)(5)")
            return
        self._d("batter_runner", self.batter, "OBR 5.05(a)(1)", "fair ball" + (" in the infield" if infield else ""))
        self._end_pa()
        self._force_on()

    def _air_is_fair(self) -> None:
        if self.play["batted"] == "air":
            self._fair(False)                           # D8: a batted ball never judged counts as fair

    def _foul(self) -> None:
        p = self.play
        p["batted"], p["ifly"] = "foul", False
        self._remove_batter_runner()
        self._place_at_start("OBR 5.06(c)(5)")
        if p["bunt"] and self.strikes == 2:
            self._batter_out("bunted foul on the third strike", "OBR 5.09(a)(4)")
            return
        two = self.strikes == 2
        self.strikes += not two
        self._count("foul" + (" with two strikes: no strike" if two else ""))

    def _award_batter(self, why: str, rule: str, from_start: bool) -> None:
        """Walk (D4), hit by pitch, catcher's interference: the batter to 1st, the forced runners one base, dead."""
        if from_start:
            self._place_at_start(rule)
        b = self.batter
        self._end_pa()
        r = self._new_runner(b, 0)
        self.on_field.append(r)
        self._set_base(r, 1, rule, why)
        self._dead_place(None, rule)

    def _end_pa(self) -> None:
        side = self.batting()
        self.pa[side] += 1
        self.order[side] = (self.batter + 1) % self.lineup
        self.batter, self.balls, self.strikes = None, 0, 0

    def _batter_out(self, why: str, rule: str) -> None:
        """The batter at the plate (not a runner) is out; the plate appearance ends."""
        b = self.batter
        self._end_pa()
        self._record_out(b, why, rule, "batter")

    def _due(self) -> int:
        """The next batter in the order not on base (D5)."""
        on = {r["rid"] for r in self.on_field}
        i = self.order[self.batting()]
        return next((i + k) % self.lineup for k in range(self.lineup) if (i + k) % self.lineup not in on)

    # ------------------------------------------------------------------ runners
    def _new_runner(self, rid: int, base: int) -> dict:
        return {"rid": rid, "start": base, "base": base, "on": base > 0, "retouch": False, "protected": False,
                "early": False, "scored_t": None, "touches": [[self.t, base]]}

    def _runner(self, rid) -> dict | None:
        return next((r for r in self.on_field if r["rid"] == rid), None)

    def _by_start(self, start: int) -> dict | None:
        return next((r for r in self.on_field if r["start"] == start), None)

    def _live(self) -> list[dict]:
        """Runners not yet home (still able to be put out by a play on them)."""
        return [r for r in self.on_field if r["base"] < HOME]

    def _remove_batter_runner(self) -> None:
        self.on_field = [r for r in self.on_field if r["start"] != 0]

    def _force_on(self) -> None:
        """The batter became a runner: the runners on consecutive bases from 1st are forced (5.09(b)(6))."""
        p, s = self.play, 1
        p["force"], p["chain"] = True, []
        while self._by_start(s) is not None:
            p["chain"].append(s)
            s += 1

    def _forced(self, r: dict) -> bool:
        """Forced now: the batter-runner short of 1st, or a chained runner short of its next base (a retreat
        reinstates the force) whose following runner is still live and pushing (else the force is removed)."""
        p = self.play
        if not p["force"] or r["base"] == HOME or r["base"] > r["start"]:
            return False
        if r["start"] == 0:
            return True
        return r["start"] in p["chain"] and self._pushing(r["start"] - 1)

    def _pushing(self, start: int) -> bool:
        f = self._by_start(start)
        return f is not None and (start == 0 or (start in self.play["chain"] and self._pushing(start - 1)))

    def _base_at(self, r: dict, t: float) -> int:
        base = r["start"]
        for tt, b in r["touches"]:
            if tt <= t:
                base = b
        return base

    def _set_base(self, r: dict, base: int, rule: str, why: str) -> None:
        """An award: r holds `base` without liability (4: it scores, pending _settle)."""
        r["base"], r["on"], r["retouch"], r["protected"] = base, base < HOME, False, False
        r["touches"].append([self.t, base])
        if base == HOME:
            r["scored_t"] = self.t
        self._d("award", r["rid"], rule, why, base=base)

    def _check_passing(self) -> None:
        """5.09(b)(9): a runner who gets past a preceding runner (credited with a later base) is out."""
        while True:
            rs = sorted(self.on_field, key=lambda r: r["start"])
            bad = next((f for i, f in enumerate(rs) for q in rs[i + 1:] if q["base"] < HOME and f["base"] > q["base"]),
                       None)
            if bad is None:
                return
            halves = self.halves
            self._out(bad, "passed a preceding runner", "OBR 5.09(b)(9)", "other")
            if self.halves != halves:
                return

    def _place_at_start(self, rule: str) -> None:
        """A dead ball on the pitch (foul, hit by pitch, batter's interference): runners back to their pitch bases."""
        for r in self.on_field:
            if r["start"] >= 1:
                if r["base"] != r["start"]:
                    self._d("return", r["rid"], rule, "back to its base at the pitch", base=r["start"])
                r.update(base=r["start"], on=True, retouch=False, protected=False, scored_t=None)
        self.phase = DEAD

    def _dead_place(self, skip: dict | None, rule: str) -> None:
        """D8: the ball is dead in a play: no liability; runners off base to their last base, a batter-runner short
        of 1st after a fair ball to 1st, and a runner sharing a base with a following one pushed ahead."""
        for r in self._live():
            if r is skip:
                continue
            r["on"], r["retouch"], r["protected"] = True, False, False
            if r["start"] == 0 and r["base"] == 0:
                self._set_base(r, 1, rule, "batter-runner awarded 1st on the dead ball")
        prev = -1
        for r in sorted(self.on_field, key=lambda r: r["start"]):
            if r is skip:
                continue
            if r["base"] <= prev:
                self._set_base(r, min(HOME, prev + 1), rule, "forced ahead by the runner behind")
            prev = r["base"]
        self.phase = DEAD

    # ------------------------------------------------------------------ outs, runs, the end of a play
    def _out(self, r: dict, why: str, rule: str, kind: str) -> None:
        """Runner r is out. kind (the time play): batter (the batter-runner before 1st), force, appeal, other."""
        self.on_field = [x for x in self.on_field if x is not r]
        if r["base"] == HOME:
            self._d("run_void", r["rid"], rule, "out after crossing the plate: no run")
        if kind == "force" and r["start"] >= 1:
            self.play["forced_out"] = True
        self._record_out(r["rid"], why, rule, kind)

    def _record_out(self, rid: int, why: str, rule: str, kind: str) -> None:
        self.outs += 1
        self._d("out", rid, rule, f"{why} ({self.outs} out)")
        if self.outs >= 3:
            self._third_out(kind)

    def _third_out(self, kind: str) -> None:
        """The time play (5.08(a)): which runs of the play still count, then the half is over."""
        halves = self.halves
        scorers = self._play_runs()
        if kind in NULLIFY:
            why = "third out by the batter-runner before 1st" if kind == "batter" else "third out by a force"
            for x in scorers:
                self._d("run_void", x["rid"], "OBR 5.08(a)", f"no run: {why}")
            scorers = []
        self._score(scorers)
        if self.halves == halves and not self.over:
            self._end_half("3 outs", "OBR 5.09(e)")

    def _play_runs(self) -> list[dict]:
        """The runners whose runs are now due, in scoring order (the LL 7.13 resolution on a flagged play)."""
        if self.play["early"]:
            return self._ll713()
        return sorted((r for r in self.on_field if r["base"] == HOME), key=lambda r: (r["scored_t"], -r["start"]))

    def _ll713(self) -> list[dict]:
        """LL 7.13 penalty (module docstring): outs stand; the batter-runner keeps its base (D9); every other runner
        not put out takes its pitch base or, pushed by the runner behind, the nearest base ahead; (c) no run."""
        p = self.play
        p["early"] = False                              # resolved once
        br = self._by_start(0)
        prev = br["base"] if br is not None else 0
        no_run = p["k_run"] or (p["batted"] == "fair" and (p["bunt"] or p["infield"]))
        scorers = []
        for r in sorted((r for r in self.on_field if r["start"] >= 1), key=lambda r: r["start"]):
            new = prev = min(HOME, max(r["start"], prev + 1))
            if new == HOME and no_run:
                self.on_field = [x for x in self.on_field if x is not r]
                self._d("run_void", r["rid"], "LL 7.13(c)", "left early: no run on a bunt, an infield hit or an "
                        "uncaught third strike; the runner is removed (no out)")
                continue
            if r["base"] != new:
                self._d("return" if new < r["base"] else "award", r["rid"], "LL 7.13",
                        "a runner left early: placed by the rule", base=new)
            r.update(base=new, on=new < HOME, retouch=False, protected=False)
            if new == HOME:
                r["scored_t"] = r["scored_t"] if r["scored_t"] is not None else self.t
                scorers.append(r)
        if br is not None and br["base"] == HOME:
            scorers.append(br)
        return sorted(scorers, key=lambda r: -r["start"])

    def _settle(self) -> None:
        """After each event: count the runs that nothing in this play can cancel any more, in crossing order."""
        p = self.play
        if self.phase == PITCH or p["early"] or p["batted"] == "air" or (
                self.phase == LIVE and (not p["judged"] or p["k_wait"])):
            return                                      # the play can still be cancelled (a foul, strike three, 7.13)
        ready = []
        for r in sorted((r for r in self.on_field if r["base"] == HOME), key=lambda r: (r["scored_t"], -r["start"])):
            if self.phase == LIVE and self._voidable(r):
                break
            ready.append(r)
        self._score(ready)

    def _voidable(self, r: dict) -> bool:
        """r's run could still be cancelled by a third out made by the batter-runner before 1st or by a force
        (5.08(a)) while enough runners can still be put out (the batter-runner short of 1st is forced)."""
        live = self._live()
        return self.outs + len(live) >= 3 and any(self._forced(x) for x in live)

    def _score(self, scorers: list[dict]) -> bool:
        """Count the runs in order; the run cap (D1) or a walk-off (7.01(g)(3)) stops the play: later runs are void.
        Returns True if the play stopped."""
        hr, side = self.play["hr"], self.batting()
        walkoff = False
        for i, r in enumerate(scorers):
            self.on_field = [x for x in self.on_field if x is not r]
            self.runs[side] += 1
            self.half_runs += 1
            self._d("run", r["rid"], "OBR 5.08(a)", f"run (A {self.runs['A']}, B {self.runs['B']})")
            cap = self.half_runs >= self.run_cap
            walkoff = (not self.top and self.inning >= self.innings
                       and self.runs[side] > self.runs[self.first])
            if cap or (walkoff and not hr):
                for x in scorers[i + 1:]:
                    self._d("run_void", x["rid"], "D1" if cap else "OBR 7.01(g)(3)",
                            "the play stopped at the " + ("run cap" if cap else "winning run"))
                if cap:
                    self._end_half(f"run cap ({self.run_cap} runs)", "D1")
                else:
                    self._game_over("walk-off", "OBR 7.01(g)(3)")
                return True
        if walkoff:
            self._game_over("walk-off home run", "OBR 7.01(g)(3)")
            return True
        return False

    def _close_play(self) -> None:
        """time(): the play ends (D6), the LL 7.13 resolution, the runs, the hit, then the next pitch."""
        p, halves = self.play, self.halves
        if self.phase == LIVE:
            if p["k_wait"]:
                p["caught"] = True                      # a third strike never reported dropped: caught
                self._third_strike()
            else:
                self._air_is_fair()
            if self.halves != halves:
                return
            self._abandon()
            if self.halves != halves:
                return
            for r in self._live():
                if not r["on"]:
                    self._d("return", r["rid"], "D6", "off base at time: back to its last base", base=r["base"])
                r["on"], r["retouch"], r["protected"] = True, False, False
        for r in self.on_field:
            r["retouch"] = False                        # D6: appeals end with the play
        if self._score(self._play_runs()):
            return
        self._credit_hit()
        self._next_pitch()

    def _abandon(self) -> None:
        """D6: at time, a batter-runner short of 1st, then any runner still forced, then the following runner of two
        on one base, is out."""
        halves = self.halves
        br = next((r for r in self._live() if r["start"] == 0 and r["base"] == 0), None)
        if br is not None:
            self._out(br, "batter-runner did not reach 1st (time)", "OBR 5.09(b)(2) (D6)", "batter")
        while self.halves == halves:
            f = sorted((r for r in self._live() if self._forced(r)), key=lambda r: r["start"])
            if not f:
                break
            self._out(f[0], "forced runner did not reach its base (time)", "OBR 5.09(b)(6) (D6)", "force")
        while self.halves == halves:
            live = sorted(self._live(), key=lambda r: r["start"])
            dup = next((f for i, f in enumerate(live) for q in live[i + 1:] if f["base"] == q["base"]), None)
            if dup is None:
                break
            self._out(dup, "two runners on one base at time: the following one", "OBR 5.06(a)(2) (D6)", "other")

    def _credit_hit(self) -> None:
        p = self.play
        br = self._by_start(0)
        running = br is not None and br["base"] == 0     # short of 1st when the play is stopped (cap, walk-off, out)
        if p["batted"] == "fair" and (p["br_reached"] or running) and not p["forced_out"] and not p["hit_done"]:
            p["hit_done"] = True
            side = self.batting()
            self.hits[side] += 1
            self._d("hit", br["rid"] if br else (self.order[side] - 1) % self.lineup, "D11", "hit")

    # ------------------------------------------------------------------ pitches, halves, the game
    def _new_play(self) -> dict:
        return {"reached": False, "judged": False, "batted": None, "bunt": False, "infield": False, "ifly": False,
                "force": False, "chain": [], "early": False, "caught": None, "k_wait": False, "k_run": False,
                "hr": False, "br_reached": False, "overrun_ok": False, "forced_out": False, "hit_done": False,
                "delay": False}

    def _next_pitch(self) -> None:
        """The ball is back with the pitcher: the runners hold their bases, the next pitch (and batter); the half over
        after its PITCH_CAP-th pitch (D15)."""
        if self.half_pitches >= PITCH_CAP:              # a plate appearance not finished is abandoned (as D13)
            self._end_half(f"the half-inning's {PITCH_CAP}th pitch", "D15")
            return
        self.play = self._new_play()
        if self.batter is None:
            self.batter = self._due()
        for r in self.on_field:
            r.update(start=r["base"], on=True, retouch=False, protected=False, early=False, scored_t=None,
                     touches=[[self.t, r["base"]]])
        self.phase = PITCH

    def _start_half(self) -> None:
        self.outs = self.balls = self.strikes = self.half_runs = 0
        self.on_field, self.play = [], self._new_play()
        self.batter, self.pitched = self._due(), False  # pitched: a pitch released in this half (D13)
        self.delays = 0                                 # D14: delays in a row by the fielding side
        self.half_pitches = 0                           # D15: pitches released in this half
        if self.inning > self.innings:                  # D3: an extra inning: the half's last due batter on 2nd
            rid = (self.batter - 1) % self.lineup
            self.on_field.append(self._new_runner(rid, 2))
            self._d("placed_runner", rid, "LL Tournament Rule 14 (D3)", "extra inning: the batter due last placed on 2nd",
                    base=2)

    def _end_half(self, why: str, rule: str) -> None:
        self._credit_hit()
        self._d("half_over", self.batting(), rule, why)
        self.halves += 1
        home, away = self.runs[OTHER[self.first]], self.runs[self.first]
        if self.inning >= self.innings and (home > away or not self.top) and (
                self.top or home != away or self.inning >= self.innings + EXTRA_INNINGS):
            self._game_over("home leads after the top half" if self.top else "end of the game",
                            "OBR 7.01(g)" if home != away else "D3")
            return
        if not self.top:
            self.inning += 1
        self.top = not self.top
        self._start_half()
        self.phase = DEAD

    def _game_over(self, why: str, rule: str) -> None:
        self._credit_hit()
        a, b = self.runs["A"], self.runs["B"]
        ha, hb = self.hits["A"], self.hits["B"]
        if a != b:
            self.win, self.tiebreak = ("A" if a > b else "B"), "runs"
        elif ha != hb:
            self.win, self.tiebreak = ("A" if ha > hb else "B"), "hits"
        elif self.walks["A"] != self.walks["B"]:        # D3: walks issued by A are the walks B drew
            self.win, self.tiebreak = ("A" if self.walks["B"] < self.walks["A"] else "B"), "walks"
        else:
            self.win, self.tiebreak = self.lot, "lot"
        self.over, self.phase = True, DEAD
        self.halves += 1
        self._d("game_over", self.win, rule, f"{why}: {self.win} wins on {self.tiebreak} (runs {a}-{b}, hits "
                f"{ha}-{hb}, walks issued {self.walks['B']}-{self.walks['A']})", tiebreak=self.tiebreak)

    # ------------------------------------------------------------------ helpers
    def _need_live(self) -> None:
        if self.phase != LIVE:
            raise ValueError(f"needs phase 'live' (now {self.phase!r})")

    def _need_batted(self) -> None:
        self._need_live()
        if self.play["batted"] != "air":
            raise ValueError("needs a batted ball not yet judged (pitch_result 'in_play')")

    def _d(self, kind: str, who, rule: str, text: str, **extra) -> None:
        d = {"t": self.t, "inning": self.inning, "top": self.top, "kind": kind, "who": who, "rule": rule,
             "text": text, **extra}
        self.log.append(d)
        self._new.append(d)
