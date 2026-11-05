"""The reference's fielders give the other side's runners their ways (OBR 6.01(h)), with the same geometry as the
others' (builtin_players cover_wait, cover_spot, yield_spot, clear_spots).

The coverer on first (builtin_players.Reference.cover_cmd): with a runner on first forced by a ground ball, the first
baseman walks from its station off the bag to cover_wait and waits there until a teammate holds the ball, then to the
bag's inner half (cover_spot), on either walk waiting off the first-second path (yield_spot) until the runner is
guessed past (runner_guess, from the referee's bases and when it was seen leaving first: it sees no robot of the other
side's). While the runner is off its base and not BODY past the coverer, the coverer is never within the referee's
OBSTRUCT_M of that path; it is on the bag afterwards, and the holder's throw is aimed there. Kinematic: its robots'
moves taken in straight lines at WALK (turns at once), the runner at RUNNER_GUESS or slower (the 20 matches' obstructed
runners from first made 0.30-0.56 m in a second, 11-02) leaving its base at the contact or later (guessed from the
contact until 11-02, a slow or late runner was taken for past: (0.45, 0) and (0.3, 1) failed). While the batted ball
is in the air (rules: "air" until it is fair; a ground ball before its first bounce) the runner on first is not forced,
yet runs: the coverer waits outside for it as well (1 m/s, 0.5 s late). Until 11-02 it set off for the inside spot at
the contact, across that runner's way: all 26 of the reference's first-baseman obstruction awards on the first-second
path in 20 L2/L3 matches (a672b966f) began so.

A fielder with nothing to do in a runner's way (clear_spots): the shortstop at its station (1 m beside the
second-third path) steps out to CLEAR_M + CLEAR_OUT from it before the runner from second comes by (the reference's
idle fielders stood still until 11-02)."""
import math
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig

HERE = Path(__file__).resolve().parents[1]
SPORT = load_plugin(str(HERE / "plugin.py"))
HIGH = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="high")

import builtin_players as BP  # noqa: E402  (the sport's directory is on the path once the plugin is loaded)
import field as F  # noqa: E402
import reference_check as RC  # noqa: E402
import referee  # noqa: E402

VIEW = 0.05                     # s between views
HOLD = 7.0                      # s after the contact: the pitcher holds the ball (by the mound, 14 m from first: it
                                # walks the ball into its throw's reach first)
END = 20.0                      # s after the contact
BODY = 0.3                      # m: a runner this far past the coverer along the path has passed it (their bodies)


def play(ref, runners, until, holder=None, batted="fair"):
    """Views every VIEW s from the contact to `until`: runners(t) -> the referee's runners; holder (role, from t) holds
    the ball; batted: the referee's batted ball ("fair", "air"). Yields (t, positions, the command)."""
    pos = {"pitcher": np.array([F.PITCH - 0.5, 0.0]),
           **{r: np.array(xy) for r, xy in zip(("first", "short", "centre"), F.default_stations())}}
    goal = {r: p.copy() for r, p in pos.items()}
    yaw = {r: 0.0 for r in pos}
    t = 0.0
    while t < until:
        game = {"stage": "play", "batted": batted, "batting": "opponent", "outs": 0, "runners": runners(t)}
        robots = {r: {"x": float(p[0]), "y": float(p[1]), "yaw": yaw[r],
                      "holding": "ball" if holder and r == holder[0] and t >= holder[1] else None}
                  for r, p in pos.items()}
        cmd = ref.act({"state": {"world": "running", "t_sim": t, "game": game, "robots": robots}, "observation": {}})
        if cmd and cmd["type"] == "move":
            goal[cmd["entity"]] = np.array([cmd["x"], cmd["y"]])
            if cmd.get("face") is not None:
                yaw[cmd["entity"]] = float(cmd["face"])
        for r, p in pos.items():                                # each robot WALK m/s straight to its goal
            d = goal[r] - p
            n = float(np.linalg.norm(d))
            pos[r] = goal[r].copy() if n <= BP.WALK * VIEW else p + d / n * BP.WALK * VIEW
        yield t, pos, cmd
        t += VIEW


def test_the_coverer_waits_off_the_path_for_the_runner_from_first():
    for speed, late, forced in ((BP.RUNNER_GUESS, 0.0, True), (BP.RUNNER_GUESS, 1.0, True), (0.45, 0.0, True),
                                (0.3, 1.0, True), (1.0, 0.5, False)):
        coverer_waits(speed, late, forced)


def coverer_waits(speed, late, forced):
    ball = (1.2 * F.BASE, 0.6 * F.BASE, 0.04)                   # the shortstop's ball
    ref = BP.Reference(SPORT.spec(HIGH, "A", None), "A", eye=RC.TruthEye(lambda: ball))
    first, second = np.array(F.base_xy(1)), np.array(F.base_xy(2))
    u = (second - first) / np.linalg.norm(second - first)

    def runners(t):
        s_run = speed * max(0.0, t - late)                      # the runner's way from first's middle
        return [{"name": "r1", "base": 1, "on_base": s_run < F.BAG / 2, "forced": forced},
                {"name": "b", "base": 0, "on_base": False, "forced": True}]

    closest, waited, throw = math.inf, None, None
    for t, pos, cmd in play(ref, runners, END, holder=("pitcher", HOLD), batted="fair" if forced else "air"):
        s_run = speed * max(0.0, t - late)
        c = pos["first"]
        if F.BAG / 2 <= s_run <= float((c - first) @ u) + BODY:  # off its base, not past the coverer yet
            closest = min(closest, F._to_segment(tuple(c), first, second))
        if t < HOLD:
            waited = c.copy()
        if cmd and cmd["type"] == "throw":
            throw = ref.throw, pos["pitcher"].copy()
    assert closest >= referee.OBSTRUCT_M, (speed, late, forced, closest)
    assert np.linalg.norm(waited - BP.cover_wait(first, outside=True)) < 0.05, (speed, late, waited)     # off the bag till held
    assert np.linalg.norm(pos["first"] - first) < 0.3, (speed, late, pos["first"])         # then on the bag's inner half
    (th, at) = throw
    (cx, cy), _ = BP.cover_spot(first, at)
    miss = min(np.linalg.norm(BP.path(th["from"], BP.THROW_SPEED, th["el"], th["az"], s) - (cx, cy, BP.CATCH_Z))
               for s in np.linspace(0.0, 3.0, 3001))
    assert miss < 0.05, (speed, late, miss)                     # the throw at the bag's coverer spot


def test_an_idle_fielder_steps_out_of_the_way_of_the_runner_from_second():
    ball = (2.2 * F.BASE, 0.0, 0.04)                             # deep centre: no infielder's ball
    ref = BP.Reference(SPORT.spec(HIGH, "A", None), "A", eye=RC.TruthEye(lambda: ball))
    second, third = np.array(F.base_xy(2)), np.array(F.base_xy(3))
    u = (third - second) / np.linalg.norm(third - second)

    def runners(t):
        s_run = BP.RUNNER_GUESS * t
        return [{"name": "r2", "base": 2, "on_base": s_run < F.BAG / 2, "forced": False}]

    out = BP.CLEAR_M + BP.CLEAR_OUT - 1e-6
    closest, start, ahead = math.inf, None, None
    for t, pos, _ in play(ref, runners, 8.0):
        s = pos["short"]
        start = s.copy() if start is None else start
        gap = float((s - second) @ u) - BP.RUNNER_GUESS * t     # the runner this far behind it along the path
        if ahead is None and F._to_segment(tuple(s), second, third) >= out:
            ahead = gap
        if ahead is not None and gap >= -BODY:
            closest = min(closest, F._to_segment(tuple(s), second, third))
    assert ahead is not None and ahead > 1.0, ahead                             # out with the runner well behind
    assert closest >= out, closest                                              # and out till it passed
    left = lambda p: float(u[0] * (p - second)[1] - u[1] * (p - second)[0])   # noqa: E731
    assert left(pos["short"]) * left(start) > 0                                 # on its own side
