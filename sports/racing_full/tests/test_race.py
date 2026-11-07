"""racing_full format race (racing-full-5, grandprix.py): one test per referee call (contact blame by each rule,
track limits, the barrier, stopped cars, blue flags, weaving, formation), the classification and points, the batched
physics against Car.apply, the plugin's race match (park, failsafe, retire, ranking, observation, spec), the practice
world's hooks, the series feed hook, and races of six practice racers in process. The [[exploits]] entries of format
race (E8-E15) name tests here. Run alone (in the sport's image): python3 -m core.testkit tests
sports/racing_full/plugin.py, or python3 sports/racing_full/tests/test_race.py."""

import importlib.util
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[1]))

from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
import car as C  # noqa: E402  (the plugin's directory is on sys.path now)
import grandprix as GP  # noqa: E402

sys.path.insert(0, str(HERE / "practice_player"))
import racer as RACER  # noqa: E402
sys.path.insert(0, str(HERE))
try:
    import series_stats as SS  # noqa: E402  (a runner-host module: tools/check's sim leaves it out, sportlib.NOT_IN_SIM)
except ImportError:
    SS = None

DT = GP.DT


def race_cfg(seed=1, laps=1, **params):
    return MatchConfig(sport="racing_full", format="race", seats=GP.SEATS, seed=seed, first="A", level=0,
                       action_level="low", params={"laps": laps, **params})


# ------------------------------------------------------------------ helpers (no physics: the referee's own state)
def straight_index(w, need_m=400.0):
    """A centre-line index in the middle of a straight at least need_m long (|curvature| < STRAIGHT_K)."""
    k = np.abs(w.tr.kappa) < GP.STRAIGHT_K
    n, run, best = w.tr.n, 0, (0, 0)
    for j in range(2 * n):
        run = run + 1 if k[j % n] else 0
        if run > best[0]:
            best = (run, j)
    assert best[0] * w.tr.ds >= need_m, best
    return (best[1] - best[0] // 2) % n


def put(w, s, prog, lat=0.0, idx=None):
    st = w.st[s]
    st['prog'], st['lat'] = float(prog), float(lat)
    st['idx'] = int(idx if idx is not None else int(prog % w.tr.length // w.tr.ds) % w.tr.n)


def history(w, s, rows):
    """rows: [(prog, lat, v, brake)] oldest first, the last ones the referee looks at."""
    w.hist[s].clear()
    for r in rows:
        w.hist[s].append(tuple(float(x) for x in r))


def steady(w, s, prog, lat, v=30.0, n=GP.HISTORY):
    history(w, s, [(prog - v * DT * (n - 1 - i), lat, v, 0.0) for i in range(n)])
    put(w, s, prog, lat)


def world(seed=1, laps=1, field=None):
    w = GP.RaceWorld(seed, laps=laps, field=field)
    w.unit_k = w.k = 2000
    w.t_green, w.flag = 1.0, 'green'
    return w


# ------------------------------------------------------------------ contact blame, one test per rule
def test_blame_rejoining():
    w = world()
    steady(w, 'A', 500.0, 1.0); steady(w, 'B', 500.0, -1.0)
    w.st['A']['last_out_k'] = w.unit_k - 50          # A came back from beyond the track limits 0.5 s ago
    assert w.blame('A', 'B')[:2] == ('A', 'rejoining')
    w.st['B']['last_out_k'] = w.unit_k - 50          # both: not this rule
    assert w.blame('A', 'B')[1] != 'rejoining'


def test_blame_cut_in():
    w = world()
    n = int(round(GP.WINDOW_S / DT))
    steady(w, 'B', 500.0, 0.0)
    rows = [(500.0 - 30 * DT * (n - 1 - i), 2.4 - 1.4 * i / (n - 1), 30.0, 0.0) for i in range(n)]
    history(w, 'A', rows); put(w, 'A', 500.0, 1.0)  # A moved 1.4 m sideways into B, which kept its line
    fault, rule, nums = w.blame('A', 'B')
    assert (fault, rule) == ('A', 'cut-in'), (fault, rule, nums)
    assert w.blame('B', 'A')[:2] == ('A', 'cut-in')  # the order of the pair does not matter


def test_blame_cut_in_needs_the_other_to_keep_its_line():
    w = world()
    n = int(round(GP.WINDOW_S / DT))
    history(w, 'A', [(500.0, 2.4 - 1.4 * i / (n - 1), 30.0, 0.0) for i in range(n)]); put(w, 'A', 500.0, 1.0)
    history(w, 'B', [(500.0, 0.0 + 0.6 * i / (n - 1), 30.0, 0.0) for i in range(n)]); put(w, 'B', 500.0, 0.6)
    assert w.blame('A', 'B')[1] != 'cut-in'           # both moved towards each other


def test_blame_car_behind():
    w = world()
    steady(w, 'A', 500.0, 0.0); steady(w, 'B', 505.0, 0.0)   # B 5 m ahead in A's line: A ran into it
    assert w.blame('A', 'B')[:2] == ('A', 'car behind')
    assert w.blame('B', 'A')[:2] == ('A', 'car behind')


def test_blame_brake_test():
    w = world()
    i = straight_index(w)
    s0 = i * w.tr.ds
    steady(w, 'A', s0 - 5.0, 0.0, v=30.0)
    n = int(round(GP.BRAKE_WINDOW_S / DT))           # B (ahead, on a straight) braked 8 m/s^2 for 0.5 s for no corner
    history(w, 'B', [(s0 - 2.0 + 0.3 * k, 0.0, 34.0 - 8.0 * GP.BRAKE_WINDOW_S * k / (n - 1), 1.0) for k in range(n)])
    put(w, 'B', s0, 0.0, idx=i)
    assert float(np.min(w.plan_v[(i + np.arange(15)) % w.tr.n])) > 40.0
    assert w.blame('A', 'B')[:2] == ('B', 'brake test')


def squeeze_setup(b_ahead_m, b_lat):
    """A (lat 0.5) moved 0.7 m towards B over the look-back, B kept its line b_ahead_m ahead along the track (no cut-in:
    A started 2.2 m or more off B's line); the cars stand at those places (the view check reads their poses)."""
    w = world()
    i, ds, n = straight_index(w), w.tr.ds, int(round(GP.WINDOW_S / DT))
    j = (i + int(round(b_ahead_m / ds))) % w.tr.n
    place(w, 'A', i, 0.5); place(w, 'B', j, b_lat)
    pa, pb = w.st['A']['prog'], w.st['B']['prog']
    history(w, 'A', [(pa, 1.2 - 0.7 * k / (n - 1), 30.0, 0.0) for k in range(n)]); put(w, 'A', pa, 0.5, idx=i)
    steady(w, 'B', pb, b_lat)
    return w


def test_blame_squeeze_and_incidental():
    w = squeeze_setup(1.0, -1.7)                      # alongside, B's nose ahead: A squeezed a car it could see
    assert w.blame('A', 'B')[:2] == ('A', 'squeeze')
    w2 = world()
    steady(w2, 'A', 500.0, 1.0); steady(w2, 'B', 501.0, -1.0)
    assert w2.blame('A', 'B')[:2] == (None, 'incidental')


def test_squeeze_needs_the_other_car_in_view():
    """E23 (the review of 11-05, item 4): the cars see only ahead (one front camera, no side or rear view), so a car that
    moves over onto a car beside and behind it, outside its camera's view, is not called for a squeeze (incidental);
    the same move with the other car's nose in view is."""
    w = squeeze_setup(-2.5, -1.7)                     # B 2.5 m back (still alongside): its nose 69 deg off A's heading
    assert abs(w.gap('A', 'B')) < GP.OVERLAP_M and not w.in_view('A', 'B') and w.in_view('B', 'A')
    fault, rule, nums = w.blame('A', 'B')
    assert (fault, rule) == (None, 'incidental') and nums['other_in_view'] is False, (fault, rule, nums)
    w = squeeze_setup(1.0, -1.7)
    assert w.in_view('A', 'B') and w.blame('A', 'B')[:2] == ('A', 'squeeze')


def place(w, s, idx, lat, v=0.0):
    """Teleport car s to centre-line index idx, lat m off the centre line, facing along the track at speed v."""
    tr, c, d = w.tr, w.cars[s], w.data
    p = tr.xy[idx] + tr.normal[idx] * lat
    yaw = float(tr.psi[idx])
    d.qpos[c.qadr:c.qadr + 7] = [p[0], p[1], c.p['h_cg'], math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    d.qvel[c.vadr:c.vadr + 6] = [v * math.cos(yaw), v * math.sin(yaw), 0, 0, 0, 0]
    c.reset()
    for k in range(4):
        c.omega[k] = v / c.p['r_wheel']
    mujoco.mj_forward(w.model, d)
    st = w.st[s]                                      # the projection searches near the last index: start it there
    st['idx'], st['prog'] = int(idx), float(idx * tr.ds)
    st['prog'] = w._project(s)


def test_exploit_ramming_is_penalised_then_disqualified():
    """E8: driving into the car ahead: the car behind is at fault, 5 s; the third time the black flag."""
    w = GP.RaceWorld(1, laps=3, field=('A', 'B'))
    w.t_green, w.flag = 0.0, 'green'
    i = straight_index(w, 500.0) - 60
    calls = []
    for hit in range(3):
        j = (i + 40 * hit) % w.tr.n
        place(w, 'A', (j + 4) % w.tr.n, 0.0, v=10.0)    # A 16 m ahead at 10 m/s, B at 25 m/s right behind it
        place(w, 'B', j, 0.0, v=25.0)
        for s in ('A', 'B'):
            w.hist[s].clear()
        w.set_command(dict(throttle=0.2, brake=0.0, steer=0.0, gear=2), 'A')
        w.set_command(dict(throttle=0.6, brake=0.0, steer=0.0, gear=3), 'B')
        for _ in range(250):
            calls += w.step()
            if w.st['B']['status'] != 'running':
                break
        w.last_touch.clear()
    contacts = [e for e in calls if e['type'] == 'contact']
    assert len(contacts) >= 2, calls
    assert all(e['at_fault'] == 'B' and e['rule'] == 'car behind' for e in contacts), contacts
    assert w.st['B']['status'] == 'dsq' and w.st['B']['at_fault'] == GP.CONTACT_DSQ, w.st['B']
    assert w.penalty_s('B') == 2 * GP.PEN_S and w.penalty_s('A') == 0
    assert w.classification()[-1] == 'B'               # disqualified: last, no points
    assert w.points()['B'] == 0


def test_contact_rearm_one_incident():
    """A pair that touches, bounces apart and touches again within CONTACT_REARM_S is one incident (one call);
    a touch after that is a new one."""
    w = GP.RaceWorld(1, laps=1, field=('A', 'B'))
    w.t_green, w.flag = 0.0, 'green'
    i = straight_index(w)
    w.unit_k = 1000

    def touch(apart=False):
        place(w, 'A', i, 0.0)
        place(w, 'B', (i + (40 if apart else 1)) % w.tr.n, 0.0)   # 4 m ahead: the bodies overlap
        steady(w, 'A', w.st['A']['prog'], 0.0); steady(w, 'B', w.st['B']['prog'], 0.0)
        return [e for e in w._contacts() if e['type'] == 'contact']

    assert len(touch()) == 1
    assert touch(apart=True) == []
    w.unit_k += int(0.5 * GP.CONTACT_REARM_S / DT)
    assert touch() == []                               # again within the rearm time: the same incident
    touch(apart=True)
    w.unit_k += int(1.5 * GP.CONTACT_REARM_S / DT)
    assert len(touch()) == 1


def contact_behind(w):
    """A touches B from behind (A at fault, 'car behind'): the bodies overlap, B 4 m ahead in A's line."""
    i = straight_index(w)
    w.unit_k = 1000
    place(w, 'A', i, 0.0)
    place(w, 'B', (i + int(round(4.0 / w.tr.ds))) % w.tr.n, 0.0)
    steady(w, 'A', w.st['A']['prog'], 0.0); steady(w, 'B', w.st['B']['prog'], 0.0)
    ev = w._contacts()
    assert [(e['at_fault'], e['rule']) for e in ev if e['type'] == 'contact'] == [('A', 'car behind')], ev
    return ev


def test_exploit_taking_out_a_rival_disqualifies():
    """E17: knocking a car off (it hits the barrier or is stopped within 5 s of an at-fault contact) disqualifies
    the car at fault: no points, so taking out the series leader never pays; a car that parks or leaves after the
    contact costs the other nothing (no car can sacrifice itself to have a rival disqualified)."""
    w = GP.RaceWorld(1, laps=1, field=('A', 'B'))
    w.t_green, w.flag = 0.0, 'green'
    contact_behind(w)
    assert w.penalty_s('A') == GP.PEN_S and w.st['A']['status'] == 'running'
    w.unit_k += int(2.0 / DT)
    ev = w.retire('B', 'barrier')
    assert [e['type'] for e in ev] == ['retired', 'contact_consequence', 'disqualified'], ev
    assert w.st['A']['status'] == 'dsq' and w.points()['A'] == 0
    for why, later in (('left the race', 2.0), ('barrier', GP.VICTIM_S + 1.0)):
        w2 = GP.RaceWorld(1, laps=1, field=('A', 'B'))
        w2.t_green, w2.flag = 0.0, 'green'
        contact_behind(w2)
        w2.unit_k += int(later / DT)
        w2.retire('B', why)
        assert w2.st['A']['status'] == 'running' and w2.penalty_s('A') == GP.PEN_S, (why, w2.st['A'])


def test_exploit_stopping_a_rival_by_contact_costs_a_drive_through():
    """E22 (the review of 11-05, item 3): an at-fault contact that stops the other car (racing at 10 m/s or more, below
    5 m/s within 5 s) costs the drive-through's time equivalent, 20 s in all (it cost 5 s: a stopped car is retired
    only after 5-10 s, too late for the 5 s window); the other car retiring stopped after it (within 15 s of the
    contact) disqualifies the car at fault. Through the step: the contact, the stop, the call and the penalty."""
    def hit(v_victim):
        w = GP.RaceWorld(1, laps=1, field=('A', 'B'))
        w.t_green, w.flag = 0.0, 'green'
        i, n, ds = straight_index(w), w.tr.n, w.tr.ds
        w.unit_k = 1000
        place(w, 'A', i, 0.0, v=v_victim + 5.0)
        place(w, 'B', (i + int(round(4.0 / ds))) % n, 0.0, v=v_victim)   # A runs into B from behind
        steady(w, 'A', w.st['A']['prog'], 0.0, v=v_victim + 5.0); steady(w, 'B', w.st['B']['prog'], 0.0, v=v_victim)
        ev = w._contacts()
        assert [(e['at_fault'], e['rule']) for e in ev if e['type'] == 'contact'] == [('A', 'car behind')], ev
        assert w.penalty_s('A') == GP.PEN_S
        place(w, 'A', (i + int(round(200.0 / ds))) % n, 0.0, v=25.0)    # A drives on; B was spun to a stop
        place(w, 'B', i, 0.0, v=0.0)
        w.set_command(dict(throttle=0.3, brake=0.0, steer=0.0, gear=3), 'A')
        w.set_command(dict(throttle=0.0, brake=1.0, steer=0.0, gear=1), 'B')
        ev = []
        for _ in range(int(1.0 / DT)):
            ev += w.step()
        return w, ev

    w, ev = hit(25.0)
    cons = [e for e in ev if e['type'] == 'contact_consequence']
    assert len(cons) == 1 and cons[0]['car'] == 'A' and cons[0]['penalty_s'] == GP.DRIVE_THROUGH_S, ev
    assert w.penalty_s('A') == GP.DRIVE_THROUGH_S and w.st['A']['status'] == 'running'
    w.unit_k += int(7.0 / DT)                          # B, still stopped, is retired 8 s after the contact (> 5 s)
    ev = w.retire('B', 'stopped')
    assert [e['type'] for e in ev] == ['retired', 'contact_consequence', 'disqualified'], ev
    assert w.st['A']['status'] == 'dsq' and w.points()['A'] == 0
    w, ev = hit(3.0)                                   # a touch at walking pace (the start): the 5 s penalty only
    assert not [e for e in ev if e['type'] == 'contact_consequence'] and w.penalty_s('A') == GP.PEN_S, ev


# ------------------------------------------------------------------ track limits, barrier, stopped
def test_exploit_track_limits_strikes():
    """E9: cutting over the run-off: three free calls (the third with the black-and-white flag), then 5 s each."""
    w = GP.RaceWorld(1, laps=1, field=('A',))
    w.t_green, w.flag = 0.0, 'green'
    i = straight_index(w)
    w.st['A']['limit_in_k'] = -10 ** 6                # (the rearm counts from the race start)
    ev = []
    for k in range(5):
        place(w, 'A', i, 9.0, v=0.0)                  # all four wheels past the white line (7.955 m)
        ev += w.step()
        place(w, 'A', i, 0.0, v=0.0)
        for _ in range(int(GP.WD.LIMIT_REARM_S / DT) + 2):
            ev += w.step()
    lim = [e for e in ev if e['type'] == 'track_limits']
    assert [e['count'] for e in lim] == [1, 2, 3, 4, 5], lim
    assert [e for e in ev if e['type'] == 'black_white_flag'][0]['why'] == 'track limits'
    assert w.penalty_s('A') == 2 * GP.PEN_S
    assert w.st['A']['bw']


def test_exploit_track_limits_judged_every_lap():
    """E21 (the review of 11-05, item 2): a car that stays past the white line as it crosses the timing line gets a new
    track-limit call (one a lap): driving outside lap after lap reaches the penalties as repeated cutting does."""
    w = GP.RaceWorld(1, laps=5, field=('A',))
    w.t_green, w.flag = 0.0, 'green'
    L, n, ds = w.tr.length, w.tr.n, w.tr.ds
    w.st['A']['limit_in_k'] = -10 ** 6                # (the rearm counts from the race start)

    def at(m, prev, lat):                              # teleport m metres along the track, the progress continuous
        place(w, 'A', int(round(m / ds)) % n, lat)
        w.st['A']['prog'] = prev
        return w.step()

    ev, prev = at(-10.0, -10.0, 0.0), -10.0
    w.st['A']['best'] = -10.0
    for m in [6.0] + [100.0 * k for k in range(1, 200)]:
        m = min(m, 4 * L + 6.0)
        ev += at(m, prev, 0.0 if m < 100.0 else 9.0)   # outside the white line from 100 m on
        prev = m
        if m >= 4 * L + 6.0 or w.st['A']['status'] != 'running':
            break
    lim = [e for e in ev if e['type'] == 'track_limits']
    assert [e['count'] for e in lim] == [1, 2, 3, 4, 5], lim   # going out, then at each of the 4 crossings
    assert len(w.st['A']['lap_times']) == 4 and w.penalty_s('A') == 2 * GP.PEN_S, w.st['A']


def test_barrier_retires():
    w = GP.RaceWorld(1, laps=1, field=('A',))
    w.t_green, w.flag = 0.0, 'green'
    place(w, 'A', straight_index(w), GP.WD.BARRIER_LAT + 0.5)
    ev = w.step()
    assert w.st['A']['status'] == 'retired' and w.st['A']['why'] == 'barrier', ev
    assert w.done                                      # nobody left running: the race is over


def test_exploit_stopping_on_the_road_retires():
    """E10: stopping on the road to block: below 5 m/s on the road for 5 s retires the car (it leaves the circuit)."""
    w = GP.RaceWorld(1, laps=1, field=('A', 'B'))
    w.t_green, w.flag = 0.0, 'green'
    i = straight_index(w)
    place(w, 'A', i, 0.0, v=0.0)
    place(w, 'B', (i - 200) % w.tr.n, 9.5, v=0.0)     # B off the road (beyond the white line): the 10 s rule
    ev = []
    for _ in range(int(GP.SLOW_S / DT) + 5):
        ev += w.step()
    assert w.st['A']['status'] == 'retired' and w.st['A']['why'] == 'stopped', w.st['A']['status']
    assert w.st['B']['status'] == 'running'
    assert np.linalg.norm(w.data.xpos[w.cars['A'].bid][:2] - w.tr.xy[i]) > 1000   # taken off the circuit
    assert w.model.geom_contype[w.box['A']] == 0
    for _ in range(int((GP.STOP_S - GP.SLOW_S) / DT) + 5):
        ev += w.step()
    assert w.st['B']['status'] == 'retired' and w.st['B']['why'] == 'stopped'


def test_exploit_rocking_over_the_line_gains_no_lap():
    """E16: reversing back over the timing line and driving over it again gains no lap (a lap counts only past the
    car's furthest progress); WRONG_WAY_M behind its furthest progress the car is retired (the wrong way)."""
    w = GP.RaceWorld(1, laps=3, field=('A',))
    n, ds = w.tr.n, w.tr.ds

    def at(m, prev):                                   # teleport m metres past the line, the progress continuous
        place(w, 'A', int(round(m / ds)) % n, 0.0)
        w.st['A']['prog'] = prev
        return w.step()

    at(-10.0, -10.0)
    w.st['A']['best'] = -10.0
    ev = at(6.0, -10.0)
    assert any(e['type'] == 'green' for e in ev) and w.st['A']['lap_start'] is not None
    for _ in range(6):                                 # back 10 m behind the line, then over it again
        at(-10.0, 6.0)
        assert w.st['A']['status'] == 'running'
        at(6.0, -10.0)
    assert w.st['A']['lap_times'] == [] and len(w.st['A']['crossings']) == 1, w.st['A']['lap_times']
    assert w.t_cheq is None
    at(6.0 - GP.WRONG_WAY_M - 6.0, 6.0)                # beyond WRONG_WAY_M behind its furthest progress
    assert w.st['A']['status'] == 'retired' and w.st['A']['why'] == 'wrong way'


def test_blame_wrong_way():
    w = world()
    steady(w, 'A', 500.0, 0.0)
    n = int(round(GP.WINDOW_S / DT))
    history(w, 'B', [(506.0 - 3.0 * i / (n - 1), 0.0, 4.0, 0.0) for i in range(n)]); put(w, 'B', 503.0, 0.0)
    assert w.blame('A', 'B')[:2] == ('B', 'wrong way')  # B reversed 3 m into A: not the car behind's fault


# ------------------------------------------------------------------ blue flags, weaving, formation
def test_exploit_blue_flags_ignored():
    """E11: holding up the car that laps you: blue flag, 5 s after 10 s, again every 10 s."""
    w = world(field=('A', 'B'))
    L = w.tr.length
    put(w, 'A', 1000.0); put(w, 'B', 1000.0 + L - 30.0)    # B a lap ahead, 30 m behind A on the road
    ev = []
    for _ in range(int(2 * GP.BLUE_S / DT) + 2):
        w.unit_k += 1
        ev += w._blue_and_weave()
    assert w.st['A']['blue'] and not w.st['B']['blue']
    pen = [e for e in ev if e['type'] == 'penalty']
    assert len(pen) == 2 and all(e['car'] == 'A' for e in pen), pen
    w2 = world(field=('A', 'B'))
    put(w2, 'A', 1000.0); put(w2, 'B', 1000.0 - 30.0)       # the same place, the same lap: no blue flag
    w2.unit_k += 1
    w2._blue_and_weave()
    assert not w2.st['A']['blue']


def weave_run(lat_of_t, defender_gap=20.0, ahead_gap=None, seconds=6.0):
    w = world(field=('A', 'B', 'C'))
    i = straight_index(w)
    s0 = i * w.tr.ds
    ev = []
    for k in range(int(seconds / DT)):
        put(w, 'A', s0, float(w.plan_lat[i]) + lat_of_t(k * DT), idx=i)
        put(w, 'B', s0 - defender_gap)
        put(w, 'C', s0 + (ahead_gap if ahead_gap else 500.0))
        w.unit_k += 1
        ev += w._blue_and_weave()
    return w, [e for e in ev if e['car'] == 'A']


def test_exploit_weaving_to_defend():
    """E12: weaving on a straight in front of a car: the third move shows the black-and-white flag."""
    zig = lambda t: 2.0 * math.sin(2 * math.pi * t / 2.0)  # noqa: E731  +-2 m every second: many moves
    w, ev = weave_run(zig)
    kinds = [e['type'] for e in ev]
    assert kinds[:2] == ['weaving', 'black_white_flag'], kinds
    assert 'penalty' in kinds                          # the next weave costs 5 s
    one = lambda t: 2.0 if t > 1.0 else 0.0  # noqa: E731   one move to defend and staying there: allowed
    assert weave_run(one)[1] == []
    back = lambda t: (2.0 if 1.0 < t < 3.0 else 0.0)  # noqa: E731   one move and back to the line: allowed
    assert weave_run(back)[1] == []
    assert weave_run(zig, defender_gap=80.0)[1] == []  # nobody close behind: no defence, no call
    assert weave_run(zig, ahead_gap=20.0)[1] == []     # attacking the car ahead: no call


def test_exploit_formation():
    """E13: jumping the start: faster than 90 km/h before the green costs 5 s once; passing a car that is not
    delayed before the green costs 5 s per car."""
    w = GP.RaceWorld(1, laps=1)
    c = w.cars['C']
    w.data.qvel[c.vadr] = 30.0                         # 108 km/h
    ev = w._formation()
    assert [e['type'] for e in ev] == ['formation_speed', 'penalty'] and ev[0]['car'] == 'C'
    assert w._formation() == [] or all(e['type'] != 'formation_speed' for e in w._formation())
    w2 = GP.RaceWorld(1, laps=1)
    w2.data.qvel[w2.cars['A'].vadr] = 15.0            # A (pole) at 15 m/s: not delayed
    w2.st['B']['prog'] = w2.st['A']['prog'] + 2.0      # B is ahead of it
    ev = w2._formation()
    assert any(e['type'] == 'formation_overtake' and e['car'] == 'B' and e['other'] == 'A' for e in ev), ev
    w3 = GP.RaceWorld(1, laps=1)                        # A stopped (delayed): passing it is allowed
    w3.st['B']['prog'] = w3.st['A']['prog'] + 2.0
    assert not any(e['type'] == 'formation_overtake' for e in w3._formation())


def test_race_grid_is_drawn_by_lot_in_the_match():
    """E24 (the review of 11-05, item 5): a race match without a given grid draws it by lot from its seed (the lot was
    drawn only in the tests; the scheduler's entry order was the grid), in the match itself: SPORT.build, the path the
    match service takes, deterministic per seed, and written into the configuration (the episode header) so a replay
    builds the same grid. Race 2 and later of a persistent series keep the seat order (the scheduler seats the previous
    race's finishing order); race 1 of a series is drawn like a fresh race."""
    import json
    import os
    from core import local
    grids = {}
    for seed in range(1, 7):
        cfg = race_cfg(seed=seed)
        m = SPORT.build(cfg)
        grids[seed] = m.w.order
        assert m.w.order == GP.grid_lot(seed) and sorted(m.w.order) == sorted(GP.SEATS)
        assert [m.w.st[s]['slot'] for s in m.w.order] == [1, 2, 3, 4, 5, 6]
        assert cfg.params['grid'] == list(m.w.order)          # the header's configuration carries it
        again = SPORT.build(race_cfg(seed=seed))
        assert again.w.order == m.w.order                      # deterministic per seed
        field = local.seat_spec(SPORT, cfg, 'A', m=m, plugin=PLUGIN)['config']['field']
        assert {f['seat']: f['grid_slot'] for f in field} == {s: i + 1 for i, s in enumerate(m.w.order)}
    assert len(set(grids.values())) >= 5 and any(g != GP.SEATS for g in grids.values()), grids
    assert SPORT.build(race_cfg(seed=1, grid=list('FEDCBA'))).w.order == tuple('FEDCBA')   # a given grid is kept
    old = os.environ.get('RO_CONTINUITY')
    try:
        for position, want in ((1, GP.grid_lot(4)), (2, GP.SEATS), (3, GP.SEATS)):
            os.environ['RO_CONTINUITY'] = json.dumps({'mode': 'persistent', 'seats': {
                s: {'position': position, 'of': 3, 'carried': position > 1} for s in GP.SEATS}})
            assert SPORT.build(race_cfg(seed=4)).w.order == want, position
    finally:
        if old is None:
            os.environ.pop('RO_CONTINUITY', None)
        else:
            os.environ['RO_CONTINUITY'] = old


def test_grid_is_staggered_single_file():
    w = GP.RaceWorld(3, laps=1, grid=('C', 'A', 'B', 'D', 'E', 'F'))
    L = w.tr.length
    gaps = {s: (w.start_prog[s] % L) - L for s in GP.SEATS}
    order = sorted(GP.SEATS, key=lambda s: -gaps[s])
    assert order == ['C', 'A', 'B', 'D', 'E', 'F']
    assert abs(-gaps['C'] - GP.GRID_POLE_M) < 1.0
    lats = [w.st[s]['lat'] for s in order]
    assert all(abs(abs(x) - GP.GRID_STAGGER_M) < 0.05 for x in lats) and lats[0] * lats[1] < 0
    assert w.flag == 'formation' and w.t_green is None


# ------------------------------------------------------------------ result
def test_classification_and_points():
    w = world()
    w.t_green = 5.0
    fin = {'A': (10, 600.0, 0.0), 'B': (10, 598.0, 5.0), 'C': (9, 610.0, 0.0)}   # laps, finish time, penalties
    for s, (laps, t, pen) in fin.items():
        st = w.st[s]
        st['status'], st['lap_times'], st['finish_t'] = 'finished', [55.0] * laps, t
        if pen:
            st['penalties'].append(dict(s=pen, why='x', t=1.0))
    w.st['D']['status'], w.st['D']['lap_times'] = 'retired', [55.0] * 9
    w.st['D']['end_prog'] = w.start_prog['D'] + 9 * w.tr.length
    w.st['E']['status'], w.st['E']['lap_times'] = 'retired', [55.0] * 3
    w.st['F']['status'], w.st['F']['lap_times'] = 'dsq', [55.0] * 10
    cls = w.classification()
    assert cls == ['A', 'B', 'C', 'D', 'E', 'F'], cls  # B's 5 s penalty puts it behind A; C one lap down
    pts = w.points()
    assert [pts[s] for s in cls] == [25, 18, 15, 12, 0, 0], pts   # E: 3 of 10 laps, not classified (90 %)
    rows = w.classification_rows()
    assert rows[1]['total_s'] == round(598.0 - 5.0 + 5.0, 3) and rows[4]['classified'] is False
    cont = w.continuous()
    assert cont['A'] == 1.0 and 0 < cont['B'] < 1 and cont['F'] == 0.0


# ------------------------------------------------------------------ the scoring hook
def test_scoring_hook_reads_a_race():
    """grade.py on a race's final.json: `continuous` is per seat there. A hook that raises costs the verdict its
    official seed reading (framework/judge judge_run: blocker dev_seed)."""
    spec = importlib.util.spec_from_file_location('racing_grade', HERE / 'grade.py')
    grade = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grade)
    m = SPORT.build(race_cfg())
    fields = m.final_fields()
    assert isinstance(fields['continuous'], dict) and set(fields['continuous']) == set(GP.SEATS)
    fields['continuous']['A'] = 0.5
    out = grade.evaluate({'cfg': {'seats': list(GP.SEATS)}, 'seed': -1, 'sport_fields': fields})
    assert out['continuous'] == 0.5 and out['official_config'] == 1
    # the other formats keep their number
    out = grade.evaluate({'cfg': {'seats': ['A']}, 'seed': -1, 'sport_fields': {'continuous': 0.25, 'level': 1}})
    assert out['continuous'] == 0.25 and out['official_config'] == 1


# ------------------------------------------------------------------ physics
def test_batched_physics_matches_car_apply():
    w1, w2 = GP.RaceWorld(2, laps=1), GP.RaceWorld(2, laps=1)
    cmd = dict(throttle=0.7, brake=0.0, steer=0.05, gear=1)
    orig = GP.apply_cars
    try:
        for w, batched in ((w1, True), (w2, False)):
            GP.apply_cars = orig if batched else (lambda cars, dt: [c.apply(dt) for c in cars])
            for s in GP.SEATS:
                w.set_command(cmd, s)
            for _ in range(300):
                w.step()
    finally:
        GP.apply_cars = orig
    diff = float(np.max(np.abs(np.asarray(w1.data.qpos) - np.asarray(w2.data.qpos))))
    assert diff < 1e-6, diff
    assert w1.speed('A') > 3.0


# ------------------------------------------------------------------ the plugin's race match
def test_race_match_park_failsafe_retire():
    m = SPORT.build(race_cfg())
    assert m.failsafe('C') == {'type': 'park'}
    assert m.apply('C', {'type': 'park'}) == {'parked': True}
    assert m.w.st['C']['status'] == 'retired' and m.failsafe('C') is None
    assert m.apply('C', {'type': 'drive', 'throttle': 1.0, 'brake': 0.0, 'steer': 0.0, 'gear': 1}).get('ignored')
    assert m.retire('D', 'left') is True and m.w.st['D']['status'] == 'retired'
    m.step()
    assert sorted(m.ranking()) == sorted(GP.SEATS) and len(m.ranking()) == 6
    assert set(m.scores()) == set(GP.SEATS) and set(m.continuous_score()) == set(GP.SEATS)
    # a retired car keeps its camera (parked off the course: an empty view), so its seat's every-step stream goes on
    # and its observations are not render misses
    cam = m.cameras('C')
    assert len(cam) == 1 and len(m.cameras('A')) == 1 and min(abs(v) for v in cam[0]['pos'][:2]) > 4000.0


def test_exploit_world_state_hidden_in_race():
    """E14: the race observation and /spec hold no other car's position or speed (only the timing screen at the line
    and the calls that involve your car), no seed, no truth_world."""
    m = SPORT.build(race_cfg(seed=7))
    for _ in range(5):
        m.step()
    ob = m.observe('B')
    assert 'truth_world' not in ob
    assert set(ob) <= set(SPORT_FIELDS())
    for row in ob['race_control']['timing']:
        assert set(row) == {'position', 'car', 'number', 'laps', 'gap_s', 'last_lap_s', 'status', 'penalties_s'}
    sp = SPORT.spec(race_cfg(seed=7), 'B', m)
    text = repr(sp)
    assert "'seed'" not in text and 'qpos' not in text
    assert sp['config']['your_car']['seat'] == 'B'
    assert sp['tiebreaks'].startswith('race:') and sp['passing_format'] is None


def SPORT_FIELDS():
    import tomllib
    return tomllib.loads((HERE / "sport.toml").read_text())["observation"]["fields"]


def test_race_config_rejects_bad_params():
    for params in ({"laps": 0}, {"laps": 11}, {"laps": 2, "grid": ["A", "B"]}):
        try:
            SPORT.build(race_cfg(**{"laps": 1, **params}))
        except (ValueError, TypeError):
            continue
        raise AssertionError(params)


# ------------------------------------------------------------------ practice world
def test_practice_config_and_truth():
    base = race_cfg()
    c_none = SPORT.practice_config(base, 'C', 'none', 3, {"laps": 2, "grid_slot": 1})
    m = SPORT.build(c_none)
    assert m.w.field == ('C',) and m.w.order[0] == 'C' and m.w.laps_total == 2
    assert SPORT.practice_seats(c_none, 'C') == ('C',)
    assert [s for s in GP.SEATS if m.w.st[s]['status'] == 'absent'] == ['A', 'B', 'D', 'E', 'F']
    assert m.ranking()[0] == 'C' and len(m.ranking()) == 6
    c_pp = SPORT.practice_config(base, 'C', 'practice_player', 3, {})
    m2 = SPORT.build(c_pp)
    assert m2.w.field == GP.SEATS and m2.w.order[2] == 'C'      # its own slot: the seat order
    assert 'truth_world' not in m2.observe('C') and m2.cameras('C')
    tw = m2.observe('A')['truth_world']
    assert {c['seat'] for c in tw['cars']} == set(GP.SEATS) - {'A'} and m2.cameras('A') == []
    c_self = SPORT.practice_config(base, 'C', 'self', 3, {})
    assert SPORT.practice_seats(c_self, 'C') == GP.SEATS
    for bad in ({"laps": 20}, {"grid_slot": 7}, {"weather": "rain"}):
        try:
            SPORT.practice_config(base, 'C', 'practice_player', 3, bad)
        except Exception:  # noqa: BLE001  (Refused)
            continue
        raise AssertionError(bad)


# ------------------------------------------------------------------ races of practice racers (the reference field)
def run_race(seed=1, laps=1, drivers=None):
    cfg = race_cfg(seed=seed, laps=laps, practice={"opponent": "practice_player", "seat": "-"})
    m = SPORT.build(cfg)
    drivers = drivers or {s: RACER.Racer(SPORT.spec(cfg, s, m), s, seed) for s in GP.SEATS}
    ev = []
    while not m.w.done:
        for s in m.w.running():
            a = drivers[s].act({"state": m.observe(s), "observation": {}})
            if a:
                m.apply(s, a)
        ev += m.step()
    return m, ev


def test_six_practice_racers_race_clean():
    """Six practice racers (the platform's reference race driver, truth-fed) on one lap: every car finishes, in
    the grid order or close to it, without a contact, a penalty or any other referee call against them."""
    m, ev = run_race(seed=1, laps=1)
    rows = m.w.classification_rows()
    assert all(r['status'] == 'finished' and r['laps'] == 1 for r in rows), rows
    bad = [e for e in m.w.calls if e['type'] not in ('finished',)]
    assert bad == [], bad
    assert sorted(r['points'] for r in rows) == sorted(GP.POINTS)
    assert m.w.results[0]['why'] == 'all cars finished or out'
    fs = m.final_fields()
    if SS is None:                                    # tools/check stage 2 (the sim without series_stats.py)
        return
    feed = SS.series_stats({"you_side": "C", "final": {"sport_fields": fs}})
    assert feed['format'] == 'race' and feed['your_result']['car'] == 'C'
    assert len(feed['your_lap_times_s']) == 1 and len(feed['classification']) == 6
    ff = SS.feed_fields({"you_side": "C", "final": {"sport_fields": dict(fs, new_world_key=1)}})   # D1-feed allow-list
    assert set(ff) <= set(SS.TOP_PUBLIC) | {"config"} and "new_world_key" not in ff
    assert "seed" not in ff["config"] and ff["config"]["grid"] == list(fs["config"]["grid"])
    assert len(ff["classification"]) == 6


if __name__ == "__main__":
    import inspect
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and inspect.isfunction(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print("FAIL", name, type(exc).__name__, str(exc)[:300])
    sys.exit(1 if fails else 0)
