"""racing_full format race7 (racing-full-5.6): the race of grandprix.py with a field of seven (seats A-G). Every rule
is format race's (tests/test_race.py covers them on six cars); these tests cover what the seventh car changes: the
field, the grid and its lot, the points table, the seventh car's paint, number and decals, the match's spec and
observation, the practice world, the broadcast tower, races of seven practice racers in process, and that format race
keeps its six cars, its table and its scene files. The [[exploits]] entries E25 and E26 name tests here. Run alone (in
the sport's image): python3 -m core.testkit tests sports/racing_full/plugin.py, or
python3 sports/racing_full/tests/test_race7.py."""

import sys
from pathlib import Path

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
import spectator_view as SV  # noqa: E402
import world as WD  # noqa: E402

sys.path.insert(0, str(HERE / "practice_player"))
import racer as RACER  # noqa: E402

SEVEN = ('A', 'B', 'C', 'D', 'E', 'F', 'G')


def cfg7(seed=1, laps=1, **params):
    return MatchConfig(sport="racing_full", format="race7", seats=SEVEN, seed=seed, first="A", level=0,
                       action_level="low", params={"laps": laps, **params})


def cfg6(seed=1, laps=1, **params):
    return MatchConfig(sport="racing_full", format="race", seats=GP.SEATS, seed=seed, first="A", level=0,
                       action_level="low", params={"laps": laps, **params})


def finish(w, s, laps, t, pen=0.0):
    st = w.st[s]
    st['status'], st['lap_times'], st['finish_t'] = 'finished', [55.0] * laps, t
    if pen:
        st['penalties'].append(dict(s=pen, why='x', t=1.0))


# ------------------------------------------------------------------ the field, the grid, the lot, the points (E25)
def test_race7_field_grid_and_points():
    """E25: format race7 is format race with seats A-G: the grid by the same seeded lot over the seven seats (written
    into the configuration), slot 7 GRID_GAP_M behind slot 6 on the other side of the centre line, the points table
    25-18-15-12-10-8-6, and the spec and observation that say so."""
    assert GP.SEATS7 == SEVEN and GP.FIELDS == {'race': GP.SEATS, 'race7': SEVEN}
    assert GP.POINTS7 == (25, 18, 15, 12, 10, 8, 6) and GP.POINTS7[:6] == GP.POINTS
    poles = {s: 0 for s in SEVEN}
    for seed in range(1, 701):
        g = GP.grid_lot(seed, SEVEN)
        assert sorted(g) == list(SEVEN)
        poles[g[0]] += 1
    assert all(70 <= n <= 130 for n in poles.values()), poles     # 100 each expected: a fair lot
    for seed in (1, 2, 3):
        cfg = cfg7(seed=seed)
        m = SPORT.build(cfg)
        assert m.seats == SEVEN and m.w.seats == SEVEN and m.w.fmt == 'race7'
        assert m.w.order == GP.grid_lot(seed, SEVEN) and cfg.params['grid'] == list(m.w.order)
        assert [m.w.st[s]['slot'] for s in m.w.order] == [1, 2, 3, 4, 5, 6, 7]
        L = m.w.tr.length
        back = [-(m.w.start_prog[s] % L - L) for s in m.w.order]
        assert all(abs(b - (GP.GRID_POLE_M + i * GP.GRID_GAP_M)) < 1.0 for i, b in enumerate(back)), back
        lats = [m.w.st[s]['lat'] for s in m.w.order]
        assert all(abs(abs(x) - GP.GRID_STAGGER_M) < 0.05 for x in lats)
        assert all(lats[i] * lats[i + 1] < 0 for i in range(6)), lats   # alternately left and right
        assert SPORT.build(cfg7(seed=seed)).w.order == m.w.order        # deterministic per seed
    m = SPORT.build(cfg7(seed=5))
    sp = SPORT.spec(cfg7(seed=5), 'G', m)
    assert sp['config']['format'] == 'race7' and sp['config']['cars'] == 7
    assert sp['config']['your_car'] == dict(seat='G', number='12', paint_rgba=WD.COLORS['G'],
                                            grid_slot=m.w.st['G']['slot'])
    assert [f['seat'] for f in sp['config']['field']] == list(SEVEN)
    assert sp['result']['points'] == [25, 18, 15, 12, 10, 8, 6]
    assert sp['tiebreaks'].startswith('race:') and 'G #12 teal' in sp['race_format'] and 'seven' in sp['race_format']
    ob = m.observe('G')
    assert ob['format'] == 'race7' and ob['own']['number'] == '12' and len(ob['race_control']['timing']) == 7
    assert m.cameras('G') and set(m.scores()) == set(SEVEN) and set(m.continuous_score()) == set(SEVEN)
    # the seats must match the format
    for bad in (MatchConfig(sport="racing_full", format="race7", seats=GP.SEATS, seed=1, first="A", level=0,
                            action_level="low", params={"laps": 1}),
                MatchConfig(sport="racing_full", format="race", seats=SEVEN, seed=1, first="A", level=0,
                            action_level="low", params={"laps": 1}),
                cfg7(grid=list(GP.SEATS))):
        try:
            SPORT.build(bad)
        except (ValueError, TypeError):
            continue
        raise AssertionError(bad)


def test_race7_points_edge_cases():
    """Points by place to the classified cars only: the seventh place scores 6 when classified, an unclassified car
    (fewer than 90 % of the winner's laps) and a disqualified one score 0 and the places close up; equal results go
    by the better grid slot (no draw)."""
    w = GP.RaceWorld(1, laps=10, seats=SEVEN)
    w.t_green = 5.0
    for i, s in enumerate(SEVEN):
        finish(w, s, 10, 600.0 + i)
    pts = w.points()
    assert [pts[s] for s in w.classification()] == [25, 18, 15, 12, 10, 8, 6]
    w = GP.RaceWorld(1, laps=10, seats=SEVEN)
    w.t_green = 5.0
    for i, s in enumerate(SEVEN):
        finish(w, s, 10, 600.0 + i)
    w.st['B']['status'] = 'dsq'
    w.st['C']['status'], w.st['C']['finish_t'], w.st['C']['lap_times'] = 'retired', None, [55.0] * 8   # 8 < 9 laps
    w.st['C']['end_prog'] = w.start_prog['C'] + 8 * w.tr.length
    cls = w.classification()
    pts = w.points()
    assert cls[-1] == 'B' and pts['B'] == 0 and pts['C'] == 0
    assert [pts[s] for s in cls if s not in ('B', 'C')] == [25, 18, 15, 12, 10]
    w = GP.RaceWorld(1, laps=10, grid=('G', 'A', 'B', 'C', 'D', 'E', 'F'), seats=SEVEN)
    w.t_green = 5.0
    for s in SEVEN:
        finish(w, s, 10, 600.0)                    # a dead heat: the better grid slot first
    assert w.classification() == ['G', 'A', 'B', 'C', 'D', 'E', 'F']
    assert sorted(w.points().values(), reverse=True) == list(GP.POINTS7)


def test_race7_six_car_race_unchanged():
    """Format race keeps its six cars, its table, its scene and its scene files: race7's seventh car is in no other
    format's world."""
    w = GP.RaceWorld(1, laps=1)
    assert w.seats == GP.SEATS and w.points_table == GP.POINTS and w.fmt == 'race' and 'G' not in w.cars
    m = SPORT.build(cfg6())
    assert m.seats == GP.SEATS and m.observe('A')['format'] == 'race'
    assert SPORT.spec(cfg6(), 'A', m)['result']['points'] == [25, 18, 15, 12, 10, 8]
    assert not any(k.endswith('_G.png') for k in WD.scene_assets())
    assert not any(k.endswith('_G.png') for k in SPORT.scene(cfg6()).assets)
    assert 'car_G' not in SPORT.scene(cfg6()).xml
    sc7 = SPORT.scene(cfg7())
    assert 'car_G' in sc7.xml and {'roundel_G.png', 'plate_G.png'} <= set(sc7.assets)
    assert C.SEAT_NUMBERS['G'] == '12' and len(set(C.SEAT_NUMBERS.values())) == 7
    assert len(set(WD.COLORS[s] for s in SEVEN)) == 7


def test_race7_practice_config():
    base = cfg7()
    c_none = SPORT.practice_config(base, 'G', 'none', 3, {"laps": 2, "grid_slot": 7})
    m = SPORT.build(c_none)
    assert m.w.field == ('G',) and m.w.order[6] == 'G' and m.seats == SEVEN
    assert [s for s in SEVEN if m.w.st[s]['status'] == 'absent'] == list(GP.SEATS)
    c_pp = SPORT.practice_config(base, 'C', 'practice_player', 3, {})
    m2 = SPORT.build(c_pp)
    assert m2.w.field == SEVEN and m2.w.order[2] == 'C'
    assert {c['seat'] for c in m2.observe('A')['truth_world']['cars']} == set(SEVEN) - {'A'}
    assert SPORT.practice_seats(SPORT.practice_config(base, 'C', 'self', 3, {}), 'C') == SEVEN
    for bad in ({"grid_slot": 8}, {"grid_slot": 0}):
        try:
            SPORT.practice_config(base, 'C', 'practice_player', 3, bad)
        except Exception:  # noqa: BLE001  (Refused)
            continue
        raise AssertionError(bad)


def test_race7_broadcast_tower_fits_seven():
    """The broadcast tower: six rows as before, seven rows in the same span (the panel's lower edge is kept)."""
    assert SV.row_dy(6) == SV.ROW_DY and SV.row_dy(2) == SV.ROW_DY
    dy = SV.row_dy(7)
    last = SV.ROW_Y0 - 6 * dy
    assert abs(last - (SV.ROW_Y0 - 5 * SV.ROW_DY)) < 1e-9 and dy > 2 * 0.62 * SV.DIGIT_H + 8
    m = SPORT.build(cfg7(seed=2))
    m.step()
    st = m.spectator_state()
    assert len(st['mocap_pos']) == 3 * len(SV.bodies(SEVEN))
    xml = SPORT.spectator_scene(cfg7(seed=2)).xml
    assert 'tag_G' in xml and 'row_G' in xml


# ------------------------------------------------------------------ races of practice racers (the reference field)
def run7(seed=1, laps=1, still=()):
    cfg = cfg7(seed=seed, laps=laps, practice={"opponent": "practice_player", "seat": "-"})
    m = SPORT.build(cfg)
    drivers = {s: RACER.Racer(SPORT.spec(cfg, s, m), s, seed) for s in SEVEN if s not in still}
    while not m.w.done:
        for s in m.w.running():
            if s in drivers:
                a = drivers[s].act({"state": m.observe(s), "observation": {}})
                if a:
                    m.apply(s, a)
        m.step()
    return m


def test_race7_seven_practice_racers_race_clean():
    """Seven practice racers on one lap: every car finishes without a contact, a penalty or any other call, and the
    seven places get 25-18-15-12-10-8-6."""
    m = run7(seed=1, laps=1)
    rows = m.w.classification_rows()
    assert len(rows) == 7 and all(r['status'] == 'finished' and r['laps'] == 1 for r in rows), rows
    assert [e for e in m.w.calls if e['type'] != 'finished'] == []
    assert sorted(r['points'] for r in rows) == sorted(GP.POINTS7)


def test_race7_car_left_on_the_grid():
    """E26: a seat that joins and never drives (its car on full brake in its grid slot, here the last one): it is
    retired (stopped) 5 s after the green flag and leaves the circuit; the six others race on with no call. (A car
    that hits a car parked in its lane is the car behind, at fault, and E17's rule applies as in race: the race7
    exploit notes.)"""
    still = GP.grid_lot(1, SEVEN)[-1]
    m = run7(seed=1, laps=1, still=(still,))
    st = m.w.st[still]
    assert st['status'] == 'retired' and st['why'] == 'stopped', st['status']
    others = [r for r in m.w.classification_rows() if r['car'] != still]
    assert len(others) == 6 and all(r['status'] == 'finished' for r in others), others
    assert [e for e in m.w.calls if e['car'] != still and e['type'] != 'finished'] == []
    assert m.w.points()[still] == 0 and sorted(m.w.points().values())[1:] == sorted(GP.POINTS)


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
