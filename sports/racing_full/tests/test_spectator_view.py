"""racing_full's broadcast view (spectator_view.py): the camera of sport.toml frames the view's fixed frame, every
circuit fits its map, the scene compiles with one mocap body per moving part, the state places them (cars on the
course as discs on the map and as their shapes in the follow view, the tower in race order, out / finished marks),
a drawn frame shows every car in its paint colour where the map puts it, and the view never changes the match. Run
alone (in the sport's image): python3 sports/racing_full/tests/test_spectator_view.py."""

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parents[1]
if str(HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[1]))

from core import spec as spec_mod  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
import grandprix as GP  # noqa: E402  (the plugin's directory is on sys.path now)
import spectator_view as SV  # noqa: E402
import track as T  # noqa: E402
import world as WD  # noqa: E402

DECL = spec_mod.load(PLUGIN)


def race_cfg(seed=1, laps=2):
    return MatchConfig(sport="racing_full", format="race", seats=GP.SEATS, seed=seed, first="A", level=0,
                       action_level="low", params={"laps": laps})


def tt_cfg(fmt="time_trial", seed=2):
    return MatchConfig(sport="racing_full", format=fmt, seats=("A",), seed=seed, first="A", level=1,
                       action_level="low")


def camera():
    from renderers.base import CameraDef
    return CameraDef.from_dict(dict(DECL["broadcast"]["camera"]))


def test_camera_frames_the_view():
    cam = DECL["broadcast"]["camera"]
    assert cam["pos"][:2] == [0.0, 0.0] and abs(cam["pos"][2] - SV.CAM_Z) < 0.01, cam
    assert cam["lookat"] == [0.0, 0.0, 0.0] and cam["up"] == [0.0, 1.0, 0.0] and cam["fovy_deg"] == SV.CAM_FOVY
    assert abs(cam["width"] / cam["height"] - SV.FRAME_W / SV.FRAME_H) < 1e-3
    assert DECL["broadcast"]["video_size"] == f'{cam["width"]}x{cam["height"]}'
    cd = camera()
    for x, y in ((SV.FRAME_W / 2, SV.FRAME_H / 2), (-SV.FRAME_W / 2, -SV.FRAME_H / 2)):   # the frame's corners
        u, v = cd.project((x, y, 0.0))
        assert abs(u - (cd.width if x > 0 else 0)) < 0.5 and abs(v - (0 if y > 0 else cd.height)) < 0.5, (u, v)
    for p in ((300.0, -200.0, 0.0), (-500.0, 300.0, 40.0)):              # lift: seen over the map point
        u0, v0 = cd.project((p[0], p[1], 0.0))
        u1, v1 = cd.project(SV.lift(p))
        assert abs(u0 - u1) < 1e-3 and abs(v0 - v1) < 1e-3


def test_every_circuit_fits_its_map():
    x0, x1, y0, y1 = SV.MAP
    for seed in range(0, 400, 7):
        tr = T.circuit(seed)
        v = SV.View(tr)
        m = v.to_map(np.r_[tr.edges(T.BARRIER), tr.edges(-T.BARRIER)])
        assert m[:, 0].min() >= x0 - 1e-6 and m[:, 0].max() <= x1 + 1e-6, seed
        assert m[:, 1].min() >= y0 - 1e-6 and m[:, 1].max() <= y1 + 1e-6, seed
        assert m[:, 0].min() > SV.PANEL[1] and m[:, 0].max() < SV.FRAME_W / 2 - 40, seed   # the names fit too


def _scene_model(sport_cfg):
    return mujoco.MjModel.from_xml_string(SPORT.spectator_scene(sport_cfg).xml)


def test_scene_and_state_shapes():
    for cfg, seats in ((race_cfg(), GP.SEATS), (tt_cfg(), ("A",)), (tt_cfg("passing"), WD.SEATS)):
        model = _scene_model(cfg)
        m = SPORT.build(cfg)
        for _ in range(5):
            m.step()
        st = m.spectator_state()
        assert model.nq == 0 and model.nmocap == len(SV.bodies(seats)), (cfg.format, model.nmocap)
        assert len(st["mocap_pos"]) == 3 * model.nmocap and len(st["mocap_quat"]) == 4 * model.nmocap
        assert st["qpos"] == []


def _placed(st, seats):
    pos = np.asarray(st["mocap_pos"]).reshape(-1, 3)
    return {b: pos[i] for i, b in enumerate(SV.bodies(seats)) if pos[i][2] > SV.HIDE[2] + 1}


def test_race_state_tower_marks_and_follow():
    m = SPORT.build(race_cfg())
    w = m.w
    for _ in range(50):
        m.step()
    on = _placed(m.spectator_state(), GP.SEATS)
    for s in GP.SEATS:                                     # every car on the map, in the follow view, in the tower
        assert ("tag", s) in on and ("fcar", s) in on and ("row", s) in on and ("out", s) not in on
    assert ("follow", None) in on and ("cheq", None) not in on and ("lap", (1, 1)) in on
    rows = {s: on[("row", s)][1] for s in GP.SEATS}         # the rows top to bottom = the race's classification
    assert sorted(GP.SEATS, key=lambda s: -rows[s]) == list(w.classification())
    lead = w.classification()[0]                           # the follow view is centred on the leader or near it
    f = on[("fcar", lead)][:2] / SV.G
    assert np.linalg.norm(f - SV.WC) < SV.FOLLOW_FAR / 2 * SV.FOLLOW_K + 1e-6
    out = w.classification()[-1]
    w.retire(out, "test")                                  # a retired car leaves the map, OUT in the tower
    on = _placed(m.spectator_state(), GP.SEATS)
    assert ("tag", out) not in on and ("out", out) in on and ("row", out) in on


def test_follow_target_is_continuous_when_the_leaders_swap():
    a, b = (100.0, 0.0, 0.0), (130.0, 0.0, 0.0)
    t1 = SV.follow_target({"A": a, "B": b}, ["A", "B"])
    t2 = SV.follow_target({"A": a, "B": b}, ["B", "A"])
    assert np.allclose(t1, t2) and np.allclose(t1, (115.0, 0.0))
    far = SV.follow_target({"A": a, "B": (100.0 + SV.FOLLOW_FAR + 1, 0.0, 0.0)}, ["A", "B"])
    assert np.allclose(far, a[:2]) and SV.follow_target({}, ["A"]) is None


def test_the_view_never_changes_the_match():
    m = SPORT.build(race_cfg())
    for _ in range(20):
        m.step()
    d0 = m.state_digest()
    s1, s2 = m.spectator_state(), m.spectator_state()
    assert m.state_digest() == d0 and s1 == s2


def test_drawn_frame_shows_every_car():
    """Each car alone (the discs of a grid overlap): its paint around its disc on the map and in the follow view's
    centre; the tower's text light on its dark panel."""
    import renderers
    cfg = race_cfg(seed=3)
    m = SPORT.build(cfg)
    w = m.w
    R = renderers.load("mujoco")(SPORT.spectator_scene(cfg))
    cd = camera()
    rows = [(s, None) for s in GP.SEATS]
    try:
        for s in GP.SEATS:
            st = SV.state(SV.View(w.tr), GP.SEATS, {s: w.pose(s)}, rows, 1, 2, False)
            img = R.render(st, [cd])[0].astype(int)
            rgb = np.array([float(x) for x in WD.COLORS[s].split()[:3]]) * 255
            on = _placed(st, GP.SEATS)
            for p, r in ((on[("tag", s)], SV.TAG_R), (np.r_[SV.WC, 0.0], 4.0)):
                u, v = cd.project(p)
                r = max(2, int(r * cd.height / SV.FRAME_H))
                patch = img[int(v) - r:int(v) + r, int(u) - r:int(u) + r].reshape(-1, 3)
                assert np.any(np.abs(patch - rgb).max(axis=1) < 60), (s, p)
        tl = img[: cd.height // 3, : cd.width // 4]
        assert (tl.max(axis=2) > 200).mean() > 0.01
    finally:
        R.close()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
