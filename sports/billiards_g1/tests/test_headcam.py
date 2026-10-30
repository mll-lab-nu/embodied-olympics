"""billiards_g1's head camera (billiards_g1-3): the looks' exploit test E14 (tools/check runs it through
core/testkit.py; with the proof that the camera's scene is visual only) and the detector's accuracy on a few layouts.
Plain functions: run them in the sport's image (MUJOCO_GL=osmesa) through core/testkit.py or any runner, e.g.
python3 -c "import runpy; runpy.run_path('sports/billiards_g1/tests/test_headcam.py')['test_detector_accuracy']()"."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from core.episode import load_plugin
from core.sport import MatchConfig, Refused

HERE = Path(__file__).resolve().parents[1]
PLUGIN = str(HERE / "plugin.py")
SPORT = load_plugin(PLUGIN)
G = type(SPORT).build.__globals__                                  # the loaded plugin module's namespace
SINGLE = MatchConfig(sport="billiards_g1", format="eightball", seats=("A",), seed=2, first="A", action_level="high",
                     level=1)                                      # seed 2's toss falls 0: the player breaks
BREAK = {"type": "shoot", "aim_deg": 90.0, "speed": 1.5, "cue_x": 0.4953, "cue_y": 0.25, "bridge": "hand"}

import builtin_players as BP  # noqa: E402  (the plugin's directory is on sys.path now)
import eightball as E8  # noqa: E402
import headcam as HC  # noqa: E402
import stage as ST  # noqa: E402

LOOK = {"x": -0.55, "y": 0.99, "yaw": 0.0}                         # the middle of the left side, facing +x


def _refused(m, q) -> str:
    try:
        m.camera_job("A", q)
    except Refused as e:
        return str(e)
    raise AssertionError(f"accepted {q}")


def test_exploit_looks():
    """E14: a look (an observation's query) places the robot only kinematically: the match, its state and its
    observation are unchanged; a look stands only where a stroke may (refused elsewhere, and a refused look is not
    counted); at most MAX_LOOKS looks per seat and shot (the next is refused, the view from where the robot stands is
    still given); the count starts again at the next shot."""
    m = SPORT.build(SINGLE)
    d0, obs0 = m.state_digest(), json.dumps(m.observe("A"), sort_keys=True)
    _, meta = m.camera_job("A", dict(LOOK))
    assert meta["look"] == {**LOOK, "bridge": "rest", "posed": False} and meta["looks_left"] == G["MAX_LOOKS"] - 1
    cam = meta["cameras"][0]
    assert abs(cam["position_world"][0] + 0.45) < 0.15 and abs(cam["position_world"][1] - 0.99) < 0.05, cam
    for q, why in (({"x": 0.5, "y": 0.5, "yaw": 0.0}, "cannot stand there"),            # on the table
                   ({"x": -0.12, "y": 0.99, "yaw": 0.0}, "cannot stand there"),         # against its rail
                   ({"x": -0.55, "y": 0.99}, "yaw must be a finite number"),
                   ({"x": "left", "y": 0.99, "yaw": 0.0}, "x must be a finite number"),
                   ({**LOOK, "aim": 10.0}, "unknown fields"),
                   ({**LOOK, "bridge": "hand2"}, "bridge must be one of"),
                   ({**LOOK, "q": [0.0] * 28}, "q must be a list of 29"),
                   ({**LOOK, "q": [9.0] * 29}, "outside its range")):
        assert why in _refused(m, q), (q, _refused(m, q))
    carry = [float(v) for v in ST.carry("rest")]
    bent = list(carry)
    bent[12 + 2] = 0.4                                              # the waist's pitch: the torso bends forward
    _, posed = m.camera_job("A", {**LOOK, "q": bent})
    assert posed["look"]["posed"] and posed["looks_left"] == G["MAX_LOOKS"] - 2
    assert posed["cameras"][0]["position_world"] != cam["position_world"]
    for i in range(G["MAX_LOOKS"] - 2):
        assert m.camera_job("A", {**LOOK, "y": 0.9 + 0.01 * i})[1]["looks_left"] == G["MAX_LOOKS"] - 3 - i
    assert "at most" in _refused(m, dict(LOOK))
    assert "looks_left" in m.camera_job("A", None)[1] and m.camera_job("A", {})[1]["looks_left"] == 0
    assert m.state_digest() == d0 and json.dumps(m.observe("A"), sort_keys=True) == obs0
    layer = SPORT.action_layer("high")
    m.apply("A", layer.lower("A", layer.parse("A", BREAK, m, {"clock_left_s": {"A": 3600.0}}), None, m)[0])
    if m.to_move() == "A":
        assert m.camera_job("A", dict(LOOK))[1]["looks_left"] == G["MAX_LOOKS"] - 1
    visual_only()


def _scatter(rng, n=16) -> dict:
    ids = ["cue"] + [str(i) for i in range(1, 16)]
    out = {}
    while len(out) < n:
        p = (float(rng.uniform(E8.R, E8.W - E8.R)), float(rng.uniform(E8.R, E8.L - E8.R)))
        if all(math.dist(p, q) > 2.05 * E8.R for q in out.values()):
            out[ids[len(out)]] = p
    return out


def test_detector_accuracy():
    """The platform's detector (the peers', the built-in players') on four looks of a few random layouts: every ball
    found with its number, its centre within a few mm (docs/screening/billiards_g1/headcam/results.json: 50 layouts);
    the peers' table (plugin.perceived) is the same fusion."""
    P = BP.detector()
    P.set_table(G["table_spec"]())
    assert HC.HOME == (P.LOOKS["head"]["x"], P.LOOKS["head"]["y"], P.LOOKS["head"]["yaw"])
    for v in P.LOOKS.values():
        assert ST.legal_stance((v["x"], v["y"], math.radians(v["yaw"])), "rest") is None, v
    rng = np.random.default_rng(31)
    errs = []
    for _ in range(3):
        pos = _scatter(rng)
        seen = G["perceived"](pos)
        assert sorted(seen) == sorted(pos), (sorted(seen), sorted(pos))
        errs += [math.dist(seen[b], pos[b]) for b in pos]
    assert float(np.median(errs)) < 0.0015 and max(errs) < 0.01, (np.median(errs), max(errs))


def test_head_camera_is_the_real_g1s():
    """The head camera is the real G1's (billiards_g1-7; the user, 10-29): the D435i colour stream (42.5 degrees
    vertical, 69.4 across at 1280 x 720) where Unitree's g1 URDF mounts it in torso_link, tilted 47.6 degrees down."""
    H = HC.head("rest")
    H.set(H.pose(HC.HOME[0], HC.HOME[1], math.radians(HC.HOME[2])), {})
    t = H.m.body("torso_link").id
    R = H.d.xmat[t].reshape(3, 3)
    assert np.allclose(R.T @ (H.d.cam_xpos[H.cam] - H.d.xpos[t]), HC.MOUNT[0], atol=1e-9)
    fwd = R.T @ -H.d.cam_xmat[H.cam].reshape(3, 3)[:, 2]
    assert abs(math.degrees(math.atan2(-fwd[2], fwd[0])) - 47.6) < 0.05 and abs(fwd[1]) < 1e-9, fwd
    cam = H.camera()
    assert cam["image_px"] == [1280, 720] and abs(math.degrees(2 * math.atan(640 / cam["fx"])) - 69.4) < 0.2


def _stroke() -> dict:
    """One of the platform's strokes in the stroke stage, as JSON (bit for bit: floats round-trip)."""
    import skill
    pos = {"cue": (0.45, 0.9), "3": (0.6, 1.4), "9": (0.2, 0.5)}
    p = skill.plan(pos, 72.0, 1.0, 0.1, -0.1, "rest")
    st = ST.run(pos, "rest", p["stance"], p["rows"], qd=p.get("qd"), kp=p.get("kp"), kd=p.get("kd"), tau=p.get("tau"),
                grip_m=p.get("grip_m"), controller=p.get("controller"))
    return json.loads(json.dumps({k: v for k, v in st.items() if k != "frames"}, default=float))


def visual_only():
    """The head camera's scene is visual only: a stroke measured in a fresh process that never builds it is bit for
    bit the stroke measured here after drawing looks with both bridges (and their stance checks)."""
    code = ("import json, sys; sys.path[:0] = %r\n"
            "from core.episode import load_plugin\nload_plugin(%r)\n"
            "import importlib.util as u\n"
            "s = u.spec_from_file_location('t', %r); t = u.module_from_spec(s); s.loader.exec_module(t)\n"
            "assert 'headcam' not in sys.modules or not sys.modules['headcam']._HEADS\n"
            "print(json.dumps(t._stroke()))\n") % (sys.path, PLUGIN, __file__)
    fresh = json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                                      env=dict(os.environ)).stdout.strip().splitlines()[-1])
    m = SPORT.build(SINGLE)
    for bridge in ("rest", "hand"):
        job, _ = m.camera_job("A", {**LOOK, "bridge": bridge})
        SPORT.worker_call(None, "render", job)
    assert _stroke() == fresh
