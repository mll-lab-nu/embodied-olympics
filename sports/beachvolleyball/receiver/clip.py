"""A clip of services on the policy's bench (bench.py), drawn as the match draws its images (core.observe.CameraWorker on
camera_scene(players_scene), camera_opts), 25 frames per s of game time (1x): each service from the policy's start
(PRE before the service) to 1 s after the first touch (or the landing), N services one after another.

    python receiver/clip.py WHO SIGHT SEED J OUTDIR [N] [side|follow]
        side: the receiving half from the side line; follow: close on the robot given the ball
        frames OUTDIR/f0000.png ... (ffmpeg makes the mp4); prints each service's result and its first frame
"""
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  (puts the sport on the path)
import b9  # noqa: E402
import plugin  # noqa: E402
import scripted  # noqa: E402
from core import parity  # noqa: E402
from core import spec as spec_mod  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.observe import CameraWorker, camera_opts, camera_scene, players_scene  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from receiver import Receiver  # noqa: E402

PLUGIN = str(bench.SPORT / "plugin.py")
EVERY, AFTER, FIRST = 4, 100, 10            # control steps a frame; steps after the touch; the placement's settling


def camera(kind, h, pelvis):
    if kind == "follow":                    # 2.6 m off the robot's side, towards the side line, a little above
        x, y = pelvis[0], pelvis[1]
        return {"name": "follow", "pos": [x + h * 0.6, y - 2.6, 1.6], "lookat": [x, y, 0.9], "up": [0.0, 0.0, 1.0],
                "fovy_deg": 50.0, "width": 640, "height": 360}
    return {"name": "side", "pos": [h * 3.2, -5.6, 2.5], "lookat": [h * 2.7, 0.2, 0.8], "up": [0.0, 0.0, 1.0],
            "fovy_deg": 50.0, "width": 640, "height": 360}


def main():
    who, sight0, seed, j0, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    kind = sys.argv[7] if len(sys.argv) > 7 else "side"
    out.mkdir(parents=True, exist_ok=True)
    level = {"L1": 1, "L2": 2, "L3": 3, "boss": scripted.BOSS}[who]
    sight, react, ready = bench.setting(level, sight0)
    sport = load_plugin(PLUGIN)
    decl = spec_mod.load(PLUGIN)
    base = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A", action_level="low",
                       level=level, params=plugin.PIN)
    tm = parity.seat_timing(base, plugin.DECL)
    L, lead = max(1, tm.latency("camera") or 0), tm.lead()
    S = sport.build(base).W.spec
    ball = S["ball"] | {"air_density_kg_m3": S["air_density_kg_m3"]}
    svs = b9.services(j0 + n, seed, ball, S["wind_max_m_s"], b9.DEPTH, b9.APEX)
    w = os.environ.get("RX_WEIGHTS") or HERE / "receiver_g1.npz"
    build = sport.build
    cw, frame = None, 0
    for j in range(j0, j0 + n):
        states, mark = [], {}

        def hooked(c):
            m = build(c)
            step = m.step

            def stepped():
                events = step()
                states.append((m.render_state(), m.W.data.xpos.copy()))
                if "end" not in mark and any(e["kind"] in ("touch", "land") for e in events or []):
                    mark["end"] = len(states) + AFTER
                return events
            m.step = stepped
            mark["m"] = m
            return m

        sport.build = hooked
        cfg = replace(base, seed=1000 + j)
        r = bench.receive(sport, cfg, svs[j], level, sight, L, lead, [Receiver(w), Receiver(w)], ball, react, ready)
        sport.build = build
        m = mark["m"]
        rx = r.get("who")
        h = m.side_of_robot(rx) if rx is not None else 1
        pel = m.W.pelvis[rx] if rx is not None else None
        if cw is None:
            cw = CameraWorker(camera_scene(players_scene(sport, PLUGIN, cfg), PLUGIN, decl), cfg.renderer,
                              opts=camera_opts(decl))
        end = min(len(states), mark.get("end", len(states)))
        print({"j": j, "t0_s": round(frame / 25, 2), **{k: r.get(k) for k in ("good", "why", "part", "who", "seen")}},
              flush=True)
        for k in range(FIRST, end, EVERY):
            p = states[k][1][pel] if pel is not None else np.array([h * 2.7, 0.0, 0.8])
            d = cw.draw(states[k][0], [camera(kind, h, p)], 1)
            (out / f"f{frame:04d}.png").write_bytes(d["png"])
            frame += 1
    print("frames", frame, "seconds", round(frame / 25, 2), out, flush=True)


if __name__ == "__main__":
    main()
