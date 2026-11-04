"""The receiving pair's head cameras on the policy's bench (bench.py), drawn as the match draws a seat's observation
(core.observe.CameraWorker on camera_scene(players_scene) with camera_opts, the task's columns): one service, the
rows 0.5 s before the first touch and at it (or, if the ball is not touched, 0.5 s before it lands and at it).

    python receiver/shot.py WHO SIGHT SEED J OUT.png     (in sports/beachvolleyball, the repository on the path)
"""
import collections
import io
import os
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  (puts the sport on the path)
import b9  # noqa: E402
import plugin  # noqa: E402
import scripted  # noqa: E402
from PIL import Image  # noqa: E402
from core import parity  # noqa: E402
from core import spec as spec_mod  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.observe import CameraWorker, camera_opts, camera_scene, players_scene  # noqa: E402
from core.sport import MatchConfig  # noqa: E402
from receiver import Receiver  # noqa: E402

PLUGIN = str(bench.SPORT / "plugin.py")
BEFORE = 50                                                     # control steps (0.5 s)


def main():
    who, sight, seed, j, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    level = {"L1": 1, "L2": 2, "L3": 3, "boss": scripted.BOSS}[who]
    sight, react, ready = bench.setting(level, sight)
    sport = load_plugin(PLUGIN)
    decl = spec_mod.load(PLUGIN)
    base = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=1, first="A", action_level="low",
                       level=level, params=plugin.PIN)
    tm = parity.seat_timing(base, plugin.DECL)
    L, lead = max(1, tm.latency("camera") or 0), tm.lead()
    S = sport.build(base).W.spec
    ball = S["ball"] | {"air_density_kg_m3": S["air_density_kg_m3"]}
    svs = b9.services(j + 1, seed, ball, S["wind_max_m_s"], b9.DEPTH, b9.APEX)
    w = os.environ.get("RX_WEIGHTS") or HERE / "receiver_g1.npz"
    rxs = [Receiver(w), Receiver(w)]
    recent, got, build = collections.deque(maxlen=BEFORE + 1), {}, sport.build

    def hooked(c):
        m = build(c)
        step = m.step

        def stepped():
            events = step()
            them = [i for i in range(4) if m.team[i] == "scripted"]
            recent.append({"state": m.render_state(), "k": m.k,
                           "cams": [plugin.head_camera(m.W.model, m.W.data, i, f"head{n + 1}")
                                    for n, i in enumerate(them)]})
            if "at" not in got and any(e["kind"] in ("touch", "land") for e in events or []):
                got["before"], got["at"] = recent[0], recent[-1]
            return events
        m.step = stepped
        return m

    sport.build = hooked
    cfg = replace(base, seed=1000 + j)
    r = bench.receive(sport, cfg, svs[j], level, sight, L, lead, rxs, ball, react, ready)
    print({k: r.get(k) for k in ("good", "why", "part", "who")}, flush=True)
    cols = int((decl.get("observation") or {}).get("columns", 2))
    cw = CameraWorker(camera_scene(players_scene(sport, PLUGIN, cfg), PLUGIN, decl), cfg.renderer,
                      opts=camera_opts(decl))
    ims = []
    for key in ("before", "at"):
        d = cw.draw(got[key]["state"], got[key]["cams"], cols)
        ims.append(Image.open(io.BytesIO(d["png"])).convert("RGB"))
        print(key, "k", got[key]["k"], "renderer", d["renderer"],
              "tiles", [(t.get("name"), t.get("w", t.get("width")), t.get("h", t.get("height"))) for t in d["tiles"]],
              "opts", camera_opts(decl), flush=True)
    w, h = ims[0].size
    sheet = Image.new("RGB", (w, 2 * h), "white")
    for i, im in enumerate(ims):
        sheet.paste(im, (0, i * h))
    sheet.save(out)
    print("sheet", sheet.size, out)


if __name__ == "__main__":
    main()
