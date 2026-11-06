"""A match of the reference player (builtin_players.OpenReference: camera images only, the learned striker) against
the platform opponent at a level, or a duel of two reference players (LEVEL 0), played in-process (core/local.py) at
the live control cadence (EVERY = 2: the reference's control loop sends joint targets at 50 Hz), rendered from a side camera that sees both robots and the whole
table, 25 frames per second of game time, with the score and the rally's hit count burnt in. Runs in the assembled
simulator directory (/srv).

    python3 /srv/match_video.py OUT_DIR SEED LEVEL [FIRST]     (LEVEL 0: a duel; env LV: JSON level overrides)
OUT_DIR/full.mp4 (every frame of the match), OUT_DIR/points.json (per point: the first and last frame, hits, winner,
how), OUT_DIR/result.json (the match's result and the robots' counters).
"""
import json
import os
import sys

sys.path.insert(0, "/srv")
sys.path.insert(0, "/srv/sport/sim")
import numpy as np  # noqa: E402

from core import local  # noqa: E402
from core.episode import load_plugin  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

P = "/srv/sport/plugin.py"
EVERY = int(os.environ.get("EVERY", "2"))
W_PX, H_PX = 1280, 720
NAMES, TITLE = ("A", "B"), ""
FRAME_STEPS = 4                    # control steps (10 ms) per frame: 25 frames per game second


def main(a):
    out, seed = a[0], int(a[1])
    level = int(a[2]) if len(a) > 2 else 0
    first = a[3] if len(a) > 3 else ("A" if (seed % 2 or level) else "B")
    os.makedirs(out, exist_ok=True)
    import imageio
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont
    import g1duel as GD

    S = load_plugin(P)
    global NAMES, TITLE
    lvn = {4: "BOSS"}.get(level, f"L{level}")
    NAMES = ("ref", lvn) if level else ("A", "B")
    TITLE = (f"G1 vs G1: our reference (camera-only) vs the platform opponent {lvn}" if level else
             "G1 vs G1: both seats our reference (camera-only)")
    if os.environ.get("LV") and level:
        import opponent as OP
        OP.LEVELS[level] = dict(OP.LEVELS[level], **json.loads(os.environ["LV"]))
    games = []
    orig_init = GD.Game.__init__

    def init(self, *x, **k):
        orig_init(self, *x, **k)
        games.append(self)
    GD.Game.__init__ = init
    try:
        font, small = ImageFont.load_default(size=26), ImageFont.load_default(size=20)   # Pillow >= 10.1
    except TypeError:
        font = small = ImageFont.load_default()
    st = {"r": None, "cam": None, "n": 0, "pt": None, "points": []}
    writer = imageio.get_writer(os.path.join(out, "full.mp4"), fps=25, codec="libx264", quality=8,
                                macro_block_size=8, ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    orig_step = GD.Game.step

    def step(self, *x, **k):
        r = orig_step(self, *x, **k)
        if not games or self is not games[-1] or self.k % FRAME_STEPS:
            return r
        if st["r"] is None:
            self.W.m.vis.global_.offwidth, self.W.m.vis.global_.offheight = W_PX, H_PX
            st["r"] = mj.Renderer(self.W.m, H_PX, W_PX)
            c = mj.MjvCamera()
            c.lookat[:] = (0.0, 0.0, 0.25)
            c.distance, c.azimuth, c.elevation = 5.6, 0.0, -17.0
            st["cam"] = c
        rs = self.rs
        if rs["state"] not in ("rest", "live"):
            return r
        st["r"].update_scene(self.W.d, st["cam"])
        im = Image.fromarray(st["r"].render())
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W_PX, 44], fill=(10, 10, 10))
        sc = self.score
        d.text((16, 8), f"{NAMES[0]}  {sc['A']} : {sc['B']}  {NAMES[1]}", fill=(255, 255, 255), font=font)
        d.text((330, 12), f"point {rs['point'] + 1}   rally hits {rs['hits_in_point']}   server "
               f"{NAMES[0] if rs['server'] == 'A' else NAMES[1]}", fill=(230, 230, 230), font=small)
        d.text((W_PX - 560, 12), TITLE, fill=(200, 200, 200), font=small)
        writer.append_data(np.asarray(im))
        pt = rs["point"]
        if st["pt"] != pt:
            st["points"].append({"point": pt + 1, "f0": st["n"]})
            st["pt"] = pt
        st["points"][-1]["f1"] = st["n"]
        st["n"] += 1
        return r
    GD.Game.step = step
    if level:
        cfg = MatchConfig.from_json(dict(sport="tabletennis_g1", format="match", seats=["A"], seed=seed, first="A",
                                         action_level="low", sides=None, level=level))
        names = {"A": "reference"}
    else:
        cfg = MatchConfig.from_json(dict(sport="tabletennis_g1", format="duel", seats=["A", "B"], seed=seed,
                                         first=first, action_level="low", sides=None))
        names = {"A": "reference", "B": "reference"}
    res = local.play(S, cfg, local.make_players(S, cfg, names, plugin=P), plugin=P, every=EVERY)
    writer.close()
    f = res["final_fields"]
    pts = f["points"]
    for i, p in enumerate(st["points"]):
        if i < len(pts):
            p.update({k: pts[i].get(k) for k in ("winner", "how", "hits", "server", "let")})
    json.dump(st["points"], open(os.path.join(out, "points.json"), "w"), indent=1)
    json.dump(dict(seed=seed, level=level, first=first, every=EVERY, scores=res["scores"], winner=res["winner"], k=res["k"],
                   frames=st["n"], points=pts, robots=f.get("robots")), open(os.path.join(out, "result.json"), "w"))
    print(seed, res["scores"], [p.get("hits") for p in pts], st["n"], "frames", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
