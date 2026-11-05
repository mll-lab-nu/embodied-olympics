"""A short video of the practice player in the practice world (the report's videos): the low tasks' oracle
(builtin_players.OpenReference) on seat A against the practice player in a mode (/new scene {"practice_player": MODE})
on practice seed S, as screen/practice_player_strength.py plays it, drawn as render.replay_video draws a match (the
spectator scene, the renderer, sport.toml [broadcast] camera at VIDEO_SCALE times its size up to the release, then
render.house_camera until the stones rest, held hold_s).

    scan    every throw of the practice player: its number, the end, the throw in the end, its shot, each side's stones
            in play before the oracle's throw and after its own, the shot stone after it (one JSON row each), no drawing
    video   the throws --throws N[,M..] of the practice player, each after the oracle's throw before it, and the house
            before that oracle throw held 1.5 s

    python3 sports/curling_g1/screen/practice_player_video.py scan --mode strong --seed 3
    python3 sports/curling_g1/screen/practice_player_video.py video --mode strong --seed 3 --throws 7 --out pp.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "practice_player"), str(HERE.parents[1])]
PLUGIN = str(HERE / "plugin.py")


def world(mode: str, seed: int):
    os.environ["PRACTICE_PLAYER_LOCAL"] = "player:Player"
    from core import practice, taskspec
    from core.local import seat_spec
    from core.sport import MatchConfig
    import builtin_players as B
    taskspec.reset()
    cfg = MatchConfig(sport="curling_g1", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    w = practice.PracticeWorld(PLUGIN, cfg, "A", "practice_player", seed, first="you",
                               scene={"practice_player": mode})
    spec = json.loads(json.dumps(seat_spec(w.sport, w.cfg, "A", w.m, w.plugin), default=float))
    return w, B.OpenReference(spec, "A", seed), next(iter(w.pp.players.values()))


def shot_of(pp) -> str:
    p = pp.p
    if getattr(p, "choice", None):                     # mode l1
        c = p.choice
        return f"{'draw' if c['target'][2] == 0 else 'hit'} to ({c['target'][0]:.2f}, {c['target'][1]:.2f}) {c['spin']}"
    return str(getattr(p, "last", ""))


def count(stones) -> dict:
    """In play: the oracle's (yellow, team 0) and the practice player's (red) stones."""
    return {"oracle": sum(1 for s in stones if s["team"] == 0), "practice_player": sum(1 for s in stones if s["team"] == 1)}


def shot_stone(stones):
    """Whose stone is closest to the button in the house, and how far (None: no stone in the house)."""
    import curling as C
    h = sorted((C.dist_tee(s["x"], s["y"]), s["team"]) for s in stones if C.in_house(s["x"], s["y"]))
    return [("oracle", "practice_player")[h[0][1]], round(h[0][0], 2)] if h else None


def play(mode: str, seed: int, throws: set, out: str | None, hold_s: float = 1.0):
    w, ref, pp = world(mode, seed)
    rows, k, video = [], [0], None
    if out:
        import imageio.v2 as imageio
        import renderers
        import render
        from core import spec as spec_mod
        from core.spectator import spectator_scene
        from renderers.base import CameraDef
        decl = spec_mod.load(PLUGIN)
        bc = decl.get("broadcast") or {}
        fps, base = int(bc.get("fps", 10)), dict(bc["camera"])
        base["width"], base["height"] = render.VIDEO_SCALE * int(base["width"]), render.VIDEO_SCALE * int(base["height"])
        scene, _ = spectator_scene(w.sport, PLUGIN, w.cfg)
        R = renderers.load(w.cfg.renderer or (decl.get("observation") or {}).get("renderer") or renderers.DEFAULT)(scene)
        house = render.house_camera(base["height"])
        x0 = (base["width"] - house["width"]) // 2
        video = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=8)
        state = {"n": 0, "top": False}

        def put(st, cam, n=1):
            img = R.render(st, [CameraDef.from_dict(cam)])[0]
            if cam is house:
                img = np.pad(img, ((0, 0), (x0, base["width"] - house["width"] - x0), (0, 0)), constant_values=20)
            for _ in range(n):
                video.append_data(img)
            state["n"] += n

        def draw(frames):
            for st in frames:
                state["top"] = st.get("released") is not None
                put(st, house if state["top"] else base)
            put(w.m.render_state(), house if state["top"] else base, max(1, int(round(fps * hold_s))))
    w.m.spectator_frames()                             # the recorder on the match (the throws from here on)
    pending = {"before": None}
    act = pp.act

    def acting(view):                                  # the oracle's throw is in; the practice player's next
        frames = w.m.spectator_frames()
        if video is not None and k[0] + 1 in throws:
            put(pending["before"], house, int(round(fps * 1.5)))
            draw(frames)
        return act(view)
    pp.act = acting
    while w.phase != "over":
        pending["before"] = w.m.render_state()
        before = w.truth_of()["stones"]
        st = w.m.observe("B")
        r = w.step({"acts": [ref.act(w.pp_view("A"))]})
        frames = w.m.spectator_frames()
        if r.get("practice_player", {}).get("acts", 0) > k[0]:
            k[0] = r["practice_player"]["acts"]
            after = w.truth_of()["stones"]
            row = {"throw": k[0], "end": st.get("end"), "throw_in_end": (st.get("throw_in_end") or 0) + 1,
                   "shot": shot_of(pp), "stones_before": count(before), "stones_after": count(after),
                   "shot_stone_after": shot_stone(after), "score": r["now"]["score"]}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if video is not None and k[0] in throws:
                draw(frames)
        if not r["done"]:
            ref.review(r["results"][0])
        if video is not None and k[0] >= max(throws):
            break
    w.close()
    if video is not None:
        video.close()
        print(json.dumps({"video": out, "frames": state["n"], "fps": fps, "seconds": round(state["n"] / fps, 1)}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["scan", "video"])
    ap.add_argument("--mode", default="strong", choices=["strong", "l1"])
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--throws", default="")
    ap.add_argument("--out")
    a = ap.parse_args()
    throws = {int(x) for x in a.throws.split(",") if x}
    play(a.mode, a.seed, throws, a.out if a.what == "video" else None)


if __name__ == "__main__":
    main()
