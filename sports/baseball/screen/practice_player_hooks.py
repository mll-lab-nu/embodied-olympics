"""The practice partner's strength check (sport.toml [devworld.practice_player] strength): tools/screen/play.py with these hooks.

  practice_player   the practice partner (practice_player/partner.py), the black-box practice player; it observes every 2 control steps
        with the camera images, as in a practice world (no ground truth; play.py --every 2: [devworld.practice_player] every)

    format single, --level 1 / 3:    the partner (seat A) against the scripted team at that level
    format duel, --variant practice_player:      the partner against itself (both seats)

    python3 /tools/play.py --hooks /code/hooks/practice_player_hooks.py --variant practice_player --format single --level 1 --seed S --out DIR
    python3 sports/baseball/screen/practice_player_hooks.py stage DIR       the simulator and the code for the matches, once
    python3 sports/baseball/screen/practice_player_hooks.py batch N DIR     match N (1-30) of the grid below in the sport's image
                                                               (cluster A: qsub.sh ... --array 1-30)
    python3 sports/baseball/screen/practice_player_hooks.py video OUT.mp4 [SEED]   a practice world's match against the partner
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "practice_player"))

import partner  # noqa: E402

FORMAT = "single"
ACTION_LEVEL = "low"


def make_player(variant, spec, seat, seed, delay, opts):
    if variant != "practice_player":
        raise SystemExit(f"practice_player_hooks: unknown variant {variant!r} (only practice_player)")
    return partner.Partner(spec, seat, seed)


def wants_images(player, m, seat):
    return True


def summary(res, players):
    return {s: getattr(p, "log", [])[-80:] for s, p in players.items()}


# ---------------------------------------------------------------------------------------------- the strength batch
GRID = [("single", 1), ("single", 3), ("duel", None)]   # x seeds 1-10: match n (1-30) is GRID[(n-1) // 10], seed (n-1) % 10 + 1


def stage(data: str) -> None:
    """DIR/sim and DIR/code as tools/screen/batch.py stages them, the partner's practice_player/ beside the hooks (once, before
    the matches: a shared file system's locks do not hold across nodes)."""
    import shutil
    sys.path.insert(0, str(HERE.parents[2] / "tools" / "screen"))
    import batch as B                                  # tools/screen/batch.py
    d = Path(data).resolve()
    d.mkdir(parents=True, exist_ok=True)
    B.stage("baseball", d, True)
    shutil.copytree(HERE.parent / "practice_player", d / "code" / "practice_player", dirs_exist_ok=True)
    (d / ".staged").write_text("ok\n")


def batch(n: int, data: str, image: str = "ghcr.io/mll-lab-nu/eai-olympiad:0.1.0") -> int:
    """Match n of the strength grid in the sport's image (DIR staged by stage()), its result in
    DIR/runs/<format>-L<level>/s<seed>/result.json."""
    import os
    import subprocess
    d = Path(data).resolve()
    if not (d / ".staged").exists():
        raise SystemExit(f"{d} is not staged: practice_player_hooks.py stage {d}")
    fmt, level = GRID[(n - 1) // 10]
    seed = (n - 1) % 10 + 1
    out = d / "runs" / f"{fmt}-L{level}" / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    args = ["--hooks", "/code/hooks/practice_player_hooks.py", "--variant", "practice_player", "--format", fmt, "--seed", str(seed),
            "--action-level", "low", "--every", "2", "--out", "/out"] + (["--level", str(level)] if level else [])
    cmd = ["docker", "run", "--rm", "--network", "none", "-e", "HOME=/tmp", "-e", "OMP_NUM_THREADS=1",
           "-e", f"LP_NUM_THREADS={os.environ.get('RO_CORES', '2')}", "-e", "MUJOCO_GL=osmesa",
           "-e", "PYOPENGL_PLATFORM=osmesa", "-e", "PYTHONDONTWRITEBYTECODE=1",
           "-v", f"{d / 'sim'}:/srv:ro", "-v", f"{d / 'code'}:/code:ro", "-v", f"{out}:/out", "-w", "/srv",
           image, "python3", "/code/play.py", *args]
    with open(out / "run.log", "w") as log:
        return subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)


# ---------------------------------------------------------------------------------------------- the video
def video(out: str, seed: int = 4, seconds: float = 150.0, keep: float = 50.0, fps: int = 25) -> dict:
    """A practice world against the partner (core/practice.py PracticeWorld, opponent practice_player: the practice player in this
    process, as core/practice_player.py's Local), your side played by a second copy of the partner (a stand-in program): the
    broadcast camera beside your robot's head camera (your catcher's while you field, your batter's while you bat),
    25 frames a second; the `keep` s with the most pitches to an H.264 mp4."""
    import os
    import numpy as np
    from PIL import Image, ImageDraw
    repo = HERE.parents[2]
    sys.path[:0] = [str(repo), str(repo / "framework")]
    os.environ["PYTHONPATH"] = os.pathsep.join([str(repo), str(repo / "framework"), str(HERE.parent / "practice_player"),
                                                os.environ.get("PYTHONPATH", "")])   # the render workers too
    os.environ["PRACTICE_PLAYER_LOCAL"] = "partner:Partner"
    from core import practice, taskspec
    from core.observe import CameraWorker, players_scene
    from core.sport import MatchConfig
    import imageio.v2 as imageio
    taskspec.reset()
    plugin = str(HERE.parent / "plugin.py")
    cfg = MatchConfig(sport="baseball", format="duel", seats=("A", "B"), seed=1, first="A", action_level="low")
    w = practice.PracticeWorld(plugin, cfg, "A", "practice_player", seed, {"first": "you"})
    m = w.m
    me = partner.Partner(w.pp_spec("A"), "A", seed + 1)        # your side: the stand-in
    cam = CameraWorker(players_scene(w.sport, plugin, w.cfg), None)
    every = round(1.0 / fps / m.dt)
    full = str(Path(out).with_suffix(".full.mp4"))
    writer = imageio.get_writer(full, fps=fps, codec="libx264", quality=8, macro_block_size=4,
                                ffmpeg_params=["-pix_fmt", "yuv420p"])
    n_frames, releases, last_release = 0, [], None
    while m.k * m.dt < seconds and m.phase().state != "finished":
        if m.k % 2 == 0:                                 # (as the partner observes: its legs' 50 Hz)
            v = w.pp_view("A")
            body = me.act(v)
            acts = [body] if body is not None else []
        else:
            acts = []
        w.step({"acts": acts, "n": 1})
        if m.ump is not None and m.ump.released is not None and m.ump.released != last_release:
            last_release = m.ump.released
            releases.append(n_frames)
        if m.k % every == 0:
            mine = m.on_field(m.side_of_seat("A"))
            head = "catcher" if "catcher" in mine else m.entity_of(m.batter_slot()) if m.batter_slot() is not None \
                else next(iter(mine))
            cams = [c for c in m.cameras("A") if c["name"] in ("broadcast", head)]
            cams = [{**c, "width": 720, "height": 540} if c["name"] != "broadcast" else c for c in cams]
            img = cam.draw(m.render_state(), sorted(cams, key=lambda c: c["name"] != "broadcast"), 2)
            fr = Image.open(__import__("io").BytesIO(img["png"])).convert("RGB")
            dr = ImageDraw.Draw(fr)
            g = m.game_view(m.side_of_seat("A"))
            dr.text((8, 6), f"practice world vs partner (practice player: side B) | inning {g['inning']} {g['half']} | "
                            f"runs you {g['runs']['you']} - partner {g['runs']['opponent']} | "
                            f"{g['balls']}-{g['strikes']}, {g['outs']} out | stage {g['stage']}", fill=(255, 255, 0))
            dr.text((968, 6), f"your {head}'s head camera", fill=(255, 255, 0))
            writer.append_data(np.asarray(fr))
            n_frames += 1
    w.close()
    writer.close()
    n = round(keep * fps)                             # the window with the most pitches (from 1 s before one)
    starts = [max(0, min(n_frames - n, r - fps)) for r in releases] or [max(0, n_frames - n)]
    start = max(starts, key=lambda a: sum(a <= r < a + n for r in releases))
    import imageio_ffmpeg
    subprocess_args = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{start / fps:.2f}",
                       "-i", full, "-t", f"{keep:.2f}", "-c:v", "libx264", "-crf", "27", "-preset", "slow",
                       "-pix_fmt", "yuv420p", "-an", out]
    __import__("subprocess").run(subprocess_args, check=True)
    return {"frames": min(n, n_frames), "from_s": round(start / fps, 1), "pitches": len(m.pitches),
            "results": [p.get("result") for p in m.pitches], "scores": m.scores(), "full": full}


if __name__ == "__main__":
    if sys.argv[1:2] == ["stage"]:
        sys.exit(stage(sys.argv[2]))
    if sys.argv[1:2] == ["batch"]:
        sys.exit(batch(int(sys.argv[2]), sys.argv[3]))
    if sys.argv[1:2] == ["video"]:
        print(video(sys.argv[2], *(int(x) for x in sys.argv[3:4])))
        sys.exit(0)
    print(__doc__)
