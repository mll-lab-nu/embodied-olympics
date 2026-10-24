"""The official opponent's strength, integrity and power (sport.toml D13, D14; tools/check stage 5's reference check):
matches of the reference (or a level) against each level, in process, as stage 5 plays them (reference_check.py).

    python3 sports/baseball/screen/opponents.py match PLAYER LEVEL SEED OUT.json
    python3 sports/baseball/screen/opponents.py table DIR [DIR ...]
    python3 sports/baseball/screen/opponents.py video LEVEL OUT.mp4 [SEED] [SECONDS] [KEEP]

match: PLAYER truth (the reference with the ball's true position), camera (the camera-only reference: its fixed
cameras drawn) or L1-L3 (that peer level playing your side, seat A, at the low level: the BOSS against a level) on
seat A against the official opponent at LEVEL (format single, you bat first); OUT.json: won, scores, the stats per
side (runs, hits, outs by kind, walks, strikes), the opponent's record (its refused commands, the BOSS's reads), its
per-step compute (the opponent's act, and the whole Match.step: p50 / p99 / max ms, steps over 50 ms), the power
meter's peaks of the opponent's robots (final.json power) and the wall time. table: the strength table per (player,
level) and stage 5's verdicts (tools/check.py calibration_verdict, camera_verdict). video: the broadcast camera beside
the reference's head camera (its catcher's while it fields, its batter's while it bats) against LEVEL, 25 frames a
second, the KEEP s (default 45) of the first SECONDS (default 400) of match time with the most pitches, H.264.
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPORT = HERE.parent
REPO = SPORT.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "framework")]
from core.episode import load_plugin  # noqa: E402

load_plugin(str(SPORT / "plugin.py"))
import numpy as np  # noqa: E402

import builtin_players as BP  # noqa: E402
import scripted  # noqa: E402
import plugin as P  # noqa: E402
import reference_check as RC  # noqa: E402
from core import local  # noqa: E402
from core.sport import MatchConfig  # noqa: E402

PLUGIN = str(SPORT / "plugin.py")
PARTS = ("reaches", "eases", "quick_steps", "bat", "run", "pitch", "catch", "catcher_up", "field", "quick_throw", "receive",
         "throw_for", "plan_catch")   # the opponent's timed parts (field: quick_throw, receive, throw_for in it)


class Idle:
    def act(self, view):
        return None


class Timed:
    """The sport with each match's opponent and step timed, and (a level as the player) its team on side A."""

    def __init__(self, sport, team_level=None):
        self.sport, self.match, self.team_level = sport, None, team_level
        self.opp, self.step, self.over = [], [], {}

    def __getattr__(self, name):
        return getattr(self.sport, name)

    def build(self, cfg):
        m = self.sport.build(cfg)
        if self.team_level is not None:              # a peer level plays side A (screening only: Match.extra)
            m.extra.append(scripted.PeerTeam(m, m.sides[0], self.team_level))
            m.reset()
        act, step, opp, stp = m.scripted.act, m.step, self.opp, self.step
        parts = self.parts = {}                      # the opponent's parts' compute (max ms, steps over 50 ms)
        for name in PARTS:
            f = getattr(m.scripted, name, None)
            if f is None:
                continue

            def timed_part(*a, _f=f, _n=name, **kw):
                t0 = time.perf_counter()
                out = _f(*a, **kw)
                dt = 1000.0 * (time.perf_counter() - t0)
                rec = parts.setdefault(_n, [0.0, 0])
                rec[0], rec[1] = max(rec[0], round(dt, 1)), rec[1] + (dt > 50.0)
                return out
            setattr(m.scripted, name, timed_part)

        def timed_act():
            t0 = time.perf_counter()
            act()
            opp.append(time.perf_counter() - t0)

        def timed_step():
            t0 = time.perf_counter()
            out = step()
            stp.append(time.perf_counter() - t0)
            return out
        m.scripted.act, m.step = timed_act, timed_step
        meter, over, team = m.meter, self.over, m.scripted   # each control step the opponent's robots over a cap

        def metered():
            meter()
            W, p1 = m.W, m.W.power_1s()
            for ent, i in m.on_field(team.side).items():
                if W.power[i] > 2700.0 or p1[i] > 1000.0:
                    last = over.get(ent)
                    if last is not None and m.k - last["k_end"] <= 5:
                        last["k_end"], last["peak"] = m.k, max(last["peak"], round(float(W.power[i])))
                        last["p1"] = max(last["p1"], round(float(p1[i])))
                        continue
                    a = W.team.arbs[i]
                    over.setdefault("events", []).append({
                        "ent": ent, "k": m.k, "stage": m.stage, "peak": round(float(W.power[i])),
                        "p1": round(float(p1[i])), "fallen": bool(W.fallen(i)), "legs": a.owner["legs"],
                        "arms": a.owner["arms"], "speed": round(float(np.hypot(*W.team.vel(i))), 2),
                        "z": round(float(W.data.qpos[W.team.rigs[i].fqadr + 2]), 3),
                        "quick": ent in getattr(team, "quick", {}), "busy": ent in getattr(team, "busy", {})})
                    over[ent] = over["events"][-1]
                    over[ent]["k_end"] = m.k
        m.meter = metered
        self.match = m
        return m


def ms(xs) -> dict:
    a = np.asarray(xs, float) * 1000.0
    if not len(a):
        return {}
    return {"p50": round(float(np.median(a)), 2), "p99": round(float(np.percentile(a, 99)), 2),
            "max": round(float(a.max()), 1), "over_50": int((a > 50.0).sum()), "steps": len(a)}


def play_match(player: str, level: int, seed: int) -> dict:
    team = int(player[1:]) if player[:1] == "L" else None
    low = team is not None
    cfg = MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, action_level="low" if low else "high",
                      level=level)
    sport = Timed(P.SPORT, team)
    if low:
        players = {"A": Idle()}
    else:
        spec = local.seat_spec(P.SPORT, cfg, "A", plugin=PLUGIN)
        eye = RC.TruthEye(lambda: sport.match.W.ball_pos()) if player == "truth" else None
        players = {"A": BP.Reference(spec, "A", seed, eye=eye)}
    t0 = time.time()
    r = local.play(sport, cfg, players, render=player == "camera", plugin=PLUGIN)
    m, ff = sport.match, r["final_fields"]
    opp = m.scripted.side
    power = {e: v for e, v in (ff["power"]["sides"].get(opp) or {}).items()}
    return {"player": player, "level": level, "seed": seed, "won": r["winner"] == "A", "finished": r["finished"],
            "scores": [r["scores"]["A"], r["scores"][opp]], "decided_by": r["decided_by"], "k": r["k"],
            "stats": ff["stats"], "opponent": ff.get("opponent"),
            **({"team": m.extra[0].record()} if m.extra else {}),
            "report": RC._counts(m.pitches, "A"), "umpire_errors": len(ff["umpire_errors"]),
            "opp_ms": ms(sport.opp), "step_ms": ms(sport.step), "opp_parts_ms": getattr(sport, "parts", {}),
            "power_peak_w": max((v["peak_w"] for v in power.values()), default=0.0),
            "power_sustained_w": max((v["sustained_w"] for v in power.values()), default=0.0),
            "power_over": [x for x in ff["power"]["over"] if x["side"] == opp],
            "power_events": sport.over.get("events", []),
            "wall_s": round(time.time() - t0, 1)}


def table(dirs) -> str:
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                rows.append(json.load(open(f)))
            except (OSError, ValueError):
                pass
    out = ["| player | level | matches | won | runs (player : level) | hits | player's outs (K / fly / force / tag / "
           "other) | level's outs | walks (player / level) | finished |", "|" + "---|" * 10]
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["player"], r["level"]), []).append(r)
    for (pl, lv), rs in sorted(groups.items()):
        n, won = len(rs), sum(r["won"] for r in rs)
        A = [r["stats"]["A"] for r in rs]
        O = [r["stats"]["opponent"] for r in rs]

        def outs(S):
            return " / ".join(str(sum(s["outs"].get(k, 0) for s in S)) for k in ("strikeout", "fly", "force", "tag",
                                                                               "other"))
        out.append(f"| {pl} | L{lv} | {n} | {won} ({100 * won / n:.0f} %) | {sum(s['runs'] for s in A)} : "
                   f"{sum(s['runs'] for s in O)} | {sum(s['hits'] for s in A)} : {sum(s['hits'] for s in O)} | "
                   f"{outs(A)} | {outs(O)} | {sum(s['walks'] for s in A)} / {sum(s['walks'] for s in O)} | "
                   f"{sum(r['finished'] for r in rs)} |")
    try:
        sys.path.insert(0, str(REPO / "tools"))
        import check as C
        truth = {lv: [{"seed": r["seed"], "won": r["won"], "scores": r["scores"], "report": r.get("report", {})}
                      for r in rs] for (pl, lv), rs in groups.items() if pl == "truth"}
        if truth:
            levels = sorted(truth)
            ok, detail = C.calibration_verdict(truth, levels)
            out.append(f"\nstage 5 calibration (truth reference): {'PASS' if ok else 'FAIL'}: {detail}")
        cam = [{"seed": r["seed"], "won": r["won"], "scores": r["scores"], "report": r.get("report", {})}
               for r in groups.get(("camera", 1), []) if r["seed"] <= 5]
        if cam:
            ok, detail = C.camera_verdict(C.tally(cam), [], [], 1)
            out.append(f"stage 5 camera-only (camera reference, L1 seeds 1-5): {'PASS' if ok else 'FAIL'}: {detail}")
    except Exception as e:  # noqa: BLE001
        out.append(f"(stage 5 verdicts not computed: {e!r})")
    kinds: dict = {}
    for r in rows:                                   # the opponent's over-cap power episodes by what it was doing
        for e in r.get("power_events", []):
            kind = ("fallen" if e["fallen"] else "quick throw" if e["quick"] else
                    "pitch" if e["ent"] == "pitcher" and e["stage"] in ("ready", "pitch") else
                    "running" if e["legs"] == "walk" and e["speed"] > 1.0 else
                    "arms (plan)" if e["arms"] == "plan" else "other")
            k = kinds.setdefault(r["level"], {}).setdefault(kind, [0, 0, 0])
            k[0], k[1], k[2] = k[0] + 1, max(k[1], e["peak"]), max(k[2], e["p1"])
    for lv in sorted(kinds):
        out.append(f"L{lv} over-cap power episodes (n, peak W, 1 s W): " +
                   "; ".join(f"{k} {v[0]} ({v[1]}, {v[2]})" for k, v in sorted(kinds[lv].items())))
    integ = [(r["player"], r["level"], r["opp_ms"], r["step_ms"], r["power_peak_w"], r["power_sustained_w"])
             for r in rows]
    for lv in sorted({x[1] for x in integ}):
        xs = [x for x in integ if x[1] == lv]
        out.append(f"L{lv}: opponent act max {max(x[2].get('max', 0) for x in xs)} ms, p99 max "
                   f"{max(x[2].get('p99', 0) for x in xs)} ms, over 50 ms {sum(x[2].get('over_50', 0) for x in xs)} of "
                   f"{sum(x[2].get('steps', 0) for x in xs)} steps; Match.step max {max(x[3].get('max', 0) for x in xs)}"
                   f" ms; power peak {max(x[4] for x in xs):.0f} W, 1 s {max(x[5] for x in xs):.0f} W")
    return "\n".join(out)


def video(level: int, out: str, seed: int = 1, seconds: float = 400.0, keep: float = 45.0, fps: int = 25) -> dict:
    """The truth reference (seat A, the high level) against `level`: the broadcast camera beside the reference's head
    camera, 25 frames a second; the `keep` s with the most pitches to an H.264 mp4 (module docstring)."""
    import io
    import subprocess

    import imageio.v2 as imageio
    import imageio_ffmpeg
    from PIL import Image, ImageDraw

    from core.observe import CameraWorker, players_scene
    cfg = MatchConfig(sport="baseball", format="single", seats=("A",), seed=seed, action_level="high", level=level)
    m = P.SPORT.build(cfg)
    spec = local.seat_spec(P.SPORT, cfg, "A", plugin=PLUGIN)
    ref = BP.Reference(spec, "A", seed, eye=RC.TruthEye(lambda: m.W.ball_pos()))
    views = local.Views(P.SPORT, cfg, m, {}, False, PLUGIN)
    cam = CameraWorker(players_scene(P.SPORT, PLUGIN, cfg), None)
    layer = P.SPORT.action_layer("high")
    every = round(1.0 / fps / m.dt)
    full = str(Path(out).with_suffix(".full.mp4"))
    writer = imageio.get_writer(full, fps=fps, codec="libx264", quality=8, macro_block_size=4,
                                ffmpeg_params=["-pix_fmt", "yuv420p"])
    n_frames, marks, last, held = 0, [], None, None
    name = {1: "L1 (peer)", 2: "L2 (peer)", 3: "L3 (peer)", 4: "L4 (BOSS)"}[level]
    while m.k * m.dt < seconds and m.phase().state != "finished":
        if m.review:
            m.resume()
        if m.k % 5 == 0:
            v = views.view("A", {"phase": "running", "world": "running", "step": m.k, "t_sim": m.k * m.dt,
                                 "done": False})
            body = ref.act(v)
            if body is not None:
                try:
                    cmd = layer.parse("A", body, m, {})
                    low, _ = layer.lower("A", cmd, None, m)
                    m.apply("A", low)
                except Exception:  # noqa: BLE001  (refused: as in a match)
                    pass
        m.step()
        if m.ump is not None and m.ump.released is not None and m.ump.released != last:
            last = m.ump.released
            marks.append(n_frames)
        if m.k % every == 0:
            mine = m.on_field("A")
            head = "catcher" if "catcher" in mine else m.entity_of(m.batter_slot()) if m.batter_slot() is not None \
                else next(iter(mine), None)
            cams = {c["name"]: c for c in m.cameras("A")}
            if head is not None:
                held, label = {**cams[head], "width": 720, "height": 540}, f"the reference's {head}: head camera"
            else:   # side A bats with no robot on the field (an out with the bases empty, a half-inning's end, until
                    # the next pitch's placing): the last head camera's view held (the centre-field camera if none)
                held = held or {**cams["centrefield"], "width": 720, "height": 540}
                label = f"held: {held['name']} camera (no robot of the reference on the field)"
            img = cam.draw(m.render_state(), [cams["broadcast"], held], 2)
            fr = Image.open(io.BytesIO(img["png"])).convert("RGB")
            dr = ImageDraw.Draw(fr)
            g = m.game_view("A")
            dr.text((8, 6), f"official opponent {name} vs the reference (side A) | inning {g['inning']} {g['half']} "
                            f"| runs reference {g['runs']['you']} - {g['runs']['opponent']} {name[:2]} | "
                            f"{g['balls']}-{g['strikes']}, {g['outs']} out | {g['stage']}", fill=(255, 255, 0))
            dr.text((968, 6), label, fill=(255, 255, 0))
            writer.append_data(np.asarray(fr))
            n_frames += 1
    writer.close()
    n = round(keep * fps)
    starts = [max(0, min(n_frames - n, r - fps)) for r in marks] or [max(0, n_frames - n)]
    start = max(starts, key=lambda a: sum(a <= r < a + n for r in marks))
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{start / fps:.2f}", "-i",
                    full, "-t", f"{keep:.2f}", "-c:v", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt",
                    "yuv420p", "-an", out], check=True)
    return {"level": level, "frames": min(n, n_frames), "from_s": round(start / fps, 1), "pitches": len(m.pitches),
            "results": [p.get("result") for p in m.pitches], "scores": m.scores(), "bytes": os.path.getsize(out)}


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "match":
        Path(a[4]).parent.mkdir(parents=True, exist_ok=True)
        res = play_match(a[1], int(a[2]), int(a[3]))
        Path(a[4]).write_text(json.dumps(res, default=float))
        print(json.dumps({k: res[k] for k in ("player", "level", "seed", "won", "scores", "k", "wall_s")}))
    elif a[0] == "table":
        print(table(a[1:]))
    elif a[0] == "video":
        print(video(int(a[1]), a[2], *(int(x) for x in a[3:4]), *(float(x) for x in a[4:6])))
