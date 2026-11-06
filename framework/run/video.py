"""A Run's video record (platform/video.json, eo-video/1): did the match get a spectator video, and when not, the
render job that draws it later. Every Run gets one, so an acceptance check reads one file per match: "video or render
job" (`acceptance`).

What a Run records (framework/run/runner.py):
    a persistent series match   the world draws the whole match after it ends (world/replay.mp4, world/video.json;
                                Runner.series_video_on, platform/series_video.json): video "recorded"
    a fresh match               by design no video: the world records only the 25 Hz StateLog for the live channel
                                (world/spectator_states.pkl, RCB_RENDER_VIDEO=live, Runner.statelog_on), so the
                                match machine never waits for a render: video "none", reason "fresh", and the render
                                job that draws the complete video elsewhere (a cluster CPU job)
    a backend that draws every video (its `video` option): video "recorded" when world/replay.mp4 is there

The render job (`render_job`) is the exact input and command: the three world files it reads (sha256 and size), the
sport image (by digest), the Task's simulator directory (a checkout of the same release: tasks/<task>/environment/sim)
and the command `python3 -m core.spectator /srv/sport/plugin.py /data`, run in the image with the simulator directory
at /srv (read-only) and a copy of the three files at /data (writable: replay.mp4 and video.json are written there).
RO_VIDEO_COMPLETE=1: the whole match at 25 fps or no file (core/spectator.py render_video), with no budget of its own.
The job never changes the sealed Run: the inputs are copied out first.

    python3 -m framework.run.video RUN_DIR                  the record (written by the Runner; derived when missing)
    python3 -m framework.run.video RUN_DIR --command docker --out DIR [--sim DIR]
                                                            the exact shell command lines of the render job
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path

SCHEMA = "eo-video/1"
FILE = "platform/video.json"
STATES = "world/spectator_states.pkl"
INPUTS = ("world/episode.jsonl", "world/final.json", STATES)
PLUGIN = "/srv/sport/plugin.py"
# the platform's video settings (framework/run/series_feed.py VIDEO): the whole match, 25 fps, 848x480 unless the
# sport declares its size; every CPU of the job (at most 16, core/spectator.py)
RENDER_ENV = {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "HOME": "/tmp", "RO_VIDEO_FPS": "25",
              "RO_VIDEO_SIZE": "848x480", "RO_VIDEO_PROCS": "0", "RO_VIDEO_COMPLETE": "1"}
# what one job may take on a shared host (docker: --pids-limit and --memory on every run)
LIMITS = {"memory": "16g", "pids": 1024}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _json(p: Path) -> dict:
    try:
        d = json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _image(run_dir: Path, run: dict) -> dict:
    """The sport image the match ran: its pullable reference by digest (the Task lock's repo digests) and the image id
    the Run's fingerprint recorded."""
    lock = _json(run_dir / "task" / "manifest.lock.json")
    prov = (((lock.get("provenance") or {}).get("images") or {}).get("official_runtime") or {})
    art = ((lock.get("artifacts") or {}).get("official_runtime") or {})
    fp = (((run.get("execution_fingerprint") or {}).get("images") or {}).get("official_runtime"))
    ref = (prov.get("repo_digests") or [None])[0]
    return {"ref": ref, "repository": art.get("ref"), "tag": prov.get("tag"), "id": fp or art.get("digest")}


def render_job(run_dir: Path, task_dir: Path | None = None, sport: str | None = None,
               run: dict | None = None, fixture: dict | None = None) -> dict | None:
    """The render job of a Run without a video, None when the Run has no StateLog to draw (and so no video can be
    drawn without replaying the match). task_dir: the Task package the match ran (its environment/sim)."""
    run_dir = Path(run_dir)
    if not (run_dir / STATES).is_file() or (run_dir / STATES).stat().st_size == 0:
        return None
    run = run if run is not None else _json(run_dir / "run.json")
    fixture = fixture if fixture is not None else (_json(run_dir / "fixture.json") or _json(run_dir.parent /
                                                                                            "fixture.json"))
    final = _json(run_dir / "world" / "final.json")
    sport = sport or final.get("sport")
    env = dict(RENDER_ENV)
    try:
        from . import series_feed  # noqa: PLC0415
        env.update(series_feed.sport_video_size(sport))
    except Exception:  # noqa: BLE001
        pass
    inputs = []
    for rel in INPUTS:
        p = run_dir / rel
        inputs.append({"path": rel, "sha256": _sha256(p) if p.is_file() else None,
                       "bytes": p.stat().st_size if p.is_file() else None})
    sim = None
    if task_dir is not None:
        td = Path(task_dir)
        sim = {"host_path": str(td / "environment" / "sim"), "in_release_tree": f"tasks/{td.name}/environment/sim"}
    return {"kind": "statelog-render", "inputs": inputs, "image": _image(run_dir, run),
            "task": {"key": (fixture.get("task") or {}).get("key"), "release": (fixture.get("task") or {}).get(
                "release"), "sim": sim, "source_sha": final.get("source_sha"), "revision": final.get("revision")},
            "env": env, "argv": ["python3", "-m", "core.spectator", PLUGIN, "/data"], "workdir": "/srv",
            "mounts": {"/srv": "the Task's simulator directory (read-only)",
                       "/data": "a copy of the inputs (writable): replay.mp4 and video.json are written here"},
            "limits": dict(LIMITS),
            "output": {"file": "replay.mp4", "facts": "video.json (complete, frames, fps, sha256)"},
            "frames_hint": _frames_hint(final, _json(run_dir / "verdict.json"))}


def _frames_hint(final: dict, verdict: dict) -> int | None:
    """About how many frames the video has (match seconds x 25 fps), for sizing the job: steps x dt from final.json,
    else the Verdict's integrity run_sim_s (a Run judged already); None when unknown."""
    steps, dt = final.get("steps"), final.get("dt") or (final.get("sport_fields") or {}).get("dt")
    if isinstance(steps, int) and isinstance(dt, (int, float)) and dt > 0:
        return int(steps * dt * 25) + 1
    sim_s = (((verdict or {}).get("diagnostics") or {}).get("integrity") or {}).get("run_sim_s")
    return int(sim_s * 25) + 1 if isinstance(sim_s, (int, float)) and sim_s > 0 else None


def build(run_dir: Path, *, persistent: bool, series_video: bool, statelog: bool, task_dir: Path | None = None,
          sport: str | None = None, run: dict | None = None, fixture: dict | None = None) -> dict:
    """The video record of a sealed-to-be Run (not written)."""
    run_dir = Path(run_dir)
    vid = run_dir / "world" / "replay.mp4"
    out = {"schema": SCHEMA, "continuity": "persistent" if persistent else "fresh"}
    if vid.is_file():
        info = _json(run_dir / "world" / "video.json")
        out.update(video="recorded", file="world/replay.mp4", complete=bool(info.get("complete")),
                   frames=info.get("frames"), fps=info.get("fps"), size=info.get("size"), sha256=info.get("sha256"),
                   render_job=None)
        if out["complete"]:
            return out
        out["why"] = info.get("why") or "world/video.json does not say complete"
    else:
        out["video"] = "none"
        if persistent and series_video:
            out["reason"] = "series video missing"
            out["why"] = (_json(run_dir / "world" / "video.json").get("why")
                          or "the world drew no video (platform/series_video.json)")
        elif statelog:
            out["reason"] = "fresh"
            out["why"] = ("by design: a fresh match records only the 25 Hz StateLog (world/spectator_states.pkl) for "
                          "the live channel and draws no video on the match machine; the render job draws it")
        else:
            out["reason"] = "not recorded"
            out["why"] = "the Runner's statelog option was off and the backend draws no video"
    job = render_job(run_dir, task_dir, sport, run, fixture)
    out["render_job"] = job
    if job is None and out.get("video") == "none":
        out["why"] += "; no StateLog in world/ either, so no render job (a replay render would be needed)"
    return out


def record(run_dir: Path, **kw) -> dict:
    """Write platform/video.json (sealed with the Run: evidence item backend:video.json)."""
    from . import canon  # noqa: PLC0415
    out = build(run_dir, **kw)
    canon.write_json(Path(run_dir) / FILE, out)
    return out


def acceptance(run_dir: Path) -> dict:
    """Per-match media acceptance: {"ok", "has": "video" | "render_job" | None, "why"}. ok when the Run has a complete
    video, or a render job whose inputs are all in the Run with the recorded digests."""
    run_dir = Path(run_dir)
    rec = _json(run_dir / FILE)
    if not rec:
        return {"ok": False, "has": None, "why": f"no {FILE} (a Run sealed before eo-video/1)"}
    if rec.get("video") == "recorded" and rec.get("complete"):
        return {"ok": (run_dir / rec.get("file", "world/replay.mp4")).is_file(), "has": "video",
                "why": None if (run_dir / rec.get("file", "world/replay.mp4")).is_file() else "the video file is gone"}
    job = rec.get("render_job")
    if not job:
        return {"ok": False, "has": None, "why": rec.get("why") or "no video and no render job"}
    bad = []
    for it in job.get("inputs") or []:
        p = run_dir / it["path"]
        if not p.is_file():
            bad.append(f"{it['path']} missing")
        elif it.get("bytes") is not None and p.stat().st_size != it["bytes"]:
            bad.append(f"{it['path']} size {p.stat().st_size} != {it['bytes']}")
    if not (job.get("image") or {}).get("ref") and not (job.get("image") or {}).get("id"):
        bad.append("no image digest")
    return {"ok": not bad, "has": "render_job", "why": "; ".join(bad) or None}


def commands(job: dict, run_dir: Path, out_dir: Path, runtime: str = "docker", sim: str | None = None,
             sif: str | None = None, cpus: int | None = None) -> list[str]:
    """The shell command lines of a render job: copy the inputs out of the Run (the Run stays as sealed), check their
    digests, draw. runtime docker (the image by digest) or apptainer (a SIF of that image: `sif`)."""
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir).resolve()
    sim = sim or ((job.get("task") or {}).get("sim") or {}).get("host_path")
    if not sim:
        raise ValueError("the job names no simulator directory: give --sim (tasks/<task>/environment/sim of a "
                         "checkout of the Task's release)")
    q = shlex.quote
    lines = [f"mkdir -p {q(str(out_dir))}"]
    for it in job["inputs"]:
        lines.append(f"cp {q(str(run_dir / it['path']))} {q(str(out_dir))}/")
    check = "\n".join(f"{it['sha256'].split(':', 1)[1]}  {Path(it['path']).name}" for it in job["inputs"]
                      if it.get("sha256"))
    lines.append(f"(cd {q(str(out_dir))} && sha256sum -c - <<'EOF'\n{check}\nEOF\n)")
    env = dict(job.get("env") or {})
    if cpus:                                  # a CPU quota: one render process per CPU of it
        env["RO_VIDEO_PROCS"] = str(cpus)
    argv = " ".join(q(a) for a in job["argv"])
    lim = job.get("limits") or LIMITS
    if runtime == "docker":
        img = (job.get("image") or {}).get("ref") or (job.get("image") or {}).get("id")
        envs = " ".join(f"-e {q(f'{k}={v}')}" for k, v in env.items())
        lines.append(f"docker run --rm --network none --pids-limit {lim['pids']} --memory {lim['memory']}"
                     + (f" --cpus {cpus}" if cpus else "")
                     + f" --user \"$(id -u):$(id -g)\" {envs} -v {q(sim)}:/srv:ro -v {q(str(out_dir))}:/data"
                     f" -w {job.get('workdir', '/srv')} {q(img)} {argv}")
    elif runtime == "apptainer":
        if not sif:
            raise ValueError("apptainer: give --sif (the image above as a SIF, found by its digest)")
        envs = " ".join(f"--env {q(f'{k}={v}')}" for k, v in env.items())
        lines.append(f"apptainer exec --containall --no-home --cleanenv {envs} --bind {q(sim)}:/srv:ro"
                     f" --bind {q(str(out_dir))}:/data --pwd {job.get('workdir', '/srv')} {q(sif)} {argv}")
    else:
        raise ValueError(f"runtime {runtime!r}: docker or apptainer")
    verify = "import json,sys; d=json.load(open(sys.argv[1])); print(d); sys.exit(0 if d.get('complete') else 1)"
    lines.append(f"python3 -c {q(verify)} {q(str(out_dir / 'video.json'))}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m framework.run.video", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a Run directory (holding run.json)")
    ap.add_argument("--command", choices=("docker", "apptainer"), default=None,
                    help="print the render job's shell command lines for this runtime")
    ap.add_argument("--out", default=None, help="the job's working directory (the copied inputs and the video)")
    ap.add_argument("--sim", default=None, help="the Task's simulator directory (default: the one the Run recorded)")
    ap.add_argument("--sif", default=None, help="apptainer: the SIF of the sport image")
    ap.add_argument("--cpus", type=int, default=None, help="docker: --cpus of the job")
    ap.add_argument("--task-dir", default=None, help="a Run without platform/video.json: the Task package the "
                    "match ran (derives the record; nothing is written into the Run)")
    a = ap.parse_args(argv)
    run_dir = Path(a.run)
    rec = _json(run_dir / FILE)
    if not rec:
        fx = _json(run_dir / "fixture.json") or _json(run_dir.parent / "fixture.json")
        ser = _json(run_dir / "platform" / "series_video.json")
        rec = build(run_dir, persistent=fx.get("continuity") == "persistent", series_video=bool(ser.get("required")),
                    statelog=(run_dir / STATES).is_file(), task_dir=Path(a.task_dir) if a.task_dir else None)
        rec["derived"] = "derived now from the sealed Run (it has no platform/video.json)"
    if not a.command:
        print(json.dumps(rec, indent=1))
        return 0
    job = rec.get("render_job")
    if not job:
        print(f"no render job: {rec.get('video')} ({rec.get('why')})", file=sys.stderr)
        return 1
    if not a.out:
        ap.error("--command needs --out")
    print("\n".join(commands(job, run_dir, Path(a.out), a.command, a.sim, a.sif, a.cpus)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
