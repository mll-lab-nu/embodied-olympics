#!/usr/bin/env python3
"""The native path plays exactly as the Python path (core 0.5.41): a recorded match's commands are replayed at their
steps twice, in two fresh processes, once with every native module switched off (EO_FASTENC=0 EO_NATIVE_TRAJ=0
EO_NATIVE_STEP=0: the Python path of the previous revision) and once with them on; for EVERY step each process writes
sha256 of the world's state digest and of every seat's observation as the seat receives it (core/fastenc.py's bytes:
the native encoder in one run, the Python one in the other). The two hash lists must be equal line for line.
--base CHECKOUT adds a third run with another checkout's code (e.g. the previous revision, its own Python encoder):
equal too.

    python3 tools/realtime/replay_identity.py EPISODE [--steps N] [--float-mode portable|native] [--out DIR]
                                             [--allow-python] [--base CHECKOUT]

Runs where the world runs (the sim image, the repository at the working directory). Default float mode: portable
(as official matches; the recorded match's own mode is not needed: both runs use the same one). --steps limits the
replay (the CI: a few thousand steps of each soccer_ssl golden case, sports/soccer_ssl/tests/test_native_replay.py); the
release gate replays whole matches (tools/realtime/release_gate.sh). Exit 0 = identical; 1 = a difference (the first
differing step is printed); 2 = the native run did not load every module (unless --allow-python)."""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OFF = {"EO_FASTENC": "0", "EO_NATIVE_TRAJ": "0", "EO_NATIVE_STEP": "0"}
SWITCHES = tuple(OFF) + ("EO_FASTDEC",)


def rows_of(path: str) -> list:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def child(episode: str, out: str, steps: int, repo: Path = REPO) -> int:
    """One run (the environment chose the path): one line per step, `k sha`; a JSON summary on stdout. `repo`: the
    tree to replay with (default this one; another checkout, e.g. the previous revision, for --base)."""
    sys.path[:0] = [str(repo), str(repo / "framework")]     # the core; the sports' skill contracts (skilleval)
    os.chdir(repo)
    try:
        from core import fastenc, natives
        encode, report, why, stats = fastenc.encode, natives.report, natives.why, fastenc.STATS
    except ImportError:                                      # an earlier core: its own (Python) encoder
        from core.http import encode_reply as encode
        report, why, stats = dict, dict, {}
    from core.episode import header_cfg, load_plugin
    rows = rows_of(episode)
    head = rows[0]
    cfg = dataclasses.replace(header_cfg(head), slowdown=1.0)
    m = load_plugin(str(repo / "sports" / head["sport"] / "plugin.py")).build(cfg)
    at = defaultdict(list)
    for r in rows:
        if r.get("ev") == "cmd":
            at[int(r["k"])].append(r)
    last = max(at) if at else 0
    n, t0 = 0, time.time()
    with open(out, "w") as f:
        while n < steps:
            k = m.k
            for r in at.get(k, ()):
                m.apply(r["seat"], r["cmd"])
            m.step()
            n += 1
            h = hashlib.sha256(m.state_digest().encode())
            for s in cfg.seats:
                if getattr(m, "_obs_cache", None) is not None:
                    m._obs_cache = {}
                for p in encode(m.observe(s, None)):
                    h.update(bytes(p))
            f.write(f"{m.k} {h.hexdigest()}\n")
            st = m.phase().state
            if st == "finished" or k > last + 10_000:
                break
            if st != "playing":
                try:
                    m.resume()
                except Exception:  # noqa: BLE001
                    break
    print(json.dumps({"steps": n, "state_sha": m.state_digest(), "scores": m.scores(), "natives": report(),
                      "python_path": why(), "encoder": stats, "wall_s": round(time.time() - t0, 1)}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--steps", type=int, default=10 ** 9)
    ap.add_argument("--float-mode", choices=("portable", "native"), default="portable")
    ap.add_argument("--out", default=None, help="keep the per-step hash files here")
    ap.add_argument("--allow-python", action="store_true", help="a native module that is not built is no failure")
    ap.add_argument("--base", default=None, help="also replay with this checkout (e.g. the previous revision) and "
                    "compare it too")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--repo", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        return child(a.episode, a.child, a.steps, Path(a.repo) if a.repo else REPO)
    sys.path.insert(0, str(REPO))
    from core import floatmode
    out = Path(a.out or tempfile.mkdtemp(prefix="replay_identity-"))
    out.mkdir(parents=True, exist_ok=True)
    base = {k: v for k, v in os.environ.items() if k not in SWITCHES and k not in floatmode.KEYS}
    if a.float_mode == "portable":
        base.update(floatmode.PORTABLE_ENV)
    res = {}
    arms = [("python", OFF, None), ("native", {}, None)] + ([("base", {}, a.base)] if a.base else [])
    for arm, extra, repo in arms:
        p = subprocess.run([sys.executable, __file__, a.episode, "--steps", str(a.steps), "--child",
                            str(out / f"{arm}.txt")] + (["--repo", repo] if repo else []),
                           env={**base, **extra}, capture_output=True, text=True)
        if p.returncode:
            print(f"{arm} run failed:\n{p.stderr[-3000:]}", file=sys.stderr)
            return 1
        res[arm] = json.loads(p.stdout.strip().splitlines()[-1])
    summary = {"episode": a.episode, "float_mode": a.float_mode, **{k: res[k] for k in res}}
    lines = {arm: (out / f"{arm}.txt").read_text().splitlines() for arm in res}
    first = None
    for other in [x for x in lines if x != "native"]:
        f = next((i for i, (x, y) in enumerate(zip(lines[other], lines["native"])) if x != y), None)
        if f is None and len(lines[other]) != len(lines["native"]):
            f = min(len(lines[other]), len(lines["native"]))
        if f is not None and (first is None or f < first):
            first, worst = f, other
    summary["identical_steps"] = len(lines["python"]) if first is None else first
    summary["identical"] = first is None
    print(json.dumps(summary, indent=1))
    if first is not None:
        print(f"DIFFERENT from step line {first}: {worst} {lines[worst][first:first + 1]} "
              f"native {lines['native'][first:first + 1]}", file=sys.stderr)
        return 1
    if not a.allow_python and set(res["native"]["natives"].values()) != {"native"}:
        print(f"the native run took the Python path for {res['native']['python_path']}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
