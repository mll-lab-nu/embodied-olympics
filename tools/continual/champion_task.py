#!/usr/bin/env python3
"""The champion-opponent Task of the v1.0.1 Continual Learning series: soccer_ssl-match-engineer-persistent-standard
__opponent-sumatra, written by the generator itself (tools/generate.py write_task), so every digest of its lock and
release is the generator's own. The series against the champion software (TIGERs Mannheim's Sumatra, the soccer_ssl
practice player, run unmodified as a black box in the platform seat) ran on this Task.

The Task is the persistent Engineer match task (soccer_ssl-match-engineer-persistent-standard) with:
  1. the world's image = the eai-olympiad-ssl-sumatra-native image (the official image plus TIGERs Sumatra): the
     lock's official_runtime pins it, so the backend's lock check and the Judge's images_match_lock hold without a
     waiver (a persistent line needs valid verdicts to carry its workspace);
  2. ten public dev seeds (1-10), so the matches of a series never repeat a seed (the generator lists 3);
  3. the seat-visible texts that would name the opponent wrongly for this series (EDITS below; each must match
     exactly once, else nothing is written). The level itself is the run's level 4 (RCB_LEVEL; the series file's
     "level": 4), as the Checkpoint Evaluation plays Sumatra; the format's official levels stay L1-L3.
Nothing in sports/, core/ or framework/ is edited: the edits apply to the written package only. Variants are never
committed (tools/generate.py): write it before a series with this script; it checks the release digest against the
one the v1.0.1 series ran on (AS_RUN_RELEASE) and exits 1 when they differ.

Why it wraps generator functions: tools/generate.py has no variant input for a world image, a dev seed list or the
opponent's wording, and the Task's lock and release digest must be the generator's own (editing the written files
afterwards would break the lock). So for the one call of write_task, hooked() swaps six of the generator's steps
for wrappers that change exactly these three things, and puts the originals back afterwards. Each text edit must
match exactly once, so a generator whose wording moved fails loudly instead of writing another Task. A later
generator revision should take these as variant inputs and retire this script.

    python3 tools/continual/champion_task.py            write tasks/<VID>/ and verify it (exit 1 if its release is
                                                        not the as-run one)
    python3 tools/continual/champion_task.py --allow-other-release
                                                        the same, exit 0 on another release (a practice Task on a
                                                        changed tree; its matches are not the series' Task)
    python3 tools/continual/champion_task.py --diff F   also write the instruction diff (base vs variant) to F
Python >= 3.11 with numpy (as tools/generate.py).
"""
from __future__ import annotations

import argparse
import contextlib
import difflib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
import generate as G  # noqa: E402

SPORT = "soccer_ssl"
BASE = "soccer_ssl-match-engineer-persistent-standard"
VID = BASE + "__opponent-sumatra"
SUMATRA_TAG = "ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra-native:0.1.0"
SUMATRA_DIGEST = "sha256:1d24ce21763c80ed105b41553caef7c038bd38cf83fdcddf06eff7df0513c690"
DEV_SEEDS = list(range(1, 11))
# the release of this Task in the v1.0.1 Continual Learning series (both runs: before and with the series feed)
AS_RUN_RELEASE = "sha256:3d4e7aac87a15b39484b6d795a49872453df4f5d723c6c5ce3ab68c462791a1d"

# (where, old, new): `where` = instruction | rules | readme | file:<path under environment/sim>
OPP = ("TIGERs Mannheim's Sumatra, the AI of the RoboCup SSL Division A champions, run unmodified by the platform as "
       "a black box")
EDITS = [
    ("instruction",
     "Your opponent is a scripted team built into the world (one of the levels L1-L3, set for each match; "
     "`game spec` names it).",
     "Your opponent in every match of this series is TIGERs Mannheim's Sumatra, run by the platform (level 4 in "
     "`game spec`), the same program as your practice player (chapter 5)."),
    ("instruction",
     "a program of the platform's, not the official opponent; in the practice service",
     "the same program as your official opponent in this series; in the practice service"),
    ("readme",
     "(the practice player: a program of the platform's, not the official opponent)",
     "(the practice player: a program of the platform's, the same program as your official opponent in this series)"),
    ("file:core/practice.py",
     "\"programs of the platform's (not the official opponent) in their own container\"",
     "\"programs of the platform's in their own container (in this series the practice player is the same program \"\n"
     "           \"as your official opponent)\""),
    ("file:core/practice.py",
     "\"; the official opponents are \"\n        \"not available in practice)",
     "\"; the official opponents' code and settings are \"\n        \"not available in practice)"),
    ("rules",
     "against the scripted yellow team of level RCB_LEVEL 1-3 (all three official; L1 the weakest, L3 the strongest), "
     "a peer team: it sees SSL-Vision's packets with the same realism as you (its own noise stream; its own robots "
     "too, S14) and its robots' radio feedback, adds its level's reaction delay (L1 0.4 s, L2 0.2 s, L3 none) and "
     "commands its robots with the same skills, checks and limits (the levels differ in delay, speed cap and "
     "decisions);",
     "against the yellow team of level 4 in every match of this series: " + OPP + ", a peer team: it sees "
     "SSL-Vision's packets with the same realism as you (its own noise stream; its own robots too, S14), the game "
     "controller's message and its robots' radio feedback, and commands its robots with RobotControl through the "
     "same checks and limits as yours;"),
    ("file:sport/plugin.py",
     "else \"scripted team\" if m.single else \"another player\"),",
     "else (\"TIGERs Mannheim's Sumatra (unmodified, a black box; the same program as your practice player)\"\n"
     "                             if m.sumatra else \"scripted team\") if m.single else \"another player\"),"),
]


class EditError(RuntimeError):
    pass


def apply(where: str, text: str) -> str:
    for w, old, new in EDITS:
        if w != where:
            continue
        n = text.count(old)
        if n != 1:
            raise EditError(f"{where}: {old[:70]!r}... occurs {n} times (want 1)")
        text = text.replace(old, new, 1)
    return text


_HOOKED = False


@contextlib.contextmanager
def hooked():
    """The generator's own steps, wrapped for this one Task while the block runs (see the module text); the originals
    are put back afterwards. Never nested."""
    global _HOOKED
    if _HOOKED:
        raise RuntimeError("champion_task.hooked() is already active")
    official_tag = G.sportlib.decl(SPORT)["sport"]["image"]
    saved = [(G.task_images, "resolve"), (G, "task_v1"), (G.task_instruction, "render"), (G.task_rules, "rules_md"),
             (G, "practice_readme"), (G.sportlib, "assemble_sim")]
    orig = [getattr(obj, name) for obj, name in saved]
    _resolve, _v1, _render, _rules, _readme, _assemble = orig

    def resolve(tag, *k, **kw):
        if str(tag) == official_tag:                 # the world's image (and the practice service's, the same tag)
            pin = _resolve(SUMATRA_TAG, *k, **kw)
            if pin["digest"] != SUMATRA_DIGEST:
                raise EditError(f"{SUMATRA_TAG} is pinned to {pin['digest']}, want {SUMATRA_DIGEST}")
            return pin
        return _resolve(tag, *k, **kw)

    def task_v1(d, t, tid):
        v1 = _v1(d, t, tid)
        v1["ts"]["seeds"] = dict(v1["ts"]["seeds"], dev=list(DEV_SEEDS))
        return v1

    def practice_readme(d, t, tree):
        _readme(d, t, tree)
        p = Path(tree) / "README.md"
        p.write_text(apply("readme", p.read_text()))

    def assemble_sim(sport, dest, *k, **kw):
        out = _assemble(sport, dest, *k, **kw)
        for rel in sorted({w[5:] for w, _, _ in EDITS if w.startswith("file:")}):
            p = Path(dest) / rel
            p.write_text(apply(f"file:{rel}", p.read_text()))
        return out

    wrapped = [resolve, task_v1, lambda *k, **kw: apply("instruction", _render(*k, **kw)),
               lambda *k, **kw: apply("rules", _rules(*k, **kw)), practice_readme, assemble_sim]
    _HOOKED = True
    try:
        for (obj, name), fn in zip(saved, wrapped):
            setattr(obj, name, fn)
        yield
    finally:
        for (obj, name), fn in zip(saved, orig):
            setattr(obj, name, fn)
        _HOOKED = False


def write() -> tuple[Path, str]:
    t = dict(G.tasks_of(SPORT))[BASE]
    vt = {**t, "_variant": {}, "_variant_of": BASE, "_variant_id": VID}
    with hooked():
        out = G.write_task(SPORT, VID, vt, G.out_root(SPORT))
    import subprocess  # noqa: PLC0415  (a directory default ACL without `other` makes the seat's site-packages
    subprocess.run(["chmod", "-R", "go+rX", str(out)], check=True)   # unreadable for the seat's non-root user)
    from framework.task import verify  # noqa: PLC0415
    rep = verify.verify_package(out)
    if not rep["ok"]:
        raise SystemExit(f"{VID}: package does not verify: {rep['problems'][:5]}")
    lock = json.loads((out / "manifest.lock.json").read_text())
    ts = json.loads((out / "taskspec.json").read_text())
    if lock["artifacts"]["official_runtime"]["digest"] != SUMATRA_DIGEST:
        raise SystemExit("official_runtime is not the Sumatra image")
    print(json.dumps({"task": VID, "dir": str(out), "release": rep["release"], "task_key": ts.get("task_key"),
                      "official_runtime": lock["artifacts"]["official_runtime"], "dev_seeds": ts["seeds"]["dev"],
                      "edits": len(EDITS), "as_run": rep["release"] == AS_RUN_RELEASE}, indent=1))
    return out, rep["release"]


def verdict(release: str, allow_other: bool) -> int:
    """0 when the written Task is the one the v1.0.1 series ran on; else 1 (0 with allow_other, with a warning)."""
    if release == AS_RUN_RELEASE:
        return 0
    print(f"{VID}: release {release} differs from the v1.0.1 series' {AS_RUN_RELEASE}: a match on it is not the "
          "series' Task (the tree changed since)" + ("; written anyway (--allow-other-release)" if allow_other else
                                                     "; pass --allow-other-release to use it for practice"),
          file=sys.stderr)
    return 0 if allow_other else 1


def diff_md(out: Path, path: Path) -> None:
    base = (G.out_root(SPORT) / BASE / "instruction.md").read_text().splitlines()
    var = (out / "instruction.md").read_text().splitlines()
    d = list(difflib.unified_diff(base, var, f"{BASE}/instruction.md", f"{VID}/instruction.md", n=0, lineterm=""))
    path.write_text("```diff\n" + "\n".join(d) + "\n```\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diff", default=None)
    ap.add_argument("--allow-other-release", action="store_true")
    a = ap.parse_args()
    out, release = write()
    if a.diff:
        diff_md(out, Path(a.diff))
    return verdict(release, a.allow_other_release)


if __name__ == "__main__":
    sys.exit(main())
