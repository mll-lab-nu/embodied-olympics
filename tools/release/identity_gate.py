#!/usr/bin/env python3
"""Release-identity gate: every Task release of this tree against the releases the paper's v1.0.1 matches ran on.

    python3 tools/release/identity_gate.py                      check tasks/ against releases/as_run_v1.0.1.json
    python3 tools/release/identity_gate.py --against COMMIT     check against a commit of this repository instead
    python3 tools/release/identity_gate.py --write-table COMMIT [--out FILE]
                                                                write the as-run table from that commit (Task
                                                                releases and Entry digests; see entry_gate.py)

Per Task directory under tasks/ the gate RECOMPUTES the release from the three committed files (taskspec.json,
instruction.md, manifest.lock.json without its provenance; framework/task/release.py) and compares the release
digest and its three preimage digests with the as-run value. A Task is

  identical             all four digests equal;
  a certified successor its release differs, and releases/successors_v1.0.1.json declares that change (task,
                        from = the as-run release, to = this tree's release) at one of two proof levels, both
                        printed on every run: "equivalent" (an equivalence certificate file in the tree: "old" =
                        from, "new" = to, "verdict": "equivalent", conformance "pass", every golden case identical)
                        or "golden-equivalent" (the entry carries the golden replay result, every episode
                        bit-exact, matching its evidence file case by case, its conformance status and a reason);
                        every field of a record is checked (proof_problem), never a summary alone;
  retired               in the as-run table, not in this tree, and declared in releases/retired_v1.0.1.json with
                        its as-run release and a reason;
  unexplained           anything else: a changed release without a certified successor, a Task gone from the tree
                        without a retirement, a new Task, a release.json that does not match its own files. Exit
                        status 1 when there is one.

Expected on the release: "identical N; certified successors S; retired R (the declared ones); unexplained 0". The table
lets anyone check a tree without the as-run commit; --against checks the table's own source (8ee246ec is in the
repository's history). Standard library only (plus this repository's framework/task).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
TABLE = REPO / "releases" / "as_run_v1.0.1.json"
SUCCESSORS = REPO / "releases" / "successors_v1.0.1.json"
RETIRED = REPO / "releases" / "retired_v1.0.1.json"
TABLE_SCHEMA, SUCC_SCHEMA, RETIRED_SCHEMA = "eo-as-run/1", "eo-release-successors/1", "eo-release-retired/1"


def tree_releases(root: Path) -> dict:
    """task directory -> {"task_key", "release", "preimage", "recorded"}, recomputed from each Task's three files;
    "recorded" is release.json's own release (None when absent)."""
    from framework.task import release  # noqa: PLC0415
    out = {}
    from framework.task.listing import task_dirs  # noqa: PLC0415  (no dot-entry, no variant: the champion Task)
    for d in task_dirs(Path(root) / "tasks", need="manifest.lock.json"):
        if not ((d / "taskspec.json").is_file() and (d / "instruction.md").is_file()):
            continue
        r = release.task_release(d)
        rec = json.loads((d / "release.json").read_text()) if (d / "release.json").is_file() else {}
        out[d.name] = {"task_key": r["task_key"], "release": r["release"], "preimage": r["preimage"],
                       "recorded": rec.get("release")}
    return out


def extract(commit: str, dest: Path, paths=("tasks", "framework", "players", "core", "bodies", "tools")) -> Path:
    """`git archive` of a commit's paths into dest (a plain directory, no checkout)."""
    arch = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", commit, *paths], capture_output=True,
                          check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=arch, check=True)
    return dest


def commit_table(commit: str) -> dict:
    """The as-run table of a commit: its Task releases (recomputed with this tree's digest code from that commit's
    files) and its Entry digests (players.toml resolved by that commit's own framework)."""
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", commit], capture_output=True, text=True,
                         check=True).stdout.strip()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import entry_gate  # noqa: PLC0415
    with tempfile.TemporaryDirectory(prefix="eo-asrun-") as d:
        root = extract(sha, Path(d))
        tasks = {t: {k: v[k] for k in ("task_key", "release", "preimage")} for t, v in tree_releases(root).items()}
        entries = entry_gate.entry_digests(root)
    return {"schema": TABLE_SCHEMA, "as_run_commit": sha, "tasks": tasks, "entries": entries}


def load_successors(path: Path = SUCCESSORS) -> list[dict]:
    if not Path(path).is_file():
        return []
    d = json.loads(Path(path).read_text())
    if d.get("schema") != SUCC_SCHEMA:
        raise SystemExit(f"{path}: not an {SUCC_SCHEMA} file")
    rows = list(d.get("successors") or [])
    seen = set()
    for r in rows:                     # each row on its own, whatever the comparison later asks of it
        if not isinstance(r, dict) or not all(isinstance(r.get(k), str) and r[k] for k in ("task", "from", "to")):
            raise SystemExit(f"{path}: a successor row needs task, from and to: {r}")
        if r["task"] in seen:
            raise SystemExit(f"{path}: {r['task']} declared twice (one successor per Task)")
        seen.add(r["task"])
    return rows


def load_retired(path: Path = RETIRED) -> dict:
    """{"tasks": {task: release}, "entries": {entry: digest}} of the declared retirements (each with a reason)."""
    if not Path(path).is_file():
        return {"tasks": {}, "entries": {}}
    d = json.loads(Path(path).read_text())
    if d.get("schema") != RETIRED_SCHEMA:
        raise SystemExit(f"{path}: not an {RETIRED_SCHEMA} file")
    out = {"tasks": {}, "entries": {}}
    for key, idk, dk in (("tasks", "task", "release"), ("entries", "entry", "digest")):
        for r in d.get(key) or []:
            if not (r.get(idk) and r.get(dk) and str(r.get("why") or "").strip()):
                raise SystemExit(f"{path}: {key} rows need {idk}, {dk} and why: {r}")
            if r[idk] in out[key]:
                raise SystemExit(f"{path}: {key}: {r[idk]} retired twice")
            out[key][r[idk]] = r[dk]
    return out


LEVELS = ("equivalent", "golden-equivalent")
CERT_SCHEMA = "eo-task-equivalence/1"


def _count(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def _hexsum(x, n: int, prefix: str = "") -> bool:
    """A hash of N hex digits after PREFIX, not all zeros (a zeroed or truncated hash proves nothing)."""
    if not (isinstance(x, str) and x.startswith(prefix)):
        return False
    h = x[len(prefix):]
    return len(h) == n and all(c in "0123456789abcdef" for c in h) and h.strip("0") != ""


def golden_names(root: Path, sport) -> list[str] | None:
    """The sport's golden cases in the tree (sports/<sport>/golden/<case>/expected.json), None without that dir."""
    d = Path(root) / "sports" / str(sport) / "golden"
    if not (isinstance(sport, str) and sport and d.is_dir()):
        return None
    return sorted(p.name for p in d.iterdir() if (p / "expected.json").is_file())


def proof_problem(task: str, old: str, new: str, cert, level: str, root: Path | None = None) -> str | None:
    """None when an equivalence record (tools/task_equivalence.py's output) proves TASK old -> new at LEVEL, else one
    line. Every field a verdict relies on is checked, none trusted from a summary: the schema; old and new; the Task
    (task_key); the record's verdict ("equivalent"; a golden-equivalent's record may say "incomplete", conformance
    not run); each golden case named once, identical true, an empty diff, a state hash; the golden summary equal to
    the cases (count and identical count); and, for "equivalent", the conformance result "pass". Hashes are checked
    for their form (old / new / images: sha256 of 64 hex digits; a case's state hash: 16 hex digits; never all zeros),
    and with ROOT the cases must be exactly the sport's golden cases in the tree (none left out)."""
    if not isinstance(cert, dict):
        return "not a JSON object"
    if cert.get("schema") != CERT_SCHEMA:
        return f"schema {cert.get('schema')!r}, not {CERT_SCHEMA}"
    if (cert.get("old"), cert.get("new")) != (old, new):
        return f"is not an equivalence of {old[:19]}... -> {new[:19]}..."
    if not (_hexsum(old, 64, "sha256:") and _hexsum(new, 64, "sha256:")):
        return "old / new are not sha256 digests"
    im = cert.get("images")
    if not (isinstance(im, dict) and _hexsum(im.get("old"), 64, "sha256:") and _hexsum(im.get("new"), 64, "sha256:")):
        return f"images: the old and new image digests are not both recorded ({im!r})"[:200]
    key = cert.get("task_key")
    if not (isinstance(key, str) and key and task.replace("_", "-") in (key, f"{key}-standard")):
        return f"task_key {key!r} is not {task}"
    if cert.get("verdict") not in (("equivalent",) if level == "equivalent" else ("equivalent", "incomplete")):
        return f"is not an equivalence of {old[:19]}... -> {new[:19]}... (verdict {cert.get('verdict')!r})"
    cases = cert.get("cases")
    if not (isinstance(cases, list) and cases):
        return "golden cases must all be identical (no cases recorded)"
    names = []
    for c in cases:
        name = c.get("case") if isinstance(c, dict) else None
        if not (isinstance(name, str) and name.strip()):
            return f"golden case without a name: {c!r}"[:200]
        if c.get("identical") is not True:
            return f"golden case {name}: identical {c.get('identical')!r}"
        if c.get("diff") != {}:
            return f"golden case {name}: a diff {c.get('diff')!r}"[:200]
        if not _hexsum(c.get("state_sha"), 16):
            return f"golden case {name}: no state hash of 16 hex digits ({c.get('state_sha')!r})"
        names.append(name)
    if len(set(names)) != len(names):
        return "golden cases: a case recorded twice"
    if root is not None:
        want = golden_names(root, cert.get("sport"))
        if want is None:
            return f"sport {cert.get('sport')!r}: no golden cases in the tree to compare with"
        if sorted(names) != want:
            return (f"golden cases {sorted(set(want) - set(names))} of {cert.get('sport')} not recorded"
                    + (f", {sorted(set(names) - set(want))} not the sport's" if set(names) - set(want) else ""))
    g = cert.get("golden")
    if not (isinstance(g, dict) and _count(g.get("cases")) and g["cases"] == len(cases)
            and g.get("identical") == g["cases"] and not isinstance(g.get("identical"), bool)):
        return f"golden cases must all be identical (summary {g}, {len(cases)} cases recorded)"
    if level == "equivalent":
        conf = cert.get("conformance") if isinstance(cert.get("conformance"), dict) else {}
        if conf.get("result") != "pass":
            return (f"conformance result {conf.get('result')!r}, an \"equivalent\" successor needs \"pass\" (else "
                    "declare it \"golden-equivalent\")")
    return None


def _record(root: Path, rel) -> tuple[object, str | None]:
    p = Path(root) / str(rel or "")
    if not rel or not p.is_file():
        return None, f"{rel!r} missing"
    try:
        return json.loads(p.read_text()), None
    except ValueError as e:
        return None, f"{rel} is not JSON ({e})"


def certified(task: str, old: str, new: str, succ: list[dict], root: Path = REPO) -> tuple[str | None, str | None]:
    """(level, None) when a successor entry declares task: old -> new with a valid proof; else (None, why), one line.
    The declared level decides the proof: "equivalent" needs a certificate file (proof_problem: conformance "pass",
    every golden case identical); "golden-equivalent" needs its evidence file (proof_problem: every golden case
    identical), the entry's own golden replay result equal to it (episodes = the evidence's cases, all bit-exact), its
    conformance status recorded as it is, and the reason."""
    rows = [s for s in succ if s.get("task") == task]
    if not rows:
        return None, "no declared successor"
    for s in rows:
        if (s.get("from"), s.get("to")) != (old, new):
            continue
        level = s.get("verdict", "equivalent")
        if level == "equivalent":
            cert, why = _record(root, s.get("certificate"))
            if why:
                return None, f"successor declared equivalent, certificate {why}"
            bad = proof_problem(task, old, new, cert, level, root)
            return (None, f"certificate {s['certificate']} {bad}" if bad.startswith("is not") else
                    f"certificate {s['certificate']}: {bad}") if bad else (level, None)
        if level == "golden-equivalent":
            g = s.get("golden") or {}
            n, ok = g.get("episodes"), g.get("bit_exact")
            if not (_count(n) and ok == n and not isinstance(ok, bool)):
                return None, f"golden-equivalent needs golden.episodes > 0 all bit-exact (got {g})"
            if not (isinstance(s.get("conformance"), str) and s["conformance"].strip()):
                return None, ('golden-equivalent needs its conformance status recorded as it is ("conformance": '
                              '"not run", or what the run gave)')
            if not str(s.get("why") or "").strip():
                return None, "golden-equivalent needs a reason (why)"
            ev, why = _record(root, s.get("evidence"))
            if why:
                return None, f"golden-equivalent needs its golden replay record (evidence {why})"
            bad = proof_problem(task, old, new, ev, level, root)
            if bad:
                return None, f"evidence {s['evidence']}: {bad}"
            conf = ev.get("conformance")
            said = s["conformance"].strip().lower()
            if conf is None and not said.startswith("not run"):
                return None, (f"conformance {s['conformance']!r} declared, but its evidence records no conformance run "
                              "(declare \"not run\")")
            if conf is not None and not (isinstance(conf, dict) and isinstance(conf.get("result"), str)
                                         and said.startswith(conf["result"].lower())):
                return None, (f"conformance {s['conformance']!r} declared, but its evidence says "
                              f"{(conf or {}).get('result') if isinstance(conf, dict) else conf!r}")
            if ev["golden"]["cases"] != n:
                return None, f"golden.episodes {n} is not the evidence's {ev['golden']['cases']} cases"
            return level, None
        return None, f"unknown verdict {level!r} (one of {', '.join(LEVELS)})"
    return None, "a successor is declared for another pair of digests"


def compare(asrun: dict, cand: dict, succ: list[dict], root: Path = REPO, retired: dict | None = None) -> dict:
    retired = retired or {}
    res = {"identical": [], "successors": [], "retired": [], "unexplained": []}
    for t in sorted(set(asrun) - set(cand)):
        if t not in retired:
            res["unexplained"].append((t, "gone from the tree, not in releases/retired_v1.0.1.json"))
        elif retired[t] != asrun[t]["release"]:
            res["unexplained"].append((t, f"retired as {retired[t]}, but its as-run release is {asrun[t]['release']}"))
        else:
            res["retired"].append(t)
    for t, c in sorted(cand.items()):
        if not c.get("recorded"):
            res["unexplained"].append((t, "release.json missing or without a release digest"))
            continue
        if c["recorded"] != c["release"]:
            res["unexplained"].append((t, f"release.json says {c['recorded']}, its files give {c['release']}"))
            continue
        a = asrun.get(t)
        if a is None:
            res["unexplained"].append((t, "not in the as-run table (a new Task)"))
        elif a["release"] == c["release"] and a["preimage"] == c["preimage"]:
            res["identical"].append(t)
        else:
            level, why = certified(t, a["release"], c["release"], succ, root)
            if why is None:
                res["successors"].append((t, level))
            else:
                res["unexplained"].append((t, f"{a['release']} -> {c['release']}: {why}"))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--against", help="a commit of this repository in place of the as-run table")
    ap.add_argument("--table", default=str(TABLE))
    ap.add_argument("--successors", default=str(SUCCESSORS))
    ap.add_argument("--retired", default=str(RETIRED))
    ap.add_argument("--write-table", metavar="COMMIT")
    ap.add_argument("--out", default=str(TABLE))
    a = ap.parse_args(argv)
    if a.write_table:
        t = commit_table(a.write_table)
        t["note"] = (f"Written by `python3 tools/release/identity_gate.py --write-table {a.write_table}`: every Task "
                     "release (recomputed from the commit's taskspec.json, instruction.md and manifest.lock.json) and "
                     "every players.toml Entry digest at the commit the paper's v1.0.1 series ran on.")
        Path(a.out).write_text(json.dumps(t, indent=1, sort_keys=True) + "\n")
        print(f"{a.out}: {len(t['tasks'])} Task releases, {len(t['entries'])} Entry digests at {t['as_run_commit']}")
        return 0
    if a.against:
        asrun, label = commit_table(a.against)["tasks"], a.against
    else:
        try:
            tab = json.loads(Path(a.table).read_text())
        except (OSError, ValueError) as e:
            print(f"identity gate: {a.table}: {e}", file=sys.stderr)
            return 2
        asrun, label = tab["tasks"], f"{Path(a.table).name} ({tab.get('as_run_commit', '?')[:9]})"
    succ = load_successors(Path(a.successors))
    res = compare(asrun, tree_releases(REPO), succ, REPO, load_retired(Path(a.retired))["tasks"])
    conf = {x.get("task"): x.get("conformance") for x in succ}
    print(f"identity gate against {label}: {len(asrun)} as-run Tasks; identical {len(res['identical'])}; certified "
          f"successors {len(res['successors'])} (equivalent "
          f"{sum(1 for _, lv in res['successors'] if lv == 'equivalent')}, golden-equivalent "
          f"{sum(1 for _, lv in res['successors'] if lv == 'golden-equivalent')}); retired {len(res['retired'])}; "
          f"unexplained {len(res['unexplained'])}")
    for t, lv in res["successors"]:
        if lv == "golden-equivalent":
            print(f"  GOLDEN-EQUIVALENT {t}: golden replays bit-exact, conformance: {conf.get(t)}")
    for t, why in res["unexplained"]:
        print(f"  UNEXPLAINED {t}: {why}")
    return 1 if res["unexplained"] else 0


if __name__ == "__main__":
    sys.exit(main())
