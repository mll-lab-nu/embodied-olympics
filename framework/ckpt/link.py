"""After the match: a Run's controller snapshots tied to the world's deployment rows (core/deploys.py: final.json
`deploys`), the entrant's own declaration (controller.toml), and one summary per Run.

A deploy row names its version by program_sha (the act headers: sha256[:16] over /app/output's program files), the
program process (pid in the seat, start time) and its step range (first_k .. last_k). Each row is linked to the
snapshot that holds its files:
    proc+sha   a snapshot taken while that process ran, with those files (output_sha == program_sha)
    sha        the first snapshot with those files
    proc       a snapshot taken while that process ran (its files hashed differently: e.g. more files than the
               client hashes)
    time       none of these: the last snapshot at or before its first act (the world's step k), else the first after
A program speaking HTTP itself sends no identity (actor program_raw, program_sha None: one row for all its acts): the
row gets every snapshot taken during its acts and the program hashes observed from outside (`observed_program_sha`),
so its versions are known after all.

What a row's program actually ran (loaded()): the world opens a row for every new program hash, and the hash is taken
from the files on disk at each act, so an edit the running process never loaded (code imported once at its start, a
draft file beside it) opens a row as well. A program version is a program process (pid + start time) with the code
it started with, or with a change it loaded. A changed program file counts as loaded by the process when
    reload      its code reloads that file at run time (a Python program: importlib.reload(mod) / reload(mod) of a
                module of its own, exec(open("x.py")...), runpy.run_path("x.py"), read from the process's script and
                the modules it imports; py_reloads())
    open        the process read that version (snap.py `reads`, or the snapshots' open files of the process)
and the rows of a process are
    start       its first row: a new process is a new program version (its program files: its first snapshot)
    reloaded    it runs code the previous row did not (a loaded change: `reread_files`)
    not_loaded  "files changed, not loaded": the hash changed, the code it runs did not (`not_loaded_files`; the
                row's program_version stays the previous one's; runs_snapshot is the snapshot whose program files it
                ran)
and the config / data files (snap.py config_files) the process used, version by version (`config_versions`): read
(evidence of that version read by the process), not_read (an edit while it ran, the seat's access times watched and
showing no read: changed, not loaded), unverified (no such evidence: a mount without access times, or the files the
process started with, which it may have read before the first look). An access-time read is any read of the file
after its change while the process ran (the agent's own `cat` included), so "read" is the generous verdict.
fielded(): the seat's last fielded version, the replay's default restart (framework/ckpt/replay.py target()): the last
deploy row's process with the program files it ran and the newest config / data / weights files not shown unread.

The model gateway (framework_v1 principle A23, task T16): did the program itself contact the seat's model gateway?
gateway_use() reads the seat's gateway log (world/think_calls_<seat>.jsonl, every request the seat's metering proxy
saw, refused ones included) and sets apart the harness's own requests: those carrying a harness session header (the
proxy records them under `session`) or a User-Agent whose product name starts with one of the seat harness's
shell_markers (players/adapters.toml, through the seat's Entry). Every other request came from another process of the
seat, the program or a script the agent ran, and is counted against the version live at that time: by snapshot (from
its time to the next snapshot's) and by deploy row (from its linked snapshot to the next deploy row's). summary.json
seats.<s>.gateway {basis, requests, model_calls, by_snapshot, by_deploy, user_agents} and each deploy row's
`gateway_requests` carry it; the replay (framework/ckpt/replay.py) marks a controller whose version did as
"depends on an online model" and cuts the gateway by default. The flag is evidence by time, not by process: the
gateway sees one client address per seat, so a request of the agent's own script while a version was live counts too
(an upper bound); a program that calls a harness CLI itself looks like the harness (a lower bound).

controller.toml (optional, written by the agent in /app/output or any watched root): {entry = "command" | [argv],
cwd = "...", deps = ["pkg==1.2", ...] | "requirements.txt", env = {...}} is read from each snapshot that holds one and
is what the replay starts (framework/ckpt/replay.py); without it the replay starts the program process of the seat's
last deploy row (its `proc`, as recorded in the snapshot that ran it).

finalize() also writes each seat's controllers/<seat>/resources.json: the cumulative wall time, model calls, input /
output tokens, GPU time allocated and GPU use measured (gpu_usage.jsonl) at every snapshot (resources.py);
summary.json seats.<seat>.resources holds the last row.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from framework.run import canon

from . import resources, snap

SCHEMA = "eo-controllers/1"
DECLARE = "controller.toml"


def rows_of(seat_dir: Path) -> list:
    f = Path(seat_dir) / "index.jsonl"
    out = []
    if f.is_file():
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def manifest(seat_dir: Path, n: int) -> dict | None:
    return canon.read_json(Path(seat_dir) / f"snap_{int(n):03d}.json")


def _proc_in(row: dict, proc: dict | None) -> bool:
    if not proc or proc.get("pid") is None:
        return False
    return any(p.get("nspid") == proc.get("pid") and (proc.get("start") is None or p.get("start") == proc["start"])
               for p in row.get("procs") or [])


def link_deploy(d: dict, rows: list) -> dict:
    """The snapshot of one deploy row (see the module text)."""
    sha, proc = d.get("program_sha"), d.get("proc")
    out = {"seat": d.get("seat"), "deploy_n": d.get("n"), "actor": d.get("actor"), "program_sha": sha,
           "first_k": d.get("first_k"), "last_k": d.get("last_k"), "acts": d.get("acts"),
           "proc": proc if isinstance(proc, dict) else None}
    if not rows:
        return {**out, "snapshot": None, "by": None}
    if sha is None and d.get("actor") == "program_raw":
        a, b = d.get("first_k"), d.get("last_k")
        during = [r for r in rows if r.get("k") is not None and a is not None and b is not None and a <= r["k"] <= b]
        before = [r for r in rows if r.get("k") is not None and a is not None and r["k"] <= a]
        pick = (before[-1:] + during) or rows[-1:]
        return {**out, "snapshot": pick[0]["n"], "by": "time", "snapshots": [r["n"] for r in pick],
                "observed_program_sha": sorted({r["output_sha"] for r in pick}),
                "observed_all_program_sha": sorted({r["program_sha"] for r in pick})}
    both = [r for r in rows if sha and r.get("output_sha") == sha and _proc_in(r, proc)]
    if both:
        return {**out, "snapshot": both[0]["n"], "by": "proc+sha"}
    same = [r for r in rows if sha and r.get("output_sha") == sha]
    if same:
        return {**out, "snapshot": same[0]["n"], "by": "sha"}
    ran = [r for r in rows if _proc_in(r, proc)]
    if ran:
        return {**out, "snapshot": ran[0]["n"], "by": "proc", "observed_program_sha": ran[0]["output_sha"]}
    k = d.get("first_k")
    timed = [r for r in rows if r.get("k") is not None and k is not None]
    before = [r for r in timed if r["k"] <= k]
    after = [r for r in timed if r["k"] > k]
    pick = (before[-1:] or after[:1] or rows[-1:])[0]
    return {**out, "snapshot": pick["n"], "by": "time", "observed_program_sha": pick["output_sha"]}


def _pkey(p: dict) -> tuple:
    """A program process of a snapshot (index row or manifest): (pid in the seat, start)."""
    return (p.get("nspid") if p.get("nspid") is not None else p.get("pid"), p.get("start"))


def _prog(man: dict) -> dict:
    return {p: v[0] for p, v in (man.get("files") or {}).items() if snap.is_program(p)}


def _cfg(man: dict) -> dict:
    files, own = man.get("files") or {}, set(man.get("written_by_program") or [])
    return {p: files[p][0] for p in man.get("config_files") or [] if p in files and p not in own}


def _src(store, files: dict, path: str, limit: int = 1 << 20) -> str | None:
    v = files.get(path)
    if store is None or not v or v[1] > limit:
        return None
    try:
        with store.open(v[3], v[0]) as f:
            return f.read(limit).decode("utf-8", "replace")
    except OSError:
        return None


def _entry_script(argv: list, cwd: str | None) -> tuple:
    """(the Python script a process runs as a seat path, or a module name for -m), from its argv."""
    a = [str(x) for x in argv or []]
    while a and a[0].rsplit("/", 1)[-1] in snap.WRAPPERS:
        a = a[1:]
        while a and (a[0].startswith("-") or "=" in a[0] or a[0].replace(".", "").isdigit()):
            a = a[1:]
    if not a or not a[0].rsplit("/", 1)[-1].startswith("python"):
        return None, None
    rest = a[1:]
    while rest:
        x = rest.pop(0)
        if x == "-m" and rest:
            return None, rest[0]
        if x in ("-c",):
            return None, None
        if x.startswith("-"):
            continue
        path = x if x.startswith("/") else "/".join([(cwd or "/app/output").rstrip("/"), x[2:] if x.startswith("./")
                                                      else x])
        return path, None
    return None, None


def py_reloads(store, man: dict, argv: list, cwd: str | None) -> tuple:
    """(code, reloads): the seat files a Python process's code is made of (its script and the local modules it
    imports, transitively) and those it loads again at run time (the module text: `reload`), read statically (never
    run). (None, set()) for a program that is not Python (its code files are not known)."""
    import ast  # noqa: PLC0415
    import posixpath  # noqa: PLC0415
    files = man.get("files") or {}
    cwd = cwd or "/app/output"
    script, mod = _entry_script(argv, cwd)
    roots = [cwd]

    def resolve(name: str, dirs: list) -> str | None:
        rel = name.replace(".", "/")
        for d in dirs:
            for cand in (f"{d.rstrip('/')}/{rel}.py", f"{d.rstrip('/')}/{rel}/__init__.py"):
                cand = posixpath.normpath(cand)
                if cand in files:
                    return cand
        return None

    todo = [posixpath.normpath(script)] if script else ([resolve(mod, roots)] if mod else [])
    seen, out = set(), set()
    while todo:
        f = todo.pop()
        if not f or f in seen:
            continue
        seen.add(f)
        text = _src(store, files, f)
        if text is None:
            continue
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        dirs = [posixpath.dirname(f)] + roots
        for node in ast.walk(tree):                 # sys.path.insert(0, "/app/output") and the like
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("insert", "append") and node.args):
                lit = node.args[-1]
                if isinstance(lit, ast.Constant) and isinstance(lit.value, str) and lit.value.startswith("/"):
                    dirs.append(lit.value)
        alias: dict = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                    todo.append(resolve(a.name, dirs))
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                todo.append(resolve(node.module, dirs))
                for a in node.names:
                    sub = resolve(f"{node.module}.{a.name}", dirs)
                    if sub:
                        alias[a.asname or a.name] = f"{node.module}.{a.name}"
                        todo.append(sub)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name == "reload" and node.args:
                arg, parts = node.args[0], []
                while isinstance(arg, ast.Attribute):
                    parts.insert(0, arg.attr)
                    arg = arg.value
                if isinstance(arg, ast.Name):
                    dotted = ".".join([alias.get(arg.id, arg.id)] + parts)
                    hit = resolve(dotted, dirs)
                    if hit:
                        out.add(hit)
            elif name in ("exec", "execfile", "run_path"):
                for lit in ast.walk(node):
                    if isinstance(lit, ast.Constant) and isinstance(lit.value, str) and lit.value.endswith(".py"):
                        v = lit.value
                        hit = posixpath.normpath(v if v.startswith("/") else f"{posixpath.dirname(f)}/{v}")
                        if hit not in files:
                            hit = posixpath.normpath(f"{cwd}/{v}")
                        if hit in files:
                            out.add(hit)
                            todo.append(hit)
    code = {f for f in seen if f in files}
    return (code or None), out


def _proc_rec(mans: dict, n: int, k: tuple) -> dict:
    return next((p for p in mans[n].get("procs") or [] if _pkey(p) == k), {})


def loaded(seat_dir: Path, rows: list, links: list, store=None) -> dict:
    """What the seat's program processes ran (the module text): {"deploys": {deploy_n: {process, loaded,
    program_version, runs_snapshot, not_loaded_files, reread_files}}, "processes": [...], "read_evidence": {open,
    atime}, "program_versions": n, "deploys_not_loaded": n}. Rows without a program process (agent, program_raw) are
    left out. store: the snapshot store (the scripts' text, for py_reloads(); None: no `reload` evidence)."""
    seat_dir = Path(seat_dir)
    mans = {r["n"]: manifest(seat_dir, r["n"]) or {} for r in rows}
    order = [r["n"] for r in rows]
    alive: dict = {}
    for r in rows:
        for p in r.get("procs") or []:
            alive.setdefault(_pkey(p), []).append(r["n"])
    reads: dict = {}                                # process -> {(path, sha): [(snapshot, how)]}
    ev = {"open": False, "atime": False}
    atime_seen = False
    for n in order:
        m = mans[n]
        files, own = m.get("files") or {}, set(m.get("written_by_program") or [])
        cfgs = set(m.get("config_files") or [])
        re_ = m.get("read_evidence") or {}
        ev["open"] = ev["open"] or bool(re_.get("open")) or any("open_files" in p for p in m.get("procs") or [])
        ev["atime"] = ev["atime"] or bool(re_.get("atime"))
        for e in m.get("reads") or []:
            k = tuple(e.get("proc") or ())
            if len(k) == 2 and e.get("path"):
                reads.setdefault(k, {}).setdefault((e["path"], e.get("sha")), []).append((n, e.get("how")))
                atime_seen = atime_seen or e.get("how") == "atime"
        for p in m.get("procs") or []:              # the files a process held open when the snapshot was taken
            for f in p.get("open_files") or []:
                if f in files and f not in own and (snap.is_program(f) or f in cfgs):
                    reads.setdefault(_pkey(p), {}).setdefault((f, files[f][0]), []).append((n, "open"))
    atime_ok = ev["atime"] and atime_seen          # access times watched and seen to change on this seat
    out = {"deploys": {}, "processes": [], "read_evidence": {"open": ev["open"], "atime": atime_ok}}
    versions: dict = {}
    mine = sorted((d for d in links if d.get("actor") == "program" and isinstance(d.get("proc"), dict)
                   and d["proc"].get("pid") is not None and d.get("snapshot") in mans),
                  key=lambda d: d.get("deploy_n") or 0)
    procs: dict = {}
    for d in mine:
        procs.setdefault((d["proc"]["pid"], d["proc"].get("start")), []).append(d)
    for k, ds in procs.items():
        seen = alive.get(k) or []
        n0 = seen[0] if seen else min(d["snapshot"] for d in ds)
        start = _prog(mans[n0])
        got = reads.get(k) or {}
        rec = _proc_rec(mans, n0, k)
        argv = rec.get("argv") or ds[0]["proc"].get("argv") or []
        code, reloads = py_reloads(store, mans[n0], argv, rec.get("cwd")) if store is not None else (None, set())
        prev = start
        for i, d in enumerate(ds):
            sn = d["snapshot"]
            cur = _prog(mans[sn])
            diff = sorted(p for p in set(start) | set(cur) if start.get(p) != cur.get(p))
            how = {p: "reload" if p in reloads else "open" for p in diff
                   if p in cur and (p in reloads or (p, cur[p]) in got)}
            ran = dict(start)
            ran.update((p, cur[p]) for p in how)
            sig = canon.digest(sorted(ran.items()))
            vid = versions.setdefault((k, sig), len(versions) + 1)
            runs = next((m for m in reversed(order) if n0 <= m <= max(sn, n0) and _prog(mans[m]) == ran), n0)
            state = "start" if i == 0 else "reloaded" if ran != prev else "not_loaded"
            new = sorted(p for p in how if prev.get(p) != ran[p])
            out["deploys"][d["deploy_n"]] = {
                "process": f"{k[0]}:{k[1]}", "loaded": state, "program_version": vid, "runs_snapshot": runs,
                "start_snapshot": n0, "not_loaded_files": [p for p in diff if p not in how][:20],
                # of those: files outside the code the process is made of (drafts, tests beside it)
                "outside_code": [p for p in diff if p not in how and code is not None and p not in code][:20],
                "reread_files": new[:20], "reread_how": sorted({how[p] for p in new}), "_ran": ran,
                "_code": code}
            prev = ran
        life = [n for n in order if n0 <= n <= (seen[-1] if seen else n0)]
        cv, prev = [], None
        for n in life:
            c = _cfg(mans[n])
            if c == prev:
                continue
            changed = sorted(p for p in set(c) | set(prev or {}) if c.get(p) != (prev or {}).get(p))
            hit = sorted({h for p in (changed if prev is not None else sorted(c)) for _n, h in
                          got.get((p, c.get(p)), [])})
            # the files the process started with may have been read before the first look: never "not_read"
            use = "read" if hit else "not_read" if atime_ok and prev is not None else "unverified"
            cv.append({"snapshot": n, "config_sha": canon.digest(sorted(c.items()))[7:23],
                       "changed": changed[:20] if prev is not None else [], "in_use": use, "evidence": hit})
            prev = c
        out["processes"].append({
            "process": f"{k[0]}:{k[1]}", "argv": (ds[0]["proc"].get("argv") or [])[:8], "start_snapshot": n0,
            "last_snapshot": seen[-1] if seen else None, "deploys": [d["deploy_n"] for d in ds],
            "code": sorted(code)[:40] if code else None, "reloads": sorted(reloads)[:20],
            "program_versions": sorted({out["deploys"][d["deploy_n"]]["program_version"] for d in ds}),
            "config_versions": cv})
    out["program_versions"] = len(versions)
    out["deploys_not_loaded"] = sum(1 for v in out["deploys"].values() if v["loaded"] == "not_loaded")
    return out


def _weights(man: dict) -> dict:
    return {p: v[0] for p, v in (man.get("files") or {}).items() if v[3] == "weights"}


def fielded(seat_dir: Path, rows: list, links: list, view: dict | None = None) -> dict | None:
    """The seat's last fielded version (the module text): the last deploy row's process with the program files it
    ran and the newest config / data / weights files not shown unread: {snapshot (whose files are restored), programs
    (None, or {path: manifest entry}: the program files the process ran, in place of that snapshot's: an edit it
    never loaded), deploy_n, loaded, runs_snapshot, program_version, files: final | deploy | fielded}; None when the
    last deploy row names no program process."""
    linked = sorted((d for d in links if d.get("snapshot") is not None), key=lambda d: d.get("deploy_n") or 0)
    if not linked or not rows:
        return None
    view = view or loaded(seat_dir, rows, links)
    d = linked[-1]
    lv = view["deploys"].get(d.get("deploy_n"))
    if lv is None:
        return None
    mans = {r["n"]: manifest(seat_dir, r["n"]) or {} for r in rows}
    order = [r["n"] for r in rows]
    proc = next((p for p in view["processes"] if p["process"] == lv["process"]), {})
    low = lv["runs_snapshot"]
    unread = [c["snapshot"] for c in proc.get("config_versions") or [] if c["in_use"] == "not_read"
              and c["snapshot"] > low]
    stop = min(unread) if unread else None          # a config version the process was shown not to read
    ok = [m for m in order if m >= low and (stop is None or m < stop)] or [low]
    base, ran = ok[-1], lv["_ran"]                  # the newest config / data / weights files it may have used
    code = lv.get("_code")                          # the process's code files (None: unknown, all program files)
    if code is not None:
        ran = {p: v for p, v in ran.items() if p in code}
    same = [m for m in ok if {p: v for p, v in _prog(mans[m]).items() if code is None or p in code} == ran
            and _cfg(mans[m]) == _cfg(mans[base]) and _weights(mans[m]) == _weights(mans[base])]
    progs = None
    if same:                                        # one snapshot holds it all
        base = same[-1]
    else:                                           # the newest files, with the program files the process ran
        progs = {}
        for path, sha in sorted(ran.items()):
            if ((mans[base].get("files") or {}).get(path) or [None])[0] == sha:
                continue
            ent = next((mans[m]["files"][path] for m in order if ((mans[m].get("files") or {}).get(path)
                                                                   or [None])[0] == sha), None)
            if ent is not None:
                progs[path] = ent
        progs = progs or None
    files = ("fielded" if progs else "final" if base == order[-1] else "deploy" if base == d["snapshot"]
             else "fielded")
    return {"snapshot": base, "programs": progs, "deploy_n": d.get("deploy_n"), "loaded": lv["loaded"],
            "runs_snapshot": lv["runs_snapshot"], "program_version": lv["program_version"], "files": files}


def with_programs(man: dict, progs: dict) -> dict:
    """A snapshot's manifest with the program files a process ran (fielded() `programs`) in place of its own."""
    out = dict(man)
    out["files"] = dict(man.get("files") or {}, **progs)
    out["programs_ran"] = sorted(progs)
    return out


def declared(seat_dir: Path, store: snap.Store, man: dict) -> dict | None:
    """The entrant's controller.toml in a snapshot ({path, entry, cwd, deps, env} or {path, error})."""
    hits = sorted((p for p in (man.get("files") or {}) if p.rsplit("/", 1)[-1] == DECLARE),
                  key=lambda p: (not p.startswith("/app/output/"), p.count("/"), p))
    if not hits:
        return None
    path = hits[0]
    sha, _size, _mode, cls = man["files"][path]
    try:
        import tomllib  # noqa: PLC0415
        with store.open(cls, sha) as f:
            d = tomllib.loads(f.read().decode())
    except Exception as e:  # noqa: BLE001
        return {"path": path, "error": f"{type(e).__name__}: {e}"[:300]}
    entry = d.get("entry")
    deps = d.get("deps")
    return {"path": path, "entry": entry if isinstance(entry, (str, list)) else None,
            "cwd": d.get("cwd") if isinstance(d.get("cwd"), str) else None,
            "deps": deps if isinstance(deps, (str, list)) else None,
            "env": {str(k): str(v) for k, v in (d.get("env") or {}).items()} if isinstance(d.get("env"), dict)
            else None}


def harness_markers(run_dir: Path, seat: str) -> list:
    """The seat harness's shell_markers (its Entry in fixture.json), else the union of every adapter's; [] when the
    roster cannot be read."""
    try:
        from framework.run import entries  # noqa: PLC0415
        fx = canon.read_json(Path(run_dir) / "fixture.json", {}) or {}
        ref = ((fx.get("seats") or {}).get(seat) or {}).get("entry")
        if ref:
            try:
                return list(entries.resolve(ref).record["harness"].get("shell_markers") or [])
            except Exception:  # noqa: BLE001  (an Entry no longer in the roster: every adapter's markers)
                pass
        out: set = set()
        for p in entries.roster():
            out |= set(entries._adapter_table(p).get("shell_markers") or [])
        return sorted(out)
    except Exception:  # noqa: BLE001
        return []


def harness_request(rec: dict, markers) -> bool:
    """A gateway request of the harness itself: a harness session header, or a User-Agent whose product name starts
    with one of the harness's shell markers (case-insensitive)."""
    if rec.get("session"):
        return True
    prod = re.split(r"[/\s(]", str(rec.get("user_agent") or "").strip().lower(), maxsplit=1)[0]
    return bool(prod) and any(prod.startswith(str(m).lower()) for m in markers or () if m)


def _window_counts(starts: list, calls: list) -> list:
    """How many of `calls` (times) fall in each window [starts[i], starts[i + 1]) (the last open-ended; calls before
    the first window go to none)."""
    out = [0] * len(starts)
    for t in calls:
        i = None
        for j, s0 in enumerate(starts):
            if s0 is not None and t >= s0:
                i = j
        if i is not None:
            out[i] += 1
    return out


def gateway_use(run_dir: Path, seat: str, rows: list, links: list, markers=None) -> dict:
    """The seat's gateway requests that were not the harness's, by snapshot and by deploy row (the module text).
    basis: gateway_log, or none (no gateway log: the seat had no model gateway, e.g. a built-in player)."""
    f = Path(run_dir) / "world" / f"think_calls_{seat}.jsonl"
    if not f.is_file():
        return {"basis": "none", "requests": None, "model_calls": None, "by_snapshot": {}, "by_deploy": {}}
    markers = harness_markers(run_dir, seat) if markers is None else list(markers)
    other, harness, uas = [], 0, {}
    for line in f.read_text(errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or not isinstance(rec.get("t0"), (int, float)):
            continue
        if harness_request(rec, markers):
            harness += 1
            continue
        other.append(rec)
        ua = str(rec.get("user_agent") or "")[:60] or "(none)"
        uas[ua] = uas.get(ua, 0) + 1
    times = [float(r["t0"]) for r in other]
    snaps = sorted((r for r in rows if isinstance(r.get("t"), (int, float))), key=lambda r: r["n"])
    by_snap = dict(zip([r["n"] for r in snaps], _window_counts([float(r["t"]) for r in snaps], times)))
    t_of = {r["n"]: float(r["t"]) for r in snaps}
    deps = sorted((d for d in links if d.get("snapshot") in t_of), key=lambda d: d.get("deploy_n") or 0)
    by_dep = dict(zip([d["deploy_n"] for d in deps], _window_counts([t_of[d["snapshot"]] for d in deps], times)))
    return {"basis": "gateway_log", "markers": markers, "harness_requests": harness, "requests": len(other),
            "model_calls": sum(1 for r in other if r.get("model_call")),
            "by_snapshot": {str(k): v for k, v in by_snap.items() if v},
            "by_deploy": {str(k): v for k, v in by_dep.items() if v},
            "user_agents": dict(sorted(uas.items(), key=lambda kv: -kv[1])[:10])}


def finalize(run_dir: Path, store_root: str | Path, seats=None) -> dict | None:
    """controllers/deploys.json and controllers/summary.json of a Run whose snapshots are in place (None: none)."""
    run_dir = Path(run_dir)
    out = run_dir / "controllers"
    if not out.is_dir():
        return None
    store = snap.Store(str(store_root))
    final = canon.read_json(run_dir / "world" / "final.json", {}) or {}
    deploys = [d for d in final.get("deploys") or [] if isinstance(d, dict)]
    seat_names = sorted(seats or [p.name for p in out.iterdir() if p.is_dir() and (p / "index.jsonl").is_file()])
    links, summary = [], {"schema": SCHEMA, "store": str(store_root), "seats": {}}
    for s in seat_names:
        rows = rows_of(out / s)
        mine = [link_deploy(d, rows) for d in deploys if d.get("seat") == s]
        view = loaded(out / s, rows, mine, store) if rows else None
        for ln in mine:                         # what the row's process actually ran (loaded())
            lv = (view or {}).get("deploys", {}).get(ln.get("deploy_n"))
            if lv:
                ln.update({k: v for k, v in lv.items() if not k.startswith("_")})
        fv = fielded(out / s, rows, mine, view) if view else None
        gw = gateway_use(run_dir, s, rows, mine)
        for ln in mine:                         # requests to the model gateway while this row's version was live
            if gw["basis"] != "none":
                ln["gateway_requests"] = gw["by_deploy"].get(str(ln.get("deploy_n")), 0)
        links += mine
        by_snap: dict = {}
        for ln in mine:
            for n in ln.get("snapshots") or ([ln["snapshot"]] if ln.get("snapshot") else []):
                by_snap.setdefault(n, []).append(ln["deploy_n"])
        last = rows[-1] if rows else None
        decl, over, weights = None, [], {}
        if last:
            man = manifest(out / s, last["n"]) or {}
            decl = declared(out / s, store, man)
            weights = man.get("weights") or {}
            over = sorted({p for r in rows for p in (manifest(out / s, r["n"]) or {}).get("weights", {})
                           .get("over_quota", [])}) if any(r.get("over_quota") for r in rows) else []
        summary["seats"][s] = {
            "snapshots": len(rows), "last": last["n"] if last else None,
            "versions": len({r["digest"] for r in rows}),
            # a controller version = program files + the config / data files it reads + its weights (snap.py)
            "controller_versions": len({r.get("controller_sha") or r["digest"] for r in rows}),
            "program_versions": len({r.get("program_sha") for r in rows}),
            "config_versions": len({r.get("config_sha") for r in rows}),
            "changes": {k: sum(1 for r in rows if (r.get("changed") or {}).get(k)) for k in
                        ("program", "config", "weights", "state")},
            "deploys": [{"deploy_n": ln["deploy_n"], "snapshot": ln.get("snapshot"), "by": ln.get("by"),
                         "actor": ln.get("actor"), "loaded": ln.get("loaded"),
                         "program_version": ln.get("program_version"),
                         "gateway_requests": ln.get("gateway_requests")} for ln in mine],
            "gateway": gw,
            # program versions that ran: a program process with the code it started with (or re-read), never a
            # row the world opened for files the process did not load
            "program_versions_loaded": (view or {}).get("program_versions"),
            "deploys_not_loaded": (view or {}).get("deploys_not_loaded"),
            "processes": ((view or {}).get("processes") or [])[:50],
            "read_evidence": (view or {}).get("read_evidence"), "fielded": fv,
            "snapshot_deploys": {str(k): v for k, v in sorted(by_snap.items())},
            "weights": weights, "over_quota": over, "declared": decl,
            "bytes_new": sum(r.get("new_bytes") or 0 for r in rows),
            "why": {w: sum(1 for r in rows if w in (r.get("why") or [])) for w in
                    ("start", "files", "config", "weights", "proc", "end")}}
    try:                                        # each snapshot's cumulative resources (resources.py)
        res = resources.write(run_dir, seat_names)
    except Exception as e:  # noqa: BLE001  (a diagnostic: never fails the collect)
        res = {}
        summary["resources_error"] = f"{type(e).__name__}: {e}"[-300:]
    for s, rec in res.items():
        last = (rec.get("snapshots") or [None])[-1]
        summary["seats"][s]["resources"] = {"file": f"{s}/{resources.FILE}", "last": last,
                                            "unknown": rec.get("unknown") or {}}
    canon.write_json(out / "deploys.json", {"schema": SCHEMA, "deploys": links,
                                            "deploys_overflow": final.get("deploys_overflow")})
    canon.write_json(out / "summary.json", summary)
    return summary
