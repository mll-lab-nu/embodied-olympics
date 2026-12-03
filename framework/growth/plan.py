"""The growth re-test's plan (framework/growth): Persistent lines + a sport's retest.toml -> jobs.

A LINES file (eo growth lines writes it from the collected runs of a series):
    {"sport": S, "tree": TREE, "lines": [{"id", "label", "seat", "matches": [RUN_DIR, ...]}]}
one line per model and sport: its matches in order (a duel series: one line per seat; a solo series: one per cell).
TREE is the code tree the line ran on: the re-test task, the platform levels and the runner come from it (the
diagnostic set is pinned for the whole series, never per checkpoint).

Checkpoints (retest.toml [retest] checkpoints; plan B): kickoff:1 = match 1's program at kick-off (the seat's first
deploy of the match: the line's start), final:K = what the seat ran at full time of match K (framework/ckpt/replay.py's
default), final:last, final:* (every match: solo rounds). A checkpoint past the line's length is left out; two that
name the same snapshot are planned once.

Jobs (JSONL, one per re-test match), each with the fields runjob.py reads:
    duel   checkpoint x opponent (available tiers) x seed            kind replay, level = the opponent's level
    solo   checkpoint x unit x seed                                  kind replay, env = the unit's env
           + the reference program on every unit x seed (once)       kind reference
    drill  checkpoint x drill x case x drill seed                    kind drill, env = the drill's env + case
    team   match x checkpoint x seed (retest.toml [retest.team], config.team_view(): the duel's seeds)   kind team

A TEAM format (several entrant seats per side, one program each) has one line per SIDE: {"id", "label",
"side", "seats": [the side's seats], "matches"}. Its re-test (the duel re-test as template) plays, after each
checkpoint's match, each side's seats' frozen programs as one team against the other side's frozen programs from
the same match, on the team re-test task (the same seat ids). One job per (match, checkpoint, seed) covers both
sides: `sides` {side: {line, label, cp, match, seats: {seat: {run, seat, which}}}}; a side that is no line (a
built-in) keeps its match entry ({seat: {entry}}). collect.py turns each job into one row per side line.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import config as C


def kickoff_deploy(run_dir: Path, seat: str) -> int | None:
    """The seat's first deploy of the match (analysis.json programs.deploys, phase match; else controllers/
    deploys.json's first program deploy at or after the match start), None when the Run has no deploy rows."""
    run_dir = Path(run_dir)
    try:
        an = json.loads((run_dir / "analysis.json").read_text())
        deps = ((an.get("seats") or {}).get(seat) or {}).get("programs", {}).get("deploys") or []
        for d in deps:
            if d.get("phase") == "match":
                return int(d["n"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        ds = json.loads((run_dir / "controllers" / "deploys.json").read_text()).get("deploys") or []
        ns = sorted(int(d["deploy_n"]) for d in ds if d.get("seat") == seat and d.get("deploy_n") is not None)
        return ns[0] if ns else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def match_of(m, seat: str | None = None) -> tuple[str, str | None]:
    """A line's match entry: a Run directory (the line's own seat) or {run, seat} (a competition line: the entrant
    sits in a different seat from match to match, competition_lines())."""
    if isinstance(m, dict):
        return str(m["run"]), m.get("seat") or seat
    return str(m), seat


def checkpoints(spec: list, matches: list, seat: str | None) -> list[dict]:
    """[{cp, match (1-based), run, seat, which}] for one line (seat: the entrant's seat in that match)."""
    out, seen = [], set()
    n = len(matches)
    for c in spec:
        kind, _, k = str(c).partition(":")
        ks = list(range(1, n + 1)) if k == "*" else [n if k == "last" else int(k)]
        for m in ks:
            if not 1 <= m <= n:
                continue
            run, st = match_of(matches[m - 1], seat)
            if kind == "kickoff":
                dep = kickoff_deploy(Path(run), st)
                which = f"deploy:{dep}" if dep else "final"
            else:
                which = "final"
            key = (run, st, which)
            if key in seen:
                continue
            seen.add(key)
            out.append({"cp": f"{kind}:{m}", "match": m, "run": run, "seat": st, "which": which})
    return out


def sides_of_run(run_dir: Path) -> dict:
    """{side: [seats]} of the Run's Task (the Run's own copy task/taskspec.json, slots.sides); without it every seat of
    the fixture is a side of its own."""
    run_dir = Path(run_dir)
    try:
        ts = json.loads((run_dir / "task" / "taskspec.json").read_text())
        sides = {sd["id"]: [x["id"] for x in sd.get("seats") or []] for sd in (ts.get("slots") or {}).get("sides") or []
                 if sd.get("seats")}
        if sides:
            return sides
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        seats = (json.loads((run_dir / "fixture.json").read_text()).get("seats") or {})
    except (OSError, ValueError):
        seats = {}
    return {s: [s] for s in sorted(seats)}


def team_checkpoints(spec: list, matches: list, seats: list, side: str | None = None) -> list[dict]:
    """checkpoints() for a side line: [{cp, match, run, side, seats, which: {seat: final | deploy:N}}] (kickoff: each
    seat's own first deploy of the match). A match entry is a Run directory (the line's own side and seats) or
    {run, side, seats} (a competition line: the entrant's side changes from match to match)."""
    out, seen = [], set()
    n = len(matches)
    for c in spec:
        kind, _, k = str(c).partition(":")
        ks = list(range(1, n + 1)) if k == "*" else [n if k == "last" else int(k)]
        for m in ks:
            if not 1 <= m <= n:
                continue
            mm = matches[m - 1]
            run = str(mm["run"]) if isinstance(mm, dict) else str(mm)
            seats_m = list(mm.get("seats") or seats) if isinstance(mm, dict) else list(seats)
            side_m = (mm.get("side") if isinstance(mm, dict) else None) or side
            which = {}
            for s in seats_m:
                dep = kickoff_deploy(Path(run), s) if kind == "kickoff" else None
                which[s] = f"deploy:{dep}" if dep else "final"
            key = (run, json.dumps(which, sort_keys=True))
            if key in seen:
                continue
            seen.add(key)
            out.append({"cp": f"{kind}:{m}", "match": m, "run": run, "side": side_m, "seats": seats_m,
                        "which": which})
    return out


def _entrant_seats(run_dir: Path) -> dict:
    """{seat: entry} of the Run's fixture."""
    try:
        f = json.loads((Path(run_dir) / "fixture.json").read_text())
    except (OSError, ValueError):
        return {}
    return {s: str((e or {}).get("entry") or "") for s, e in (f.get("seats") or {}).items()}


def plan_team(lines: dict, cfg: dict, *, seeds=None, seat=None) -> list[dict]:
    """The team re-test's jobs (the module text) of the side lines of `lines` under the sport's team view."""
    tc = C.team_view(cfg)
    if tc is None:
        raise ValueError(f"{cfg.get('sport')}: no [retest.team] in {cfg.get('_path')} (the team format's re-test)")
    r = tc["retest"]
    seat = dict(r.get("seat") or {}, **(seat or {}))
    base = {"sport": cfg["sport"], "task": r["task"], "plays_as": None, "tree": lines["tree"], "format": "team",
            "seat_cpus": seat.get("cpus", 8), "seat_mem_gb": seat.get("memory_gb"),
            "seat_gpus": int(seat.get("gpus") or 0),
            "world_cpus": r.get("world_cpus"), "platform_cpus": None, "state": "fresh",
            "render_miss_ok": r.get("render_miss_ok", 0.05)}
    sd = list(seeds or r["seeds"])
    matches: dict = {}                              # (run, cp kind) -> {side: side spec}
    for ln in lines["lines"]:
        if not ln.get("seats"):
            continue
        for cp in team_checkpoints(r["checkpoints"], ln["matches"], ln["seats"], ln.get("side")):
            key = (cp["run"], cp["cp"].partition(":")[0])
            side = cp.get("side") or cp["seats"][0]
            matches.setdefault(key, {})[side] = {
                "line": ln["id"], "label": ln.get("label", ln["id"]), "cp": cp["cp"], "match": cp["match"],
                "seats": {s: {"run": cp["run"], "seat": s, "which": cp["which"][s]} for s in cp["seats"]}}
    jobs = []
    for (run, ck), sides in matches.items():
        ents = _entrant_seats(Path(run))
        for side, seats in sides_of_run(Path(run)).items():
            if side not in sides:                   # not a line here: a built-in side's match entry plays again;
                model = [s for s in seats if (ents.get(s) or "oracle").split("@")[0] not in BUILTIN]
                if model:                           # a model side with no checkpoint at this match (a competition
                    which = {}                      # line at another point): its own frozen programs of this match
                    for s in model:
                        dep = kickoff_deploy(Path(run), s) if ck == "kickoff" else None
                        which[s] = f"deploy:{dep}" if dep else "final"
                    sides[side] = {"line": None, "label": side, "cp": None, "match": None,
                                   "seats": {s: ({"run": run, "seat": s, "which": which[s]} if s in which else
                                                 {"entry": ents.get(s) or "oracle"}) for s in seats}}
                else:
                    sides[side] = {"line": None, "label": side, "cp": None, "match": None,
                                   "seats": {s: {"entry": ents.get(s) or "oracle"} for s in seats}}
        first = next(iter(sorted(sides.items(), key=lambda kv: kv[0])))[1]
        for s in sd:
            jobs.append(dict(base, id=_id(cfg["sport"], "team", Path(run).parent.name, Path(run).name, ck, s),
                             kind="team", run=run, line=first["line"], label=first["label"], cp=first["cp"],
                             match=first["match"], which=ck, seat=None, sides=sides, opponent=None, tier=C.PEER,
                             level=None, env={}, seed=s, unit=None))
    return jobs


def _id(*parts) -> str:
    return re.sub(r"[^A-Za-z0-9_.:=-]+", "_", ".".join(str(p) for p in parts))


def plan(lines: dict, cfg: dict, *, tiers=None, seeds=None, drills=True, drill_cases=None, units=None,
         reference=True, seat=None) -> list[dict]:
    """The jobs of every line of `lines` under `cfg` (retest.toml). tiers / seeds / units / drill_cases narrow the
    plan (the smoke test: one tier, 2 seeds, each drill once)."""
    r = cfg["retest"]
    if any(ln.get("seats") for ln in lines["lines"]):      # side lines of a team format: the team re-test
        return plan_team(lines, cfg, seeds=seeds, seat=seat)
    seat = dict(r.get("seat") or {}, **(seat or {}))
    base = {"sport": cfg["sport"], "task": r["task"], "plays_as": r.get("plays_as", "A"), "tree": lines["tree"],
            "seat_cpus": seat.get("cpus", 8), "seat_mem_gb": seat.get("memory_gb"),
            "seat_gpus": int(seat.get("gpus") or 0),
            "world_cpus": r.get("world_cpus"), "platform_cpus": r.get("platform_cpus"), "state": "fresh",
            "render_miss_ok": r.get("render_miss_ok", 0.05)}
    sd = list(seeds or r["seeds"])
    jobs = []
    for ln in lines["lines"]:
        cps = checkpoints(r["checkpoints"], ln["matches"], ln.get("seat"))
        for cp in cps:
            common = dict(base, line=ln["id"], label=ln.get("label", ln["id"]), seat=cp["seat"], run=cp["run"],
                          which=cp["which"], cp=cp["cp"], match=cp["match"])
            if cfg["kind"] == "duel":
                for o in C.opponents(cfg):
                    if tiers and o["tier"] not in tiers:
                        continue
                    for s in sd:
                        jobs.append(dict(common, id=_id(cfg["sport"], ln["id"], cp["cp"], o["id"], s), kind="replay",
                                         opponent=o["id"], tier=o["tier"], level=o.get("level"),
                                         env=dict(o.get("env") or {}), seed=s, unit=None,
                                         platform_cpus=o.get("platform_cpus", base["platform_cpus"])))
            else:
                for u in r.get("units") or [{"id": "-"}]:
                    if units and u["id"] not in units:
                        continue
                    for s in sd:
                        jobs.append(dict(common, id=_id(cfg["sport"], ln["id"], cp["cp"], u["id"], s), kind="replay",
                                         opponent=None, tier=None, level=u.get("level", r.get("level")),
                                         env=dict(u.get("env") or {}), seed=s, unit=u["id"]))
            if drills:
                for d in cfg.get("drill") or []:
                    if not d.get("available", True):
                        continue
                    cases = list(d.get("cases") or [None])
                    if drill_cases is not None:
                        cases = cases[:drill_cases]
                    dseeds = list(d.get("seeds") or sd)
                    if drill_cases is not None:
                        dseeds = dseeds[:1]
                    for case in cases:
                        for s in dseeds:
                            env = dict(d.get("env") or {})
                            if case is not None:
                                env[d.get("case_env", "RCB_DRILL_CASE")] = str(case)
                            jobs.append(dict(common, id=_id(cfg["sport"], ln["id"], cp["cp"], "drill", d["id"], case,
                                                            s), kind="drill", drill=d["id"], case=case,
                                             task=d.get("task") or r["task"], level=d.get("level", r.get("level")),
                                             env=env, seed=s, opponent=None, tier=None, unit=None))
    if cfg["kind"] == "solo" and reference and r.get("reference"):
        for u in r.get("units") or [{"id": "-"}]:
            if units and u["id"] not in units:
                continue
            for s in sd:
                jobs.append(dict(base, id=_id(cfg["sport"], "reference", u["id"], s), kind="reference",
                                 reference=r["reference"], line="reference", label="reference", seat=None, run=None,
                                 which=None, cp=None, match=None, opponent=None, tier=None,
                                 level=u.get("level", r.get("level")), env=dict(u.get("env") or {}), seed=s,
                                 unit=u["id"]))
    return jobs


def discover(cells: list, sport: str, tree: str, labels: dict | None = None) -> dict:
    """A LINES dict from collected series cells (<runs>/<cell>/<fixture ...M<k>>/run-N): the fixtures of a cell in
    match order (the M<k> suffix, else the creation time), the last run-N with a final.json of each; one line per
    entrant seat (a seat whose entry is a model player, not a built-in); a team format (a side of several entrant
    seats, the Run's Task says so) one line per side (side_lines())."""
    lines = []
    labels = labels or {}
    for cell in cells:
        cell = Path(cell)
        fx = []
        for d in cell.iterdir():
            if not d.is_dir() or d.name.startswith(("_", "ADHOC")):
                continue
            runs = sorted((x for x in d.glob("run-*") if (x / "world" / "final.json").is_file()),
                          key=lambda x: int(x.name.split("-")[1]))
            if not runs:
                continue
            m = re.search(r"M(\d+)$", d.name)
            fx.append((int(m.group(1)) if m else 0, d.name, runs[-1]))
        fx.sort()
        if not fx:
            continue
        f0 = json.loads((fx[0][2] / "fixture.json").read_text())
        team = side_lines(cell.name, fx[0][2], [str(x[2]) for x in fx], labels)
        if team is not None:
            lines += team
            continue
        for s, e in sorted((f0.get("seats") or {}).items()):
            ent = str((e or {}).get("entry") or "")
            if ent.split("@")[0] in ("oracle", "nop", "reference"):
                continue
            name = ent.split("@")[0]
            lines.append({"id": f"{cell.name}-{s}", "label": labels.get(name, labels.get(f"{cell.name}-{s}", name)),
                          "entrant": name, "seat": s, "cell": cell.name, "matches": [str(x[2]) for x in fx]})
    return {"schema": "eo-growth-lines/1", "sport": sport, "tree": str(Path(tree).resolve()), "lines": lines}


def side_lines(name: str, run0: Path, matches: list, labels: dict | None = None) -> list | None:
    """The side lines of a team format (None: no side has more than one entrant seat): one per side whose seats are
    model players, id <name>-<side>, the side's seats in order."""
    labels = labels or {}
    ents = _entrant_seats(Path(run0))
    out = []
    multi = False
    for side, seats in sorted(sides_of_run(Path(run0)).items()):
        mine = [s for s in seats if s in ents and ents[s].split("@")[0] not in ("oracle", "nop", "reference")]
        multi |= len(mine) > 1
        if not mine:
            continue
        name_ = ents[mine[0]].split("@")[0]
        out.append({"id": f"{name}-{side}", "label": labels.get(name_, labels.get(f"{name}-{side}", name_)),
                    "entrant": name_, "side": side, "seats": mine, "seat": mine[0], "cell": name,
                    "matches": list(matches)})
    return out if multi else None


def runs_lines(runs: list, sport: str, tree: str, labels: dict | None = None) -> dict:
    """A LINES dict of single team matches (Fresh: every match its own Run, re-tested after it): each Run's side
    lines, line ids <fixture>-<side>."""
    lines = []
    for rd in runs:
        rd = Path(rd)
        got = side_lines(rd.parent.name, rd, [str(rd)], labels)
        if got is None:
            raise ValueError(f"{rd}: no side with several entrant seats (not a team format)")
        lines += got
    return {"schema": "eo-growth-lines/1", "sport": sport, "tree": str(Path(tree).resolve()), "lines": lines}


BUILTIN = ("oracle", "nop", "reference")


def series_lines(state_dir, sport: str, tree: str, labels: dict | None = None) -> dict:
    """A LINES dict from a series state directory of `eo series` (tools/continual/series.py: state.json lists each
    match's status and its Run): one line per model entrant, its valid matches in match order, each with the seat it
    sat in ({run, seat}: the seats alternate). Built-in seats (oracle, nop, reference) are no line: Checkpoint
    Evaluation replays the saved programs of model players."""
    labels = labels or {}
    sp = Path(state_dir) / "state.json"
    try:
        st = json.loads(sp.read_text())
    except (OSError, ValueError) as e:
        raise ValueError(f"{state_dir}: no series state (state.json: {e})") from None
    per: dict = {}
    for k, m in sorted((st.get("matches") or {}).items(), key=lambda x: int(x[0])):
        if m.get("status") != "valid" or not m.get("run_dir"):
            continue
        rd = Path(m["run_dir"]).absolute()
        f = json.loads((rd.parent / "fixture.json").read_text())
        for seat, e in sorted((f.get("seats") or {}).items()):
            ent = str((e or {}).get("entry") or "").split("@")[0]
            if ent and ent not in BUILTIN:
                per.setdefault(ent, []).append({"run": str(rd), "seat": seat})
    name = st.get("series") or Path(state_dir).name
    lines = [{"id": f"{name}-{ent}", "label": labels.get(ent, ent), "entrant": ent, "cell": name,
              "persistent_line": f"L-{ent}", "matches": ms, "seat": None} for ent, ms in sorted(per.items())]
    return {"schema": "eo-growth-lines/1", "sport": sport, "tree": str(Path(tree).resolve()), "lines": lines,
            "series": str(Path(state_dir).absolute())}


def _run_ok(rd: Path) -> bool:
    try:
        v = json.loads((rd / "verdict.json").read_text())
    except (OSError, ValueError):
        return True                                 # no verdict file: judged by final.json alone
    return v.get("valid", True) is not False


def fixture_runs(comp: Path) -> dict:
    """{fixture dir name: the Run the competition took} of a collected competition directory (<comp>/<fixture>/run-N):
    the run a later fixture's carry_in names (from_run), else the last run-N with world/final.json and a verdict not
    invalid, else the last with world/final.json. Fixtures without a played Run are left out."""
    comp = Path(comp)
    taken = {}
    fx = {}
    for d in sorted(comp.iterdir()):
        if not d.is_dir() or d.name.startswith(("_", "ADHOC", ".")):
            continue
        runs = sorted((x for x in d.glob("run-*") if (x / "world" / "final.json").is_file()),
                      key=lambda x: int(x.name.split("-")[1]) if x.name.split("-")[1].isdigit() else 0)
        if runs:
            fx[d.name] = runs
        for f in d.glob("run-*/fixture.json"):
            try:
                ci = json.loads(f.read_text()).get("carry_in") or {}
            except (OSError, ValueError):
                continue
            for c in ci.values():
                fr = str(c.get("from_run") or "") if isinstance(c, dict) else ""   # a Fresh fixture: "none"
                if "/" in fr:
                    taken[fr.split("/")[0]] = fr.split("/")[1]
    out = {}
    for name, runs in fx.items():
        pick = next((r for r in runs if r.name == taken.get(name)), None)
        pick = pick or next((r for r in reversed(runs) if _run_ok(r)), None) or runs[-1]
        out[name] = pick
    return out


def competition_lines(comp, sport: str, tree: str, labels: dict | None = None) -> dict:
    """A LINES dict from one collected competition directory of the release driver (<comp>/<fixture>/run-N; any
    strategy: round robin + knock-out, heats + final, grand prix, open board): one line per ENTRANT, its matches in
    its Persistent line's order (fixture.json carry_in.<seat>: line, position), each with the seat it sat in that
    match ({run, seat}); in a team format (several seats of one entrant on a side) one line per entrant with
    {run, side, seats} per match. Built-in seats (oracle, nop, reference) are no line. A fixture without a carry_in
    line (a Fresh one) orders by labels round / order / seed_index, then the fixture name."""
    labels = labels or {}
    comp = Path(comp).absolute()                    # the jobs run with the tree as working directory
    per: dict = {}                                  # entrant -> [(order key, match entry)]
    team = False
    for name, rd in fixture_runs(comp).items():
        f = json.loads((rd / "fixture.json").read_text())
        ci = f.get("carry_in") or {}
        lab = f.get("labels") or {}
        sides = sides_of_run(rd)
        side_of = {s: sd for sd, ss in sides.items() for s in ss}
        by_ent: dict = {}
        for s, e in sorted((f.get("seats") or {}).items()):
            ent = str((e or {}).get("entry") or "").split("@")[0]
            if not ent or ent in BUILTIN:
                continue
            by_ent.setdefault(ent, []).append(s)
        for ent, seats in by_ent.items():
            c = ci.get(seats[0]) if isinstance(ci.get(seats[0]), dict) else {}
            key = (int(c["position"]) if c.get("position") is not None else
                   int(lab.get("round") or lab.get("order") or lab.get("seed_index") or 0), name)
            if len(seats) > 1:
                team = True
                m = {"run": str(rd), "side": side_of.get(seats[0], seats[0]), "seats": seats}
            else:
                m = {"run": str(rd), "seat": seats[0]}
            per.setdefault(ent, []).append((key, m, c.get("line")))
    lines = []
    for ent, ms in sorted(per.items()):
        ms.sort(key=lambda x: x[0])
        ln = {"id": f"{comp.name}-{ent}", "label": labels.get(ent, ent), "entrant": ent, "cell": comp.name,
              "persistent_line": next((x[2] for x in ms if x[2]), None), "matches": [x[1] for x in ms]}
        if team:
            first = ms[0][1]
            ln.update(side=first.get("side"), seats=first.get("seats") or [first.get("seat")],
                      seat=(first.get("seats") or [first.get("seat")])[0])
        else:
            ln["seat"] = None
        lines.append(ln)
    return {"schema": "eo-growth-lines/1", "sport": sport, "tree": str(Path(tree).resolve()), "lines": lines,
            "competition": str(comp)}
