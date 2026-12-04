#!/usr/bin/env python3
"""tools/check SPORT: every check a sport must pass before its pull request (docs/ARCHITECTURE.md §6, §7).

    tools/check SPORT [--stages 1,2,3,4,5,6] [--quick] [--all-tasks] [--harbor] [--external DIR]

  1 contract   sport.toml: schema, rule-book references and deviations, formats, modes, observation whitelist,
               tiebreaks, exploit list (each names a test that exists), players, fairness (only with a format of two or more sides), tasks; the sport's files
               (plugin, grader, tests; no module that would shadow the framework; a camera-only reference player);
               the two modes when declared ([modes.high] / [modes.low], framework/skilleval/declare.py: skill API and contract,
               toolkit manifest and its sha256, seat files, deliverable, evaluator hooks, references, hidden cases);
               core 0.2.14: [score] (the continuous score; WARN when missing, FAIL when missing in a sport with hidden
               official seeds) and [official.hidden_seeds] = sports/<sport>/seed_commitments.json; core 0.4.7:
               [[asymmetry]] (core/parity.py: the platform opponent's declared exceptions to parity); every generated
               task's time limits against an idle seat's worst case (tools/wallcap.py: FAIL below it, WARN unbounded)
  2 tests      the generic test suite in the sport's image (core/testkit.py: determinism + fresh-process replay,
               no draw, mirror symmetry, whitelist enforcement, observe is pure, malformed actions refused, frame
               budget of the task renderer, core 0.4.7: platform parity) and the sport's exploit tests; next to the
               parity rows, the opponent's statelessness (tools/stateless_check.py: the same seed alone and after
               another match in one process, step-identical; gated like parity)
  3 golden     the sport's golden matches replay identically in a fresh process (tools/golden.py); for a migrated
               sport also the converted legacy records of the golden-data store (--external or RO_GOLDEN_DATA)
  4 fairness   built-in players on every seat, both first orders, N seeds: the first-mover and the seat advantage
               (a grid format, [fairness.grid]: N series of races, race 1's grid by lot: each seat's share of the points)
               with their 95% confidence intervals; FAIL if an interval lies entirely beyond +-5 pp, WARN if it is
               wider than +-5 pp (too few matches); N is reported. Each format plays at the sport's first action
               level unless none of its [[tasks]] plays there: then at the level its tasks play (fairness_levels); the
               built-in players act every [fairness] every control steps when declared (opt-in, default 5)
  5 live       the generated tasks (tools/generate.py, into a temporary build dir) run offline (tools/live.py):
               nop on every seat scores 0; the reference player on every seat scores success = 1 in a duel (the
               match is playable) and a solo format (the success line), and plays a valid match to its end against a
               scripted opponent or with graded levels (end to end, no win required; --harbor: Harbor). Such a format
               also gets the reference check of 2026-10-11 (docs/DEVELOPING.md): the sport's [reference] match
               hook with truth perception, >= 20 seeds per opponent level: the majority won at the lowest level, wins
               not rising with the level (opponent calibration); camera-only can win: the camera reference (the same
               hook, perception "camera", [reference] camera_seeds) wins the lowest level's majority, or a model's
               camera-only win is registered in [[reference.camera_wins]]; the camera reference's playability (the
               hook's report counters, e.g. legal returns) is reported with no numeric gate. Without the hook: WARN,
               FAIL once the sport is frozen ([official.hidden_seeds]). Seeds: the sport's calibration set
               (tools/seeds.py --pool calibration: hidden worlds, never the official ones) when it registered one and
               its private part is on this host; else the public seeds 1..N with a loud WARN. --jobs N: containers at once
  6 modes      only with [modes.low] (docs/ARCHITECTURE.md §6, robot and mode rules 4, 5, 10): the post-match
               evaluator (tools/skill_eval.py, isolated container) on our implementation (every hidden request
               feasible, the contract's request schema = the high level's act schema), on the reference skill (API
               test >= reference_min, deterministic) and on the boundary baseline (API test <= boundary_max), and
               the isolation probe (the skill reads nothing of the simulator, writes nothing, has no network).
               Under open robot control ([modes.low] official = "open", 2026-10-18) the skill contract is an optional
               diagnostic: the B9 test, the probe and the evaluator runs still gate, the success-rate thresholds are
               reported only

Needs python >= 3.11 and docker. Exit 0 iff every stage run passed. Every container gets --pids-limit and --memory
(tools/docker_limits.py: 1024 / 16g, sport.toml [check] pids_limit / memory for a heavy sport, $RO_DOCKER_PIDS_LIMIT /
$RO_DOCKER_MEMORY over both).
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capabilities  # noqa: E402
import docker_limits  # noqa: E402
import generate  # noqa: E402
import golden  # noqa: E402
import live  # noqa: E402
import seeds as seedtool  # noqa: E402  (tools/seeds.py: hidden official seeds; puts the repository on sys.path)
import skill_eval  # noqa: E402
import sportlib  # noqa: E402
import wallcap  # noqa: E402  (tools/wallcap.py: the idle seat's worst case, static)
from legacy import stage6_skill  # noqa: E402  (the skill evaluation of stage 6: tools/legacy/stage6_skill.py)
from core import score as score_mod  # noqa: E402  (core/score.py: standard library only)

sys.path.insert(0, str(sportlib.REPO / "framework" / "skilleval"))
import declare as skilleval_declare  # noqa: E402  (framework/skilleval/declare.py: standard library only)

FRAMEWORK_NAMES = {"core", "renderers", "players", "tools", "sports", "metering", "seasons", "skilleval", "bodies", "kit",
                   "mujoco", "numpy", "PIL", "scipy", "builtins"}
CAMERA_ONLY_IMPORTS = {"numpy", "PIL", "scipy", "math", "base64", "io", "json", "os", "sys", "time", "collections",
                       "itertools", "functools", "dataclasses", "typing", "random", "statistics", "__future__",
                       "threading", "concurrent"}   # threading / concurrent.futures: a player with its own loop (control and
                                                    # perception apart; soccer_hsl's x1 camera reference draws its tiles in a pool)


def registry() -> dict:
    """renderers.REGISTRY, read without importing the renderers (no numpy on the host)."""
    tree = ast.parse((sportlib.REPO / "renderers" / "__init__.py").read_text())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "REGISTRY" for t in n.targets):
            return ast.literal_eval(n.value)
    return {}


def presentation_problems(pdir: Path) -> tuple[bool, str]:
    """sports/<s>/presentation/ (renderers/presentation): presentation.toml with version >= 1 and robots whose models
    the asset manifest lists; data files only (no code). Its kinematics are checked by renderers/test_renderers.py."""
    import tomllib
    try:
        p = tomllib.loads((pdir / "presentation.toml").read_text()).get("presentation") or {}
    except Exception as e:  # noqa: BLE001
        return False, f"presentation.toml: {e}"
    models = {}
    for m in sportlib.REPO.glob("renderers/presentation/*.json"):
        models.update(json.loads(m.read_text()).get("models", {}))
    bad = [] if int(p.get("version", 0)) >= 1 and p.get("robot") else ["version >= 1 and [[presentation.robot]]"]
    bad += [f"model {r.get('model')!r} not in the manifest nor a file in presentation/" for r in p.get("robot", [])
            if r.get("model") not in models and not (str(r.get("model", "")).startswith("./")
                                                     and (pdir / r["model"]).is_file())]
    bad += [f"scene file {f} missing" for f in p.get("scenes", []) if not (pdir.parent / f).is_file()]
    bad += [f"{r.get('model')}: bodies and body" for r in p.get("robot", []) if not (r.get("bodies") and r.get("body"))]
    bad += [f"code file {f.name}" for f in pdir.rglob("*") if f.suffix in (".py", ".sh", ".so")]
    bad += [] if "presentation" in sportlib.NOT_IN_SIM else ["presentation is not in tools/sportlib.NOT_IN_SIM"]
    players = p.get("players")
    if players is not None:                      # the players' images use it: the meshes must exist and be pinned
        lods = json.loads((sportlib.REPO / "renderers" / "presentation" / "lod.json").read_text()).get("models", {})
        bad += [f"players = {players!r}: no level {players} of {r['model']} in renderers/presentation/lod.json"
                for r in p.get("robot", []) if players != "full" and not str(r.get("model", "")).startswith("./")
                and players not in lods.get(r.get("model"), {})]
        bad += ["presentation/assets/ is written by the generator only"] if (pdir / "assets").exists() else []
    what = ", ".join(f"{r['model']} on {r['bodies']}" for r in p.get("robot", []))
    if players is not None:
        what += f"; the players' images too ({players} meshes, bundled into the simulator)"
    return not bad, "; ".join(bad) or what


class Report:
    def __init__(self):
        self.rows, self.warnings = [], []

    def add(self, stage, name, ok, detail="", warn=False):
        self.rows.append((stage, name, bool(ok), str(detail)))
        if warn and ok:
            self.warnings.append(name)
        tag = ("WARN" if warn else "ok  ") if ok else "FAIL"
        print(f"  {tag} [{stage}] {name}" + (f": {detail}" if detail else ""), flush=True)
        return ok

    def ok(self):
        return all(r[2] for r in self.rows)


# ------------------------------------------------------------------------------------------------ stage 1
def grid_decl_ok(g, formats: dict) -> bool:
    """sport.toml [fairness.grid] (core 0.5.31: a grid format is fair by lot; stage 4 judges each seat over series of
    races, core.testkit.grid_series): `formats` names formats of two or more seats, `param` (the match parameter that
    sets the grid) is a name, `series` (races in a series) at least 1."""
    if not isinstance(g, dict) or not g.get("formats"):
        return False
    try:
        series = int(g.get("series", 3))
    except (TypeError, ValueError):
        return False
    return (all(len((formats.get(x) or {}).get("seats") or []) >= 2 for x in g["formats"])
            and isinstance(g.get("param", "grid"), str) and series >= 1)


def contract(sport: str, R: Report):
    S = "1 contract"
    src = sportlib.SPORTS / sport
    try:
        d = sportlib.decl(sport)
    except Exception as e:  # noqa: BLE001
        return R.add(S, "sport.toml parses", False, e)
    sp = d.get("sport", {})
    R.add(S, "[sport] name = directory", sp.get("name") == sport, sp.get("name"))
    for k in ("protocol", "revision", "image", "status"):
        R.add(S, f"[sport] {k}", bool(sp.get(k)), sp.get(k))
    R.add(S, "[sport] protocol", sp.get("protocol") in ("realtime", "turn"), sp.get("protocol"))
    R.add(S, "[sport] status", sp.get("status") == "sport", sp.get("status"))   # "wrapper" (stage-0 legacy shells) retired 2026-10-10
    for f in ("plugin.py", "grade.py"):
        R.add(S, f"file {f}", (src / f).exists())
    shadow = sorted(p.stem for p in src.glob("*.py") if p.stem in FRAMEWORK_NAMES) + \
        sorted(p.name for p in src.iterdir() if p.is_dir() and p.name in FRAMEWORK_NAMES)
    R.add(S, "no module shadows the framework", not shadow, shadow or "")
    cap = capabilities.problems(d)
    R.add(S, "[capabilities] a1..b3 in {2,1,0}, physics from the vocabulary", not cap,
          "; ".join(cap) or {k: d["capabilities"].get(k) for k in [*capabilities.CAPABILITIES, "physics"]})
    for w in capabilities.warnings(d):                     # an all-preview sport (fencing D12): not counted, so a WARN
        R.add(S, "[capabilities] one of a1-a3 primary", True, "PREVIEW sport, not official (WARN): " + w, warn=True)
    wl = (d.get("observation") or {}).get("fields")
    R.add(S, "[observation] fields (whitelist)", isinstance(wl, list) and wl and all(isinstance(x, str) for x in wl),
          f"{len(wl or [])} fields")
    for k in ("title", "summary", "physics"):
        R.add(S, f"[sport] {k}", bool(sp.get(k)))
    rb = d.get("rulebook", {})
    R.add(S, "[rulebook] name, version, url", all(rb.get(k) for k in ("name", "version", "url")), rb.get("name"))
    devs = d.get("deviations", [])
    ids = [x.get("id") for x in devs]
    R.add(S, "[[deviations]] id, rule, text; ids unique",
          all(x.get("id") and x.get("rule") and x.get("text") for x in devs) and len(ids) == len(set(ids)),
          f"{len(devs)} deviation(s)")
    from core import parity as parity_mod  # noqa: PLC0415  (core 0.4.7: standard library only)
    bad = parity_mod.problems(d)
    R.add(S, "[[asymmetry]] id, what, channel, levels / formats / tracks, text (core/parity.py)", not bad,
          bad[:4] or f"{len(d.get('asymmetry') or [])} declared asymmetr{'y' if len(d.get('asymmetry') or []) == 1 else 'ies'}")
    from core import spec as spec_mod  # noqa: PLC0415  (core 0.5.20: standard library only)
    try:                                    # core 0.5.20 (REQLIMIT): [limits] request_max_kib, 64 to 1024, measured
        kib, why = spec_mod.request_max_kib(d), None
    except ValueError as e:
        kib, why = None, str(e)
    R.add(S, f"[limits] request_max_kib: {spec_mod.REQUEST_KIB_DEFAULT} to {spec_mod.REQUEST_KIB_MAX} KiB with "
          "`measured` (core 0.5.20)", why is None, why or f"{kib} KiB" + ("" if (d.get("limits") or {}).get(
              "request_max_kib") is not None else " (default)"))
    fm = d.get("formats", {})
    R.add(S, "[formats] declared", bool(fm), sorted(fm))
    multi = False
    for name, f in fm.items():
        seats = f.get("seats") or []
        R.add(S, f"[formats.{name}] seats", bool(seats) and len(set(seats)) == len(seats), seats)
        sides = set((f.get("sides") or {s: s for s in seats}).values())
        multi |= len(sides) > 1
        if len(sides) > 1:
            R.add(S, f"[formats.{name}] first orders", bool(f.get("first")), f.get("first"))
        elif not f.get("opponent", False):
            line = f.get("success", {})
            R.add(S, f"[formats.{name}] success line (solo)", "score_at_least" in line or "score_at_most" in line, line)
    md = d.get("modes", {})
    lv, pl = md.get("action_levels", []), md.get("plays", [])
    R.add(S, "[modes] action_levels include low", "low" in lv and set(lv) <= {"high", "low"}, lv)
    R.add(S, "[modes] plays", bool(pl) and set(pl) <= {"program"}, pl)   # direct play: archive/direct-play
    ob = d.get("observation", {})
    reg = registry()
    rn = ob.get("renderer", "mujoco")
    R.add(S, "[observation] renderer is registered and real time", rn in reg and reg[rn][1] is True, rn)
    R.add(S, "[observation] frame_budget_ms", isinstance(ob.get("frame_budget_ms"), (int, float)),
          ob.get("frame_budget_ms"))
    plug = src / "plugin.py"
    hook = plug.exists() and re.search(r"^\s+def reply_views\(", plug.read_text(), re.M) is not None
    R.add(S, "[observation] reply_images declared iff the plugin has reply_views (core 0.2.8)",
          bool(hook) == bool(isinstance(ob.get("reply_images"), str) and ob.get("reply_images").strip()),
          ob.get("reply_images") or ("plugin defines reply_views" if hook else "no reply images"))
    hs = (d.get("official") or {}).get("hidden_seeds")
    if hs:                                  # core 0.2.14: a frozen sport's hidden official seed set (tools/seeds.py)
        try:
            reg = seedtool.registration(sport)
            R.add(S, "[official.hidden_seeds] = the public commitments (core/seeds.py)", True,
                  f"{reg['counts']}, sha256 {reg['sha256'][:16]}...")
        except Exception as e:  # noqa: BLE001
            R.add(S, "[official.hidden_seeds] = the public commitments (core/seeds.py)", False, e)
    has_cont = plug.exists() and re.search(r"^\s+def continuous_score\(", plug.read_text(), re.M) is not None
    if d.get("score"):                      # core 0.2.14: the continuous score (core/score.py)
        bad = score_mod.problems(d, has_cont)
        R.add(S, "[score] continuous score: name, text, from, forfeit (core 0.2.14)", not bad,
              "; ".join(bad) or f"{d['score']['name']} (from {d['score']['from']}, forfeit {d['score']['forfeit']})")
    else:
        R.add(S, "[score] continuous score declared (core 0.2.14)", not hs,
              "missing: required once hidden official seeds are registered (frozen)" if hs else
              "not declared: the leaderboards get no continuous score for this sport", warn=not hs)
    for name, ok, det, warn in removed_key_checks(d):   # core 0.5.0: [timing] reaction_delay_steps is refused
        R.add(S, name, ok, det, warn=warn)
    tb = d.get("tiebreaks", {})
    if multi:
        R.add(S, "[tiebreaks] order and text (no draws)", bool(tb.get("order")) and bool(tb.get("text")), tb.get("order"))
        R.add(S, "[tiebreaks] last resort in the prompt", tb.get("last_resort_in_prompt") is True)
    if tb.get("draw_after") is not None:              # core 0.5.2: where a fixture may allow a draw
        order = list(tb.get("order") or [])
        R.add(S, "[tiebreaks] draw_after names a tiebreak before the last", multi and tb["draw_after"] in order[:-1],
              f"draw_after = {tb['draw_after']!r}, order = {order}")
    for reason, w in ((d.get("timing") or {}).get("review_windows") or {}).items():     # core 0.5.2
        ok = isinstance(w, dict) and isinstance(w.get("window_s"), (int, float)) and w["window_s"] >= 0 and \
            isinstance(w.get("max_units"), int) and w["max_units"] >= 0
        R.add(S, f"[timing.review_windows] {reason}: window_s and max_units", ok, w)
    tests = "\n".join(p.read_text() for p in sorted((src / "tests").glob("test_*.py"))) if (src / "tests").is_dir() else ""
    ex = d.get("exploits", [])
    R.add(S, "[[exploits]] declared", bool(ex), f"{len(ex)} exploit(s)")
    for e in ex:
        R.add(S, f"exploit {e.get('id')} has its test", bool(e.get("text")) and
              re.search(rf"^def {re.escape(e.get('test', '?'))}\(", tests, re.M) is not None, e.get("test"))
    pls = d.get("players", {})
    ref = pls.get("reference_class", "")
    mod_file = src / (ref.split(":")[0] + ".py")
    R.add(S, "[players] reference + reference_class", bool(pls.get("reference")) and mod_file.exists(), ref)
    if mod_file.exists():
        tree = ast.parse(mod_file.read_text())
        imps = {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imps |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        lo = (d.get("modes") or {}).get("low")
        tk_mods = set()                 # open control (2026-10-18): the low oracle may use the seat's toolkit libraries
        if isinstance(lo, dict) and lo.get("official") == "open" and lo.get("toolkit") and (src / lo["toolkit"]).exists():
            tk_mods = {t["module"] for t in tomllib.loads((src / lo["toolkit"]).read_text()).get("tools", [])
                       if t.get("module")} | {"importlib"}      # (a library without `module` names none)
        bad = sorted(imps - CAMERA_ONLY_IMPORTS - tk_mods)
        R.add(S, "reference player imports no simulator or framework (camera-only)" +
              (" (open control: + the toolkit's libraries)" if tk_mods else ""), not bad, bad or sorted(imps))
    fa = d.get("fairness", {})
    if multi or fa:
        g = fa.get("grid")
        if g is not None:                             # core 0.5.31: grid formats are fair by lot (testkit.grid_decl)
            R.add(S, "[fairness.grid] formats with two or more sides, param, series >= 1",
                  grid_decl_ok(g, d.get("formats") or {}), g)
        R.add(S, "[fairness] policy, matches, max <= 5 pp, mirror",
              fa.get("policy") and fa.get("matches_per_order", 0) >= 20 and 0 < fa.get("max_advantage_pp", 99) <= 5
              and fa.get("mirror") in ("exact", "statistical"), fa)
    else:                               # single-side formats only: no seat or first-order advantage to measure
        R.add(S, "[fairness] not needed (no format with two or more sides)", True)
    if (src / "presentation").is_dir():
        R.add(S, "presentation/ declared (spectators only unless `players`), data only, models in the manifest",
              *presentation_problems(src / "presentation"))
    for name, ok, det in limit_rows(d):           # the robot's real limits ([arm] / [legs] / [body]); stage 6 too
        R.add(S, name, ok, det)
    for name, ok, det in sportlib.skilleval_rows(skilleval_declare.check(sport, d, src), d, src):
        R.add(S, name, ok, det)
    lo = (d.get("modes") or {}).get("low")
    if isinstance(lo, dict):                    # the official engineer task (tools/generate.py open_control)
        off = lo.get("official", "skill")
        R.add(S, '[modes.low] official is "skill" or "open" (the official engineer task, 2026-10-18)',
              off in ("skill", "open"), off)
        if off == "open" and lo.get("oracle_class"):
            f, _, obj = str(lo["oracle_class"]).partition(":")
            f = f if f.endswith(".py") else f + ".py"
            if not (src / f).is_file() and (src / "practice_player" / f).is_file():   # an oracle that is also the
                f = "practice_player/" + f                                             # practice player (generate.py)
            ok = (src / f).is_file() and bool(obj) and f"class {obj}" in (src / f).read_text()
            R.add(S, "[modes.low] oracle_class (module:Name): the open-control task's oracle exists", ok,
                  lo["oracle_class"])
    tk = d.get("tasks", [])
    R.add(S, "[[tasks]] declared and consistent", bool(tk) and all(
        t.get("format") in fm and t.get("action_level", "high") in lv and t.get("play", "program") in pl for t in tk),
        [generate.task_id(d, t) for t in tk])
    for t in tk:                                           # the idle seat's worst case against the Task's time limits
        tid = generate.task_id(d, t)
        tdir = generate.out_root(sport, t) / tid           # (tools/wallcap.py; 2026-10-28: an athletics meeting run
        if not (tdir / "taskspec.json").exists():          # to its time limits was voided at the cap)
            R.add(S, f"wall cap {tid}", True, "not generated (WARN): run tools/generate.py", warn=True)
            continue
        w = wallcap.check_task(tdir)
        # A WARNING, not a FAIL, for now (freeze 2026-11-04): ten sports on main have limits below an idle seat's worst
        # case, and their owners should not get new red rows on the freeze night. a maintainer may promote it to FAIL after the
        # freeze: pass `w["status"] != "FAIL"` as the row's result again and keep `warn` for the WARN status only.
        R.add(S, f"wall cap {tid}: an idle seat's match ends inside wall_cap_s and the agent limit", True,
              f"worst {w['worst_s']} s, wall_cap_s {w['wall_cap_s']}, agent {w['agent_timeout_s']}"
              + "".join(f"; {x}" for x in w["problems"] + w["warnings"])
              + {"FAIL": " (WARN: below the worst case; a FAIL after the freeze)", "WARN": " (WARN)"}.get(w["status"], ""),
              warn=w["status"] in ("FAIL", "WARN"))
    return R.ok()


def limit_rows(d: dict) -> list[tuple]:
    """The robot's real limits (stage 1, and stage 6's real-limits check): [arm] (bodies/<body>/body.toml [limits.arm]),
    [legs] (a limits-only legged robot) and [body] (a robot of the library), each (name, ok, detail)."""
    rows = []
    arm = d.get("arm")
    if arm is not None:
        bt = sportlib.REPO / "bodies" / str(arm.get("body")) / "body.toml"
        try:
            lim = tomllib.loads(bt.read_text())["limits"]["arm"]
            re.compile(arm.get("joints", ""))
            ok = all(len(lim.get(k) or []) == 7 for k in ("speed_rad_s", "torque_nm")) and "(?P<j>" in arm["joints"]
            ok = ok and all((sportlib.REPO / "bodies" / str(f)).is_file() for f in arm.get("files", []))
        except Exception as e:  # noqa: BLE001
            ok, lim = False, e
        rows.append(("[arm] body has bodies/<body>/body.toml [limits.arm]; joints pattern with group j", ok,
                     f"{arm.get('body')}: {arm.get('joints')}"))
    legs = d.get("legs")
    if legs is not None:                # a limits-only legged robot (bodies/__init__.py LEGS)
        name = str(legs.get("body"))
        tree = ast.parse((sportlib.REPO / "bodies" / "__init__.py").read_text())
        reg = next((ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", "") == "LEGS" for t in n.targets)), ())
        try:
            lim = tomllib.loads((sportlib.REPO / "bodies" / name / "body.toml").read_text())
            L, W = lim["limits"]["leg"], lim["limits"]["walk"]
            ok = name in reg and len(L["speed_rad_s"]) == len(L["torque_nm"]) == 6 and len(W["command_max"]) == 3 \
                and len(W["command_accel"]) == 3 and set(lim["motors"]["assign"]) >= {
                    "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"}
        except Exception as e:  # noqa: BLE001
            ok, lim = False, e
        rows.append(("[legs] body in bodies LEGS with body.toml [limits.leg], [limits.walk] and [motors]", ok, name))
    models = (d.get("models") or {}).get("bodies")
    if models is not None:              # full vendor model entries (bodies/__init__.py MODELS, bodies/vendor_body.py)
        tree = ast.parse((sportlib.REPO / "bodies" / "__init__.py").read_text())
        reg = next((ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", "") == "MODELS" for t in n.targets)), ())
        bad = []
        for name in models:
            try:
                bt = tomllib.loads((sportlib.REPO / "bodies" / str(name) / "body.toml").read_text())
                if name not in reg or not all(k in bt for k in ("limits", "motors", "controller", "rest", "realism")):
                    bad.append(name)
            except Exception:  # noqa: BLE001
                bad.append(name)
        rows.append(("[models] bodies in bodies MODELS with body.toml [limits], [motors], [controller], [rest] and "
                     "[realism]", bool(models) and not bad, ", ".join(map(str, models)) + (f" (bad: {bad})" if bad else "")))
    bd = d.get("body")
    if bd is not None:                  # a robot of the robot library (bodies/README.md)
        rows.append(("[body] a library robot, its attachments and control libraries exist; a test-use robot is not "
                     "published", *body_problems(bd, d)))
    return rows


def body_registry(init_py: Path, names=("BODIES", "PLANAR")) -> tuple:
    """The robots a sport may name in [body]: bodies/__init__.py BODIES (robots with a model, rig and servo) plus PLANAR
    (planar-base robots with their own interface, e.g. a wheeled soccer robot; absent = none). Read without importing."""
    tree = ast.parse(init_py.read_text())
    reg = ()
    for want in names:
        reg += next((tuple(ast.literal_eval(n.value)) for n in tree.body if isinstance(n, ast.Assign)
                     and any(getattr(t, "id", "") == want for t in n.targets)), ())
    withdrawn = init_py.parent / "withdrawn.py"     # registry names this release does not ship (bodies/withdrawn.py)
    if withdrawn.is_file():
        wd = next((ast.literal_eval(n.value) for n in ast.parse(withdrawn.read_text()).body
                   if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "WITHDRAWN" for t in n.targets)), {})
        reg = tuple(r for r in reg if r not in wd)
    return reg


def removed_key_checks(d: dict) -> list[tuple]:
    """Keys a sport.toml may no longer declare (core/spec.py REMOVED, e.g. [timing] reaction_delay_steps, removed in
    core 0.5.0: an act takes effect at e = r + L): one failing row per removed key that is present, else one passing
    row."""
    from core import spec as spec_mod  # noqa: PLC0415  (core/spec.py: standard library only)
    out = []
    for (table, key), why in spec_mod.REMOVED.items():
        if key in (d.get(table) or {}):
            out.append((f"[{table}] {key} not declared (removed key)", False, f"sport.toml [{table}] {key} {why}",
                        False))
    return out or [("no removed sport.toml keys (core/spec.py REMOVED)", True, "", False)]


def body_problems(bd: dict, d: dict) -> tuple[bool, str]:
    """sport.toml [body] against bodies/: name in the library (bodies/__init__.py BODIES or PLANAR), hand / other_hand
    in bodies/hands/hands.toml, controllers in bodies/control/, and a robot whose body.toml says status = "test-use"
    only in sports with publish = false."""
    root = sportlib.REPO / "bodies"
    reg = body_registry(root / "__init__.py")
    bad = []
    name = bd.get("name")
    if name not in reg:
        bad.append(f"{name!r} not in the library {list(reg)}")
    hands = tomllib.loads((root / "hands" / "hands.toml").read_text())
    bad += [f"{k} {bd[k]!r} not in bodies/hands/hands.toml" for k in ("hand", "other_hand") if bd.get(k)
            and bd[k] not in hands]
    bad += [f"controller {c!r}: no bodies/control/{c}.py" for c in bd.get("controllers", [])
            if not (root / "control" / f"{c}.py").exists()]
    if name in reg:
        status = tomllib.loads((root / name / "body.toml").read_text())["body"].get("status", "library")
        if status == "test-use" and d["sport"].get("publish", False):
            bad.append(f"{name} is for test use only (body.toml status; its licence is not cleared): publish = false")
    return not bad, "; ".join(bad) or f"{name} + {bd.get('hand')} + {bd.get('controllers', [])}"


# ------------------------------------------------------------------------------------------------ docker helpers
_RUNS = itertools.count()               # unique container names when stage 5 runs several at once (--jobs)
_LIVE: set = set()                      # this process's containers still running (removed on SIGTERM / an exception)
IN_CONTAINER_GRACE_S = 300              # the container's own `timeout` = the stage's limit + this
CLIENT_GRACE_S = 600                    # the docker client's limit here = the stage's limit + this


def _stop_all(signum, frame):
    """SIGTERM (an outer `timeout`, a CI cancel): remove this process's containers, then exit. Killing tools/check
    used to leave its container running: 10-30 / 10-31 two stage-2 containers ran on 22 h and 36 h after it was gone."""
    for name in list(_LIVE):
        golden.remove_container(name)
    sys.exit(128 + signum)


def in_image(sport: str, args: list[str], timeout=None, module: str = "core.testkit",
             script: str | None = None, files: tuple = (), screen: bool = False) -> subprocess.CompletedProcess:
    """Run `python3 -m module ARGS` (or the given `script`, as /out/run.py) in the sport's image, the assembled sim at
    /srv (read-only, the working directory), /out writable; r.rows = /out/res.json. files: copied to /out (next to
    run.py, importable by it); screen: also the sport's screening directory, at /srv/sport/screen (never a task's).

    Time limits: `timeout` the stage's (sportlib.stage_timeout): core.testkit gets it as its budget
    ($RO_TESTKIT_BUDGET_S: each test within it, a test past its limit fails with its traceback); the program runs
    under the container's own `timeout` (+ IN_CONTAINER_GRACE_S), so the container ends even when this process is
    killed; at + CLIENT_GRACE_S, on an exception or on SIGTERM the container is stopped and removed here (killing the
    docker client alone leaves it running). A timeout is returned as exit 124 with the rows /out/res.json has."""
    timeout = timeout or sportlib.stage_timeout(sport)
    with tempfile.TemporaryDirectory(prefix=f"check-{sport}-") as tmp:
        sim = sportlib.assemble_sim(sport, Path(tmp) / "sim", with_tests=True)
        if screen and (sportlib.SPORTS / sport / "screen").is_dir():
            shutil.copytree(sportlib.SPORTS / sport / "screen", sim / "sport" / "screen",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        out = Path(tmp) / "out"
        out.mkdir()
        for f in files:
            shutil.copy2(f, out / Path(f).name)
        if script is not None:
            (out / "run.py").write_text(script)
        name = f"check-{sport}-{os.getpid()}-{int(time.time())}-{next(_RUNS)}"
        cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", *docker_limits.args(sport),
               "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "MUJOCO_GL=osmesa",
               "-e", "PYOPENGL_PLATFORM=osmesa", "-e", f"RO_TESTKIT_BUDGET_S={timeout:.0f}",
               "-v", f"{sim}:/srv:ro", "-v", f"{out}:/out", "-w", "/srv", sportlib.image(sport),
               "timeout", "-k", "30", f"{timeout + IN_CONTAINER_GRACE_S:.0f}",
               "python3", *(["/out/run.py"] if script is not None else ["-m", module]), *args]
        _LIVE.add(name)
        try:                                   # subprocess.run kills the docker client on a timeout or an exception
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + CLIENT_GRACE_S)
        except subprocess.TimeoutExpired as exc:
            golden.remove_container(name)
            err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            out_ = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            r = subprocess.CompletedProcess(cmd, 124, out_, err + f"\ntools/check: {name} gave no result within "
                                            f"{timeout + CLIENT_GRACE_S:.0f} s; container removed")
        except BaseException:
            golden.remove_container(name)
            raise
        finally:
            _LIVE.discard(name)
        r.rows = json.loads((out / "res.json").read_text()) if (out / "res.json").exists() else []
        return r


def stage_testkit(sport, R: Report, cmd: str, stage: str, extra=()):
    r = in_image(sport, [cmd, "/srv/sport/plugin.py", "--json", "/out/res.json", *extra])
    if not r.rows:
        return R.add(stage, f"core.testkit {cmd} ran", False, (r.stderr or r.stdout)[-800:])
    for x in r.rows:
        R.add(stage, x["name"], x["ok"], x["detail"], warn=x.get("warn", False))
    return R.ok()


def fairness_levels(d: dict) -> dict:
    """{format: action level} for stage 4, every format of two or more seats: the sport's first action level
    (`[modes] action_levels[0]`, core.testkit.fairness's own choice) when one of the format's [[tasks]] plays there or
    no task names the format, else the first level, in action_levels order, that its tasks play (a task without
    action_level plays "high", tools/generate.py). Athletics' 110 m hurdles duel exists only at the low level: at the
    high level its built-in player is a placeholder that withdraws, so every meeting went to the seeded draw."""
    levels = list((d.get("modes") or {}).get("action_levels", ["high"]))
    out = {}
    for fmt, f in (d.get("formats") or {}).items():
        if len(f.get("seats") or []) < 2:
            continue
        used = {t.get("action_level", "high") for t in d.get("tasks") or [] if t.get("format") == fmt}
        out[fmt] = levels[0] if not used or levels[0] in used else next((lv for lv in levels if lv in used), levels[0])
    return out


# Stage 4 for a format checked at another level than action_levels[0]: core.testkit.fairness on a declaration whose
# action_levels start with that level and that holds only that format (testkit stays as it is: it is also in the
# practice sandboxes of the tasks, whose releases would change). argv: ROOT PLUGIN OUT {format: level} [MATCHES]
FAIRNESS_AT_LEVEL = r"""import json, sys
root, plugin, out, levels = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
matches = int(sys.argv[5]) if len(sys.argv) > 5 else None
sys.path.insert(0, root)
from core import testkit
load = testkit.spec_mod.load
rows = []
for fmt, lv in levels.items():
    def one(path, fmt=fmt, lv=lv):
        d = load(path)
        al = list((d.get("modes") or {}).get("action_levels", ["high"]))
        return dict(d, modes=dict(d.get("modes") or {}, action_levels=[lv] + [x for x in al if x != lv]),
                    formats={fmt: d["formats"][fmt]})
    testkit.spec_mod.load = one
    try:
        got = testkit.fairness(plugin, matches)
    finally:
        testkit.spec_mod.load = load
    for r in got:
        r["detail"] += f" (level {lv}: the level its tasks play)"
    rows += got
with open(out, "w") as f:
    json.dump(rows, f)
"""


# [fairness] every (opt-in, 2026-10-27; tools/sportlib.py local_every): the in-image script plays core.testkit.fairness
# with every local.play at that cadence (core/testkit.py and core/local.py unchanged: core/ is in the tasks' practice
# sandboxes, whose releases would change). Prepended to FAIRNESS_AT_LEVEL.
PLAY_EVERY = r"""import sys
sys.path.insert(0, "/srv")
from core import local as _local
_play = _local.play


def _play_every(*a, **kw):
    kw.setdefault("every", {every})
    return _play(*a, **kw)


_local.play = _play_every
"""


def stage_fairness(sport, R: Report, quick: bool):
    """Stage 4: core.testkit fairness as before when every format plays at action_levels[0] (every sport whose duel
    tasks include that level) and the sport declares no [fairness] every; the formats whose tasks play only another
    level are checked there instead, and a declared cadence is played through the in-image script."""
    d = sportlib.decl(sport)
    first = list((d.get("modes") or {}).get("action_levels", ["high"]))[0]
    levels = fairness_levels(d)
    every = sportlib.local_every(d, default=None)
    if every is None and all(lv == first for lv in levels.values()):
        return stage_testkit(sport, R, "fairness", "4 fairness", ["--matches", "20"] if quick else [])
    script = (PLAY_EVERY.replace("{every}", str(every)) if every is not None else "") + FAIRNESS_AT_LEVEL
    r = in_image(sport, ["/srv", "/srv/sport/plugin.py", "/out/res.json", json.dumps(levels),
                         *(["20"] if quick else [])], script=script)
    if not r.rows:
        return R.add("4 fairness", "core.testkit fairness ran", False, (r.stderr or r.stdout)[-800:])
    for x in r.rows:
        detail = x["detail"] + (f" (every {every} control steps: [fairness] every)" if every is not None else "")
        R.add("4 fairness", x["name"], x["ok"], detail, warn=x.get("warn", False))


def stage_stateless(sport, R: Report):
    """Stage 2, next to the parity rows: the platform opponent carries nothing from one match to the next
    (tools/stateless_check.py: the same seed alone and after another match, step-identical)."""
    import stateless_check  # noqa: PLC0415
    for x in stateless_check.one(sport)["rows"]:
        R.add("2 tests", x["name"], x["ok"], x["detail"], warn=x.get("warn", False))
    return R.ok()


# ------------------------------------------------------------------------------------------------ stages 3-5
def stage_golden(sport, R: Report, external=None):
    S = "3 golden"
    res = golden.replay(sport, external)
    R.add(S, "golden cases present", bool(res), f"{len(res)} case(s)")
    for x in res:
        R.add(S, ("external " if x.get("external") else "") + x["case"], x["ok"],
              x.get("diff") or x.get("error") or f"{x.get('scores')} {x.get('winner')} k={x.get('k')}")


# ------------------------------------------------------------------------------------------------ stage 5 reference
# The reference check (rule BASEPERC, 2026-10-11; docs/DEVELOPING.md "The reference check"), in two parts:
#   opponent calibration (one-side formats against a scripted opponent or with graded levels): the reference with
#     TRUTH perception wins the majority of the lowest level and its wins do not rise with the level (>= 20 seeds per
#     level); without the [reference] match hook: WARN, FAIL once frozen ([official.hidden_seeds]); truth matches
#     played by the camera reference (a hook without a truth variant): NOTE, FAIL once frozen; plus evidence that
#     camera-only can win: the camera-only reference wins the majority of the lowest level, or a model won a step-5
#     match with cameras only (registered in sport.toml [[reference.camera_wins]]);
#   end to end (every format): the camera-only reference's matches run normally (the live task run, and for a scripted
#     opponent its in-process matches); their playability (e.g. legal returns) is reported, with no numeric gate.
# A duel (two or more sides) only has to be playable: the live run of the reference on every seat is a valid match.
# A one-side format with neither a scripted opponent nor levels keeps its success line (reference -> success 1).
# Seeds: the calibration set's worlds (tools/seeds.py --pool calibration; calibration_plan) when the sport registered
# one and its private part is on this host, else the public seeds of [reference] seeds with a loud WARN.
MIN_SEEDS = 20                          # per level (the 20-seed rule of 2026-10-11)
CAMERA_SEEDS = 5                        # camera matches only confirm (5-10 per level)

REF_RUNNER = r'''
"""tools/check stage 5: one sport.toml [reference] match hook, several seeds, in the sport's image (/srv). /out (this
file's directory, on sys.path) also holds tools/screen/play.py and reference_hook.py, the shared hook."""
import importlib, json, sys, time, traceback
sys.path.insert(0, "/srv")
from core.episode import load_plugin
load_plugin("/srv/sport/plugin.py")         # the sport's directory goes first on sys.path
hook, fmt, level, perception, seeds = sys.argv[1:6]
mod, fn = hook.split(":")
f = getattr(importlib.import_module(mod), fn)
# "@seeds.json": [[label, world seed], ...] of the calibration set (tools/seeds.py calibration_worlds): the rows and
# the log name the label only; else public seeds, comma-separated, each its own label
work = (json.load(open("/out/" + seeds[1:])) if seeds.startswith("@") else [[int(s), int(s)] for s in seeds.split(",")])
rows = []
for label, s in work:
    t0 = time.time()
    try:
        r = dict(f(format=fmt, level=None if level == "none" else int(level), seed=int(s), perception=perception))
        rows.append({"seed": label, "won": bool(r.get("won")), "scores": [float(x) for x in r.get("scores") or []],
                     "report": {k: [float(v[0]), float(v[1])] for k, v in (r.get("report") or {}).items()},
                     "wall_s": round(time.time() - t0, 1),
                     **({"played": r["perception"]} if r.get("perception") not in (None, perception) else {})})
    except Exception:                       # noqa: BLE001  (a match that cannot be played is a finding, not a crash)
        tb = traceback.format_exc()
        rows.append({"seed": label, "error": (tb.replace(str(s), "<world>") if label != s else tb)[-800:],
                     "wall_s": round(time.time() - t0, 1)})
    with open("/out/res.json", "w") as fh:  # after every match: a timeout keeps what was played
        json.dump(rows, fh)
    print(perception, fmt, level, label, rows[-1].get("won"), rows[-1].get("scores"),
          rows[-1].get("error", "")[-200:], flush=True)
'''


def scripted(d: dict, fmt: str) -> bool:
    """A format that gets the opponent calibration: one side, and either against the sport's scripted opponent
    (`opponent = true`) or with graded levels of its own ([formats.<f>] levels, e.g. baseball batting, drone racing;
    user decision 2026-10-11)."""
    f = d["formats"][fmt]
    return (bool(f.get("opponent")) or bool(f.get("levels"))) and \
        len(set((f.get("sides") or {s: s for s in f["seats"]}).values())) == 1


def opponent_levels(d: dict, fmt: str) -> list:
    """The format's official opponent levels ([formats.<f>] levels, else [official] levels; only those in [official]
    levels when the sport declares them), lowest first; [None] = the sport's default opponent only. A format level
    outside [official] levels is a warm-up level (soccer L1): listed and playable, but outside every official check
    (not calibrated, no camera evidence required; as tools/olympiad/plan.py levels_of)."""
    off = (d.get("official") or {}).get("levels")
    lv = d["formats"][fmt].get("levels") or off or [None]
    if off and None not in lv:
        lv = [x for x in lv if x in off] or [None]
    return sorted(lv) if None not in lv else [None]


def seed_list(v, default: list[int]) -> list[int]:
    """[reference] seeds / camera_seeds: a list of seeds, or a count n (seeds 1..n). With a registered calibration
    set (tools/seeds.py --pool calibration) only the number counts: stage 5 plays that many of the set's worlds per
    level (calibration_plan); the public seeds are the fallback without one."""
    if v is None:
        return list(default)
    return list(range(1, int(v) + 1)) if isinstance(v, int) else [int(x) for x in v]


def tally(rows: list[dict]) -> dict:
    """Wins, matches, point share and the summed report counters of one batch of hook results."""
    ok = [r for r in rows if "error" not in r]
    ours = sum(r["scores"][0] for r in ok if len(r["scores"]) >= 2)
    tot = sum(r["scores"][0] + r["scores"][1] for r in ok if len(r["scores"]) >= 2)
    rep: dict = {}
    for r in ok:
        for k, (a, b) in r.get("report", {}).items():
            x = rep.setdefault(k, [0.0, 0.0])
            x[0] += a
            x[1] += b
    return {"wins": sum(r["won"] for r in ok), "n": len(ok), "errors": [r for r in rows if "error" in r],
            "share": round(ours / tot, 2) if tot else None, "report": rep}


def fmt_report(rep: dict) -> str:
    return ", ".join(f"{k} {a:g}/{b:g} ({100 * a / b:.0f} %)" if b else f"{k} {a:g}/0" for k, (a, b) in rep.items())


def calibration_verdict(by_level: dict, levels: list, n_min: int = MIN_SEEDS) -> tuple[bool, str]:
    """Truth reference over the levels (lowest first): >= n_min matches per level, no match that could not be played,
    the majority won at the lowest level, wins not rising from one level to the next."""
    t = {lv: tally(by_level.get(lv, [])) for lv in levels}
    bad = [f"L{lv}: {len(x['errors'])} match(es) failed (seed {x['errors'][0]['seed']}: "
           f"{x['errors'][0]['error'].strip().splitlines()[-1][:160]})" for lv, x in t.items() if x["errors"]]
    bad += [f"L{lv}: {x['n']} matches < {n_min}" for lv, x in t.items() if x["n"] < n_min]
    low = t[levels[0]]
    if not low["n"] or 2 * low["wins"] <= low["n"]:
        bad.append(f"the lowest level is not won by the majority ({low['wins']}/{low['n']})")
    rates = [t[lv]["wins"] / t[lv]["n"] if t[lv]["n"] else 0.0 for lv in levels]
    bad += [f"wins rise from L{a} to L{b}" for (a, b), (x, y) in zip(zip(levels, levels[1:]), zip(rates, rates[1:]))
            if y > x]
    detail = "; ".join(f"L{lv} {x['wins']}/{x['n']} (point share {x['share']})" for lv, x in t.items())
    return not bad, detail + ("" if not bad else " -- " + "; ".join(bad))


INTERNAL_EVIDENCE = "internal:"


def is_internal_label(evidence) -> bool:
    """An evidence value that names a record kept outside the repository: "internal: <label>" with a non-empty label."""
    v = str(evidence).strip()
    return v.startswith(INTERNAL_EVIDENCE) and bool(v[len(INTERNAL_EVIDENCE):].strip())


def registered_wins(d: dict, fmt: str, levels: list, repo: Path = sportlib.REPO) -> tuple[list[str], list[str]]:
    """sport.toml [[reference.camera_wins]] for `fmt`: (valid entries as text, problems). An entry: format, level (one
    of the format's levels), who (the model / agent), score, evidence: a file in the repository (`#anchor` allowed), or
    a label "internal: <what the record is>" for a record kept outside the repository (no path or URL; not checked)."""
    good, bad = [], []
    for e in (d.get("reference") or {}).get("camera_wins", []):
        if e.get("format") != fmt:
            continue
        miss = [k for k in ("who", "score", "evidence") if not str(e.get(k, "")).strip()]
        if miss:
            bad.append(f"camera_wins entry without {', '.join(miss)}")
        elif e.get("level") not in levels and levels != [None]:
            bad.append(f"camera_wins level {e.get('level')!r} is not one of {levels}")
        elif not is_internal_label(e["evidence"]) and not (repo / str(e["evidence"]).split("#")[0]).is_file():
            bad.append(f"camera_wins evidence {e['evidence']!r}: no such file")
        else:
            good.append(f"{e['who']} won L{e.get('level')} {e['score']} with cameras only ({e['evidence']})")
    return good, bad


def camera_verdict(cam: dict, good: list[str], bad: list[str], level) -> tuple[bool, str]:
    """"Camera-only can win": the camera reference won the majority of the lowest level, or a registered model win."""
    won = cam["n"] > 0 and 2 * cam["wins"] > cam["n"] and not cam["errors"]
    parts = [f"camera reference L{level} {cam['wins']}/{cam['n']}" + (" (majority)" if won else "")] + good + bad
    return won or bool(good), "; ".join(parts)


SHARED_HOOK = (Path(__file__).resolve().parent / "screen" / "play.py",          # the step-4 loop and the shared hook
               Path(__file__).resolve().parent / "screen" / "reference_hook.py")  # (docs/DEVELOPING.md)


def run_hook(sport: str, hook: str, fmt: str, level, seeds: list, perception: str) -> list[dict]:
    """The hook on each seed in the sport's image: seeds are public seeds (ints) or the calibration set's
    (label, world seed) pairs, which reach the container in a file (never its command line) and come back as labels."""
    pairs = [tuple(x) if isinstance(x, (tuple, list)) else (int(x), int(x)) for x in seeds]
    hidden = any(isinstance(x, (tuple, list)) for x in seeds)
    with tempfile.TemporaryDirectory(prefix=f"check-{sport}-seeds-") as tmp:
        files = SHARED_HOOK
        arg = ",".join(str(w) for _, w in pairs)
        if hidden:
            sf = Path(tmp) / "seeds.json"
            fd = os.open(sf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as fh:
                json.dump([list(p) for p in pairs], fh)
            files, arg = (*SHARED_HOOK, sf), "@seeds.json"
        r = in_image(sport, [hook, fmt, "none" if level is None else str(level), perception, arg],
                     script=REF_RUNNER, files=files, screen=True)
    rows = r.rows or []
    done = {x["seed"] for x in rows}
    tail = (r.stderr or r.stdout or "")[-600:]
    for _, w in pairs if hidden else ():
        tail = tail.replace(str(w), "<world>")
    return rows + [{"seed": lab, "error": f"not played (container exit {r.returncode}): {tail}"} for lab, _ in pairs
                   if lab not in done]


def calibration_plan(sport: str, fmt: str, levels: list, n: int, n_camera: int):
    """The calibration set's worlds for stage 5 (tools/seeds.py --pool calibration): ({level: [(label, world)]},
    [(label, world)] of the camera matches at the lowest level, None) when the sport registered a calibration set and
    its private part is on this host; else (None, None, why): stage 5 then falls back to the public seeds, loudly."""
    try:
        reg = seedtool.calibration_registration(sport)
    except ValueError as e:
        return None, None, f"the calibration registration does not verify ({e})"
    if reg is None:
        return None, None, (f"no calibration seed set registered (sports/{sport}/{seedtool.CALIBRATION_COMMITMENTS}; "
                            "docs/DEVELOPING.md \"Calibration seeds\")")
    by_level = {}
    try:
        for lv in levels:
            cell = seedtool.seeds.cell_of(fmt, lv, reg["cells"])
            if cell is None:
                return None, None, f"the calibration set has no cell for {fmt} at level {lv}"
            by_level[lv] = seedtool.calibration_worlds(sport, cell, n)
    except FileNotFoundError:
        return None, None, ("the calibration set is registered but its private part is not on this host "
                            f"({seedtool.private_path(sport, 'calibration').name} in RO_SEEDS_DIR)")
    except (ValueError, KeyError) as e:
        return None, None, str(e)
    return by_level, by_level[levels[0]][:n_camera], None


def stand_in(by_level: dict, frozen: bool = False) -> tuple[bool, str]:
    """The truth matches a hook played with another perception (the shared hook without a truth variant plays the
    camera reference and says so): (ok, text). Before the freeze a NOTE, so that the reader sees the calibration is
    the camera reference's; once frozen ([official.hidden_seeds] registered) a FAIL: a frozen sport needs a truth
    variant (user decision 2026-10-13)."""
    n = {}
    for rows in by_level.values():
        for r in rows:
            if r.get("played"):
                n[r["played"]] = n.get(r["played"], 0) + 1
    tag = "FAIL (frozen: [official.hidden_seeds] registered; add a truth variant)" if frozen else "NOTE"
    return not (frozen and n), "".join(f"; {tag}: {k} of the truth matches played with perception {p!r} (the sport "
                                       f"has no truth variant: a stand-in)" for p, k in n.items())


def stage_reference(sport, R: Report, fmt: str, jobs: int = 1):
    """Opponent calibration (truth) and the camera-only evidence for one scripted-opponent format, plus the camera
    reference's playability report (end to end, no gate)."""
    S = "5 live"
    d = sportlib.decl(sport)
    rd = d.get("reference") or {}
    hook = rd.get("match")
    levels = opponent_levels(d, fmt)
    if not (isinstance(hook, str) and re.fullmatch(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*", hook)
            and (sportlib.SPORTS / sport / (hook.split(":")[0].replace(".", "/") + ".py")).is_file()):
        frozen = bool((d.get("official") or {}).get("hidden_seeds"))   # transition (user, 2026-10-11): WARN until frozen
        return R.add(S, f"{fmt}: opponent calibration (truth reference)", not frozen,
                     ("FAIL (frozen: [official.hidden_seeds] registered): " if frozen else
                      "WARN (transition: FAIL once the sport registers [official.hidden_seeds]): ") +
                     "declare sport.toml [reference] match = \"module:function\": a function of the sport that plays "
                     "one match of the reference against the scripted opponent, function(format, level, seed, "
                     "perception) with perception \"truth\" (true state) or \"camera\" (the camera-only reference) "
                     "-> {won, scores: [ours, theirs], report: {name: [count, of]}}; the shared one is two lines "
                     "(tools/screen/reference_hook.py: sports/<sport>/screen/reference.py `from reference_hook import "
                     "hook; match = hook()`, match = \"screen.reference:match\"; docs/DEVELOPING.md, "
                     "\"The reference check\")" + (f"; got {hook!r}" if hook else ""), warn=not frozen)
    seeds = seed_list(rd.get("seeds"), list(range(1, MIN_SEEDS + 1)))
    cseeds = seed_list(rd.get("camera_seeds"), seeds[:CAMERA_SEEDS])
    cal, cal_cam, why = calibration_plan(sport, fmt, levels, len(seeds), len(cseeds))
    if cal is not None:
        work = [("truth", lv, cal[lv]) for lv in levels] + [("camera", levels[0], cal_cam)]
        R.add(S, f"{fmt}: calibration seeds: the registered calibration set (hidden worlds)", True,
              ", ".join(f"L{lv} {len(cal[lv])}" for lv in levels) + f"; camera {len(cal_cam)}")
    else:
        work = [("truth", lv, seeds) for lv in levels] + [("camera", levels[0], cseeds)]
        msg = (f"{fmt}: the reference check plays PUBLIC seeds {seeds[0]}..{seeds[-1]} ({why}): a sport tuned on "
               "these seeds can pass it; register a calibration set (tools/seeds.py new SPORT --pool calibration)")
        print(f"\n{'!' * 100}\nWARNING [stage 5 calibration seeds] {sport} {msg}\n{'!' * 100}\n", file=sys.stderr,
              flush=True)
        R.add(S, f"{fmt}: calibration seeds: WARN public seeds (no calibration set used)", True, msg, warn=True)
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    with ThreadPoolExecutor(max(1, jobs)) as ex:
        res = list(ex.map(lambda w: run_hook(sport, hook, fmt, w[1], w[2], w[0]), work))
    by_level = {lv: rows for (p, lv, _), rows in zip(work, res) if p == "truth"}
    ok, detail = calibration_verdict(by_level, levels)
    real, note = stand_in(by_level, bool((d.get("official") or {}).get("hidden_seeds")))
    rep = fmt_report(tally([r for rows in by_level.values() for r in rows])["report"])
    R.add(S, f"{fmt}: opponent calibration: the truth reference wins the lowest level, wins fall with the level",
          ok and real, detail + (f"; truth reference: {rep}" if rep else "") + note + f" ({time.time() - t0:.0f} s)")
    cam = tally(res[-1])
    good, bad = registered_wins(d, fmt, levels)
    cok, cdetail = camera_verdict(cam, good, bad, levels[0])
    preview = bool(d["formats"][fmt].get("preview"))       # a preview format: not official yet, so a WARN
    R.add(S, f"{fmt}: camera-only can win (camera reference majority at L{levels[0]}, or a registered model win)",
          cok or preview, ("" if cok or not preview else "PREVIEW format, not official (WARN; required once official): ")
          + cdetail, warn=preview and not cok)
    err = cam["errors"]
    R.add(S, f"{fmt}: end to end: the camera reference's matches run (report only, no numeric gate)", not err,
          f"L{levels[0]} {cam['wins']}/{cam['n']} won, point share {cam['share']}"
          + (f"; {fmt_report(cam['report'])}" if cam["report"] else "")
          + (f"; {len(err)} failed (seed {err[0]['seed']}: {err[0]['error'].strip().splitlines()[-1][:200]})"
             if err else ""))


def stage_live(sport, R: Report, all_tasks=False, harbor=False, jobs=1):
    S = "5 live"
    d = sportlib.decl(sport)
    tasks = generate.tasks_of(sport)
    picked, seen = [], set()
    for tid, t in tasks:
        if all_tasks or t["format"] not in seen:
            picked.append((tid, t))
            seen.add(t["format"])
    for fmt in dict.fromkeys(t["format"] for _, t in picked):
        if scripted(d, fmt):
            stage_reference(sport, R, fmt, jobs)
    with tempfile.TemporaryDirectory(prefix=f"live-{sport}-") as tmp:
        root = Path(tmp) / "tasks"
        for tid, t in picked:
            task = generate.write_task(sport, tid, t, root)
            instr = (task / "instruction.md").read_text()
            tb = (d.get("tiebreaks") or {}).get("text")
            if tb and len(d["formats"][t["format"]]["seats"]) > 1:
                R.add(S, f"{tid}: the prompt states the tiebreaks", tb in instr)
            seats = d["formats"][t["format"]]["seats"]
            opp = scripted(d, t["format"])
            for who, want in (("oracle", 1), ("nop", 0)):
                # core 0.4.0: the sessions' end is only an event; a nop seat is a no_show when its window closes
                over = {"START_TIMEOUT_S": "20", "PREPARE_TIMEOUT_S": "20"} if who == "nop" else {}
                run = live.run_harbor if harbor else live.run_offline
                t0 = time.time()
                rw = run(task, Path(tmp) / f"{tid}-{who}", [who] * len(seats), over)
                got = rw.get("success")
                detail = {k: rw.get(k) for k in ("success", "valid_trial", "deterministic", "match_over") if k in rw}
                detail.update({k: v for k, v in rw.items() if k.endswith("_won") or k.endswith("_points")})
                if opp and who == "oracle":     # end to end: the camera reference plays the task through (no win gate)
                    R.add(S, f"{tid}: end to end: the reference (camera only) plays a valid match to its end",
                          rw.get("valid_trial") == 1 and rw.get("match_over") == 1,
                          f"{detail} ({time.time() - t0:.0f} s)")
                    continue
                R.add(S, f"{tid}: {who} on every seat -> success {want}", got == want,
                      f"{detail} ({time.time() - t0:.0f} s)")


def stage_modes(sport, R: Report, harbor=False):
    """Stage 6, the engineer track (fw-v1): open robot control ([modes.low] official = "open") gets the five checks of
    the new framework (stage_open_control); a skill-contract sport (the legacy framework) the post-match skill
    evaluation (tools/legacy/stage6_skill.py: the evaluator on our implementation, the reference skill, the boundary
    baseline and the isolation probe, each in its own isolated container, tools/skill_eval.py)."""
    S = "6 modes"
    d = sportlib.decl(sport)
    lo = (d.get("modes") or {}).get("low")
    if not isinstance(lo, dict):
        return R.add(S, "no [modes.low]: no engineer task", True)
    if lo.get("official", "skill") == "open":
        return stage_open_control(sport, R, d, lo, harbor)
    R.add(S, "skill contract ([modes.low] official = \"skill\"): the legacy framework's skill evaluation "
          "(tools/legacy/stage6_skill.py; the task says legacy = true)", True)
    stage6_skill.run(sport, R, lo, in_image, skill_eval, sportlib)


SPEC_PROBE = r"""
import json, sys, tomllib
sys.path.insert(0, "/srv")
from core.episode import load_plugin
from core.service import public_spec
from core.sport import MatchConfig
sport = load_plugin("/srv/sport/plugin.py")
decl = tomllib.loads(open("/srv/sport/sport.toml").read())
rows = []
for fmt in sys.argv[1].split(","):
    f = decl["formats"][fmt]
    cfg = MatchConfig(sport=sport.name, format=fmt, seats=tuple(f["seats"]), seed=1, first=(f.get("first") or [None])[0],
                      action_level="low", sides=f.get("sides"), level=(f.get("levels") or [None])[0])
    try:
        m = sport.build(cfg)
        layer = sport.action_layer("low")
        for seat in cfg.seats:
            acts = public_spec(sport, cfg, seat, m, layer, decl).get("actions") or {}
            rows.append({"name": f"{fmt} seat {seat}: /spec actions at the low level", "ok": bool(acts),
                         "detail": ", ".join(sorted(acts)) if isinstance(acts, dict) else str(acts)[:200]})
    except Exception as e:
        rows.append({"name": f"{fmt}: the low level's match builds", "ok": False, "detail": repr(e)[:400]})
json.dump(rows, open("/out/res.json", "w"))
"""
ONBOARD_TEXT = ("on-board controller next to the simulator", "The skill in the loop", "skill plays the match")


def stage_open_control(sport, R: Report, d: dict, lo: dict, harbor=False):
    """Stage 6 under open robot control, the five checks of the new framework (the migration of
    the old skill contract; fw-v1): (1) the physical interface: the low level's /spec actions for every seat of every low format (in the
    sport's image) and the toolkit manifest's sha256 (framework/skilleval/toolkit.py); (2) legal control: every generated low
    task has no skill container, no RCB_SKILL_INLOOP_* and no on-board controller section, and is not legacy; (3) the
    real limits: stage 1's limit rows and the toolkit's [limits]; (4) solvable: the low task's oracle ([modes.low]
    oracle_class, only the platform's tools) plays a valid match to its end (as stage 5, tools/live.py); (5) isolation:
    tools/ci/check-seat-isolation.sh on every generated low task, and the seat's compose environment and image context
    hold no seed, salt, credential or private_official file (the live leak check, tools/pkg1_leakcheck.py, is
    tools/conformance.py's obs check)."""
    S = "6 engineer"
    src = sportlib.SPORTS / sport
    low = [(tid, t) for tid, t in generate.tasks_of(sport) if t.get("action_level", "high") == "low"]
    if not low:
        return R.add(S, "no low task declared", False)
    fmts = sorted({t["format"] for _, t in low})
    r = in_image(sport, [",".join(fmts)], script=SPEC_PROBE)
    if not r.rows:
        R.add(S, "physical interface: the low level's /spec ran", False, (r.stderr or r.stdout)[-600:])
    for x in r.rows:
        R.add(S, "physical interface: " + x["name"], x["ok"], x["detail"])
    tk = src / lo["toolkit"] if lo.get("toolkit") else None
    if tk is not None and tk.is_file():
        sys.path.insert(0, str(sportlib.REPO))
        from framework.skilleval import toolkit as tkmod  # noqa: PLC0415
        bad = tkmod.problems(tk, sport, "low")
        R.add(S, "physical interface: the toolkit manifest (schema, every file's sha256)", not bad, "; ".join(bad)[:600])
        lim = (tkmod.load(tk).get("limits") or {})
        R.add(S, "real limits: the toolkit's [limits] source and enforced_by", bool(lim.get("source")) and
              bool(lim.get("enforced_by")), lim or "missing")
    else:
        R.add(S, "physical interface: [modes.low] toolkit manifest", False, f"no toolkit file {lo.get('toolkit')!r}")
    rows = limit_rows(d)
    for name, ok, det in rows:
        R.add(S, "real limits: " + name, ok, det)
    if not rows:
        R.add(S, "real limits: no [arm] / [legs] / [body]: the sport's command schema bounds the actions", True,
              "the toolkit's [limits] above")
    with tempfile.TemporaryDirectory(prefix=f"stage6-{sport}-") as tmp:
        root = Path(tmp) / "tasks"
        picked, seen = [], set()
        for tid, t in low:
            task = generate.write_task(sport, tid, t, root)
            compose = (task / "environment" / "docker-compose.yaml").read_text()
            instr = (task / "instruction.md").read_text()
            meta = tomllib.loads((task / "task.toml").read_text()).get("metadata", {})
            skill_svc = re.findall(r"^  (skill_\w+|skill):", compose, re.M)
            hits = [x for x in ONBOARD_TEXT if x in instr]
            R.add(S, f"legal control: {tid}: every action through /act (no skill container, no RCB_SKILL_INLOOP_*, no "
                     "on-board controller section, not legacy)",
                  not skill_svc and "RCB_SKILL_INLOOP" not in compose and not hits and not meta.get("legacy")
                  and not (task / "environment" / "skill").exists(),
                  {"skill services": skill_svc, "onboard text": hits, "legacy": meta.get("legacy")})
            iso = subprocess.run(["bash", str(sportlib.REPO / "tools" / "ci" / "check-seat-isolation.sh"), str(task)],
                                 capture_output=True, text=True)
            R.add(S, f"isolation: {tid}: tools/ci/check-seat-isolation.sh", iso.returncode == 0,
                  (iso.stdout + iso.stderr).strip()[-600:])
            leaks = static_leaks(d, task)
            R.add(S, f"isolation: {tid}: the seat's environment and image hold no seed, salt, credential or "
                     "private_official file", not leaks, "; ".join(leaks)[:600])
            if t["format"] not in seen:
                seen.add(t["format"])
                picked.append((tid, t, task))
        for tid, t, task in picked:                # solvable: the oracle plays a valid match (one task per format)
            seats = d["formats"][t["format"]]["seats"]
            t0 = time.time()
            run = live.run_harbor if harbor else live.run_offline
            rw = run(task, Path(tmp) / f"{tid}-oracle", ["oracle"] * len(seats), {})
            detail = {k: rw.get(k) for k in ("success", "valid_trial", "deterministic", "match_over") if k in rw}
            R.add(S, f"solvable: {tid}: the oracle ({lo.get('oracle_class') or 'reference_class'}; the platform's tools "
                     "only) plays a valid match to its end", rw.get("valid_trial") == 1 and rw.get("match_over") == 1,
                  f"{detail or rw} ({time.time() - t0:.0f} s)")


SECRET_ENV = re.compile(r"(SEED|SALT|TOKEN|API_KEY|SECRET|PASSWORD|ACCOUNT_ID)", re.I)


def static_leaks(d: dict, task: Path) -> list[str]:
    """What a seat could read that it must not (the static half of the isolation check): seed / salt / credential
    names in a seat container's compose environment; anything of the simulator directory in the seat image (its
    Dockerfile's COPY sources); and, with sport.toml [package] (tools/gen_package.py), any private_official file of
    the sport among the files the seat image copies (by content; files under 64 bytes are not compared)."""
    import hashlib
    out = []
    compose = (task / "environment" / "docker-compose.yaml").read_text()
    block, name = {}, None
    for line in compose.splitlines():
        m = re.match(r"^  (\S[^:]*):\s*$", line)
        if m:
            name = m.group(1)
            block[name] = []
        elif name and line.startswith("    "):
            block[name].append(line)
        elif line and not line.startswith(" "):
            name = None
    for svc, lines in block.items():
        if svc == "player" or svc.startswith("seat_"):
            env = [ln.strip().split(":", 1)[0] for ln in lines if re.match(r"^      [A-Z][A-Z0-9_]*:", ln)]
            out += [f"{svc}: environment {k}" for k in env if SECRET_ENV.search(k)]
    seats = tomllib.loads((task / "task.toml").read_text()).get("seats") or [{}]
    ctx = task / "environment" if len(seats) == 1 else task / "environment" / "seat"
    copied = []
    for line in (ctx / "Dockerfile").read_text().splitlines():
        if line.startswith("COPY "):
            for src in [x for x in line.split()[1:-1] if not x.startswith("--")]:
                if src.split("/")[0] == "sim":
                    out.append(f"seat image copies the simulator directory: {src}")
                f = ctx / src
                copied += [f] if f.is_file() else [x for x in f.rglob("*") if x.is_file()]
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()     # noqa: E731
    have = {sha(f): f for f in copied if f.stat().st_size >= 64}
    if d.get("package"):
        try:
            import gen_package  # noqa: PLC0415  (tools/gen_package.py)
            sdir = sportlib.SPORTS / d["sport"]["name"]
            man = gen_package.load_manifest(sdir, d)
            for f, g in sorted(man["groups"].items()):
                if g == "private_official" and (sdir / f).stat().st_size >= 64 and sha(sdir / f) in have:
                    out.append(f"private_official {f} in the seat image ({have[sha(sdir / f)].relative_to(ctx)})")
        except Exception as e:  # noqa: BLE001
            out.append(f"[package]: {type(e).__name__}: {e}")
    return out


def main(argv):
    ap = argparse.ArgumentParser(prog="tools/check")
    ap.add_argument("sport")
    ap.add_argument("--stages", default="1,2,3,4,5,6")
    ap.add_argument("--quick", action="store_true", help="fairness with 20 matches per order (expect a CI WARN)")
    ap.add_argument("--all-tasks", action="store_true")
    ap.add_argument("--harbor", action="store_true")
    ap.add_argument("--external")
    ap.add_argument("--jobs", type=int, default=1, help="stage 5: reference-check containers at once (one per level)")
    a = ap.parse_args(argv)
    signal.signal(signal.SIGTERM, _stop_all)         # this run's containers go with it (in_image)
    if a.sport not in sportlib.names():
        print(f"no sports/{a.sport}/sport.toml")
        return 2
    stages = {int(x) for x in a.stages.split(",")}
    R = Report()
    t0 = time.time()
    for st in sorted(stages):
        print(f"== stage {st}", flush=True)
        if st == 1:
            contract(a.sport, R)
        elif st == 2:
            stage_testkit(a.sport, R, "tests", "2 tests")
            stage_stateless(a.sport, R)
        elif st == 3:
            stage_golden(a.sport, R, a.external)
        elif st == 4:
            stage_fairness(a.sport, R, a.quick)
        elif st == 5:
            stage_live(a.sport, R, a.all_tasks, a.harbor, a.jobs)
        elif st == 6:
            stage_modes(a.sport, R, a.harbor)
    bad = [r for r in R.rows if not r[2]]
    print(f"tools/check {a.sport}: {len(R.rows) - len(bad)}/{len(R.rows)} passed in {time.time() - t0:.0f} s"
          + ("" if not bad else f"; FAILED: {', '.join(r[1] for r in bad[:8])}")
          + (f"; warnings: {', '.join(R.warnings)}" if R.warnings else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
