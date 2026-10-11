#!/usr/bin/env python3
"""tools/check SPORT: every check a sport must pass before its pull request (docs/framework_zh.md §8 step ④, §9).

    tools/check SPORT [--stages 1,2,3,4,5,6] [--quick] [--all-tasks] [--harbor] [--external DIR]

  1 contract   sport.toml: schema, rule-book references and deviations, formats, modes, observation whitelist,
               tiebreaks, exploit list (each names a test that exists), players, fairness (only with a format of two or more sides), tasks; the sport's files
               (plugin, grader, tests; no module that would shadow the framework; a camera-only reference player);
               the two modes when declared ([modes.high] / [modes.low], skilleval/declare.py: skill API and contract,
               toolkit manifest and its sha256, seat files, deliverable, evaluator hooks, references, hidden cases);
               core 0.2.14: [score] (the continuous score; WARN when missing, FAIL when missing in a sport with hidden
               official seeds) and [official.hidden_seeds] = sports/<sport>/seed_commitments.json
  2 tests      the generic test suite in the sport's image (core/testkit.py: determinism + fresh-process replay,
               no draw, mirror symmetry, whitelist enforcement, observe is pure, malformed actions refused, frame
               budget of the task renderer) and the sport's exploit tests
  3 golden     the sport's golden matches replay identically in a fresh process (tools/golden.py); for a migrated
               sport also the converted legacy records of the golden-data store (--external or RO_GOLDEN_DATA)
  4 fairness   built-in players on every seat, both first orders, N seeds: the first-mover and the seat advantage
               with their 95% confidence intervals; FAIL if an interval lies entirely beyond +-5 pp, WARN if it is
               wider than +-5 pp (too few matches); N is reported
  5 live       the generated tasks (tools/generate.py, into a temporary build dir) run offline (tools/live.py):
               the reference player on every seat scores success = 1, nop on every seat scores 0 (--harbor: Harbor)
  6 modes      only with [modes.low] (docs/framework_zh.md §6.3.7, §9 robot and mode rules 4, 5, 10): the post-match
               evaluator (tools/skill_eval.py, isolated container) on our implementation (every hidden request
               feasible, the contract's request schema = the high level's act schema), on the reference skill (API
               test >= reference_min, deterministic) and on the boundary baseline (API test <= boundary_max), and
               the isolation probe (the skill reads nothing of the simulator, writes nothing, has no network)

Needs python >= 3.11 and docker. Exit 0 iff every stage run passed.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capabilities  # noqa: E402
import generate  # noqa: E402
import golden  # noqa: E402
import live  # noqa: E402
import seeds as seedtool  # noqa: E402  (tools/seeds.py: hidden official seeds; puts the repository on sys.path)
import skill_eval  # noqa: E402
import sportlib  # noqa: E402
from core import score as score_mod  # noqa: E402  (core/score.py: standard library only)

sys.path.insert(0, str(sportlib.REPO / "skilleval"))
import declare as skilleval_declare  # noqa: E402  (skilleval/declare.py: standard library only)

FRAMEWORK_NAMES = {"core", "renderers", "players", "tools", "sports", "metering", "seasons", "skilleval", "bodies",
                   "mujoco", "numpy", "PIL", "scipy", "builtins"}
CAMERA_ONLY_IMPORTS = {"numpy", "PIL", "scipy", "math", "base64", "io", "json", "os", "sys", "time", "collections",
                       "itertools", "functools", "dataclasses", "typing", "random", "statistics", "__future__"}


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
                  f"{reg['count']} seeds, sha256 {reg['sha256'][:16]}...")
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
    tb = d.get("tiebreaks", {})
    if multi:
        R.add(S, "[tiebreaks] order and text (no draws)", bool(tb.get("order")) and bool(tb.get("text")), tb.get("order"))
        R.add(S, "[tiebreaks] last resort in the prompt", tb.get("last_resort_in_prompt") is True)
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
        bad = sorted(imps - CAMERA_ONLY_IMPORTS)
        R.add(S, "reference player imports no simulator or framework (camera-only)", not bad, bad or sorted(imps))
    fa = d.get("fairness", {})
    if multi or fa:
        R.add(S, "[fairness] policy, matches, max <= 5 pp, mirror",
              fa.get("policy") and fa.get("matches_per_order", 0) >= 20 and 0 < fa.get("max_advantage_pp", 99) <= 5
              and fa.get("mirror") in ("exact", "statistical"), fa)
    else:                               # single-side formats only: no seat or first-order advantage to measure
        R.add(S, "[fairness] not needed (no format with two or more sides)", True)
    if (src / "presentation").is_dir():
        R.add(S, "presentation/ declared (spectators only unless `players`), data only, models in the manifest",
              *presentation_problems(src / "presentation"))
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
        R.add(S, "[arm] body has bodies/<body>/body.toml [limits.arm]; joints pattern with group j", ok,
              f"{arm.get('body')}: {arm.get('joints')}")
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
        R.add(S, "[legs] body in bodies LEGS with body.toml [limits.leg], [limits.walk] and [motors]", ok, name)
    bd = d.get("body")
    if bd is not None:                  # a robot of the robot library (bodies/README.md)
        R.add(S, "[body] a library robot, its attachments and control libraries exist; a test-use robot is not "
                 "published", *body_problems(bd, d))
    for name, ok, det in skilleval_declare.check(sport, d, src):
        R.add(S, name, ok, det)
    tk = d.get("tasks", [])
    R.add(S, "[[tasks]] declared and consistent", bool(tk) and all(
        t.get("format") in fm and t.get("action_level", "high") in lv and t.get("play", "program") in pl for t in tk),
        [generate.task_id(d, t) for t in tk])
    return R.ok()


def body_problems(bd: dict, d: dict) -> tuple[bool, str]:
    """sport.toml [body] against bodies/: name in the library (bodies/__init__.py BODIES), hand / other_hand in
    bodies/hands/hands.toml, controllers in bodies/control/, and a robot whose body.toml says status = "test-use" only
    in sports with publish = false."""
    root = sportlib.REPO / "bodies"
    tree = ast.parse((root / "__init__.py").read_text())
    reg = next((ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", "") == "BODIES" for t in n.targets)), ())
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
def in_image(sport: str, args: list[str], timeout=None, module: str = "core.testkit") -> subprocess.CompletedProcess:
    timeout = timeout or sportlib.stage_timeout(sport)
    with tempfile.TemporaryDirectory(prefix=f"check-{sport}-") as tmp:
        sim = sportlib.assemble_sim(sport, Path(tmp) / "sim", with_tests=True)
        out = Path(tmp) / "out"
        out.mkdir()
        cmd = ["docker", "run", "--rm", "--name", f"check-{sport}-{os.getpid()}-{int(time.time())}", "--network", "none",
               "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "MUJOCO_GL=osmesa",
               "-e", "PYOPENGL_PLATFORM=osmesa", "-v", f"{sim}:/srv:ro", "-v", f"{out}:/out", "-w", "/srv",
               sportlib.image(sport), "python3", "-m", module, *args]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        r.rows = json.loads((out / "res.json").read_text()) if (out / "res.json").exists() else []
        return r


def stage_testkit(sport, R: Report, cmd: str, stage: str, extra=()):
    r = in_image(sport, [cmd, "/srv/sport/plugin.py", "--json", "/out/res.json", *extra])
    if not r.rows:
        return R.add(stage, f"core.testkit {cmd} ran", False, (r.stderr or r.stdout)[-800:])
    for x in r.rows:
        R.add(stage, x["name"], x["ok"], x["detail"], warn=x.get("warn", False))
    return R.ok()


# ------------------------------------------------------------------------------------------------ stages 3-5
def stage_golden(sport, R: Report, external=None):
    S = "3 golden"
    res = golden.replay(sport, external)
    R.add(S, "golden cases present", bool(res), f"{len(res)} case(s)")
    for x in res:
        R.add(S, ("external " if x.get("external") else "") + x["case"], x["ok"],
              x.get("diff") or x.get("error") or f"{x.get('scores')} {x.get('winner')} k={x.get('k')}")


def stage_live(sport, R: Report, all_tasks=False, harbor=False):
    S = "5 live"
    d = sportlib.decl(sport)
    tasks = generate.tasks_of(sport)
    picked, seen = [], set()
    for tid, t in tasks:
        if all_tasks or t["format"] not in seen:
            picked.append((tid, t))
            seen.add(t["format"])
    with tempfile.TemporaryDirectory(prefix=f"live-{sport}-") as tmp:
        root = Path(tmp) / "tasks"
        for tid, t in picked:
            task = generate.write_task(sport, tid, t, root)
            instr = (task / "instruction.md").read_text()
            tb = (d.get("tiebreaks") or {}).get("text")
            if tb and len(d["formats"][t["format"]]["seats"]) > 1:
                R.add(S, f"{tid}: the prompt states the tiebreaks", tb in instr)
            seats = d["formats"][t["format"]]["seats"]
            for who, want in (("oracle", 1), ("nop", 0)):
                over = {"START_TIMEOUT_S": "20"} if who == "nop" else {}
                run = live.run_harbor if harbor else live.run_offline
                t0 = time.time()
                rw = run(task, Path(tmp) / f"{tid}-{who}", [who] * len(seats), over)
                got = rw.get("success")
                detail = {k: rw.get(k) for k in ("success", "valid_trial", "deterministic", "match_over") if k in rw}
                detail.update({k: v for k, v in rw.items() if k.endswith("_won") or k.endswith("_points")})
                R.add(S, f"{tid}: {who} on every seat -> success {want}", got == want,
                      f"{detail} ({time.time() - t0:.0f} s)")


def stage_modes(sport, R: Report):
    """Stage 6: the post-match evaluator on our implementation, the reference skill, the boundary baseline and the
    isolation probe, each in its own isolated container (tools/skill_eval.py)."""
    S = "6 modes"
    lo = (sportlib.decl(sport).get("modes") or {}).get("low")
    if not isinstance(lo, dict):
        return R.add(S, "no [modes.low]: no skill to evaluate", True)
    th = lo.get("thresholds") or {}
    rmin, bmax = th.get("reference_min", 1.0), th.get("boundary_max", 0.0)
    b9 = (sportlib.decl(sport).get("modes") or {}).get("b9_test")
    r = in_image(sport, ["/srv/sport/plugin.py", str(b9), "--json", "/out/res.json"], module="skilleval.runtest")
    R.add(S, f"B9 feasibility test {b9} (robot and mode rule 2)", bool(r.rows) and all(x["ok"] for x in r.rows),
          (r.rows[0]["detail"] if r.rows else (r.stderr or r.stdout)[-600:]))
    t = sportlib.stage_timeout(sport)                   # each evaluation container, like every in-image stage
    pr = skill_eval.run(sport, "probe", timeout=t)
    R.add(S, "isolation probe: the skill reads no simulator file or hidden request, writes nothing, has no network",
          bool(pr.get("valid")), skill_eval.summary(pr))
    for who in ("platform", "reference", "boundary"):
        r = skill_eval.run(sport, who, checks=who == "platform", timeout=t)
        rate = (r.get("api_test") or {}).get("success_rate", 0.0)
        R.add(S, f"{who}: the evaluator ran (API test + competition test)", bool(r.get("valid")), skill_eval.summary(r))
        if who == "platform":
            R.add(S, f"platform: every hidden request feasible (API test >= reference_min {rmin})", rate >= rmin, rate)
            for c in r.get("checks", []):
                R.add(S, f"platform: {c['name']}", c["ok"], "" if c["ok"] else c["detail"])
        elif who == "reference":
            R.add(S, f"reference skill (toolkit only): API test >= {rmin} (rule 4)", rate >= rmin, rate)
            R.add(S, "reference skill: deterministic (rule 10)",
                  (r.get("determinism") or {}).get("deterministic") is True, r.get("determinism"))
        else:
            R.add(S, f"boundary baseline: API test <= {bmax} (core-skill boundary, rule 5)", rate <= bmax, rate)


def main(argv):
    ap = argparse.ArgumentParser(prog="tools/check")
    ap.add_argument("sport")
    ap.add_argument("--stages", default="1,2,3,4,5,6")
    ap.add_argument("--quick", action="store_true", help="fairness with 20 matches per order (expect a CI WARN)")
    ap.add_argument("--all-tasks", action="store_true")
    ap.add_argument("--harbor", action="store_true")
    ap.add_argument("--external")
    a = ap.parse_args(argv)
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
        elif st == 3:
            stage_golden(a.sport, R, a.external)
        elif st == 4:
            stage_testkit(a.sport, R, "fairness", "4 fairness", ["--matches", "20"] if a.quick else [])
        elif st == 5:
            stage_live(a.sport, R, a.all_tasks, a.harbor)
        elif st == 6:
            stage_modes(a.sport, R)
    bad = [r for r in R.rows if not r[2]]
    print(f"tools/check {a.sport}: {len(R.rows) - len(bad)}/{len(R.rows)} passed in {time.time() - t0:.0f} s"
          + ("" if not bad else f"; FAILED: {', '.join(r[1] for r in bad[:8])}")
          + (f"; warnings: {', '.join(R.warnings)}" if R.warnings else ""))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
