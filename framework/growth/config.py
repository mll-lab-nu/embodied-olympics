"""A sport's growth re-test configuration: sports/<sport>/retest.toml (schema eo-retest/1), read here and by the
release cards (the card renders the opponents, seeds, score and the capability tree from the same file).

The file sits with the sport but never enters a match: tools/sportlib.py NOT_IN_SIM leaves it out of the simulator
directory (no task, image or source_sha changes when it is edited). Its tables:

  schema, sport, en (the sport's display name), card (the card id on the release site),
                 kind = duel | solo, status = filled | template, dir (the sport's directory under sports/ when it is
                 not `sport`: a second event of one sport directory under its own card id; its retest_metrics.py and
                 sport.toml are that directory's)
  [retest]       task (the fixed re-test task), plays_as (the seat the frozen program takes), seeds, checkpoints,
                 seat {cpus, gpus, memory_gb}, wall_min (one re-test match, for the cost table), score (what the
                 World's scores count: goals / points / rally points / event points / time), direction (solo:
                 higher | lower), dnf (solo: the ratio of a unit the program did not finish), render_miss_ok (the late
                 camera frames a re-test may have and still count, default 0.05), reference (solo: the
                 reference program's entry), units (solo: [{id, env}] fixed cases each seed runs, e.g. tracks)
  [[retest.opponent]]  duel: tier = middle | strong | strongest, id, level (the platform seat's
                 RCB_LEVEL), retest_only (a level id off the official ladder: the practice player in the platform
                 seat), available (false: the level is not in the platform seat yet; `why`), env, en
  [capabilities] primary / secondary / excluded (the card's capability contract ids), uncovered = {id: why}
  [[node]]       the capability tree: 8 nodes, layers 1-4 x 2 (1 body, 2 task basics, 3 match play, 4 beating
                 opponents), each with card = [capability ids], source = record | drill | score and its criterion:
                   record: metric (sports/<sport>/retest_metrics.py features()), op, value, games (the fraction of
                           the checkpoint's re-test matches that must meet it; default 2/3) or pool = true (the
                           metric pooled over the checkpoint's matches: num / den sums, min_n events or untested)
                   drill:  drill (a [[drill]] id), op, value (the success fraction)
                   score:  tier (an opponent tier), op, value (the mean score share / ratio)
  [[drill]]      id, en, env (the world's drill selection, e.g. {RCB_DRILL = "trial"}), cases (RCB_DRILL_CASE
                 values), seeds, success (a metric over final.json `drill.rows`), available / why
  [retest.team]  (duel only) the post-match re-test of a TEAM format (several seats per side, one program each): the
                 duel re-test above as its template, with each side's seats' frozen programs (what each seat ran at full
                 time) forming one team against the other side's: task (the team re-test task: the same seat ids as the
                 team match), en, checkpoints (default: the duel's full-time checkpoints, the kick-off
                 ones left out: "after the match"). Everything else is the duel's: seeds, score, the seat {cpus, gpus,
                 memory_gb} of EVERY replayed seat, world_cpus, wall_min, render_miss_ok, the metrics (features() for
                 each side) and the aggregation (score share, seed bootstrap, paired differences, the capability tree).
                 The opponent is the other side (opponent id = its line, tier `peer`): nodes limited to a platform tier
                 are not examined there (untested). team_view() gives that derived configuration.

Display texts: only the English ones are required (`en`, a node's `crit_en`). A table may add the same text in other
languages under the language's code (`<lang>`, `crit_<lang>`, e.g. for a translated card); every reader falls back to
English where a language's text is missing (text()).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # python 3.10
    import tomli as tomllib  # type: ignore

SCHEMA = "eo-retest/1"
REPO = Path(__file__).resolve().parents[2]
SPORTS = REPO / "sports"
TEMPLATES = SPORTS / "_retest_templates"   # sports not on main under their card id yet: the owners' templates
FIXES_ENV = "EO_GROWTH_CONFIG_DIR"         # a directory of corrected <name>.toml files (for_tree's second choice; the
#                                           operator's, outside the repository)
TIERS = ("middle", "strong", "strongest")
PEER = "peer"                       # the team re-test's opponent: the other side's frozen programs (no platform tier)
TEAM_INHERITED = ("seeds", "score", "seat", "world_cpus", "wall_min", "render_miss_ok")
LAYERS = {1: "body", 2: "task basics", 3: "match play", 4: "beating opponents"}
SOURCES = ("record", "drill", "score")
OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, "<": lambda a, b: a < b,
       "==": lambda a, b: a == b}
DEFAULT_CHECKPOINTS = {"duel": ["kickoff:1", "final:1", "final:3", "final:5", "final:last"],
                       "solo": ["kickoff:1", "final:*"]}
DEFAULT_GAMES = 2 / 3
LANG_FIELD = re.compile(r"^(?:crit_)?([a-z]{2})$")   # a display text in one language: `<lang>` or `crit_<lang>`
NOT_LANG = frozenset({"id", "op"})                    # two-letter keys that are not language codes


def text(d: dict, lang: str = "en", prefix: str = "") -> str | None:
    """A table's display text in `lang` (`<prefix><lang>`), else its English one (`<prefix>en`), else None."""
    d = d or {}
    return d.get(f"{prefix}{lang}") or d.get(f"{prefix}en")


def lang_fields(d: dict) -> dict:
    """The optional other-language display texts a table carries (`<lang>` / `crit_<lang>`, not `en` / `crit_en`)."""
    return {k: v for k, v in (d or {}).items()
            if k not in NOT_LANG and LANG_FIELD.match(k) and LANG_FIELD.match(k).group(1) != "en"}


def path_of(sport: str) -> Path:
    p = SPORTS / sport / "retest.toml"
    return p if p.is_file() else TEMPLATES / f"{sport}.toml"


def load(sport_or_path) -> dict:
    p = Path(sport_or_path)
    if not p.suffix:
        p = path_of(str(sport_or_path))
    cfg = tomllib.loads(p.read_text())
    cfg["_path"] = str(p)
    r = cfg.setdefault("retest", {})
    r.setdefault("checkpoints", DEFAULT_CHECKPOINTS.get(cfg.get("kind", "duel")))
    r.setdefault("plays_as", "A")
    r.setdefault("seat", {"cpus": 8, "gpus": 0})
    return cfg


def dir_of(cfg: dict) -> str:
    """The sport directory (under sports/) whose retest_metrics.py and sport.toml a configuration uses."""
    return cfg.get("dir") or cfg["sport"]


def find(name: str, sports: Path | None = None) -> Path | None:
    """The retest.toml of `name` under a sports/ directory (default: this tool's own): sports/<name>/retest.toml,
    sports/_retest_templates/<name>.toml, else a file whose `sport` or `card` is `name` (a release card id such as
    the card id of a second event of one sport directory); a filled file before a template. None: no such file."""
    sports = Path(sports) if sports else SPORTS
    cands = [p for p in (sports / name / "retest.toml", sports / "_retest_templates" / f"{name}.toml") if p.is_file()]
    for p in sorted(sports.glob("*/retest.toml")) + sorted((sports / "_retest_templates").glob("*.toml")):
        if p in cands:
            continue
        try:
            c = tomllib.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if name in (c.get("sport"), c.get("card")):
            cands.append(p)

    def filled(p):
        try:
            return tomllib.loads(p.read_text()).get("status", "filled") == "filled"
        except (OSError, ValueError):
            return False
    return next((p for p in cands if filled(p)), cands[0] if cands else None)


def _levels(d, out: set) -> set:
    """Every level number a sport.toml declares (any `levels` / `platform_levels` list, `level_cpus` keys)."""
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("levels", "platform_levels") and isinstance(v, list):
                out |= {x for x in v if isinstance(x, int)}
            elif k == "level_cpus" and isinstance(v, dict):
                out |= {int(x) for x in v if str(x).isdigit()}
            _levels(v, out)
    elif isinstance(d, list):
        for x in d:
            _levels(x, out)
    return out


def check_tree(cfg: dict, tree) -> list[str]:
    """Does a configuration fit the code TREE a line ran on (the re-test runs there): its re-test tasks exist under
    TREE/tasks/ and every opponent / unit level is a level TREE's sport.toml declares. An empty list: it fits."""
    if cfg.get("status", "filled") != "filled":
        return [f"{cfg.get('_path')}: status {cfg.get('status')} (not filled)"]
    tree = Path(tree)
    errs = []
    r = cfg.get("retest") or {}
    tasks = [r.get("task")] + [((r.get("team") or {}).get("task"))] + [d.get("task") for d in cfg.get("drill") or []]
    for t in [t for t in tasks if t]:
        if not (tree / "tasks" / t).is_dir():
            errs.append(f"task {t} is not in {tree}/tasks")
    st = tree / "sports" / dir_of(cfg) / "sport.toml"
    try:
        have = _levels(tomllib.loads(st.read_text()), set())
    except (OSError, ValueError):
        return errs + [f"no readable {st}"]
    wants = [(o.get("id"), o.get("level")) for o in opponents(cfg)] + \
        [(u.get("id"), u.get("level", r.get("level"))) for u in r.get("units") or []]
    for oid, lv in wants:
        if lv is not None and int(lv) not in have:
            errs.append(f"{oid}: level {lv} is not declared in {st}")
    return errs


def for_tree(name: str, tree, explicit=None, fixes=None) -> tuple[dict, list[str]]:
    """The configuration a line that ran on TREE is re-tested with: `explicit` (a path) when given, else TREE's own
    file of `name` (its levels and tasks are the ones the matches had), else a corrected file FIXES/<name>.toml (a
    directory of the operator's: --config-dir or $EO_GROWTH_CONFIG_DIR, e.g. a template whose task id a later tree
    renamed), else this tool's own sports/ file; the first that fits TREE (check_tree). Returns (cfg, notes); raises
    ValueError when none fits (the notes say why)."""
    notes = []
    fixes = fixes or os.environ.get(FIXES_ENV)
    fixed = Path(fixes) / f"{name}.toml" if fixes else None
    cands = [Path(explicit)] if explicit else [find(name, Path(tree) / "sports"),
                                               fixed if fixed and fixed.is_file() else None, find(name)]
    for p in cands:
        if p is None or not p.is_file():
            continue
        c = load(p)
        errs = check_tree(c, tree)
        if not errs:
            if notes:
                notes.append(f"using {p}")
            nf = Path(fixes) / "node_fixes.json" if fixes else None   # the operator's list: {sport: {node id: {"metric_error": why}}}
            if nf and nf.is_file():
                fx = json.loads(nf.read_text()).get(c.get("sport")) or {}
                for n in c.get("node") or []:
                    if n.get("id") in fx:
                        n.update(fx[n["id"]])
                        notes.append(f"node {n['id']}: {fx[n['id']]}")
            return c, notes
        notes.append(f"{p} does not fit {tree}: " + "; ".join(errs))
    raise ValueError(f"{name}: no retest configuration fits {tree}" + ("; " + " | ".join(notes) if notes else ""))


def all_configs() -> dict:
    out = {}
    for p in sorted(SPORTS.glob("*/retest.toml")) + sorted(TEMPLATES.glob("*.toml")):
        c = load(p)
        out.setdefault(c["sport"], c)
    return out


def team_view(cfg: dict) -> dict | None:
    """The team format's re-test configuration derived from a duel config's [retest.team] (None: the sport has none):
    a duel configuration whose retest is the duel's with the team task and checkpoints, `format` = "team", no
    platform seat (platform_cpus None) and no fixed seat to play (plays_as None: both sides are frozen programs)."""
    r = cfg.get("retest") or {}
    t = r.get("team")
    if cfg.get("kind") != "duel" or not isinstance(t, dict):
        return None
    cps = t.get("checkpoints") or [c for c in r.get("checkpoints") or DEFAULT_CHECKPOINTS["duel"]
                                   if str(c).startswith("final:")]
    rt = {k: r[k] for k in TEAM_INHERITED if k in r}
    rt.update(task=t.get("task"), checkpoints=list(cps), plays_as=None, platform_cpus=None,
              opponent=list(r.get("opponent") or []), en=t.get("en"), **lang_fields(t))
    return dict(cfg, retest=rt, format="team")


def opponents(cfg: dict, available_only: bool = True) -> list:
    ops = list((cfg.get("retest") or {}).get("opponent") or [])
    return [o for o in ops if o.get("available", True)] if available_only else ops


def check(cfg: dict) -> list[str]:
    """The file's problems (an empty list: it is complete). A template may leave criteria open (value = nan is not
    allowed in TOML: a template node without `value` is reported only when status = filled)."""
    errs = []
    filled = cfg.get("status", "filled") == "filled"
    if cfg.get("schema") != SCHEMA:
        errs.append(f"schema {cfg.get('schema')!r} != {SCHEMA}")
    kind = cfg.get("kind")
    if kind not in ("duel", "solo"):
        errs.append(f"kind {kind!r}: duel | solo")
    r = cfg.get("retest") or {}
    if filled and not r.get("task"):
        errs.append("retest.task missing")
    if not r.get("seeds"):
        errs.append("retest.seeds missing")
    if kind == "duel":
        tiers = [o.get("tier") for o in opponents(cfg, False)]
        for t in TIERS:
            if t not in tiers:
                errs.append(f"opponent tier {t} missing (write it with available = false and `why` when empty)")
        for o in opponents(cfg, False):
            if o.get("tier") not in TIERS:
                errs.append(f"opponent {o.get('id')}: tier {o.get('tier')!r}")
            if o.get("available", True) is False and not o.get("why"):
                errs.append(f"opponent {o.get('id')}: available = false needs `why`")
    elif filled and not r.get("reference"):
        errs.append("solo: retest.reference (the reference program's entry) missing")
    t = r.get("team")
    if t is not None:
        if kind != "duel" or not isinstance(t, dict):
            errs.append("retest.team: only a duel re-test is a team re-test's template")
        else:
            if filled and not t.get("task"):
                errs.append("retest.team.task missing")
            if not team_view(cfg)["retest"]["checkpoints"]:
                errs.append("retest.team: no checkpoint (the duel's full-time ones, or retest.team.checkpoints)")
            for c in t.get("checkpoints") or []:
                if str(c).partition(":")[0] not in ("final", "kickoff"):
                    errs.append(f"retest.team checkpoint {c!r}")
            if not t.get("en"):
                errs.append("retest.team: no en (the card shows it)")
    nodes = cfg.get("node") or []
    if len(nodes) != 8:
        errs.append(f"{len(nodes)} nodes (8: layers 1-4 x 2)")
    for layer in LAYERS:
        k = sum(1 for n in nodes if n.get("layer") == layer)
        if k != 2:
            errs.append(f"layer {layer}: {k} nodes (2)")
    caps = cfg.get("capabilities") or {}
    tagged = {c for n in nodes for c in n.get("card") or []}
    known = set(caps.get("primary") or []) | set(caps.get("secondary") or []) | set(caps.get("excluded") or [])
    for n in nodes:
        nid = n.get("id")
        if not n.get("card"):
            errs.append(f"node {nid}: no card capability tag")
        for c in n.get("card") or []:
            if known and c not in known:
                errs.append(f"node {nid}: capability {c} is not in the card's contract")
            if c in (caps.get("excluded") or []):
                errs.append(f"node {nid}: capability {c} is excluded from the contract")
        src = n.get("source")
        if src not in SOURCES:
            errs.append(f"node {nid}: source {src!r}")
        if filled and n.get("value") is None:
            errs.append(f"node {nid}: no pass line (value)")
        if n.get("op", ">=") not in OPS:
            errs.append(f"node {nid}: op {n.get('op')!r}")
        if src == "record" and not (n.get("metric") or (n.get("pool") and n.get("num") and n.get("den"))):
            errs.append(f"node {nid}: record node without metric (or pool = true with num / den)")
        for k in ("en", "crit_en"):
            if not n.get(k):
                errs.append(f"node {nid}: no {k} (the card shows it)")
        if src == "drill" and n.get("drill") not in {d.get("id") for d in cfg.get("drill") or []}:
            errs.append(f"node {nid}: drill {n.get('drill')!r} not declared")
        if src == "score" and kind == "duel" and n.get("tier") not in TIERS:
            errs.append(f"node {nid}: score node needs tier")
    unc = caps.get("uncovered") or {}
    for c in caps.get("primary") or []:
        if c not in tagged and c not in unc:
            errs.append(f"primary capability {c} has no node (add one, or list it in capabilities.uncovered with why)")
    for c, why in unc.items():
        if not why:
            errs.append(f"uncovered {c}: no reason")
    return errs


def card_view(cfg: dict) -> dict:
    """What a release card shows (JSON; tools/../cards render it): opponents x seeds, the score, the 8 nodes."""
    r = cfg.get("retest") or {}
    out = {"schema": "eo-retest-card/1", "sport": cfg.get("sport"), "card": cfg.get("card") or cfg.get("sport"),
           "en": cfg.get("en"), **lang_fields(cfg),
           "kind": cfg.get("kind"), "status": cfg.get("status", "filled"), "task": r.get("task"),
           "seeds": r.get("seeds"), "checkpoints": r.get("checkpoints"), "seat": r.get("seat"),
           "score": r.get("score"), "direction": r.get("direction"), "reference": r.get("reference"),
           "units": [u.get("id") for u in r.get("units") or []],
           "opponents": [{**{k: o.get(k) for k in ("tier", "id", "level", "en", "retest_only", "available", "why")},
                          **lang_fields(o)} for o in opponents(cfg, False)],
           "capabilities": cfg.get("capabilities") or {},
           "nodes": [{**{k: n.get(k) for k in ("id", "layer", "en", "card", "source", "metric", "drill", "tier",
                                               "op", "value", "games", "pool", "min_n", "crit_en")},
                      **lang_fields(n)} for n in cfg.get("node") or []],
           "drills": [{**{k: d.get(k) for k in ("id", "en", "available", "why")}, **lang_fields(d)}
                      for d in cfg.get("drill") or []]}
    if team_view(cfg) is not None:              # the team format's post-match re-test (only a sport that has one)
        out["team"] = _team_card(cfg)
    return out


def _team_card(cfg: dict) -> dict | None:
    tv = team_view(cfg)
    if tv is None:
        return None
    r = tv["retest"]
    return {"task": r.get("task"), "en": r.get("en"), **lang_fields(r), "checkpoints": r.get("checkpoints"),
            "seeds": r.get("seeds"), "score": r.get("score"), "seat": r.get("seat"), "opponent": PEER}


def dump_cards(out: Path) -> list[str]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for s, c in all_configs().items():
        (out / f"{s}.json").write_text(json.dumps(card_view(c), ensure_ascii=False, indent=1, sort_keys=True))
        names.append(s)
    return names
