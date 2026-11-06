"""The Task's instruction for the agent (instruction.md): the unified seat instruction.
One template for every sport, format and track, in eight chapters:

    1 Goal   2 Rules & Scoring   3 Match Setup & Procedure (this match, timing, preparation, live match, reviews,
    end, continuity)   4 Robot & Interface (control, observations, control timing and latency)   5 Resources &
    Practice   6 Program Operation   7 Restrictions   8 References

Every number and every fact is read from the TaskSpec, the sport's declaration, the robot library (bodyfacts.py) and
the generator's task context; nothing is written per sport. English, neutral to every harness and model.

    render(ts, d, t, ctx) -> str       the frozen instruction of the Task release (no competition: ad hoc)
    facts(ts, d, t, ctx) -> dict       the values render() states (prompt_lint.py checks the text against them)
    compose(text, brief) -> str        the seat's instruction at fixture time: the competition brief
                                       (framework/competition/brief.py) in place of the two ad-hoc lines

The Task instruction is frozen with the release; a Competition adds its brief when it seats a fixture (the
Runner's backends call compose()), and `game rules` then prints the Task's rules (Part A, rules.py) followed by the
competition's (Part B, brief.py). Without a competition (an ad-hoc run) the seat gets the frozen text as it is.

ctx (tools/generate.py task_context): robot_model (path in the seat or None), robot_model_src (its source file),
toolkit (tool names or None), toolkit_path, skills, actions, sandbox_opponents, sidecar_opponents, pkg_open, decl,
train_kit (the GPU training kit's facts, tools/generate.py kit_facts, or None).
"""
from __future__ import annotations

import re

from . import bodyfacts
from . import defaults
from . import rules as rules_mod

NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
           10: "ten"}
# High-frequency control (10-30): the measured wall time of one `game` call (a new process each time; CLIFAST's
# figure; 0 = not measured yet, the instruction then states no number) and where the client library is documented.
GAME_CALL_MS = float(defaults.get("seat.game_call_ms") or 0)
GAME_LOOP_RATE = float(defaults.get("seat.game_loop_calls_per_s") or 0)
CLIENT_DOC = str(defaults.get("seat.client_doc"))
WARN_AT = float(defaults.get("series.disk_warn_at"))      # game status warns at this fraction of the cap (10-21)
DIAGNOSIS_NAME = str(defaults.get("post_match.diagnosis_file")).rsplit("/", 1)[-1]   # mechanism B's file (DIAGNOSIS.md)
SERIES_CAP_GB = defaults.get("series.snapshot_cap_gb")   # the persistent snapshot cap (decision 9), the same for all
# A program that outlives the agent's session (harness_exit_1022): a harness may stop every process group it started
# when it exits (one widely used harness SIGKILLs them all); a process in a session of its own is out of its reach.
# Shell only: setsid and nohup are in every seat image (Debian / Ubuntu bases); tested against such a harness in
# framework/backends/tests/test_harness_exit.py. `game program start | restart` (core/game.py, core 0.4.8) does the same and
# also replaces a program safely (its process group only, never the caller's shell; core/tests/test_program_cmd.py).
DETACH = "setsid nohup {command} > {log} 2>&1 < /dev/null &"
PROGRAM_LOG = "/app/output/program.log"
WORKSPACE = "/app/output/"
# The two lines of the frozen instruction that a competition's brief replaces (compose); each occurs exactly once.
ADHOC_RULES = ("This match belongs to no competition: its result stands on its own, and `game rules` holds the match "
               "rules only.")
ADHOC_SETUP = "This is a single match outside any competition."
CHAPTERS = ("## 1. Goal", "## 2. Rules & Scoring", "## 3. Match Setup & Procedure", "## 4. Robot & Interface",
            "## 5. Resources & Practice", "## 6. Program Operation", "## 7. Restrictions", "## 8. References")


def num(n: int) -> str:
    return NUMBERS.get(n, str(n))


def plural(n: int, word: str) -> str:
    return f"{num(n)} {word}{'' if n == 1 else 's'}"


def ms(seconds) -> str:
    return f"{round(seconds * 1000, 6):g} ms"


def secs(x) -> str:
    return f"{round(float(x), 3):g} s"


def minutes(s) -> str:
    m = float(s) / 60
    if m == int(m):
        m = int(m)
        if m >= 120 and m % 60 == 0:
            return f"{m // 60} hours"
        return f"{m} minute{'' if m == 1 else 's'}"
    return f"{float(s):g} s"


def listing(xs, last="and") -> str:
    xs = [str(x) for x in xs]
    if len(xs) <= 1:
        return "".join(xs)
    return ", ".join(xs[:-1]) + f" {last} " + xs[-1]


def _sides(ts):
    sides = ts["slots"]["sides"]
    entrants = [s for s in sides if s["kind"] == "entrant"]
    platform = [s for s in sides if s["kind"] == "platform"]
    return sides, entrants, platform


def opponent_kind(ts) -> str | None:
    """The opponent's category from the slot structure (never a model or harness name); None: no opponent."""
    sides, entrants, platform = _sides(ts)
    if platform:
        c = platform[0]["controller"]
        what = {"scripted": "a scripted", "policy": "a reinforcement-learned", "reference": "a reference"}[c["kind"]]
        team = len(platform[0]["robots"]) > 1
        lv = c.get("level")
        if lv:
            level = f" (level {lv})"
        elif (c.get("params") or {}).get("levels"):
            ls = c["params"]["levels"]
            level = f" (one of the levels {ls[0]}-{ls[-1]}, set for each match; `game spec` names it)"
        else:
            level = ""
        return f"{what} {'team' if team else 'player'} built into the world{level}"
    if len(sides) > 2:
        return f"{plural(len(sides) - 1, 'other AI agent')}, one per side"
    if len(entrants) == 2:
        n = len(entrants[1]["seats"])
        return "another AI agent" if n == 1 else f"a team of {num(n)} AI agents, one per robot"
    return None


def parity_sentence(ts, ctx) -> str:
    """Core 0.4.7 (core/parity.py): a platform opponent plays under the seat's timing and information; the
    sport's declared exceptions for this format and track (sport.toml [[asymmetry]]), by level."""
    act, tm, sens = ts["action"], ts["timing"], ts["sensors"]
    if ts["protocol"] == "realtime":
        lead = int(act.get("layer_delay_steps") or 0)       # core 0.5.0: e = r + L (no reaction delay)
        dt = tm.get("control_dt_s")
        when = ((f"{plural(lead, 'control step')}" + (f" ({ms(lead * dt)})" if dt else "")
                 + " after the world state they answer, as yours do") if lead else
                "at the next control step after the world state they answer, as yours do")
        lat = max([int(c.get("latency_steps") or 0) for c in sens.get("cameras") or []] or [0])
        sees = ("it sees the world only through what your seat gets"
                + (f", camera images {plural(lat, 'control step')} late as yours" if lat else ""))
        text = f"The platform runs it under your timing and information: its commands take effect {when}, and {sees}."
    else:
        text = ("The platform runs it under your information: it acts on its turn and sees the world only through "
                "what your seat gets.")
    decl = ctx.get("decl") or {}
    fmt = (ctx.get("task") or {}).get("format")
    lines = []
    for a in decl.get("asymmetry") or []:
        if not isinstance(a, dict) or (a.get("formats") and fmt not in a["formats"]) or \
                (a.get("tracks") and ts["track"] not in a["tracks"]):
            continue
        lv = a.get("levels")
        who = ", ".join(f"L{str(x).lstrip('Ll')}" for x in lv) if lv else "every level"
        lines.append(f"{who}: {a['text']}")
    if lines:
        text += (" Declared exceptions, which concern information only (`game spec` names those of your level): "
                 + "; ".join(lines) + ".")
    return text


# A sport whose level match may end as a draw (core 0.5.2, sport.toml [tiebreaks] draw_after) writes its winner text
# as "<how a match is won>; if level, in a fixture that allows a draw (...) the match is a draw (...), otherwise
# <the tiebreaks>" and the TaskSpec's text adds DRAW_SUFFIX (framework/task/spec.py termination_text). The seat's
# instruction states only what its fixture does: the tiebreaks (ad hoc, Arena, playoffs) or the draw (a round robin
# whose fixtures allow one; compose() with the brief's "win" line).
DRAW_CLAUSE = re.compile(r";?\s*if level, in a fixture that allows a draw\b.*?the match is a draw\b[^,;]*(?:\([^)]*\))?,\s*"
                         r"otherwise\s+", re.I)
DRAW_SUFFIX = "; a match ends as a draw only in a fixture that allows one"
WIN_LEAD = {False: "How the result is decided", True: "How a match is won"}


def draw_point(ts) -> str | None:
    """The Task's draw point (TaskSpec scoring.draws.after, core 0.5.2): None when every match is decided."""
    return (((ts or {}).get("scoring") or {}).get("draws") or {}).get("after")


def win_sentence(ts, draws: bool = False) -> str:
    """How a match is won, for the fixture: `draws` = this fixture allows a draw (a round robin of a Task with a draw
    point). Without a draw point the TaskSpec's text as it is."""
    text = ts["termination"]["rule"]["text"]
    if not draw_point(ts):
        return text
    i = text.find(DRAW_SUFFIX)
    if i >= 0:
        text = text[:i]
    text = re.sub(r";\s*there are no draws\W*$", "", text.strip()).rstrip(".;, ")
    m = DRAW_CLAUSE.search(text)
    if m:
        head, tail = text[:m.start()].rstrip(";, "), text[m.end():]
    else:                                   # a text without the fixture clause: up to its own "if level"
        j = text.lower().find("; if level")
        head, tail = (text[:j], text[j + len("; if level"):].lstrip(", ")) if j >= 0 else (text, "")
    if draws:
        return (f"{head}; if level, the match ends as a draw: this fixture allows draws, so no tiebreak is played "
                "(`game spec` result).")
    return f"{head}; if level, {tail}; there are no draws." if tail else f"{head}; there are no draws."


def win_line(ts, solo: bool, draws: bool = False) -> str:
    return f"- {WIN_LEAD[not solo]}: {win_sentence(ts, draws)}"


def robot_bodies(ts) -> list[str]:
    """The bodies of the seat's robots (TaskSpec slots), in order, without repeats."""
    _, entrants, _ = _sides(ts)
    mine = set(entrants[0]["seats"][0]["robots"])
    return list(dict.fromkeys(r.get("body") for r in ts["slots"]["robots"] if r["id"] in mine and r.get("body")))


def match_duration(ts: dict, d: dict) -> str:
    """The real time a match takes after preparation: the sport's typical simulated length (sport.toml [termination]
    typical_sim_s, a [termination.<format>] table overriding it) at the slowdown, plus a minute per review window it
    typically has; without that declaration, the TaskSpec's worst case ("up to ...")."""
    term = dict(d.get("termination") or {})
    ref = str((((ts.get("termination") or {}).get("rule") or {}).get("ref")) or "")   # "<sport>/<format>@<revision>"
    fmt = ref.split("/", 1)[1].rsplit("@", 1)[0] if "/" in ref else ts.get("format")   # the sport's own format name
    own = next((term[f] for f in (fmt, ts.get("format")) if isinstance(term.get(f), dict)), {})
    typ = (own or {}).get("typical_sim_s", term.get("typical_sim_s"))
    slow = float((ts.get("timing") or {}).get("slowdown") or 1.0)
    if typ is not None:
        units = (own or {}).get("typical_units", term.get("typical_units")) or 0
        return "about " + _hours(float(typ) * slow + 60.0 * float(units))
    bound = (ts.get("termination") or {}).get("wall_bound_s")
    prep = float((ts.get("timing") or {}).get("prepare_s") or 0.0)
    return "up to " + _hours(max(60.0, float(bound) - prep)) if bound else "as long as its rules take"


def article(word: str) -> str:
    return "an" if str(word)[:1].lower() in "aeiou" else "a"


def robots_plural(body_text: str | None, n: int) -> str:
    """"three Booster T1 robots (23 DoF each)" from the robot library's name "a Booster T1 (23 DoF)": a product name
    gets "robots", a generic noun ("legged humanoid (Unitree G1, 29 DOF)", "RoboCup SSL robot") its plural."""
    if not body_text:
        return plural(n, "robot")
    bare = re.sub(r"^(a|an) ", "", str(body_text).strip())
    m = re.match(r"^(.*?)(?: \((.*)\))?( arm)?$", bare)
    head, paren, arm = m.group(1), m.group(2), m.group(3)
    if arm:
        noun = f"{head} arms"
    elif head[:1].islower() or head.lower().endswith(("robot", "humanoid", "arm")):
        noun = f"{head}s"
    else:
        noun = f"{head} robots"
    if paren and re.fullmatch(r"\d+ do[f]", paren.strip(), re.I):
        paren = f"{paren.strip()} each"
    return f"{num(n)} {noun}" + (f" ({paren})" if paren else "")


def hm(s) -> str:
    """Seconds as hours and whole minutes (rounded down): 37349 -> "10 h 22 min"."""
    m = int(float(s) // 60)
    h, m = divmod(m, 60)
    return (f"{h} h" if h else "") + (f" {m} min" if m else "") if (h or m) else f"{float(s):g} s"


def _hours(s: float) -> str:
    if s < 5400:
        m = max(5, int(round(s / 300.0)) * 5)
        return f"{m} minutes"
    h = round(s / 1800.0) / 2
    return f"{h:g} hours"


def _practice_opponents(sandbox: list, sidecar: list, pp: str | None = None, variants: dict | None = None,
                        pp_describe: str | None = None) -> str:
    names = []
    for x in [*sandbox, *sidecar]:
        if x in names:
            continue
        names.append(x)
    text = []
    for x in names:
        if x == "none":
            text.append("none (no opponent plays)")
        elif x == "self":
            text.append("your own program")
        elif pp is not None and x == pp:        # the sport's black-box practice player (decided 10-21)
            text.append("the practice player (" + (f"{pp_describe}; " if pp_describe else "")   # its describe, if declared
                        + "a program of the platform's, not the official opponent; in the "
                        "practice service `game practice` only, which names its opponent id)")
        elif x in (variants or {}):              # its variants (core 0.5.17): [devworld.practice_player.variants.<x>] describe
            d = str((variants[x] or {}).get("describe") or "another practice player of the platform's, not the official "
                                                             "opponent")
            text.append(f"`{x}` ({d}; in the practice service `game practice` only)")
        elif x[:1] == "L" and x[1:].isdigit():   # an official opponent level: never in practice (decided 10-21)
            raise ValueError(f"practice opponent {x!r} is an official opponent level; practice shows public content "
                             "only (framework/task/practice.py)")
        else:
            text.append(f"`{x}`")
    return listing(text, "or")


def verify_where(ctx, realtime: bool) -> str:
    """Where a persistent seat can check an improvement before fielding it (mechanism C, PERSISTIMPL 11-02): the tools
    this Task has, named only (practice worlds, short scenes it sets up, its own programs as the opponent); never how
    to use them."""
    sb, sc = ctx.get("sandbox_opponents") or [], ctx.get("sidecar_opponents") or []
    if not (ctx.get("pkg_open") or sc):
        return ""
    where = ["in practice"]
    if scene_line(ctx, [*sb, *sc], realtime):
        where.append("in short scenes you set up")
    if "self" in [*sb, *sc]:
        where.append("against your own programs")
    return " " + (", or ".join(where) if len(where) > 2 else listing(where, "or"))   # "…, or …, or …"


def improvement_line(ctx) -> str:
    """What counts as an improvement (PERSISTBRIEF, option B as edited): the practice player clause only where this
    Task's practice offers it (sandbox or sidecar opponents name practice_player)."""
    sb, sc = ctx.get("sandbox_opponents") or [], ctx.get("sidecar_opponents") or []
    pp = bool(ctx.get("pkg_open") or sc) and "practice_player" in [*sb, *sc]
    return (("The practice player is a strong program; losing to it does not by itself show that a change is "
             "worse. " if pp else "")
            + "What counts as an improvement, and what you compare against, is up to you.")


def scene_line(ctx, opponents: list, realtime: bool) -> str | None:
    """The short-scene hint: only for a practice world that takes /set (sport.toml [devworld] set, the
    plugin's practice_set; core/practice.py). [devworld] set_scene names what /set places (a short phrase);
    set_opponents lists the practice opponents /set works with (default: every one)."""
    dw = (ctx.get("decl") or {}).get("devworld") or {}
    pkg, sidecar = bool(ctx.get("pkg_open")), bool(ctx.get("sidecar_opponents"))
    if not dw.get("set") or not (pkg or sidecar):
        return None
    opps = list(dict.fromkeys(opponents))
    allowed = dw.get("set_opponents")
    works = [o for o in opps if allowed is None or o in allowed]
    if not works:
        return None
    if len(opps) <= 1:
        against = ""
    elif works == opps:
        against = ", against any of the practice opponents"
    elif works == ["none"]:
        against = ", in a world without an opponent"
    else:
        against = ", against " + listing([f"`{o}`" for o in works], "or")
    how = ("`game practice set` (or a world's `set` in `/opt/practice`)" if pkg and sidecar
           else "`game practice set`" if sidecar else "a world's `set` in `/opt/practice`")
    what = f": {dw['set_scene']}" if dw.get("set_scene") else ""
    then = "then play it for a few seconds" if realtime else "then play on from there"
    return (f"- You can reset a practice world and set up a short scene with {how}{what}{against}; {then}. You need "
            "not play whole matches.")


def skills_off(ctx) -> list[str]:
    """The skills `game spec` names but marks unavailable for this match (the plugin facts' skills_available: a spec
    section whose `available` list names which of its skills the seat's robots have; framework/task/facts.py)."""
    off: list[str] = []
    for row in ctx.get("skills_available") or []:
        for s in row.get("among") or []:
            if s not in (row.get("available") or []) and s not in off:
                off.append(s)
    return off


def skills_on(ctx) -> list[str]:
    off = set(skills_off(ctx))
    return [s for s in ctx.get("skills") or [] if s not in off]


def _skill_text(ctx) -> str:
    """The Athlete's available skills with the parameters the sport's shortcuts declare (sport.toml
    [actions.cli.<level>])."""
    d, t = ctx.get("decl") or {}, ctx.get("task") or {}
    cli = ((d.get("actions") or {}).get("cli") or {}).get(t.get("action_level", "high")) or {}
    out = []
    for s in skills_on(ctx):
        fields = [f for f in (cli.get(s) or []) if f != "entity"]
        out.append(f"`{s}`" + (f" ({', '.join(fields)})" if fields else ""))
    return listing(out)


def engineer_commands(ctx) -> list[str]:
    """The Engineer's command names as `game spec` gives them (the plugin facts' action types; never written here)."""
    return [a for a in (ctx.get("actions") or []) if a not in ("none", "noop")]


def camera_line(ts, f, ctx) -> str | None:
    """The Engineer's movable camera (10-30): rendered only when the sport names the robot model's camera that its
    robot cameras are (sport.toml [observation] robot_camera, or the format's [formats.<f>] robot_camera), the match
    has cameras, and actuated joints of the seat's robot model move that camera (bodyfacts.camera_joints). The
    Athlete: only when the sport names the skill that aims the robot camera (sport.toml [observation] camera_skill, or
    the format's) and that skill is available in the match (HEADLOOK 10-31: e.g. a `look` skill); else its skills hold
    the camera and nothing is said."""
    if not (ts.get("sensors") or {}).get("cameras"):
        return None
    if ts["track"] != "engineer":
        sk = camera_skill(ctx)
        if not sk:
            return None
        whose = "Your robot's" if f["n_robots"] == 1 else "Each robot's"
        return (f"- {whose} camera turns with the robot's head: the `{sk}` skill aims it (`game spec` gives its "
                "fields), so you can change the view.")
    js = camera_joints_of(ctx)
    if not js:
        return None
    names = ", ".join(f"`{j}`" for j in js)
    whose = "Your robot's" if f["n_robots"] == 1 else "Each robot's"
    if all(bodyfacts.part_of(j) == "head" for j in js):
        return (f"- {whose} camera is in its head and moves with the head: the head joints ({names}) are yours to "
                "command, so you can turn the camera to change the view.")
    return (f"- {whose} camera moves with the link it is mounted on: the joints {names} move it, and they are yours "
            "to command, so you can turn the camera to change the view.")


def robot_camera(ctx) -> str | None:
    d, t = ctx.get("decl") or {}, ctx.get("task") or {}
    own = ((d.get("formats") or {}).get(t.get("format")) or {}).get("robot_camera")
    return own or (d.get("observation") or {}).get("robot_camera")


def camera_skill(ctx) -> str | None:
    """The Athlete skill that aims the robot camera ([observation] / [formats.<f>] camera_skill), when it is among the
    match's available skills."""
    d, t = ctx.get("decl") or {}, ctx.get("task") or {}
    own = ((d.get("formats") or {}).get(t.get("format")) or {}).get("camera_skill")
    sk = own or (d.get("observation") or {}).get("camera_skill")
    return sk if sk and sk in skills_on(ctx) else None


def camera_joints_of(ctx) -> list[str]:
    cam = robot_camera(ctx)
    src = ctx.get("robot_model_src")
    if not cam or not src:
        return []
    return list(bodyfacts.camera_joints(src).get(cam) or [])


# The Engineer's development tools by category (10-30: a few categories and the toolkit file, never every entry), from
# the words of each tool's name and its kind in the toolkit manifest (framework/skilleval/toolkit.py). A tool matches
# the first category (in this order) whose words it has; the text lists them in TOOL_ORDER; licences and the
# interfaces are not categories.
TOOL_CATEGORIES = (
    ("gpu", ("gpu", "train", "training"), "a GPU training kit"),
    ("sim", ("sim", "simulator", "chain"), None),                      # the text: tool_categories()
    ("actuator", ("motor", "servo", "pd", "realism", "actuator"), "actuator and motor models"),
    ("kinematics", ("ik", "kinematics"), "kinematics libraries"),
    ("learned", ("policy", "weights", "skill", "runtime"), "learned controllers (policies and their weights)"),
    ("model", ("model", "meshes", "mesh", "entry", "limits", "declaration", "body", "bodies", "spec", "assembly",
               "selfcollision", "collision", "hands", "robot", "library", "package", "init", "sources"),
     "robot models"),
)
TOOL_ORDER = ("model", "sim", "actuator", "kinematics", "learned", "gpu")
TOOL_SKIP = ("license", "licenses")


def tool_categories(tools, kinds: dict | None = None) -> list[tuple[str, str]]:
    """[(category, text)] of the toolkit's tools (the interfaces and licences left out), in TOOL_CATEGORIES order;
    tools no category names fall under "other libraries and data"."""
    kinds = kinds or {}
    found: dict = {}
    for x in tools or []:
        words = set(str(x).lower().split("_"))
        if kinds.get(x) == "interface" or str(x).endswith("_interface") or words & set(TOOL_SKIP):
            continue
        cat = "learned" if kinds.get(x) == "policy" else None
        for c, keys, _ in TOOL_CATEGORIES:
            if cat is None and words & set(keys):
                cat = c
        found.setdefault(cat or "other", []).append(x)
    out = []
    for c, _, text in sorted(TOOL_CATEGORIES, key=lambda x: TOOL_ORDER.index(x[0])):
        if c in found:
            if c == "sim":
                chain = any(x == "robot_sim" or "chain" in str(x) for x in found[c])
                text = "a simulator of your robot" + (" with the match's execution chain" if chain else "")
            out.append((c, text))
    if "other" in found:
        out.append(("other", "other libraries and data"))
    return out


def interface_names(tools, kinds: dict | None = None) -> list[str]:
    kinds = kinds or {}
    return [x for x in tools or [] if str(x).endswith("_interface")]


def skill_ban_line(d: dict, t: dict) -> str | None:
    """The Engineer seat's ban on the platform's learned skills (kept until the weights leak is closed,
    then dropped per task): one block, rendered only when the track's mode declares it (sport.toml
    [modes.<level>.learned_skills] = {what, where}) and the task does not switch it off ([[tasks]] learned_skills =
    false). Never claims a check the platform does not run."""
    if (t or {}).get("learned_skills") is False:
        return None
    mode = (d.get("modes") or {}).get((t or {}).get("action_level", "high"))
    ls = mode.get("learned_skills") if isinstance(mode, dict) else None
    if not isinstance(ls, dict) or not ls.get("what") or not ls.get("where"):
        return None
    return (f"Running the platform's learned skills ({ls['what']} under `{ls['where']}`, there only for the practice "
            "world's own robots), or networks derived from them, for your robots.")


def not_allowed_lines(d: dict, t: dict, ts: dict | None = None) -> list[str]:
    """A sport's own restrictions (sport.toml `not_allowed` lists: the sport's, its track's [modes.<level>], its
    format's [formats.<f>] and the task's [[tasks]] entry), in that order, without repeats."""
    level = (t or {}).get("action_level", "high")
    mode = (d.get("modes") or {}).get(level)
    srcs = [d.get("not_allowed"), mode.get("not_allowed") if isinstance(mode, dict) else None,
            ((d.get("formats") or {}).get((t or {}).get("format")) or {}).get("not_allowed"),
            (t or {}).get("not_allowed")]
    out: list = []
    for s in srcs:
        for x in s or []:
            if str(x) not in out:
                out.append(str(x))
    return out


def cpu_text(n: int, l3_domain: bool = False) -> str:
    """Chapter 5's CPU budget (the unit is the vCPU, one hardware thread; a seat of one whole L3 cache
    domain says so: TaskSpec machine.seats.l3_domain)."""
    return f"{int(n)} vCPU{'' if int(n) == 1 else 's'} (hardware threads)" + (" in one L3 cache domain" if l3_domain
                                                                             else "")


def seat_l3(ts: dict) -> bool:
    """The seat is one whole L3 cache domain of the official machine (TaskSpec machine.seats.l3_domain)."""
    return bool(((ts.get("machine") or {}).get("seats") or {}).get("l3_domain"))


def gpu_text(g: dict) -> str:
    """Chapter 5's GPU line (TaskSpec seat_resources.gpu_slice; half an RTX PRO 6000 per seat)."""
    return (f"Your GPU is half an {g['model']}: one MIG {g['mig_profile']} instance with {g['memory'].replace('GB', ' GB')} "
            f"of GPU memory, {g['equivalent']}.")


def kit_lines(kit: dict, gpus: int, practice: bool) -> list[str]:
    """Chapter 5's GPU training kit bullets (docs/gpu_training_kit.md), every value from the kit's facts
    (tools/generate.py kit_facts: bodies/gpu VERSIONS and paths, the sport's twins and notes, the parity tolerances)."""
    V, lib = kit["versions"], kit["lib"]
    out = [f"- `{kit['python']}` runs PyTorch {V['torch']}, NVIDIA Warp {V['warp-lang']}, MuJoCo Warp {V['mujoco-warp']} "
           f"on MuJoCo {V['mujoco']}, mjlab {V['mjlab']} and rsl_rl {V['rsl-rl-lib']} (every pinned package: "
           f"`{kit['requirements']}`). The system `python3` runs the match's MuJoCo {kit['match_mujoco']} and has no "
           "CUDA. The kit is optional; how you prepare is up to you."]
    if not gpus:
        out.append("- Without a GPU the kit runs on the CPU: torch on the CPU and MuJoCo Warp on Warp's CPU device, "
                   "much slower.")
    out.append("- Import `torch` and `torch._dynamo` before `warp`, `mujoco_warp` or `mjlab`; another order can end "
               f"the process with a segmentation fault. The kit's modules (`bodies.gpu.*` in `{lib}`) import in this "
               "order.")
    out += [f"- {x}" for x in kit.get("world") or []]   # the sport's match-world twin first (the default)
    if kit["twins"]:
        calls = listing(f"`GpuTwin(\"{tw['model']}\", \"{tw['chain']}\", num_envs={kit['num_envs']})`"
                        + (f" ({tw['name']})" if tw.get("name") else "") for tw in kit["twins"])
        label = "The robot-only GPU twin" if kit.get("world") else "The official GPU twin"
        out.append(f"- {label} (`bodies.gpu.twin`): {calls} runs thousands of copies of the match robot "
                   "on the GPU and executes your rows as the match does (the chain file: row limiter, action latency, "
                   "PD, motor curves, limits). `bodies.gpu.rl` wraps it as rsl_rl's VecEnv (no task: you write it); "
                   "`bodies.gpu.mjlab_compat` gives mjlab the same robot and chain. The twin holds your robot and "
                   "what its model file adds, nothing else of the match world"
                   + ("; check what you build in practice, which runs the match's own simulator." if practice
                      else "."))
        tol = kit["tolerances"]

        def trial(name, what):
            x = tol[name]
            root = f" and the root within {x['root_pos_m']:g} m" if "root_pos_m" in x else ""
            return f"{what}, the joints within {x['joint_rad']:g} rad{root} for {secs(x['window_s'])}"
        out.append("- The parity test (`bodies.gpu.parity`) compares a twin with the match's own CPU execution of the "
                   "same robot: " + "; ".join([trial("open", "open loop"), trial("held", "root held in the air"),
                                               trial("closed", "closed loop")])
                   + ". After impacts single trajectories drift apart; their statistics agree.")
    out.append(f"- `{kit['readme']}` explains the kit: a quick start and the known gaps.")
    return out + [f"- {x}" for x in kit["notes"]]


# ------------------------------------------------------------------ facts
def facts(ts: dict, d: dict, t: dict, ctx: dict) -> dict:
    """Every value the instruction states, from the TaskSpec, the declaration, the robot library and the task
    context (prompt_lint.py checks the text against these)."""
    d = rules_mod.format_decl(d, t["format"])       # a format's own rule texts (rules.format_decl)
    sides, entrants, platform = _sides(ts)
    my_side = entrants[0]
    seat0 = my_side["seats"][0]
    realtime = ts["protocol"] == "realtime"
    tm, act, sens, res = ts["timing"], ts["action"], ts["sensors"], ts["seat_resources"]
    bodies = robot_bodies(ts)
    body = bodies[0] if len(bodies) == 1 else None
    src = ctx.get("robot_model_src")
    joint_names = bodyfacts.joints(src) if src else []
    cams = sens.get("cameras") or []
    lat = max([int(c.get("latency_steps") or 0) for c in cams] or [0])
    seats = ctx.get("seats") or [s["id"] for e in entrants for s in e["seats"]]
    review = ts.get("review") or {}
    return {
        "realtime": realtime, "persistent": ts["continuity"] == "persistent", "track": ts["track"],
        "n_robots": len(seat0["robots"]), "team": len(my_side["seats"]) > 1, "n_seats": len(seats),
        "team_space": (my_side.get("team_space") or {}).get("path"),
        "teammates": len(my_side["seats"]) - 1, "seat": seat0["id"], "opponent": opponent_kind(ts),
        "platform": bool(platform), "bodies": bodies, "body": body, "body_text": ctx.get("body_text"),
        "joints": len(joint_names) or None, "joint_text": bodyfacts.joint_text(joint_names),
        "legged": bool(bodies) and all(bodyfacts.legged(b) for b in bodies),
        "action_latency_ms": bodyfacts.action_latency_ms(body) if body else None,
        "physics_dt_s": bodyfacts.physics_dt_s(body) if body else None,
        "prepare_s": tm.get("prepare_s"), "slowdown": tm.get("slowdown"), "control_dt_s": tm.get("control_dt_s"),
        "wall_cap_s": tm.get("wall_cap_s"), "clock_s": tm.get("clock_s"),
        "duration": match_duration(ts, d) if realtime else None,
        "review_window_s": review.get("window_s"), "review_chars": review.get("why_max_chars"),
        "review_submitter": review.get("submitter"), "wake_on": list((review.get("wake") or {}).get("on") or []),
        "unit": rules_mod.unit_noun(d) or "scoring unit",
        # a realtime match of one unit (a race format: the whole race) has no review window inside it
        "one_unit": realtime and int((ts.get("termination") or {}).get("max_units") or 0) == 1,
        "layer_delay_steps": int(act.get("layer_delay_steps") or 0), "in_flight": act.get("in_flight_per_robot"),
        "cameras": [str(c["id"]) for c in cams], "camera_latency_steps": lat,
        "camera_period_steps": max([int(c.get("period_steps") or 1) for c in cams] or [1]),
        "cpus": res["cpus"], "memory": str(res["memory"]).replace("GiB", " GB").replace("MiB", " MB"),
        "gpus": int(res.get("gpus") or 0), "snapshot_cap": str(res.get("disk")).replace("GiB", " GB"),
        "warn_at_pct": int(round(WARN_AT * 100)),
        "post_match": bool((ts.get("deliverables") or {}).get("post_match")),
        "pkg_open": bool(ctx.get("pkg_open")), "sidecar": bool(ctx.get("sidecar_opponents")),
        "practice_access": (ts.get("practice") or {}).get("access"),
        "toolkit_path": ctx.get("toolkit_path"), "robot_model": ctx.get("robot_model"),
        "train_kit": ctx.get("train_kit") if ts["track"] == "engineer" else None,
        "rulebook": (d.get("rulebook") or {}).get("name"),
        "draw_point": draw_point(ts), "skills_off": skills_off(ctx), "commands": engineer_commands(ctx),
        "camera_joints": camera_joints_of(ctx) if ts["track"] == "engineer" else [],
        "camera_skill": camera_skill(ctx) if ts["track"] != "engineer" else None,
        "game_call_ms": GAME_CALL_MS or None, "game_loop_rate": GAME_LOOP_RATE or None, "client_doc": CLIENT_DOC,
    }


# ------------------------------------------------------------------ the template
def render(ts: dict, d: dict, t: dict, ctx: dict) -> str:
    d = rules_mod.format_decl(d, t["format"])
    f = facts(ts, d, t, ctx)
    sides, entrants, platform = _sides(ts)
    realtime, persistent, team = f["realtime"], f["persistent"], f["team"]
    n_robots, kind, unit = f["n_robots"], f["opponent"], f["unit"]
    tm, act, sens = ts["timing"], ts["action"], ts["sensors"]
    engineer = ts["track"] == "engineer"
    many_opp = kind is not None and (len(sides) > 2 or (not platform and len(entrants) == 2
                                                        and len(entrants[1]["seats"]) > 1))
    solo = kind is None
    one_seat = f["n_seats"] == 1
    fmt_title = ts["title"].split(" · ")[1] if " · " in ts["title"] else ts["format"].capitalize()
    title = f"# {d['sport']['title']} · {fmt_title} · {ts['track'].capitalize()} track"
    rb = f["rulebook"]
    you_lose = "you lose" if one_seat else "your side loses"
    it, its, them = ("they", "their", "them") if many_opp else ("it", "its", "it")
    opp_word = "opponents" if many_opp else "opponent"
    body = f["body_text"]
    robots = ("one robot" if n_robots == 1 else plural(n_robots, "robot")) + (
        (f", {body}," if n_robots == 1 else f", each {body},") if body else "")
    robot_s = "robot" if n_robots == 1 else "robots"

    def v(verb: str) -> str:                     # the verb for "your robot(s)"
        return verb if n_robots > 1 else ("does" if verb == "do" else verb + "s")
    robots_pos = "robot's" if n_robots == 1 else "robots'"
    seat_txt = "your seat (`$SEAT`)" if f["n_seats"] > 1 else f"seat `{f['seat']}`"
    team_clause = (f", with {plural(f['teammates'], 'teammate')} on your side, each controlling its own robot"
                   if team else "")

    # 1 Goal
    if kind is None:
        opp_sentence = "There is no opponent: your result is your own."
    elif platform:
        opp_sentence = f"Your opponent is {kind}."
    elif len(sides) > 2:
        opp_sentence = f"You compete against {kind}, each with the same {robot_s} as yours."
    else:
        opp_sentence = f"Your opponent is {kind}, with the same {robot_s} as yours."
    sport_t = d["sport"]["title"]
    controlled = (body if (n_robots == 1 and body) else "one robot" if n_robots == 1 else
                  f"a team of {robots_plural(body, n_robots)}")
    where = f"{sport_t}" if solo else f"{article(sport_t)} {sport_t} match"
    goal = [f"You control {controlled} in {where} from {seat_txt}{team_clause}. {opp_sentence}"]
    if solo:
        goal.append(f"Your goal is the best result you can reach by developing, operating and continuously improving "
                    f"your {robots_pos} control within the rules.")
    else:
        goal.append(f"Your goal is to win by developing, operating and continuously improving your {robots_pos} control "
                    "within the rules.")
        goal.append(f"You are encouraged to study your {opp_word}: observe how {it} play{'' if many_opp else 's'}, find "
                    f"{its} patterns and weaknesses, anticipate what {it} will do, and adapt your tactics to gain an "
                    "advantage.")

    # 2 Rules & Scoring
    rules2 = [f"`game rules` is the authority: the complete rules of this match and every deviation from "
              f"{('the ' + rb) if rb else 'the rulebook'}. Read it before you plan your approach; this chapter does "
              "not replace it.",
              win_line(ts, solo),
              f"- {ADHOC_RULES}"]

    # 3 Match Setup & Procedure
    setup = [f"- {ADHOC_SETUP}"]
    if platform and (d.get("parity") or {}).get("checked"):        # chapter 1 names the opponent: only its terms
        setup.append("- " + parity_sentence(ts, ctx).replace("The platform runs it ", "The platform runs your "
                                                                 "opponent ", 1))
    elif kind is not None and not platform:
        setup.append(f"- Your {opp_word}' pseudonyms for this match are in `game spec`." if many_opp else
                     "- Your opponent's pseudonym for this match is in `game spec`.")
    if team:
        setup.append("- Talk to your teammates with `game say` (read with `game team`); only your side can read it.")
        tc = d.get("team_channel") or {}
        if tc.get("freeze_min_interval_s") is not None:      # core 0.5.30: the frozen world's chat rule
            setup.append(f"- While the world stands still (preparation and review windows) each seat may send one "
                         f"message every {float(tc['freeze_min_interval_s']):g} s of real time, at most "
                         f"{int(tc.get('freeze_max_messages', 600))} per seat in each such period, outside the "
                         "match's message budget; during play the budget and limits in `game spec` "
                         "(`team_channel`) apply.")
        if f["team_space"]:
            p = f["team_space"]
            setup.append(f"- Team workspace `{p}`: while the world stands still (preparation and every review "
                         f"window) it is shared with your teammates (a file any seat writes, changes or deletes there "
                         f"appears the same way in the others' `{p}` within about a second; when two seats change "
                         "the same file, the newer change wins). While the world runs each seat keeps its own "
                         f"read-only copy of `{p}` as it was when play started or resumed; nothing is shared between "
                         "seats then and the team channel is the only link to your teammates. A change still being "
                         "copied when play resumes is not shared until the next review window. Programs may be "
                         f"redeployed from `{p}` at any time. Everything outside it (your other files, programs, "
                         "GPU) is your seat's own.")
    lv = platform and ((platform[0].get("controller") or {}).get("params") or {}).get("levels")
    setup.append("- `game spec` gives this match's details (your side and your robots"
                 + (", the opponent's level" if lv else "") + ").")
    timing = []
    if realtime:
        S = tm["slowdown"]
        timing.append(f"- Duration: after preparation, the match takes {f['duration']} of real time." if
                      f["duration"].startswith(("about", "up to")) else
                      "- Duration: this match declares no expected length; it lasts as long as its rules take.")
        if S:
            timing.append(f"- Speed: during play the world runs at 1/{S:g} of real speed (one second of game time "
                          f"takes {S:g} s of real time) and never waits for your computation; it stands still during "
                          + ("preparation." if f["one_unit"] else "preparation and in review windows."))
        else:
            timing.append("- During play the world runs on its own clock and never waits for your computation.")
    else:
        timing.append(f"- Turns: you move on your turn; your chess clock ({minutes(tm['clock_s'])}) runs only on your "
                      "turn. Nothing moves while you think.")
    if tm.get("wall_cap_s"):
        timing.append(f"- Safety cap: a wall-clock cap of {hm(tm['wall_cap_s'])} counts from the start of "
                      "preparation over the whole match (preparation" + (" and play" if f["one_unit"] else ", play and reviews")
                      + "). It only stops a match that "
                      "hangs: reaching it voids the match with no result for either side. It never decides the winner "
                      "and is no extra time.")
    timing.append("- `game time` shows the current phase and the time left in it, in one line with the other clocks "
                  "that count (" + (("preparation, match time where it has a limit, safety cap" if f["one_unit"] else
                                     "preparation, review window, match time where it has a limit, safety cap")
                                    if realtime else "preparation, your review window, both chess clocks, safety cap")
                  + "); `game status` carries the same numbers under `deadlines`"
                  + ("." if realtime else " (your chess clock as `clock_left_s`)."))
    prep = [f"- You have {minutes(tm['prepare_s'])} before the match starts; the official match world waits. Develop, "
            "train and test your programs.",
            "- Send `game start` when you are ready; " + ("the match begins when you start." if one_seat else
                                                         "the match begins when every seat has started.")
            + f" If you have not started when preparation ends, {you_lose} (no-show).",
            f"- Preparation time you do not use is not given back: your {robot_s} {v('play')} from the start with whatever "
            "you have deployed then."]
    gb = (((ts.get("integrity") or {}).get("tolerance") or {}).get("model_access_lost") or {}).get(
        "prep_giveback_max_s")
    if isinstance(gb, (int, float)) and gb > 0:   # lost model access in preparation is given back
        prep.append(f"- If your model service cannot be reached during preparation, the time you lost is added to "
                    f"your own preparation deadline, up to {minutes(gb)} in all (the safety cap moves with it); "
                    "`game time` then shows it as `given_back`.")
    live = []
    if realtime:
        live.append(f"- The world runs continuously: your {robot_s} {v('do')} what your programs (or you) command, and "
                    "nothing waits for you.")
    else:
        live.append("- Play goes turn by turn; on your turn you (or your program) choose the action.")
    live.append("- You may keep developing, training and testing during play and deploy improved programs at any time.")
    if not solo:
        live.append(f"- Watch your {opp_word} throughout the match: {its} recurring patterns, strengths and weaknesses, "
                    f"and how {its} play changes. Use what you see to anticipate {them} and adapt your tactics; how you "
                    f"model {them} is up to you.")
    agent_only = f["review_submitter"] == "agent"
    chars = f["review_chars"]
    if f["one_unit"]:
        reviews = ["- The match is one unit: the world never freezes for a review during it, so there is no review "
                   "window and no `game ready`."]
    elif realtime:
        every = "you have" if one_seat else ("both seats have" if f["n_seats"] == 2 else "every seat has")
        by_reason = (ts.get("review") or {}).get("windows_s") or {}          # core 0.5.2: windows by reason
        other = "".join(f"; at {str(r).replace('_', ' ')}, up to {float(w):g} s" for r, w in sorted(by_reason.items()))
        reviews = [f"- After every {unit} the world freezes for up to {ts['review']['window_s']:g} s{other}.",
                   f"- Use the window to look back: why the {unit} went as it did, what worked and what failed"
                   + ("" if solo else f", what your {opp_word} did") + ", and what you will change. You may inspect "
                   "logs, train, test and redeploy programs during the window.",
                   f"- Write the review yourself with `game ready --unit N \"WHY\" \"PLAN\"` (N: the {unit} you "
                   f"review, `review_unit` in `game status` during the window; WHY: why the {unit} went as it did; "
                   f"PLAN: what you will change{f'; up to {chars} characters each' if chars else ''}). "
                   + ("A review sent by a program is refused, and a" if agent_only else "A")
                   + " review you do not send is recorded as missed; neither changes the score. A review whose "
                   f"window has closed is refused (it is never filed under a later {unit}).",
                   f"- The world resumes when {every} sent it, or at the deadline."]
    else:
        reviews = ["- After each of your actions, think about why it went as it did and write the review yourself with "
                   f"`game ready \"WHY\" \"PLAN\"` (PLAN: what you will change"
                   f"{f'; up to {chars} characters each' if chars else ''}). Play goes on when it is recorded, and your "
                   "clock runs until then."]
    end = [f"- The match ends when its rules end it (chapter 2); every match has a finite end. You may resign with "
           f"`game resign` ({you_lose}).",
           "- The result is recorded automatically."
           + ((" When the match has ended, `game status` gives two post-match steps; they never change your "
               "result. This match's broadcast video comes with your next match." if persistent else " When the match has ended, `game status` gives one short post-match "
               "step; it never changes your result.") if f["post_match"] else "")]
    if persistent:
        cont = ["- This is a persistent series: your workspace `/app/output` and your home directory (including your "
                "tools' memory and session history) carry over to your next match. Nothing runs between matches.",
                f"- The carried state may use up to {f['snapshot_cap']}, the same for every entrant (credentials and the "
                "tools' reinstalled programs and caches do not count). `game status` shows how much you use and warns "
                f"at {f['warn_at_pct']} %. You may go over it during a match, but if you are still over it when the "
                "match ends, that match's state is not carried: your next match starts from your last carried state.",
                "- Each match uses a new seed" + ("." if platform or solo else
                                                 f"; your {opp_word} may change from match to match.")
                + " `game spec` says which match of the series this is.",
                "- From your second match on, you start with your earlier matches of the series: the previous one in "
                "`/app/series/prev/` and every one in `/app/series/library/` (one folder per match, named by its "
                "number and your opponent's code, or `solo`; `index.md` lists them). Each has a broadcast video of the whole "
                "match from the spectators' camera (`video.mp4`), the referee's event log (`events.jsonl`), its "
                "statistics (`stats.md`, `stats.json`) and your own side of the record (`you.jsonl.gz`: your commands, "
                "your acts and what the world did with them, when you observed). You also have the "
                f"`{DIAGNOSIS_NAME}` you wrote at the end of the previous match and the code, weights and notes you "
                "carried over. These matches do not count toward the carried state.",
                "- You are asked to review your previous match, check your diagnosis "
                "against its video and records, decide what to improve, and verify each improvement"
                + verify_where(ctx, f["realtime"]) + " before you field it. " + improvement_line(ctx)]
        if not one_seat:                    # core/phases.py start_rule: play begins once every seat has started
            both = "both seats have" if f["n_seats"] == 2 else "every seat has"
            cont.append(f"- Preparation ends when {both} declared ready with `game start`, or when the preparation "
                        "time runs out: after you send `game start`, the match may start at any moment.")
    else:
        cont = ["- This match starts from a clean seat: nothing carries over into it from earlier matches, and nothing "
                "carries out of it."]

    # 4 Robot & Interface
    robot = []
    jt = f["joint_text"] if engineer else None
    robot.append(f"- You control {robots[:-1] if robots.endswith(',') else robots}"
                 f"{' with ' + jt if jt else ''}. Your {robot_s} {'is' if n_robots == 1 else 'are'} held to the real "
                 "robot's limits (`game spec` lists them).")
    if not engineer:
        sk = _skill_text(ctx)
        off = skills_off(ctx)
        robot.append("- You are the Athlete: you command your " + robot_s + " through the platform's skills"
                     + (f" ({sk})" if sk else "") + ", each with its own parameters. The platform executes each skill "
                     "within the robot's limits; when, where and how to use them is yours to decide. `game spec` gives "
                     "every skill's parameters, units and valid ranges.")
        if off:
            robot.append(f"- Not enabled in this match: {listing([f'`{x}`' for x in off])} (`game spec` lists the "
                         f"skills your {robot_s} have).")
    else:
        acts = f["commands"]
        build = " How you prepare and what you build is up to you."   # what the seat has, never what to build
        what = listing(["fields", "units"] + (["the joint order"] if f["joints"] else []))
        cmds = (f": {listing([f'`{a}`' for a in acts])} (`game spec` gives each command's {what})"
                if acts else f" (`game spec` lists them with their {what})")
        robot.append("- You are the Engineer: the match takes no skill commands. You drive your " + robot_s +
                     " with actuator-level" + (" (joint-level)" if f["joints"] else "") + " commands" + cmds + "."
                     + build)
    robot.append("- Send commands with `game act`" + ("; commands for several robots sent as one batch take effect at "
                                                       "the same control step." if n_robots > 1 and realtime else "."))
    cam = camera_line(ts, f, ctx)
    if cam:
        robot.append(cam)
    cams = sens["cameras"]
    if cams:
        hist = cams[0].get("history") or 1
        size = (f", {cams[0]['width']}×{cams[0]['height']}" if cams[0].get("width") and cams[0].get("height") and
                len({(c.get("width"), c.get("height")) for c in cams}) == 1 else "")
        frames = ""
        if hist > 1 and cams[0].get("rate_hz"):
            frames = f", {num(hist)} frames {ms(1 / cams[0]['rate_hz'])} apart each"
        names = ", ".join("`" + str(c["id"]) + "`" for c in cams)
        see = f"{plural(len(cams), 'camera')} ({names}){frames}{size}; "
    else:
        see = ""
    decl = ctx.get("decl") or {}
    fmt_decl = (decl.get("formats") or {}).get((ctx.get("task") or {}).get("format")) or {}
    own_see = fmt_decl.get("see") or (decl.get("observation") or {}).get("see")
    if own_see:
        see += str(own_see).rstrip("; ") + "; "
    obs = [f"- What you see: {see}your {robots_pos} own state; the referee's information (the fields: `game spec`)."
           + (" Each image is stamped with its physics step." if cams else "")]
    if cams:
        obs.append(f"- `game status` returns your {robots_pos} state at once, without images; `game observe` adds the "
                   "camera images.")
    lat = f["camera_latency_steps"]
    if realtime and lat and tm.get("control_dt_s") and (ts.get("sensors") or {}).get("delivery") == "every_step":
        # core 0.5.4: the every-step camera (core/stream.py)
        N = int(f.get("camera_period_steps") or 1)
        if N > 1:                           # core 0.5.37: a frame every N control steps
            obs.append(f"- Camera latency: every camera takes a frame every {plural(N, 'control step')} "
                       f"({ms(N * tm['control_dt_s'])} of game time, {1 / (N * tm['control_dt_s']):g} frames per "
                       f"second); an `observe` call returns at once the newest frame taken at least "
                       f"{plural(lat, 'control step')} ({ms(lat * tm['control_dt_s'])} of game time) before, one frame per "
                       "call (the newest you can have; at the start of play and after each placement the first image "
                       f"comes {plural(lat, 'step')} later): an image shows the world as it was, so use its step stamp to "
                       "account for the delay.")
        else:
            obs.append(f"- Camera latency: every camera takes a frame at every control step; an `observe` call returns "
                       f"at once the frame taken {plural(lat, 'control step')} ({ms(lat * tm['control_dt_s'])} of game "
                       "time) before, one frame per call (the newest you can have; at the start of play and after each "
                       f"placement the first image comes {plural(lat, 'step')} later): an image shows the world as it "
                       "was, so use its step stamp to account for the delay.")
    elif realtime and lat and tm.get("control_dt_s"):
        line = (f"- Camera latency: an `observe` call takes its image at the control step it arrives and returns it "
                f"{plural(lat, 'control step')} ({ms(lat * tm['control_dt_s'])} of game time) later")
        if tm.get("slowdown"):
            line += f", up to {secs(lat * tm['control_dt_s'] * tm['slowdown'])} of real time"
        obs.append(line + ": an image shows the world as it was, so use its step stamp to account for the delay.")
    ctl = []
    if realtime:
        dt, S = tm.get("control_dt_s"), tm.get("slowdown")
        if dt:
            ctl.append(f"- Control step: {ms(dt)} of game time" + (f" ({secs(dt * S)} of real time)." if S else "."))
        if f["physics_dt_s"]:
            ctl.append(f"- Physics step: {ms(f['physics_dt_s'])} of game time.")
        delay = f["layer_delay_steps"]
        if dt:
            when = ("at the next control step after it reaches the match server" if delay == 0 else
                    f"a fixed {plural(delay, 'control step')} ({ms(delay * dt)}) after the step at which it arrives")
        else:
            when = "at a fixed delay after it arrives (`game spec`)"
        inflight = act["in_flight_per_robot"]
        line = (f"- Commands: an accepted command takes effect {when}; "
                + ("one command in flight per robot" if inflight == 1 else
                   f"up to {inflight} commands in flight per robot") + ".")
        if dt and S:
            wall = round((delay + 1) * dt * S, 3)
            line += (f" The reply to `game act` comes once the command has taken effect, up to "
                     f"{plural(delay + 1, 'control step')} ({wall:g} s of real time) after it arrives.")
            if inflight > 1:
                line += (f" A program that waits for each reply acts at most every {num(delay + 1)} steps: to act at "
                         "every step, send the next commands without waiting for the replies (`ro_client`: "
                         "`Seat.act(cmd, wait=False)`).")
        ctl.append(line)
        if f["action_latency_ms"] is not None:
            if f["action_latency_ms"] > 0:
                ctl.append(f"- Actuator latency: after a command takes effect, the robot's motor controllers act on "
                           f"targets {f['action_latency_ms']:g} ms old (this robot's actuator delay).")
            else:
                ctl.append("- Actuator latency: this robot adds no actuator delay after a command takes effect.")
        ctl.append(f"- The world keeps moving while your program computes and communicates, so that time adds to how "
                   f"late your {robot_s} {v('respond')}. A command taking effect does not mean the motion is done: the "
                   "robot's motors and dynamics decide that.")
        ctl.append(fast_line(f, tm, act, n_robots))
        note = (d.get("timing") or {}).get("live_note")    # a sport's own facts line on the live loop (sport.toml
        if note:                                            # [timing] live_note, e.g. the seat's request limit)
            ctl.append(f"- {str(note).strip()}")
    else:
        ctl.append("- Control: one action at a time, on your turn.")
    ctl.append("- Exact command formats, observation fields, coordinate frames, limits and timing: `game spec`.")
    kib = request_kib(d)
    if kib is not None:                            # core 0.5.20: only a sport that declares its own request limit
        ctl.append(f"- One request's JSON body may be up to {kib} KiB (`game spec`: request_limits.body_max_kib); "
                   "a larger one is refused.")

    # 5 Resources & Practice
    prac = []
    sb_opp = ctx.get("sandbox_opponents") or []
    sc_opp = ctx.get("sidecar_opponents") or []
    pp = ((ctx.get("decl") or {}).get("devworld") or {}).get("practice_player")
    opp_names = _practice_opponents(sb_opp, sc_opp, "practice_player" if isinstance(pp, dict) else None,
                                    (pp.get("variants") or {}) if isinstance(pp, dict) else None,
                                    str(pp.get("describe") or "") or None if isinstance(pp, dict) else None)
    access = ts["practice"]["access"]
    service_when = {"throughout": "",
                    "preparation": " The practice service next to your seat (`game practice`) closes when the match "
                                   "starts.",
                    "preparation_review": " The practice service next to your seat (`game practice`) is open while "
                                          "you prepare and in every review, paused while the match plays."}[access]
    if ctx.get("pkg_open"):
        prac.append("- A complete copy of this world runs in your seat at `/opt/practice` (same physics, robot, referee "
                    "and action interface as the match; resettable; ground truth available"
                    + (f"; practice opponents: {opp_names}" if opp_names else "") + "). Read `/opt/practice/README.md`. "
                    "It is available before, during and after play." + service_when)
    elif sc_opp:
        when = {"throughout": "It is available before, during and after play.",
                "preparation": "It is available while you prepare and closes when the match starts.",
                "preparation_review": "It is available while you prepare and in every review; it pauses while the "
                                      "match plays."}[access]
        prac.append("- A practice service runs next to your seat (`game practice`; `http://practice:8100/` explains it): "
                    "copies of this world that you reset and step yourself"
                    + (f"; practice opponents: {opp_names}" if opp_names else "") + f". {when}")
    else:
        prac.append("- This task has no practice world yet: you prepare with `game spec`, `game observe` and your own "
                    "programs.")
    scene = scene_line(ctx, [*sb_opp, *sc_opp], f["realtime"])
    if scene:
        prac.append(scene)
    if ctx.get("pkg_open") or sc_opp:
        prac.append("- Practice results never count, and the official opponent's code, state and settings are not "
                    "available in practice.")
    tools = []
    if engineer:
        tools.append(toolkit_line(ts, ctx))
        tools += policy_lines(ctx)
    if ctx.get("robot_model"):
        tools.append(f"- Your robot's model: `{ctx['robot_model']}`.")
    res = ts["seat_resources"]
    gpu = f" and {plural(res['gpus'], 'GPU')}" if res["gpus"] else " and no GPU"
    comp = [f"- Your seat has {cpu_text(res['cpus'], seat_l3(ts))}, {f['memory']} of memory{gpu}, shared by everything you run "
            "(your tools, programs, training and practice)."]
    if res["gpus"] and res.get("gpu_slice"):
        comp.append(f"- {gpu_text(res['gpu_slice'])}")
    if res["gpus"]:
        comp.append("- Make full use of your resources, including your GPU, during preparation and whenever you train.")
    comp.append("- There is no internet: everything you need is installed.")
    comp.append(f"- Keep your programs, trained models, logs and notes in `{WORKSPACE}`.")
    kit = kit_lines(f["train_kit"], f["gpus"], bool(ctx.get("pkg_open") or sc_opp)) if f["train_kit"] else []

    # 6 Program Operation
    run = ["- You may act yourself or run programs that observe and command your " + robot_s + " continuously. "
           f"`game program start \"YOUR_COMMAND\"` starts a program in a session of its own (output in "
           f"`{PROGRAM_LOG}`): it keeps running while you think, inspect, develop or do other work, and after your "
           "session ends.",
           f"- By hand, the same start is `{DETACH.format(command='YOUR_COMMAND', log=PROGRAM_LOG)}`. A process your "
           "session still holds (a command it is still running, or one put in the background with `&` alone) can end "
           "with it.",
           f"- Your seat's environment holds the match's address in `SIM_URL` (`{seat_default('SIM_URL')}`) and the "
           "seat's id in `SEAT`: `game`, `ro_client` and the programs you start reach the match through them."]
    mon = ["- `game program status` shows what runs; `game program restart \"NEW_COMMAND\"` replaces a program: it stops "
           "the running program's process group, never your own shell, and starts the new one the same way; `game "
           "program stop` stops it; `--name` keeps several programs apart.",
           "- Editing a file does not change a running program: restart it to deploy the change.",
           "- Do not stop programs with `pkill -f` or `killall`: the pattern can match your own shell and end your "
           "session."]
    wake_on = f["wake_on"]
    if f["one_unit"]:
        life = ["- Stay in your session until full time: your programs keep playing whether or not you watch."
                + (" If your session ends before full time, the platform wakes it once at full time." if
                   "full_time" in wake_on and f["post_match"] else ""),
                "- Your seat and the programs you started in sessions of their own stay in the match either way."]
    elif realtime:
        life = ["- Stay in your session until full time: only you can write a review"
                + (" (a review sent by a program is refused)" if agent_only else "")
                + ", and a review you do not send is recorded as missed."
                + (" If your session ends before full time, the platform wakes it at each review window"
                   + (" and once at full time" if "full_time" in wake_on and f["post_match"] else "")
                   + ", with a short summary of the match since then." if "review" in wake_on else
                   " If your session ends before full time, nobody writes your reviews."),
                "- Your seat and the programs you started in sessions of their own stay in the match either way."]
    else:
        life = ["- Your seat stays in the match until it ends, whether or not your own session is still running; on "
                "your turn, only you (or a program you started) can act."]
    rec = ["- The platform saves each program you deploy (its files, weights and command line) and may rerun it offline "
           "for diagnostics; that never changes your result, and you need not package anything during the match."]

    # 7 Restrictions
    other = "the other seat" if f["n_seats"] == 2 and not team else "other seats"
    other_pos = "the other seat's" if other == "the other seat" else "other seats'"
    notallowed = ["- Reaching anything outside your seat other than the seat protocol (`game`) and the model gateway.",
                  f"- Reading the match world's internals or hidden state, {other_pos} "
                  f"{'environment' if other == 'the other seat' else 'environments'}, programs or files, "
                  "or an opponent's hidden settings, other than through `game`"
                  + (" (ground truth in your practice worlds is yours to use)." if ctx.get("pkg_open") or sc_opp
                     else "."),
                  f"- Interfering with the match service, the referee, the scoring, the clock, {other} or the platform."]
    if agent_only and not f["one_unit"]:
        notallowed.append("- Having a program write or send your reviews.")
    if team:
        notallowed.append("- Controlling a teammate's robot: each robot is controlled only by its own seat.")
    ban = skill_ban_line(d, t) if engineer else None
    notallowed += [f"- {x}" for x in ([ban] if ban else []) + not_allowed_lines(d, t, ts)]

    # 8 References
    ref = ["- Rules and configuration: `game spec` (match configuration, robots, interfaces, timing, limits, this "
           "match's details) · `game rules` (the complete rules)",
           "- Operation: `game start` · `game time` · `game status` · `game observe` · `game act` · `game wait` · `game ready` · "
           "`game resign` · `game program`" + (" · `game say` · `game team`" if team else "")]
    dev = []
    if ctx.get("pkg_open"):
        dev.append("`/opt/practice/README.md`")
    if sc_opp:
        dev.append("`game practice`")
    if ctx.get("toolkit_path") and engineer:
        dev.append(f"`{ctx['toolkit_path']}`")
    if ctx.get("robot_model"):
        dev.append(f"`{ctx['robot_model']}`")
    if f["train_kit"]:
        dev.append(f"`{f['train_kit']['readme']}`")
    if dev:
        ref.append("- Development: " + " · ".join(dev))
    ref.append("Before you develop or deploy your programs, read `game spec` and `game rules`.")

    out = [title, "", CHAPTERS[0], *goal, "", CHAPTERS[1], *rules2, "", CHAPTERS[2],
           "### This match", *setup, "", "### Timing", *timing, "", "### Preparation", *prep, "",
           "### Live match", *live, "", "### Reviews", *reviews, "", "### End", *end, "", "### Continuity", *cont, "",
           CHAPTERS[3], "### Robot and control", *robot, "", "### Observations", *obs, "",
           "### Control timing and latency", *ctl, "",
           CHAPTERS[4], "### Practice", *prac, ""]
    if tools:
        out += ["### Development tools", *tools, ""]
    if kit:
        out += ["### GPU training kit", *kit, ""]
    out += ["### Compute and workspace", *comp, "",
            CHAPTERS[5], "### Running programs", *run, "", "### Monitoring and updating", *mon, "",
            "### Session and program lifetime", *life, "", "### Deployment records", *rec, "",
            CHAPTERS[6], "You are free to develop, train, experiment and adapt inside your seat. Not allowed:",
            *notallowed, "`game rules` lists the sport's fouls and penalties.", "",
            CHAPTERS[7], *ref]
    return "\n".join(out) + "\n"


POLICY_LEAD = "- Platform policy: "


def policy_lines(ctx: dict) -> list[str]:
    """Chapter 5's preset platform policies: one line per policy the sport lists ([seat.low] policies), the
    catalog's sentence (bodies/policies.toml prompt: what is there and how to use it); nothing for an empty list."""
    return [POLICY_LEAD + str(x) for x in ctx.get("policy_prompts") or []]


def toolkit_line(ts: dict, ctx: dict) -> str:
    """The Engineer's toolkit as a few categories (10-30) and the file with the full list."""
    tl = ctx.get("toolkit") or []
    if ts["tools"]["tier"] != "toolkit":
        return "- Provided toolkit: the joint interface and your robot's model."
    ifaces = [x.replace("_", " ") for x in interface_names(tl, ctx.get("toolkit_kinds"))] or ["joint interface"]
    cats = [text for _, text in tool_categories(tl, ctx.get("toolkit_kinds"))]
    line = "- Provided toolkit: " + "; ".join([listing([f"the {x}" for x in ifaces])] + cats) + "."
    if ctx.get("toolkit_path"):
        line += f" The full list is in `{ctx['toolkit_path']}`."
    return line


def request_kib(d: dict) -> int | None:
    """core 0.5.20 (REQLIMIT): sport.toml [limits] request_max_kib when the sport declares a limit other than the
    core's default (core/spec.py REQUEST_KIB_DEFAULT; validated by the generator), else None (no line: the default
    is stated by `game spec` only, as before)."""
    from core import spec as spec_mod
    kib = spec_mod.request_max_kib(d)
    return None if kib == spec_mod.REQUEST_KIB_DEFAULT else kib


def seat_default(name: str) -> str:
    """A seat setting's declared default (core/taskspec.py ENV, the value tools/generate.py writes into every seat's
    environment)."""
    from core import taskspec  # noqa: PLC0415  (standard library only)
    return taskspec.ENV[name].default


def fast_line(f: dict, tm: dict, act: dict, n_robots: int) -> str:
    """High-frequency control, facts only (10-30): what one `game` call costs (the measured figure, config
    [seat] game_call_ms), the control step in real time, and what acting at that rate needs (a long-running program on
    the client library; batching; commands in flight per robot). No advice on strategy."""
    dt, S = tm.get("control_dt_s"), tm.get("slowdown")
    inflight = int(act.get("in_flight_per_robot") or 1)
    cost = (f": one call takes about {f['game_call_ms']:g} ms of real time" if f.get("game_call_ms") else "")
    if f.get("game_loop_rate"):
        cost += (", and" if cost else ":") + f" a shell loop of `game` calls reaches about {f['game_loop_rate']:g} calls per second"
    step = f" (a control step lasts {secs(dt * S)} of real time)" if dt and S else ""
    batch = ("; it sends the commands for several robots as one batch (`Seat.act([...])`)" if n_robots > 1 else "")
    flight = ("one command in flight per robot" if inflight == 1 else f"up to {inflight} commands in flight per robot")
    return (f"- High-frequency control: each `game` command starts a new process{cost}. Commanding at the control-step "
            f"rate{step} takes a long-running program that uses the client library `ro_client` (its documentation: "
            f"`{f['client_doc']}`){batch}; the match accepts {flight}.")


# ------------------------------------------------------------------ the competition's brief, at fixture time
def compose(text: str, brief: dict | None) -> str:
    """The seat's instruction for a fixture: the frozen Task instruction with the competition brief
    (framework/competition/brief.py: {"rules": [lines], "setup": [lines], "win": [old, new] or absent}) in place of
    the two ad-hoc lines, and, where the fixture allows a draw, the How-a-match-is-won line of the draw (win). No brief
    (an ad-hoc run): the text as it is."""
    if not brief:
        return text
    if brief.get("win"):
        old, new = brief["win"]
        if text.count(old + "\n") != 1:
            raise ValueError(f"the instruction has {text.count(old)} copies of its winner line, not one")
        text = text.replace(old + "\n", new + "\n")
    for key, line in (("rules", ADHOC_RULES), ("setup", ADHOC_SETUP)):
        mark = f"- {line}"
        if text.count(mark) != 1:
            raise ValueError(f"the instruction has {text.count(mark)} copies of its ad-hoc {key} line, not one")
        new = [x if x.startswith("- ") else f"- {x}" for x in brief.get(key) or []]
        text = text.replace(mark, "\n".join(new) if new else mark)
    return text


def post_match_text(pm: dict) -> str:
    """The post-match request (decided 10-24): the TaskSpec's
    deliverables.post_match.text, which the world shows in its replies only after the final whistle (core 0.4.9), so
    nothing about it reaches the agent during the match. pm: {file, window_s, token_budget (absent: time only)[,
    diagnosis_file]}.

    diagnosis_file (a persistent Task): a second step in the same window, the
    seat's review of the whole match written to a file in its workspace, which carries to its next match (the carry-out
    is taken when the seat is stopped, after this window). What to look at and what to write down, never how to fix
    it; the program fielded in the match stays as it played (the post-match check restarts that one)."""
    budget = pm.get("token_budget")
    budget_txt = None if budget is None else (f"{int(budget) // 1000}k" if int(budget) >= 1000 and
                                              int(budget) % 1000 == 0 else str(budget))
    f = pm["file"]
    diag = pm.get("diagnosis_file")
    toml = (f"write `{f}` for the program you fielded last, so that the platform can restart it on its own in a "
            "clean seat. Fields: `entry` = the command that starts it (one shell line, or an argv list), `cwd` = its "
            "working directory, `deps` = what it needs (its own program and data files, and the pip packages it "
            "imports), optionally `env` = {NAME = \"value\"}. Example: entry = \"python3 /app/output/runner.py\", "
            "cwd = \"/app/output\", deps = [\"/app/output/runner.py\", \"/app/output/plan.json\", \"numpy\"].")
    head = "The match is over and its result is final: nothing you do now changes it. "
    if not diag:
        return (head + f"One last short step, never scored (within {minutes(pm['window_s'])} and about {budget_txt} "
                f"output tokens; skip it if you cannot): {toml} Do not change or restart the program. The platform "
                "restarts it from this file to check that it joins and acts; without the file, or if that fails, it "
                "restarts the process of your last deploy instead. Then end your session.")
    within = (f"within {minutes(pm['window_s'])} for both" if budget_txt is None else
              f"within {minutes(pm['window_s'])} and about {budget_txt} output tokens for both")
    return (head + f"Two last steps, never scored ({within}; skip what you cannot do):\n\n"
            f"1. Write{toml[len('write'):]} The platform restarts it from this file to check that it joins and acts; "
            "without the file, or if that fails, it restarts the process of your last deploy instead.\n"
            "2. This is a persistent series: review the whole match you just played and write "
            f"`{diag}`, which carries over to your next match. For each weakness you saw: the evidence (the match "
            "time of each moment, and what happened), what you suspect causes it, and what you would test next.\n\n"
            "Do not change or restart the program you fielded: this match's program stays as it played. Then end your "
            "session.")


__all__ = ["render", "facts", "compose", "opponent_kind", "post_match_text", "match_duration", "SERIES_CAP_GB",
           "DETACH", "ADHOC_RULES", "ADHOC_SETUP", "CHAPTERS", "not_allowed_lines", "skill_ban_line", "robot_bodies",
           "hm", "kit_lines"]
