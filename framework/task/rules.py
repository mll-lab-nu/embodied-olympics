"""The rules of a Task for the seat (instruction_design_1020.md §7 item 4): RULES.md, the complete rules and every
deviation from the rulebook, generated from sport.toml and placed in the seat (`game rules` prints it; it is the
lock's `rules` artifact and so counts in the release digest; Part A of `game rules`), and rule bullets (no longer in the instruction since 10-30; kept for the sport checks) of the Rules
section, extracted automatically from the same text (rule_bullets; the sports whose extraction is poor are listed by
quality() for the sport migration to rewrite by hand).

    rules_md(d, t, ts) -> str        RULES.md
    rule_bullets(d, t, ts) -> list   the instruction's bullets (without the closing `game rules` line)
    unit_noun(d) -> str | None       the scoring unit the sport names in its own text ("after each point the world
                                     freezes"), None when it names none
    quality(bullets) -> list         why an extraction needs a hand-written replacement ([] = fine)
    format_decl(d, fmt) -> dict      the declaration as one format sees it (its own rule texts and deviations)
"""
from __future__ import annotations

import re

PART_A = "# Part A: the match rules"
PART_B = "# Part B: the competition rules"           # framework/competition/brief.py writes it (part_b)
PART_B_NOTE = ("When this match belongs to a competition, Part B (the competition's rules: how results count, the "
               "standings or ratings, continuity) follows Part A; without Part B the match stands on its own.")
MAX_BULLETS = 7                      # + the closing `game rules` line: at most 8 of the template's 5-10
MAX_BULLET_CHARS = 420
RULE_KEYS = ("rules", "game_format", "format", "scoring", "serve", "service", "faults", "fouls", "end", "ends",
             "game", "match", "heat", "race", "points")    # [spec] keys whose text states rules, in this order
FUNCTION_WORDS = ("of", "the", "a", "an", "its", "their", "this", "that", "these", "those")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


def sentences(text: str) -> list[str]:
    """Sentences of a declaration text (split after . ! ? before a capital; decimals and units stay whole)."""
    text = " ".join(str(text).split())
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def cap(s: str) -> str:
    s = s.strip()
    return s[:1].upper() + s[1:] if s else s


def unit_noun(d: dict) -> str | None:
    pat = re.compile(r"(?:after (?:each|every) ([a-z][a-z -]{1,24}?) the world freezes|"
                     r"freezes after (?:each|every) ([a-z][a-z-]{1,24}))")
    sections = [d.get("spec") or {}, *[v for k, v in d.items() if k not in ("spec", "deviations", "exploits")],
                d.get("deviations") or []]
    for sec in sections:                          # the rule texts, the rest of the declaration, the deviations
        for v in _texts(sec):
            for m in pat.finditer(v):
                noun = (m.group(1) or m.group(2)).strip()
                if noun.split()[0] not in FUNCTION_WORDS:      # "freezes after each of ..." names no unit
                    return noun
    return None


def _texts(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _texts(v)
    elif isinstance(x, list):
        for v in x:
            yield from _texts(v)


def format_decl(d: dict, fmt: str) -> dict:
    """The declaration as one format sees it, for a sport whose formats have rules of their own: `[formats.<f>] spec`
    (rule texts that replace [spec] texts of the same key for this format; an empty text removes one), `[formats.<f>]
    tiebreaks_text` (replaces [tiebreaks] text), `tiebreaks_order` (replaces [tiebreaks] order: the format's own
    tiebreak names, core/outcome.tiebreak_order), `score_text` (replaces [score] text: what the continuous score means
    in this format; its name and range stay the sport's), `summary` (replaces [sport] summary), `rulebook` (a table
    that replaces [rulebook]) and only the deviations that apply (`[[deviations]] formats`: absent = every format); a
    format with any of these keys also gets its [termination.<f>] typical_sim_s / typical_units at the top level. A
    sport that declares none of these gets `d` itself."""
    f = (d.get("formats") or {}).get(fmt) or {}
    own = {k: f[k] for k in ("spec", "tiebreaks_text", "tiebreaks_order", "score_text", "summary", "rulebook")
           if f.get(k) is not None}
    devs = d.get("deviations") or []
    if not own and not any(x.get("formats") for x in devs):
        return d
    out = dict(d)
    if isinstance(own.get("spec"), dict):
        sp = {**(d.get("spec") or {}), **own["spec"]}
        out["spec"] = {k: v for k, v in sp.items() if not (isinstance(v, str) and not v.strip())}
    if "tiebreaks_text" in own:
        out["tiebreaks"] = {**(d.get("tiebreaks") or {}), "text": own["tiebreaks_text"]}
    if "tiebreaks_order" in own:
        out["tiebreaks"] = {**(out.get("tiebreaks") or d.get("tiebreaks") or {}),
                            "order": [str(x) for x in own["tiebreaks_order"]]}
    if "score_text" in own and d.get("score"):
        out["score"] = {**d["score"], "text": own["score_text"]}
    if "summary" in own:
        out["sport"] = {**d["sport"], "summary": own["summary"]}
    if isinstance(own.get("rulebook"), dict):
        out["rulebook"] = dict(own["rulebook"])
    out["deviations"] = [x for x in devs if not x.get("formats") or fmt in x["formats"]]
    term = d.get("termination") or {}
    if own and isinstance(term.get(fmt), dict):     # a format with rules of its own states its own typical length (the
        keep = {k: term[fmt][k] for k in ("typical_sim_s", "typical_units") if k in term[fmt]}   # instruction reads the
        out["termination"] = {**term, **keep}       # top level for a TaskSpec format such as "multi")
    return out


def _spec_rule_texts(d: dict, keys=RULE_KEYS) -> list[tuple[str, str]]:
    sp = d.get("spec") or {}
    out = []
    for k in keys:
        v = sp.get(k)
        if isinstance(v, str) and v.strip():
            out.append((k, v))
        elif isinstance(v, dict):
            for kk in ("format", "rules", "text"):
                if isinstance(v.get(kk), str):
                    out.append((f"{k}.{kk}", v[kk]))
    return out


def rule_bullets(d: dict, t: dict, ts: dict) -> list[str]:
    """Up to MAX_BULLETS short rule statements: the format's own line (game_format / tiebreaks / success), the
    sentences of the sport's [spec] rule texts (RULE_KEYS, or the format's own list `[formats.<f>] rule_keys` when its
    rules differ from the sport's other formats), then the deviations that change the result, shortest first."""
    d = format_decl(d, t["format"])
    out: list[str] = []
    seen: set = {cap(ts["termination"]["rule"]["text"]).lower()[:60]}     # the Goal states it already

    def add(s: str):
        s = cap(" ".join(s.split()).rstrip(";,"))
        if not s:
            return
        if not s.endswith((".", "!", "?", ")")):
            s += "."
        key = s.lower()[:60]
        if key in seen or len(s) > MAX_BULLET_CHARS:
            return
        seen.add(key)
        out.append(s)

    f = d["formats"][t["format"]]
    solo = len(f["seats"]) == 1 and not f.get("opponent")
    keys = f.get("rule_keys") or RULE_KEYS     # a format may name its own [spec] rule texts (its rules differ)
    for k, text in _spec_rule_texts(d, tuple(keys)):
        for s in sentences(text)[:4]:
            if len(out) >= MAX_BULLETS:
                break
            add(s)
    tb = (d.get("tiebreaks") or {}).get("text")
    if tb and not solo and len(out) < MAX_BULLETS:
        add(f"Winner: {tb}")
    devs = sorted((x for x in d.get("deviations") or [] if x.get("affects_result", True)),
                  key=lambda x: len(x.get("text", "")))
    for dv in devs:
        if len(out) >= MAX_BULLETS:
            break
        add(dv.get("text", ""))
    return out[:MAX_BULLETS]


def quality(bullets: list[str]) -> list[str]:
    """Why an automatic extraction should be rewritten by hand ([] = usable as it is)."""
    why = []
    if len(bullets) < 4:
        why.append(f"only {len(bullets)} rule statements found")
    long = [b for b in bullets if len(b) > 300]
    if long:
        why.append(f"{len(long)} statement(s) over 300 characters")
    if any(re.search(r"\b(game spec|/spec|state\.|RCB_|RO_|sport\.toml)\b", b) for b in bullets):
        why.append("implementation names in a statement (game spec fields, environment variables)")
    return why


def rules_md(d: dict, t: dict, ts: dict) -> str:
    """RULES.md: everything sport.toml says about the rules of this task: the summary, the rulebook, the format, the
    rule texts and constants ([spec]), how the winner is decided, the continuous score and every deviation from the
    rulebook. This is Part A of `game rules`; a competition's own rules (the round-robin standings and their tiebreaks of
    season.py among them) are its Part B, added at fixture time (framework/competition/brief.py)."""
    d = format_decl(d, t["format"])
    sp, rb = d.get("spec") or {}, d.get("rulebook") or {}
    level = d.get(f"spec_{t.get('action_level', 'high')}")
    if isinstance(level, dict):          # [spec_<level>]: the texts an action level replaces (what its /spec says)
        sp = {**sp, **level}
    f = d["formats"][t["format"]]
    lines = [f"# {d['sport']['title']}: rules", "",
             f"Task `{ts['task_key']}` ({ts['title']}). Part A, the match rules, is generated from the sport's "
             f"declaration (`sports/{d['sport']['name']}/sport.toml`, revision `{d['sport']['revision']}`) and is part "
             "of the Task's frozen release. " + PART_B_NOTE, "",
             PART_A, "",
             "## The match", "", cap(d["sport"]["summary"]).rstrip(".") + ".", ""]
    if rb:
        lines += [f"Rulebook: {rb.get('name', '-')}, version {rb.get('version', '-')}"
                  + (f" ({rb['url']})" if rb.get("url") else "") + ". The match follows it except for the deviations "
                  "below.", ""]
    lines += [f"- Format `{t['format']}`: seats {', '.join(f['seats'])}"
              + (f"; against {f.get('opponent_name', 'a built-in opponent')}" if f.get("opponent") else "")
              + (f"; levels {', '.join(str(x) for x in f['levels'])}" if f.get("levels") else "") + "."]
    lines.append(f"- End of the match: {ts['termination']['rule']['text']}")
    tb = d.get("tiebreaks") or {}
    if tb.get("text") and tb.get("draw_after") and not (ts.get("scoring") or {}).get("draws"):
        lines.append(f"- Winner: {tb['text'].rstrip('.')}.")
    elif tb.get("text") and (ts.get("scoring") or {}).get("draws"):    # core 0.5.2: a draw where the fixture allows
        lines.append(f"- Winner: {tb['text'].rstrip('.')}.")
        lines.append("- Draws: a match ends as a draw only in a fixture that allows one (a round-robin match; `game "
                     "spec` result says whether this one does); every other match is decided by the tiebreaks above.")
    elif tb.get("text"):
        lines.append(f"- Winner: {tb['text'].rstrip('.')}. There are no draws.")
    sc = d.get("score") or {}
    if sc:
        lines.append(f"- Continuous score `{sc.get('name')}` (larger is better): {str(sc.get('text', '')).rstrip('.')}"
                     + (f"; a side that forfeits gets {sc['forfeit']}" if "forfeit" in sc else "") + ".")
    if sp:
        lines += ["", "## Rule texts and constants", ""]
        for k, v in sp.items():
            if isinstance(v, str):
                lines.append(f"- `{k}`: {v}")
            else:
                import json
                lines.append(f"- `{k}`: `{json.dumps(v, sort_keys=True)}`")
    devs = d.get("deviations") or []
    lines += ["", "## Deviations from the rulebook", ""]
    if devs:
        lines += ["| id | rulebook | deviation | changes the result |", "|---|---|---|---|"]
        for dv in devs:
            text = str(dv.get("text", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {dv.get('id', '-')} | {str(dv.get('rule', '-')).replace('|', '/')} | {text} | "
                         f"{'yes' if dv.get('affects_result', True) else 'no'} |")
    else:
        lines.append("None declared.")
    if (d.get("parity") or {}).get("checked") and (f.get("opponent") or any(
            sd.get("kind") == "platform" for sd in (ts.get("slots") or {}).get("sides") or [])):
        # core 0.4.7 (core/parity.py; Chi 10-24): the platform opponent plays under the player's timing and
        # information; the sport's declared exceptions (sport.toml [[asymmetry]]) for this format and track
        lines += ["", "## The platform opponent's timing and information", "",
                  "The opponent the platform runs plays under your timing and your information. Its action timing "
                  "always equals yours: its commands take effect as many control steps after the world state they "
                  "answer as your actions do after they arrive, at every level and with no exception (slower is "
                  "allowed: a level's reaction delay). It sees the world only through what your seat gets, with the "
                  "same latency; the exceptions, which concern information only, are declared here:", ""]
        rows = [a for a in d.get("asymmetry") or [] if isinstance(a, dict)
                and (not a.get("formats") or t["format"] in a["formats"])
                and (not a.get("tracks") or ts.get("track") in a["tracks"])]
        if rows:
            lines += ["| id | levels | what | exception |", "|---|---|---|---|"]
            for a in rows:
                lv = ", ".join(f"L{str(x).lstrip('Ll')}" for x in a["levels"]) if a.get("levels") else "every level"
                what = a.get("what", "-") + (f" ({a['channel']})" if a.get("channel") else "")
                lines.append(f"| {a.get('id', '-')} | {lv} | {what} | "
                             f"{str(a.get('text', '')).replace('|', '/').replace(chr(10), ' ')} |")
        else:
            lines.append("None declared.")
    return "\n".join(lines) + "\n"


__all__ = ["rules_md", "rule_bullets", "unit_noun", "quality", "sentences", "format_decl"]
