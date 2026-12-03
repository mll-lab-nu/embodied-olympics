#!/usr/bin/env python3
"""The capabilities a sport tests (docs/ARCHITECTURE.md, section 1.3): sport.toml [capabilities], checked by tools/check
stage 1, and the sport x capability matrix the site is generated from.

    python3 tools/capabilities.py [--out FILE]     the matrix of every sports/*/sport.toml as JSON
    python3 tools/capabilities.py check            exit 1 if a sport's [capabilities] is missing or invalid

[capabilities] in sport.toml:
    a1 = 2      # 2 = primary, 1 = secondary, 0 = none (A1-A4, B1-B3 below, in this order)
    ...
    a4 = 0      # time and latency: realtime sports only (a turn-based sport declares 0)
    ...
    b3 = 0
    physics = ["spin_bounce"]     # the physics types tested, from PHYSICS (display names: PHYSICS_NAMES)
A sport whose every format is a preview ([formats.<f>] preview = true, core 0.2.21: never official, not counted in the
main board's capability statistics; fencing D12) may test no physical-world capability as primary: the rule "one of
a1-a3 is 2" only warns for it (warnings()); every other rule still fails.
C1 (real-time programming) and C2 (learning during the match) apply to every sport and are not declared. The modes
are not repeated here: they come from [modes] (action levels x plays). Evaluation settings (modes, slowdown) cross
the abilities and never introduce new ones.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sportlib  # noqa: E402

CAPABILITIES = {"a1": "3D spatial understanding", "a2": "physical dynamics", "a3": "embodiment and execution",
                "a4": "time and latency", "b1": "rules", "b2": "strategy and reading the opponent", "b3": "teamwork"}
# C: the coding-agent abilities every sport tests; never declared per sport
GLOBAL = {"c1": "real-time programming", "c2": "learning during the match"}
LEVELS = {2: "primary", 1: "secondary", 0: "none"}
PHYSICS = ("ballistics", "wind", "spin_bounce", "drag", "friction_rolling", "collision", "inertia_latency", "locomotion",
           "contact")
# the vocabulary's display names
PHYSICS_NAMES = {"ballistics": "ballistics", "wind": "wind", "spin_bounce": "spin and bounce", "drag": "air drag",
                 "friction_rolling": "friction and rolling", "collision": "collision",
                 "inertia_latency": "inertia and latency", "locomotion": "walking and moving", "contact": "contact"}
# the physics a sport description may name -> PHYSICS (names that are perception, not physics, map to none)
PHYSICS_ALIASES = {"ballistics": "ballistics", "wind": "wind", "parabola": "ballistics", "shooting": "ballistics",
                   "spin": "spin_bounce", "bounce": "spin_bounce", "curving ball path": "spin_bounce",
                   "high-drag flight": "drag", "aerodynamics": "drag",
                   "friction": "friction_rolling", "rolling friction": "friction_rolling", "slope": "friction_rolling",
                   "curl": "friction_rolling", "grip": "friction_rolling",
                   "collision": "collision", "collision chain": "collision", "cushion rebound": "collision",
                   "rebound": "collision",
                   "inertia": "inertia_latency", "rotor latency": "inertia_latency",
                   "walking": "locomotion", "dribbling": "locomotion",
                   "kicking": "contact", "blade-tip contact": "contact",
                   "long-range depth": None, "occlusion": None, "distance": None}


PRIMARY = "a sport tests physical-world understanding: at least one of a1-a3 must be 2"


def all_preview(decl: dict) -> bool:
    """Every format of the sport is a preview ([formats.<f>] preview = true): playable, never official."""
    fm = decl.get("formats") or {}
    return bool(fm) and all((f or {}).get("preview") for f in fm.values())


def problems(decl: dict) -> list[str]:
    """The failures of a sport's [capabilities] (an all-preview sport's missing primary a1-a3 is a warning instead)."""
    out = _findings(decl)
    return [p for p in out if not (p == PRIMARY and all_preview(decl))]


def warnings(decl: dict) -> list[str]:
    """What only warns: an all-preview sport with no primary a1-a3 (it stays out of the main board's statistics)."""
    if all_preview(decl) and PRIMARY in _findings(decl):
        return [PRIMARY + " (every format is a preview: only a warning; required before any format becomes official)"]
    return []


def _findings(decl: dict) -> list[str]:
    c = decl.get("capabilities")
    realtime = (decl.get("sport") or {}).get("protocol") == "realtime"
    if not isinstance(c, dict):
        return ["sport.toml has no [capabilities] (a1..b3 = 2/1/0, physics = [...])"]
    out = [f"{k} must be 2, 1 or 0" for k in CAPABILITIES if c.get(k) not in LEVELS or isinstance(c.get(k), bool)]
    extra = sorted(set(c) - set(CAPABILITIES) - {"physics"})
    if extra:
        out.append(f"unknown keys {extra} (C1/C2 apply to every sport and the modes come from [modes]: not declared)")
    if not realtime and c.get("a4") not in (0, None):
        out.append("a4 (time and latency) must be 0: the sport has no realtime format")
    ph = c.get("physics")
    if not isinstance(ph, list) or not ph:
        out.append("physics must be a non-empty list")
    else:
        bad = sorted(set(map(str, ph)) - set(PHYSICS))
        if bad:
            out.append(f"physics {bad} not in the vocabulary {list(PHYSICS)}")
    if not any(c.get(k) == 2 for k in ("a1", "a2", "a3")):
        out.append(PRIMARY)
    return out


def matrix() -> dict:
    rows = []
    for name in sportlib.names():
        d = sportlib.decl(name)
        c = d.get("capabilities") or {}
        md = d.get("modes") or {}
        rows.append({"sport": name, "title": d["sport"].get("title", name), "status": d["sport"].get("status"),
                     "protocol": d["sport"].get("protocol"), "formats": sorted(d.get("formats", {})),
                     "modes": {"action_levels": md.get("action_levels", []), "plays": md.get("plays", [])},
                     "capabilities": {k: c.get(k) for k in CAPABILITIES}, "vector": [c.get(k) for k in CAPABILITIES],
                     "physics": c.get("physics", []),
                     "preview": all_preview(d), "problems": problems(d), "warnings": warnings(d)})
    return {"capabilities": CAPABILITIES, "global": GLOBAL, "levels": LEVELS, "physics": list(PHYSICS), "physics_names": PHYSICS_NAMES,
            "physics_aliases": PHYSICS_ALIASES,
            "sports": rows}


def main(argv):
    if argv[:1] == ["check"]:
        bad = 0
        for r in matrix()["sports"]:
            for p in r["warnings"]:
                print(f"WARN [capabilities] {r['sport']}: {p}")
            for p in r["problems"]:
                bad = 1
                print(f"FAIL [capabilities] {r['sport']}: {p}")
        print("capabilities: every sport declares them" if not bad else "capabilities: fix sport.toml [capabilities]")
        return bad
    text = json.dumps(matrix(), ensure_ascii=False, indent=1)
    if "--out" in argv:
        Path(argv[argv.index("--out") + 1]).write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
