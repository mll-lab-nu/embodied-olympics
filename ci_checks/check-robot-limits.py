#!/usr/bin/env python3
"""The robot library's real limits are declared and go through the one trusted limit / servo path (bodies/README.md
"限位与伺服"; audit 2026-10-08 S4). Static, stdlib only (no numpy, no simulator).

Library (every robot of bodies/):
  L1  body.toml declares its limits with sources (bodies/sources.py source_problems: every quantity S<k> /
      ESTIMATE: / DERIVED: / NOT PUBLISHED:, the required quantities of each kind of group present)
  L2  a robot with a model (bodies/__init__.py BODIES) builds its servo in bodies/servo.py (its body.py imports it and
      calls wheeled_layout / legged_layout / Servo) and never writes its actuators itself (no `.ctrl[` outside
      bodies/servo.py); the optional control libraries and skills (bodies/control/, bodies/<robot>/*.py) neither
  L3  a robot whose body.toml says status = "test-use" has a README saying so

Sports (every sports/<sport>/sport.toml that references a library robot: [arm] body, [legs] body or [body] name):
  S1  the robot is in the library (bodies/<name>/body.toml)
  S2  the sport's code imports the library's limit path (bodies.limits / bodies.servo, or load_body for [body]) and
      uses it: [arm] JerkLimiter and TorqueRateLimiter (or servo.Servo); [legs] servo.Actuators (the legs' motors) and
      servo.WalkCommand (the walking command); [body] the robot's rig (`.rig(`) or the servo
  S3  no bypass: the sport defines no class of the same name as a trusted limiter (bodies/sources.py TRUSTED), does
      not assign to attributes of the limits / servo modules or of a rig's servo, and does not loosen the limits
      (`.scaled(k)` with k > 1)
Warnings (not failures): a [body] sport that writes `.ctrl[` itself (allowed for its own non-robot actuators: make
sure none is the robot's), and sports whose scene carries a library robot without referencing the library (the
audit's G1: their arms are not yet on the shared path).

    python3 ci_checks/check-robot-limits.py            exit 1 on a failure
"""
from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BODIES = ROOT / "bodies"
sys.path.insert(0, str(BODIES))
import sources  # noqa: E402  (bodies/sources.py: stdlib only)

HINTS = {"franka_panda": r"\bPanda\b|Franka", "kuka_iiwa14": r"iiwa|KUKA", "wheeled_humanoid": r"RB-Y1",
         "unitree_g1": r"Unitree G1", "unitree_h1": r"Unitree H1", "galaxea_r1pro": r"R1 Pro",
         "tianji_marvin_pro": r"Marvin", "booster_t1": r"Booster T1"}


def registry(name: str):
    tree = ast.parse((BODIES / "__init__.py").read_text())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == name for t in n.targets):
            return _names(n.value)
    return ()


def _names(v):
    """a registry tuple, or a sum of registry names (ROBOTS = BODIES + ARMS + LEGS)"""
    if isinstance(v, ast.BinOp):
        return _names(v.left) + _names(v.right)
    if isinstance(v, ast.Name):
        return registry(v.id)
    return tuple(ast.literal_eval(v))


def code_of(d: Path) -> dict[Path, str]:
    return {p: p.read_text() for p in sorted(d.rglob("*.py")) if "__pycache__" not in p.parts and "tests" not in p.parts}


def main() -> int:
    fails, warns = [], []
    F = lambda m: fails.append(m)
    W = lambda m: warns.append(m)
    bodies, robots = registry("BODIES"), registry("ROBOTS")
    # ------------------------------------------------------------------ the library
    for r in robots:
        bt = BODIES / r / "body.toml"
        if not bt.exists():
            F(f"L1 bodies/{r}: no body.toml")
            continue
        decl = tomllib.loads(bt.read_text())
        for p in sources.source_problems(decl):
            F(f"L1 bodies/{r}/body.toml: {p}")
        if decl["body"].get("status") == "test-use":
            rd = BODIES / r / "README.md"
            if not rd.exists() or not re.search(r"test use|TEST USE|测试", rd.read_text()):
                F(f"L3 bodies/{r}: status test-use but its README does not say so")
    for r in bodies:
        bp = BODIES / r / "body.py"
        s = bp.read_text() if bp.exists() else ""
        if "from .. import servo" not in s or not re.search(r"SV\.(wheeled_layout|legged_layout|Servo)\(", s):
            F(f"L2 bodies/{r}/body.py: does not build its servo in bodies/servo.py")
    for p, s in {**code_of(BODIES / "control"), **{q: q.read_text() for r in bodies for q in (BODIES / r).glob("*.py")}}.items():
        for i, line in enumerate(s.splitlines(), 1):
            if re.search(r"\.ctrl\[[^\]]*\]\s*=", line):
                F(f"L2 {p.relative_to(ROOT)}:{i}: writes actuators itself (only bodies/servo.py Actuators.write may)")
    # ------------------------------------------------------------------ the sports
    users = []
    for st in sorted((ROOT / "sports").glob("*/sport.toml")):
        sport = st.parent.name
        d = tomllib.loads(st.read_text())
        arm, body = (d.get("arm") or {}).get("body"), (d.get("body") or {}).get("name")
        legs = (d.get("legs") or {}).get("body")
        if not arm and not body and not legs:
            text = st.read_text()
            hit = [r for r, pat in HINTS.items() if re.search(pat, text)]
            if hit:
                W(f"sports/{sport}: its robot looks like {hit} but sport.toml references no library robot "
                  "([arm] body / [body]): its limits are not on the shared path yet")
            continue
        users.append(sport)
        name = arm or legs or body
        if name not in robots:
            F(f"S1 sports/{sport}: {name!r} is not a library robot {list(robots)}")
            continue
        code = code_of(st.parent)
        allc = "\n".join(code.values())
        imports = re.search(r"from bodies import [^\n]*\b(limits|servo|load_body)\b|import bodies\.(limits|servo)\b|"
                            r"from bodies\.(limits|servo) import", allc)
        if not imports:
            F(f"S2 sports/{sport}: references {name} but imports no bodies.limits / bodies.servo / load_body")
        if arm and not (("JerkLimiter" in allc and "TorqueRateLimiter" in allc) or "Servo(" in allc):
            F(f"S2 sports/{sport}: [arm] {name}: the arm's setpoints and torques do not go through "
              "JerkLimiter + TorqueRateLimiter (or servo.Servo)")
        if legs and not ("Actuators(" in allc and "WalkCommand(" in allc):
            F(f"S2 sports/{sport}: [legs] {name}: the legs' motors and walking command do not go through "
              "servo.Actuators and servo.WalkCommand")
        if body and not (".rig(" in allc or "Servo(" in allc):
            F(f"S2 sports/{sport}: [body] {name}: the robot is not driven through its rig (rig.apply) or servo.Servo")
        for p, s in code.items():
            rel = p.relative_to(ROOT)
            try:
                tree = ast.parse(s)
            except SyntaxError as e:
                F(f"S3 {rel}: does not parse ({e})")
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.ClassDef) and n.name in sources.TRUSTED:
                    F(f"S3 {rel}:{n.lineno}: defines its own {n.name} (the library's is the only one)")
                if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                        txt = ast.unparse(t)
                        if re.match(r"^(AL|SV|limits|servo|bodies\.limits|bodies\.servo)\.", txt) or ".servo." in txt:
                            F(f"S3 {rel}:{n.lineno}: assigns {txt} (patches the limit path)")
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "scaled":
                    k = n.args[0] if n.args else None
                    if isinstance(k, ast.Constant) and isinstance(k.value, (int, float)):
                        if k.value > 1:
                            F(f"S3 {rel}:{n.lineno}: loosens the limits (scaled({k.value}))")
                    else:
                        W(f"{rel}:{n.lineno}: scaled() with a non-literal factor: make sure it is <= 1")
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "setattr" and n.args and \
                        ast.unparse(n.args[0]) in ("AL", "SV", "limits", "servo"):
                    F(f"S3 {rel}:{n.lineno}: setattr on the limit path")
            if body and re.search(r"\.ctrl\[[^\]]*\]\s*=", s):
                W(f"{rel}: a [body] sport writes .ctrl itself: only its own non-robot actuators may be written so")
    for m in warns:
        print("WARN [robot limits]", m)
    for m in fails:
        print("FAIL [robot limits]", m)
    print(f"robot limits: {len(robots)} library robots, sports on the shared path: {users or 'none'}"
          + ("" if fails else "; ok"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
