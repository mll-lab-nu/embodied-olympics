"""What the instruction says about a robot, read from the robot library and the seat's robot model (the unified
instruction of 10-30, chapter 4): the actuated joints and their groups, the physics step and the actuator latency.
Nothing here is written per robot or per sport: every value comes from a file.

    joints(model_path) -> list[str]          the actuated joints of an MJCF model (its actuators' joints; without
                                             actuators every joint that is not a free joint), in model order
    groups(names) -> list[(group, sides, n)] the joints by body part, from the words of their names (head, arm, waist,
                                             leg; sides 2 when the part has a left and a right with the same count);
                                             [] when a joint fits no part (the instruction then gives the count only)
    joint_text(names) -> str                 "23 actuated joints (head 2, arms 2 × 4, waist 1, legs 2 × 6)"
    body_decl(name) -> dict                  bodies/<name>/body.toml (empty when the robot library has no entry)
    action_latency_ms(name) -> float | None  [realism] action_latency_ms (the body-realism rule's actuator latency;
                                             None: the body declares none)
    physics_dt_s(name) -> float | None       [controller] physics_dt_s (the PD / physics step; None: not declared)
    legged(name) -> bool                     the robot walks: [body] kind legs / legged, or a [limits.leg] group
    camera_joints(model_path) -> dict        {camera: the actuated joints that move it} for every <camera> of the
                                             model (the joints between its link and the robot's root; [] when no
                                             actuated joint moves it)
"""
from __future__ import annotations

import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEGGED_KINDS = ("legs", "legged")
# the body part a joint belongs to, by the words of its name (anatomy, not robots: the same for every humanoid)
PARTS = (("head", ("head", "neck")),
         ("arm", ("shoulder", "elbow", "wrist", "arm", "hand")),
         ("waist", ("waist", "torso", "trunk", "spine")),
         ("leg", ("hip", "knee", "ankle", "leg", "foot", "toe")))
PLURAL = {"head": "head", "arm": "arms", "waist": "waist", "leg": "legs"}


def body_decl(name: str | None) -> dict:
    if not name:
        return {}
    f = REPO / "bodies" / str(name) / "body.toml"
    try:
        return tomllib.loads(f.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def joints(model_path: str | Path | None) -> list[str]:
    if not model_path:
        return []
    try:
        root = ET.parse(str(model_path)).getroot()
    except (OSError, ET.ParseError):
        return []
    named = [j.get("name") for j in root.iter("joint") if j.get("type", "hinge") != "free" and j.get("name")]
    act = root.find("actuator")
    if act is not None:
        driven = [a.get("joint") for a in act if a.get("joint")]
        if driven:
            order = {n: i for i, n in enumerate(named)}
            return sorted(dict.fromkeys(driven), key=lambda n: order.get(n, len(order)))
    return named


def _part(name: str) -> str | None:
    words = re.split(r"[^a-z]+", name.lower())
    for part, keys in PARTS:
        if any(k in w for w in words for k in keys):
            return part
    return None


def part_of(name: str) -> str | None:
    """The body part of a joint by the words of its name (head, arm, waist, leg), None when it fits none."""
    return _part(name)


def _side(name: str) -> str | None:
    words = re.split(r"[^a-z]+", name.lower())
    if words and words[0] in ("left", "l"):
        return "left"
    if words and words[0] in ("right", "r"):
        return "right"
    return None


def groups(names: list[str]) -> list[tuple[str, int, int]]:
    """[(part, sides, per side)]: sides 2 when the part's joints split evenly into left and right, else 1."""
    if not names:
        return []
    by: dict = {}
    for n in names:
        p = _part(n)
        if p is None:
            return []
        by.setdefault(p, []).append(n)
    out = []
    for part, _ in PARTS:
        js = by.get(part)
        if not js:
            continue
        left = [n for n in js if _side(n) == "left"]
        right = [n for n in js if _side(n) == "right"]
        if left and len(left) == len(right) and len(left) + len(right) == len(js):
            out.append((part, 2, len(left)))
        else:
            out.append((part, 1, len(js)))
    return out


def joint_text(names: list[str]) -> str | None:
    if not names:
        return None
    gs = groups(names)
    head = f"{len(names)} actuated joint{'' if len(names) == 1 else 's'}"
    if not gs:
        return head
    parts = [(f"{PLURAL[p]} 2 × {n}" if sides == 2 else f"{p} {n}") for p, sides, n in gs]
    return f"{head} ({', '.join(parts)})"


def action_latency_ms(name: str | None) -> float | None:
    v = (body_decl(name).get("realism") or {}).get("action_latency_ms")
    return float(v) if v is not None else None


def physics_dt_s(name: str | None) -> float | None:
    v = (body_decl(name).get("controller") or {}).get("physics_dt_s")
    return float(v) if v is not None else None


def camera_joints(model_path: str | Path | None) -> dict[str, list[str]]:
    """{camera name: the actuated joints between its link and the model's root, root first} for every <camera> of an
    MJCF model (the seat's robot model): moving those joints moves the camera. A free joint is the robot's floating
    base, not a joint the seat drives; a joint without an actuator is not counted either."""
    if not model_path:
        return {}
    try:
        root = ET.parse(str(model_path)).getroot()
    except (OSError, ET.ParseError):
        return {}
    driven = set(joints(model_path))
    out: dict[str, list[str]] = {}

    def walk(el, chain):
        own = [j.get("name") for j in el.findall("joint") if j.get("type", "hinge") != "free" and j.get("name")]
        chain = chain + [j for j in own if j in driven]
        for i, cam in enumerate(el.findall("camera")):
            out[cam.get("name") or f"{el.get('name', 'camera')}_{i}"] = list(chain)
        for b in el.findall("body"):
            walk(b, chain)

    for wb in root.iter("worldbody"):
        walk(wb, [])
    return out


def legged(name: str | None) -> bool:
    b = body_decl(name)
    return (b.get("body") or {}).get("kind") in LEGGED_KINDS or isinstance((b.get("limits") or {}).get("leg"), dict)


__all__ = ["joints", "groups", "joint_text", "body_decl", "action_latency_ms", "physics_dt_s", "legged", "camera_joints",
           "part_of"]
