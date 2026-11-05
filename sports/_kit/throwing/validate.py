"""Model-free validation of a throwing event (docs/construction_zh.md step 4): the reference player, simple baselines
and the reference with one capability weakened (two strengths each), in single-format matches against each level,
over 20 seeds per level (construction v2: baselines per level, capability
sensitivity paired on the seed: the paired difference and its 95 % interval). Every match is the sport's own (core/local.py play, the low level, no images); a player is the
sport's built-in Reference wrapped by what it changes.

  reference      the built-in Reference (its standing technique, aimed by its measured release heading)
  stand_release  baseline: stands in its stand and lets go (a fixed action)
  arm_swing      baseline: swings the throwing arm alone at its speed limits and lets go (the boundary's throw)
  random         the built-in Random (the reference's technique at a random tempo and facing; at the high level a
                 random library entry): a check player, not a simple program (it holds the technique)
  fixed          baseline: the reference without its feedback (the same throw every trial, never turned by the
                 measured release heading); at the high level the standing entry straight down the sector
  idle           skill necessity: never throws (the only action is the core skill)
  replica        the noise floor: the reference aiming 0.01 deg off (nothing that matters changes)
  noise:SIGMA    perception (a1): the measured release heading it aims by has SIGMA deg of noise
  offset:DEG     the rules (b1): it aims DEG off the sector's middle
  late:STEPS     real time (a4): each plan after the first reaches the simulator STEPS control steps late
  release:MS     the release's timing (a2): every plan's release_s MS ms later (negative: earlier); nothing else changes
  waist:F        the whole body (a3): its waist moves F of the technique's way from the stand
  skill          the engineer's reference program: the reference strategy picks each request (as the competition
                 test), the reference skill (lowlevel/reference/throw.py) delivers it
  skill:replica  its noise floor (0.01 deg off)
  skill:angle:DEG  physics (a2) at the low level: the program asks its skill for a release angle DEG off the
                 strategy's (it misjudges the best release angle)
  high:CONFIG    the same at the high level (high:reference, high:angle:DEG: physics (a2): the release angle it asks
                 for is DEG off its technique's, the planner throws the library's nearest)

    python3 -m kit.throwing.validate sports/<event>/plugin.py [--seeds N] [--workers N] [--configs a,b,...] [--levels 1,2]
        [--out FILE] [--screen DIR --batch low|skill|high] [--rows FILE: convert an earlier --out]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os

import numpy as np

SEED0 = 2000                     # validation seeds: 2000, 2001, ... (not the official ones)
LEVELS = (1, 2, 3)
CONFIGS = ("reference", "stand_release", "arm_swing", "random", "noise:5", "noise:15", "offset:8", "offset:15",
           "late:3", "late:10", "waist:0.7", "waist:0.4")


def players_module(plugin: str):
    path = os.path.join(os.path.dirname(os.path.abspath(plugin)), "builtin_players.py")
    spec = importlib.util.spec_from_file_location("builtin_players_validate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Wrapped:
    """The Reference with one capability weakened (see the module's list)."""

    def __init__(self, base, kind: str, x: float, spec: dict, seed: int):
        self.base, self.kind, self.x, self.spec = base, kind, x, spec
        self.g = np.random.default_rng(seed + 7)
        self.queue: list = []
        self.waist = spec["robot"]["groups"]["waist"]
        self.stand = np.asarray(spec["robot"]["stand"], float)

    def act(self, view):
        st = view["state"]
        body = st.get("body") or {}
        if self.kind == "fixed" and body.get("last_release"):
            view = {**view, "state": {**st, "body": {**body, "last_release": None}}}
        if self.kind == "noise" and body.get("last_release"):
            view = {**view, "state": {**st, "body": {**body, "last_release": {
                **body["last_release"], "heading": body["last_release"]["heading"] + float(self.g.normal(0, self.x))}}}}
        cmd = self.base.act(view)
        if cmd is None:
            return self.due(st)
        if self.kind == "angle" and cmd["type"] == "throw":
            cmd = {**cmd, "angle": round(cmd["angle"] + self.x, 3)}
        if self.kind in ("offset", "replica") and cmd["type"] in ("stance", "throw"):
            key = "facing" if cmd["type"] == "stance" else "heading"
            cmd = {**cmd, key: round(cmd[key] + self.x, 3)}
        if self.kind == "waist" and cmd["type"] == "plan":
            rows = np.asarray(cmd["rows"], float)
            rows[:, self.waist] = self.stand[self.waist] + self.x * (rows[:, self.waist] - self.stand[self.waist])
            qd = np.asarray(cmd["qd"], float)
            qd[:, self.waist] *= self.x
            cmd = {**cmd, "rows": np.round(rows, 4).tolist(), "qd": np.round(qd, 3).tolist()}
        if self.kind == "release" and cmd["type"] == "plan" and cmd.get("release_s", -1.0) >= 0:
            cmd = {**cmd, "release_s": round(max(0.0, cmd["release_s"] + self.x / 1000.0), 4)}
        if self.kind == "late" and cmd["type"] == "plan" and cmd.get("k0", 0) > int(st.get("step", 0)) + 20:
            self.queue.append((cmd["k0"] + int(self.x), cmd))        # a later part: it arrives late
            return self.due(st)
        return cmd

    def due(self, st):
        k = int(st.get("step", 0))
        for item in self.queue:
            if item[0] <= k:
                self.queue.remove(item)
                return item[1]
        return None


class Skilled:
    """The engineer's reference program (the module's `skill`): on its trial's first observation the reference strategy
    (builtin_players.Reference's choice at the high level, as sports/_kit/throwing/lowlevel.py's competition test) picks the
    request and the reference skill's throw() answers it, angle + `angle` deg; step() answers every later one."""

    def __init__(self, spec: dict, seed: int, plugin: str, angle: float = 0.0):
        self.bp, self.spec, self.angle, self.round = players_module(plugin), spec, angle, None
        self.strategy = self.bp.Reference({**spec, "action_level": "high"}, "A", seed)
        path = os.path.join(os.path.dirname(os.path.abspath(plugin)), "lowlevel", "reference", "throw.py")
        mod = importlib.util.spec_from_file_location(f"reference_skill_{id(self)}", path)
        self.skill = importlib.util.module_from_spec(mod)
        mod.loader.exec_module(self.skill)               # its own module state (one trial's plan at a time)

    def act(self, view):
        st = view["state"]
        if not (st.get("trial") or {}).get("yours"):
            return None
        if st.get("round") != self.round:
            self.round = st.get("round")
            _, facing, entry = self.strategy.choose(st)
            req = self.bp.throw(entry, facing)
            return self.skill.throw(req["speed"], req["angle"] + self.angle, req["heading"], state=st, spec=self.spec)
        return self.skill.step(state=st, spec=self.spec)


class Idle:
    """Skill necessity: a player that never acts (each of its trials ends at the trial's time cap)."""

    def act(self, view):
        return None


class Fixed:
    """A baseline of one plan per trial: stand_release (the stand, let go at 0.5 s) or arm_swing (the throwing arm's
    shoulder pitch from back to front at its speed limit, let go halfway)."""

    def __init__(self, kind: str, spec: dict, stance: dict):
        self.kind, self.spec, self.stance, self.round, self.sent = kind, spec, stance, None, 0

    def act(self, view):
        st = view["state"]
        if not (st.get("trial") or {}).get("yours"):
            return None
        if st.get("round") != self.round:
            self.round, self.sent = st.get("round"), 0
        self.sent += 1
        if self.sent == 1:
            return {"type": "stance", **self.stance}
        if self.sent > 2:
            return None
        robot = self.spec["robot"]
        stand = np.asarray(robot["stand"], float)
        if self.kind == "stand_release":
            return {"type": "plan", "rows": [stand.round(4).tolist()] * 60, "release_s": 0.5}
        names = [j["name"] for j in robot["joints"]]
        i = names.index("right_shoulder_pitch_joint")
        lo, hi = robot["joints"][i]["range"]
        step = robot["joints"][i]["max_speed"] / 100 * 0.95
        back = np.arange(stand[i], max(lo, 1.0) + 1e-9, step)[1:]                 # up and back (positive pitch)
        fore = np.arange(back[-1] if len(back) else stand[i], max(lo, -2.5), -step)[1:]
        rows = [stand.copy() for _ in range(len(back) + len(fore) + 30)]
        for r, v in zip(rows, list(back) + list(fore) + [fore[-1]] * 30):
            r[i] = v
        return {"type": "plan", "rows": np.round(rows, 4).tolist(), "release_s": round((len(back) + len(fore) / 2) / 100, 3)}


def make_player(variant: str, spec: dict, seed: int, plugin: str):
    """The player of a config (the module's list, without its "high:") at the seat spec's action level."""
    bp = players_module(plugin)
    kind, _, x = variant.partition(":")
    if kind == "skill":                           # skill, skill:replica (0.01 deg), skill:angle:DEG
        return Skilled(spec, seed, plugin, 0.01 if x == "replica" else float(x.partition(":")[2] or 0.0))
    if kind in ("stand_release", "arm_swing"):
        T = bp.TECHNIQUE
        return Fixed(kind, spec, {"x": T["x"], "y": T["y"], "facing": T["facing"]})
    if kind == "random":
        return bp.Random(spec, "A", seed)
    if kind == "idle":
        return Idle()
    player = bp.Reference(spec, "A", seed)
    if kind != "reference":
        player = Wrapped(player, kind, float(x or {"replica": 0.01}.get(kind, 0.0)), spec, seed)
    return player


def one(args):
    plugin, config, level, seed = args
    action, config = ("high", config[5:]) if config.startswith("high:") else ("low", config)
    from core.episode import load_plugin
    from core.local import play, seat_spec
    from core.sport import MatchConfig
    sport = load_plugin(plugin)
    cfg = MatchConfig(sport=sport.name, format="single", seats=("A",), seed=seed, first="A", action_level=action,
                      level=level)
    player = make_player(config, seat_spec(sport, cfg, "A", plugin=plugin), seed, plugin)
    r = play(sport, cfg, {"A": player}, render=False, plugin=plugin)
    f = r.get("final_fields") or {}
    me = (f.get("bibs") or {}).get("A")
    marks = [t["mark"] for t in f.get("trials", []) if t["bib"] == me and t["mark"] is not None]
    best = max(marks) if marks else 0.0
    ref = f.get("reference_m") or 0.0
    field = [t for t in f.get("trials", []) if t["bib"] != me]          # the scripted athletes' trials
    return {"config": ("high:" if action == "high" else "") + config, "level": level, "seed": seed, "won": r.get("winner") == "A", "best_m": best,
            "score": round(best / ref, 4) if ref else 0.0, "valid": len(marks),
            "field_best_m": max((t["mark"] or 0.0 for t in field), default=0.0),
            "field_valid": round(sum(t["mark"] is not None for t in field) / max(len(field), 1), 3)}


def reference_match(plugin: str, format: str = "single", level: int | None = None, seed: int = 1,
                    perception: str = "truth") -> dict:
    """sport.toml [reference] match (tools/check stage 5, docs/screening/README.md "Reference check"): one final of the
    sport's [players] reference at the low level (the only one offered: its standing technique's plans) against the
    scripted athletes at `level`. The reference reads no image (it aims by its measured release heading and does not see the wind), so its truth and
    camera versions are the same player; "camera" only draws the images it is offered. Report: its valid trials and
    its falls, over its trials."""
    from core.episode import load_plugin
    from core.local import play, seat_spec
    from core.sport import MatchConfig
    sport = load_plugin(plugin)
    cfg = MatchConfig(sport=sport.name, format=format, seats=("A",), seed=seed, first="A", action_level="low",
                      level=level)
    player = players_module(plugin).Reference(seat_spec(sport, cfg, "A", plugin=plugin), "A", seed)
    r = play(sport, cfg, {"A": player}, render=perception == "camera", plugin=plugin)
    f = r.get("final_fields") or {}
    me = f["bibs"]["A"]
    best = {}
    for t in f["trials"]:
        best[t["bib"]] = max(best.get(t["bib"], 0.0), t["mark"] or 0.0)
    mine = [t for t in f["trials"] if t["bib"] == me]
    fouls = [t["foul"] for t in mine if t["foul"]]
    return {"won": r.get("winner") == "A", "scores": [best.get(me, 0.0), max((v for b, v in best.items() if b != me), default=0.0)],
            "report": {"valid trials": [len(mine) - len(fouls), len(mine)],
                       "falls": [sum("fell" in x for x in fouls), len(mine)]}}


BATCHES = ("low", "skill", "high")     # one reference program each: the built-in Reference (low), `skill`, high:reference


def batch_of(config: str) -> tuple[str, str]:
    """(batch, variant) of a config: the batch's prefix dropped, `skill` alone is that batch's reference."""
    if config.startswith("high:"):
        return "high", config[5:]
    if config == "skill" or config.startswith("skill:"):
        return "skill", config[6:] or "reference"
    return "low", config


def write_screen(rows: list[dict], data: str, batch: str) -> int:
    """One batch's rows as tools/screen result files (DATA/runs/<variant>/L<level>_s<seed>/result.json, read by
    tools/screen/gates.py, which pairs every variant with the batch's one reference); point share = the continuous
    score (best mark / reference_m)."""
    n = 0
    for r in rows:
        b, v = batch_of(r["config"])
        if b != batch:
            continue
        d = os.path.join(data, "runs", v, f"L{r['level']}_s{r['seed']}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "result.json"), "w") as f:
            json.dump({"variant": v, "format": "single", "level": r["level"], "seed": r["seed"], "first": None,
                       "action_level": "high" if b == "high" else "low", "batch": b,
                       "winner": "A" if r["won"] else None,
                       "summary": {"won": r["won"], "point_share": r["score"], "best_m": r["best_m"],
                                   "valid": r["valid"]}}, f)
        n += 1
    return n


def summary(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        o = out.setdefault(r["config"], {}).setdefault(f"L{r['level']}", {"n": 0, "won": 0, "score": [], "valid": []})
        o["n"] += 1
        o["won"] += r["won"]
        o["score"].append(r["score"])
        o["valid"].append(r["valid"])
    for c in out.values():
        for o in c.values():
            s = np.array(o.pop("score"))
            o["win_rate"] = round(o["won"] / o["n"], 2)
            o["score_mean"] = round(float(s.mean()), 3)
            o["score_ci95"] = round(float(1.96 * s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0, 3)
            o["valid_mean"] = round(float(np.mean(o.pop("valid"))), 2)
    refs = {"low": "reference", "skill": "skill", "high": "high:reference"}
    ref = {(r["config"], r["level"], r["seed"]): r["score"] for r in rows if r["config"] in refs.values()}
    for c, by in out.items():                          # paired on the seed: the config's score minus its batch's reference's
        base = refs[batch_of(c)[0]]
        for lv, o in by.items():
            d = np.array([r["score"] - ref[(base, r["level"], r["seed"])] for r in rows
                          if r["config"] == c and f"L{r['level']}" == lv and (base, r["level"], r["seed"]) in ref])
            if c not in refs.values() and len(d) > 1:
                o["paired_diff"] = round(float(d.mean()), 3)
                o["paired_ci95"] = round(float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), 3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("plugin")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--levels", help="comma list for every config (default: all levels for the reference and the "
                    "baselines, L1 for the weakenings)")
    ap.add_argument("--out")
    ap.add_argument("--screen", help="also write the rows of --batch as tools/screen result files here")
    ap.add_argument("--batch", default="low", choices=BATCHES)
    ap.add_argument("--rows", help="take the rows from an earlier --out file instead of playing")
    a = ap.parse_args()
    if a.rows:
        with open(a.rows) as f:
            rows = json.load(f)["rows"]
        print(write_screen(rows, a.screen, a.batch), "result files")
        return
    jobs = []
    for c in a.configs.split(","):
        levels = LEVELS if c.split(":")[-1] in ("reference", "stand_release", "arm_swing", "random", "fixed",
                                                 "replica", "idle", "skill") else (1,)
        levels = tuple(int(v) for v in a.levels.split(",")) if a.levels else levels
        jobs += [(a.plugin, c, lv, SEED0 + s) for lv in levels for s in range(a.seeds)]
    with mp.Pool(a.workers) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    rep = {"seeds": a.seeds, "matches": len(rows), "summary": summary(rows), "rows": rows}
    if a.screen:
        write_screen(rows, a.screen, a.batch)
    text = json.dumps(rep["summary"], indent=1)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1)
    print(text)


if __name__ == "__main__":
    main()
