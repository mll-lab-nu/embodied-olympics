"""curling's model-free screening hooks (tools/screen, turn protocol; docs/screening/curling.md section 6).

Variants (the first seat, A, against the scripted team of the level; `match` format). A variant name ending in
`_truth` reads the true stone positions instead of the house camera (perception "truth": the screening rule reads
the simple baselines with the truth first and re-runs a winning one with the cameras); every other variant sees what
a model sees (the observation's house tile, builtin_players.perceive).

  reference     the built-in reference player (builtin_players.Reference: plan() searches its shots on its own model
                of the sheet, valued by the match's win chance, on the ice it learns from the reply image of its own
                throws, review()); reference_truth: the same player (Ref) reading the true stones
  replica       the reference with every throw's angle +0.01 deg (the noise floor of the gates: same player, a hair off)
  fixed         always the draw to the button on the documented ice (kd = 1); looks at nothing
  rule          one rule: from the 6th stone of the end, a takeout of their shot stone (at 2.2 m/s at the stone),
                else the fixed draw
  hit           the takeout-only program of the step-5 review (C4): their stone nearest the tee within the house + 0.6 m
                hit at 2.0 m/s at its centre (documented ice, ccw), else a draw to the button
  hit_cal       the same on the ice it learns from its own throws (as the reference)
  greedy        curling-2's reference (the Season-1 one-step plan, builtin_players.basic: their shot stone taken out
                along a clear path, else a draw to the free spot nearest the button) on the documented ice
  throwaway     every stone thrown away short of the hog line (removed, touches nothing): the necessity check
Sensitivity (Ref: builtin_players.Reference's own act() and review(), its skill unchanged, one impairment at its
place): a1_w / a1_s position noise 2 / 7 cm on every stone it reads (see()); a2_w / a2_s the kd it plans with, the
learnt one moved halfway / all the way back to the documented kd = 1 (Ice; its uncertainty and fits as learnt);
b2_w no win table (wp() replaced by the lead in points: a finished end is worth its points, mid-end the score if it
ended now); b2_s no search (no ctx: basic() only); c1_w / c1_s a calibration bias of its throws: every release
+0.5% / +1% faster and +0.05 / +0.1 deg off its command (the player plans, and learns the ice, from the command it
sent; speed clipped to the action range); c2_w / c2_s its stones lose their spin (a robot that cannot turn the
handle: the delivery's spin set to none, so the stone curls a random way, D10) one throw in two / every throw
(patch_match: the world's delivery of seat A). The capability evidence of the report comes from the research
yardstick R* (Chi Gui, 2026-10-12): these impairments of the built-in reference measure its own strategy as much as
the match.

Every program aims from the release point (curling_g1: builtin_players.Path.aim, release_point).
speedup(): the 1 ms stepping loop (curling.Sheet._run) replaced by fastsim.c, compiled into /tmp; bit-identical to the
Python loop (its self-test runs first; any difference, or no C compiler, keeps the Python loop).
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
from pathlib import Path

import numpy as np

import builtin_players as B

FORMAT = "match"
ACTION_LEVEL = "high"                 # the throw (curling_g1: the platform's skill and the G1 deliver it)
DELAY = 0
TRUTH_OF = {"rule": "rule_truth", "hit": "hit_truth", "hit_cal": "hit_cal_truth", "greedy": "greedy_truth"}
                                      # the baselines that read the stones, and their true-position variants (fixed and
                                      # throwaway read nothing)
LEVELS = [2, 3, 4]                    # sport.toml [official] levels (level 1 is the warm-up level; 4 the BOSS)
REFERENCE = "reference"
REPLICAS = ["replica"]                # aims 0.01 deg off
BASELINES = ["fixed", "rule", "hit", "hit_cal", "greedy"]
NECESSITY = ["throwaway"]
SENSITIVITY = {"a1": ["a1_w", "a1_s"], "a2": ["a2_w", "a2_s"], "b2": ["b2_w", "b2_s"], "c1": ["c1_w", "c1_s"],
               "c2": ["c2_w", "c2_s"]}
NO_SPIN = {"c2_w": 0.5, "c2_s": 1.0}     # the share of seat A's throws that lose their spin

TEE = (0.0, B.TEE_Y)


def true_stones(state):
    """[(x, y, colour)] of a render state (CurlingMatch.render_state / apply's "after": stone id < 5 is the yellow
    team's, the player's; unused slots wait off the sheet at y < 0), in its order (as refcheck.Truth reads them)."""
    return [(p[0], p[1], "yellow" if i < 5 else "red") for i, p in enumerate(state["mocap_pos"]) if p[1] > 0.0]


class Program:
    """A screening program: act() reads the stones (camera or truth), plan() picks the throw; review() learns the
    ice from the reply image of its own throw (the camera variants; truth: the stones at rest from the match)."""

    calibrates = False
    looks = True

    def __init__(self, spec, seat, seed, truth=False):
        self.cam = next(c for c in spec["cameras"] if c["name"] == "house")
        self.truth = truth
        self.ice = B.IceFit()
        self.pending = None
        self.m = None                                         # the match (truth variants, set by augment_view)

    def kd(self):
        return self.ice.kd if self.calibrates else 1.0

    def read(self, view):
        if self.truth:
            return list(view["observation"]["_stones"])
        return B.perceive(B.house_image(view["observation"]), self.cam)

    def act(self, view):
        st = view["state"]
        stones = self.read(view) if self.looks else []
        v, a, spin = self.plan(stones, st)
        cmd = (round(float(v), 6), round(float(a), 6), spin)
        self.pending = {"cmd": cmd, "before": stones}
        return {"type": "throw", "speed": cmd[0], "angle": cmd[1], "spin": spin}

    def review(self, reply):
        p, self.pending = self.pending, None
        if not self.calibrates or p is None or not B.clean(reply.get("your_throw")):
            return "screening program", "same program"
        if self.truth:
            after = getattr(self.m, "_screen_after", None)
            if after is None:
                return "screening program", "same program"
            stones = true_stones(after)
        else:
            obs = reply.get("observation") or {}
            if not obs.get("image_png_b64"):
                return "screening program", "same program"
            stones = B.perceive(B.house_image(obs), self.cam)
        rest = B.new_stone(p["before"], stones, "yellow")
        if rest is not None:
            self.ice.observe(*p["cmd"], rest)
        return "screening program", f"same program, kd {self.ice.kd:.4f}"


class Fixed(Program):
    looks = False

    def plan(self, stones, st):
        v, a = B.path("ccw").aim(*TEE, 0.0)
        return v, a, "ccw"


class Rule(Program):
    def plan(self, stones, st):
        house = sorted((B.dist_tee(x, y), i) for i, (x, y, t) in enumerate(stones) if B.dist_tee(x, y) < B.HOUSE_R + B.R)
        if house and stones[house[0][1]][2] == "red" and int(st.get("throw_in_end") or 1) > 5:
            x, y, _ = stones[house[0][1]]
            a = B.path("ccw").aim(x, y, 2.2)
            if a:
                return a[0], a[1], "ccw"
        v, a = B.path("ccw").aim(*TEE, 0.0)
        return v, a, "ccw"


class Hit(Program):
    def plan(self, stones, st):
        kd = self.kd()
        theirs = sorted((B.dist_tee(x, y), x, y) for x, y, t in stones
                        if t == "red" and B.dist_tee(x, y) < B.HOUSE_R + B.R + 0.6)
        if theirs:
            _, x, y = theirs[0]
            a = B.path("ccw", kd).aim(x, y, 2.0, v_max=B.PATH_V)       # clipped to V_MAX, as the original
            v, ang = (min(a[0], B.V_MAX), a[1]) if a else (3.0, 0.0)
        else:
            v, ang = B.path("ccw", kd).aim(*TEE, 0.0)
        return v, ang, "ccw"


class HitCal(Hit):
    calibrates = True


def legacy_basic(stones, mine, fgz=False, kd=1.0):
    """curling-2's reference plan (builtin_players.basic as it was until curling-3, frozen here as a baseline): their
    shot stone taken out along a path checked only up to where the stone is 0.15 m/s faster than at the target (so a
    guard in front of the house is not seen), else a draw to the free spot nearest the button along a clear path,
    else a takeout through traffic (outside the free guard zone) or a draw to the button."""
    house = sorted((B.dist_tee(x, y), i) for i, (x, y, t) in enumerate(stones) if B.dist_tee(x, y) < B.HOUSE_R + B.R)
    if house and stones[house[0][1]][2] != mine:
        for i in [i for _, i in house if stones[i][2] != mine][:3]:
            x, y, _ = stones[i]
            for spin in ("ccw", "cw"):
                for v_at in (2.2, 1.6):
                    a = B.path(spin, kd).aim(x, y, v_at)
                    if a is not None and B._clear(B.path(spin, kd).points(a[0], a[1], v_end=v_at + 0.15), stones,
                                                  skip=i):
                        return a[0], a[1], spin
    for sx, sy in B.SPOTS:
        if any(math.hypot(sx - x, sy - y) < 2 * B.R + 0.04 for x, y, _ in stones):
            continue
        for spin in ("ccw", "cw"):
            a = B.path(spin, kd).aim(sx, sy, 0.0)
            if a is None or abs(a[1]) > 5.0:
                continue
            if B._clear(B.path(spin, kd).points(a[0], a[1]), stones):
                return a[0], a[1], spin
    if house and not fgz:
        x, y, _ = stones[house[0][1]]
        a = B.path("ccw", kd).aim(x, y, 2.4)
        if a is not None:
            return a[0], a[1], "ccw"
    a = B.path("ccw", kd).aim(0.0, B.TEE_Y, 0.0)
    return a[0], a[1], "ccw"


class Greedy(Program):
    def plan(self, stones, st):
        return legacy_basic(stones, "yellow", fgz=int(st.get("throw_in_end") or 99) <= 5, kd=1.0)


class ThrowAway(Program):
    looks = False

    def plan(self, stones, st):
        return B.THROW_AWAY[:3]


class Ice(B.IceFit):
    """IceFit with the learnt kd moved toward the documented kd = 1 by the factor cal (a2: 0.5 halved, 0 not used);
    its fits and uncertainty (sd) are the learnt ones."""

    def __init__(self, cal=1.0):
        super().__init__()
        self.cal = cal

    def observe(self, v0, angle_deg, spin, rest):
        k = super().observe(v0, angle_deg, spin, rest)
        if self.cal != 1.0:
            self.kd = round(1.0 + self.cal * (self.kd - 1.0), 5)
        return k


def points(d, *_a, **_k):
    """b2_w's wp(): the lead in points (no win table), plus 100 to keep every value above search()'s start (-1); a
    constant changes no decision."""
    return 100.0 + float(d)


class Ref(B.Reference):
    """builtin_players.Reference itself (its act() and review(): perception, ice learning, plan()) with the screening
    impairments at their places: see() (truth: the true stones, refcheck.Truth's convention; sigma: noise on every
    stone it reads), the ice (Ice: cal), the value (no_wp: wp() is points() while it plans) and the plan (basic: no
    ctx while it plans, so plan() is basic())."""

    def __init__(self, spec, seat, seed, truth=False, sigma=0.0, cal=1.0, no_wp=False, basic=False, bias=(0.0, 0.0)):
        super().__init__(spec, seat, seed)
        self.truth, self.sigma, self.bias = truth, sigma, bias
        self.g = np.random.default_rng([int(seed), 7, 3])
        self.ice = Ice(cal)
        self.swap = {"wp": points} if no_wp else {"context": lambda st, tie=0.0: None} if basic else {}
        self.m = None                                         # the match (truth, set by augment_view)

    def see(self, obs):
        st = list(obs["_stones"]) if self.truth else super().see(obs)
        if self.sigma:
            st = [(x + float(self.g.normal(0, self.sigma)), y + float(self.g.normal(0, self.sigma)), t)
                  for x, y, t in st]
        return st

    def act(self, view):
        old = {k: getattr(B, k) for k in self.swap}
        for k, f in self.swap.items():
            setattr(B, k, f)
        try:
            a = super().act(view)
        finally:
            for k, f in old.items():
                setattr(B, k, f)
        if self.bias != (0.0, 0.0) and a.get("type") == "throw":
            a = {**a, "speed": round(min(3.2, a["speed"] * (1.0 + self.bias[0])), 6),
                 "angle": round(max(-5.0, min(5.0, a["angle"] + self.bias[1])), 6)}
        return a

    def review(self, reply):
        after = getattr(self.m, "_screen_after", None) if self.truth else None
        if after is not None:                                 # the reply image of my throw at rest, as true stones
            reply = {**reply, "observation": {"image_png_b64": "-", "tiles": [{"camera": "house"}],
                                              "_stones": true_stones(after)}}
        return super().review(reply)


class Replica(B.Reference):
    """The built-in reference with every throw aimed 0.01 deg off (its plan and its ice learning are unchanged)."""

    def act(self, view):
        a = super().act(view)
        return {**a, "angle": round(a["angle"] + 0.01, 6)}


def make_player(variant, spec, seat, seed, delay, opts):
    truth = variant.endswith("_truth")
    name = variant[:-len("_truth")] if truth else variant
    if name == "reference" and not truth:
        return B.Reference(spec, seat, seed)                 # the built-in player itself, unchanged
    if name == "replica" and not truth:
        return Replica(spec, seat, seed)                     # the same player, 0.01 deg off
    kw = {"truth": truth}
    ref = {"reference": {}, "a1_w": {"sigma": 0.02}, "a1_s": {"sigma": 0.07}, "a2_w": {"cal": 0.5},
           "a2_s": {"cal": 0.0}, "b2_w": {"no_wp": True}, "b2_s": {"basic": True},
           "c1_w": {"bias": (0.005, 0.05)}, "c1_s": {"bias": (0.01, 0.1)}, "c2_w": {}, "c2_s": {}}
    if name in ref:
        return Ref(spec, seat, seed, **kw, **ref[name])
    cls = {"fixed": Fixed, "rule": Rule, "hit": Hit, "hit_cal": HitCal, "greedy": Greedy, "throwaway": ThrowAway}
    return cls[name](spec, seat, seed, **kw)


def patch_match(m, variant, opts):
    """c2_w / c2_s: seat A's deliveries lose their spin (NO_SPIN: the share of its throws, by the seed). Truth variants:
    keep the render state of the player's stone at rest (CurlingMatch.apply's "after", what the reply image shows) on
    the match for the program's review()."""
    share = NO_SPIN.get(variant[:-len("_truth")] if variant.endswith("_truth") else variant)
    if share:
        deliver, g = m.g.deliver, np.random.default_rng([int(m.cfg.seed), 0xC2])

        def no_spin(team, cmd, noise, key=None, **kw):
            rel = deliver(team, cmd, noise, key, **kw)
            if team == m.team[m.cfg.seats[0]] and not rel.get("fault") and g.random() < share:
                rel = {**rel, "w": 0.0, "spin": None}
            return rel

        m.g.deliver = no_spin
    if not variant.endswith("_truth"):
        return
    orig = m.apply

    def apply(seat, cmd):
        r = orig(seat, cmd)
        m._screen_after = (r or {}).get("after")
        return r

    m.apply = apply


def augment_view(view, m, seat, player):
    """Truth variants: the observation carries the true stones (`_stones`) instead of an image."""
    if getattr(player, "truth", False):
        view["observation"] = {**(view.get("observation") or {}), "_stones": true_stones(m.render_state())}
        player.m = m


def wants_images(player, m, seat):
    return not getattr(player, "truth", False) and getattr(player, "looks", True)


def wants_reply_images(player, m, seat):
    return not getattr(player, "truth", False) and (isinstance(player, B.Reference) or getattr(player, "calibrates", False))


def speedup(opts):
    """The C stepping loop (bit-identical; see fastsim.c), else the Python loop."""
    import curling as C
    src = Path(__file__).resolve().parent / "fastsim.c"
    so = Path("/tmp") / f"curling_fastsim_{os.getpid()}.so"
    try:
        subprocess.run(["cc", "-O2", "-fno-fast-math", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(so),
                        str(src), "-lm"], check=True, capture_output=True, timeout=120)
        lib = ctypes.CDLL(str(so))
    except (OSError, subprocess.SubprocessError) as e:
        return f"none (no C loop: {type(e).__name__})"
    install(C, lib)
    bad = selftest(C)
    if bad:
        C.Sheet._run = C.Sheet._py_run
        return f"none (the C loop differs on {bad} self-test throws)"
    return "C stepping loop (fastsim.c, bit-identical self-test passed)"


MAXS = 24


def install(C, lib):
    D, I = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    lib.sim.argtypes = [I, I, I, D, D, D, D, D, D, ctypes.c_double, ctypes.c_double, ctypes.c_double, I, I, I, I,
                        ctypes.POINTER(ctypes.c_ubyte)]
    lib.sim.restype = ctypes.c_int
    if not hasattr(C.Sheet, "_py_run"):
        C.Sheet._py_run = C.Sheet._run
    py_run = C.Sheet._py_run

    def c_run(self, ev, touched, frame_every=None, frames=None, max_t=120.0):
        if frame_every is not None:
            return py_run(self, ev, touched, frame_every, frames, max_t)
        stones = self.stones
        n = len(stones)
        back = {i: s["id"] for i, s in enumerate(stones)}
        fwd = {v: i for i, v in back.items()}
        ids = (ctypes.c_int * MAXS)(*range(n))
        teams = (ctypes.c_int * MAXS)(*[s["team"] for s in stones])
        arr = {k: (ctypes.c_double * MAXS)(*[s[k] for s in stones]) for k in ("x", "y", "vx", "vy", "w", "a")}
        nio, nrem, col = ctypes.c_int(n), ctypes.c_int(0), ctypes.c_int(0)
        rem_ids, rem_r = (ctypes.c_int * MAXS)(), (ctypes.c_int * MAXS)()
        tb = (ctypes.c_ubyte * (MAXS * MAXS))()
        for (a, b) in touched:
            if a in fwd and b in fwd:
                i, j = sorted((fwd[a], fwd[b]))
                tb[i * MAXS + j] = 1
        k = lib.sim(ctypes.byref(nio), ids, teams, arr["x"], arr["y"], arr["vx"], arr["vy"], arr["w"], arr["a"],
                    float(self.kd), 1.0, float(max_t), rem_ids, rem_r, ctypes.byref(nrem), ctypes.byref(col), tb)
        out = []
        for i in range(nio.value):
            s = stones[ids[i]]
            s.update({"x": arr["x"][i], "y": arr["y"][i], "vx": arr["vx"][i], "vy": arr["vy"][i], "w": arr["w"][i],
                      "a": arr["a"][i]})
            out.append(s)
        stones[:] = out
        ev["removed"].extend((back[rem_ids[i]], "side line" if rem_r[i] == 0 else "back line") for i in range(nrem.value))
        ev["collisions"] += col.value
        for i in range(n):
            for j in range(i + 1, n):
                if tb[i * MAXS + j]:
                    a, b = back[i], back[j]
                    touched.add((min(a, b), max(a, b)))
        return k

    C.Sheet._run = c_run


def selftest(C, n=60, seed=0) -> int:
    """Python loop vs C loop on random sheets (random kd in [0.95, 1.05], free flight and stepped): the number of
    throws whose stones, removals, collisions, time or `struck` differ (0 = bit-identical). Every stone starts at a
    release state (Sheet.throw_from): the release model's, or every third throw one off the model (the release point
    moved, the direction turned, no spin one time in two), as a robot's delivery gives."""
    g = np.random.default_rng(seed)
    c_run, bad = C.Sheet._run, 0
    for t in range(n):
        sh = C.Sheet(float(g.uniform(0.95, 1.05)))
        for i in range(int(g.integers(0, 9))):
            s = {"id": i + 1, "team": i % 2, "x": float(g.uniform(-1.8, 1.8)), "y": float(g.uniform(30.5, 40.0)),
                 "vx": 0.0, "vy": 0.0, "w": 0.0, "a": 0.0}
            if all(math.hypot(s["x"] - q["x"], s["y"] - q["y"]) > 2 * C.R + 1e-3 for q in sh.stones):
                sh.stones.append(s)
        v, ang, sp = float(g.uniform(1.8, C.V_MAX)), float(g.uniform(-4.5, 4.5)), "ccw" if g.integers(2) else "cw"
        rel = C.release_state(v, ang, sp)
        if t % 3 == 2:
            th = math.radians(ang + float(g.normal(0.0, 0.3)))
            rel = {"x": rel["x"] + float(g.normal(0.0, 0.01)), "y": rel["y"], "vx": v * math.sin(th),
                   "vy": v * math.cos(th), "w": rel["w"] if g.integers(2) else 0.0}
        a1, a2 = sh.copy(), sh.copy()
        C.Sheet._run = C.Sheet._py_run
        e1 = a1.throw_from(0, 0, rel, fast=bool(t % 2))
        C.Sheet._run = c_run
        e2 = a2.throw_from(0, 0, rel, fast=bool(t % 2))
        key = ("id", "x", "y", "vx", "vy", "w", "a")
        bad += not ([tuple(s[k] for k in key) for s in a1.stones] == [tuple(s[k] for k in key) for s in a2.stones]
                    and all(e1[k] == e2[k] for k in ("collisions", "removed", "t", "struck")))
    C.Sheet._run = c_run
    return bad


def summary(result, players):
    sc = result.get("scores") or {}
    pf, pa = int(sc.get("A", 0)), int(sc.get("opponent", 0))
    p = players.get("A")
    out = {"won": result.get("winner") == "A", "point_share": 0.5 if pf + pa == 0 else pf / (pf + pa),
           "goal_share": None if pf + pa == 0 else pf / (pf + pa), "points_for": pf, "points_against": pa,
           "hammer_end_1": (result.get("final_fields") or {}).get("hammer_end_1"),
           "ice_kd": (result.get("final_fields") or {}).get("ice_kd")}
    ice = getattr(p, "ice", None)
    if ice is not None:
        out.update(kd_hat=ice.kd, n_fits=len(ice.fits))
    return out
