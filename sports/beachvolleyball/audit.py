"""Beach volleyball's physics audit (docs/construction_zh.md, the physics audit; docs/screening/beachvolleyball.md,
step 2). Over the goldens' replays (golden/*/episode.jsonl.gz, in this process):

    python3 audit.py penetration [N]   every pair of one robot's collision geoms (the hulls and the palm boxes; a link
                                       and its parent left out, and pairs that already overlap standing), the deepest
                                       penetration every 10 ms in the matches, and over N random legal poses (default
                                       1000): which pairs meet in the matches, which only in random poses
    python3 audit.py derivatives       per joint, the largest speed, acceleration, jerk and torque rate at 1 ms
                                       against the joint's speed and torque limits
    python3 audit.py ball              the ball's speed right after each touch, by the part that played it

and over new low-level matches (the Engineer release's audit, docs/screening/beachvolleyball.md):

    python3 audit.py matches LEVEL SEED...   the low level's oracle (builtin_players.OpenReference seeing the true
                                       ball and wind, nothing rendered) against the scripted pair at LEVEL (1-3; 4 the
                                       BOSS) in this process, every robot audited (Probe): one JSON line a match
    python3 audit.py serves LEVEL SEED...    the same, the scripted pair serving every rally (its service strokes)
    python3 audit.py summary FILE...   those lines per role (the oracle, the level) against the limits (LIMITS): a
                                       Markdown table, a flag (!) on every number over its limit

Run in the sport's directory with the repository on the path; prints one JSON report."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import impact  # noqa: E402
import robot as RB  # noqa: E402
import world as W  # noqa: E402
from core.episode import load_plugin, replay  # noqa: E402

TOL = 0.001                                      # m: deeper than this counts as a penetration


def goldens():
    """(name, episode rows) of every golden match."""
    for d in sorted((HERE / "golden").iterdir()):
        with gzip.open(d / "episode.jsonl.gz", "rt") as f:
            yield d.name, [json.loads(line) for line in f]


def robot_pairs(m, pre: str) -> list[tuple[int, int]]:
    """Every pair of robot `pre`'s collision geoms (mesh hulls, group 3, and its palms), but a body and its parent's."""
    geoms = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(pre) and (
        m.geom_group[g] == 3 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH or m.geom(g).name.endswith("_palm"))]
    out = []
    for i, a in enumerate(geoms):
        for b in geoms[i + 1:]:
            ba, bb = m.geom_bodyid[a], m.geom_bodyid[b]
            if ba != bb and m.body_parentid[ba] != bb and m.body_parentid[bb] != ba:
                out.append((a, b))
    return out


def depths(m, d, pairs) -> np.ndarray:
    """Each pair's penetration now (m, 0 if apart): the pairs whose bounding spheres meet, measured."""
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    a, b = pairs[:, 0], pairs[:, 1]
    out = np.zeros(len(pairs))
    near = np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b], axis=1) < m.geom_rbound[a] + m.geom_rbound[b]
    for k in np.flatnonzero(near):
        out[k] = max(0.0, -mujoco.mj_geomDistance(m, d, int(a[k]), int(b[k]), 0.0, None))
    return out


def penetration(n_random: int) -> dict:
    sport = load_plugin(str(HERE / "plugin.py"))
    seen = {}                                    # pair names -> deepest in the matches
    structural: set = set()
    for name, rows in goldens():
        state = {}

        def look(match):
            m, d = match.W.model, match.W.data
            if not state:                        # standing at the start: what overlaps is the model's
                state["pairs"] = {i: robot_pairs(m, RB.prefix(i)) for i in range(match.W.n)}
                for i, pairs in state["pairs"].items():
                    for (a, b), x in zip(pairs, depths(m, d, pairs)):
                        if x > TOL:
                            structural.add(key(m, a, b))
            for pairs in state["pairs"].values():
                x = depths(m, d, pairs)
                for j in np.flatnonzero(x > TOL):                # (names only for the pairs that went in)
                    k = key(m, *pairs[j])
                    if k not in structural:
                        seen[k] = max(seen.get(k, 0.0), float(x[j]))
        replay(sport, rows, observer=look)
    m = mujoco.MjModel.from_xml_string(RB.robot_only_xml(meshes=True))
    d = mujoco.MjData(m)
    pairs = robot_pairs(m, "")
    joints = [m.joint(j).id for j in RB.JOINTS]
    lo, hi = m.jnt_range[joints].T
    rng = np.random.default_rng(0)
    d.qpos[2] = RB.STAND_Z
    random_only: dict = {}
    for _ in range(n_random):
        d.qpos[[m.jnt_qposadr[j] for j in joints]] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, d)
        x = depths(m, d, pairs)
        for j in np.flatnonzero(x > TOL):
            k = key(m, *pairs[j])
            if k not in structural and k not in seen:
                random_only[k] = random_only.get(k, 0) + 1
    top = sorted(seen.items(), key=lambda kv: -kv[1])
    on = {key(m, int(m.pair_geom1[i]), int(m.pair_geom2[i])) for i in range(m.npair)}   # the pairs that collide
    return {"matches": len(list(goldens())), "pairs_per_robot": len(pairs), "structural_overlaps": sorted(structural),
            "in_matches": [[list(k), round(v, 4), "contact" if k in on else "no contact"] for k, v in top[:20]],
            "in_matches_count": len(seen), "random_poses": n_random,
            "only_in_random_poses": sorted(([list(k), c, "contact" if k in on else "no contact"]
                                            for k, c in random_only.items()), key=lambda x: -x[1])[:20],
            "only_in_random_poses_no_contact": sum(1 for k in random_only if k not in on)}


def key(m, a, b) -> tuple:
    """A pair's names without the robot's prefix (one key for the four robots)."""
    names = sorted(m.geom(g).name.split("_", 1)[1] if m.geom(g).name[:1] == "r" and m.geom(g).name[2:3] == "_"
                   else m.geom(g).name for g in (a, b))
    return tuple(names)


def derivatives() -> dict:
    sport = load_plugin(str(HERE / "plugin.py"))
    step, peak, last = W.mujoco.mj_step, {}, {}

    def recorded(model, d):
        step(model, d)
        if peak.get("_m") is None or model is not peak["_m"].W.model:    # (not a preview's one-robot world)
            return
        for i in range(4):
            if f"r{i}" not in peak:
                continue
            a = peak[f"r{i}"]
            v, tau = d.qvel[a["vadr"]].copy(), d.actuator_force[a["aid"]].copy()
            p = last.get(i)
            if p is not None:
                acc = (v - p[0]) / model.opt.timestep
                a["v"] = np.maximum(a["v"], np.abs(v))
                a["a"] = np.maximum(a["a"], np.abs(acc))
                if p[2] is not None:
                    a["j"] = np.maximum(a["j"], np.abs(acc - p[2]) / model.opt.timestep)
                a["tr"] = np.maximum(a["tr"], np.abs(tau - p[1]) / model.opt.timestep)
                last[i] = (v, tau, acc)
            else:
                last[i] = (v, tau, None)
    W.mujoco.mj_step = recorded
    try:
        for name, rows in goldens():
            last.clear()

            def look(match):
                if peak.get("_m") is match:
                    return
                peak["_m"] = match
                for i, arb in enumerate(match.W.arbs):
                    m = match.W.model
                    aid = np.array([m.actuator(f"{RB.prefix(i)}m_{j}").id for j in RB.JOINTS])
                    peak.setdefault(f"r{i}", {"vadr": arb.vadr, "aid": aid, "v": 0.0, "a": 0.0, "j": 0.0, "tr": 0.0})
                    peak[f"r{i}"].update(vadr=arb.vadr, aid=aid)
            replay(sport, rows, observer=look)
    finally:
        W.mujoco.mj_step = step
    spec = RB.spec({}, "falcon")["joints"]
    out = {}
    for k in ("v", "a", "j", "tr"):
        x = np.max([peak[f"r{i}"][k] for i in range(4) if f"r{i}" in peak], axis=0)
        out[k] = {j["name"]: round(float(v), 2) for j, v in zip(spec, x)}
    out["speed_share_max"] = round(float(max(out["v"][j["name"]] / j["speed_rad_s"] for j in spec)), 3)
    out["speed_limits"] = {j["name"]: j["speed_rad_s"] for j in spec}
    out["torque_limits"] = {j["name"]: j["torque_nm"] for j in spec}
    return out


def ball() -> dict:
    sport = load_plugin(str(HERE / "plugin.py"))
    touch, speeds = W.World.touch, {}

    def recorded(self, i, t, part, where):
        speeds.setdefault(part, []).append(float(np.linalg.norm(self.ball.v)))
        return touch(self, i, t, part, where)
    W.World.touch = recorded
    try:
        for _, rows in goldens():
            replay(sport, rows)
    finally:
        W.World.touch = touch
    return {part: {"n": len(v), "median_m_s": round(float(np.median(v)), 2), "p90_m_s": round(float(np.percentile(
        v, 90)), 2), "max_m_s": round(float(np.max(v)), 2)} for part, v in speeds.items()}


SELF_N = 500.0                  # N: a self-collision event whose 10 ms mean force is above this is counted
CONTACT_S = 0.01                # s: a ball's contact time, to turn a stop's impulse into a torque (an estimate: a
                                # volleyball on a hand 10-20 ms; the shorter, the larger the torque)
LIMITS = {"peak_w": W.POWER_PEAK_W, "sustained_w": W.POWER_SUSTAINED_W, "self_over": 0, "stop_over": 0,
          "ball_stop_over": 0, "speed_share": 0.0, "foot_bw": 3.0}   # foot_bw: no published limit; a human runner's
                                                                       # 2-3 body weights as the reference
LIMIT_JOINT = mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
SERVE_STEPS = 50                # control steps after a service hit that still count as its stroke


class Probe:
    """Every robot of a match audited at every physics step (the world's own records left as they are): self-collision
    events above SELF_N (its own Monitor per robot: a platform robot's rig is new at each change of walker), the joint
    stops (MuJoCo's limit force against the motor's effort: events above it, the peak share), the ball's impulses
    carried by locked stops (impact.effective_mass; the impulse over CONTACT_S against the effort), joint speeds over
    the limit (the share of steps), the feet's ground force (body weights), falls, and the steps with a torque cut by
    the motors' curves or efforts (legs, waist, arms: the walking policies' and the arm plans' demand)."""

    def __init__(self, match):
        from bodies import selfcollision as SC
        from bodies import servo as SV
        self.W = Wd = match.W
        m, n = Wd.model, Wd.n
        self.mons = [SC.Monitor(m, a.rig.selfcol.tag, SELF_N) for a in Wd.arbs]
        self.vadr = np.array([a.vadr for a in Wd.arbs])
        self.speed = np.array([a.speed for a in Wd.arbs])
        self.effort = np.array([a.tau_max for a in Wd.arbs])
        self.names = list(RB.JOINTS)
        self.jmap = np.full(m.njnt, -1)                  # joint id -> robot x 29 + its index
        for i, a in enumerate(Wd.arbs):
            self.jmap[m.dof_jntid[a.vadr]] = i * 29 + np.arange(29)
        self.floor = m.geom("floor").id
        self.foot = np.full(m.ngeom, -1)                 # geom -> robot x 2 + foot (0 left, 1 right)
        for g, i in Wd.owner.items():
            name = m.body(m.geom_bodyid[g]).name
            if name.endswith("ankle_roll_link"):
                self.foot[g] = 2 * i + (0 if "left" in name else 1)
        self.bw = float(m.body_subtreemass[Wd.pelvis[0]]) * 9.81
        self.aid0 = {int(a.aid[0]): i for i, a in enumerate(Wd.arbs)}
        self.steps = 0
        self.stop_on, self.stop_n, self.stop_peak = (np.zeros((n, 29), bool), np.zeros((n, 29), int), np.zeros((n, 29)))
        self.ball_n, self.ball_peak, self.ball_over = np.zeros(n, int), np.zeros((n, 29)), np.zeros(n, int)
        self.fast, self.speed_peak = np.zeros(n, int), np.zeros((n, 29))
        self.foot_peak, self.feet_peak = np.zeros(2 * n), np.zeros(n)
        self.down, self.falls = [False] * n, np.zeros(n, int)
        self.clip = np.zeros((n, 3), int)
        self._f = np.zeros(6)
        sc, contact, step, write = Wd.self_contacts, Wd.contact, match.step, SV.Actuators.write

        def physics():
            sc()
            self.physics_step()
        Wd.self_contacts = physics

        def ball_contact(g, hit, e):
            v0 = Wd.ball.v.copy()
            ok = contact(g, hit, e)
            if ok:
                self.ball_stops(g, hit, float(Wd.ball.m * (Wd.ball.v - v0) @ hit[1]))
            return ok
        Wd.contact = ball_contact

        def control_step():
            out = step()
            for i in range(n):
                f = Wd.fallen(i)
                self.falls[i] += f and not self.down[i]
                self.down[i] = f
            self.serve_step(match)
            return out
        match.step = control_step
        self.serves, self.srv = [], [None]

        def written(act, d, tau):
            t = write(act, d, tau)
            i = self.aid0.get(int(act.aid[0])) if d is Wd.data else None     # (not a preview's world)
            if i is not None:
                cut = np.abs(t) < np.abs(np.asarray(tau, float)) - 1e-9
                self.clip[i] += (cut[:12].any(), cut[12:15].any(), cut[15:].any())
            return t
        SV.Actuators.write = written
        self.restore = lambda: setattr(SV.Actuators, "write", write)

    def physics_step(self):
        Wd, d = self.W, self.W.data
        self.steps += 1
        for mon in self.mons:
            mon.update(d)
        qd = np.abs(d.qvel[self.vadr])
        over = qd > self.speed
        self.fast += over.any(axis=1)
        self.speed_peak = np.maximum(self.speed_peak, qd / self.speed)
        k = d.efc_type[:d.nefc] == LIMIT_JOINT
        on = np.zeros_like(self.stop_on)
        for j, f in zip(self.jmap[d.efc_id[:d.nefc][k]], np.abs(d.efc_force[:d.nefc][k])):
            if j >= 0:
                i, c = divmod(int(j), 29)
                share = f / self.effort[i, c]
                self.stop_peak[i, c] = max(self.stop_peak[i, c], share)
                on[i, c] = share > 1.0
        self.stop_n += on & ~self.stop_on
        self.stop_on = on
        g = d.contact.geom[:d.ncon]
        feet = np.zeros(len(self.foot_peak))
        for c in np.flatnonzero((g == self.floor).any(axis=1)):
            ft = self.foot[g[c, 0] + g[c, 1] - self.floor]
            if ft >= 0:
                mujoco.mj_contactForce(Wd.model, d, int(c), self._f)
                feet[ft] += abs(self._f[0])
        self.foot_peak = np.maximum(self.foot_peak, feet / self.bw)
        self.feet_peak = np.maximum(self.feet_peak, feet.reshape(-1, 2).sum(axis=1) / self.bw)

    def serve_step(self, m):
        """Each service's stroke: the server's peak 10 ms power from the whistle to SERVE_STEPS after its service hit
        (or the rally's end), one row a rally (its side, the peak, whether it served)."""
        r, pw, s = m.rally, self.W.power, self.srv
        if r is not s[0]:
            s[:] = [r, 0.0, 0, False]                   # the rally, the server's peak, steps since its hit, recorded
        if s[3]:
            return
        s[1] = max(s[1], float(pw.ring[r.server, (pw.j - 1) % pw.ring.shape[1]]))
        s[2] += bool(r.served)
        if s[2] >= SERVE_STEPS or m.waiting or m.over:
            self.serves.append({"side": m.team[r.server], "peak_w": round(s[1], 1), "served": bool(r.served)})
            s[3] = True

    def ball_stops(self, g, hit, P):
        """The impulse each locked stop carried in this contact (P: the ball's impulse along n, N s): with the reaction
        -P J^T n and the locked joints' velocities kept, a stop's impulse is P (J_l^T n - M_lf M_ff^-1 J_f^T n)."""
        Wd = self.W
        m, d, i = Wd.model, Wd.data, Wd.owner[g]
        _, n, point = hit
        body = m.geom_bodyid[g]
        jac, M = np.zeros((3, m.nv)), np.zeros((m.nv, m.nv))
        mujoco.mj_jac(m, d, jac, None, np.asarray(point, float), int(body))
        mujoco.mj_fullM(m, M, d.qM)
        jn = jac.T @ np.asarray(n, float)
        free, locked = list(Wd.dofs[i]), []
        while True:                                       # (impact.effective_mass's rounds)
            dq = np.linalg.solve(M[np.ix_(free, free)], jn[free])
            react = dict(zip(free, -dq))
            push = [a for a, adr, lo, hi in Wd.stops[i] if a in react and (
                d.qpos[adr] >= hi - impact.STOP_TOL and react[a] > 0 or d.qpos[adr] <= lo + impact.STOP_TOL and
                react[a] < 0)]
            if not push:
                break
            locked += push
            free = [a for a in free if a not in push]
        if not locked:
            return
        lam = np.abs(P * (jn[locked] - M[np.ix_(locked, free)] @ dq))
        col = {int(a): c for c, a in enumerate(self.vadr[i])}
        self.ball_n[i] += 1
        over = False
        for a, x in zip(locked, lam):
            c = col[int(a)]
            share = x / CONTACT_S / self.effort[i, c]
            self.ball_peak[i, c] = max(self.ball_peak[i, c], share)
            over |= share > 1.0
        self.ball_over[i] += over

    def report(self, final: dict) -> list[dict]:
        """Per robot (its side and entity, as final.json power)."""
        out, Wd = [], self.W
        sides = final["power"]["sides"]
        ents = [(s, e) for s in sides for e in sides[s]]
        top = lambda row: (self.names[int(np.argmax(row))], round(float(np.max(row)), 3))
        for i in range(Wd.n):
            side, ent = ents[i]
            s = self.mons[i].summary()
            out.append({"side": side, "entity": ent, "power": sides[side][ent],
                        "self": {"over": s["warnings"], "peak_n": s["peak_force_n"],
                                 "peak_10ms_n": s["peak_force_10ms_n"]},
                        "stops": {"over": int(self.stop_n[i].sum()), "peak": top(self.stop_peak[i]),
                                  "over_by_joint": {self.names[c]: int(x) for c, x in enumerate(self.stop_n[i]) if x}},
                        "ball_stops": {"contacts": int(self.ball_n[i]), "over": int(self.ball_over[i]),
                                       "peak": top(self.ball_peak[i])},
                        "speed": {"share": round(float(self.fast[i] / max(self.steps, 1)), 5),
                                  "peak": top(self.speed_peak[i])},
                        "feet": {"foot_bw": round(float(self.foot_peak[2 * i:2 * i + 2].max()), 2),
                                 "both_bw": round(float(self.feet_peak[i]), 2)},
                        "falls": int(self.falls[i]),
                        "clip": dict(zip(("legs", "waist", "arms"),
                                         (round(float(x / max(self.steps, 1)), 4) for x in self.clip[i])))})
        return out


def match_audit(level: int, seed: int, scripted_serves: bool = False) -> dict:
    """One single-format low-level match, the oracle against LEVEL, audited (Probe). scripted_serves (the audit only,
    not the rules): the scripted pair serves every rally (its robots in turn, the same one again after a first fault),
    so that its service strokes are measured (by the rules the side that won the last rally serves)."""
    import time
    import builtin_players as bp
    import fast
    from core import local
    from core.sport import MatchConfig
    plugin = str(HERE / "plugin.py")
    sport = load_plugin(plugin)
    cfg = MatchConfig(sport="beachvolleyball", format="single", seats=("A",), seed=seed, first="A",
                      action_level="low", level=level)
    built, build = [], sport.build

    def probed(c):
        m = build(c)
        if scripted_serves:
            setup = m.setup

            def scripted_serve():
                if m.attempt == 1 or m.server not in (2, 3):
                    m.server = 3 if m.server == 2 else 2
                m.serving = "scripted"
                setup()
            m.setup = scripted_serve
            scripted_serve()
        built.append((m, Probe(m)))
        return m
    sport.build = probed
    player = fast.truth(bp.OpenReference)(local.seat_spec(sport, cfg, "A", plugin=plugin), "A", seed)
    player.world = lambda: built[-1][0].W
    t0 = time.time()
    try:
        r = local.play(sport, cfg, {"A": player}, plugin=plugin, render=False)
    finally:
        for _, p in built:
            p.restore()
    m, probe = built[-1]
    return {"level": level, "seed": seed, "winner": r["winner"], "score": [m.score["A"], m.score["scripted"]],
            "steps": m.k, "wall_s": round(time.time() - t0, 1), "robots": probe.report(m.final_fields()),
            "serves": probe.serves, **({"scripted_serves": True} if scripted_serves else {})}


def summary(paths) -> str:
    """The match lines per role (the oracle; L1-L3, BOSS) as a Markdown table: the worst match's peaks, the counts
    summed, the shares over all steps; ! on a number over LIMITS."""
    rows, serves = {}, {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            name = "BOSS" if r["level"] == 4 else f"L{r['level']}"
            for sv in r.get("serves", []):
                if sv["served"]:
                    serves.setdefault("oracle" if sv["side"] == "A" else name, []).append(sv["peak_w"])
            if r.get("scripted_serves"):
                continue
            for rb in r["robots"]:
                role = "oracle" if rb["side"] == "A" else name
                a = rows.setdefault(role, {"matches": set(), "robots": 0, "peak_w": 0.0, "peak_t": None,
                                           "sustained_w": 0.0, "over_peak": 0, "over_sustained": 0, "self_over": 0,
                                           "self_peak": 0.0, "stop_over": 0, "stop_peak": (None, 0.0),
                                           "ball_stop_over": 0, "ball_contacts": 0, "ball_peak": (None, 0.0),
                                           "speed": [], "speed_peak": (None, 0.0), "foot_bw": 0.0, "falls": 0,
                                           "clip_legs": [], "clip_arms": []})
                a["matches"].add((r["level"], r["seed"]))
                a["robots"] += 1
                pw = rb["power"]
                if pw["peak_w"] > a["peak_w"]:
                    a["peak_w"], a["peak_t"] = pw["peak_w"], (r["level"], r["seed"], pw["peak_t"])
                a["sustained_w"] = max(a["sustained_w"], pw["sustained_w"])
                a["over_peak"] += pw["over_peak"]
                a["over_sustained"] += pw["over_sustained"]
                a["self_over"] += rb["self"]["over"]
                a["self_peak"] = max(a["self_peak"], rb["self"]["peak_10ms_n"])
                a["stop_over"] += rb["stops"]["over"]
                a["stop_peak"] = max(a["stop_peak"], tuple(rb["stops"]["peak"]), key=lambda x: x[1])
                a["ball_stop_over"] += rb["ball_stops"]["over"]
                a["ball_contacts"] += rb["ball_stops"]["contacts"]
                a["ball_peak"] = max(a["ball_peak"], tuple(rb["ball_stops"]["peak"]), key=lambda x: x[1])
                a["speed"].append(rb["speed"]["share"])
                a["speed_peak"] = max(a["speed_peak"], tuple(rb["speed"]["peak"]), key=lambda x: x[1])
                a["foot_bw"] = max(a["foot_bw"], rb["feet"]["foot_bw"])
                a["falls"] += rb["falls"]
                a["clip_legs"].append(rb["clip"]["legs"])
                a["clip_arms"].append(rb["clip"]["arms"])
    flag = lambda v, key: f"{v} !" if v > LIMITS[key] else f"{v}"
    head = ("| role | matches | power peak 10 ms (W) | windows > 2.7 kW | power peak 1 s (W) | windows > 1 kW | "
            "self > 500 N (peak 10 ms N) | stop torque > effort (peak share) | ball on a stop > effort (contacts; "
            "peak share) | speed over limit (steps; peak share) | foot peak (BW) | falls | torque cut legs / arms "
            "(steps) |")
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for role in sorted(rows, key=lambda k: (k != "oracle", k)):
        a = rows[role]
        sp = float(np.mean(a["speed"]))
        out.append(f"| {role} | {len(a['matches'])} | {flag(a['peak_w'], 'peak_w')} | {a['over_peak']} | "
                   f"{flag(a['sustained_w'], 'sustained_w')} | {a['over_sustained']} | "
                   f"{flag(a['self_over'], 'self_over')} ({a['self_peak']:.0f}) | "
                   f"{flag(a['stop_over'], 'stop_over')} ({a['stop_peak'][0]} {a['stop_peak'][1]:.2f}) | "
                   f"{flag(a['ball_stop_over'], 'ball_stop_over')} ({a['ball_contacts']}; {a['ball_peak'][0]} "
                   f"{a['ball_peak'][1]:.1f}) | {flag(round(sp, 5), 'speed_share')} ({a['speed_peak'][0]} "
                   f"{a['speed_peak'][1]:.2f}) | {flag(a['foot_bw'], 'foot_bw')} | {a['falls']} | "
                   f"{np.mean(a['clip_legs']):.3f} / {np.mean(a['clip_arms']):.3f} |")
    out += ["", "| server | services | stroke power peak 10 ms: median / max (W) | over 2.7 kW |", "|---|---|---|---|"]
    for role in sorted(serves, key=lambda k: (k != "oracle", k)):
        v = np.array(serves[role])
        out.append(f"| {role} | {len(v)} | {np.median(v):.0f} / {flag(float(v.max()), 'peak_w')} | "
                   f"{int((v > W.POWER_PEAK_W).sum())} |")
    return "\n".join(out)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "penetration"
    if what in ("matches", "serves"):
        for s in sys.argv[3:]:
            print(json.dumps(match_audit(int(sys.argv[2]), int(s), what == "serves")), flush=True)
        sys.exit(0)
    if what == "summary":
        print(summary(sys.argv[2:]))
        sys.exit(0)
    report = {"penetration": lambda: penetration(int(sys.argv[2]) if len(sys.argv) > 2 else 1000),
              "derivatives": derivatives, "ball": ball}[what]()
    print(json.dumps(report, indent=1))
