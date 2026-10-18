"""Beach volleyball's physics audit (docs/construction_zh.md, the physics audit; docs/screening/beachvolleyball.md,
step 2). Over the goldens' replays (golden/*/episode.jsonl.gz, in this process):

    python3 audit.py penetration [N]   every pair of one robot's collision geoms (the hulls and the palm boxes; a link
                                       and its parent left out, and pairs that already overlap standing), the deepest
                                       penetration every 10 ms in the matches, and over N random legal poses (default
                                       1000): which pairs meet in the matches, which only in random poses
    python3 audit.py derivatives       per joint, the largest speed, acceleration, jerk and torque rate at 1 ms
                                       against the joint's speed and torque limits
    python3 audit.py ball              the ball's speed right after each touch, by the part that played it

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


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "penetration"
    report = {"penetration": lambda: penetration(int(sys.argv[2]) if len(sys.argv) > 2 else 1000),
              "derivatives": derivatives, "ball": ball}[what]()
    print(json.dumps(report, indent=1))
