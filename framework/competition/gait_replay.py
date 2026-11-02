#!/usr/bin/env python3
"""The gait record of one played match (framework/competition/gait.py, `gaitnat12-match@1`): replay the stored
episode in the sport's own world, sample every robot after every control step, and write each side's twelve items and
its match count.

    python3 gait_replay.py PLUGIN EPISODE_DIR [--out FILE] [--traces FILE.npz]
        inside the sport's simulator image (the core and the sport's code importable: the simulator directory of the
        code that played the match, tools/sportlib.py assemble_sim); writes EPISODE_DIR/gait.json (or --out).
    python3 gait_replay.py docker SPORT RUN_WORLD_DIR [--repo CODE_REPO] [--out FILE] [--traces FILE.npz]
        on a host with docker: assembles the simulator directory from CODE_REPO (default: this repository) and runs
        the line above in the sport's image without network, under the sport's docker limits (--pids-limit,
        --memory: tools/docker_limits.py).

The replay is the core's fresh-process replay (core/episode.py replay) with a read-only observer; gait.json records
the replay's state_sha next to the match's own (final.json / replay_check.json), so a record from a different code
version is visible (`replay_exact`). The adapter (ADAPTERS, the first whose fits(match) holds) is the only part that
knows a world's layout: it says, per control step and robot, whether the sample is usable and where the trunk, the
joints and the feet are. A world no adapter fits has no gait record.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gait  # noqa: E402  (this directory: the measure, numpy only)

FLOOR_MIN_NORMAL_Z = 0.9


# ------------------------------------------------------------------ the adapter
class TeamWorldAdapter:
    """Reads a team world of MuJoCo humanoids without changing it: the match's world `match.w` with its model and data
    (`m`, `d`), its robots `rob` (name -> qpos / qvel addresses of the free root `rq` / `rv`, of the joints `jq` in the
    order of the world module's JOINT_NAMES, the actuators `act`, the foot sites `feet`), the referee's state (`state`
    "play" while the ball is in play, `fallen`, `penalty`, `inplace`, `held`) and the module's CONTROL_DT; the match
    maps a robot's team letter to its side (side_of_team). Usable: the ball in play, the robot upright (fallen None),
    on the field (no removal or in-place penalty), not held by the referee after a placement. Positive joint work:
    the torques the output stage writes (bodies/servo.py Actuators.write, wrapped: the same torques go to the
    simulator) times the joint speeds, every physics step."""

    @staticmethod
    def fits(match) -> bool:
        w = getattr(match, "w", None)
        rob = getattr(w, "rob", None)
        if w is None or not isinstance(rob, dict) or not rob or not hasattr(match, "side_of_team"):
            return False
        mod = sys.modules.get(type(w).__module__)
        r = next(iter(rob.values()))
        return all(hasattr(w, a) for a in ("m", "d")) and hasattr(mod, "JOINT_NAMES") and hasattr(mod, "CONTROL_DT") \
            and all(hasattr(r, a) for a in ("rq", "rv", "jq", "act", "feet"))

    JOINTS = {"hip_pitch": "hip_pitch", "knee": "knee", "shoulder_pitch": "shoulder_pitch"}

    def __init__(self, match):
        import mujoco                                   # the sport image's
        self.mj = mujoco
        self.match = match
        w = self.w = match.w
        m = w.m
        mod = sys.modules[type(w).__module__]
        names = [str(n) for n in getattr(mod, "JOINT_NAMES")]
        self.dt = float(getattr(mod, "CONTROL_DT"))
        self.robots = list(w.rob)
        self.side = {r: str(match.side_of_team(r[0])) for r in self.robots}
        self.body_name = self._body_name(mod)

        def col(key, side):
            pat = re.compile(rf"^{side}[_ ]?{key.replace('_', '[_ ]?')}", re.I)
            hit = [i for i, n in enumerate(names) if pat.search(n)]
            return hit[0] if hit else None
        self.cols = {}
        for k, key in self.JOINTS.items():
            lr = (col(key, "left"), col(key, "right"))
            self.cols[k] = None if None in lr else lr
        if self.cols["hip_pitch"] is None or self.cols["knee"] is None:
            raise SystemExit(f"gait_replay: no hip pitch / knee joints in {names}")
        floor = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == 0
                 and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)}
        self.floor = floor
        self.foot_body = {r: tuple(int(m.site_bodyid[s]) for s in w.rob[r].feet) for r in self.robots}
        self.mass = {}
        for r in self.robots:
            p = r + ":"
            self.mass[r] = float(sum(m.body_mass[b] for b in range(m.nbody) if m.body(b).name.startswith(p)))
        self.hip_jid = {r: [m.joint(f"{r}:{names[c]}").id for c in self.cols["hip_pitch"]] for r in self.robots}
        self.work = {r: 0.0 for r in self.robots}
        self.rec = {r: {k: [] for k in ("ok", "pos", "quat", "vel", "wz", "hip_pitch", "knee", "shoulder_pitch",
                                        "contact", "foot_pos", "work_pos", "hip_h")} for r in self.robots}
        self._wrap_motors()

    @staticmethod
    def _body_name(mod) -> str | None:
        if isinstance(getattr(mod, "BODY_NAME", None), str):
            return mod.BODY_NAME
        body = getattr(mod, "BODY", None)
        for attr in ("name", "body"):
            v = getattr(body, attr, None)
            if isinstance(v, str):
                return v
        t1 = getattr(mod, "T1", None)
        if isinstance(t1, dict):
            return (t1.get("body") or {}).get("name")
        return None

    def _wrap_motors(self):
        """Observe every write of the robots' output stage: the class bodies.servo.Actuators (the only writer of the
        leg motors' d.ctrl in both the lower-body and the full-body world), wrapped for this process; the torques
        it writes are unchanged."""
        servo = sys.modules.get("bodies.servo")
        cls = getattr(servo, "Actuators", None)
        if cls is None:
            self.work_known = False
            return
        self.work_known = True
        w, robots = self.w, self.robots
        act_of = {int(a): r for r in robots for a in np.asarray(w.rob[r].act, int).reshape(-1)}
        masks: dict = {}
        orig = cls.write
        adapter = self

        def write(inst, d, tau, *a, **k):
            t = orig(inst, d, tau, *a, **k)
            if d is w.d:
                key = id(inst)
                if key not in masks:
                    aid = np.asarray(inst.aid, int)
                    masks[key] = (aid, np.asarray(inst.vadr, int), float(inst.dt),
                                  {r: np.array([act_of.get(int(x)) == r for x in aid]) for r in robots})
                aid, vadr, pdt, per = masks[key]
                p = np.maximum(np.asarray(t, float) * np.asarray(d.qvel[vadr], float), 0.0)   # the stage's torque
                for r, msk in per.items():
                    if msk.any():
                        adapter.work[r] += float(p[msk].sum()) * pdt
            return t
        cls.write = write

    def usable(self, r) -> bool:
        w = self.w
        if getattr(w, "state", None) != "play" or getattr(w, "done", False) or getattr(w, "stopped", None):
            return False
        if (getattr(w, "fallen", {}) or {}).get(r) is not None:
            return False
        if (getattr(w, "penalty", {}) or {}).get(r) is not None or (getattr(w, "inplace", {}) or {}).get(r) is not None:
            return False
        held = (getattr(w, "held", {}) or {}).get(r)
        return not (held is not None and w.k < held)

    def sample(self):
        w, d = self.w, self.w.d
        touching = set()
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.floor:
                touching.add(int(self.w.m.geom_bodyid[g2]))
            elif g2 in self.floor:
                touching.add(int(self.w.m.geom_bodyid[g1]))
        for r in self.robots:
            rb, rec = w.rob[r], self.rec[r]
            q = np.asarray(d.qpos[rb.rq + 3:rb.rq + 7], float)
            wl = np.asarray(d.qvel[rb.rv + 3:rb.rv + 6], float)           # the free joint's angular velocity, local
            rec["ok"].append(self.usable(r))
            rec["pos"].append(np.asarray(d.qpos[rb.rq:rb.rq + 3], float).copy())
            rec["quat"].append(q.copy())
            rec["vel"].append(np.asarray(d.qvel[rb.rv:rb.rv + 3], float).copy())
            rec["wz"].append(float(_rot(q, wl)[2]))
            jq = np.asarray(d.qpos[rb.jq], float)
            rec["hip_pitch"].append(jq[list(self.cols["hip_pitch"])].copy())
            rec["knee"].append(jq[list(self.cols["knee"])].copy())
            if self.cols["shoulder_pitch"] is not None:
                rec["shoulder_pitch"].append(jq[list(self.cols["shoulder_pitch"])].copy())
            rec["contact"].append([b in touching for b in self.foot_body[r]])
            rec["foot_pos"].append(np.array([d.site_xpos[s] for s in rb.feet], float))
            rec["work_pos"].append(self.work[r] if self.work_known else float("nan"))
            self.work[r] = 0.0
            rec["hip_h"].append(float(np.mean([d.xanchor[j][2] for j in self.hip_jid[r]])))

    def traces(self) -> dict:
        out = {}
        for r in self.robots:
            rec = self.rec[r]
            tr = {k: np.asarray(v) for k, v in rec.items() if k not in ("shoulder_pitch", "hip_h")}
            if self.cols["shoulder_pitch"] is not None:
                tr["shoulder_pitch"] = np.asarray(rec["shoulder_pitch"])
            ok = tr["ok"].astype(bool)
            leg = gait.LEG_LENGTH_M.get(self.body_name or "")
            src = "table"
            if leg is None:
                feet_z = np.asarray(rec["foot_pos"])[:, :, 2].mean(1) if rec["foot_pos"] else np.zeros(0)
                h = np.asarray(rec["hip_h"]) - feet_z
                leg = float(np.median(h[ok])) if ok.any() else float("nan")
                src = "estimated"
            tr.update(dt=self.dt, mass=self.mass[r], leg_length=leg, leg_length_source=src)
            out[r] = tr
        return out


def _rot(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ v


ADAPTERS = (TeamWorldAdapter,)                       # the first that fits the match is used


class NoAdapter(Exception):
    pass


def record(plugin: str, ep_dir: Path, traces_out: Path | None = None) -> dict:
    """Replay EP_DIR/episode.jsonl with the sport at PLUGIN and return the gait record (gait.json)."""
    from core import episode as E                      # the sport image's core (the code that played)
    sport = E.load_plugin(plugin)
    # core 0.5.16: the replayed rows streamed from the file (an older core: every row in memory)
    rows = E.EpisodeRows(ep_dir / "episode.jsonl") if hasattr(E, "EpisodeRows") else E.read_rows(ep_dir / "episode.jsonl")
    head = next(r for r in rows if r["ev"] == "header")
    name = head.get("sport") or head["cfg"]["sport"]
    box = {}

    def observer(match):
        if "a" not in box:
            cls = next((c for c in ADAPTERS if c.fits(match)), None)
            if cls is None:
                raise NoAdapter(name)
            box["a"] = cls(match)
            return                                       # the initial state: before any step
        box["a"].sample()
    try:
        rep = E.replay(sport, rows, observer=observer)
    except NoAdapter:
        return {"measure": gait.MEASURE, "sport": name, "error": f"no gait adapter fits the {name} world", "sides": {}}
    a = box["a"]
    trs = a.traces()
    sides: dict = {}
    for r, tr in trs.items():
        sides.setdefault(a.side[r], []).append(r)
    out_sides = {}
    for side, robots in sorted(sides.items()):
        res = gait.side_match([trs[r] for r in robots])
        res["robots"] = robots
        res["leg_length_m"] = {r: round(float(trs[r]["leg_length"]), 4) for r in robots}
        res["leg_length_source"] = sorted({trs[r]["leg_length_source"] for r in robots})
        out_sides[side] = res
    want = None
    for f in ("replay_check.json", "final.json"):
        p = ep_dir / f
        if p.exists():
            try:
                want = json.loads(p.read_text()).get("state_sha")
            except (OSError, ValueError):
                want = None
            if want:
                break
    if traces_out is not None:
        flat = {}
        for r, tr in trs.items():
            for k, v in tr.items():
                flat[f"{r}/{k}"] = np.asarray(v)
        np.savez_compressed(traces_out, **flat)
    return {"measure": gait.MEASURE, "sport": name, "revision": head.get("revision"),
            "body": a.body_name, "work_known": a.work_known, "control_dt_s": a.dt, "steps": int(rep["k"]),
            "state_sha": rep["state_sha"], "match_state_sha": want, "replay_exact": bool(want) and want == rep["state_sha"],
            "scores": rep["scores"], "sides": out_sides}


FLOAT_KEYS = ("NPY_DISABLE_CPU_FEATURES", "OPENBLAS_CORETYPE", "MKL_CBWR", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENBLAS_NUM_THREADS")


def float_env(world_dir: Path) -> dict:
    """The float settings the match's world ran under (a bit-identical replay needs them: an AVX-512 host's native
    numpy kernels are 1 ulp off the portable ones): the Run's fingerprint.json next to the world directory
    (numeric.env), else the Runner's portable defaults (framework/run/fingerprint.py PORTABLE_ENV)."""
    try:
        env = json.loads((world_dir.parent / "fingerprint.json").read_text())["numeric"]["env"]
        return {k: str(env[k]) for k in FLOAT_KEYS if k in env}
    except (OSError, ValueError, KeyError, TypeError):
        sys.path.insert(0, str(HERE.parents[1]))
        from framework.run.fingerprint import PORTABLE_ENV   # noqa: PLC0415
        return {**PORTABLE_ENV, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def docker_run(sport: str, world_dir: Path, repo: Path, out: Path | None, traces: Path | None = None) -> int:
    """Assemble the simulator of `repo` and run the replay in the sport's image (no network, the sport's limits)."""
    sys.path.insert(0, str(repo / "tools"))
    import docker_limits                                 # noqa: PLC0415
    import sportlib                                      # noqa: PLC0415
    world_dir = world_dir.resolve()
    with tempfile.TemporaryDirectory(prefix=f"gait-{sport}-") as tmp:
        sim = sportlib.assemble_sim(sport, Path(tmp) / "sim")
        tool = Path(tmp) / "gait"
        tool.mkdir()
        for f in ("gait.py", "gait_replay.py"):
            (tool / f).write_bytes((HERE / f).read_bytes())
        res = Path(tmp) / "out"
        res.mkdir()
        os.chmod(res, 0o777)
        envs = []
        for k, v in sorted(float_env(world_dir).items()):
            envs += ["-e", f"{k}={v}"]
        cmd = ["docker", "run", "--rm", "--network", "none", *docker_limits.args(sport),
               "-v", f"{sim}:/srv:ro", "-v", f"{tool}:/gait:ro", "-v", f"{world_dir}:/ep:ro", "-v", f"{res}:/out",
               "-w", "/srv", "-e", "PYTHONPATH=/srv", "-e", "MUJOCO_GL=osmesa", *envs,
               "--user", f"{os.getuid()}:{os.getgid()}", sportlib.image(sport),
               "python3", "/gait/gait_replay.py", "/srv/sport/plugin.py", "/ep", "--out", "/out/gait.json",
               *(["--traces", "/out/traces.npz"] if traces is not None else [])]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=sportlib.stage_timeout(sport))
        if r.returncode != 0:
            sys.stderr.write((r.stderr or r.stdout)[-2000:])
            return r.returncode
        dst = out or (world_dir / "gait.json")
        dst.write_text((res / "gait.json").read_text())
        if traces is not None:
            traces.write_bytes((res / "traces.npz").read_bytes())
        print(dst)
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["docker"]:
        if len(argv) < 3:
            print(__doc__)
            return 2
        repo = Path(argv[argv.index("--repo") + 1]) if "--repo" in argv else HERE.parents[1]
        out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else None
        tr = Path(argv[argv.index("--traces") + 1]) if "--traces" in argv else None
        return docker_run(argv[1], Path(argv[2]), repo.resolve(), out, tr)
    if len(argv) < 2:
        print(__doc__)
        return 2
    ep = Path(argv[1])
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else ep / "gait.json"
    tr = Path(argv[argv.index("--traces") + 1]) if "--traces" in argv else None
    rec = record(argv[0], ep, tr)
    out.write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps({s: {k: v[k] for k in ("count", "walking_s", "segments", "measured")}
                      for s, v in rec.get("sides", {}).items()}))
    return 0 if "error" not in rec else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
