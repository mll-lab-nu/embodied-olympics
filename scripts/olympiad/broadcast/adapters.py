"""Per-sport broadcast adapters (render helper side): how to build a match's MuJoCo model from its copied sim directory,
how to put a broadcast-log frame into MjData, the broadcast cameras and any extra geometry the scene does not hold
(e.g. the scripted opponents of the single-player tasks, which the sims also draw as overlay geoms).

A frame is a record {"k": step, "q": [qpos...], ...extra} (extra = the rest of the sim's own camera snapshot, e.g. the
ball "b", the shuttle "sh"/"shv", the opponent "opp"/"o", the duel's per-robot "qA"/"qB"); between two logged frames
the helper interpolates every numeric field. Where it can, an adapter reuses the sport's own drawing code (imported
from the match's sim directory), so the broadcast shows what the sim's cameras show.
"""
from __future__ import annotations

import importlib
import os
import sys

import numpy as np
import mujoco as mj


def cam(lookat, dist, az, el):
    c = mj.MjvCamera()
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def add_geom(scn, typ, size, pos, rgba, mat=None):
    if scn.ngeom >= scn.maxgeom:
        return
    mj.mjv_initGeom(scn.geoms[scn.ngeom], typ, np.asarray(size, float), np.asarray(pos, float),
                    np.eye(3).ravel() if mat is None else np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def fresh_import(simdir, names):
    """Import modules from a match's sim directory and forget them again (two matches may run different versions of
    modules with the same names). The returned modules (and functions taken from them) stay usable."""
    before = set(sys.modules)
    sys.path.insert(0, simdir)
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        sys.path.remove(simdir)
        for n in set(sys.modules) - before:
            sys.modules.pop(n, None)


class Adapter:
    CAMS = ("main",)
    CAM_SPECS: dict = {}
    QUATS = ()                # qpos slices holding a free joint's quaternion (renormalized after interpolation)
    BALL = None               # how to find the ball in a record: ("q", a, b) = q[a:b], or (key,) = record[key]
    HALO = 0.045              # radius of the halo drawn around the ball (a small ball is hard to follow on screen)

    def __init__(self, simdir):
        self.cams = {}
        self.m = self.model(simdir)
        self.d = mj.MjData(self.m)

    def camera(self, name):
        if name not in self.cams:
            spec = self.CAM_SPECS.get(name) or self.CAM_SPECS[self.CAMS[0]]
            self.cams[name] = cam(*spec)
        return self.cams[name]

    def set_state(self, rec):
        q = np.asarray(rec.get("q", ()), float)
        for a, b in self.QUATS:
            n = np.linalg.norm(q[a:b])
            if n > 1e-9:
                q[a:b] /= n
        self.d.qpos[:len(q)] = q[:self.m.nq]
        mj.mj_forward(self.m, self.d)

    def extras(self, scn, rec):
        pass

    def ball_pos(self, rec):
        if self.BALL is None:
            return None
        if self.BALL[0] == "q":
            return np.asarray(rec["q"][self.BALL[1]:self.BALL[2]], float)
        v = rec.get(self.BALL[0])
        return None if v is None else np.asarray(v, float)

    def ball(self, scn, rec, trail, halo=None):
        """A halo around the ball and its recent path (halo: its radius for this frame, e.g. on a wide shot)."""
        halo = float(halo or self.HALO)
        p = self.ball_pos(rec)
        if p is None or p[2] < -1.0:                                  # parked out of sight
            return
        add_geom(scn, mj.mjtGeom.mjGEOM_SPHERE, [halo] * 3, p, [1.0, 0.85, 0.2, 0.35])
        n = len(trail)
        for i, tr in enumerate(trail):
            tp = self.ball_pos(tr)
            if tp is not None:
                add_geom(scn, mj.mjtGeom.mjGEOM_SPHERE, [halo * (0.25 + 0.3 * (i + 1) / n)] * 3, tp,
                         [1.0, 0.75, 0.2, 0.15 + 0.45 * (i + 1) / n])


# ---------------------------------------------------------------- table tennis
class TableTennisSingle(Adapter):
    """tasks/tabletennis-match-*: Franka (y < 0) against the scripted opponent (a kinematic paddle, not in the scene)."""
    CAMS = ("main", "high", "end")
    CAM_SPECS = {"main": ([0.0, 0.0, 0.2], 3.7, 180.0, -16.0),       # TV side view: A (y < 0) on the left
                 "high": ([0.0, 0.0, 0.0], 4.6, 180.0, -50.0),
                 "end": ([0.0, 0.3, 0.1], 3.8, 90.0, -24.0)}         # behind A, down the table
    QUATS = ((3, 7),)
    BALL = ("q", 0, 3)
    OPP_Y, OPP_Z = 1.75, 0.22                                        # match.py (where the sim draws the opponent)

    def model(self, simdir):
        return mj.MjModel.from_xml_path(os.path.join(simdir, "scene", "tt_scene.xml"))

    def extras(self, scn, rec):
        o = float(rec.get("o", 0.0))
        add_geom(scn, mj.mjtGeom.mjGEOM_BOX, [0.075, 0.008, 0.075], [o, self.OPP_Y, self.OPP_Z], [0.85, 0.1, 0.1, 1])
        add_geom(scn, mj.mjtGeom.mjGEOM_CAPSULE, [0.14, 0.30, 0], [o, self.OPP_Y + 0.35, 0.30], [0.35, 0.35, 0.4, 1])


class TableTennisDuel(TableTennisSingle):
    """tasks/tabletennis-duel-*: robots A (y < 0) and B (y > 0) in one scene."""

    def model(self, simdir):
        return mj.MjModel.from_xml_path(os.path.join(simdir, "scene", "tt_duel.xml"))

    def extras(self, scn, rec):
        pass


# ---------------------------------------------------------------- tennis
class TennisSingle(Adapter):
    """tasks/tennis-match-*: the rail-mounted Franka (y < 0) against the scripted opponent; the ball is a mocap body
    ("b"), the opponent ("opp" = its x) is drawn by tn.Match._extra_geoms, as in the sim's own cameras."""
    CAMS = ("main", "high", "end")
    CAM_SPECS = {"main": ([0.0, 0.0, 0.0], 19.5, 180.0, -24.0),
                 "high": ([0.0, 0.0, 0.0], 24.0, 180.0, -48.0),
                 "end": ([0.0, -1.0, 1.0], 18.0, 90.0, -16.0)}
    BALL = ("b",)
    HALO = 0.16
    SCENE = "tn_scene.xml"

    def model(self, simdir):
        (tn,) = fresh_import(simdir, ["tn"])
        self._extra = tn.Match._extra_geoms
        return mj.MjModel.from_xml_path(os.path.join(simdir, "scene", self.SCENE))

    def set_state(self, rec):
        q = np.asarray(rec["q"], float)
        self.d.qpos[:len(q)] = q[:self.m.nq]
        if rec.get("b") is not None and self.m.nmocap:
            self.d.mocap_pos[0] = rec["b"]
        mj.mj_kinematics(self.m, self.d)

    def extras(self, scn, rec):
        if rec.get("opp") is not None:
            self._extra(scn, rec["opp"], rec.get("b"))


class TennisDuel(TennisSingle):
    """tasks/tennis-duel-*: robots A (y < 0) and B (y > 0) in one scene (tn_duel.xml), the ball a mocap body."""
    SCENE = "tn_duel.xml"

    def model(self, simdir):
        return mj.MjModel.from_xml_path(os.path.join(simdir, "scene", self.SCENE))

    def extras(self, scn, rec):
        pass


# ---------------------------------------------------------------- badminton
class BadmintonSingle(Adapter):
    """tasks/badminton-match-*: the robot (y < 0) against the scripted opponent ("opp" = its x, y); the shuttle is a
    mocap body ("sh", oriented along its velocity "shv")."""
    CAMS = ("main", "high", "end")
    CAM_SPECS = {"main": ([0.0, 0.0, 1.5], 10.8, 180.0, -17.0),
                 "high": ([0.0, 0.0, 0.0], 14.0, 180.0, -45.0),
                 "end": ([0.0, -1.0, 2.8], 13.5, 90.0, -6.0)}
    BALL = ("sh",)
    HALO = 0.11

    def model(self, simdir):
        (bm,) = fresh_import(simdir, ["bm"])
        self._extra, self._quat = bm.Match._extra_geoms, bm.quat_z_to
        return mj.MjModel.from_xml_path(os.path.join(simdir, "scene", "bm_scene.xml"))

    def _shuttle(self, rec):
        if rec.get("sh") is None or not self.m.nmocap:
            return
        self.d.mocap_pos[0] = rec["sh"]
        v = np.asarray(rec.get("shv") or (0.0, 0.0, -1.0), float)
        self.d.mocap_quat[0] = self._quat(v if np.linalg.norm(v) > 1e-6 else np.array([0.0, 0.0, -1.0]))

    def set_state(self, rec):
        q = np.asarray(rec["q"], float)
        self.d.qpos[:len(q)] = q[:self.m.nq]
        self._shuttle(rec)
        mj.mj_kinematics(self.m, self.d)

    def extras(self, scn, rec):
        if rec.get("opp") is not None:
            self._extra(scn, rec["opp"], rec.get("sh"))


class BadmintonDuel(BadmintonSingle):
    """tasks/badminton-duel-*: one robot model per side in the sim; the broadcast draws bm_duel.xml with both robots
    ("qA", "qB": each robot's own qpos, as bduel.Renderer.set_state does)."""

    def model(self, simdir):
        (bm,) = fresh_import(simdir, ["bm"])
        self._quat = bm.quat_z_to
        m = mj.MjModel.from_xml_path(os.path.join(simdir, "scene", "bm_duel.xml"))
        jid = lambda n: m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)]
        self.qa = {"A": np.array([jid(j) for j in bm.JOINTS]), "B": np.array([jid(j + "_b") for j in bm.JOINTS])}
        return m

    def set_state(self, rec):
        for s in ("A", "B"):
            if rec.get("q" + s) is not None:
                self.d.qpos[self.qa[s]] = rec["q" + s]
        self._shuttle(rec)
        mj.mj_kinematics(self.m, self.d)

    def extras(self, scn, rec):
        pass


# ---------------------------------------------------------------- baseball
class BaseballSingle(Adapter):
    """tasks/baseball-*: no dynamics in MuJoCo (bb.scene_xml(): the field, the figures, mocap ball, bat and hands);
    a frame holds the pitch clock's display data: the ball ("ball"), the swing's parameters ("sw") and the time since
    release ("t"), drawn with bb.Renderer.set as in the sim's own cameras. Free broadcast cameras (centre field) plus
    the scene's fixed cameras by name (catcher, side, plate_side, wide, behind)."""
    CAMS = ("main", "wide", "behind", "plate_side")
    BALL = ("ball",)
    HALO = 0.10
    FREE = {"main": ((1.3, 36.0, 4.4), (-0.45, 0.0, 0.95), 13.0)}    # centre-field TV camera over the pitcher

    def model(self, simdir):
        (bb,) = fresh_import(simdir, ["bb"])
        self._bb = bb
        return mj.MjModel.from_xml_string(bb.scene_xml())

    def __init__(self, simdir):
        super().__init__(simdir)
        rd = object.__new__(self._bb.Renderer)          # bb.Renderer.set without its own GL context
        rd.mj, rd.m, rd.d = mj, self.m, self.d
        self.rd = rd

    def camera(self, name):
        if name in self.cams:
            return self.cams[name]
        cid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_CAMERA, name)
        c = mj.MjvCamera()
        if cid >= 0 and name not in self.FREE:
            c.type, c.fixedcamid = mj.mjtCamera.mjCAMERA_FIXED, cid
        else:
            pos, tg, fovy = self.FREE.get(name, self.FREE["main"])
            f = np.asarray(tg, float) - np.asarray(pos, float)
            dist = float(np.linalg.norm(f)); f /= dist
            c.lookat[:] = tg; c.distance = dist
            c.azimuth = float(np.degrees(np.arctan2(f[1], f[0]))); c.elevation = float(np.degrees(np.arcsin(f[2])))
            self.m.vis.global_.fovy = fovy                 # the free camera's field of view
        self.cams[name] = c
        return c

    def set_state(self, rec):
        sw = None if rec.get("sw") is None else self._bb.Swing(*rec["sw"])
        self.rd.set(tuple(rec["ball"]) if rec.get("ball") is not None else None, sw, float(rec.get("t", 0.0)))


class BaseballDuel(BaseballSingle):
    """tasks/baseball-duel-*: the same field and rig (bbduel uses bb's scene); the seats take turns batting."""


ADAPTERS = {("tabletennis", "single"): TableTennisSingle, ("tabletennis", "duel"): TableTennisDuel,
            ("tennis", "single"): TennisSingle, ("tennis", "duel"): TennisDuel,
            ("badminton", "single"): BadmintonSingle, ("badminton", "duel"): BadmintonDuel,
            ("baseball", "single"): BaseballSingle, ("baseball", "duel"): BaseballDuel}


def get(sport, mode, simdir):
    return ADAPTERS[(sport, mode)](simdir)
