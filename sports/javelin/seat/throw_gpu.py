"""throw_gpu: the match's javelin on the GPU, batched with the official twin of your G1 (bodies/gpu/twin.py). An
optional Engineer tool: the twin alone is your robot without the javelin; this module adds the javelin in the right
hand, its release, its flight and the referee's facts of a trial, each from the match's own files (the twin model
g1_javelin_twin.xml is the match's model without what only shows; javelin_world.json holds the match's numbers the
model does not: the air model, the venue, the rules on the release, the fall rule, the power cap, the time limits,
the wind's and the gripper's ranges, the robot standing ready; both written by the sport's make_twin.py).

Run it with the kit's Python (/opt/train/bin/python):

    import sys; sys.path[:0] = ["/opt/ro/lib", "/opt/robot/lib"]
    import throw_gpu as TG                           # torch first (the kit's import-order rule)
    tw = TG.ThrowTwin("/opt/robot/g1_javelin_twin.xml", "/opt/robot/g1_chain.json", num_envs=4096)
    c = TG.Conditions(device=tw.dev, seed=0).sample(4096)       # the rounds' winds and gripper timing errors
    tw.stance(None, x=-12.0, y=0.0, facing=0.0, wind=c["wind"], jitter_s=c["jitter_s"])   # standing ready, javelin held
    tw.let_go(None, release_s=0.85)                  # the hand lets go 0.85 s after the start of the next control step
    st = tw.step(rows, kp=kp, kd=kd)                 # one 10 ms control step of robots (and their javelins)
    tw.result, tw.mark, tw.release, tw.flight        # the trial's end and the facts the referee judges

What runs as in the match (sports/_kit/throwing/world.py World.step, sport.py judge), per world, in the match frame (the
arc's crossing of the runway's middle line at the origin, +x down the runway):
  * the hold: the javelin welded to the right hand (the model's equality grip), touching the robot by the model's
    pairs, placed at the hold on reset (kit.grip.place);
  * the release: at a time you set (let_go: release_s after the start of the next control step, plus the world's
    gripper timing error), before that physics step, the weld off; the release state and the rules on the release
    (over the shoulder, the arm above horizontal, along the axis, the chest towards the throw: kit.throwing.style) are
    read as the match reads them;
  * the flight: let go, the javelin no longer touches the robot (the match's free_after_release); it flies by its state
    at the release alone: MuJoCo's semi-implicit step of a free rigid body (1 ms, float64, in one Warp kernel) under
    gravity and kit.aero.Slender in the world's wind, to its first touch of the ground (the part that touches first,
    where: the capsule-plane contact of MuJoCo); in the twin's MuJoCo Warp world it is parked out of reach;
  * the referee's facts every physics step: the robot's contacts with the ground beyond the arc or the lines from its
    ends (any part, any force: a foul), the fall rule (the mean ground load on the parts but the feet over its window,
    the torso's tilt, the pelvis's height), the whole-body power (its largest 10 ms and 1 s means of the positive
    mechanical power), a blown-up world (NaN or > 1e10: the match's MuJoCo resets and fouls it);
  * the end of a trial as the match ends it (a foul at once, no release by the trial cap, no landing by the flight cap,
    settle_s standing after the landing) and its result (sport.py judge, in its order): VALID with the mark (to the
    centimetre below), or the first rule broken (FOULS).

What is not the match:
  * the robot in float32 MuJoCo Warp, not float64 MuJoCo C: the release state agrees closely (the sport's parity test,
    throw_parity.py), the mark of a single trial can differ by centimetres, decisions on a rule's edge can differ;
  * one robot per world, no scripted athletes, no series, no camera image (your match program sees the windsocks, not
    the wind), no self-collision record (recorded only in the match, never judged);
  * stance() puts the robot at the match's ready pose at once (the match also holds its stand two control steps before
    the whistle: a pose at rest under it).

Events only: the twin gives what happened, never a reward.
"""
from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, "/opt/robot/lib", os.path.abspath(os.path.join(HERE, "..", "..", ".."))):
    # the seat: bodies.gpu in /opt/robot/lib; a checkout: the repository root
    if os.path.isdir(os.path.join(_p, "bodies", "gpu")) and _p not in sys.path:
        sys.path.append(_p)

from bodies.gpu import twin as T  # noqa: E402  (torch, torch._dynamo, then warp / mujoco_warp: keep this first)

import mujoco  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warp as wp  # noqa: E402

wp.init()

LIVE, VALID = 0, 1
FOULS = ("unstable", "stepped_out", "fell", "power", "no_release", "not_over_shoulder", "slung", "not_along_axis",
         "back_to_arc", "not_landed", "not_tip_first", "short", "outside_sector")      # sport.py judge's order
RESULTS = ("live", "valid") + FOULS
CODE = {name: i for i, name in enumerate(RESULTS)}
FALL_WHY = ("none", "load", "tilt", "pelvis")
PARK = (0.0, 0.0, 1000.0)                         # where the let-go javelin waits in the twin's MuJoCo Warp world
MAXVAL = 1e10                                     # MuJoCo's mjMAXVAL: a bad qpos / qvel / qacc


def default_world(model=None) -> str:
    """javelin_world.json beside the twin model, else in /opt/robot (the seat), else beside this file (a checkout)."""
    near = [os.path.dirname(os.path.abspath(os.fspath(model)))] if isinstance(model, (str, os.PathLike)) \
        and not str(model).lstrip().startswith("<") else []
    for d in near + ["/opt/robot", HERE]:
        if os.path.isfile(p := os.path.join(d, "javelin_world.json")):
            return p
    raise FileNotFoundError("javelin_world.json")


def load_world(path) -> dict:
    with open(path) as fh:
        w = json.load(fh)
    if w.get("schema") != "ro-throw-twin/1":
        raise ValueError(f"{path}: not a throwing twin's numbers")
    if w["implement"]["aero"]["model"] != "Slender" or w["implement"]["aero"]["axis"] != 0:
        raise NotImplementedError("the GPU flight has kit.aero.Slender along body x (the javelin)")
    if w["venue"]["board"]:
        raise NotImplementedError("no stop board in the twin (the shot put's)")
    return w


# ---------------------------------------------------------------------------------------------- the venue (venue.py)
def overstep(p: torch.Tensor, venue: dict) -> torch.Tensor:
    """venue.overstep on tensors (..., >= 2): how far beyond the foul line a point is (m; < 0 behind it)."""
    cx, cy = venue["centre"]
    R = venue["radius"]
    if venue["kind"] == "circle":
        return torch.hypot(p[..., 0] - cx, p[..., 1] - cy) - R
    y = torch.clamp((p[..., 1] - cy).abs(), max=venue["runway_width"] / 2)
    return p[..., 0] - (cx + torch.sqrt(R * R - y * y))


def beyond(p: torch.Tensor, venue: dict) -> torch.Tensor:
    cx, cy = venue["centre"]
    return torch.hypot(p[..., 0] - cx, p[..., 1] - cy) > venue["radius"]


def in_sector(p: torch.Tensor, venue: dict) -> torch.Tensor:
    cx, cy = venue["centre"]
    return torch.rad2deg(torch.atan2(p[..., 1] - cy, p[..., 0] - cx)).abs() <= venue["sector_deg"] / 2


def mark(p: torch.Tensor, venue: dict) -> torch.Tensor:
    """venue.mark: from the inner edge of the arc (circle) along the line to its centre, down to the centimetre."""
    cx, cy = venue["centre"]
    d = torch.hypot(p[..., 0].double() - cx, p[..., 1].double() - cy)
    return torch.floor((d - venue["radius"]) * 100 + 1e-9) / 100


def _round(x: torch.Tensor, digits: int) -> torch.Tensor:
    s = 10.0 ** digits
    return torch.round(x * s) / s


# ---------------------------------------------------------------------------------------------- the flight
@wp.func
def _q2m(w: wp.float64, x: wp.float64, y: wp.float64, z: wp.float64) -> wp.mat33d:
    """mju_quat2Mat (a unit quaternion w x y z)."""
    two = wp.float64(2.0)
    return wp.mat33d(w * w + x * x - y * y - z * z, two * (x * y - w * z), two * (x * z + w * y),
                     two * (x * y + w * z), w * w - x * x + y * y - z * z, two * (y * z - w * x),
                     two * (x * z - w * y), two * (y * z + w * x), w * w - x * x - y * y + z * z)


@wp.func
def _unit4(q: wp.vec4d) -> wp.vec4d:
    """mju_normalize4."""
    n = wp.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < wp.float64(1e-15):
        return wp.vec4d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    if wp.abs(n - wp.float64(1.0)) > wp.float64(1e-15):
        return wp.vec4d(q[0] / n, q[1] / n, q[2] / n, q[3] / n)
    return q


@wp.func
def _mulq(a: wp.vec4d, b: wp.vec4d) -> wp.vec4d:
    """mju_mulQuat."""
    return wp.vec4d(a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


@wp.func
def _integrate(q: wp.vec4d, w: wp.vec3d, dt: wp.float64) -> wp.vec4d:
    """mju_quatIntegrate: q rotated by the body-frame angular velocity w over dt."""
    n = wp.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    ax = wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
    if n >= wp.float64(1e-15):
        ax = w
        if wp.abs(n - wp.float64(1.0)) > wp.float64(1e-15):
            ax = wp.vec3d(w[0] / n, w[1] / n, w[2] / n)
    angle = dt * n
    r = wp.vec4d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    if angle != wp.float64(0.0):
        s = wp.sin(angle * wp.float64(0.5))
        r = wp.vec4d(wp.cos(angle * wp.float64(0.5)), ax[0] * s, ax[1] * s, ax[2] * s)
    return _mulq(_unit4(q), r)


@wp.kernel
def _fly_kernel(p0: wp.array2d(dtype=wp.float64), q0: wp.array2d(dtype=wp.float64), v0: wp.array2d(dtype=wp.float64),
                w0: wp.array2d(dtype=wp.float64), r0: wp.array2d(dtype=wp.float64), wind: wp.array2d(dtype=wp.float64),
                active: wp.array(dtype=wp.int32), n_max: int, dt: wp.float64, mass: wp.float64, inertia: wp.vec3d,
                grav: wp.vec3d, aero: wp.array(dtype=wp.float64), gpos: wp.array2d(dtype=wp.float64),
                gaxis: wp.array2d(dtype=wp.float64), gsize: wp.array2d(dtype=wp.float64), ngeom: int,
                landed: wp.array(dtype=wp.int32), steps: wp.array(dtype=wp.int32), part: wp.array(dtype=wp.int32),
                end: wp.array2d(dtype=wp.float64), apex: wp.array(dtype=wp.float64)):
    """One javelin per thread, from its release state to its first touch of the ground (module docstring)."""
    i = wp.tid()
    landed[i] = 0
    steps[i] = 0
    part[i] = -1
    if active[i] == 0:
        return
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    p = wp.vec3d(p0[i, 0], p0[i, 1], p0[i, 2])
    q = wp.vec4d(q0[i, 0], q0[i, 1], q0[i, 2], q0[i, 3])
    v = wp.vec3d(v0[i, 0], v0[i, 1], v0[i, 2])
    om = wp.vec3d(w0[i, 0], w0[i, 1], w0[i, 2])
    rp = wp.mat33d(r0[i, 0], r0[i, 1], r0[i, 2], r0[i, 3], r0[i, 4], r0[i, 5], r0[i, 6], r0[i, 7], r0[i, 8])
    wd = wp.vec3d(wind[i, 0], wind[i, 1], wind[i, 2])
    length, diam, cp, k_lift, k_cross, k_axial, k_damp, rho = aero[0], aero[1], aero[2], aero[3], aero[4], aero[5], \
        aero[6], aero[7]
    top = p[2]
    k = int(0)
    done = int(0)
    while k < n_max and done == 0:
        qn = _unit4(q)
        rot = _q2m(qn[0], qn[1], qn[2], qn[3])                  # the forward of this step (xmat)
        for g in range(ngeom):                                   # the contacts of this step: capsule-plane, end 1 first
            if done == 0:
                c = p + rot * wp.vec3d(gpos[g, 0], gpos[g, 1], gpos[g, 2])
                a = rot * wp.vec3d(gaxis[g, 0], gaxis[g, 1], gaxis[g, 2])
                for side in range(2):
                    if done == 0:
                        sg = one
                        if side == 1:
                            sg = -one
                        e = c + (sg * gsize[g, 1]) * a
                        dist = e[2] - gsize[g, 0]
                        if dist <= zero:
                            landed[i] = 1
                            steps[i] = k + 1
                            part[i] = g
                            end[i, 0] = e[0]
                            end[i, 1] = e[1]
                            end[i, 2] = e[2] - (gsize[g, 0] + dist * wp.float64(0.5))
                            done = 1
        if done == 0:
            # kit.aero.Slender.load on the state the match's aero.apply reads: this velocity, the last forward's rotation
            u = v - wd
            speed = wp.length(u)
            f = wp.vec3d(zero, zero, zero)
            tq = wp.vec3d(zero, zero, zero)
            if speed >= wp.float64(1e-6):
                e = wp.vec3d(rp[0, 0], rp[1, 0], rp[2, 0])
                ua = wp.dot(u, e)
                cr = u - ua * e
                s = wp.length(cr) / speed
                cc = ua / speed
                qd = wp.float64(0.5) * rho * speed * speed
                side_a = length * diam
                normal = qd * side_a * (k_lift * s * cc + k_cross * s * s)
                fn = wp.vec3d(zero, zero, zero)
                if s > wp.float64(1e-9):
                    fn = (-normal) * cr / (s * speed)
                fa = (-qd * wp.float64(12.0) * wp.float64(math.pi) * diam * diam / wp.float64(4.0) * k_axial * cc
                      * wp.abs(cc)) * e
                omw = rp * om
                wperp = omw - wp.dot(omw, e) * e
                damp = (-qd * side_a * k_damp * length * length * length / (wp.float64(8.0) * wp.max(speed, one))) \
                    * wperp
                f = fn + fa
                tq = wp.cross((-cp) * e, fn) + damp
            # MuJoCo's free body (frame at the centre of mass, principal axes): the semi-implicit step
            acc = f / mass + grav
            tb = wp.transpose(rot) * tq
            iw = wp.vec3d(inertia[0] * om[0], inertia[1] * om[1], inertia[2] * om[2])
            gy = wp.cross(om, iw)
            dw = wp.vec3d((tb[0] - gy[0]) / inertia[0], (tb[1] - gy[1]) / inertia[1], (tb[2] - gy[2]) / inertia[2])
            v = v + dt * acc
            om = om + dt * dw
            p = p + dt * v
            q = _integrate(q, om, dt)
            rp = rot
            top = wp.max(top, p[2])
            k = k + 1
    apex[i] = top


@wp.kernel
def _ground_kernel(nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), pos: wp.array(dtype=wp.vec3),
                   worldid: wp.array(dtype=int), efc_adr: wp.array2d(dtype=int), force: wp.array2d(dtype=float),
                   gclass: wp.array(dtype=wp.int32), circle: int, cx: wp.float64, cy: wp.float64, R: wp.float64,
                   half_w: wp.float64, over: wp.array(dtype=wp.float64), load: wp.array(dtype=wp.float64)):
    """World.watch over this step's contacts: per world the furthest a robot-ground contact is past the foul line
    (venue.overstep) and the normal force of the non-foot robot-ground contacts (FallWatch's load); only the nacon
    live contacts (the robot's: class 1 a foot, 2 the rest; 3 the ground)."""
    c = wp.tid()
    if c >= nacon[0]:
        return
    g = geom[c]
    a = gclass[g[0]]
    b = gclass[g[1]]
    if not ((a == 3 and (b == 1 or b == 2)) or (b == 3 and (a == 1 or a == 2))):
        return
    w = worldid[c]
    x = wp.float64(pos[c][0]) - cx
    y = wp.float64(pos[c][1]) - cy
    o = wp.float64(0.0)
    if circle == 1:
        o = wp.sqrt(x * x + y * y) - R
    else:
        ya = wp.min(wp.abs(y), half_w)
        o = x - wp.sqrt(R * R - ya * ya)
    wp.atomic_max(over, w, o)
    k = efc_adr[c, 0]
    if (a == 2 or b == 2) and k >= 0:
        wp.atomic_add(load, w, wp.float64(force[w, k]))


def _wp_device(dev: torch.device) -> str:
    return "cpu" if dev.type == "cpu" else f"cuda:{dev.index or 0}"


class _torch_stream:
    """Warp's launch ordered with torch (shuttle_gpu.py's): on a given Warp stream, or after torch's current stream."""

    def __init__(self, dev: torch.device, stream=None):
        self.dev, self.stream, self.s = dev, stream, None

    def __enter__(self):
        if self.dev.type == "cpu":
            return self
        if self.stream is not None:
            self.s = wp.ScopedStream(self.stream)
            self.s.__enter__()
        else:
            torch.cuda.current_stream(self.dev).synchronize()
        return self

    def __exit__(self, *a):
        if self.s is not None:
            self.s.__exit__(*a)
        elif self.dev.type != "cpu":
            wp.synchronize_device(_wp_device(self.dev))
        return False


class Flight:
    """The let-go javelin's flight (module docstring), from the twin model's javelin (mass, inertia, geoms in their order,
    gravity, the physics step) and the world numbers (the air model, the flight cap)."""

    def __init__(self, model, world: dict, device="cpu"):
        m = T.load_model(model)
        imp = world["implement"]
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, imp["body"])
        if np.abs(m.body_ipos[self.body]).max() > 0 or np.abs(m.body_iquat[self.body] - [1, 0, 0, 0]).max() > 0:
            raise ValueError("the javelin's frame must be its principal frame at its centre of mass")
        self.dev = torch.device(device)
        self.dt = float(m.opt.timestep)
        self.n_max = int(round(world["flight_cap_s"] / self.dt))
        self.mass = float(m.body_mass[self.body])
        self.inertia = [float(x) for x in m.body_inertia[self.body]]
        self.grav = [float(x) for x in m.opt.gravity]
        a = imp["aero"]
        self.aero = torch.tensor([a["length"], a["diameter"], a["cp_behind_cg_m"], a["k_lift"], a["k_cross"],
                                  a["k_axial"], a["k_damp"], imp["rho"]], dtype=torch.float64, device=self.dev)
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.body and (m.geom_contype[g] or m.geom_conaffinity[g])]
        if any(m.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE for g in geoms):
            raise NotImplementedError("the GPU flight's contacts are capsules (the javelin's geoms)")
        self.parts = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in geoms]
        axes = []
        for g in geoms:
            r = np.zeros(9)
            mujoco.mju_quat2Mat(r, m.geom_quat[g])
            axes.append(r.reshape(3, 3)[:, 2])
        f64 = dict(dtype=torch.float64, device=self.dev)
        self.gpos = torch.tensor(np.array([m.geom_pos[g] for g in geoms]), **f64)
        self.gaxis = torch.tensor(np.array(axes), **f64)
        self.gsize = torch.tensor(np.array([m.geom_size[g][:2] for g in geoms]), **f64)
        self.first = torch.tensor([p in imp["first_parts"] or not imp["first_parts"] for p in self.parts],
                                  device=self.dev)

    def __call__(self, p, quat, v, w, wind, rot_prev=None, mask=None, stream=None) -> dict:
        """Javelins (N, ...) let go at p (3), quat (w x y z), v (3, world), w (3, its own frame: a free joint's qvel),
        in wind (3); rot_prev (N, 3, 3): the rotation of the last forward before the release (the match's aero reads
        it at the first step; default the rotation of quat). Returns landed (bool), t (s from the release to the
        step the match reports the landing at), steps, part (index into .parts, -1 none), first_ok (the part may
        touch first), pos (the first contact's point), apex (m)."""
        dev = self.dev
        f64 = torch.float64
        P = torch.as_tensor(p, dtype=f64, device=dev).reshape(-1, 3).contiguous()
        N = P.shape[0]
        Q = torch.as_tensor(quat, dtype=f64, device=dev).reshape(N, 4).contiguous()
        if rot_prev is None:
            qn = Q / Q.norm(dim=-1, keepdim=True)
            rot_prev = quat_mat(qn)
        R = torch.as_tensor(rot_prev, dtype=f64, device=dev).reshape(N, 9).contiguous()
        V = torch.as_tensor(v, dtype=f64, device=dev).reshape(N, 3).contiguous()
        Wb = torch.as_tensor(w, dtype=f64, device=dev).reshape(N, 3).contiguous()
        Wd = torch.as_tensor(wind, dtype=f64, device=dev).expand(N, 3).contiguous()
        act = torch.ones(N, dtype=torch.int32, device=dev) if mask is None else mask.to(torch.int32).contiguous()
        out = {"landed": torch.zeros(N, dtype=torch.int32, device=dev), "steps": torch.zeros(N, dtype=torch.int32, device=dev),
               "part": torch.zeros(N, dtype=torch.int32, device=dev), "pos": torch.zeros(N, 3, dtype=f64, device=dev),
               "apex": torch.zeros(N, dtype=f64, device=dev)}
        if N:
            Wp = wp.from_torch
            with _torch_stream(dev, stream):
                wp.launch(_fly_kernel, dim=N, device=_wp_device(dev),
                          inputs=[Wp(P), Wp(Q), Wp(V), Wp(Wb), Wp(R), Wp(Wd), Wp(act), self.n_max, self.dt, self.mass,
                                  wp.vec3d(*self.inertia), wp.vec3d(*self.grav), Wp(self.aero), Wp(self.gpos),
                                  Wp(self.gaxis), Wp(self.gsize), len(self.parts)],
                          outputs=[Wp(out["landed"]), Wp(out["steps"]), Wp(out["part"]), Wp(out["pos"]),
                                   Wp(out["apex"])])
        part = out["part"].long()
        return {"landed": out["landed"].bool(), "steps": out["steps"].long(), "t": out["steps"].double() * self.dt,
                "part": part, "first_ok": self.first[part.clamp(min=0)] & (part >= 0), "pos": out["pos"],
                "apex": out["apex"]}


def quat_mat(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) unit quaternions w x y z -> (..., 3, 3) rotations (mju_quat2Mat)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], -1).reshape(
        *q.shape[:-1], 3, 3)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a0, a1, a2, a3 = a.unbind(-1)
    b0, b1, b2, b3 = b.unbind(-1)
    return torch.stack([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3, a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1, a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0], -1)


# ---------------------------------------------------------------------------------------------- the trial's conditions
class Conditions:
    """The wind of a round and a trial's gripper timing error, drawn as the match draws them (kit.wind.draw: speed
    uniform in wind_speed, direction uniform in heading_deg; kit.throwing.sport: the error normal with jitter_s,
    clipped at jitter_clip_sigma). Every range is an argument; the defaults are the match's (javelin_world.json)."""

    def __init__(self, world: dict | str | None = None, device="cpu", seed: int = 0):
        self.w = world if isinstance(world, dict) else load_world(world or default_world())
        self.dev = torch.device(device)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self.gen, device=self.dev, dtype=torch.float64)

    def sample(self, n: int, wind_speed=None, heading_deg=(-180.0, 180.0), jitter_s=None, jitter_clip_sigma=None) -> dict:
        """wind (n, 3) m/s (horizontal), jitter_s (n,) s."""
        ws = (0.0, self.w["wind_max_m_s"]) if wind_speed is None else wind_speed
        sig = self.w["jitter_s"] if jitter_s is None else jitter_s
        clip = self.w["jitter_clip_sigma"] if jitter_clip_sigma is None else jitter_clip_sigma
        s, h = self._u(n, *ws), torch.deg2rad(self._u(n, *heading_deg))
        wind = torch.stack([s * torch.cos(h), s * torch.sin(h), torch.zeros_like(s)], -1)
        j = torch.randn(n, generator=self.gen, device=self.dev, dtype=torch.float64) * sig
        return {"wind": wind, "jitter_s": j.clamp(-clip * sig, clip * sig)}


# ---------------------------------------------------------------------------------------------- the twin
class ThrowTwin(T.GpuTwin):
    """GpuTwin with the match's javelin and the referee's facts of a trial in every world (module docstring). Extra
    argument: world (javelin_world.json; default beside the model).

    stance(ids, x, y, facing, wind, jitter_s): a trial begins in worlds ids: the robot standing ready at (x, y) facing
    `facing` degrees (+ = left of +x), the javelin held, the round's wind (3) and the gripper's timing error (s).
    let_go(ids, release_s): the hand lets go release_s after the start of the next control step (plus the timing
    error), unless it has let go. After each step():
      result (N,) LIVE, VALID or the first rule broken (RESULTS / CODE); mark (N,) m for VALID, else NaN;
      ended, released, landed (N,) bool; released_now, landed_now, ended_now (N,): this control step's;
      release: the state as the hand let go (t, pos, vel, speed, angle, heading, attitude) and the rules' facts (above,
        arm_deg, axis_deg, chest_deg), as the match records them;
      flight: landed, t (s from the release), part (the index into .parts that touched first), first_ok, pos, apex;
      overstep (m, the largest so far; >= 0 a foul), fall (the code in FALL_WHY), fall_t, power_kw (N, 2: the 10 ms and
        1 s peaks so far), unstable; t_s the trial's clock (s)."""

    def __init__(self, model, chain, num_envs: int = 1024, device: str = "cuda:0", world=None, **kw):
        self._ready = False
        self.world = W = load_world(world or default_world(model))
        super().__init__(T.load_model(model), chain, num_envs=num_envs, device=device, **kw)
        m, dev, N = self.m, self.dev, self.n_envs
        self.venue = W["venue"]
        self.flight_model = Flight(m, W, device=dev)
        self.parts = self.flight_model.parts
        name = lambda o, n: mujoco.mj_name2id(m, o, n)  # noqa: E731
        B = mujoco.mjtObj.mjOBJ_BODY
        self.jav = name(B, W["implement"]["body"])                 # the javelin: its body, qpos and dof addresses
        self.jav_q = int(m.jnt_qposadr[m.body_jntadr[self.jav]])
        self.jav_v = int(m.jnt_dofadr[m.body_jntadr[self.jav]])
        self.eq = name(mujoco.mjtObj.mjOBJ_EQUALITY, W["grip"]["equality"])
        self.hand = name(B, W["grip"]["hand"])
        rel = m.eq_data[self.eq]
        self.grip_pos = torch.tensor(rel[3:6], dtype=torch.float32, device=dev)
        self.grip_quat = torch.tensor(rel[6:10], dtype=torch.float32, device=dev)
        styles = {s["rule"]: s for s in W["style"]}
        self.style = styles
        if set(styles) - {"OverShoulder", "Aligned", "FacesThrow"}:
            raise NotImplementedError(f"rules on the release: {set(styles)}")
        self.wrist = name(B, styles["OverShoulder"]["hand"])
        self.shoulder = name(B, styles["OverShoulder"]["shoulder"])
        self.chest = name(B, styles["FacesThrow"]["torso"])
        self.torso = name(B, W["fall_torso"])
        self.pelvis = self._robot_root_body
        # the referee's geoms: the robot's (feet: contype bit 1), the ground
        robot = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == self.pelvis
                 and (m.geom_contype[g] or m.geom_conaffinity[g])]
        cls = np.zeros(m.ngeom, np.int64)
        for g in robot:
            cls[g] = 1 if m.geom_contype[g] & 1 else 2
        cls[name(mujoco.mjtObj.mjOBJ_GEOM, "ground")] = 3
        self.gclass = torch.as_tensor(cls, device=dev)
        self._gclass32 = wp.array(cls.astype(np.int32), dtype=wp.int32, device=self.wp_device)
        t = wp.to_torch
        d = self.wd
        self.xmat = t(d.xmat).view(N, m.nbody, 3, 3)
        self.xquat = t(d.xquat).view(N, m.nbody, 4)
        self.qacc, self.qfrc_actuator = t(d.qacc), t(d.qfrc_actuator)
        self.eq_active = t(d.eq_active)
        self.n_contacts = d.contact.geom.shape[0]
        self._over = torch.empty(N, dtype=torch.float64, device=dev)
        self._ld = torch.empty(N, dtype=torch.float64, device=dev)
        self._over_wp, self._ld_wp = wp.from_torch(self._over), wp.from_torch(self._ld)
        dt = self.c.physics_dt
        fr = W["fall_rule"]
        self.fall_n = max(1, round(fr["load_window_s"] / dt))
        self.fall_cos = math.cos(math.radians(fr["tilt_deg"]))
        self.pwin = [max(1, round(W["power_windows_s"][k] / dt)) for k in ("peak_10ms", "sustained_1s")]
        self.trial_cap = int(round(W["trial_cap_s"] / self.c.control_dt))
        self.flight_cap = self.flight_model.n_max
        self.settle = int(round(W["settle_s"] / dt))
        ready = W["ready"]
        order = [ready["joints"].index(j) for j in self.c.joints]
        self.ready_q = torch.tensor(np.asarray(ready["q"])[order], dtype=torch.float32, device=dev)
        self.ready_row = torch.tensor(np.asarray(ready["row"])[order], dtype=torch.float32, device=dev)
        self.ready_root = torch.tensor(ready["root"], dtype=torch.float32, device=dev)
        f32, f64, L, B_ = torch.float32, torch.float64, torch.long, torch.bool
        z = lambda *s, dt_=f32, v=0.0: torch.full((N, *s), v, dtype=dt_, device=dev)  # noqa: E731
        self.wind, self.jitter = z(3, dt_=f64), z(dt_=f64)
        self.phys, self.ctl = z(dt_=L), z(dt_=L)
        self.release_k, self.landed_k = z(dt_=L, v=-1), z(dt_=L, v=-1)
        self.released, self.landed, self.ended = z(dt_=B_), z(dt_=B_), z(dt_=B_)
        self.released_now, self.landed_now, self.ended_now = z(dt_=B_), z(dt_=B_), z(dt_=B_)
        self.result, self.mark = z(dt_=L), z(dt_=f64, v=float("nan"))
        self.release = {k: z(3) for k in ("pos", "vel")}
        self.release.update({k: z(v=float("nan")) for k in ("t", "speed", "angle", "heading", "attitude", "above",
                                                             "arm_deg", "axis_deg", "chest_deg")})
        self.flight = {"landed": z(dt_=B_), "t": z(dt_=f64, v=float("nan")), "part": z(dt_=L, v=-1),
                       "first_ok": z(dt_=B_), "pos": z(3, dt_=f64), "apex": z(dt_=f64)}
        self.overstep = z(dt_=f64, v=-math.inf)
        self.unstable = z(dt_=B_)
        self.fall, self.fall_t = z(dt_=L), z(v=float("nan"))
        self._load = torch.zeros(N, self.fall_n, dtype=f64, device=dev)
        self._pring = [torch.zeros(N, n, dtype=f64, device=dev) for n in self.pwin]
        self._psum = [z(dt_=f64) for _ in self.pwin]
        self._ppeak = [z(dt_=f64) for _ in self.pwin]
        self._sub_i = 0
        self._due = False
        self._park = torch.tensor([*PARK, 1.0, 0.0, 0.0, 0.0], dtype=self.qpos.dtype, device=dev)
        self._ready = True
        self.reset()

    # ------------------------------------------------------------------ the root, the hold
    @property
    def _robot_root_body(self) -> int:
        m = self.m
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, self.prefix + self.c.joints[0])
        return int(m.body_rootid[m.jnt_bodyid[j]])

    def _root_to_robot(self):
        """GpuTwin takes the model's first free joint as the robot's root: here the javelin's comes first (the
        match's model order), so the root is the robot's own."""
        m = self.m
        j = int(m.body_jntadr[self._robot_root_body])
        self.rq7 = int(m.jnt_qposadr[j]) + torch.arange(7, device=self.dev)
        self.rv6 = int(m.jnt_dofadr[j]) + torch.arange(6, device=self.dev)
        self._rooted = True

    def reset(self, env_ids=None, wind=None, jitter_s=None, **kw) -> dict:
        """GpuTwin.reset (the robot) and a new trial: the javelin in the hand (kit.grip.place), the wind and the timing
        error (default none), the trial's clock and facts afresh."""
        if not getattr(self, "_rooted", False):
            self._root_to_robot()
        st = super().reset(env_ids=env_ids, **kw)
        if not self._ready:
            return st
        ids = torch.arange(self.n_envs, device=self.dev) if env_ids is None else \
            torch.as_tensor(env_ids, device=self.dev).long().reshape(-1)
        with self._in():
            self._hold(ids)
            k = len(ids)
            self.wind[ids] = torch.zeros(k, 3, dtype=torch.float64, device=self.dev) if wind is None else \
                torch.as_tensor(wind, dtype=torch.float64, device=self.dev).expand(k, 3)
            self.jitter[ids] = 0.0 if jitter_s is None else \
                torch.as_tensor(jitter_s, dtype=torch.float64, device=self.dev).expand(k)
            for x in (self.phys, self.ctl):
                x[ids] = 0
            for x in (self.release_k, self.landed_k):
                x[ids] = -1
            for x in (self.released, self.landed, self.ended, self.released_now, self.landed_now, self.ended_now,
                      self.unstable):
                x[ids] = False
            self.result[ids] = LIVE
            self.mark[ids] = float("nan")
            for key, x in self.release.items():
                x[ids] = 0.0 if key in ("pos", "vel") else float("nan")
            for key, x in self.flight.items():
                x[ids] = {"landed": False, "first_ok": False, "part": -1, "t": float("nan")}.get(key, 0.0)
            self.overstep[ids] = -math.inf
            self.fall[ids] = 0
            self.fall_t[ids] = float("nan")
            self._load[ids] = 0.0
            for r, s, p in zip(self._pring, self._psum, self._ppeak):
                r[ids], s[ids], p[ids] = 0.0, 0.0, 0.0
            st = self.state()
        self._out()
        return st

    def _hold(self, ids):
        """kit.grip.place for worlds ids: the javelin where the hold puts it in the hand, at rest, the weld on."""
        h = self.hand
        pos = self.xpos[ids, h].float() + (self.xmat[ids, h].float() @ self.grip_pos)
        quat = quat_mul(self.xquat[ids, h].float(), self.grip_quat.expand(len(ids), 4))
        q, v = self.jav_q, self.jav_v
        self.qpos[ids, q:q + 3] = pos.to(self.qpos.dtype)
        self.qpos[ids, q + 3:q + 7] = quat.to(self.qpos.dtype)
        self.qvel[ids, v:v + 6] = 0.0
        self.eq_active[ids, self.eq] = True
        with wp.ScopedDevice(self.wp_device):
            mjw.forward(self.wm, self.wd)

    def stance(self, env_ids=None, x=0.0, y=0.0, facing=0.0, wind=None, jitter_s=None) -> dict:
        """A trial begins in worlds env_ids (default all): the robot standing ready at (x, y) facing `facing` degrees
        (the match's stance: the ready pose of World.stand turned and moved there, its stand's targets in force, the
        javelin held), the round's wind and the gripper's timing error. x, y, facing: numbers or one per world."""
        ids = torch.arange(self.n_envs, device=self.dev) if env_ids is None else \
            torch.as_tensor(env_ids, device=self.dev).long().reshape(-1)
        k = len(ids)
        f32 = dict(dtype=torch.float32, device=self.dev)
        X, Y = torch.as_tensor(x, **f32).expand(k), torch.as_tensor(y, **f32).expand(k)
        yaw = torch.deg2rad(torch.as_tensor(facing, **f32).expand(k))
        c, s = torch.cos(yaw), torch.sin(yaw)
        r = self.ready_root
        pos = torch.stack([X + c * r[0] - s * r[1], Y + s * r[0] + c * r[1], r[2].expand(k)], -1)
        quat = quat_mul(T.yaw_quat(yaw), r[3:7].expand(k, 4))
        self.reset(ids, q=self.ready_q, pos=pos, quat=quat, wind=wind, jitter_s=jitter_s)
        with self._in():
            self.row[ids] = self.ready_row
        self._out()
        return self.state()

    def let_go(self, env_ids=None, release_s=0.0):
        """The hand lets go release_s (a number or one per world) after the start of the next control step, plus the
        world's timing error (at least one physics step on), in worlds that still hold the javelin (World.set_plan)."""
        ids = torch.arange(self.n_envs, device=self.dev) if env_ids is None else \
            torch.as_tensor(env_ids, device=self.dev).long().reshape(-1)
        with self._in():
            rs = torch.as_tensor(release_s, dtype=torch.float64, device=self.dev).expand(len(ids))
            n = torch.round((rs + self.jitter[ids]) / self.c.physics_dt).long().clamp(min=1)
            ok = ~self.released[ids] & ~self.ended[ids]
            self.release_k[ids] = torch.where(ok, self.phys[ids] + n, self.release_k[ids])
        self._out()

    # ------------------------------------------------------------------ stepping
    def step(self, rows, n: int = 1, qd=None, tau=None, kp=None, kd=None) -> dict:
        for x in (self.released_now, self.landed_now, self.ended_now):
            x.zero_()
        st = dict(super().step(rows, n=n, qd=qd, tau=tau, kp=kp, kd=kd))
        st.update(result=self.result, mark=self.mark, released=self.released, landed=self.landed, ended=self.ended,
                  t_s=self.ctl.double() * self.c.control_dt)
        return st

    def _phys(self):
        if not self._ready:
            return super()._phys()
        if self._sub_i == 0:                         # one host read a control step: a release due in it?
            due = (self.release_k >= 0) & ~self.released & ~self.ended & (self.release_k < self.phys + self.sub)
            self._due = bool(due.any())
        if self._due:
            self._let_go_now()
        super()._phys()
        self._after()
        self._sub_i += 1
        if self._sub_i == self.sub:
            self._sub_i = 0
            self._control_step_end()

    def _let_go_now(self):
        """World.step at the release: the release state and the rules' facts read before this physics step (the
        last forward's positions, this velocity), the weld off, the flight flown, the javelin parked."""
        rel = ~self.released & ~self.ended & (self.release_k == self.phys)
        j, jq, dof = self.jav, self.jav_q, self.jav_v
        v = self.qvel[:, dof:dof + 3].double()
        wb = self.qvel[:, dof + 3:dof + 6].double()
        if self.world["implement"]["spin"] is not None:            # kit.grip.release: a disc's spin about body z
            wb = torch.zeros_like(wb)
            wb[:, 2] = float(self.world["implement"]["spin"])
        rot = self.xmat[:, j].double()
        speed = v.norm(dim=-1)
        R = self.release

        def upd(key, val):
            R[key] = torch.where(rel if val.dim() == 1 else rel[:, None], val.to(R[key].dtype), R[key])
        upd("t", _round(self.phys.double() * self.c.physics_dt, 4))
        upd("pos", self.xpos[:, j].float())
        upd("vel", v.float())
        upd("speed", speed)
        upd("angle", torch.rad2deg(torch.asin((v[:, 2] / speed.clamp_min(1e-9)).clamp(-1, 1))))
        upd("heading", torch.rad2deg(torch.atan2(v[:, 1], v[:, 0])))
        upd("attitude", torch.rad2deg(torch.asin(rot[:, 2, 0].clamp(-1, 1))))
        a = (self.xpos[:, self.wrist] - self.xpos[:, self.shoulder]).double()                 # style.OverShoulder
        h = v[:, :2] / v[:, :2].norm(dim=-1, keepdim=True).clamp_min(1e-9)
        side = (a[:, 0] * -h[:, 1] + a[:, 1] * h[:, 0]).abs()
        upd("above", _round(a[:, 2], 4))
        upd("arm_deg", _round(torch.rad2deg(torch.atan2(a[:, 2], side)), 2))
        c = (rot[:, :, 0] * v).sum(-1) / speed.clamp_min(1e-9)                                  # style.Aligned
        upd("axis_deg", _round(torch.rad2deg(torch.acos(c.clamp(-1, 1))), 2))
        fwd = self.xmat[:, self.chest, :, 0].double()                                           # style.FacesThrow
        upd("chest_deg", _round(torch.rad2deg(torch.atan2(fwd[:, 1], fwd[:, 0])).abs(), 2))
        f = self.flight_model(self.qpos[:, jq:jq + 3], self.qpos[:, jq + 3:jq + 7], v, wb, self.wind, rot_prev=rot,
                              mask=rel, stream=self._stream)
        F = self.flight
        F["landed"] = torch.where(rel, f["landed"], F["landed"])
        F["t"] = torch.where(rel, f["t"], F["t"])
        F["part"] = torch.where(rel, f["part"], F["part"])
        F["first_ok"] = torch.where(rel, f["first_ok"], F["first_ok"])
        F["pos"] = torch.where(rel[:, None], f["pos"], F["pos"])
        F["apex"] = torch.where(rel, f["apex"], F["apex"])
        self.landed_k = torch.where(rel & f["landed"], self.phys + f["steps"], self.landed_k)
        self.released = self.released | rel
        self.released_now = self.released_now | rel
        self.eq_active[:, self.eq] = self.eq_active[:, self.eq] & ~rel
        self._park_released()

    def _park_released(self):
        out, q, v = self.released[:, None], self.jav_q, self.jav_v
        self.qpos[:, q:q + 7] = torch.where(out, self._park, self.qpos[:, q:q + 7])
        self.qvel[:, v:v + 6] = torch.where(out, torch.zeros_like(self.qvel[:, v:v + 6]), self.qvel[:, v:v + 6])

    def _after(self):
        """After a physics step (World.step): the counters, the javelin's landing, the power, a blown-up world, the
        robot's contacts with the ground (World.watch: the foul line, the fall rule), for the live trials."""
        live = ~self.ended
        self.phys = self.phys + live.long()
        self._park_released()
        now = live & (self.landed_k >= 0) & (self.phys == self.landed_k)
        self.landed = self.landed | now
        self.landed_now = self.landed_now | now
        # the whole-body power (world.PowerMeter): sum of max(tau qdot, 0) over the motor joints
        p = (self.qfrc_actuator[:, self.jv] * self.qvel[:, self.jv]).double().clamp(min=0).sum(-1)
        for r, n, i in zip(self._pring, self.pwin, range(2)):
            col = ((self.phys - 1) % n)[:, None]
            old = r.gather(1, col)[:, 0]
            r.scatter_(1, col, torch.where(live, p, old)[:, None])
            self._psum[i] = torch.where(live, self._psum[i] + p - old, self._psum[i])
            full = live & (self.phys >= n)
            self._ppeak[i] = torch.where(full, torch.maximum(self._ppeak[i], self._psum[i] / n), self._ppeak[i])
        bad = torch.zeros_like(live)
        for x in (self.qpos, self.qvel, self.qacc):                  # MuJoCo's mj_checkPos / Vel / Acc
            bad = bad | ~torch.isfinite(x).all(-1) | (x.abs() > MAXVAL).any(-1)
        self.unstable = self.unstable | (live & bad)
        # the robot's ground contacts of this step
        v = self.venue
        self._over.fill_(-math.inf)
        self._ld.zero_()
        d = self.wd
        with _torch_stream(self.dev, self._stream):
            wp.launch(_ground_kernel, dim=self.n_contacts, device=self.wp_device,
                      inputs=[d.nacon, d.contact.geom, d.contact.pos, d.contact.worldid, d.contact.efc_address,
                              d.efc.force, self._gclass32, int(v["kind"] == "circle"), float(v["centre"][0]),
                              float(v["centre"][1]), float(v["radius"]), float(v["runway_width"]) / 2,
                              self._over_wp, self._ld_wp])
        self.overstep = torch.where(live, torch.maximum(self.overstep, self._over), self.overstep)
        load = self._ld
        # world.FallWatch
        col = ((self.phys - 1) % self.fall_n)[:, None]
        self._load.scatter_(1, col, torch.where(live, load, self._load.gather(1, col)[:, 0])[:, None])
        why = torch.zeros_like(self.fall)
        why = torch.where(self.xpos[:, self.pelvis, 2] < self.world["fall_rule"]["pelvis_z_m"], 3, why)
        why = torch.where(self.xmat[:, self.torso, 2, 2] < self.fall_cos, 2, why)
        why = torch.where(self._load.sum(-1) / self.fall_n > self.world["fall_rule"]["load_n"], 1, why)
        first = live & (self.fall == 0) & (why > 0)
        self.fall = torch.where(first, why, self.fall)
        self.fall_t = torch.where(first, _round(self.phys.double() * self.c.physics_dt, 4).float(), self.fall_t)

    def _control_step_end(self):
        """World.ended after a control step, and the referee's result (sport.judge) of the trials that end."""
        live = ~self.ended
        self.ctl = self.ctl + live.long()
        foul = self.unstable | (self.fall > 0) | (self.overstep >= 0)
        end = foul | (~self.released & (self.ctl >= self.trial_cap)) | \
            (self.released & ~self.landed & (self.phys - self.release_k >= self.flight_cap)) | \
            (self.landed & (self.phys - self.landed_k >= self.settle))
        end = live & end
        res, mk = self.judge()
        self.result = torch.where(end, res, self.result)
        self.mark = torch.where(end & (res == VALID), mk, self.mark)
        self.ended = self.ended | end
        self.ended_now = self.ended_now | end

    def judge(self) -> tuple[torch.Tensor, torch.Tensor]:
        """sport.judge on every world's facts as they stand: (the result code, the mark)."""
        R, F, W, st = self.release, self.flight, self.world, self.style
        kw = torch.stack([self._power(i) for i in range(2)], -1)
        caps = torch.tensor([W["power_cap_kw"]["peak_10ms"], W["power_cap_kw"]["sustained_1s"]], dtype=torch.float64,
                            device=self.dev)
        power = (_round(kw, 3) > caps).any(-1) if W["power_foul"] else torch.zeros_like(self.released)
        rules = [("unstable", self.unstable), ("stepped_out", self.overstep >= 0), ("fell", self.fall > 0),
                 ("power", power), ("no_release", ~self.released),
                 ("not_over_shoulder", R["above"] < 0), ("slung", R["arm_deg"] < st["OverShoulder"]["min_arm_deg"]),
                 ("not_along_axis", R["axis_deg"] > st["Aligned"]["max_deg"]),
                 ("back_to_arc", R["chest_deg"] > st["FacesThrow"]["max_deg"]),
                 ("not_landed", ~self.landed), ("not_tip_first", ~F["first_ok"]),
                 ("short", ~beyond(F["pos"], self.venue)), ("outside_sector", ~in_sector(F["pos"], self.venue))]
        res = torch.full_like(self.result, VALID)
        for name, cond in reversed(rules):
            res = torch.where(cond, CODE[name], res)
        return res, mark(F["pos"], self.venue)

    def _power(self, i: int) -> torch.Tensor:
        """kW: the largest mean over the window of the trial so far (a trial shorter than it: its mean)."""
        n = self.pwin[i]
        short = self.phys < n
        return torch.where(short, self._psum[i] / self.phys.clamp(min=1), self._ppeak[i]) / 1e3

    @property
    def power_kw(self) -> torch.Tensor:
        return torch.stack([self._power(i) for i in range(2)], -1)

    # ------------------------------------------------------------------ reading the worlds
    def state(self) -> dict:
        out = super().state()
        if self._ready:
            j, v = self.jav_q, self.jav_v
            out.update(implement_pos=self.qpos[:, j:j + 3].float(), implement_quat=self.qpos[:, j + 3:j + 7].float(),
                       implement_lin_vel=self.qvel[:, v:v + 3].float(), implement_ang_vel=self.qvel[:, v + 3:v + 6].float(),
                       holding=~self.released)
        return out

    def info(self) -> dict:
        out = super().info()
        out["javelin"] = {"parts": self.parts, "venue": self.venue, "style": self.style, "results": RESULTS,
                          "flight_cap_s": self.world["flight_cap_s"], "settle_s": self.world["settle_s"]}
        return out


__all__ = ["ThrowTwin", "Flight", "Conditions", "overstep", "beyond", "in_sector", "mark", "quat_mat", "quat_mul",
           "LIVE", "VALID", "FOULS", "RESULTS", "CODE", "FALL_WHY"]
