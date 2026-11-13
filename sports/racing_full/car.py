"""racing_full: the full-size autonomous single-seater (A2RL EAV24 / Super Formula SF23 class) in MuJoCo.

MuJoCo integrates one free rigid body (the sprung car). Everything at the wheels is computed here, as in racing-v4's
car.py (same Magic-Formula + relaxation-length tyre idea), but with a "ray-cast vehicle" layout: each corner casts a
ray from its suspension hard point down to the road (geom group 1); the corner force is a wheel-rate spring-damper
(suspension and tyre in series) on the compression; the tyre forces come from a combined-slip Magic Formula with
load sensitivity; all forces are summed into xfrc_applied of the chassis. Wheel spin is a state per wheel, driven by
the engine through a sequential gearbox and an open rear differential, and stopped by the brakes.

Aerodynamics: downforce 0.5*rho*ClA*v^2 split by the aero balance between the axles, drag 0.5*rho*CdA*v^2 at the
centre of gravity.

Drive-by-wire inputs (what the A2RL / IAC autonomy stacks send): throttle 0..1, brake 0..1 (fraction of the maximum
brake pressure), steering (road-wheel angle, rad), gear 1..6. The actuators have rate limits and lags (STEER_RATE,
BRAKE_TAU, SHIFT_TIME).

Parameters: see PARAMS; every value is tagged in the report with its source or "est.".
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

G = 9.81
RHO = 1.20

PARAMS = dict(
    mass=750.0,            # kg, EAV24 with sensors and compute, no driver (est.; SF23 minimum with driver 670 kg + sensor kit)
    Iz=900.0, Ix=250.0, Iy=850.0,  # kg m^2 (est., scaled from F3/F1 values)
    wheelbase=3.115,       # m (SF19/SF23 class, est.)
    w_front=0.45,          # static weight fraction on the front axle (est.)
    track_f=1.60, track_r=1.55,   # m (est.)
    h_cg=0.30,             # m (est.)
    r_wheel=0.31,          # m: SF23 tyres 270/620R13 front, 360/620R13 rear (620 mm diameter; loaded radius est.)
    I_wheel=1.2,           # kg m^2 per wheel incl. brake disc (est.)
    k_wheel=180e3,         # N/m wheel rate (suspension + tyre in series, est.)
    c_wheel=7.0e3,         # N s/m (est., damping ratio ~0.45)
    ClA=3.4,               # m^2 downforce coefficient x area (est.)
    CdA=1.10,              # m^2 drag coefficient x area (est.)
    aero_front=0.42,       # fraction of downforce on the front axle (est.)
    P_max=405e3,           # W  (550 PS class 2.0 L turbo, est.)
    T_max=520.0,           # N m engine torque cap (est.)
    rpm_idle=3500.0, rpm_max=10500.0,
    gears=(11.1, 8.5, 6.85, 5.64, 4.63, 3.84),  # overall ratios incl. final drive (est., top gear ~88 m/s at 10500 rpm)
    eta=0.92,              # driveline efficiency (est.)
    T_engine_brake=60.0,   # N m engine braking at zero throttle (est.)
    shift_time=0.05,       # s torque interruption per shift (est., seamless-shift gearboxes are 0.03-0.06 s)
    T_brake_max=12000.0,   # N m total brake torque at full pressure (est.; enough for ~4.5 g with aero)
    brake_bias=0.58,       # front share (est.)
    brake_tau=0.04,        # s first-order lag of the brake pressure (est.)
    steer_max=0.30,        # rad road-wheel angle (est.)
    steer_rate=0.70,       # rad/s road-wheel rate of the steering actuator (est.)
    # tyre: Magic Formula, combined slip (same B, C, E longitudinal / lateral), load-sensitive peak
    # per axle (front, rear): B and D (= peak mu at Fz0) after the MIT-licensed TUM tyre-estimation tool's example
    # output (front B 12.26, D 1.58; rear B 14.25, D 1.78; C 1.62), E fixed at 0 (the TUM EAV24 paper: E is not
    # identifiable from race data); load sensitivity est. Front D raised to 1.70 (est.): with 1.58 the car was
    # strongly front-limited (steer-ramp test: front tyres at the 6.5 deg peak while the rears used 2.6 deg).
    B_f=12.3, B_r=14.3, C=1.62, E=0.0, mu_f=1.70, mu_r=1.78,
    Fz0=3000.0, load_sens=0.12,             # mu = mu_axle * (1 - load_sens * (Fz/Fz0 - 1))
    sigma_x=0.25, sigma_y=0.45,             # m relaxation lengths (est.)
    c_rr=0.012,
    length=5.2, width=1.9, height=1.0,      # body box for visuals / collisions (SF23: 5.233 x 1.900 m, est.)
)


def derived(p):
    q = dict(p)
    q['lf'] = p['wheelbase'] * (1 - p['w_front'])
    q['lr'] = p['wheelbase'] * p['w_front']
    return q


def corner_layout(p):
    """Hard points in the body frame (origin at the CoG): front-left, front-right, rear-left, rear-right."""
    lf, lr, tf, tr = p['lf'], p['lr'], p['track_f'] / 2, p['track_r'] / 2
    return np.array([[lf, tf, 0.0], [lf, -tf, 0.0], [-lr, tr, 0.0], [-lr, -tr, 0.0]])


def _cross(a, b):
    """np.cross of 3-vectors (last axis), with the same products and differences in the same order (bit-identical
    results), without np.cross's axis handling (racing-full-5: the six-car race steps six cars)."""
    a1, a2, a0 = a[..., 1], a[..., 2], a[..., 0]
    b1, b2, b0 = b[..., 1], b[..., 2], b[..., 0]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


def mf(x, B, C, D, E):
    bx = B * x
    return D * np.sin(C * np.arctan(bx - E * (bx - np.arctan(bx))))


FORMULA_MATS = {
    'paint': dict(rgba='.5 .5 .5 1', specular='.6', shininess='.7', reflectance='.06'),
    'accent': dict(rgba='.93 .93 .92 1', specular='.6', shininess='.7', reflectance='.06'),
    'glass': dict(rgba='.05 .07 .09 1', specular='.9', shininess='.95', reflectance='.2'),
    'black': dict(rgba='.035 .035 .04 1', specular='.15', shininess='.2'),
    'carbon': dict(rgba='.085 .085 .095 1', specular='.5', shininess='.6'),
    'lens': dict(rgba='.02 .03 .06 1', specular='1', shininess='1'),
    'lidar': dict(rgba='.07 .07 .08 1', specular='.3', shininess='.4'),
    'metal': dict(rgba='.6 .61 .63 1', specular='.8', shininess='.8'),
    'rim': dict(rgba='.5 .5 .5 1', specular='.7', shininess='.7'),
    'tyre_slick': dict(rgba='.055 .055 .06 1', specular='.12', shininess='.3'),
}
ASSETS = Path(__file__).resolve().parent / 'assets' / 'formula'
SEAT_NUMBERS = {'A': '7', 'B': '23', 'C': '44', 'D': '88', 'E': '5', 'F': '61',   # tex/roundel_<seat>.png
                'G': '12'}                                 # racing-full-5.6: race7's seventh car


def _fmt(a, f='{:.4f}'):
    return ' '.join(f.format(x) for x in np.asarray(a).ravel())


LOD_CELL = 0.10          # the far look's vertex grid [m] (racing-full-5.1): beyond LOD_DISTANCE a pixel of the 480 x 270,
LOD_DISTANCE = 25.0      # 60-degree front camera spans 0.107 m or more, so the grid is at most about one pixel there
LOD_MIN_FACES = 60       # (28,122 -> 8,107 triangles a car); parts with fewer triangles, and the textured decals, are
                         # drawn as they are in the far look too
LOD_GROUP = 4            # the far look's geom group (hidden by default; renderers/mujoco far_lod draws it)


def cluster(V, F, N, cell=LOD_CELL):
    """Vertex-clustering simplification of a mesh (deterministic): vertices snapped to a `cell` grid are merged (their
    mean position and normal), faces that collapse are dropped. -> (V, F, N) or None when too little is left."""
    key = np.floor(np.asarray(V) / cell).astype(np.int64)
    _u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    k = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=k).astype(float)[:, None]
    V2 = np.zeros((k, 3)); N2 = np.zeros((k, 3))
    np.add.at(V2, inv, V); np.add.at(N2, inv, N)
    V2 /= cnt
    N2 /= np.maximum(np.linalg.norm(N2, axis=1, keepdims=True), 1e-9)
    F2 = inv[np.asarray(F)]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    F2 = np.unique(F2[ok], axis=0)
    if len(F2) < 4:
        return None
    used = np.unique(F2)
    remap = -np.ones(k, int); remap[used] = np.arange(len(used))
    return V2[used], remap[F2], N2[used]


class _Formula:
    """The full-size formula look (assets/formula/formula_full_lo.npz, built by assets/formula/gen/full.py from the
    1:10 formula body the user chose for racing-v4). Visual only: no mass, no contacts."""

    def __init__(self):
        z = np.load(ASSETS / 'formula_full_lo.npz')
        self.meta = json.loads(str(z['meta']))
        self.body = [(str(m), z[f'body_{i}_V'], z[f'body_{i}_F'], z[f'body_{i}_N'], z[f'body_{i}_UV']) for i, m in enumerate(z['body_mats'])]
        self.wheel = {ax: [(str(m), z[f'wheel_{ax}_{i}_V'], z[f'wheel_{ax}_{i}_F'], z[f'wheel_{ax}_{i}_N'])
                           for i, m in enumerate(z[f'wheel_{ax}_mats'])] for ax in ('f', 'r')}

    def lod_parts(self):
        """The far look (racing-full-5.1, format race): {mesh name: (V, F, N)} of the simplified parts (cluster()),
        the parts too small to simplify (or that keep too little) reuse their own mesh."""
        if getattr(self, '_lod', None) is None:
            lod = {}
            for i, (m, V, F, N, UV) in enumerate(self.body):
                if len(F) >= LOD_MIN_FACES and not len(UV):
                    c = cluster(V, F, N)
                    if c is not None:
                        lod[f'Lb{i}'] = c
            for ax, parts in self.wheel.items():
                for i, (m, V, F, N) in enumerate(parts):
                    if len(F) >= LOD_MIN_FACES:
                        c = cluster(V, F, N)
                        if c is not None:
                            lod[f'Lw{ax}{i}'] = c
            self._lod = lod
        return self._lod

    def lod_name(self, name):
        return f'{name}_far' if name in self.lod_parts() else name

    def assets_xml(self, seats, lod=False):
        out = []
        if lod:
            for name, (V, F, N) in self.lod_parts().items():
                out.append(f'<mesh name="{name}_far" inertia="shell" vertex="{_fmt(V)}" normal="{_fmt(N)}" face="{_fmt(F, "{:d}")}"/>')
        for k, v in FORMULA_MATS.items():
            if k == 'rim': v = dict(v, rgba=self.meta['rim'])
            out.append(f'<material name="L_{k}" ' + ' '.join(f'{a}="{b}"' for a, b in v.items()) + '/>')
        for s in seats:
            for shape in ('roundel', 'plate'):
                out.append(f'<texture name="T_{shape}_{s}" type="2d" file="{shape}_{s}.png"/>'
                           f'<material name="L_decal_{shape}_{s}" texture="T_{shape}_{s}" specular=".5" shininess=".6"/>')
        for i, (m, V, F, N, UV) in enumerate(self.body):
            tc = f' texcoord="{_fmt(np.c_[UV[:, 0], 1 - UV[:, 1]])}"' if len(UV) else ''
            out.append(f'<mesh name="Lb{i}" inertia="shell" vertex="{_fmt(V)}" normal="{_fmt(N)}"{tc} face="{_fmt(F, "{:d}")}"/>')
        for ax, parts in self.wheel.items():
            for i, (m, V, F, N) in enumerate(parts):
                out.append(f'<mesh name="Lw{ax}{i}" inertia="shell" vertex="{_fmt(V)}" normal="{_fmt(N)}" face="{_fmt(F, "{:d}")}"/>')
        return ''.join(out)

    def body_geoms(self, seat, color, far=False):
        """far: the far look's geoms (group LOD_GROUP, hidden by default), the simplified meshes where there are."""
        g = []
        for i, (m, *_r) in enumerate(self.body):
            mat = f'L_{m}_{seat}' if m.startswith('decal_') else f'L_{m}'
            extra = f' rgba="{color}"' if m == 'paint' else ''
            mesh, grp = (self.lod_name(f'Lb{i}'), LOD_GROUP) if far else (f'Lb{i}', 2)
            g.append(f'<geom type="mesh" mesh="{mesh}" material="{mat}"{extra} contype="0" conaffinity="0" mass="0" group="{grp}"/>')
        return g

    def wheel_geoms(self, ax, right, far=False):
        e = ' euler="0 0 3.14159265"' if right else ''
        return [f'<geom type="mesh" mesh="{self.lod_name(f"Lw{ax}{i}") if far else f"Lw{ax}{i}"}" material="L_{m}"{e} '
                f'contype="0" conaffinity="0" mass="0" group="{LOD_GROUP if far else 2}"/>'
                for i, (m, *_r) in enumerate(self.wheel[ax])]


_FORMULA = None


def formula():
    global _FORMULA
    if _FORMULA is None: _FORMULA = _Formula()
    return _FORMULA


WHEELS = ('fl', 'fr', 'rl', 'rr')
# cameras on the car (body frame, origin at the CoG): the agent's onboard camera in the sensor crown on the roll hoop
# (EAV24: cameras around the roll hoop), looking ahead over the halo; the chase camera is a broadcast view
FRONT_CAM = dict(pos=(-0.29, 0.0, 0.72), pitch_deg=4.0, fovy=60)
CHASE_CAM = dict(pos=(-9.0, 0.0, 2.6), pitch_deg=10.0, fovy=50)


def _cam_xml(name, cam):
    p = math.radians(cam['pitch_deg'])
    x, y, z = cam['pos']
    return (f'<camera name="{name}" pos="{x} {y} {z}" xyaxes="0 -1 0 {math.sin(p):.4f} 0 {math.cos(p):.4f}" '
            f'fovy="{cam["fovy"]}"/>')


def car_xml(name='car', pos=(0, 0, 0), yaw=0.0, color='.85 .12 .10 1', p=None, look='formula', seat='A', lod=False):
    """One car: the free body `name` (physics) and four mocap wheel bodies `name_wheel_<w>` (visual only, posed by
    Car.wheel_poses; empty in the physics look, so both looks have the same bodies). look 'physics': no visuals.
    lod (racing-full-5.1, format race): the formula look also carries its far look (group LOD_GROUP)."""
    p = derived(p or PARAMS)
    z = pos[2] + p['h_cg']
    L, W = p['length'], p['width']
    vis, wheels, cams = [], [], ''
    if look == 'formula':
        vis = formula().body_geoms(seat, color) + (formula().body_geoms(seat, color, far=True) if lod else [])
        cams = _cam_xml(f'{name}_front', FRONT_CAM) + _cam_xml(f'{name}_chase', CHASE_CAM)
    for w in WHEELS:                                   # the physics model has the same (empty) mocap bodies
        geoms = ''.join(formula().wheel_geoms(w[0], w[1] == 'r') + (formula().wheel_geoms(w[0], w[1] == 'r', far=True)
                                                                      if lod else [])) if look == 'formula' else ''
        wheels.append(f'<body name="{name}_wheel_{w}" mocap="true" pos="{pos[0]} {pos[1]} {p["r_wheel"]}">{geoms}</body>')
    out = (f'<body name="{name}" pos="{pos[0]} {pos[1]} {z}" euler="0 0 {yaw}"><freejoint name="{name}_root"/>'
           f'<inertial pos="0 0 0" mass="{p["mass"]}" diaginertia="{p["Ix"]} {p["Iy"]} {p["Iz"]}"/>'
           f'<geom name="{name}_box" type="box" pos="0 0 0.1" size="{L / 2} {W / 2 - 0.05} 0.22" group="3" '
           f'contype="2" conaffinity="3" mass="0" friction=".4 .005 .0001" rgba=".5 .5 .5 .2"/>' + ''.join(vis) + cams + '</body>')
    return out + ''.join(wheels)


class Car:
    """Wheel, tyre, drivetrain, brake, steering and aero model of one car in a MuJoCo model."""

    def __init__(self, model, data, name='car', p=None):
        self.m, self.d = model, data
        self.p = p = derived(p or PARAMS)
        self.bid = model.body(name).id
        j = model.joint(f'{name}_root')
        self.qadr, self.vadr = model.jnt_qposadr[j.id], model.jnt_dofadr[j.id]
        self.hp = corner_layout(p)
        self.raygroup = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
        try:
            self.wheel_mocap = [model.body_mocapid[model.body(f'{name}_wheel_{w}').id] for w in WHEELS]
        except KeyError:
            self.wheel_mocap = None
        self.mu_ax = np.array([p['mu_f'], p['mu_f'], p['mu_r'], p['mu_r']])
        self.B_ax = np.array([p['B_f'], p['B_f'], p['B_r'], p['B_r']])
        self._gid = np.zeros(1, dtype=np.int32)
        # static compression per corner -> spring free length so the CoG sits at h_cg at rest
        Fz_static = np.array([p['w_front'] / 2] * 2 + [(1 - p['w_front']) / 2] * 2) * p['mass'] * G
        self.L0 = (p['h_cg'] - p['r_wheel']) + Fz_static / p['k_wheel']
        self.reset()

    def reset(self):
        self.omega = np.zeros(4); self.xd = np.zeros(4); self.yd = np.zeros(4)
        self.delta = 0.0; self.brake = 0.0; self.gear = 1; self.shift_left = 0.0; self.angle = np.zeros(4)
        self.cmd = dict(throttle=0.0, brake=0.0, steer=0.0, gear=1)
        self.Fz = np.zeros(4); self.fx = np.zeros(4); self.fy = np.zeros(4); self.rpm = self.p['rpm_idle']
        self.alpha = np.zeros(4); self.kappa = np.zeros(4); self.dist = np.full(4, np.inf)
        self.drag_scale = 1.0; self.down_scale = 1.0          # the slipstream of a car ahead (set by the world)

    def set_speed(self, v):
        """Initial forward speed (for flying starts): body velocity and rolling wheels."""
        R = self.d.xmat[self.bid].reshape(3, 3)
        self.d.qvel[self.vadr:self.vadr + 3] = R[:, 0] * v
        self.omega[:] = v / self.p['r_wheel']

    def command(self, throttle, brake, steer, gear):
        p = self.p
        self.cmd = dict(throttle=float(np.clip(throttle, 0, 1)), brake=float(np.clip(brake, 0, 1)),
                        steer=float(np.clip(steer, -p['steer_max'], p['steer_max'])), gear=int(np.clip(gear, 1, len(p['gears']))))

    # ---- one physics substep -----------------------------------------------------------------------------
    def apply(self, dt):
        """Compute all wheel and aero forces for the current state into xfrc_applied (call before mj_step), then
        advance the wheel / actuator states by dt."""
        m, d, p = self.m, self.d, self.p
        c = self.cmd
        # actuators
        self.delta += float(np.clip(c['steer'] - self.delta, -p['steer_rate'] * dt, p['steer_rate'] * dt))
        self.brake += (c['brake'] - self.brake) * (1 - math.exp(-dt / p['brake_tau']))
        if c['gear'] != self.gear and self.shift_left <= 0:
            g_new = self.gear + int(np.sign(c['gear'] - self.gear))
            w_r = self.omega[2:].mean()
            if w_r * p['gears'][g_new - 1] * 60 / (2 * math.pi) < p['rpm_max'] * 1.02:   # over-rev protection
                self.gear = g_new; self.shift_left = p['shift_time']
        R = d.xmat[self.bid].reshape(3, 3)
        x = d.xpos[self.bid]
        v = d.qvel[self.vadr:self.vadr + 3].copy()
        w = R @ d.qvel[self.vadr + 3:self.vadr + 6]
        up = R[:, 2]
        hp_w = x + self.hp @ R.T
        # suspension: ray per corner
        dist = np.full(4, np.inf)
        for i in range(4):
            dd = mujoco.mj_ray(m, d, hp_w[i], -up, self.raygroup, 1, -1, self._gid)
            if dd >= 0: dist[i] = dd
        nrm = np.array([0.0, 0.0, 1.0])                       # flat circuits (a banked oval would take the hit geom's normal)
        comp = self.L0 - (dist - p['r_wheel'])
        comp = np.where(np.isfinite(comp), comp, -1.0)
        on = comp > 0
        pc = hp_w - np.minimum(dist, 5.0)[:, None] * up      # contact points
        vp = v + _cross(w, pc - x)
        vn = vp @ nrm
        Fz = np.where(on, p['k_wheel'] * comp - p['c_wheel'] * vn, 0.0)
        Fz = np.maximum(Fz, 0.0); on &= Fz > 0
        # wheel frames on the road
        fwd_b = R[:, 0]
        cs, sn = math.cos(self.delta), math.sin(self.delta)
        fwd_f = cs * R[:, 0] + sn * R[:, 1]
        fw = np.array([fwd_f, fwd_f, fwd_b, fwd_b])
        xt = fw - np.outer(fw @ nrm, nrm); xt /= np.linalg.norm(xt, axis=1)[:, None]
        yt = _cross(nrm, xt)
        vx = np.einsum('ij,ij->i', vp, xt); vy = np.einsum('ij,ij->i', vp, yt)
        r = p['r_wheel']
        vsx = vx - self.omega * r
        for st, vs, sig in ((self.xd, vsx, p['sigma_x']), (self.yd, vy, p['sigma_y'])):
            a = np.abs(vx) / sig; e = np.exp(-a * dt)
            st[:] = np.where(a > 1e-6, st * e + vs * (1 - e) / np.maximum(a, 1e-6), st + vs * dt)
        self.xd[:] = np.clip(self.xd, -p['sigma_x'], p['sigma_x'])
        self.yd[:] = np.clip(self.yd, -1.732 * p['sigma_y'], 1.732 * p['sigma_y'])
        self.xd[~on] *= 0.5; self.yd[~on] *= 0.5
        kap = self.xd / p['sigma_x']; alp = np.arctan(self.yd / p['sigma_y'])
        rho = np.hypot(kap, alp)
        mu = self.mu_ax * np.clip(1 - p['load_sens'] * (Fz / p['Fz0'] - 1), 0.5, 1.2)
        F = mf(rho, self.B_ax, p['C'], mu, p['E']) * Fz
        ux = np.where(rho > 1e-9, kap / np.maximum(rho, 1e-9), 0.0); uy = np.where(rho > 1e-9, alp / np.maximum(rho, 1e-9), 0.0)
        fx = -F * ux; fy = -F * uy
        fade = np.clip(1 - np.abs(vx) / 1.0, 0, 1)            # low-speed damping so a parked car stands still
        cdmp = 2 * 0.6 * np.sqrt(np.maximum(self.B_ax * p['C'] * mu * Fz, 0) / p['sigma_y'] * p['mass'] / 4)
        fx -= fade * cdmp * vsx / max(1.0, 1.0); fy -= fade * cdmp * vy
        lim = mu * Fz; mag = np.hypot(fx, fy); sc = np.where(mag > lim, lim / np.maximum(mag, 1e-12), 1.0)
        fx *= sc; fy *= sc
        fx -= p['c_rr'] * Fz * np.tanh(vx / 0.5)
        fx[~on] = 0.0; fy[~on] = 0.0
        Fw = fx[:, None] * xt + fy[:, None] * yt + Fz[:, None] * nrm
        force = Fw.sum(axis=0)
        torque = _cross(pc - x, Fw).sum(axis=0)
        # aero
        u = v @ R[:, 0]
        down = 0.5 * RHO * p['ClA'] * self.down_scale * u * u
        pf, pr = x + R[:, 0] * p['lf'], x - R[:, 0] * p['lr']
        Df, Dr = -up * down * p['aero_front'], -up * down * (1 - p['aero_front'])
        force += Df + Dr; torque += _cross(pf - x, Df) + _cross(pr - x, Dr)
        force += -0.5 * RHO * p['CdA'] * self.drag_scale * np.linalg.norm(v) * v
        d.xfrc_applied[self.bid, :3] = force; d.xfrc_applied[self.bid, 3:] = torque
        # drivetrain: engine -> gearbox -> open rear differential (equal torque), brakes on all four
        ratio = p['gears'][self.gear - 1]
        w_r = self.omega[2:].mean()
        w_e = max(p['rpm_idle'] * 2 * math.pi / 60, w_r * ratio)
        self.rpm = w_e * 60 / (2 * math.pi)
        T_avail = min(p['T_max'], p['P_max'] / w_e) if self.rpm < p['rpm_max'] else 0.0
        if self.shift_left > 0:
            self.shift_left -= dt; T_e = 0.0
        else:
            T_e = c['throttle'] * T_avail - (1 - c['throttle']) * p['T_engine_brake'] * (w_r > 1.0)
        T_wheel = np.array([0.0, 0.0, 0.5, 0.5]) * T_e * ratio * (p['eta'] if T_e > 0 else 1.0)
        self.omega += dt * (T_wheel - r * fx) / p['I_wheel']
        Tb = self.brake * p['T_brake_max'] * np.array([p['brake_bias'] / 2] * 2 + [(1 - p['brake_bias']) / 2] * 2)
        dw = Tb * dt / p['I_wheel']
        self.omega = np.sign(self.omega) * np.maximum(np.abs(self.omega) - dw, 0.0)
        self.angle = np.mod(self.angle + self.omega * dt, 2 * math.pi)
        self.Fz, self.fx, self.fy, self.kappa, self.alpha = Fz, fx, fy, kap, alp
        self.dist = dist

    def wheel_poses(self):
        """(4x3 positions, 4x4 quaternions) of the visual wheels: hub at the suspension position, steer, spin."""
        d, p = self.d, self.p
        R = d.xmat[self.bid].reshape(3, 3); x = d.xpos[self.bid]
        q_body = np.zeros(4); mujoco.mju_mat2Quat(q_body, R.ravel())
        travel = np.where(np.isfinite(self.dist), np.minimum(self.dist, self.L0 + p['r_wheel'] + 0.05), self.L0 + p['r_wheel'])
        pos, quat = np.zeros((4, 3)), np.zeros((4, 4))
        for i in range(4):
            pos[i] = x + R @ self.hp[i] - R[:, 2] * (travel[i] - p['r_wheel'])
            q = q_body.copy()
            if i < 2:
                mujoco.mju_mulQuat(q, q, np.array([math.cos(self.delta / 2), 0, 0, math.sin(self.delta / 2)]))
            a = self.angle[i]
            mujoco.mju_mulQuat(q, q, np.array([math.cos(a / 2), 0, math.sin(a / 2), 0]))
            quat[i] = q
        return pos, quat

    def update_visuals(self):
        if self.wheel_mocap is None: return
        pos, quat = self.wheel_poses()
        for i, mid in enumerate(self.wheel_mocap):
            self.d.mocap_pos[mid] = pos[i]; self.d.mocap_quat[mid] = quat[i]

    def state(self):
        return np.concatenate([self.omega, self.xd, self.yd, self.angle,
                               [self.delta, self.brake, self.gear, self.shift_left, self.drag_scale, self.down_scale]])
