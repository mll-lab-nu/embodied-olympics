"""stuntcar: the world and the referee (MuJoCo). A rocket (cold-gas) stunt car jumps a row of parked vehicles off a
curved kicker in a closed indoor arena, may roll in the air, and lands on the flat deck (levels 1, 2) or on a downhill
landing hill (level 3). Design and every parameter's source or estimate: internal design notes
(reader doc `stuntcar`), sections 2 and 10 (the realism review: rocket-grade valves, side nozzles).

  Car      one sprung chassis (free body; its centre of mass and inertia follow the air used: two tanks behind the
           seats) on four suspended, driven wheels (sphere contacts, motor torque <= 2500 N m each)
  Gas      the official two COPVs: 200 L (thrust system: the four rear bells) and 400 L (flight system: the four corner
           and two yaw nozzles), 600 L, rated 690 bar (10,000 psi), ~250 kg of air (~430 bar, real-gas Z); two separate
           circuits, each with a regulator at 100 bar and two rocket-grade supply valves (9.1 cm^2 each, choked at tank
           pressure), proportional nozzle valves (20 ms lag + 5 ms dead time), Joule-Thomson cooling across the
           regulator, isentropic nozzles (exit area for 100 -> 1 bar)
  Nozzles  10 (official layout, 10-17): rear main bells 4 (21 kN each, "over 80 kN"), downward at the four wheel corners
           4 (19.5 kN each, est. from the launch telemetry, 10-18), front-corner yaw 2 (4 kN each, est., horizontal, outward exhaust); every nozzle has a
           hidden per-seed thrust bias (6 %) and direction error (<= 2.5 deg) and 5 % thrust noise
  Course   110 m run-up, a 17 deg circular kicker (R 40 m), parked vehicles crosswise (level 1: 3 cars; 2, 3: 5
           vehicles with a 4.0 m semi-trailer), a flat landing deck (1, 2) or a landing hill (3), an 8 m wide landing
           corridor
  Run      starts at rest on the run-up (seeded small lateral offset and heading error); ends when the car has stood
           still for 1.5 s after landing, 1 s after a crash or a tip-over, when it leaves the corridor after landing,
           or at the format's time limit (30 s)
  Brakes   (gen-2) four friction brakes (<= 3,000 N m per wheel, est.) with an anti-lock system, on top of the motors; a command that runs out
           leaves the car in its safe state: every valve closed, the motors off, the brakes full on

gen-2 flat-ground formats (trick, distanceflight; provisional decisions 10-21): every run filled to the rated 690 bar; a jump
counts once the car has been off the floor for 5 control steps; landing roll beyond 30 deg fails (5-30 deg costs
execution), pitch beyond 15 deg fails; an air 180 (yaw) adds 0.6 to the degree of difficulty like one roll; the long
jump measures from the take-off line to the first touchdown (a take-off past the line is a foul). The peak load
deducts (peak - 3.5 g) / 0.5 g from the execution; damage scores 0: the body touching anything, a tip-over, and
(stuntcar-23) a hard landing, a crash that ends the run: a sink at touchdown above SCORE crash_sink_m_s (5.0 m/s) or
a landing load above SCORE crash_land_g (10 g; the 10 ms mean vertical load in the first 0.5 s after touchdown).

10-18 replica stunts (the reference video, no rules yet): features.py (one big vehicle, the curling wave wall, built
through course["features"]), fan.py (the underbody suction fan: Run.fan, applied every control step), replica.py (the
replica skills and a scripted reference per stunt), replica_render.py (a rough MuJoCo preview); fills by pressure up
to the rated 690 bar (Tanks.at_pressure), a pressure-dependent Joule-Thomson drop (jt_drop), the wall setup of the car
(CAR_SETUPS). Notes: internal design notes; page :8042/stuntcar/replica/ (internal).
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import mujoco
import numpy as np

VERSION = "stuntcar/1.4"
HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.01                    # control step (s)
SUB = 10                     # physics substeps per control step (1 kHz)
G = 9.81

# ------------------------------------------------------------------------------------------------ car (est.)
# 11-01 (the parameters follow Tesla's published data, the unpublished ones are estimates; internal design notes;
# L. Moravy = Tesla VP Vehicle Engineering, interviews of 2026-10-16 with
# Hagerty and Top Gear):
#   wheelbase 2.825 m ("2825", Top Gear; was 2.75 est.), the corner nozzles at the axles; width 2 m as published;
#   rear-wheel drive: "two motors at the rear", each with its own inverter and a planetary reduction, "8.4 reduction,
#   no differential", "over 1,400 newton meters of torque", "over 1,000 kilowatts" (Top Gear, Hagerty): one motor per
#   rear wheel, 1,400 N m x 8.4 / 2 = 5,880 N m at each rear wheel (the system torque split over the two motors; our
#   reading of an unspecified figure), constant torque up to 500 kW per motor, constant power above it; the front
#   wheels are not driven (their torque in a command is ignored); friction brakes on all four (est.)
#   the 400 L COPV takes the passenger seat ("the second seat is a 400 L cold gas tank", Hagerty): right of the
#   centreline (a left-hand-drive car: our assumption), lying fore-aft; the empty COPVs are part of the dry mass
#   (est. 0.62 kg per litre, as a 700 bar Type IV vessel: 125 + 250 kg), so the centre of mass sits right of the
#   centreline (~7 cm at a 250 kg fill) and moves as the gas is used
#   kept (11-01): the 2.1 t dry mass (not published for the 10-nozzle car), the track, length, wheels, suspension
CAR = dict(
    m_dry=2100.0, m_unsprung=50.0, I_dry=(700.0, 3100.0, 3500.0), L=4.40, W=1.98, H=1.10, wheelbase=2.825,
    track=1.70, h_cg=0.48, r_wheel=0.352, w_wheel=0.27, k_susp=80e3, c_susp=5.0e3, travel_bump=0.15,
    travel_droop=0.10, mu_tyre=1.0, T_wheel_max=5880.0, CdA=0.60, T_brake_max=3000.0,
    driven=(0.0, 0.0, 1.0, 1.0), motor_power_W=500e3, motor_ratio=8.4, motor_torque_Nm=1400.0, copv_kg_per_L=0.62,
    wheel_omega_max=320.0)
# wheel_omega_max (stuntcar-12, EXPLOIT-STUNT #6: the rear wheels spun up to ~810 rad/s in the air): the motors' top
#   speed at the wheel, 320 rad/s (est.: Tesla's announced top speed of over 250 mph, 112 m/s on the 0.352 m wheel;
#   ~25,700 rpm at the motor through the 8.4 ratio); no motor torque spins a wheel faster
TANKS = {"thrust": (-1.45, 0.0, 0.0), "flight": (-0.15, -0.40, 0.10)}   # COPV centres (body frame, est.): 200 L ahead of
                                                                    # the rear axle (in the trunk, on the motors), 400 L
                                                                    # in the passenger seat (11-01; was behind the seats)
TANK_AXIS = {"thrust": "y", "flight": "x"}                          # the cylinder's axis: across the trunk / fore-aft

# ------------------------------------------------------------------------------------------------ gas
# 10-17 (user: the official hardware): two COPVs, 200 L for the thrust system (the four rear bells) and 400 L for the
# flight system (the four corner nozzles and the two front yaw nozzles), 600 L in all, rated 10,000 psi (690 bar),
# "about 250 kilos of air" on stage (engineer interview: nitrogen; we use air: gamma 1.40 for both). Two separate
# circuits (the engineer describes the flight system as an add-on with its own COPV and six thrusters): each tank feeds
# its own regulator (100 bar, est.) through two rocket-grade supply valves (9.1 cm^2 each, est.).
R_AIR, GAMMA, P_AMB, T0 = 296.8, 1.4, 1.013e5, 293.0   # 11-01: the gas is nitrogen (Moravy: "10,000 PSI of nitrogen";
# was air, 287.05); R_AIR keeps its name: the gas constant of the medium. The compressibility and Joule-Thomson fits
# below were made to NIST nitrogen already
P_REG, P_CUT, ETA_N = 100e5, 3e5, 0.95
P_RATED = 690e5                        # 10,000 psi (official)
TANK_V = {"thrust": 0.200, "flight": 0.400}   # m^3 (official)
V_TANK = sum(TANK_V.values())
N_POLY, MU_JT = 1.2, 0.12e-5     # MU_JT: the old constant (0.12 K/bar), kept for reference; see jt_drop
# 10-18: the Joule-Thomson drop across the regulator now follows the pressure (a constant 0.12 K/bar over-cooled a 690 bar
# fill by ~60 K). mu_JT(p) for nitrogen-like air at ~295 K (fit, est., to NIST nitrogen isenthalps: ~0.21 K/bar at 1 bar,
# 0.13 at 100, 0.07 at 200, 0.03 at 300, ~0 at 400-450 bar (the inversion), slightly negative above):
#   mu(p) = 0.21 - 9.0e-4 p + 9.5e-7 p^2 (p <= 450 bar), -1.5e-4 (p - 450) above; drop = integral from p_out to p_in
# (690 -> 100 bar: 11 K; 430 -> 100: 16 K; 200 -> 100: 10 K)
JT_A, JT_B, JT_C, JT_PI, JT_D = 0.21, 9.0e-4, 9.5e-7, 450.0, 1.5e-4


def _jt_F(pb):
    q = min(pb, JT_PI)
    F = JT_A * q - JT_B / 2 * q * q + JT_C / 3 * q ** 3
    if pb > JT_PI:
        F -= JT_D / 2 * (pb - JT_PI) ** 2
    return F


def jt_drop(p_in, p_out):
    """Temperature drop (K) of the gas throttled from p_in to p_out (Pa) across the regulator."""
    if p_in <= p_out:
        return 0.0
    return _jt_F(p_in / 1e5) - _jt_F(p_out / 1e5)
# real-gas compressibility of air (nitrogen-like) at ~293 K: Z = 1 + a p + b p^2 (p in bar), fitted to Z(430 bar) = 1.21
# and Z(690 bar) = 1.48 (NIST nitrogen at 300 K: 1.20 / 1.47); 250 kg in 600 L sits at ~430 bar, a full 690 bar
# fill would hold ~330 kg
Z_A, Z_B = 1.46e-4, 7.97e-7
# 10-17: hidden errors (est., real hardware spreads): per nozzle thrust bias 6 % (1 sigma), direction error <= 2.5 deg,
# thrust noise 5 % per 10 ms, and each circuit's regulator set point 88-108 bar
CROSSFEED = {"thrust": ("flight",), "flight": ("thrust",)}
# 11-01 (both tanks may feed the rear main nozzles; to be confirmed: both ways): each circuit's
# regulator draws from its own tank and, through a cross-feed (est. two valves of the supply valves' size, always open),
# from the other tank, so every nozzle can use all the gas on board. With the rear-bells-only cross-feed and a 250 kg
# fill the 400 L tank (~167 kg) cannot fly a roll (in-process x1, L1-L3 x 5 seeds: 0/75 rolls landed, both ways 75/75);
# option A was chosen, and the 690 bar fill (11-01, final)
GAS = dict(supply_area=2 * 9.1e-4, xfeed_area=2 * 9.1e-4, valve_tau=0.020, valve_dead=0.005, bias_sd=0.06, noise_sd=0.05,
           misalign_deg=2.5, reg_scale=(0.88, 1.08))
# wind gusts (10-17): an Ornstein-Uhlenbeck gust on the mean wind of a run, per axis, time constant 1.5 s; its 1-sigma
# by level (course.LEVEL gust) (est.: a hall with its doors and air handling, 1-3 m/s gusts)
GUST_TAU = 1.5
GAM_FN = math.sqrt(GAMMA) * (2 / (GAMMA + 1)) ** ((GAMMA + 1) / (2 * (GAMMA - 1)))


def z_air(p_pa):
    pb = p_pa / 1e5
    return 1.0 + Z_A * pb + Z_B * pb * pb


def _cf_ideal(pc, pe):
    k = (GAMMA - 1) / GAMMA
    return GAM_FN * math.sqrt(2 * GAMMA / (GAMMA - 1) * (1 - (pe / pc) ** k))


def _area_ratio(pc, pe):
    pr = pe / pc
    return GAM_FN / (pr ** (1 / GAMMA) * math.sqrt(2 * GAMMA / (GAMMA - 1) * (1 - pr ** ((GAMMA - 1) / GAMMA))))


EPS = _area_ratio(P_REG, P_AMB)


def _exit_pressure(pc):
    lo, hi = 1e-6, 0.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _area_ratio(1.0, mid) > EPS:
            lo = mid
        else:
            hi = mid
    return pc * 0.5 * (lo + hi)


def thrust_coeff(pc):
    pe = _exit_pressure(pc)
    return ETA_N * max(_cf_ideal(pc, pe) + (pe - P_AMB) / pc * EPS, 0.0)


CF_REG = thrust_coeff(P_REG)


def _d_for(F):
    return 2 * math.sqrt(F / (CF_REG * P_REG) / math.pi)


# name, position (body frame: origin = CG with full tanks, x forward, y left, z up), thrust direction (body), nominal
# thrust at 100 bar (N), circuit. 10-17 (official layout, internal design notes): four rear
# main bells in the diffuser (two left, two right; "over 80 kN" together: 4 x 21 kN), four downward nozzles at the
# wheel corners, two front-corner yaw nozzles exhausting sideways outward (est. 4 kN each).
# Corner thrust (10-18, est.): 19.5 kN each (78 kN, T/W 3.4 at 2.35 t). Source: the launch-stream telemetry (internal design notes
# internal design notes): 3.2 g specific force in the air with all four corners lit during the wall-drop braking
# (S2, 0:54.5) and 3.6 g at the truck hop launch -> >= 74 kN at 2,350 kg; was 16 kN (64 kN, 2.8 g) on 10-17.
LIFT_F = 19.5e3
NOZZLES = [
    ("main_l2", (-2.20, 0.42, -0.05), (1, 0, 0), 21e3, "thrust"),
    ("main_l1", (-2.20, 0.14, -0.05), (1, 0, 0), 21e3, "thrust"),
    ("main_r1", (-2.20, -0.14, -0.05), (1, 0, 0), 21e3, "thrust"),
    ("main_r2", (-2.20, -0.42, -0.05), (1, 0, 0), 21e3, "thrust"),
    ("lift_fl", (1.4125, 0.70, -0.25), (0, 0, 1), LIFT_F, "flight"),
    ("lift_fr", (1.4125, -0.70, -0.25), (0, 0, 1), LIFT_F, "flight"),
    ("lift_rl", (-1.4125, 0.70, -0.25), (0, 0, 1), LIFT_F, "flight"),
    ("lift_rr", (-1.4125, -0.70, -0.25), (0, 0, 1), LIFT_F, "flight"),
    ("yaw_l", (2.00, 0.85, -0.15), (0, -1, 0), 4e3, "flight"),
    ("yaw_r", (2.00, -0.85, -0.15), (0, 1, 0), 4e3, "flight"),
]
NN = len(NOZZLES)
GROUPS = {g: [i for i, n in enumerate(NOZZLES) if n[0].startswith(g)] for g in ("main", "lift", "yaw")}
CIRCUITS = {c: [i for i, n in enumerate(NOZZLES) if n[4] == c] for c in ("thrust", "flight")}
NOZ_POS = np.array([n[1] for n in NOZZLES], float)
NOZ_DIR = np.array([n[2] for n in NOZZLES], float)
NOZ_F = np.array([n[3] for n in NOZZLES], float)
NOZ_AT = NOZ_F / (CF_REG * P_REG)                        # throat areas


class Tank:
    """One COPV: polytropic expansion (n = 1.2) from its fill, real-gas pressure (z_air)."""

    def __init__(self, m_air, T_fill, volume):
        self.m0, self.m, self.T_fill, self.V = float(m_air), float(m_air), float(T_fill), float(volume)

    @property
    def T(self):
        return self.T_fill * (self.m / self.m0) ** (N_POLY - 1) if self.m0 > 0 else self.T_fill

    @property
    def p(self):
        rho, T = self.m / self.V, self.T
        p = rho * R_AIR * T
        for _ in range(30):
            p = z_air(p) * rho * R_AIR * T
        return p


def dry_cg(m_spr_dry):
    """The sprung dry mass's centre (body frame): x and z put the CG with a 250 kg fill at the body origin (as before
    11-01); y = the empty COPVs' mass (CAR copv_kg_per_L) at their centres off the centreline."""
    full = sum(250.0 * TANK_V[c] / V_TANK * np.array(TANKS[c]) for c in TANK_V)
    c = -full / m_spr_dry
    c[1] = sum(CAR["copv_kg_per_L"] * 1e3 * TANK_V[k] * TANKS[k][1] for k in TANK_V) / m_spr_dry
    return c


def cg_full_body():
    """The car's centre of mass with a 250 kg fill (body frame; /spec car cg_full_body): x, z 0, y off the centreline."""
    md = CAR["m_dry"] - 4 * CAR["m_unsprung"]
    c = dry_cg(md) * md + sum(250.0 * TANK_V[k] / V_TANK * np.array(TANKS[k]) for k in TANK_V)
    return [round(float(v), 4) for v in c / (md + 250.0)]


def drive_torque(wheels, omega):
    """The motors' torque at the wheels (fl, fr, rl, rr; N m) for a command: the front wheels are not driven; each rear
    wheel up to T_wheel_max, and above the base speed no more than motor_power_W / |wheel speed| (constant power); none
    that would spin a wheel past wheel_omega_max (the motor's top speed; stuntcar-12)."""
    out = []
    for k, (t, w) in enumerate(zip(wheels, omega)):
        if not CAR["driven"][k]:
            out.append(0.0)
            continue
        lim = min(CAR["T_wheel_max"], CAR["motor_power_W"] / max(abs(float(w)), 1e-6))
        t = float(np.clip(t, -lim, lim))
        if abs(float(w)) >= CAR["wheel_omega_max"] and t * float(w) > 0.0:
            t = 0.0                 # stuntcar-12: at the motor's top speed no torque spins the wheel faster
        out.append(t)
    return out


def fill_mass(p_bar, T, volume):
    """The air (kg) a tank of `volume` m^3 holds at p_bar and T (real gas: z_air). 10-18: 690 bar at 293 K -> 111 kg
    in the 200 L tank and 222 kg in the 400 L tank (333 kg); 250 kg in both sits at ~422 bar."""
    p = float(p_bar) * 1e5
    return p * volume / (z_air(p) * R_AIR * T)


class Tanks:
    """The car's two COPVs. Fill by mass (split by volume: the same fill pressure in both), per tank ({circuit: kg}),
    or by pressure (`Tanks.at_pressure`, up to the rated 690 bar). A fill above the rating is refused."""

    def __init__(self, m_air, T_fill, by=None):
        if by is None:
            by = {c: m_air * v / V_TANK for c, v in TANK_V.items()}
        self.by = {c: Tank(float(by[c]), T_fill, v) for c, v in TANK_V.items()}
        self.m0 = float(sum(by[c] for c in TANK_V))
        for c, t in self.by.items():
            if t.p > P_RATED * 1.005:
                raise ValueError(f"{c} tank fill {t.m:.1f} kg is {t.p / 1e5:.0f} bar > rated {P_RATED / 1e5:.0f} bar")

    @classmethod
    def at_pressure(cls, p_bar, T_fill, circuits=None):
        """Both tanks (or only `circuits`; the others empty) filled to p_bar at T_fill."""
        cs = tuple(TANK_V) if circuits is None else tuple(circuits)
        return cls(0.0, T_fill, by={c: (fill_mass(p_bar, T_fill, v) if c in cs else 0.0) for c, v in TANK_V.items()})

    @classmethod
    def from_cond(cls, cond):
        """A run's fill: cond["fill_bar"] (both tanks at that pressure) or cond["m_air"] (kg, split by volume)."""
        if cond.get("fill_bar") is not None:
            return cls.at_pressure(cond["fill_bar"], cond["T_fill"])
        return cls(cond["m_air"], cond["T_fill"])

    @property
    def m(self):
        return sum(t.m for t in self.by.values())


class Thrusters:
    """Ten nozzles on two circuits; each circuit: its tank, two supply valves, a regulator (sport.toml [spec] gas)."""

    def __init__(self, tanks, rng_err):
        self.tanks = tanks
        self.u = np.zeros(NN)
        self.queue = []
        self.bias = 1.0 + rng_err.normal(0, GAS["bias_sd"], NN)
        self.reg_scale = {c: float(rng_err.uniform(*GAS["reg_scale"])) for c in CIRCUITS}   # hidden, per circuit
        self.p_reg = {c: P_REG * s for c, s in self.reg_scale.items()}
        self.rot = []
        for _ in range(NN):
            ax = rng_err.normal(size=3)
            ax /= np.linalg.norm(ax)
            ang = math.radians(GAS["misalign_deg"]) * math.sqrt(rng_err.uniform())
            self.rot.append(_rotmat(ax, ang))
        self.dir_true = np.array([self.rot[k] @ NOZ_DIR[k] for k in range(NN)])
        self.noise = np.ones(NN)
        self.pm = {c: P_REG for c in CIRCUITS}
        self.T_noz, self.F = T0, np.zeros(NN)
        self.dm_by = {c: 0.0 for c in CIRCUITS}
        self._cf = {}

    def new_noise(self, rng):
        self.noise = 1.0 + rng.normal(0, GAS["noise_sd"], NN)

    def step(self, u_cmd, dt):
        u_cmd = np.clip(np.asarray(u_cmd, float), 0.0, 1.0)
        self.queue.append(u_cmd)
        nd = int(round(GAS["valve_dead"] / dt))
        u_eff = self.queue.pop(0) if len(self.queue) > nd else np.zeros(NN)
        self.u += (u_eff - self.u) * min(1.0, dt / GAS["valve_tau"])
        F = np.zeros(NN)
        dm_all = 0.0
        for c, ids in CIRCUITS.items():
            tank = self.tanks.by[c]
            self.dm_by[c] = 0.0
            # the sources of this circuit's regulator: its own tank through its supply valves and the CROSSFEED tanks
            # through the cross-feed valves (11-01); each source choked at its own pressure
            srcs = [(tank, GAS["supply_area"])] + [(self.tanks.by[o], GAS["xfeed_area"]) for o in CROSSFEED.get(c, ())]
            srcs = [(tk, a) for tk, a in srcs if tk.p >= P_CUT]
            if not srcs:
                continue
            caps = [tk.p * a * GAM_FN / math.sqrt(R_AIR * tk.T) for tk, a in srcs]
            supply = sum(caps)
            pt = max(tk.p for tk, _ in srcs)
            Tt = sum(cp * tk.T for cp, (tk, _) in zip(caps, srcs)) / supply
            pc = min(pt, self.p_reg[c])
            T = max(Tt - jt_drop(pt, pc), 120.0)
            cstar = math.sqrt(R_AIR * T) / GAM_FN
            u = self.u[ids]
            demand = float((u * NOZ_AT[ids]).sum()) * pc / cstar
            if demand > supply > 0:
                pc *= supply / demand
            if pc < 2.0 * P_AMB:
                continue
            self.pm[c] = pc
            if c == "flight":
                self.T_noz = T
            key = round(pc / 1e4)
            cf = self._cf.get(key)
            if cf is None:
                cf = self._cf[key] = thrust_coeff(pc)
            mdot = u * NOZ_AT[ids] * pc / cstar
            F[ids] = np.maximum(cf * u * NOZ_AT[ids] * pc * self.bias[ids] * self.noise[ids], 0.0)
            dm = 0.0
            want = float(mdot.sum()) * dt
            for cp, (tk, _) in zip(caps, srcs):              # each source gives its share of the flow (by capacity)
                d_ = min(want * cp / supply, tk.m - 1e-6)
                tk.m -= d_
                dm += d_
            self.dm_by[c] = dm
            dm_all += dm
        self.F = F
        return F, dm_all


def _rotmat(ax, ang):
    x, y, z = ax
    c, s, C = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


# ------------------------------------------------------------------------------------------------ course
import course as C   # noqa: E402  (the seeded course generator)

def _box(name, pos, size, rgba, euler=None, contact=True, extra=""):
    e = f' euler="{euler[0]:.6f} {euler[1]:.6f} {euler[2]:.6f}"' if euler is not None else ""
    c = "" if contact else ' contype="0" conaffinity="0"'
    nm = f'name="{name}" ' if name else ""
    return (f'<geom {nm}type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" size="{size[0]:.4f} {size[1]:.4f} '
            f'{size[2]:.4f}" rgba="{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}"{e}{c} {extra}/>')


def _vehicle(v):
    name, x0, x1, h, ln, rgba, kind = v["name"], v["x_min"], v["x_max"], v["height"], v["length_y"], v["rgba"], v["kind"]
    cx, w = 0.5 * (x0 + x1), (x1 - x0)
    g, col = [], 'class="obst"'
    if kind == "semi":
        tl = ln - 6.0
        g.append(_box(f"{name}_trailer", (cx, 3.0 - tl / 2 + 1.0, 0.5 * (1.2 + h)), (w / 2, tl / 2, 0.5 * (h - 1.2)), rgba, extra=col))
        g.append(_box(f"{name}_chassis", (cx, 0.0, 0.85), (w / 2 * 0.8, ln / 2 - 0.3, 0.25), (0.15, 0.15, 0.16, 1), extra=col))
        g.append(_box(f"{name}_cab", (cx, 3.8, 2.0), (w / 2, 1.2, 1.05), (0.70, 0.08, 0.08, 1), extra=col))
        g.append(_box(f"{name}_hood", (cx, 5.8, 1.45), (w / 2 * 0.9, 0.9, 0.5), (0.70, 0.08, 0.08, 1), extra=col))
        for i, yy in enumerate((-ln / 2 + 1.0, -ln / 2 + 2.3, 1.2, 4.1, 6.6)):
            for s in (-1, 1):
                g.append(f'<geom name="{name}_w{i}{s}" type="cylinder" pos="{cx + s * (w / 2 - 0.25):.3f} {yy:.3f} 0.52" '
                         f'size="0.52 0.14" zaxis="1 0 0" rgba="0.06 0.06 0.06 1" {col}/>')
    elif kind == "truck":                       # a semi tractor parked crosswise: one tall cab-and-hood block
        g.append(_box(f"{name}_cab", (cx, 0.0, 0.5 * (0.9 + h)), (w / 2, ln / 2, 0.5 * (h - 0.9)), rgba, extra=col))
        g.append(_box(f"{name}_chassis", (cx, 0.0, 0.6), (w / 2 * 0.8, ln / 2 - 0.2, 0.3), (0.15, 0.15, 0.16, 1), extra=col))
        for i, yy in enumerate((-ln / 2 + 1.0, ln / 2 - 1.0)):
            for s_ in (-1, 1):
                g.append(f'<geom name="{name}_w{i}{s_}" type="cylinder" pos="{cx + s_ * (w / 2 - 0.25):.3f} {yy:.3f} 0.52" '
                         f'size="0.52 0.14" zaxis="1 0 0" rgba="0.06 0.06 0.06 1" {col}/>')
    else:
        hb = 0.45 * h
        g.append(_box(f"{name}_body", (cx, 0.0, 0.25 + hb / 2 + 0.05), (w / 2, ln / 2, hb / 2), rgba, extra=col))
        g.append(_box(f"{name}_cabin", (cx, -0.1 * ln, 0.30 + hb + (h - 0.30 - hb) / 2), (w / 2 * 0.86, ln * 0.27, (h - 0.30 - hb) / 2),
                      (rgba[0] * 0.6, rgba[1] * 0.6, rgba[2] * 0.6, 1), extra=col))
        for i, yy in enumerate((-ln * 0.33, ln * 0.33)):
            for s in (-1, 1):
                g.append(f'<geom name="{name}_w{i}{s}" type="cylinder" pos="{cx + s * (w / 2 - 0.12):.3f} {yy:.3f} 0.33" '
                         f'size="0.33 0.11" zaxis="1 0 0" rgba="0.05 0.05 0.05 1" {col}/>')
    return "\n".join(g)


def _slabs(prefix, pts, width, rgba, keep_first=False, th=2.0, trim=True):
    """Contact slabs along a profile: concave joints overlap 0.3 m (the extension stays under the neighbour), convex
    joints abut (a sphere wheel rolls over the small kink)."""
    out = []
    for i in range(len(pts) - 1):
        (x0, z0), (x1, z1) = pts[i], pts[i + 1]
        ang = math.atan2(z1 - z0, x1 - x0)
        a_prev = math.atan2(z0 - pts[i - 1][1], x0 - pts[i - 1][0]) if i > 0 else ang
        a_next = math.atan2(pts[i + 2][1] - z1, pts[i + 2][0] - x1) if i + 2 < len(pts) else ang
        back = 0.3 if (i > 0 and ang > a_prev + 1e-6) else 0.0
        fwd = 0.3 if (i + 2 < len(pts) and a_next > ang + 1e-6) else 0.0
        ln = math.hypot(x1 - x0, z1 - z0) + back + fwd
        sh = (fwd - back) / 2
        cx, cz = 0.5 * (x0 + x1) + math.cos(ang) * sh, 0.5 * (z0 + z1) + math.sin(ang) * sh
        cx += math.sin(ang) * th / 2
        cz -= math.cos(ang) * th / 2
        out.append(_box(f"{prefix}_{i}", (cx, 0, cz), (ln / 2, width / 2, th / 2), rgba, euler=(0, -ang, 0), extra='class="deck"'))
        for sd in ((-1, 1) if trim else ()):
            out.append(_box(f"{prefix}_trim{i}_{sd}", (0.5 * (x0 + x1), sd * (width / 2 + 0.05), 0.5 * (z0 + z1) - 0.05),
                            (math.hypot(x1 - x0, z1 - z0) / 2 + 0.01, 0.05, 0.08), (0.95, 0.55, 0.05, 1), euler=(0, -ang, 0),
                            contact=False))
    return out


def _car_visual(paint="0.86 0.30 0.07 1", canopy=True):
    """canopy=False (stuntcar-16, the onboard scene): without the glass canopy, which the driver's camera sits in and
    looks through."""
    L, W = CAR["L"], CAR["W"]
    glass, dark = "0.06 0.08 0.12 1", "0.05 0.05 0.06 1"
    g = [f'<geom type="box" pos="0 0 -0.10" size="{L/2 - 0.08:.3f} {W/2 - 0.03:.3f} 0.17" rgba="{paint}" class="vis"/>',
         f'<geom type="ellipsoid" pos="1.15 0 0.02" size="1.05 0.96 0.19" rgba="{paint}" class="vis"/>',
         f'<geom type="ellipsoid" pos="-1.20 0 0.05" size="1.00 0.97 0.23" rgba="{paint}" class="vis"/>',
         f'<geom type="box" pos="-2.12 0 0.04" size="0.05 0.86 0.05" rgba="1.0 0.15 0.10 1" class="vis"/>',
         f'<geom type="box" pos="2.10 0 -0.04" size="0.05 0.80 0.03" rgba="0.95 0.95 0.9 1" class="vis"/>',
         f'<geom type="box" pos="0 {W/2 - 0.02:.3f} -0.22" size="1.00 0.03 0.06" rgba="{dark}" class="vis"/>',
         f'<geom type="box" pos="0 {-W/2 + 0.02:.3f} -0.22" size="1.00 0.03 0.06" rgba="{dark}" class="vis"/>']
    for name, p, d, *_ in NOZZLES:
        ex = -np.array(d, float)
        g.append(f'<geom type="cylinder" pos="{p[0]} {p[1]} {p[2]}" size="0.06 0.04" zaxis="{ex[0]} {ex[1]} {ex[2]}" '
                 f'rgba="0.35 0.35 0.38 1" class="vis"/>')
    if canopy:
        g.append(f'<geom type="ellipsoid" pos="-0.20 0 0.16" size="1.25 0.80 0.36" rgba="{glass}" class="vis"/>')
    return g


def _wheel_visual(r, w):
    return [f'<geom type="cylinder" size="{r} {w/2}" zaxis="0 1 0" rgba="0.04 0.04 0.04 1" class="vis"/>',
            f'<geom type="cylinder" size="{r*0.62:.3f} {w/2 + 0.004:.3f}" zaxis="0 1 0" rgba="0.62 0.63 0.66 1" class="vis"/>',
            f'<geom type="box" size="{r*0.58:.3f} {w/2 + 0.006:.3f} 0.03" rgba="0.25 0.25 0.27 1" class="vis"/>']


def _arena(c):
    a = c["arena"]
    X0, X1, Y, Hr = a["x0"], a["x1"], a["half_w"], a["height"]
    out = [_box("wall_n", ((X0 + X1) / 2, Y, Hr / 2), ((X1 - X0) / 2, 0.5, Hr / 2), (0.10, 0.11, 0.13, 1), contact=False),
           _box("wall_s", ((X0 + X1) / 2, -Y, Hr / 2), ((X1 - X0) / 2, 0.5, Hr / 2), (0.10, 0.11, 0.13, 1), contact=False),
           _box("wall_w", (X0, 0, Hr / 2), (0.5, Y, Hr / 2), (0.10, 0.11, 0.13, 1), contact=False),
           _box("wall_e", (X1, 0, Hr / 2), (0.5, Y, Hr / 2), (0.10, 0.11, 0.13, 1), contact=False),
           _box("roof", ((X0 + X1) / 2, 0, Hr), ((X1 - X0) / 2, Y, 0.5), (0.07, 0.07, 0.08, 1), contact=False)]
    for s in (-1, 1):
        for k in range(6):
            out.append(_box(f"stand_{s}_{k}", ((X0 + X1) / 2, s * (Y - 3.0 - k * 2.2), 0.6 + (5 - k) * 0.9),
                            ((X1 - X0) / 2 - 2, 1.1, 0.6 + (5 - k) * 0.9), (0.16 + 0.02 * (k % 2), 0.17, 0.21, 1), contact=False))
        out.append(_box(f"board_{s}", ((X0 + X1) / 2, s * 28.0, 0.6), ((X1 - X0) / 2 - 10, 0.1, 0.6), (0.05, 0.25, 0.55, 1), contact=False))
    for k, xx in enumerate(np.arange(X0 + 15, X1, 25.0)):
        out.append(_box(f"truss_{k}", (xx, 0, Hr - 2.0), (0.6, Y - 1, 0.6), (0.25, 0.25, 0.27, 1), contact=False))
        for yy in (-24, -8, 8, 24):
            out.append(_box(f"lamp_{k}_{yy}", (xx, yy, Hr - 2.7), (1.2, 1.2, 0.08), (1, 1, 0.95, 1), contact=False,
                            extra='material="lamp"'))
    return out


# stuntcar-16 (STUNTCAM 11-03): the seat's onboard (driver's) image draws the floor without its mirror reflection
# (MuJoCo draws a reflective plane's scene twice: about 11 of the 27 ms of a 320 x 240 image on 12 llvmpipe CPUs) and
# with a coarser concrete repeat, so its speckle stays visible as a ground reference; the car has no glass canopy (the
# camera sits in it) and the near plane is 5 cm (the bonnet in view). Look only: contact, geometry and the spectators'
# scene (videos) unchanged; the MSAA and floor grid cuts are sport.toml [observation.camera_lod].
FLOOR = dict(texrepeat="80 30", reflectance=0.08)
FLOOR_ONBOARD = dict(texrepeat="16 6", reflectance=0.0)
ONBOARD_NEAR_M = 0.05


def scene_xml(c, physics=True, onboard=False):
    """The course (kickers, parked rows, landing decks / hills / pad, arena) and the car. physics=True: the simulated
    car (free chassis, suspended wheels); False: the render scene (car and wheels as mocap bodies). onboard=True (with
    physics=False): the players' scene of the driver's camera (stuntcar-16): FLOOR_ONBOARD, no canopy, near plane
    ONBOARD_NEAR_M."""
    world = []
    hw = c["corridor_half_w"]
    for i, j in enumerate(c["jumps"]):
        k = j["kicker"]
        if k.get("flat"):                       # gen-2 flat formats: no kicker; the distance flight's take-off line is painted
            if k.get("takeoff_line") is not None:
                world.append(_box(f"takeoff{i}", (k["takeoff_line"] - 0.1, 0, 0.004), (0.1, hw, 0.004), (0.95, 0.20, 0.15, 1),
                                  contact=False))
        else:
            world += _slabs(f"kick{i}", k["pts"], k["w"], (0.42, 0.43, 0.46, 1))
            xl, zl = k["lip"]
            world.append(_box(f"kick{i}_back", (xl - 0.15, 0, zl / 2 - 0.05), (0.15, k["w"] / 2, zl / 2), (0.22, 0.22, 0.24, 1),
                              extra='class="deck"'))
        world += [_vehicle(v) for v in j["row"]]
        if j["hill"]:
            world += _slabs(f"hill{i}", j["hill"], 2 * hw, (0.42, 0.43, 0.46, 1))
            xk, H = j["hill"][0]
            world.append(_box(f"hill{i}_back", (xk - 0.6, 0, H / 2 - 0.02), (0.6, hw, H / 2), (0.30, 0.30, 0.33, 1), extra='class="deck"'))
        else:
            z = j["zone"]
            world.append(_box(f"zone{i}", ((z["x0"] + z["x1"]) / 2, 0, 0.002), ((z["x1"] - z["x0"]) / 2, hw, 0.002), (0.20, 0.36, 0.30, 1),
                              contact=False))
            world.append(_box(f"zone{i}_line", (z["x0"], 0, 0.004), (0.15, hw, 0.004), (0.95, 0.95, 0.95, 1), contact=False))
            if c.get("takeoff_line") is not None:   # the distance flight's stop line
                world.append(_box(f"zone{i}_stop", (z["x1"], 0, 0.004), (0.15, hw, 0.004), (0.95, 0.20, 0.15, 1), contact=False))
    if c["pad"]:
        p = c["pad"]
        world.append(_box("pad", (p["xc"], p["yc"], 0.005), (p["lx"] / 2, p["ly"] / 2, 0.005), (0.85, 0.45, 0.05, 1), contact=False))
        world.append(_box("pad_x", (p["xc"], p["yc"], 0.007), (0.6, 0.08, 0.007), (0.95, 0.95, 0.95, 1), contact=False))
        world.append(_box("pad_y", (p["xc"], p["yc"], 0.007), (0.08, 0.6, 0.007), (0.95, 0.95, 0.95, 1), contact=False))
    for s in (-1, 1):
        world.append(_box(f"lane_{s}", (-c["runup"] / 2, s * 2.6, 0.003), (c["runup"] / 2, 0.08, 0.003), (0.95, 0.75, 0.1, 1), contact=False))
        world.append(_box(f"corridor_{s}", ((c["x_end"]) / 2, s * hw, 0.003), (c["x_end"] / 2, 0.06, 0.003), (0.95, 0.95, 0.95, 1),
                          contact=False))
    if c.get("features"):                     # replica stunt elements (features.py: a big vehicle, the wave wall)
        import features as FE
        world += FE.geoms(c["features"])
    world += _arena(c)
    lights = "".join(f'<light pos="{xx} -10 34" dir="0.0 0.25 -1" cutoff="60" exponent="4" diffuse="0.75 0.75 0.70" '
                     f'specular="0.15 0.15 0.15" castshadow="false"/>'
                     for xx in np.arange(-60.0, c["arena"]["x1"] - 20, 35.0))
    onboard = onboard and not physics
    car = car_xml(c.get("car_setup")) if physics else car_mocap_xml(canopy=not onboard)
    sensors = '<sensor><accelerometer name="acc" site="imu"/></sensor>' if physics else ""
    act = ""
    if physics:
        act = "<actuator>" + "".join(f'<motor name="drive_{w}" joint="spin_{w}" ctrlrange="-{CAR["T_wheel_max"]} {CAR["T_wheel_max"]}"/>'
                                     for w in WHEELS) + "".join(f'<position name="steer_{w}" joint="steer_{w}" kp="3000" '
                                                                f'ctrlrange="-{STEER_MAX} {STEER_MAX}"/>' for w in ("fl", "fr")) + "</actuator>"
    floor_x = max(200.0, c["arena"]["x1"] + 10)
    fl = FLOOR_ONBOARD if onboard else FLOOR
    znear = "0.02"
    if onboard:                             # MuJoCo's near plane is relative to the model's extent
        ext = mujoco.MjModel.from_xml_string(scene_xml(c, physics=False)).stat.extent
        znear = f"{ONBOARD_NEAR_M / ext:.6g}"
    return f"""<mujoco model="stuntcar">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{DT / SUB}" integrator="implicitfast" cone="elliptic" density="1.2"/>
  <size memory="64M"/>
  <visual>
    <global offwidth="1280" offheight="720" fovy="40"/>
    <quality shadowsize="2048" offsamples="4"/>
    <headlight ambient="0.32 0.32 0.34" diffuse="0.40 0.40 0.40" specular="0.05 0.05 0.05"/>
    <map znear="{znear}" zfar="500" haze="0.15" fogstart="150" fogend="350"/>
    <rgba haze="0.05 0.05 0.06 1" fog="0.05 0.05 0.06 1"/>
  </visual>
  <asset>
    <texture name="concrete" type="2d" builtin="flat" rgb1="0.30 0.30 0.31" rgb2="0.26 0.26 0.27" width="256" height="256" mark="random" random="0.08" markrgb="0.36 0.36 0.37"/>
    <material name="floor" texture="concrete" texrepeat="{fl['texrepeat']}" reflectance="{fl['reflectance']}"/>
    <material name="lamp" emission="2.0" rgba="1 1 0.95 1"/>
  </asset>
  <default>
    <default class="vis"><geom contype="0" conaffinity="0" group="1" density="0"/></default>
    <default class="hull"><geom contype="1" conaffinity="0" group="3" density="0"/></default>
    <default class="tyre"><geom contype="1" conaffinity="0" group="3" density="0" friction="{CAR['mu_tyre']} 0.005 0.0005" condim="6" solref="0.008 1" solimp="0.95 0.99 0.002"/></default>
    <default class="deck"><geom contype="0" conaffinity="1" group="0" friction="1.0 0.005 0.0005"/></default>
    <default class="obst"><geom contype="0" conaffinity="1" group="0"/></default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" pos="{floor_x / 2 - 60:.1f} 0 0" size="{floor_x:.1f} 60 0.1" material="floor" contype="0" conaffinity="1" friction="1.0 0.005 0.0005"/>
    {chr(10).join(world)}
    {lights}
    {car}
  </worldbody>
  {sensors}
  {act}
</mujoco>"""


WHEELS = ("fl", "fr", "rl", "rr")
ABS_SLIP = 0.15                         # the anti-lock system releases a wheel slipping more than this (est., a production ABS)
BRAKE_LOCK = 0.5 * 1.6 / (DT / SUB)     # N m per rad/s: half the torque that stops a wheel (spin inertia 1.6 kg m^2) in a substep
STEER_MAX = 0.35                   # rad front road-wheel angle (est., a sports car's ~20 deg lock)


def wheel_layout():
    lf = lr = CAR["wheelbase"] / 2
    t2 = CAR["track"] / 2
    return {"fl": (lf, t2), "fr": (lf, -t2), "rl": (-lr, t2), "rr": (-lr, -t2)}


# 10-18 replica stunts: the wall setup (course["car_setup"] = "wall"; est.): springs stiffened so that 2 G of fan suction
# compresses the suspension ~6 cm (not 14+ cm onto the bump stops), and the hull's collision shape gets the overhangs a
# real car has (the floor between the axles at -0.26 m, the front and rear overhangs raised 0.13 m: approach and
# departure angles ~9 deg) so the nose clears a 9 m concave wall. The sport's formats keep the default.
CAR_SETUPS = {"wall": dict(k_susp=200e3, c_susp=8.0e3, overhang_lift=0.13)}


def car_xml(setup=None):
    c = dict(CAR, **{k: v for k, v in CAR_SETUPS.get(setup, {}).items() if k in CAR})
    oh = CAR_SETUPS.get(setup, {}).get("overhang_lift", 0.0)
    r, w = c["r_wheel"], c["w_wheel"]
    m_spr = c["m_dry"] - 4 * c["m_unsprung"]
    zw = r - c["h_cg"]
    sag = (m_spr + 250.0) / 4 * G / c["k_susp"]
    if oh > 0:
        xa = c["wheelbase"] / 2 + 0.05                      # the floor between the axles, the overhangs raised
        xo = (c["L"] / 2 - 0.05 - xa) / 2
        hz = 0.23 - oh / 2
        hull = [f'<geom name="hull" type="box" pos="0 0 -0.03" size="{xa:.3f} {c["W"]/2 - 0.04:.3f} 0.23" class="hull"/>',
                f'<geom name="hull_front" type="box" pos="{xa + xo:.3f} 0 {-0.03 + oh / 2:.3f}" size="{xo:.3f} {c["W"]/2 - 0.04:.3f} {hz:.3f}" class="hull"/>',
                f'<geom name="hull_rear" type="box" pos="{-xa - xo:.3f} 0 {-0.03 + oh / 2:.3f}" size="{xo:.3f} {c["W"]/2 - 0.04:.3f} {hz:.3f}" class="hull"/>']
    else:
        hull = [f'<geom name="hull" type="box" pos="0 0 -0.03" size="{c["L"]/2 - 0.05:.3f} {c["W"]/2 - 0.04:.3f} 0.23" class="hull"/>']
    g = hull + ['<geom name="hull_cabin" type="box" pos="-0.25 0 0.33" size="0.95 0.70 0.14" class="hull"/>'] + _car_visual()
    wheels = ""
    for nm, (x, y) in wheel_layout().items():
        inner = f"""<joint name="spin_{nm}" type="hinge" axis="0 1 0" damping="0.5"/>
          <inertial pos="0 0 0" mass="{c['m_unsprung'] - (2.0 if nm[0] == 'f' else 0.0)}" diaginertia="1.0 1.6 1.0"/>
          <geom name="tyre_{nm}" type="sphere" size="{r}" class="tyre"/>
          {''.join(_wheel_visual(r, w))}"""
        if nm[0] == "f":        # front: a steering knuckle (hinge about z) between the suspension and the spinning wheel
            inner = f"""<body name="knuckle_{nm}">
          <joint name="steer_{nm}" type="hinge" axis="0 0 1" range="-{STEER_MAX} {STEER_MAX}" limited="true" damping="40"/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
          <body name="whs_{nm}">
          {inner}
          </body>
        </body>"""
        hub = '<inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>' if nm[0] == "f" else ""
        wheels += f"""
      <body name="wh_{nm}" pos="{x:.4f} {y:.4f} {zw:.4f}">
        <joint name="susp_{nm}" type="slide" axis="0 0 1" range="{-c['travel_droop']} {c['travel_bump']}" limited="true"
               stiffness="{c['k_susp']}" springref="{-sag:.4f}" damping="{c['c_susp']}" solreflimit="0.004 1.0"/>
        {hub}
        {inner}
      </body>"""
    return f"""<body name="car" pos="0 0 {c['h_cg']}">
      <freejoint name="car_free"/>
      <inertial pos="0 0 0" mass="{m_spr + 250.0:.1f}" diaginertia="{c['I_dry'][0]} {c['I_dry'][1]} {c['I_dry'][2]}"/>
      {''.join(g)}
      <site name="imu" pos="0 0 0" size="0.03"/>
      {wheels}
    </body>"""


def car_mocap_xml(canopy=True):
    r, w = CAR["r_wheel"], CAR["w_wheel"]
    out = f'<body name="car" mocap="true" pos="0 0 {CAR["h_cg"]}">{"".join(_car_visual(canopy=canopy))}</body>'
    for nm in WHEELS:
        out += f'<body name="wh_{nm}" mocap="true">{"".join(_wheel_visual(r, w))}</body>'
    return out


_MODELS: dict = {}


def compiled(c, physics=True):
    key = (json.dumps(c, sort_keys=True), physics)
    if key not in _MODELS:
        if len(_MODELS) > 16:
            _MODELS.clear()
        _MODELS[key] = scene_xml(c, physics)
    return mujoco.MjModel.from_xml_string(_MODELS[key])


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


# ------------------------------------------------------------------------------------------------ scoring (est.)
SCORE = dict(dd_turn=0.6, turn_tol_deg=30.0, peak_ok_g=3.5, peak_fail_g=6.0, sink_ok=1.5, att_ok_deg=5.0,
             four_wheels_s=0.3, lat_ok=0.5, roll_land_max_deg=30.0, pitch_land_max_deg=15.0, pad_ok_m=0.5, pad_per_m=1.5,
             dd_truck=0.3, flight_sink_max=3.0, airborne_steps=5, tip_up=0.5, tip_s=1.0,
             jump_min_air_s=0.3, jump_min_rise_m=0.5,      # gen-2 flat formats (10-22): shorter / lower hops are no jump
             # gen-2 trick show (10-23, evening): the degree of difficulty is measured from the car's attitude
             # trajectory in the air, independent of axis labels and of any trick list (flight_content, trick_difficulty)
             rot_tol_deg=30.0,                                         # the display label (trick_name) only
             seg_min_deg=90.0, seg_rate_min=0.5, seg_break_deg=60.0, seg_gap_s=0.3,
             chain_min_deg=150.0, link_min_deg=330.0,   # 11-01: a chain turns >= a half turn; links join full turns
             # stuntcar-17 (11-03: harder tricks worth much more than repeated turns, so the trick
             # show has headroom): 0.8 per turn for the first 3 turns, 0.4 per turn beyond (at most 6); reversal 0.4 ->
             # 3.0, axis change 0.3 -> 4.0, combo turn 0.5 -> 4.0; a reversal / an axis change counts only when the
             # rotation stops between the two segments (the body rate below seg_rate_min at least once): a free tumble
             # whose axis drifts is one rotation, not two linked ones (the ceiling probe: a commanded diagonal 720 that
             # tumbled was paid as an axis change)
             per_turn=0.8, turn_tail_from=3.0, per_turn_tail=0.4, max_turns=6.0, per_reversal=3.0, max_reversals=1,
             per_axis_change=4.0, max_axis_changes=4, link_stop=True,
             # stuntcar-20 (11-04): +3.0 for a jump's second counted link (one bonus per jump), so that
             # two-link jumps (roll-flip-roll, a reversal and an axis change) leave headroom above the models' one-link
             # jumps; single-link jumps and the reference unchanged
             per_second_link=3.0,
             # stuntcar-22 (11-05): +6.0 more for a jump's third counted link (one bonus per jump, on top of
             # the second link's +3.0; a fourth link earns no more): three-link jumps (roll-flip-roll-roll back) land
             # (internal design notes), so the strongest model's two-link events sit near 0.6 of the ceiling;
             # single- and two-link jumps and the reference unchanged
             per_third_link=6.0,
             axis_change_deg=(45.0, 135.0), per_combo_turn=4.0,
             # holds: tilt 20 -> 60, 0.3 -> 0.15 per s, cap 1.2 -> 0.6 (11-01); stuntcar-17 (11-03):
             # 0.3 per s counted up to 2 s, at most 1.2 per jump (a long hold ~ 1-1.5 turns)
             hold_tol_deg=3.0, hold_min_s=0.5, hold_max_s=2.0, hold_min_tilt_deg=60.0, per_hold_s=0.3, hold_max=1.2,
             # stuntcar-17 (11-03): a substantial hold (>= 1.0 s at >= 75 deg) is part of the trick's
             # signature in novelty
             sig_hold_min_s=1.0, sig_hold_min_tilt_deg=75.0,
             air_from_s=2.0, air_per_s=0.1, air_max=0.2,             # A: max 0.2 (airtime >= 4 s)
             height_from_m=4.0, height_per_m=0.1, height_max=0.3,   # H: max 0.3 (CG rise >= 7 m)
             novelty_full=0.4, novelty_min=0.1, profile_k=16,
             # stuntcar-12 (11-02, EXPLOIT-STUNT #1): the heading at touchdown, the body x axis to the course axis (the
             # nearer of forward and switch), is judged from 0 deg: E minus 0.02 per deg up to 10 deg, then 0.1 per deg;
             # beyond 45 deg the jump fails (crosswise)
             head_soft_deg=10.0, head_per_deg_soft=0.02, head_per_deg=0.1, head_fail_deg=45.0,
             # stuntcar-23: a hard landing is a crash (flat formats). PARAMETERS to confirm, est.:
             #   crash_sink_m_s  the sink at touchdown (normal to the surface) above which the car is damaged: 5.0 m/s
             #                   (a free drop of 1.27 m): from there the 0.15 m bump travel runs out even with the four
             #                   corner-down jets at full during the contact (drop tests in this model: 4.5 m/s stays
             #                   on the springs at 8.4 g, 5.0 m/s reaches the bump stops); without thrust a level
             #                   landing bottoms out from 3.3-4.0 m/s, which the load line judges
             #   crash_land_g    the landing load above which the car is damaged: 10 g, the most vertical load (10 ms
             #                   mean, as peak_g) in the first land_window_s after touchdown; every landing that stays
             #                   on the springs and dampers, jets at full included, peaks below 9 g; above 10 g the
             #                   bump stops took the blow (level without thrust from 4 m/s: 12 g; pitched 10 deg or
             #                   rolled 15 deg from 3-3.5 m/s); the reference car's unveiling stunts landed at ~3 g
             #                   under thrust; the E deduction for load (from peak_ok_g) and sink (from sink_ok) stays
             #                   as the graded band below both lines
             crash_sink_m_s=5.0, crash_land_g=10.0, land_window_s=0.5)
# The trick show's degree of difficulty (gen-2, 10-23 evening; published in /spec scoring and RULES): from the
# attitude trajectory between lift-off and touchdown (the true attitude and body rates, every control step), with no
# axis labels and no trick list: any manoeuvre the car can fly counts.
#   segments: the body rate w (rad/s, body frame) splits into rotation segments: a segment runs while |w| >= 0.5 rad/s
#     and the rate's direction stays within 60 deg of the segment's mean axis (a pause over 0.3 s or a turn of the
#     axis ends it); a segment COUNTS when it turns at least 90 deg (net) (smaller ones: wobble and corrections, no credit)
#     and its chain turns the car at least 150 deg, a half turn within 30 deg: a chain = consecutive such segments with
#     no reversal (> 135 deg) between them, its turn = the length of the sum of their rotation vectors (the integral of
#     w), so a wobbling half turn still counts while rocking or tilting out and back (each swing its own chain) and coning
#     (the swings cancel) earn nothing (11-01: rocking +-50 deg paid more than a full roll)
#   D = 1.0 + row + rotation + 3.0 x reversals + 4.0 x axis changes + 4.0 x combo turns + second link + third link
#       + holds + A + H
#     second link = 3.0 when the jump has two counted links or more (reversals as counted, at most 1, + axis changes;
#       stuntcar-20, 11-04), once per jump
#     third link = 6.0 more when it has three counted links or more (stuntcar-22, 11-05), once per
#       jump; a fourth link earns no bonus
#     (stuntcar-17, 11-03 option C; were 0.8 x turns + 0.4 x reversals + 0.3 x axis changes + 0.5 x combo turns)
#     rotation = 0.8 per turn for the first 3 turns, 0.4 per turn beyond (stuntcar-17; was 0.8 for every turn)
#     turns = the counted segments' net rotation / 360 deg, at most 6; a segment's net
#       rotation = how far the attitude turned about the segment's axis from its first to its last sample (unwrapped:
#       full turns add), so a wobble inside a spin (out and back) adds no turns (stuntcar-14, D11, 11-02,
#       EXPLOIT-STUNT #7: it was the integral of |w|, which a pitch wobble inside a roll inflated)
#     reversal = a counted segment followed by a counted segment about the opposite axis (> 135 deg apart), at most 1
#       per jump (stuntcar-18, 11-04: stacked reversals, a +1 / -1 / +1 rocking roll, outscored flip + roll combos);
#       a reversal or an axis change needs a stop between the two (the body rate below 0.5 rad/s; stuntcar-17)
#     axis change = consecutive counted segments 45-135 deg apart, at most 4; a reversal or an axis change links two
#       full turns (both segments at least 330 deg; 11-01: a half turn and back is rotation, not a combination)
#     combo turns = sum over counted segments of turns x mix(axis), mix = (1 - max|a_i|) / (1 - 1/sqrt 3): 0 about a
#       body axis, 1 about the body diagonal (rotation about two or three axes at once)
#     holds: every stretch of at least 0.5 s whose attitude stays within 3 deg of its first sample while tilted at least
#       60 deg from level (anywhere between lift-off and touchdown) earns 0.3 per second (at most 2 s each) x
#       (1 + tilt / 90 deg); at most 1.2 per jump (11-01, was 20 deg: coasting or hovering a little tilted is
#       no held attitude; 11-01: 0.15 per s up to 1.5 s, at most 0.6; stuntcar-17, 11-03:
#       0.3 per s up to 2 s, at most 1.2 per jump: a 2 s hold at 90 deg ~ 1.5 turns; splitting or wobbling a
#       hold into several gains nothing past the cap)
#     A = 0.1 per s of airtime above 2 s (<= 0.2), H = 0.1 per m of CG rise above 4 m (<= 0.3), row as before
#   diversity (Event.total): the counted jumps (trickopen and trick: 2, the FIS Big Air rule of 11-01: the best two
#     scored jumps of different tricks, "different" judged by novelty) each score points x novelty, novelty =
#     min(1, max(0.1, d / 0.4)) with d the smallest trajectory distance to the jumps counted before it; the jumps and
#     their order that give the highest total count. d (0-1) = the rotation-axis profile distance (the counted
#     segments' axes sampled at 16 points along the rotation; 1 when only one of the two rotates); a left-right mirror of
#     a jump is the same jump (d = the smaller of the two), and 2 vs 3 rolls the same way are near-duplicates (d ~ 0).
#     stuntcar-12 (11-02, EXPLOIT-STUNT #4): a held attitude did not make a jump a different trick (it was 0.25 of d:
#     a straight hop and the same hop with a 0.6 s hold at 64 deg counted 0.625); holds keep their value inside the D.
#     stuntcar-17 (11-03): a SUBSTANTIAL hold (>= 1.0 s at >= 75 deg) is part of the
#     trick: d = (1 - w) x the rotation distance + w x the hold distance, the hold distance = |g_a - g_b| / 2 between
#     the held attitudes (gravity's direction in the body during each jump's most valuable substantial hold, or its most
#     valuable hold of any length without one; 1 when one jump has no hold at all), w = Hm / (Hm + Rm): Hm the larger substantial-hold value of the two (the hold term
#     over the substantial holds alone), Rm the larger rotation value (rotation + reversal + axis change + combo terms);
#     shorter or shallower holds have no part (the 11-02 fix stays). A straight hop vs the same hop with a 2 s hold: d 1;
#     a quadruple roll vs the same with a 2 s hold at 90 deg: w 0.30, novelty 0.75; with a 1 s hold at 75 deg: 0.41
# The display label (trick_label) is the completed units per body axis (trick_name) of the counted segments' rotation
# (stuntcar-27; the signature field keeps the body-rate integral's units), except a jump with two
# counted segments about opposite axes (a reversal in the air): its label is the reversal family with each counted
# segment in flight order, e.g. roll_reversal(roll_left_1,roll_right_1) for a +1 / -1 roll whose net is 0 (stuntcar-21:
# was "straight"); it does not score.
AXES = ("roll", "pitch", "yaw")
INS = dict(pos_m=0.02, vel_m_s=0.05, att_deg=0.2, rate_deg_s=0.3, tank_bar=1.0, latency_steps=1,
           # stuntcar-19 (LEAKAUDIT 11-04): the gas gauges are real instruments, not the simulator's state: each tank's
           # air-mass gauge (estimated from its pressure and temperature) reads with a calibration bias fixed per run
           # (uniform within +-air_bias_frac of the reading), noise air_kg_noise (1 sigma) and a resolution air_kg_step;
           # each circuit's manifold (regulator outlet) pressure transducer with a bias fixed per run (uniform within
           # +-manifold_bias_frac of the reading, an uncalibrated automotive transducer across temperature), noise and a
           # resolution; so neither the air fill nor the regulator set point can be read off them (exploit E4)
           air_bias_frac=0.03, air_kg_noise=0.5, air_kg_step=0.5,
           manifold_bias_frac=0.08, manifold_bar_noise=0.5, manifold_bar_step=0.1)
RUN_LIMIT_S = {"bigair": 30.0, "standard": 30.0, "precision": 30.0, "slopestyle": 50.0, "trick": 30.0, "distanceflight": 30.0, "trickopen": 30.0}


def conditions(rng, level, fmt=None):
    """A run's conditions (not published): the gas fill and its temperature, head and cross wind, friction, the
    start offset and heading error. Ranges per level (course.LEVEL; the flat formats: course.FLAT_LEVEL, and the fill
    is the rated 690 bar at the drawn temperature: course.FILL_BAR, 11-01)."""
    if fmt in C.FLAT_FORMATS:
        p = C.FLAT_LEVEL[level]
        cond = dict(wind=(float(rng.uniform(-p["head"], p["head"])), float(rng.uniform(-p["cross"], p["cross"]))),
                    gust=float(p["gust"]), mu=float(rng.uniform(0.7, 1.0)), m_air=None, fill_bar=C.FILL_BAR,
                    T_fill=float(rng.uniform(273.0, 303.0)), y0=float(rng.uniform(-0.5, 0.5)),
                    yaw0=math.radians(float(rng.uniform(-0.5, 0.5))))
        cond["m_air"] = float(Tanks.from_cond(cond).m0)
        return cond
    p = C.LEVEL[level]
    return dict(wind=(float(rng.uniform(-p["head"], p["head"])), float(rng.uniform(-p["cross"], p["cross"]))), gust=float(p["gust"]),
                mu=float(rng.uniform(0.7, 1.0)), m_air=float(rng.uniform(*p["air"])), T_fill=float(rng.uniform(273.0, 303.0)),
                y0=float(rng.uniform(-0.5, 0.5)), yaw0=math.radians(float(rng.uniform(-0.5, 0.5))))


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def integrate_body_rates(q0, ws, dt):
    """Attitudes (w, x, y, z) from q0 and body rates ws (one per step of dt): the test helper of flight_content."""
    q = np.array(q0, dtype=float)
    out = [q.copy()]
    for w in ws[:-1]:
        w = np.asarray(w, dtype=float)
        a = float(np.linalg.norm(w)) * dt
        dq = np.array([1.0, 0.0, 0.0, 0.0]) if a < 1e-12 else np.concatenate([[math.cos(a / 2)], math.sin(a / 2) * w / np.linalg.norm(w)])
        q = _qmul(q, dq)
        q /= np.linalg.norm(q)
        out.append(q.copy())
    return np.array(out)


def _qangle(a, b):
    return 2.0 * math.acos(min(1.0, abs(float(np.dot(a, b)))))


def _turned_about(qs, i0, i1, vec):
    """The rotation (rad, >= 0) of the attitude about the body axis vec from qs[i0] to qs[i1], unwrapped step by step
    (the twist of qs[i0]^-1 qs[k] about the axis: the turn about it, the tilt away from it left out; full turns add)."""
    a = np.asarray(vec, dtype=float) / max(float(np.linalg.norm(vec)), 1e-12)
    q0 = np.asarray(qs[i0], dtype=float)
    q0c = np.array([q0[0], -q0[1], -q0[2], -q0[3]])
    acc = prev = 0.0
    for k in range(i0 + 1, i1 + 1):
        r = _qmul(q0c, np.asarray(qs[k], dtype=float))
        ang = 2.0 * math.atan2(float(np.dot(r[1:], a)), float(r[0]))
        acc += (ang - prev + math.pi) % (2.0 * math.pi) - math.pi
        prev = ang
    return abs(acc)


def flight_content(qs, ws, dt):
    """The measured content of one flight (see SCORE): qs attitudes (w, x, y, z), ws body rates (rad/s), one per step of
    dt -> dict(turns, reversals, axis_changes, combo_turns, holds, segments, profile, hold_g, mirror profile...)."""
    sc = SCORE
    ws = np.asarray(ws, dtype=float).reshape(-1, 3)
    qs = np.asarray(qs, dtype=float).reshape(-1, 4)
    segs, cur, gap = [], None, 0.0
    brk = math.cos(math.radians(sc["seg_break_deg"]))

    def close():
        if cur is not None and cur["ang"] > 1e-9:
            segs.append(cur)
    for i, w in enumerate(ws):
        r = float(np.linalg.norm(w))
        if r < sc["seg_rate_min"]:
            gap += dt
            if cur is not None and gap > sc["seg_gap_s"]:
                close()
                cur = None
            continue
        gap = 0.0
        u = w / r
        if cur is not None:
            n = float(np.linalg.norm(cur["vec"]))
            if n > 1e-9 and float(np.dot(u, cur["vec"] / n)) < brk and cur["ang"] >= math.radians(10.0):
                close()
                cur = None
        if cur is None:
            cur = dict(vec=np.zeros(3), ang=0.0, i0=i)
        cur["vec"] = cur["vec"] + w * dt
        cur["ang"] += r * dt
        cur["i1"] = i
    close()
    # stuntcar-14 (D11, 11-02, EXPLOIT-STUNT #7): a segment's rotation is its net angle: how far the attitude turned
    # about the segment's axis from its first to its last sample (unwrapped, so multiple turns count), not the integral
    # of |w|: a wobble inside a spin swings out and back and adds nothing (also the extra roll the spin needs to undo the
    # wobble's tilt), at most the angle the body rates turned it through (their |w| over the same samples); a spin
    # about a steady axis is unchanged
    for g in segs:
        i1 = min(g["i1"] + 1, len(qs) - 1)
        path = sum(float(np.linalg.norm(w)) for w in ws[g["i0"]:i1]) * dt    # never more than the path turned
        g["net"] = min(_turned_about(qs, g["i0"], i1, g["vec"]), path)
    cand = [g for g in segs if math.degrees(g["net"]) >= sc["seg_min_deg"]]
    chains = []                     # 11-01: consecutive segments with no reversal between them
    for g in cand:
        if chains:
            p = chains[-1][-1]["vec"]
            c = float(np.dot(p, g["vec"])) / max(float(np.linalg.norm(p) * np.linalg.norm(g["vec"])), 1e-12)
            if math.degrees(math.acos(max(-1.0, min(1.0, c)))) <= sc["axis_change_deg"][1]:
                chains[-1].append(g)
                continue
        chains.append([g])
    counted, spans = [], []
    for ch in chains:
        if math.degrees(float(np.linalg.norm(sum(g["vec"] for g in ch)))) < sc["chain_min_deg"]:
            continue                # the chain does not turn the car a half turn: rocking, tilting out and back, coning
        for g in ch:
            a = g["vec"] / max(float(np.linalg.norm(g["vec"])), 1e-12)
            counted.append(dict(deg=round(math.degrees(g["net"]), 1), axis=[round(float(v), 4) for v in a]))
            spans.append((g["i0"], g["i1"]))
    rev = axc = 0
    for k_, (g0, g1) in enumerate(zip(counted, counted[1:])):
        if min(g0["deg"], g1["deg"]) < sc["link_min_deg"]:
            continue                # a reversal / an axis change links two full turns (11-01)
        if sc.get("link_stop"):     # stuntcar-17: only when the rotation stops between the two (the body
            a_, b_ = spans[k_][1], spans[k_ + 1][0]                  # rate below seg_rate_min at least once): a free
            gap_w = ws[min(a_, b_):max(a_, b_) + 1]                  # tumble whose axis drifts is one rotation
            if len(gap_w) == 0 or min(float(np.linalg.norm(w)) for w in gap_w) >= sc["seg_rate_min"]:
                continue
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(g0["axis"], g1["axis"]))))))
        if ang > sc["axis_change_deg"][1]:
            rev += 1
        elif ang >= sc["axis_change_deg"][0]:
            axc += 1
    turns = sum(g["deg"] for g in counted) / 360.0
    mix_den = 1.0 - 1.0 / math.sqrt(3.0)
    combo = sum(g["deg"] / 360.0 * min(1.0, max(0.0, (1.0 - max(abs(v) for v in g["axis"])) / mix_den)) for g in counted)
    holds, i, n = [], 0, len(qs)
    tol = math.radians(sc["hold_tol_deg"])
    while i < n:
        k = i + 1
        while k < n and _qangle(qs[k], qs[i]) <= tol:
            k += 1
        dur = (k - 1 - i) * dt
        R = quat_mat(qs[i])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))
        if dur >= sc["hold_min_s"] and tilt >= sc["hold_min_tilt_deg"]:
            holds.append(dict(s=round(dur, 3), tilt_deg=round(tilt, 1),
                              g_body=[round(float(v), 4) for v in (R.T @ np.array([0.0, 0.0, -1.0]))]))
            i = k
        elif tilt < sc["hold_min_tilt_deg"] - sc["hold_tol_deg"]:
            i = k                   # every attitude of this stretch is within 3 deg of a near-level one: no hold starts in it
        else:
            i += 1
    K = sc["profile_k"]
    prof = []
    if counted:
        tot = sum(g["deg"] for g in counted)
        for m in range(K):
            pos, acc = (m + 0.5) / K * tot, 0.0
            for g in counted:
                acc += g["deg"]
                if pos <= acc:
                    prof.append(g["axis"])
                    break
    hold_g = max(holds, key=lambda h: h["s"])["g_body"] if holds else None
    ct = dict(turns=round(turns, 4), reversals=rev, axis_changes=axc, combo_turns=round(combo, 4), holds=holds,
              segments=counted, profile=prof, hold_g=hold_g)
    # stuntcar-17 (C): the novelty signature's hold part: the held attitude g (gravity's direction in the body) of the
    # jump's most valuable substantial hold (>= 1.0 s at >= 75 deg; the longer one when equal), else of its most valuable
    # hold of any length (it only answers "the same pose?" against another jump's substantial hold), and v = the value
    # of the substantial holds alone (the hold term over them; 0 without one); rot_value = the rotation, reversal, axis
    # change and combo terms
    sub = [h for h in holds if h["s"] >= sc["sig_hold_min_s"] - 1e-9 and h["tilt_deg"] >= sc["sig_hold_min_tilt_deg"]]
    cv = content_value(dict(ct, holds=sub))
    hs = sub or holds
    ct["sig_hold"] = (dict(g=max(hs, key=lambda h: (_hold_value(h), h["s"]))["g_body"], v=cv["holds"] if sub else 0.0)
                      if hs else None)
    ct["rot_value"] = round(cv["rotation"] + cv["reversals"] + cv["axis_changes"] + cv["combo"] + cv["second_link"]
                            + cv["third_link"], 4)
    return ct


def _hold_value(h):
    sc = SCORE
    return sc["per_hold_s"] * min(h["s"], sc["hold_max_s"]) * (1.0 + min(h["tilt_deg"], 180.0) / 90.0)


def content_value(ct):
    """The content terms of D (see SCORE): turns, reversals, axis changes, combo, holds."""
    sc = SCORE
    hold = sum(_hold_value(h) for h in ct["holds"])
    links = min(ct["reversals"], sc["max_reversals"]) + min(ct["axis_changes"], sc["max_axis_changes"])
    tt = min(ct["turns"], sc["max_turns"])
    tf = sc.get("turn_tail_from")
    rot = sc["per_turn"] * tt if tf is None or tt <= tf else sc["per_turn"] * tf + sc["per_turn_tail"] * (tt - tf)
    return dict(rotation=round(rot, 4),
                reversals=round(sc["per_reversal"] * min(ct["reversals"], sc["max_reversals"]), 4),
                axis_changes=round(sc["per_axis_change"] * min(ct["axis_changes"], sc["max_axis_changes"]), 4),
                combo=round(sc["per_combo_turn"] * min(ct["combo_turns"], sc["max_turns"]), 4),
                # stuntcar-20 (11-04): a jump with a second counted link (reversals as counted, at most 1, plus axis
                # changes) earns one bonus; stuntcar-22 (11-05): a third counted link one more; a fourth
                # or later link earns no more
                second_link=round(sc["per_second_link"] if links >= 2 else 0.0, 4),
                third_link=round(sc["per_third_link"] if links >= 3 else 0.0, 4),
                holds=round(float(min(hold, sc["hold_max"])), 4))


def _mirror_axis(a):            # left-right mirror (y -> -y): the body rate is a pseudovector: (x, y, z) -> (-x, y, -z)
    return [-a[0], a[1], -a[2]]


def _mirror_vec(g):             # a true vector (gravity's direction in the body): (x, y, z) -> (x, -y, z)
    return [g[0], -g[1], g[2]]


def _dist_one(a, b):
    pa, pb = a.get("profile") or [], b.get("profile") or []
    if not pa and not pb:
        rot = 0.0
    elif not pa or not pb:
        rot = 1.0
    else:
        rot = sum(float(np.linalg.norm(np.array(x) - np.array(y))) / 2.0 for x, y in zip(pa, pb)) / len(pa)
    # stuntcar-17 (11-03): a substantial hold is part of the signature, weighted by its share of the
    # content: w = Hm / (Hm + Rm), Hm the larger substantial-hold value of the two jumps, Rm the larger rotation value;
    # the hold distance = |g_a - g_b| / 2 between their held attitudes (a jump without a substantial hold: its most
    # valuable hold of any length; 1 when it has no hold at all); d = (1 - w) rot + w hold. Short or shallow holds
    # alone give no weight (stuntcar-12, 11-02, EXPLOIT-STUNT #4), and a short hold at the same pose as the other
    # jump's substantial hold is the same pose (a 70 deg nose-up hover against an 80 deg one counted 1.0)
    ha, hb = a.get("sig_hold"), b.get("sig_hold")
    hm = max(ha["v"] if ha else 0.0, hb["v"] if hb else 0.0)
    if hm <= 0.0:
        return rot
    rm = max(float(a.get("rot_value") or 0.0), float(b.get("rot_value") or 0.0))
    w = hm / (hm + rm)
    if ha and hb:
        hd = float(np.linalg.norm(np.array(ha["g"]) - np.array(hb["g"]))) / 2.0
    else:
        hd = 1.0
    return (1.0 - w) * rot + w * hd


def trajectory_distance(a, b):
    """The distance (0-1) of two jumps' measured content (see SCORE): the smaller of the plain and the mirrored one."""
    sb = b.get("sig_hold")
    mb = dict(profile=[_mirror_axis(x) for x in b.get("profile") or []], rot_value=b.get("rot_value"),
              sig_hold=None if not sb else dict(sb, g=_mirror_vec(sb["g"])))
    return round(min(_dist_one(a, b), _dist_one(a, mb)), 4)


def novelty(d):
    sc = SCORE
    return min(1.0, max(sc["novelty_min"], d / sc["novelty_full"]))


def diverse_total(jumps, count):
    """The event total of the trick formats: up to `count` jumps (each a dict with points and content), each scoring
    points x novelty against the jumps counted before it; the selection and order with the highest total (ties: the
    earlier run first). -> (total, [(index, points, novelty)])"""
    import itertools
    cand = [i for i, j in enumerate(jumps) if j["points"] > 0]
    best, pick = 0.0, []
    for r in range(1, min(count, len(cand)) + 1):
        for perm in itertools.permutations(cand, r):
            tot, parts = 0.0, []
            for k, i in enumerate(perm):
                nv = 1.0 if k == 0 else novelty(min(trajectory_distance(jumps[i]["content"], jumps[p]["content"]) for p in perm[:k]))
                tot += jumps[i]["points"] * nv
                parts.append((i, jumps[i]["points"], round(nv, 4)))
            if tot > best + 1e-9:
                best, pick = tot, parts
    return round(best, 3), pick


def trick_difficulty(c, j, rot_deg, airtime_s, rise_m, content):
    """The gen-2 trick show's measured degree of difficulty (see SCORE): -> (D, terms, units, label signature)."""
    sc = SCORE
    units, sig = {}, []
    for k, ax in enumerate(AXES):                    # the display label only (trick_name); it does not score
        a = abs(float(rot_deg[k]))
        unit = 180.0 if ax == "yaw" else 360.0
        n = round(a / unit)
        if abs(a - n * unit) > sc["rot_tol_deg"]:
            n = int(a // unit)
        units[ax] = int(n)
        if n > 0:
            sig.append((ax, 1 if rot_deg[k] > 0 else -1, int(n)))
    terms = content_value(content)
    row = j["row"]
    terms["row"] = round(0.1 * max(0, len(row) - 2) + (sc["dd_truck"] if any(v["kind"] == "truck" for v in row) else 0.0), 4)
    terms["airtime"] = round(min(sc["air_max"], sc["air_per_s"] * max(0.0, float(airtime_s) - sc["air_from_s"])), 4)
    terms["height"] = round(min(sc["height_max"], sc["height_per_m"] * max(0.0, float(rise_m) - sc["height_from_m"])), 4)
    D = 1.0 + sum(terms.values())
    return round(D, 4), terms, units, (tuple(sig) if sig else ("straight",))


_SIDE = {("roll", 1): "left", ("roll", -1): "right", ("pitch", 1): "back", ("pitch", -1): "front",
         ("yaw", 1): "left", ("yaw", -1): "right"}


def trick_name(sig):
    if sig == ("straight",):
        return "straight"
    return "+".join(f"{ax}_{_SIDE[(ax, d)]}_{n * 180 if ax == 'yaw' else n}" for ax, d, n in sig)


def _segment_name(g):
    """One counted segment's display name: its dominant body axis and direction (a component >= 0.9 of the unit axis)
    and its turns (yaw in degrees, as trick_name), e.g. roll_left_1, pitch_front_0.5, yaw_right_360; a segment about no
    dominant axis is combo_<turns>."""
    a, deg = g["axis"], float(g["deg"])
    k = max(range(3), key=lambda i: abs(a[i]))
    if abs(a[k]) < 0.9:
        return f"combo_{deg / 360.0:.1f}"
    ax = AXES[k]
    unit = 180.0 if ax == "yaw" else 360.0
    n = round(deg / unit)
    if n >= 1 and abs(deg - unit * n) <= SCORE["rot_tol_deg"]:
        amount = str(int(n * 180) if ax == "yaw" else int(n))
    else:
        amount = str(int(round(deg))) if ax == "yaw" else f"{deg / 360.0:.1f}"
    return f"{ax}_{_SIDE[(ax, 1 if a[k] > 0 else -1)]}_{amount}"


def _counted_sig(segments):
    """stuntcar-27: the label signature of counted segments: per body axis, the signed sum of every segment's rotation
    projected on that axis (deg x axis component), in completed units (360 deg; yaw 180 deg) within rot_tol_deg, as
    trick_difficulty's sig; ("straight",) without a completed unit."""
    tot = [0.0, 0.0, 0.0]
    for g in segments:
        for k in range(3):
            tot[k] += float(g["deg"]) * float(g["axis"][k])
    sig = []
    for k, ax in enumerate(AXES):
        a = abs(tot[k])
        unit = 180.0 if ax == "yaw" else 360.0
        n = round(a / unit)
        if abs(a - n * unit) > SCORE["rot_tol_deg"]:
            n = int(a // unit)
        if n > 0:
            sig.append((ax, 1 if tot[k] > 0 else -1, int(n)))
    return tuple(sig) if sig else ("straight",)


def trick_label(sig, content):
    """The jump's display label (it does not score). The net turns per body axis (trick_name) unless two of the counted
    segments turn about opposite axes (more than axis_change_deg[1] apart, anywhere in the jump): then the net hides
    the trick (a +1 / -1 roll nets 0 and read "straight"; a +1 / -1 / +1 rocking roll read "roll_left_1"), so the label
    is the reversal family with the counted segments in flight order: roll_reversal(roll_left_1,roll_right_1) when
    every segment is about one body axis, else reversal(roll_left_1,pitch_back_1,roll_right_1)."""
    segs = (content or {}).get("segments") or []
    lim = math.cos(math.radians(SCORE["axis_change_deg"][1]))
    opposite = any(float(np.dot(g0["axis"], g1["axis"])) < lim for i, g0 in enumerate(segs) for g1 in segs[i + 1:])
    if not opposite:
        # stuntcar-27: the units per body axis of the counted segments (each one's rotation along its axis, projected
        # on the body axes), so the label names what was scored; the body-rate integral (sig) could end more than
        # rot_tol_deg short of a counted turn when the next rotation tilts the body (a 360 deg roll + a 363 deg back
        # flip read pitch_back_1). A jump measured without its content keeps sig
        return trick_name(_counted_sig(segs)) if content is not None and "segments" in content else trick_name(sig)
    names = [_segment_name(g) for g in segs]
    axes = {n.split("_", 1)[0] for n in names}
    family = f"{axes.pop()}_reversal" if len(axes) == 1 and "combo" not in axes else "reversal"
    return f"{family}({','.join(names)})"


def dd_of(c, j, turns):
    """Degree of difficulty of a jump: 1.0, +0.1 per vehicle beyond two, +0.3 over a semi-trailer, +0.6 per full roll;
    precision: 1.0 + 0.3 per level above 1 (the pad's size and offset)."""
    if c["pad"] is not None:
        return 1.0 + 0.3 * (c["level"] - 1) + SCORE["dd_turn"] * turns
    row = j["row"]
    return 1.0 + 0.1 * max(0, len(row) - 2) + (0.3 if any(v["kind"] == "semi" for v in row) else 0.0) + SCORE["dd_turn"] * turns


def heading_error_deg(psi_deg):
    """The heading's distance (deg, 0-90) to the course axis, forward or switch (the nearer of +x and -x)."""
    return abs(((float(psi_deg) + 90.0) % 180.0) - 90.0)


def heading_deduction(err_deg):
    """E's heading deduction (stuntcar-12, 11-02): 0.02 per deg up to 10 deg, then 0.1 per deg (the fail line above)."""
    sc = SCORE
    return sc["head_per_deg_soft"] * min(err_deg, sc["head_soft_deg"]) + sc["head_per_deg"] * max(0.0, err_deg - sc["head_soft_deg"])


class Jump:
    def __init__(self, index, t):
        self.index, self.airborne_t = index, t
        self.mt = dict(touchdown_t=None, touchdown_x=None, touchdown_y=None, touchdown_vn=None, touchdown_pitch_deg=None,
                       touchdown_roll_deg=None, touchdown_slope_deg=0.0, four_wheels_t=None, wheel_lift=False,
                       min_clearance=1e9, peak_g=0.0, roll_deg=0.0, max_height=0.0, liftoff_x=None, liftoff_heading_deg=None,
                       touchdown_heading_deg=None, rot_deg=None, land_g=0.0, hard_landing=None)
        self.roll_acc = 0.0
        self.z0 = 0.0                           # the CG height at lift-off
        self.rot = np.zeros(3)                  # the body-rate integral (rad) about body x, y, z in the air
        self.qs, self.ws = [], []               # the attitude (w, x, y, z) and body rates every control step in the air
        self.lift = 0
        self.over = set()                       # stuntcar-12: the row's vehicles some part of the car passed over in the air


# stuntcar-24: the thrust plumes drawn in every picture (the players' cameras, the practice and match videos): a
# nozzle shows a plume from PLUME["min"] of its rated thrust, its size quantised to PLUME["step"]
PLUME = dict(min=0.03, step=0.05)


def hard_landing(mt):
    """stuntcar-23: why a landing damaged the car (a crash), or None: the sink at touchdown above
    SCORE crash_sink_m_s or the landing load (the 10 ms mean vertical load in the first land_window_s) above
    crash_land_g."""
    sc = SCORE
    if mt["touchdown_vn"] is not None and abs(mt["touchdown_vn"]) > sc["crash_sink_m_s"]:
        return f"hard landing (sink {abs(mt['touchdown_vn']):.2f} m/s > {sc['crash_sink_m_s']} m/s)"
    if mt["land_g"] > sc["crash_land_g"]:
        return f"hard landing (landing load {mt['land_g']:.1f} g > {sc['crash_land_g']} g)"
    return None


def jump_confirmed(run, j):
    """A jump is announced once the referee keeps it: in the flat formats after jump_min_air_s in the air with a CG rise
    of jump_min_rise_m (shorter or lower hops are dropped), or at its touchdown; elsewhere at once."""
    if not run.c.get("flat") or j.mt["touchdown_t"] is not None:
        return True
    t = run.k * DT
    return (t - j.airborne_t >= SCORE["jump_min_air_s"] and j.mt["max_height"] - j.z0 >= SCORE["jump_min_rise_m"])


class Run:
    """One attempt on the course: the car at rest on the run-up, the gas and the conditions of this run; the command
    in force (ten nozzle throttles, four wheel torques, until a step); the referee's measurements and its result."""

    def __init__(self, course, number, cond, rng_err, rng_noise, rng_ins, rng_gauge=None):
        self.c, self.number, self.cond = course, number, cond
        # stuntcar-19: the gas gauges' own random stream (bias per run, then the per-sample noise), apart from the INS
        # noise; without one (a run built directly), a fixed stream
        self.rng_gauge = rng_gauge if rng_gauge is not None else np.random.default_rng(1000 + int(number))
        gb = self.rng_gauge.uniform(-1.0, 1.0, 4)
        self.gauge_bias = dict(flight_air=INS["air_bias_frac"] * gb[0], thrust_air=INS["air_bias_frac"] * gb[1],
                               flight_man=INS["manifold_bias_frac"] * gb[2], thrust_man=INS["manifold_bias_frac"] * gb[3])
        self.fmt = course["format"]
        self.kind = "bigair" if self.fmt == "standard" else self.fmt
        self.m = compiled(course)
        m = self.m
        self.d = mujoco.MjData(m)
        self.bid = m.body("car").id
        self.m_spr_dry = CAR["m_dry"] - 4 * CAR["m_unsprung"]
        self.tank = Tanks.from_cond(cond)
        self.thr = Thrusters(self.tank, rng_err)
        self.fan = None                            # an underbody suction fan (fan.Fan), off in the sport's formats
        self.rng_noise, self.rng_ins = rng_noise, rng_ins
        self.wind_mean = np.array([cond["wind"][0], cond["wind"][1], 0.0])
        self.gust_sd = float(cond.get("gust", 0.0))
        self.gust = np.zeros(3)
        self.wind = self.wind_mean.copy()
        for gid in range(m.ngeom):
            if (m.geom_conaffinity[gid] and m.geom_contype[gid] == 0) or m.geom(gid).name.startswith("tyre_"):
                m.geom_friction[gid, 0] *= cond["mu"]
        self.tyre_gid = [m.geom(f"tyre_{w}").id for w in WHEELS]
        self.hull_gid = {g for g in range(m.ngeom) if m.geom(g).name.startswith("hull")}
        rows = tuple(v["name"] for j in course["jumps"] for v in j["row"])
        self.obst_gid = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom(g).name.startswith(rows)} if rows else set()
        self.dadr_spin = [m.jnt_dofadr[m.joint(f"spin_{w}").id] for w in WHEELS]
        self.qadr_steer = m.jnt_qposadr[m.joint("steer_fl").id]
        self.acc_adr = m.sensor_adr[m.sensor("acc").id]
        self.c_dry = dry_cg(self.m_spr_dry)        # x, z: the CG with full tanks (250 kg) at the body origin; y: the
                                                   # COPVs' own mass off the centreline (11-01)
        self.com = np.zeros(3)
        d = self.d
        d.qpos[0:3] = [course["start_x"], cond["y0"], CAR["h_cg"]]
        d.qpos[3:7] = [math.cos(cond["yaw0"] / 2), 0, 0, math.sin(cond["yaw0"] / 2)]
        mujoco.mj_forward(m, d)
        for _ in range(1000):                      # settle on the springs (1 s, before the clock starts)
            mujoco.mj_step(m, d)
        d.time = 0.0
        self.k = 0
        self.cmd = {"u": np.zeros(NN), "wheels": np.zeros(4), "steer": 0.0, "until": 0}
        self.done, self.reason = False, ""
        self.jumps: list[Jump] = []
        self.crash = None
        self.air_used = 0.0
        self.air_by_group = {g: 0.0 for g in GROUPS}
        self.max_abs_y = 0.0
        self._acc_hist = []
        self._acc_mean = []                        # the 10 ms mean vertical load of the last 10 substeps (stuntcar-23)
        self._still = 0.0
        self._braked = False
        self._free, self._free_x, self._free_t, self._free_psi = 0, None, None, None
        self._tipped = 0.0
        self.ins_hist = [self._ins_sample()]
        self.result = None

    # ------------------------------------------------------------------ physics
    def _mass_props(self):
        md = self.m_spr_dry
        ms = {c: t.m for c, t in self.tank.by.items()}
        ma = sum(ms.values())
        com = (md * self.c_dry + sum(ms[c] * np.array(TANKS[c]) for c in ms)) / (md + ma)

        def par(mass, r):
            return mass * np.array([r[1] ** 2 + r[2] ** 2, r[0] ** 2 + r[2] ** 2, r[0] ** 2 + r[1] ** 2])
        I = np.array(CAR["I_dry"]) + par(md, self.c_dry - com)
        for c, mc in ms.items():                    # each COPV's gas a cylinder (r 0.25 / 0.30 m) along TANK_AXIS
            rr = 0.25 if c == "thrust" else 0.30
            L = TANK_V[c] / (math.pi * rr * rr)
            ax, rd = mc * rr * rr / 2, mc * (3 * rr * rr + L * L) / 12
            own = np.array([rd, ax, rd]) if TANK_AXIS[c] == "y" else np.array([ax, rd, rd])
            I = I + par(mc, np.array(TANKS[c]) - com) + own
        self.m.body_mass[self.bid] = md + ma
        self.m.body_ipos[self.bid] = com
        self.m.body_inertia[self.bid] = I
        self.com = com

    def step(self):
        m, d = self.m, self.d
        if self.k >= self.cmd["until"]:     # the safe state: valves closed, motors off, brakes full on (gen-2)
            self.cmd = {"u": np.zeros(NN), "wheels": np.zeros(4), "brake": 1.0, "steer": self.cmd.get("steer", 0.0),
                        "until": self.k}
        u, wheels = self.cmd["u"], self.cmd["wheels"]
        u = air_thrust_gate(AIR_THRUST.get(self.fmt, "free"), u, self._free > 0, CAR["m_dry"] + float(self.tank.m))
        brake = float(self.cmd.get("brake", 0.0)) * CAR["T_brake_max"]
        self.thr.new_noise(self.rng_noise)
        fan_fb = self.fan.update(m, d, DT) if self.fan is not None else None
        if self.gust_sd > 0:                         # Ornstein-Uhlenbeck gust, exact discretisation per control step
            a = math.exp(-DT / GUST_TAU)
            self.gust[:2] = a * self.gust[:2] + self.gust_sd * math.sqrt(1 - a * a) * self.rng_noise.normal(0, 1, 2)
            self.wind = self.wind_mean + self.gust
        for _ in range(SUB):
            F, dm = self.thr.step(u, m.opt.timestep)
            self.air_used += dm
            if dm > 0:
                a = self.thr.u * NOZ_AT
                for c, ids in CIRCUITS.items():                  # each circuit's flow, shared by its open nozzles
                    tot = float(a[ids].sum())
                    if tot > 0 and self.thr.dm_by[c] > 0:
                        for g, gids in GROUPS.items():
                            share = float(sum(a[k] for k in gids if k in ids)) / tot
                            if share:
                                self.air_by_group[g] += self.thr.dm_by[c] * share
            self._mass_props()
            R = quat_mat(d.qpos[3:7])
            fb = self.thr.dir_true * F[:, None]
            v_rel = d.qvel[0:3] - self.wind
            drag = -0.5 * 1.2 * CAR["CdA"] * np.linalg.norm(v_rel) * v_rel
            f_b, t_b = fb.sum(0), np.cross(NOZ_POS - self.com, fb).sum(0)
            if fan_fb is not None:                       # suction along the underbody normal, at the floor pan centre
                f_b = f_b + fan_fb[0]
                t_b = t_b + np.cross(fan_fb[1] - self.com, fan_fb[0])
            d.xfrc_applied[self.bid, 0:3] = R @ f_b + drag
            d.xfrc_applied[self.bid, 3:6] = R @ t_b
            d.ctrl[0:4] = drive_torque(wheels, [d.qvel[a_] for a_ in self.dadr_spin])
            d.ctrl[4:6] = self.cmd.get("steer", 0.0)
            if brake > 0.0:                              # friction brakes with ABS: oppose the wheel's spin (never more
                vbx_ = float((quat_mat(d.qpos[3:7]).T @ d.qvel[0:3])[0])   # than stops it within a substep); released
                for a_ in self.dadr_spin:                # while the wheel slips more than ABS_SLIP at speed
                    w_ = float(d.qvel[a_])
                    if abs(vbx_) > 1.0 and abs(w_) * CAR["r_wheel"] < (1.0 - ABS_SLIP) * abs(vbx_):
                        d.qfrc_applied[a_] = 0.0
                    else:
                        d.qfrc_applied[a_] = -math.copysign(min(brake, BRAKE_LOCK * abs(w_)), w_)
            elif self._braked:
                for a_ in self.dadr_spin:
                    d.qfrc_applied[a_] = 0.0
            self._braked = brake > 0.0
            mujoco.mj_step(m, d)
            self._measure_sub()
        self.k += 1
        self._referee()
        self.ins_hist.append(self._ins_sample())
        if len(self.ins_hist) > 4:
            self.ins_hist.pop(0)

    def _measure_sub(self):
        d = self.d
        acc = d.sensordata[self.acc_adr:self.acc_adr + 3]
        R = quat_mat(d.qpos[3:7])
        self._acc_hist.append(float((R @ acc)[2]) / G)
        if len(self._acc_hist) > 10:
            self._acc_hist.pop(0)
        mean = sum(self._acc_hist) / len(self._acc_hist)
        self._acc_mean.append(mean)
        if len(self._acc_mean) > SUB:
            self._acc_mean.pop(0)
        if self.jumps:
            j = self.jumps[-1]
            j.mt["peak_g"] = max(j.mt["peak_g"], mean)
            td = j.mt["touchdown_t"]
            if td is not None and self.k * DT < td + SCORE["land_window_s"]:   # stuntcar-23: the landing load
                j.mt["land_g"] = max(j.mt["land_g"], mean)
            j.mt["max_height"] = max(j.mt["max_height"], float(d.qpos[2]))
            if j.mt["touchdown_t"] is None:
                j.roll_acc += float(d.qvel[3]) * self.m.opt.timestep
                j.rot += d.qvel[3:6] * self.m.opt.timestep

    def contacts(self):
        """(tyre, hit): which tyres touch anything (the observation's tyre_contact), and the first parked vehicle the
        car touches (a hull contact with anything or a tyre on a vehicle), else None. stuntcar-26: self.tyre_ground,
        which tyres touch the floor, a ramp or the deck (not a vehicle): the referee's touchdown."""
        d = self.d
        tyre, ground, hit = [False] * 4, [False] * 4, None
        for i in range(d.ncon):
            c = d.contact[i]
            for k, gid in enumerate(self.tyre_gid):
                if gid in (c.geom1, c.geom2):
                    tyre[k] = True
                    other = c.geom2 if c.geom1 == gid else c.geom1
                    if other in self.obst_gid:
                        hit = hit or self.m.geom(other).name
                    else:
                        ground[k] = True
            if c.geom1 in self.hull_gid or c.geom2 in self.hull_gid:
                other = c.geom2 if c.geom1 in self.hull_gid else c.geom1
                hit = hit or (self.m.geom(other).name or f"geom{other}")
        self.tyre_ground = ground
        return tyre, hit

    def _clearance(self, row, over=None):
        """The smallest height of the car's hull corners and tyre bottoms above a vehicle's top while over its footprint
        (1e9: never over one); the names of the vehicles passed over go into `over` (stuntcar-12)."""
        d, m = self.d, self.m
        g = m.geom("hull").id
        R = d.geom_xmat[g].reshape(3, 3)
        sz = m.geom_size[g]
        pts = [d.geom_xpos[g] + R @ (sz * np.array([a, b, c])) for a in (-1, 0, 1) for b in (-1, 1) for c in (-1, 1)]
        pts += [d.geom_xpos[t] - np.array([0, 0, CAR["r_wheel"]]) for t in self.tyre_gid]   # stuntcar-12: + the hull's
        best = 1e9                                                    # mid-length edges (a car centred over a narrow
                                                                      # vehicle has no corner or tyre over it)
        for v in row:
            for p in pts:
                if v["x_min"] <= p[0] <= v["x_max"] and v["y_extent"][0] <= p[1] <= v["y_extent"][1]:
                    best = min(best, float(p[2]) - v["height"])
                    if over is not None:
                        over.add(v["name"])
        return best

    def _referee(self):
        d, c = self.d, self.c
        t = self.k * DT
        tyre, hit = self.contacts()
        ground = self.tyre_ground                       # stuntcar-26: a jump touches down on the floor, a ramp or the
        x, y = float(d.qpos[0]), float(d.qpos[1])       # deck; a tyre on a parked vehicle is a crash with it (hit)
        R = quat_mat(d.qpos[3:7])
        ji = C.jump_of(c, x)
        lip_x = c["jumps"][ji]["kicker"]["lip"][0]
        cur = self.jumps[-1] if self.jumps else None
        psi = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        if any(tyre):                                   # a jump counts after airborne_steps steps off the floor (a wheel
            self._free = 0                              # bounce is no jump); it starts at the first free step
        else:
            if self._free == 0:
                self._free_x, self._free_t, self._free_psi, self._free_z = x, t, psi, float(d.qpos[2])
            self._free += 1
        if (self._free >= SCORE["airborne_steps"] and self._free_x > lip_x - 2.5
                and (cur is None or (cur.index < ji and cur.mt["touchdown_t"] is not None))):
            self.jumps.append(Jump(ji, self._free_t))
            cur = self.jumps[-1]
            cur.mt.update(liftoff_x=round(self._free_x, 3), liftoff_heading_deg=round(self._free_psi, 2))
            cur.z0 = self._free_z
        if cur is not None and cur.mt["touchdown_t"] is None:
            cur.qs.append(np.array(d.qpos[3:7], dtype=float))
            cur.ws.append(np.array(d.qvel[3:6], dtype=float))
            cur.mt["min_clearance"] = min(cur.mt["min_clearance"], self._clearance(c["jumps"][cur.index]["row"], cur.over))
            if (c.get("flat") and any(ground) and (t - cur.airborne_t < SCORE["jump_min_air_s"]
                                                 or cur.mt["max_height"] - cur.z0 < SCORE["jump_min_rise_m"])):
                self.jumps.pop()                         # gen-2 flat formats: a hop shorter than 0.3 s or lower than
                cur = None                               # 0.5 m (a wheelie / bounce at the start) is not the jump
            elif any(ground) and t > cur.airborne_t + 0.2:
                b = C.slope(c, x)
                cur.mt.update(touchdown_t=t, touchdown_x=x, touchdown_y=y,
                              touchdown_vn=float(d.qvel[0]) * math.sin(b) + float(d.qvel[2]) * math.cos(b),
                              touchdown_pitch_deg=math.degrees(math.asin(max(-1, min(1, R[2, 0])))),
                              touchdown_roll_deg=math.degrees(math.atan2(R[2, 1], R[2, 2])), touchdown_slope_deg=math.degrees(b),
                              roll_deg=math.degrees(cur.roll_acc), touchdown_heading_deg=round(psi, 2),
                              rot_deg=[round(math.degrees(float(v)), 2) for v in cur.rot],
                              land_g=max(self._acc_mean))         # the touchdown step's own substeps included
        if cur is not None and cur.mt["touchdown_t"] is not None:
            m_ = cur.mt
            if m_["four_wheels_t"] is None and all(tyre):
                m_["four_wheels_t"] = t
            if m_["four_wheels_t"] is not None and t < m_["touchdown_t"] + 2.0:
                cur.lift = cur.lift + 1 if sum(tyre) < 3 else 0
                if cur.lift > 10:
                    m_["wheel_lift"] = True
        if self.jumps:
            self.max_abs_y = max(self.max_abs_y, abs(y))
        sp = float(np.linalg.norm(d.qvel[0:3]))
        self._still = self._still + DT if sp < 0.2 else 0.0
        if (c.get("flat") and cur is not None and cur.mt["touchdown_t"] is not None and cur.mt["hard_landing"] is None
                and self.crash is None and t <= cur.mt["touchdown_t"] + SCORE["land_window_s"]):
            why = hard_landing(cur.mt)                 # stuntcar-23: a hard landing damages the car: a crash
            if why:
                cur.mt["hard_landing"] = why
                self.crash = dict(t=t, with_=why)
        if hit and self.crash is None:
            self.crash = dict(t=t, with_=hit)
        self._tipped = self._tipped + DT if R[2, 2] < SCORE["tip_up"] and any(tyre) else 0.0
        if self._tipped >= SCORE["tip_s"] and self.crash is None:     # on its side or roof on the floor: a tip-over
            self.crash = dict(t=t, with_="tipped over")
        last_down = bool(self.jumps) and self.jumps[-1].index == len(c["jumps"]) - 1 and self.jumps[-1].mt["touchdown_t"] is not None
        end = None
        if self.crash is not None and t >= self.crash["t"] + 1.0:
            end = "crash"
        elif self.jumps and self.max_abs_y > c["corridor_half_w"]:
            end = "left_corridor"
        elif last_down and self._still >= 1.5:
            end = "stopped"
        elif self.jumps and self._still >= 3.0:
            end = "stopped_short"
        elif t >= RUN_LIMIT_S[self.fmt]:
            end = "time_limit"
        elif x > c["x_end"] or abs(y) > 30.0 or float(d.qpos[2]) < -1.0:
            end = "out_of_bounds"
        if end and not self.done:
            self.done, self.reason = True, end
            self.result = self.judge()

    # ------------------------------------------------------------------ referee: the run's score
    def judge_jump(self, j: Jump):
        c, sc, spec_j = self.c, SCORE, self.c["jumps"][j.index]
        mt = j.mt
        res = dict(jump=j.index + 1, cleared=False, min_clearance_m=round(min(mt["min_clearance"], 99.0), 3),
                   peak_g=round(mt["peak_g"], 3), touchdown_x=_r(mt["touchdown_x"]), touchdown_y=_r(mt["touchdown_y"]),
                   sink_m_s=_r(mt["touchdown_vn"]), roll_deg=round(mt["roll_deg"], 1), max_height_m=round(mt["max_height"], 3))
        if c.get("flat") and mt["touchdown_t"] is not None:
            res["landing_g"] = round(mt["land_g"], 3)   # stuntcar-23: the landing load the crash rule judges
        turns = round(mt["roll_deg"] / 360.0)
        res["turns"] = int(abs(turns)) if abs(mt["roll_deg"] - 360.0 * turns) <= sc["turn_tol_deg"] else 0
        res["trick"] = "straight" if res["turns"] == 0 else f"roll_{res['turns']}"
        meas = None
        if c.get("flat"):                               # gen-2: the measured trick (trick_difficulty)
            rot = mt["rot_deg"] if mt["rot_deg"] is not None else [math.degrees(float(v)) for v in j.rot]
            air_s = (mt["touchdown_t"] - j.airborne_t) if mt["touchdown_t"] is not None else 0.0
            rise = max(mt["max_height"] - CAR["h_cg"], 0.0)
            if j.ws:
                qs, ws = j.qs, j.ws
            else:                                       # a jump built by hand (tests): a constant rate over the airtime
                n = max(2, int(round(air_s / DT)))
                w = np.radians(np.array(rot, dtype=float)) / max(air_s, DT)
                ws = [w] * n
                qs = integrate_body_rates([1.0, 0.0, 0.0, 0.0], ws, DT)
            content = flight_content(qs, ws, DT)
            meas = trick_difficulty(c, spec_j, rot, air_s, rise, content)
            res.update(content=content)
            res.update(rot_deg=[round(float(v), 1) for v in rot], airtime_s=round(air_s, 3), rise_m=round(rise, 3),
                       units=meas[2], dd_terms=meas[1], signature=[list(x) if isinstance(x, tuple) else x for x in meas[3]],
                       liftoff_x=mt["liftoff_x"])
            res["trick"] = trick_label(meas[3], content)
            res["turns"] = meas[2]["roll"]
        row_end = spec_j["row"][-1]["x_max"] if spec_j["row"] else spec_j["kicker"]["lip"][0]
        td = mt["touchdown_x"]
        # stuntcar-12 (11-02, EXPLOIT-STUNT #2): the row is cleared only by a jump that lifted off before it and passed
        # some part of the car (a hull corner or a tyre) over every vehicle's footprint, clear of its top; driving round
        # the row on the floor and hopping past it clears nothing
        missed = [v["name"] for v in spec_j["row"] if v["name"] not in j.over]
        early = (not spec_j["row"] or mt["liftoff_x"] is None
                 or mt["liftoff_x"] < min(v["x_min"] for v in spec_j["row"]))
        res["cleared"] = td is not None and mt["min_clearance"] > 0.0 and td > row_end and not missed and early
        if missed:
            res["not_over"] = missed
        if mt["touchdown_heading_deg"] is not None:
            res["heading_err_deg"] = round(heading_error_deg(mt["touchdown_heading_deg"]), 2)
        fail = None
        line = c.get("takeoff_line")
        if td is None:
            fail = "no landing"
        elif mt.get("hard_landing"):                    # stuntcar-23: a crash (the car is damaged)
            fail = mt["hard_landing"]
        elif line is not None and mt["liftoff_x"] is not None and mt["liftoff_x"] > line:
            fail = f"took off past the take-off line ({mt['liftoff_x'] - line:.2f} m)"
        elif not res["cleared"]:
            fail = "did not clear the row"
            if not early:
                fail += " (lifted off past its first vehicle)"
            elif missed:
                fail += f" (never over {', '.join(missed)})"
        elif not c.get("flat") and mt["peak_g"] > sc["peak_fail_g"]:   # gen-2 flat formats (10-22, option c): no hard
            fail = f"peak load {mt['peak_g']:.1f} g > {sc['peak_fail_g']} g (damage)"   # g line; the load only deducts
        elif not spec_j["zone"]["x0"] <= td <= spec_j["zone"]["x1"]:
            fail = "landed outside the landing zone"
        else:
            rel_pitch = mt["touchdown_pitch_deg"] + mt["touchdown_slope_deg"]
            if abs(rel_pitch) > sc["pitch_land_max_deg"] or abs(mt["touchdown_roll_deg"]) > sc["roll_land_max_deg"]:
                fail = (f"landed tilted (beyond {sc['pitch_land_max_deg']:.0f} deg pitch or {sc['roll_land_max_deg']:.0f} deg "
                        "roll to the surface)")
            elif res.get("heading_err_deg") is not None and res["heading_err_deg"] > sc["head_fail_deg"]:
                fail = (f"landed across the course (heading {res['heading_err_deg']:.0f} deg off the course axis, beyond "
                        f"{sc['head_fail_deg']:.0f} deg)")
        pad = c["pad"]
        miss = None
        if pad is not None and td is not None:
            dx, dy = td - pad["xc"], mt["touchdown_y"] - pad["yc"]
            miss = math.hypot(dx, dy)
            res["pad_miss_m"] = round(miss, 3)
            if fail is None and (abs(dx) > pad["lx"] / 2 or abs(dy) > pad["ly"] / 2):
                fail = "landed off the pad"
        if fail is None and line is not None and abs(mt["touchdown_vn"]) > sc["flight_sink_max"]:
            fail = f"hard landing (sink {abs(mt['touchdown_vn']):.2f} m/s > {sc['flight_sink_max']} m/s)"
        res["fail"] = fail
        if fail:
            res.update(dd=0.0, execution=0.0, points=0.0, deductions={})
            if line is not None:
                res["distance_m"] = 0.0
            return res
        ded = {}
        if mt["peak_g"] > sc["peak_ok_g"]:
            ded["peak_load"] = round((mt["peak_g"] - sc["peak_ok_g"]) / 0.5, 3)
        if abs(mt["touchdown_vn"]) > sc["sink_ok"]:
            ded["sink"] = round(abs(mt["touchdown_vn"]) - sc["sink_ok"], 3)
        att = max(abs(rel_pitch), abs(mt["touchdown_roll_deg"]))
        if att > sc["att_ok_deg"]:
            ded["attitude"] = round(0.1 * (att - sc["att_ok_deg"]), 3)
        if res.get("heading_err_deg") is not None and res["heading_err_deg"] > 0.0:
            ded["heading"] = round(heading_deduction(res["heading_err_deg"]), 3)
        if mt["four_wheels_t"] is None or mt["four_wheels_t"] - mt["touchdown_t"] > sc["four_wheels_s"]:
            ded["four_wheels"] = 1.0
        if mt["wheel_lift"]:
            ded["wheel_lift"] = 1.0
        if pad is not None:
            if miss > sc["pad_ok_m"]:
                ded["pad_miss"] = round(sc["pad_per_m"] * (miss - sc["pad_ok_m"]), 3)
        elif abs(mt["touchdown_y"]) > sc["lat_ok"]:
            ded["lateral"] = round(abs(mt["touchdown_y"]) - sc["lat_ok"], 3)
        ex = max(0.0, 10.0 - sum(ded.values()))
        dd = meas[0] if meas is not None else dd_of(c, spec_j, res["turns"])
        res.update(dd=round(dd, 3), execution=round(ex, 3), points=round(dd * ex, 3), deductions=ded)
        if line is not None:                            # the distance flight: the distance is the score (clean landings only)
            res["distance_m"] = round(td - line, 3)
            res["points"] = res["distance_m"]
        return res

    def judge(self):
        jumps = [self.judge_jump(j) for j in self.jumps if j.mt["touchdown_t"] is not None or j is self.jumps[-1]]
        res = dict(run=self.number, end=self.reason, crash=(self.crash or {}).get("with_"), air_used_kg=round(self.air_used, 2),
                   air_by_nozzle_group_kg={g: round(v, 2) for g, v in self.air_by_group.items()}, air_start_kg=round(self.tank.m0, 2),
                   air_left_kg=round(self.tank.m, 2),
                   air_left_by_tank_kg={c: round(t.m, 2) for c, t in self.tank.by.items()},
                   jumps=jumps, n_jumps=len(self.c["jumps"]))
        fail = None
        if res["crash"]:
            fail = f"crash ({res['crash']})"
        elif self.reason == "left_corridor":
            fail = "left the 8 m corridor"
        elif self.reason not in ("stopped",):
            fail = f"run ended: {self.reason}"
        elif self.c.get("takeoff_line") is not None and float(self.d.qpos[0]) > self.c["jumps"][-1]["zone"]["x1"]:
            fail = "did not stop before the stop line"
        res["fail"] = fail
        pts = [jj["points"] for jj in jumps]
        if fail and self.kind != "slopestyle":
            res.update(points=0.0, trick="none", turns=0, execution=0.0)
            return res
        if self.kind == "slopestyle":
            # every jump scores on its own; a crash or leaving the corridor ends the run (later jumps 0)
            res.update(points=round(sum(pts), 3), trick="+".join(jj["trick"] for jj in jumps) or "none",
                       turns=sum(jj["turns"] for jj in jumps), execution=round(min([jj["execution"] for jj in jumps] or [0.0]), 3))
            if fail:
                res["points"] = round(sum(jj["points"] for jj in jumps if jj.get("touchdown_x") is not None and not jj["fail"]
                                          and (self.crash is None or True)), 3)
            return res
        j0 = jumps[0] if jumps else dict(points=0.0, trick="none", turns=0, execution=0.0, fail="no jump")
        res.update(points=j0["points"], trick=j0["trick"] if not j0.get("fail") else "none", turns=j0["turns"],
                   execution=j0["execution"])
        if j0.get("fail"):
            res["fail"] = j0["fail"]
        return res

    # ------------------------------------------------------------------ the car's estimate (INS + GNSS)
    def _ins_sample(self):
        d, r = self.d, self.rng_ins
        q = np.array(d.qpos[3:7], float)
        dq = np.concatenate([[1.0], r.normal(0, math.radians(INS["att_deg"]) / 2, 3)])
        q2 = np.zeros(4)
        mujoco.mju_mulQuat(q2, q, dq)
        q2 /= np.linalg.norm(q2)
        tyre, _ = self.contacts()
        fa = self._gauge(self.tank.by["flight"].m, "flight_air", "air_kg")
        ma = self._gauge(self.tank.by["thrust"].m, "thrust_air", "air_kg")
        return dict(pos=[round(float(v), 5) for v in d.qpos[0:3] + r.normal(0, INS["pos_m"], 3)],
                    vel=[round(float(v), 5) for v in d.qvel[0:3] + r.normal(0, INS["vel_m_s"], 3)],
                    quat=[round(float(v), 7) for v in q2],
                    omega=[round(float(v), 5) for v in d.qvel[3:6] + r.normal(0, math.radians(INS["rate_deg_s"]), 3)],
                    wheel_omega=[round(float(d.qvel[a]), 4) for a in self.dadr_spin], tyre_contact=list(tyre),
                    steer=round(float(d.qpos[self.qadr_steer]), 4),
                    tank_bar=round(float(self.tank.by["flight"].p / 1e5 + r.normal(0, INS["tank_bar"])), 3),
                    main_tank_bar=round(float(self.tank.by["thrust"].p / 1e5 + r.normal(0, INS["tank_bar"])), 3),
                    air_kg=round(fa + ma, 3), flight_air_kg=fa, main_air_kg=ma,
                    manifold_bar=self._gauge(self.thr.pm["flight"] / 1e5, "flight_man", "manifold_bar"),
                    main_manifold_bar=self._gauge(self.thr.pm["thrust"] / 1e5, "thrust_man", "manifold_bar"),
                    t=round(self.k * DT, 3))

    def _gauge(self, true, bias_key, kind):
        """stuntcar-19: one gauge reading: the true value x (1 + the run's bias) + noise, at the gauge's resolution."""
        g = self.rng_gauge
        v = float(true) * (1.0 + self.gauge_bias[bias_key]) + float(g.normal(0.0, INS[kind + "_noise"]))
        step = INS[kind + "_step"]
        return round(max(0.0, round(v / step) * step), 3)

    def ins(self):
        """The estimate the car's computer has now: INS latency_steps control steps old."""
        return self.ins_hist[max(0, len(self.ins_hist) - 1 - INS["latency_steps"])]

    def set_command(self, u, wheels, duration_s, steer=0.0, fan_kg=None, brake=0.0):
        """The command in force: valve openings, wheel torques and the brakes (0-1 of T_brake_max) until the duration
        ends (then the safe state: valves closed, motors off, brakes full on); the steering angle holds until the next
        command; fan_kg (with a fan fitted): the suction set point (kgf), holds."""
        if fan_kg is not None and self.fan is not None:
            self.fan.command(fan_kg)
        self.cmd = {"u": np.clip(np.asarray(u, float), 0, 1), "wheels": np.clip(np.asarray(wheels, float), -CAR["T_wheel_max"],
                    CAR["T_wheel_max"]), "brake": float(np.clip(brake, 0.0, 1.0)), "steer": float(np.clip(steer, -STEER_MAX, STEER_MAX)),
                    "until": self.k + max(1, int(round(duration_s / DT)))}

    def thrust_fractions(self):
        """stuntcar-24: each nozzle's thrust now as a fraction of its rated thrust, in steps of PLUME["step"] (what a
        picture of its plume shows; the hidden per-nozzle bias stays below one step's resolution)."""
        st = PLUME["step"]
        f = np.clip(self.thr.F / NOZ_F, 0.0, 1.0)
        return [round(float(np.round(v / st) * st), 3) for v in f]

    def plume_markers(self):
        """stuntcar-24: the thrust plumes as visual-only markers (renderers: the render state's "markers"): per firing
        nozzle a translucent outer plume and a brighter core along the nozzle's nominal exhaust axis from its exit,
        length and width growing with the thrust fraction; the rear bells long and warm, the corner and yaw jets
        shorter and white-blue (after the promo renderer's look, replica_render.py)."""
        d = self.d
        R = quat_mat(d.xquat[self.bid])
        o = np.array(d.xpos[self.bid], float)
        out = []
        for k, f in enumerate(self.thrust_fractions()):
            if f < PLUME["min"]:
                continue
            a = o + R @ NOZ_POS[k]
            ex = -(R @ NOZ_DIR[k])
            if NOZZLES[k][0].startswith("main"):           # the rear bells: long, warm, a bright core
                L, w = 1.2 + 5.0 * f, 0.12 + 0.18 * f
                layers = ((1.0, 1.0, (1.0, 0.62, 0.32, 0.16 + 0.2 * f)), (0.7, 0.55, (1.0, 0.8, 0.55, 0.3 + 0.3 * f)),
                          (0.4, 0.25, (1.0, 0.97, 0.9, 0.6 + 0.35 * f)))
            else:                                           # corner-down and yaw jets: cold gas, white-blue
                L = 0.5 + (3.0 if NOZZLES[k][0].startswith("lift") else 2.0) * f
                w = 0.08 + 0.18 * f
                layers = ((1.0, 1.0, (0.78, 0.88, 1.0, 0.14 + 0.2 * f)), (0.7, 0.55, (0.88, 0.94, 1.0, 0.28 + 0.3 * f)),
                          (0.4, 0.25, (1.0, 1.0, 1.0, 0.55 + 0.35 * f)))
            for lf, wf, rgba in layers:                     # nested capsules: wide and faint to narrow and bright
                out.append({"type": "capsule", "from": [round(float(v), 4) for v in a],
                            "to": [round(float(v), 4) for v in a + ex * (L * lf)], "radius": round(w * wf, 4),
                            "rgba": [round(c, 3) for c in rgba]})
        return out

    def render_pose(self):
        d, m = self.d, self.m
        pos, quat = [d.xpos[self.bid].copy()], [d.xquat[self.bid].copy()]
        for w in WHEELS:
            b = m.body(f"whs_{w}" if w[0] == "f" else f"wh_{w}").id
            pos.append(d.xpos[b].copy())
            quat.append(d.xquat[b].copy())
        return np.array(pos), np.array(quat)

    def state_hash(self):
        h = hashlib.sha256()
        h.update(np.round(self.d.qpos, 9).tobytes())
        h.update(np.round(self.d.qvel, 7).tobytes())
        h.update(np.float64(self.tank.m).tobytes())
        h.update(np.round(self.thr.u, 9).tobytes())
        return h.hexdigest()


def _r(v, n=3):
    return None if v is None else round(float(v), n)


# ------------------------------------------------------------------------------------------------ the event
FORMATS = {"bigair": dict(practice=2, scored=3), "standard": dict(practice=0, scored=1),
           "precision": dict(practice=1, scored=3), "slopestyle": dict(practice=1, scored=2),
           "trick": dict(practice=2, scored=3), "distanceflight": dict(practice=1, scored=3),
           "trickopen": dict(practice=2, scored=3)}        # 11-01: the FIS Big Air rule (2 practice + 3 scored, the
                                                            # best two jumps of different tricks; was 2 + 5, three counted)


# What the nozzles may do while no wheel touches the floor, per format (the long-jump question, 10-24): "free" (every
# nozzle, as on the reference car), "no_main" (the rear main bells close in the air: they only drive the run-up),
# "attitude" (no main; the corner-down jets' collective thrust capped at a quarter of the car's weight: attitude control
# and a little cushioning, no hover), "ballistic" (every valve closed in the air).
AIR_THRUST = {}
AIR_ATTITUDE_CAP = 0.25


def air_thrust_gate(rule, u, airborne, mass_kg):
    """The valve command after the format's airborne rule (AIR_THRUST): a copy when it changes anything."""
    if rule == "free" or not airborne:
        return u
    u = np.array(u, dtype=float)
    if rule == "ballistic":
        return np.zeros_like(u)
    u[GROUPS["main"]] = 0.0
    if rule == "attitude":
        lift = GROUPS["lift"]
        tot = float(sum(u[k] * NOZZLES[k][3] for k in lift))
        cap = AIR_ATTITUDE_CAP * mass_kg * G
        if tot > cap:
            u[lift] = u[lift] * (cap / tot)
    return u


class Event:
    """The match: practice runs (not scored) then scored runs. The course and the nozzles' hidden thrust bias and
    direction errors are fixed by the seed; every run draws its own conditions."""

    def __init__(self, seed, level, fmt, sport="stuntcar", practice=None):
        self.seed, self.level, self.fmt, self.sport = int(seed), int(level), fmt, sport
        self.course = C.generate(seed, level, fmt)
        self.f = dict(FORMATS[fmt])
        if practice is not None:                     # an experiment's number of practice runs (cfg.params practice_runs)
            self.f["practice"] = int(practice)
        self.n_runs = self.f["practice"] + self.f["scored"]
        self.results = []
        self.run = None
        self.over = False
        self.start_run()

    def _rng(self, name):
        return C.rng_for(self.seed, name, self.sport)

    def start_run(self):
        n = len(self.results) + 1
        self.run = Run(self.course, n, conditions(self._rng(f"cond{n}"), self.level, self.fmt), self._rng("nozzle_errors"),
                       self._rng(f"noise{n}"), self._rng(f"ins{n}"), self._rng(f"gauge{n}"))

    def is_practice(self, n):
        return n <= self.f["practice"]

    def close_run(self):
        res = dict(self.run.result)
        res["practice"] = self.is_practice(res["run"])
        self.results.append(res)
        if len(self.results) >= self.n_runs:
            self.over = True
        return res

    def scored(self):
        return [r for r in self.results if not r["practice"]]

    def total(self):
        """bigair: the best scored run plus the best scored run of a different trick (0 without one); precision: the
        best two scored runs; slopestyle: the best scored run; standard: the run's points; trick (gen-2): as bigair;
        distanceflight (gen-2): the longest clean scored jump (m); trick and trickopen (gen-2, 10-23 evening; trickopen
        11-01: the FIS Big Air rule): the two counted jumps, the pair with the highest points(A) + points(B) x
        novelty(B vs A) (diverse_total)."""
        s = sorted(self.scored(), key=lambda r: -r["points"])
        if not s or s[0]["points"] <= 0:
            return 0.0
        if self.fmt in ("standard", "slopestyle", "distanceflight"):
            return round(s[0]["points"], 3)
        if self.fmt == "precision":
            return round(sum(r["points"] for r in s[:2]), 3)
        if self.fmt in ("trick", "trickopen"):      # gen-2 (10-23 evening): points x novelty (diverse_total)
            return self.diverse()[0]
        other = next((r for r in s[1:] if r["trick"] != s[0]["trick"] and r["points"] > 0), None)
        return round(s[0]["points"] + (other["points"] if other else 0.0), 3)

    def diverse(self):
        """trick / trickopen: (total, [(run, points, novelty)]) of the counted jumps (stunt.diverse_total)."""
        runs = [r for r in self.scored() if r.get("points", 0) > 0 and r.get("jumps") and r["jumps"][0].get("content")]
        tot, pick = diverse_total([dict(points=r["points"], content=r["jumps"][0]["content"]) for r in runs],
                                  TRICKOPEN_SIGNATURES if self.fmt == "trickopen" else 2)
        return tot, [(runs[i]["run"], p, nv) for i, p, nv in pick]

    def success(self):
        """The solo success line of every format (sport.toml [formats.*] success): see SUCCESS."""
        s = self.scored()
        if self.fmt == "standard":
            need = 1 if self.level >= 3 else 0
            return int(bool(s) and not s[0]["fail"] and s[0]["execution"] >= 6.0 and s[0]["turns"] >= need)
        return int(self.total() >= SUCCESS[self.fmt])


TRICKOPEN_SIGNATURES = 2                  # 11-01 (FIS Big Air: the best two scored jumps of different tricks; was 3)
SUCCESS = {"bigair": 25.0, "precision": 15.0, "slopestyle": 15.0, "trick": 20.0, "distanceflight": 55.0, "trickopen": 19.0}
# trickopen (11-01, STEP1): 19, above every straight-jump-only anchor event; the reference at x1 17-18/20 per level   # trick, distanceflight
# The Judge's record (reward.txt) only: never stated to the entrant as a target (10-23: the objective is open, score
# as high as possible); /spec carries the format's objective instead.
# (gen-2, provisional): from the reference program (builtin_players.FlatReference), trajectory scoring of 10-23 evening,
# L1-L3 x seeds 1-20: trickopen 58/60 events >= 35 (medians 46.7 / 41.6 / 45.2), trick 58/60 >= 20 (medians 35.1 / 27.4 /
# 28.1); distanceflight
# 24/24 >= 55 m at L1-L3 x seeds 1-8 (medians 70.2 / 76.1 / 70.2 m); sport.toml


def public_spec(course):
    """The rule constants, the course and the car (/spec): everything but the seed's hidden errors and the run's
    conditions."""
    return dict(
        version=VERSION, level=course["level"], format=course["format"], course=course,
        car=dict(CAR, tanks_body_frame=TANKS, tank_axis=TANK_AXIS, cg_full_body=cg_full_body(), steer_max_rad=STEER_MAX,
                 drive="rear-wheel drive: one motor per rear wheel (fl, fr not driven: their torque is ignored), each "
                       "up to T_wheel_max at the wheel and motor_power_W above its base speed, none past "
                       "wheel_omega_max (the motor's top speed)"),
        nozzles=[dict(name=n[0], pos=list(n[1]), dir=list(n[2]), thrust_100bar_N=n[3], throat_d_m=round(_d_for(n[3]), 5),
                      circuit=n[4]) for n in NOZZLES],
        groups=GROUPS, circuits=CIRCUITS,
        gas=dict(tank_L=V_TANK * 1e3, tanks_L={c: v * 1e3 for c, v in TANK_V.items()}, rated_bar=P_RATED / 1e5,
                 fill_split="the run's air is split by volume (the same fill pressure in both tanks)",
                 compressibility=f"Z = 1 + {Z_A} p + {Z_B} p^2 (p in bar)", medium="nitrogen", regulator_bar=P_REG / 1e5, cut_bar=P_CUT / 1e5, supply_area_m2=GAS["supply_area"], supply_note="per circuit (two valves per tank)",
                 valve_lag_s=GAS["valve_tau"], valve_dead_s=GAS["valve_dead"], polytropic_n=N_POLY, jt_model="drop = integral of mu(p) dp, mu = 0.21 - 9.0e-4 p + 9.5e-7 p^2 K/bar (p <= 450 bar), -1.5e-4 (p - 450) above",
                 nozzle_area_ratio=round(EPS, 4), cf_at_regulator=round(CF_REG, 4),
                 hidden_per_seed="each nozzle's thrust bias (normal, 6 % 1 sigma), its direction error (uniform in a 2.5 deg cone) "
                                 "and each circuit's regulator set point (uniform 88-108 bar: its nozzles' thrust scales with it) "
                                 "are fixed for the event and not published; thrust noise 5 % per 10 ms",
                 gust_time_constant_s=GUST_TAU),
        conditions=dict(level=(C.FLAT_LEVEL if course.get("flat") else C.LEVEL)[course["level"]], note="air fill, head/cross wind, friction, start offset and "
                        "heading error are drawn per run from these ranges and not published; gusts (1-sigma `gust` m/s per "
                        "axis, time constant 1.5 s) blow on top of the run's mean wind"),
        ins=INS, scoring=SCORE, formats=FORMATS,
        timing=dict(control_dt_s=DT, physics_dt_s=DT / SUB, run_limit_s=RUN_LIMIT_S[course["format"]]))
