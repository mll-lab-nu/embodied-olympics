"""The procedural 1:10 formula body of racing-v4 (sports/racing/assets/formula/gen/cars.py @ 783601eb, formula design only),
the base that full.py warps to full size (display only). Ground coordinates (z = 0 is the road).

Each design returns a dict:
  sdf:    (grid, volume) of the smooth body shell (marching cubes later), or None
  label:  function(C, N) -> material name per face (centroids C, normals N of the shell mesh)
  extra:  {material: [(V, F), ...]} explicit parts (wings, struts, sensors)
  decals: [(centre_guess (3,), outward normal (3,), size, shape)]
  wheel:  kwargs of common.wheel
"""
import numpy as np
from sdf import Grid, catmull, smin, smax, extrude_y, airfoil, rot2, tube, box_mesh, lathe, transform, rot_z, rot_y
from common import XF, XR, YW, RW, ZW, CAM, mirror_half, extrude_z, camera_pod

STEP = 0.0015


def add(extra, parts):
    for k, v in parts.items():
        extra.setdefault(k, []).extend(v)


def wing(x_le, chord, z, span, thick=0.12, aoa=0.12, n=16, camber=0.06):
    P = rot2(airfoil(chord, thick, n, camber), -aoa)
    P[:, 0] += x_le; P[:, 1] += z
    return extrude_y(P, -span, span)


def plate_xz(poly, y, t=0.003):
    return extrude_y(np.asarray(poly), y - t / 2, y + t / 2)


def arch_liner(C, N, r=0.064, zc=0.056, ylo=0.07):
    m = np.zeros(len(C), bool)
    for xw in (XF, XR):
        m |= (np.hypot(C[:, 0] - xw, C[:, 2] - zc) < r + 0.0015) & (np.abs(C[:, 1]) > ylo)
    return m


def formula():
    g = Grid((-0.30, -0.15, 0.0), (0.32, 0.15, 0.2), STEP)
    side = catmull([(0.312, 0.046), (0.30, 0.058), (0.22, 0.074), (0.12, 0.094), (0.08, 0.104), (-0.03, 0.106),
                    (-0.045, 0.150), (-0.08, 0.164), (-0.12, 0.150), (-0.20, 0.105), (-0.255, 0.082), (-0.262, 0.05),
                    (-0.25, 0.036), (-0.25, 0.036), (0.10, 0.036), (0.10, 0.036), (0.24, 0.044)], 6)
    top = catmull(mirror_half([(0.315, 0.0), (0.31, 0.012), (0.24, 0.022), (0.15, 0.034), (0.09, 0.052), (0.0, 0.056),
                               (-0.08, 0.052), (-0.16, 0.038), (-0.23, 0.026), (-0.262, 0.018), (-0.265, 0.0)]), 5)
    front = catmull([(0.06, 0.03), (0.064, 0.09), (0.03, 0.17), (-0.03, 0.17), (-0.064, 0.09), (-0.06, 0.03)], 6)
    mono = smax(smax(g.side(side), g.top(top, mirror=False), 0.012), g.front(front), 0.012)
    pod_top = catmull(mirror_half([(0.08, 0.0), (0.078, 0.09), (0.06, 0.122), (0.0, 0.127), (-0.07, 0.118),
                                   (-0.13, 0.088), (-0.20, 0.05), (-0.21, 0.0)]), 5)
    pod_side = catmull([(0.08, 0.036), (0.08, 0.036), (0.082, 0.078), (0.05, 0.090), (-0.05, 0.088), (-0.15, 0.07),
                        (-0.21, 0.05), (-0.21, 0.036), (-0.21, 0.036)], 6)
    pod = smax(g.side(pod_side), g.top(pod_top, mirror=False), 0.01)
    intake = np.maximum(g.ellipsoid((0.084, 0.0, 0.064), (0.014, 0.112, 0.018)), 0.066 - np.abs(g.Y))
    pod = smax(pod, -intake, 0.003)
    body = smin(mono, pod, 0.016)
    body = smax(body, -g.ellipsoid((0.022, 0.0, 0.114), (0.062, 0.034, 0.03)), 0.006)       # cockpit
    body = smax(body, -g.ellipsoid((-0.036, 0.0, 0.146), (0.008, 0.016, 0.012)), 0.003)      # airbox intake
    floor = g.box((-0.215, -0.125, 0.030), (0.10, 0.125, 0.037), 0.002)
    body = smin(body, floor, 0.004)
    body = smin(body, g.box((-0.282, -0.022, 0.04), (-0.24, 0.022, 0.07), 0.006), 0.01)       # gearbox / crash box

    def label(C, N):
        x, y, z = C.T; ay = np.abs(y)
        lab = np.full(len(C), 'paint', dtype=object)
        lab[z < 0.039] = 'carbon'
        lab[(np.hypot((x - 0.022) / 0.062, (y) / 0.034) < 1.02) & (z < 0.104)] = 'black'
        lab[(N[:, 0] > 0.3) & (np.hypot((y) / 0.018, (z - 0.146) / 0.014) < 1.0) & (x < 0.0)] = 'black'
        lab[(x > 0.06) & (x < 0.09) & (ay > 0.065) & (z < 0.084) & (z > 0.044) & (N[:, 0] > -0.2)] = 'black'
        lab[(N[:, 2] > 0.3) & (ay < 0.012) & (x > 0.12)] = 'accent'
        lab[(N[:, 2] > 0.3) & (ay < 0.010) & (x < -0.06)] = 'accent'
        lab[(x > 0.285)] = 'accent'
        return lab

    extra = {}
    # front wing: main plane + flap, endplates, nose pylons
    add(extra, {'carbon': [wing(0.312, 0.048, 0.022, 0.165, thick=0.10, aoa=0.05)]})
    add(extra, {'paint': [wing(0.272, 0.028, 0.038, 0.160, thick=0.10, aoa=0.30)]})
    for s in (1, -1):
        add(extra, {'carbon': [plate_xz([(0.316, 0.014), (0.316, 0.058), (0.24, 0.058), (0.236, 0.014)], s * 0.166)]})
        add(extra, {'carbon': [plate_xz([(0.30, 0.025), (0.29, 0.05), (0.27, 0.05), (0.272, 0.025)], s * 0.012)]})
    # rear wing: main + flap, endplates, centre pylon, beam wing
    add(extra, {'paint': [wing(-0.232, 0.050, 0.150, 0.118, aoa=0.18)]})
    add(extra, {'carbon': [wing(-0.268, 0.030, 0.170, 0.118, aoa=0.45)]})
    add(extra, {'carbon': [wing(-0.236, 0.034, 0.088, 0.075, aoa=0.10)]})
    for s in (1, -1):
        add(extra, {'carbon': [plate_xz([(-0.222, 0.08), (-0.222, 0.192), (-0.305, 0.192), (-0.305, 0.08)], s * 0.1195)]})
    add(extra, {'carbon': [plate_xz([(-0.25, 0.07), (-0.245, 0.15), (-0.262, 0.15), (-0.27, 0.07)], 0.0, 0.004)]})
    # suspension wishbones and push rods (to the rest wheel centres)
    tubes = []
    for xw, xb in ((XF, 0.20), (XR, -0.19)):
        for s in (1, -1):
            for zb, zw in ((0.075, 0.068), (0.045, 0.034)):
                for dx in (-0.035, 0.035):
                    tubes.append(tube([(xb + dx, s * (0.045 if xw > 0 else 0.10), zb), (xw, s * 0.112, zw)], 0.0028, 8))
            tubes.append(tube([(xb, s * 0.05, 0.095), (xw, s * 0.108, 0.04)], 0.0028, 8))
    add(extra, {'carbon': tubes})
    # halo
    hoop = []
    for s in (1, -1):
        a = np.linspace(0, np.pi / 2, 14)
        hoop.append(np.c_[0.065 - 0.075 * (1 - np.cos(a)), s * 0.036 * np.sin(a), np.full_like(a, 0.132)])
    arc = np.vstack([hoop[1][::-1], hoop[0][1:]])
    legs = [tube([(-0.012, s * 0.036, 0.132), (-0.02, s * 0.040, 0.104)], 0.0035, 10) for s in (1, -1)]
    add(extra, {'black': [tube(arc, 0.0035, 10), tube([(0.075, 0, 0.104), (0.065, 0, 0.132)], 0.0035, 10)] + legs})
    add(extra, camera_pod(0.071))
    decals = [((0.21, 0.0, 0.085), (0, 0, 1), 0.040, 'roundel')] + \
             [((-0.06, s * 0.13, 0.072), (0, s, 0.3), 0.034, 'roundel') for s in (1, -1)]
    return dict(sdf=(g, body), label=label, extra=extra, decals=decals,
                wheel=dict(kind='slick', spokes=7, rim_r=0.031, width=0.058), rim='.10 .10 .11 1', name='formula')


DESIGNS = {'formula': formula}
