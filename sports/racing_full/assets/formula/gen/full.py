"""Full-size formula car meshes for racing_full: python full.py <out dir> [--hi]

The user chose the formula look for the 1:10 cars (racing-v4, 783601eb). This rebuilds the same procedural body
(cars.formula, without the 1:10 camera strut) and warps it to the proportions of a Super Formula SF23 / A2RL EAV24:
  length 5.233 m, width 1.91 m, height about 0.96 m, wheelbase 3.115 m (Dallara SF19/SF23 published dimensions),
  tyres 270/620R13 front and 360/620R13 rear (radius 0.31 m), front track 1.60 m, rear 1.55 m (est.).
x is mapped by a monotone cubic through the axles (1:10 rear axle -> -lr, front axle -> +lf of the racing_full car,
the wing tips -> the SF23 overhangs), y and z are scaled. A sensor crown (LiDAR puck and camera pod, as on the EAV24
roll hoop) is added. Output frame = the racing_full car body frame: origin at the centre of gravity, z up, ground at
z = -H_CG. Wheels: separate front / rear sets in their spin frame (axis y, outer face +y).

Writes <out>/formula_full_lo.npz (MuJoCo, committed) and with --hi formula_full_hi.npz (Blender, not committed).
"""
import json
import os
import sys
import tempfile

import numpy as np
from scipy.interpolate import PchipInterpolator

import build
import cars
from common import H_CHASSIS, wheel
from sdf import vertex_normals, lathe, box_mesh, transform, rot_z

# racing_full car (sports/racing_full/car.py PARAMS; keep in sync)
WHEELBASE, W_FRONT, H_CG, R_WHEEL = 3.115, 0.45, 0.30, 0.31
LF, LR = WHEELBASE * (1 - W_FRONT), WHEELBASE * W_FRONT
TRACK_F, TRACK_R = 1.60, 1.55
TYRE_W_F, TYRE_W_R = 0.27, 0.36
OVERHANG_F, OVERHANG_R = 1.22, 0.90            # 5.233 m - 3.115 m split front / rear (est.)
SY, SZ = 5.85, 6.0                             # 1:10 -> full: width (0.33 -> 1.93 m), height (0.164 -> 0.98 m)

XMAP = PchipInterpolator([-0.40, -0.305, cars.XR, cars.XF, 0.316, 0.42],
                         [-LR - OVERHANG_R - 0.62, -LR - OVERHANG_R, -LR, LF, LF + OVERHANG_F, LF + OVERHANG_F + 0.85])


def warp(V):
    V = np.asarray(V, float)
    zg = V[:, 2] + H_CHASSIS                   # 1:10 ground height
    return np.c_[XMAP(V[:, 0]), SY * V[:, 1], SZ * zg - H_CG]


def warp_wheel(V, front):
    V = np.asarray(V, float)
    kr = R_WHEEL / 0.05
    kw = (TYRE_W_F if front else TYRE_W_R) / 0.058
    return np.c_[kr * V[:, 0], kw * V[:, 1], kr * V[:, 2]]


def sensor_crown():
    """EAV24-style sensors on top of the roll hoop: a camera pod and a LiDAR puck (est. positions)."""
    zg = lambda z: z - H_CG
    V, F = _cyl(0.075, 0.09)
    V = V[:, [0, 2, 1]] + [-0.46, 0.0, zg(1.06)]      # lathe axis y -> z (swap flips the winding)
    parts = {'black': [box_mesh((-0.62, -0.17, zg(0.98)), (-0.30, 0.17, zg(1.06)))], 'lidar': [(V, F[:, ::-1])]}
    lens = []
    for y in (-0.11, 0.0, 0.11):                     # three forward cameras in the pod's face
        V, F = lathe([(0.0, 0.0), (0.022, 0.0), (0.022, 0.012), (0.0, 0.012)], n=20)
        lens.append((transform(V, rot_z(-np.pi / 2), (-0.30, y, zg(1.02))), F))
    parts['lens'] = lens
    return parts


def _cyl(r, h, n=32):
    return lathe([(0.0, 0.0), (r, 0.0), (r, h), (0.0, h)], n=n)


def main(out, hi=False):
    os.makedirs(out, exist_ok=True)
    cars.camera_pod = lambda *a, **k: {}       # no 1:10 camera strut on the full-size car
    with tempfile.TemporaryDirectory() as tmp:
        build.build('formula', tmp)
        for tag in (('lo', 'hi') if hi else ('lo',)):
            z = dict(np.load(f'{tmp}/formula_{tag}.npz'))
            meta = json.loads(str(z['meta']))
            outz, mats = {}, []
            i = 0
            for k, m in enumerate(z['body_mats']):
                V = warp(z[f'body_{k}_V']); F = z[f'body_{k}_F']
                outz[f'body_{i}_V'] = V.astype(np.float32); outz[f'body_{i}_F'] = F
                outz[f'body_{i}_N'] = vertex_normals(V, F).astype(np.float32)
                outz[f'body_{i}_UV'] = z[f'body_{k}_UV']
                mats.append(str(m)); i += 1
            for m, lst in sensor_crown().items():
                for V, F in lst:
                    V = np.asarray(V, float)
                    outz[f'body_{i}_V'] = V.astype(np.float32); outz[f'body_{i}_F'] = np.asarray(F, np.int32)
                    outz[f'body_{i}_N'] = vertex_normals(V, np.asarray(F)).astype(np.float32)
                    outz[f'body_{i}_UV'] = np.zeros((0, 2), np.float32)
                    mats.append(m); i += 1
            wm = {'f': [], 'r': []}
            for ax in ('f', 'r'):
                for k, m in enumerate(z['wheel_mats']):
                    V = warp_wheel(z[f'wheel_{k}_V'], ax == 'f'); F = z[f'wheel_{k}_F']
                    outz[f'wheel_{ax}_{k}_V'] = V.astype(np.float32); outz[f'wheel_{ax}_{k}_F'] = F
                    outz[f'wheel_{ax}_{k}_N'] = vertex_normals(V, F).astype(np.float32)
                    wm[ax].append(str(m))
            outz['body_mats'] = np.array(mats)
            outz['wheel_f_mats'] = np.array(wm['f']); outz['wheel_r_mats'] = np.array(wm['r'])
            meta.update(name='formula_full', frame='racing_full body frame (origin at the CoG, ground z = -H_CG)',
                        h_cg=H_CG, lf=LF, lr=LR, track_f=TRACK_F, track_r=TRACK_R, r_wheel=R_WHEEL,
                        tyre_w_f=TYRE_W_F, tyre_w_r=TYRE_W_R,
                        tris=int(sum(len(outz[f'body_{j}_F']) for j in range(i))))
            outz['meta'] = np.array(json.dumps(meta))
            np.savez_compressed(f'{out}/formula_full_{tag}.npz', **outz)
            allv = np.vstack([outz[f'body_{j}_V'] for j in range(i)])
            print(tag, 'body tris', meta['tris'], 'extent x %.3f..%.3f y %.3f..%.3f z(ground) %.3f..%.3f' % (
                allv[:, 0].min(), allv[:, 0].max(), allv[:, 1].min(), allv[:, 1].max(),
                allv[:, 2].min() + H_CG, allv[:, 2].max() + H_CG), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], hi='--hi' in sys.argv)
