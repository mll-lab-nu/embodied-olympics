"""Build the candidate car meshes: python build.py <out dir> [design ...]

Writes <out>/<design>.npz with the parts in the racing-v4 chassis frame (z = ground height - H_CHASSIS):
  body_<i>_V / _F / _N / _UV (UV empty unless a decal), body_mats (material per part), wheel_<i>_* likewise,
  and <design>_lo.npz the same with the shell decimated for MuJoCo. Number textures in <out>/tex/.
"""
import json
import sys
import time

import numpy as np

from sdf import mesh_from_sdf, vertex_normals, face_normals
from common import H_CHASSIS, wheel, number_texture
import cars

NUMBERS = {'A': '7', 'B': '23', 'C': '44', 'D': '88', 'E': '5', 'F': '61', 'G': '12'}   # G: race7 (racing-full-5.6)


def decal_patch(g, vol, guess, nrm, size, shape):
    c = g.project(vol, np.array([guess], float), 10)[0]
    n = g.grad(vol, np.array([c]))[0]
    if np.dot(n, nrm) < 0: n = -n
    up = np.array([1.0, 0, 0]) if abs(n[2]) > 0.7 else np.array([0, 0, 1.0])
    up = up - n * (up @ n); up /= np.linalg.norm(up)
    right = np.cross(-n, up)
    if shape == 'roundel':
        R, S = 7, 40
        pts, uv = [np.zeros(2)], [(0.5, 0.5)]
        for i in range(1, R + 1):
            for k in range(S):
                a = 2 * np.pi * k / S; q = np.array([np.cos(a), np.sin(a)]) * i / R
                pts.append(q); uv.append((0.5 + 0.5 * q[0], 0.5 + 0.5 * q[1]))
        F = [(0, 1 + (k + 1) % S, 1 + k) for k in range(S)]
        for i in range(1, R):
            for k in range(S):
                a, b = 1 + (i - 1) * S + k, 1 + (i - 1) * S + (k + 1) % S
                F += [(a, b, b + S), (a, b + S, a + S)]
        F = np.array(F)[:, ::-1]
        pts = np.array(pts) * size / 2
    else:
        nx, ny = 10, 10
        u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), indexing='ij')
        pts = np.c_[(u.ravel() - 0.5) * size * 1.25, (v.ravel() - 0.5) * size]
        uv = np.c_[u.ravel(), v.ravel()]
        F = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                a = i * ny + j
                F += [(a, a + ny, a + ny + 1), (a, a + ny + 1, a + 1)]
        F = np.array(F)
    P = c + pts[:, :1] * right + pts[:, 1:] * up
    P = g.project(vol, P, 8)
    Nn = g.grad(vol, P)
    Nn = np.where((Nn @ n)[:, None] < 0, -Nn, Nn)
    P = P + 0.0011 * Nn
    # orientation: face normals should point outward
    fn = face_normals(P, F)
    if np.mean(fn @ n) < 0: F = F[:, ::-1]
    return P, F, np.asarray(uv, float)


def build(name, out, step=None):
    t0 = time.time()
    res = {}
    for tag, st in (('hi', 0.0015), ('lo', 0.003)):
        cars.STEP = st
        d = cars.DESIGNS[name]()
        g, vol = d['sdf']
        V, F = mesh_from_sdf(g, vol)
        C = V[F].mean(1); N = face_normals(V, F)
        lab = d['label'](C, N)
        parts = []
        for m in sorted(set(lab)):
            Fm = F[lab == m]
            used, inv = np.unique(Fm, return_inverse=True)
            Vm = V[used]; Fm2 = inv.reshape(-1, 3)
            if tag == 'lo' and len(Fm2) > 400:
                import fast_simplification
                Vm, Fm2 = fast_simplification.simplify(Vm.astype(np.float32), Fm2.astype(np.int32), 0.8)
                Vm = np.asarray(Vm, float); Fm2 = np.asarray(Fm2, np.int64)
            parts.append((m, Vm, Fm2, None))
        for m, lst in d['extra'].items():
            for Vx, Fx in lst:
                parts.append((m, np.asarray(Vx, float), np.asarray(Fx), None))
        for i, (guess, nrm, size, shape) in enumerate(d['decals']):
            P, Fd, uv = decal_patch(g, vol, guess, np.array(nrm, float) / np.linalg.norm(nrm), size, shape)
            parts.append(('decal_' + shape, P, Fd, uv))
        res[tag] = parts
    wparts = []
    for m, lst in wheel(**d['wheel']).items():
        for Vx, Fx in lst:
            wparts.append((m, np.asarray(Vx, float), np.asarray(Fx), None))
    for tag, parts in res.items():
        z = {}
        mats = []
        for i, (m, V, F, uv) in enumerate(parts):
            V = V.copy(); V[:, 2] -= H_CHASSIS
            z[f'body_{i}_V'] = V.astype(np.float32); z[f'body_{i}_F'] = F.astype(np.int32)
            z[f'body_{i}_N'] = vertex_normals(V, F).astype(np.float32)
            z[f'body_{i}_UV'] = (uv if uv is not None else np.zeros((0, 2))).astype(np.float32)
            mats.append(m)
        wm = []
        for i, (m, V, F, uv) in enumerate(wparts):
            z[f'wheel_{i}_V'] = V.astype(np.float32); z[f'wheel_{i}_F'] = F.astype(np.int32)
            z[f'wheel_{i}_N'] = vertex_normals(V, F).astype(np.float32)
            wm.append(m)
        z['body_mats'] = np.array(mats); z['wheel_mats'] = np.array(wm)
        z['meta'] = np.array(json.dumps(dict(name=name, rim=d['rim'], wheel=d['wheel'],
                                             tris=int(sum(len(p[2]) for p in parts)),
                                             wheel_tris=int(sum(len(p[2]) for p in wparts)))))
        np.savez_compressed(f'{out}/{name}_{tag}.npz', **z)
    print(name, 'tris hi/lo', [sum(len(p[2]) for p in res[t]) for t in ('hi', 'lo')], 'wheel', sum(len(p[2]) for p in wparts),
          f'{time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    import os
    out = sys.argv[1]; os.makedirs(out + '/tex', exist_ok=True)
    for seat, num in NUMBERS.items():
        number_texture(num, f'{out}/tex/roundel_{seat}.png', 'roundel', ring=(20, 20, 22))
        number_texture(num, f'{out}/tex/plate_{seat}.png', 'plate', ring=(20, 20, 22))
    for name in (sys.argv[2:] or list(cars.DESIGNS)):
        build(name, out)
