"""Shared dimensions and parts (racing-v4 car: wheelbase .335, track .27, wheel radius .05, H_CHASSIS .0792)."""
import numpy as np
from sdf import (lathe, box_mesh, transform, rot_y, rot_z, merge, extrude_y, catmull, tube)

XF, XR, YW, RW, ZW = 0.168, -0.167, 0.135, 0.05, 0.05
H_CHASSIS = 0.0792107023411371
CAM = (0.25, 0.0, 0.22)          # the agent's front camera (recommended: 0.22 m, 10 deg down, no mast)


def mirror_half(half):
    """half: points from the front centre (y=0) round the +y side to the rear centre (y=0) -> full closed polygon."""
    H = np.asarray(half, float)
    M = H[::-1].copy(); M[:, 1] *= -1
    return np.vstack([H, M[1:-1]])


def extrude_z(prof_xy, z0, z1):
    V, F = extrude_y(prof_xy, z0, z1)
    return V[:, [0, 2, 1]], F[:, ::-1]


def camera_pod(base_z, x_mast=0.229, lean=0.0):
    """RealSense-sized box (90 x 25 x 25 mm) with the lens at the agent camera, on a thin aero mast down to base_z."""
    parts = {}
    cx, cy, cz = CAM
    parts['paint'] = [box_mesh((cx - 0.026, -0.030, cz - 0.0105), (cx - 0.002, 0.030, cz + 0.0105))]   # small camera, body colour
    lens = []
    for y in (-0.016, 0.016):
        V, F = lathe([(0.0, 0.0), (0.0045, 0.0), (0.0045, 0.003), (0.0, 0.003)], n=16)
        lens.append(transform(V, rot_z(-np.pi / 2), (cx - 0.003, y, cz)) if True else None)
        lens[-1] = (lens[-1], F)
    parts['lens'] = lens
    if base_z < cz - 0.02:
        prof = np.array([(0.007, 0), (0.002, 0.0018), (-0.007, 0.001), (-0.007, -0.001), (0.002, -0.0018)])   # slim strut
        V, F = extrude_z(prof, base_z - 0.004, cz - 0.012)
        V[:, 0] += x_mast + lean * (V[:, 2] - base_z)
        parts.setdefault('paint', []).append((V, F))
    return parts


def wheel(kind='slick', spokes=10, rim_r=0.035, width=0.044):
    """Wheel in its spin frame (axis y, outer face +y). Returns {material: [(V, F)]}."""
    hw = width / 2
    if kind == 'rally':
        prof = [(rim_r + 0.001, hw - 0.001), (rim_r + 0.006, hw + 0.001), (0.046, hw), (0.0495, hw - 0.006),
                (0.05, 0.0), (0.0495, -hw + 0.006), (0.046, -hw), (rim_r + 0.006, -hw - 0.001), (rim_r + 0.001, -hw + 0.001)]
    else:
        prof = [(rim_r + 0.001, hw - 0.001), (rim_r + 0.006, hw + 0.0005), (0.0465, hw), (0.0494, hw - 0.004),
                (0.05, hw - 0.009), (0.05, 0.0), (0.05, -hw + 0.009), (0.0494, -hw + 0.004), (0.0465, -hw),
                (rim_r + 0.006, -hw - 0.0005), (rim_r + 0.001, -hw + 0.001)]
    tyre = lathe(prof, n=72)
    barrel = lathe([(rim_r + 0.0015, hw + 0.0005), (rim_r - 0.001, hw + 0.0005), (rim_r - 0.002, hw - 0.002),
                    (rim_r - 0.002, -hw + 0.002), (rim_r + 0.0005, -hw)], n=60)
    rim = [barrel]
    dish = hw - 0.004
    for k in range(spokes):
        a = 2 * np.pi * k / spokes
        V, F = box_mesh((0.008, dish - 0.006, -0.0026), (rim_r - 0.0015, dish, 0.0026))
        V[:, 1] += (V[:, 0] - 0.008) / (rim_r - 0.0095) * 0.004        # dished spokes
        rim.append((transform(V, rot_y(a)), F))
    rim.append(lathe([(0.0, dish + 0.001), (0.011, dish + 0.001), (0.012, dish - 0.006), (0.012, -0.01)], n=24))
    disc = [lathe([(0.012, -0.004), (0.029, -0.004), (0.029, -0.008), (0.012, -0.008)], n=40),
            lathe([(0.0, dish + 0.003), (0.0045, dish + 0.003), (0.0045, dish), (0.0, dish)], n=6)]
    return {'tyre_' + ('tread' if kind == 'rally' else 'slick'): [tyre], 'rim': rim, 'metal': disc}


def number_texture(num, path, shape='roundel', bg=(255, 255, 255), fg=(15, 15, 18), ring=None, size=256):
    from PIL import Image, ImageDraw, ImageFont
    W = int(size * 1.25) if shape == 'plate' else size
    im = Image.new('RGB', (W, size), bg)
    d = ImageDraw.Draw(im)
    if ring is not None:
        d.ellipse((4, 4, size - 4, size - 4), outline=ring, width=14) if shape == 'roundel' else \
            d.rectangle((3, 3, W - 3, size - 3), outline=ring, width=12)
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', int(size * (0.62 if len(num) < 2 else 0.5)))
    bb = d.textbbox((0, 0), num, font=f)
    d.text(((W - (bb[2] - bb[0])) / 2 - bb[0], (size - (bb[3] - bb[1])) / 2 - bb[1]), num, fill=fg, font=f)
    im.save(path)
