"""Showcase path-traced variant, step 2 (runs in rcb-showcase-blender, GPU): build the exported scene in Blender and
path-trace every frame with Cycles.

    blender -b --factory-startup -P cycles_render.py -- <export dir> <out dir> [--size 1920x1080] [--samples 64]
                 [--engine CYCLES|BLENDER_EEVEE_NEXT] [--frames a:b] [--device OPTIX|CUDA|CPU]
                 [--sky FILE.hdr [--sky-strength 1] [--sky-rotation DEG] [--sky-visible 1|0] [--lights-gain 1]]
                 [--fade R0,R1 [--centre X,Y]] [--exposure EV] [--dof F-STOP]

Geometry, poses and camera are taken verbatim from export_scene.py (the MuJoCo model's own meshes and the broadcast
camera, vertical field of view = the model's fovy); only the light transport differs from the MuJoCo rasterizer.
Frames are written as PNG (out/frame_00000.png ...); timings in out/blender_report.json.

Spectator-only options (renderers/sky, tools/teaser.py; all off by default, so the default output is unchanged):
  --sky FILE.hdr     an equirectangular HDR panorama as the world (lighting and reflections); --sky-strength scales
                     it, --sky-rotation turns it about +z (the sun's azimuth); --sky-visible 1 shows it to the camera
                     above the horizon (below the horizon the camera sees the sky's own horizon colour, never a
                     mirrored sky or a ground), 0 keeps the plain gradient backdrop for camera rays (studio panoramas
                     show equipment: decor); --lights-gain scales the scene's own lights (the sky lights the scene too)
  --fade R0,R1       ground planes fade out between R0 and R1 metres (horizontal) from the field centre (--centre X,Y,
                     default the mean of the non-plane geoms): to the sky behind them, or to the backdrop's horizon
                     colour without a sky. No stage edge, no horizon line
  --exposure EV      AgX exposure (default 0)
  --dof F-STOP       depth of field, focused at the camera's look-at distance (0 = off)
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
opt = dict(size="1920x1080", samples="64", engine="CYCLES", frames="", device="OPTIX", sky="", sky_strength="1",
           sky_rotation="0", sky_visible="1", lights_gain="1", fade="", centre="", exposure="0", dof="0")
for i in range(2, len(argv) - 1, 2):
    opt[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
W, H = (int(x) for x in opt["size"].split("x"))
os.makedirs(out, exist_ok=True)
t_setup = time.time()
S = json.load(open(os.path.join(src, "scene.json")))
M = np.load(os.path.join(src, "meshes.npz"))
P = np.load(os.path.join(src, "poses.npz"))
UV = np.load(os.path.join(src, "uvs.npz")) if os.path.exists(os.path.join(src, "uvs.npz")) else {}   # mesh UVs

bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
scn.render.resolution_x, scn.render.resolution_y, scn.render.resolution_percentage = W, H, 100
scn.render.image_settings.file_format = "PNG"
scn.view_settings.view_transform = "AgX"
scn.view_settings.look = "AgX - Medium High Contrast"
scn.view_settings.exposure = float(opt["exposure"])
scn.render.engine = opt["engine"]
if opt["engine"] == "CYCLES":
    cp = bpy.context.preferences.addons["cycles"].preferences
    dev = opt["device"]
    if dev != "CPU":
        cp.compute_device_type = dev
        cp.get_devices()
        for dv in cp.devices:
            dv.use = dv.type == dev
        scn.cycles.device = "GPU"
    scn.cycles.samples = int(opt["samples"])
    scn.cycles.use_denoising = True
    scn.cycles.denoiser = "OPENIMAGEDENOISE"           # (the OptiX denoiser fails to load in the container)
    scn.cycles.denoising_use_gpu = dev != "CPU"
    scn.cycles.max_bounces = 6
    scn.cycles.use_adaptive_sampling = True
    scn.render.use_persistent_data = True


def lin(c):
    """MuJoCo colours are display (sRGB) values; Blender's base colours are linear."""
    return [((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c[:3]]


# ---------------------------------------------------------------------------------------------- world
world = bpy.data.worlds.new("sky")
scn.world = world
world.use_nodes = True
nt = world.node_tree
bg = nt.nodes["Background"]
sky = S.get("sky") or dict(top=[0.3, 0.35, 0.45], horizon=[0.55, 0.6, 0.7])
tc = nt.nodes.new("ShaderNodeTexCoord")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
ramp = nt.nodes.new("ShaderNodeValToRGB")
nt.links.new(tc.outputs["Generated"], sep.inputs[0])
nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.5, 1.0
ramp.color_ramp.elements[0].color = lin(sky["horizon"]) + [1]
ramp.color_ramp.elements[1].color = lin(sky["top"]) + [1]
nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
bg.inputs["Strength"].default_value = 0.5
HORIZON = lin(sky["horizon"])                              # what faded ground planes turn into (no sky)
if opt["sky"]:
    # HDR sky: the panorama lights the scene (every non-camera ray); camera rays see it above the horizon
    # (--sky-visible 1) with the sky's own horizon colour below it, or the plain gradient backdrop (0).
    img = bpy.data.images.load(opt["sky"])
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(img.size[1], img.size[0], 4)            # row 0 = the bottom of the panorama
    hy = img.size[1] // 2
    HZ = px[hy + max(1, img.size[1] // 200): hy + max(2, img.size[1] // 40), :, :3].mean(axis=(0, 1)).tolist()
    del px
    s_strength = float(opt["sky_strength"])
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = img
    env.interpolation = "Cubic"
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(opt["sky_rotation"])))
    tc2 = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc2.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    bg_l = nt.nodes.new("ShaderNodeBackground")            # lighting: the full panorama
    bg_l.inputs["Strength"].default_value = s_strength
    nt.links.new(env.outputs["Color"], bg_l.inputs["Color"])
    if opt["sky_visible"] == "1":
        # camera: the panorama above the horizon, its horizon colour below (blended over 0.03 rad)
        sep2 = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc2.outputs["Generated"], sep2.inputs[0])
        below = nt.nodes.new("ShaderNodeMapRange")
        below.interpolation_type = "SMOOTHSTEP"
        below.inputs["From Min"].default_value, below.inputs["From Max"].default_value = 0.0, -0.03
        nt.links.new(sep2.outputs["Z"], below.inputs["Value"])
        hz_mix = nt.nodes.new("ShaderNodeMix")
        hz_mix.data_type = "RGBA"
        nt.links.new(below.outputs["Result"], hz_mix.inputs["Factor"])
        nt.links.new(env.outputs["Color"], hz_mix.inputs["A"])
        hz_mix.inputs["B"].default_value = HZ + [1]
        bg_c = nt.nodes.new("ShaderNodeBackground")
        bg_c.inputs["Strength"].default_value = s_strength
        nt.links.new(hz_mix.outputs["Result"], bg_c.inputs["Color"])
        HORIZON = [c * s_strength for c in HZ]
    else:
        bg_c = bg                                          # the plain gradient backdrop
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_w = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_w.inputs["Fac"])
    nt.links.new(bg_l.outputs["Background"], mix_w.inputs[1])
    nt.links.new(bg_c.outputs["Background"], mix_w.inputs[2])
    nt.links.new(mix_w.outputs["Shader"], nt.nodes["World Output"].inputs["Surface"])

# ---------------------------------------------------------------------------------------------- materials
mats = {}


def material(gd):
    mt, rgba = gd["mat"], gd["rgba"]
    key = (tuple(round(x, 4) for x in rgba), mt["tex"], round(mt["specular"], 3), round(mt["shininess"], 3),
           round(mt.get("emission", 0), 3),
           round(mt["reflectance"], 3), tuple(mt["texrepeat"]))
    if key in mats:
        return mats[key]
    m = bpy.data.materials.new(f"m{len(mats)}")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = lin(rgba) + [1]
    b.inputs["Roughness"].default_value = max(0.08, 0.85 - 0.75 * mt["shininess"] - 0.6 * mt["reflectance"])
    b.inputs["Specular IOR Level"].default_value = min(1.0, 0.25 + 0.6 * mt["specular"])
    if mt.get("emission", 0) > 0:                          # LED boards, lamps (decor)
        b.inputs["Emission Color"].default_value = lin(rgba) + [1]
        b.inputs["Emission Strength"].default_value = 4.0 * mt["emission"]
    if rgba[3] < 0.999:
        b.inputs["Alpha"].default_value = rgba[3]
        m.blend_method = "BLEND"
    if mt["tex"]:
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(os.path.join(src, mt["tex"]))
        mix = m.node_tree.nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["A"].default_value = [1, 1, 1, 1] if all(abs(x - 1) < 1e-3 for x in rgba[:3]) else lin(rgba) + [1]
        m.node_tree.links.new(tex.outputs["Color"], mix.inputs["B"])
        m.node_tree.links.new(mix.outputs["Result"], b.inputs["Base Color"])
    mats[key] = m
    return m


# ---------------------------------------------------------------------------------------------- ground fade
FADE = [float(x) for x in opt["fade"].split(",")] if opt["fade"] else None
_nonplane = [i for i, gd in enumerate(S["geoms"]) if gd["type"] != 0]
CENTRE = np.mean(P["pos"][0][_nonplane], axis=0) if _nonplane else np.zeros(3)
if opt["centre"]:
    CENTRE = np.array([float(x) for x in opt["centre"].split(",")][:2] + [0.0])


def fade_material(gd):
    """The plane's material, mixed by smoothstep(R0, R1, horizontal distance from the field centre) into what lies
    behind it: the sky (a transparent BSDF; camera rays then see the sky's horizon) or, without a sky, the backdrop's
    horizon colour (as emission, so it matches the background exactly)."""
    base = material(gd).copy()
    t = base.node_tree
    bsdf = t.nodes["Principled BSDF"]
    geo = t.nodes.new("ShaderNodeNewGeometry")
    sub = t.nodes.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = (float(CENTRE[0]), float(CENTRE[1]), 0.0)
    mul = t.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = (1, 1, 0)
    ln = t.nodes.new("ShaderNodeVectorMath")
    ln.operation = "LENGTH"
    mr = t.nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHSTEP"
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = FADE[0], FADE[1]
    if opt["sky"] and opt["sky_visible"] == "1":
        far = t.nodes.new("ShaderNodeBsdfTransparent")
        far_out = far.outputs["BSDF"]
    else:
        far = t.nodes.new("ShaderNodeEmission")
        far.inputs["Color"].default_value = list(HORIZON[:3]) + [1]
        far.inputs["Strength"].default_value = 1.0 if opt["sky"] else bg.inputs["Strength"].default_value
        far_out = far.outputs["Emission"]
    mix = t.nodes.new("ShaderNodeMixShader")
    t.links.new(geo.outputs["Position"], sub.inputs[0])
    t.links.new(sub.outputs[0], mul.inputs[0])
    t.links.new(mul.outputs[0], ln.inputs[0])
    t.links.new(ln.outputs["Value"], mr.inputs["Value"])
    t.links.new(mr.outputs["Result"], mix.inputs["Fac"])
    t.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    t.links.new(far_out, mix.inputs[2])
    t.links.new(mix.outputs["Shader"], t.nodes["Material Output"].inputs["Surface"])
    return base


# ---------------------------------------------------------------------------------------------- objects
objs = []
for gd in S["geoms"]:
    g = gd["id"]
    v, f = M[f"v{g}"], M[f"f{g}"]
    me = bpy.data.meshes.new(gd["name"])
    me.from_pydata(v.tolist(), [], f.tolist())
    me.update()
    if gd["mat"]["tex"] and gd["type"] == 0:               # plane: UVs repeat the texture texrepeat times
        rx, ry = gd["mat"]["texrepeat"]
        uv = me.uv_layers.new()
        sx, sy = gd["size"][0] or 50.0, gd["size"][1] or 50.0
        for loop in me.loops:
            x, y, _ = v[loop.vertex_index]
            uv.data[loop.index].uv = ((x / sx + 1) / 2 * rx, (y / sy + 1) / 2 * ry)
    if f"uv{g}" in UV and len(UV[f"uv{g}"]) == len(me.loops):   # textured mesh: its own texture coordinates
        uv = me.uv_layers.new()
        uv.data.foreach_set("uv", UV[f"uv{g}"].reshape(-1).astype(np.float32))
    if gd["shade"] in ("smooth", "auto"):
        me.shade_smooth()
    if gd["shade"] == "auto":                              # cylinders: smooth sides, sharp cap edges
        me.set_sharp_from_angle(angle=math.radians(40))
    ob = bpy.data.objects.new(gd["name"], me)
    ob.data.materials.append(fade_material(gd) if (gd["type"] == 0 and FADE) else material(gd))
    scn.collection.objects.link(ob)
    objs.append(ob)

# ---------------------------------------------------------------------------------------------- lights
# MuJoCo light colours are unitless; scaled to Blender watts (spot / area) and irradiance (sun) by hand-tuned
# factors so the mean brightness of the table / pitch roughly matches the MuJoCo showcase frame.
K_SUN, K_SPOT = 2.6, 900.0
for li in S["lights"]:
    col = [c * float(opt["lights_gain"]) for c in li["diffuse"]]
    e = max(col)
    if e <= 0:
        continue
    d = Vector(li["dir"]).normalized()
    rot = d.to_track_quat("-Z", "Y")
    if li["type"] == 1:                                    # directional
        ld = bpy.data.lights.new(li["name"], "SUN")
        ld.energy = K_SUN * e
        ld.angle = math.radians(2.0 + 40 * li["bulbradius"])
    else:
        ld = bpy.data.lights.new(li["name"], "SPOT")
        ld.energy = K_SPOT * e
        ld.spot_size = math.radians(min(170, 2 * li["cutoff"]))
        ld.spot_blend = 0.6
        ld.shadow_soft_size = 0.25
    ld.color = [c / e for c in col]
    ld.use_shadow = True                                   # path tracing: every light casts shadows
    ob = bpy.data.objects.new(li["name"], ld)
    ob.location = li["pos"]
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = rot
    scn.collection.objects.link(ob)

# ---------------------------------------------------------------------------------------------- camera
cd = bpy.data.cameras.new("cam")
cd.sensor_fit = "VERTICAL"
cd.angle_y = math.radians(S["fovy"])
cd.clip_start, cd.clip_end = 0.02, 200.0
cam = bpy.data.objects.new("cam", cd)
scn.collection.objects.link(cam)
scn.camera = cam


DOF = float(opt["dof"])
if DOF > 0:
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = DOF


def place_camera(lookat, dist, az, el):
    if DOF > 0:
        cd.dof.focus_distance = dist
    a, e = math.radians(az), math.radians(el)
    fwd = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
    cam.location = Vector(lookat) - dist * fwd
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = fwd.to_track_quat("-Z", "Y")


pos, rot = P["pos"], P["rot"]
nf = len(pos)
a, b = 0, nf
if opt["frames"]:
    a, b = (int(x) for x in opt["frames"].split(":"))
    b = min(b, nf)
t_setup = time.time() - t_setup
times = []
for j in range(a, b):
    for k, ob in enumerate(objs):
        R = Matrix(rot[j, k].reshape(3, 3).tolist())
        ob.matrix_world = Matrix.Translation(Vector(pos[j, k].tolist())) @ R.to_4x4()
    place_camera(*S["cameras"][j])
    scn.render.filepath = os.path.join(out, f"frame_{j:05d}.png")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    times.append(time.time() - t)
    print(f"frame {j} {times[-1]:.2f}s", flush=True)
rep = dict(engine=opt["engine"], device=opt["device"], samples=int(opt["samples"]), size=[W, H], frames=len(times),
           sky=os.path.basename(opt["sky"]) or None,
           setup_s=round(t_setup, 2), first_frame_s=round(times[0], 2) if times else None,
           mean_frame_s=round(float(np.mean(times[1:] if len(times) > 1 else times)), 2) if times else None)
json.dump(rep, open(os.path.join(out, "blender_report.json"), "w"))
print(json.dumps(rep))
