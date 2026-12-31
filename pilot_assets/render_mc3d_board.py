#!/usr/bin/env python3
"""Reusable RayFlock 4-Node Cycles Multi-View Review Board Renderer for MC Dungeons x Cobblemon assets.

Builds a self-contained packed .blend (zero drivers, Closest pixel sampling, Flat shading,
binary alpha clip for cutout planes, both Unlit Flat and Lit/LabPBR materials) via headless
Blender 5.3.1, dispatches all camera views concurrently across the 4-node RayFlock GPU cluster
(fallback to local Blender if offline), and stitches a crisp labeled review board PNG.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

BLENDER_BIN = Path("/Applications/Blender.app/Contents/MacOS/Blender")
RAYFLOCK_HELPER = Path.home() / "Projects/Wildsbound/tools/asset_compiler/rayflock_render.py"

BLENDER_SCENE_BUILDER = r'''
import json, math, sys
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
bb_path = Path(argv[0])
tex_dir = Path(argv[1])
out_blend = Path(argv[2])
render_mode = argv[3]  # clay | unlit | labpbr | dual
pose_anim = argv[4] if len(argv) > 4 else ""
pose_time = float(argv[5]) if len(argv) > 5 else 0.0

def euler_zyx_mat(rot):
    rx, ry, rz = [math.radians(float(a)) for a in rot]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        (cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx),
        (sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx),
        (-sy, cy * sx, cy * cx),
    )

def mat_vec(M, v):
    return (
        M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
        M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
        M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2],
    )

def bb_to_bl(p):
    # Right-handed mapping: BB (+X east, +Y up, +Z south/front) -> Blender (+X, -Y front, +Z up)
    return (p[0] / 16.0, -p[2] / 16.0, p[1] / 16.0)

doc = json.loads(bb_path.read_text(encoding="utf-8"))
res_w = float(doc.get("resolution", {}).get("width", 256))
res_h = float(doc.get("resolution", {}).get("height", 256))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 48
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 6
scene.cycles.diffuse_bounces = 3
scene.cycles.glossy_bounces = 3
scene.cycles.transparent_max_bounces = 12
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0

# Studio world: crisp dark-slate camera backdrop + glossy softbox horizon/zenith dome for LabPBR conductors
world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
wnt = world.node_tree
wnt.nodes.clear()
w_out = wnt.nodes.new("ShaderNodeOutputWorld")
w_lp = wnt.nodes.new("ShaderNodeLightPath")
w_tc = wnt.nodes.new("ShaderNodeTexCoord")
w_sep = wnt.nodes.new("ShaderNodeSeparateXYZ")
w_ramp = wnt.nodes.new("ShaderNodeValToRGB")
w_ramp.color_ramp.elements[0].position = 0.34
w_ramp.color_ramp.elements[0].color = (0.05, 0.06, 0.08, 1.0)
e_hor = w_ramp.color_ramp.elements.new(0.52)
e_hor.color = (0.50, 0.56, 0.66, 1.0)
w_ramp.color_ramp.elements[1].position = 0.76
w_ramp.color_ramp.elements[1].color = (0.96, 0.94, 0.89, 1.0)

bg_cam = wnt.nodes.new("ShaderNodeBackground")
bg_cam.inputs["Color"].default_value = (0.045, 0.052, 0.068, 1.0)
bg_cam.inputs["Strength"].default_value = 1.0

bg_diff = wnt.nodes.new("ShaderNodeBackground")
bg_diff.inputs["Color"].default_value = (0.14, 0.16, 0.21, 1.0)
bg_diff.inputs["Strength"].default_value = 0.55

bg_gloss = wnt.nodes.new("ShaderNodeBackground")
bg_gloss.inputs["Strength"].default_value = 1.45

mix_gi = wnt.nodes.new("ShaderNodeMixShader")
mix_cam = wnt.nodes.new("ShaderNodeMixShader")

wnt.links.new(w_tc.outputs["Generated"], w_sep.inputs["Vector"])
wnt.links.new(w_sep.outputs["Z"], w_ramp.inputs["Fac"])
wnt.links.new(w_ramp.outputs["Color"], bg_gloss.inputs["Color"])
wnt.links.new(w_lp.outputs["Is Glossy Ray"], mix_gi.inputs["Fac"])
wnt.links.new(bg_diff.outputs["Background"], mix_gi.inputs[1])
wnt.links.new(bg_gloss.outputs["Background"], mix_gi.inputs[2])
wnt.links.new(w_lp.outputs["Is Camera Ray"], mix_cam.inputs["Fac"])
wnt.links.new(mix_gi.outputs["Shader"], mix_cam.inputs[1])
wnt.links.new(bg_cam.outputs["Background"], mix_cam.inputs[2])
wnt.links.new(mix_cam.outputs["Shader"], w_out.inputs["Surface"])

def load_img(path, colorspace="sRGB"):
    if not path.is_file():
        return None
    img = bpy.data.images.load(str(path), check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.pack()
    return img

def make_clay_mat():
    mat = bpy.data.materials.new("ClayMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.58, 0.56, 0.52, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    return mat

def make_unlit_mat():
    mat = bpy.data.materials.new("UnlitMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.interpolation = "Closest"
    tex.extension = "CLIP"
    alb = load_img(tex_dir / "albedo.png", "sRGB")
    if alb:
        tex.image = alb
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.5
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], gt.inputs[0])
    nt.links.new(gt.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat

def make_lit_mat(use_labpbr: bool):
    mat = bpy.data.materials.new("LitMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    alb = load_img(tex_dir / "albedo.png", "sRGB")
    if alb:
        t_alb = nt.nodes.new("ShaderNodeTexImage")
        t_alb.image = alb
        t_alb.interpolation = "Closest"
        nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
        # Hard binary alpha clip for cutout planes
        gt = nt.nodes.new("ShaderNodeMath")
        gt.operation = "GREATER_THAN"
        gt.inputs[1].default_value = 0.5
        nt.links.new(t_alb.outputs["Alpha"], gt.inputs[0])
        nt.links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])

    if use_labpbr:
        rough = load_img(tex_dir / "roughness.png", "Non-Color")
        if rough:
            t_r = nt.nodes.new("ShaderNodeTexImage")
            t_r.image = rough
            t_r.interpolation = "Closest"
            nt.links.new(t_r.outputs["Color"], bsdf.inputs["Roughness"])
        metal = load_img(tex_dir / "metallic.png", "Non-Color")
        if metal:
            t_m = nt.nodes.new("ShaderNodeTexImage")
            t_m.image = metal
            t_m.interpolation = "Closest"
            nt.links.new(t_m.outputs["Color"], bsdf.inputs["Metallic"])
        norm = load_img(tex_dir / "normal.png", "Non-Color")
        if norm:
            t_n = nt.nodes.new("ShaderNodeTexImage")
            t_n.image = norm
            t_n.interpolation = "Closest"
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.inputs["Strength"].default_value = 0.85
            nt.links.new(t_n.outputs["Color"], nmap.inputs["Color"])
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        em_img = load_img(tex_dir / "emissive.png", "sRGB")
        if em_img:
            t_e = nt.nodes.new("ShaderNodeTexImage")
            t_e.image = em_img
            t_e.interpolation = "Closest"
            nt.links.new(t_e.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 2.6
    else:
        # Stylized MC Dungeons / Cobblemon satin-matte single-albedo material
        bsdf.inputs["Roughness"].default_value = 0.78
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.22
    return mat

def make_flame_lit_mat():
    mat = bpy.data.materials.new("FlameLitMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.interpolation = "Closest"
    tex.extension = "CLIP"
    alb = load_img(tex_dir / "albedo.png", "sRGB")
    if alb:
        tex.image = alb
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.72
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 0.65
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.5
    nt.links.new(tex.outputs["Alpha"], gt.inputs[0])
    nt.links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat

# Face vertex orders in BB cube corner indices (outward CCW in right-handed BB/Blender space)
# Traverse bottom-left, bottom-right, top-right, top-left in texture space.
FACE_DEFS = {
    "south": ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
    "north": ((1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)),
    "east": ((1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
    "west": ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
    "up": ((0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)),
    "down": ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
}

def build_group_pose_transforms():
    """Optionally evaluate hierarchical bone rotation pose from a named animation at `pose_time`."""
    el_chain = {}
    if not pose_anim:
        return el_chain
    anim = next((a for a in doc.get("animations", []) if a.get("name") == pose_anim), None)
    if not anim:
        return el_chain
    animators = anim.get("animators", {})
    bone_rots = {}
    for g_uid, anim_data in animators.items():
        kfs = sorted(anim_data.get("keyframes", []), key=lambda k: float(k.get("time", 0.0)))
        if not kfs:
            continue
        # Step/linear interpolation at pose_time
        rot = [0.0, 0.0, 0.0]
        for idx, kf in enumerate(kfs):
            t0 = float(kf["time"])
            dp0 = kf["data_points"][0]
            r0 = [float(dp0["x"]), float(dp0["y"]), float(dp0["z"])]
            if pose_time <= t0 or idx == len(kfs) - 1:
                rot = r0
                break
            t1 = float(kfs[idx + 1]["time"])
            if pose_time <= t1:
                dp1 = kfs[idx + 1]["data_points"][0]
                r1 = [float(dp1["x"]), float(dp1["y"]), float(dp1["z"])]
                alpha = (pose_time - t0) / max(1e-6, t1 - t0)
                rot = [r0[i] + (r1[i] - r0[i]) * alpha for i in range(3)]
                break
        bone_rots[g_uid] = rot

    def walk(nodes, chain):
        for n in nodes:
            if isinstance(n, str):
                el_chain[n] = list(chain)
            elif isinstance(n, dict):
                g_uid = n.get("uuid", "")
                orig = [float(x) for x in n.get("origin", [0, 0, 0])]
                b_rot = bone_rots.get(g_uid, [0.0, 0.0, 0.0])
                next_chain = list(chain)
                if any(abs(v) > 1e-4 for v in b_rot):
                    next_chain.append((orig, euler_zyx_mat(b_rot)))
                walk(n.get("children", []), next_chain)

    walk(doc.get("outliner", []), [])
    return el_chain

EL_POSE_CHAINS = build_group_pose_transforms()

def build_asset_mesh(name, mat, x_offset=0.0, name_filter=None):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    all_pts = []

    for el in doc.get("elements", []):
        if el.get("type", "cube") != "cube":
            continue
        el_name = str(el.get("name", "")).lower()
        if name_filter is not None and not name_filter(el_name):
            continue
        fr = [float(x) for x in el["from"]]
        to = [float(x) for x in el["to"]]
        orig = [float(x) for x in el.get("origin", [0, 0, 0])]
        rot = el.get("rotation", [0, 0, 0])
        M = euler_zyx_mat(rot)
        dims = [abs(to[i] - fr[i]) for i in range(3)]
        pose_chain = EL_POSE_CHAINS.get(el.get("uuid", ""), [])
        corners = {}
        for ix in (0, 1):
            for iy in (0, 1):
                for iz in (0, 1):
                    p = (fr[0] if ix == 0 else to[0], fr[1] if iy == 0 else to[1], fr[2] if iz == 0 else to[2])
                    rel = (p[0] - orig[0], p[1] - orig[1], p[2] - orig[2])
                    rw = mat_vec(M, rel)
                    wb = (rw[0] + orig[0], rw[1] + orig[1], rw[2] + orig[2])
                    # Apply child-to-root hierarchical bone pose transforms if requested
                    for g_orig, gM in reversed(pose_chain):
                        g_rel = (wb[0] - g_orig[0], wb[1] - g_orig[1], wb[2] - g_orig[2])
                        grw = mat_vec(gM, g_rel)
                        wb = (grw[0] + g_orig[0], grw[1] + g_orig[1], grw[2] + g_orig[2])
                    bl = bb_to_bl(wb)
                    corners[(ix, iy, iz)] = (bl[0] + x_offset, bl[1], bl[2])
                    all_pts.append(corners[(ix, iy, iz)])

        faces_dict = el.get("faces", {})
        is_plane_z = dims[2] < 1e-4
        is_plane_x = dims[0] < 1e-4
        is_plane_y = dims[1] < 1e-4
        for fname, ckeys in FACE_DEFS.items():
            finfo = faces_dict.get(fname)
            if not isinstance(finfo, dict) or "uv" not in finfo:
                continue
            # Emit ONLY 1 face for zero-thickness cutout planes (Cycles is natively double-sided; prevents black Z-fighting!)
            if is_plane_z and fname != "south":
                continue
            if is_plane_x and fname != "east":
                continue
            if is_plane_y and fname != "up":
                continue
            if fname in ("north", "south") and (dims[0] < 1e-4 or dims[1] < 1e-4):
                continue
            if fname in ("east", "west") and (dims[2] < 1e-4 or dims[1] < 1e-4):
                continue
            if fname in ("up", "down") and (dims[0] < 1e-4 or dims[2] < 1e-4):
                continue
            verts = [bm.verts.new(corners[ck]) for ck in ckeys]
            try:
                f = bm.faces.new(verts)
            except ValueError:
                continue
            f.smooth = False
            u0, v0, u1, v1 = [float(x) for x in finfo["uv"]]
            uvs = [
                (u0 / res_w, 1.0 - v1 / res_h),
                (u1 / res_w, 1.0 - v1 / res_h),
                (u1 / res_w, 1.0 - v0 / res_h),
                (u0 / res_w, 1.0 - v0 / res_h),
            ]
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj, all_pts

if render_mode == "clay":
    primary_mat = make_clay_mat()
elif render_mode == "unlit":
    primary_mat = make_unlit_mat()
elif render_mode == "labpbr":
    primary_mat = make_lit_mat(use_labpbr=True)
else:
    # dual: lit primary + separate unlit twin offset along +X for dedicated unlit camera
    use_pbr = (tex_dir / "roughness.png").is_file() and (tex_dir / "normal.png").is_file()
    primary_mat = make_lit_mat(use_labpbr=use_pbr)

def is_flame_el(n: str) -> bool:
    return "flame" in n

has_flame_els = render_mode in ("dual", "labpbr") and any(
    is_flame_el(str(el.get("name", "")).lower()) for el in doc.get("elements", [])
)
if has_flame_els:
    obj_main, pts_main = build_asset_mesh("Asset_Main", primary_mat, x_offset=0.0, name_filter=lambda n: not is_flame_el(n))
    obj_flames, pts_flames = build_asset_mesh("Asset_Flames", make_flame_lit_mat(), x_offset=0.0, name_filter=is_flame_el)
    obj_flames.visible_shadow = False
    pts = pts_main + pts_flames
else:
    obj_main, pts = build_asset_mesh("Asset_Main", primary_mat, x_offset=0.0)
xs = [p[0] for p in pts]
ys = [p[1] for p in pts]
zs = [p[2] for p in pts]
cx, cy, cz = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0, (min(zs) + max(zs)) / 2.0
span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 0.75)

# Optional unlit twin positioned far away (+15m X) for clean Unlit hero shot in dual/labpbr 6-view modes
unlit_offset = max(12.0, span * 8.0)
if render_mode in ("dual", "labpbr"):
    unlit_mat = make_unlit_mat()
    build_asset_mesh("Asset_Unlit", unlit_mat, x_offset=unlit_offset)

# Ground pedestal plane at z = min(zs) - 0.002 (just under feet)
bpy.ops.mesh.primitive_plane_add(size=span * 6.0, location=(cx, cy, min(zs) - 0.002))
ground = bpy.context.active_object
gmat = bpy.data.materials.new("GroundMat")
gmat.use_nodes = True
gbsdf = gmat.node_tree.nodes.get("Principled BSDF")
gbsdf.inputs["Base Color"].default_value = (0.09, 0.10, 0.12, 1.0)
gbsdf.inputs["Roughness"].default_value = 0.88
ground.data.materials.append(gmat)

# Five-light target-tracked studio & specular softbox rig (strictly aimed at target_main)
def add_aimed_area_light(name, energy, loc, target, size=2.0, color=(1.0, 1.0, 1.0)):
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.color = color
    ld.size = size
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    direction = Vector(target) - lo.location
    lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lo)

target_main = (cx, cy, cz)
# 1. Warm front-right key light
add_aimed_area_light("KeyLight", 110.0 * (span ** 2), (cx + span * 2.1, cy - span * 2.2, cz + span * 2.2), target_main, size=span * 1.45, color=(1.0, 0.96, 0.90))
# 2. High-intensity overhead specular softbox (drives unmistakable metallic sheen on crowns, pauldrons & blades)
add_aimed_area_light("TopSoftbox", 135.0 * (span ** 2), (cx + span * 0.55, cy - span * 0.85, cz + span * 2.95), target_main, size=span * 2.5, color=(1.0, 0.98, 0.94))
# 3. Cool front-left fill light
add_aimed_area_light("FillLight", 44.0 * (span ** 2), (cx - span * 2.45, cy - span * 1.65, cz + span * 1.15), target_main, size=span * 2.1, color=(0.82, 0.90, 1.0))
# 4. Cool back-right (+X/+Y) rim & side-contour light (keeps Side +X and Back -Z crisp & readable, never black!)
add_aimed_area_light("BackRightRim", 90.0 * (span ** 2), (cx + span * 2.35, cy + span * 1.95, cz + span * 1.75), target_main, size=span * 1.5, color=(0.85, 0.93, 1.0))
# 5. Subtle back-left rim light for full 360 silhouette separation
add_aimed_area_light("BackLeftRim", 58.0 * (span ** 2), (cx - span * 1.65, cy + span * 2.45, cz + span * 1.85), target_main, size=span * 1.35, color=(0.88, 0.94, 1.0))

def add_camera(name, target, azim_deg, elev_deg, dist_mult=2.25, lens=55.0):
    cam_d = bpy.data.cameras.new(name)
    cam_d.lens = lens
    cam_o = bpy.data.objects.new(name, cam_d)
    scene.collection.objects.link(cam_o)
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    dist = span * dist_mult
    # azim=0 looks from -Y (BB +Z front) toward +Y
    ox = target[0] + dist * math.cos(el) * math.sin(az)
    oy = target[1] - dist * math.cos(el) * math.cos(az)
    oz = target[2] + dist * math.sin(el)
    cam_o.location = (ox, oy, oz)
    direction = Vector(target) - cam_o.location
    cam_o.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return cam_o

cam_hero = add_camera("Cam_Hero34", target_main, azim_deg=34, elev_deg=20, dist_mult=2.25)
add_camera("Cam_Front", target_main, azim_deg=0, elev_deg=6, dist_mult=2.35)
add_camera("Cam_Side", target_main, azim_deg=90, elev_deg=6, dist_mult=2.35)
add_camera("Cam_Back", target_main, azim_deg=180, elev_deg=14, dist_mult=2.35)
add_camera("Cam_Top34", target_main, azim_deg=142, elev_deg=44, dist_mult=2.35)
if render_mode in ("dual", "labpbr"):
    target_unlit = (cx + unlit_offset, cy, cz)
    add_camera("Cam_Unlit34", target_unlit, azim_deg=34, elev_deg=20, dist_mult=2.25)

scene.camera = cam_hero
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
print("PACKED_BLEND_OK", out_blend)
'''


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 4-6 view Cycles board via RayFlock 4-node GPU cluster.")
    ap.add_argument("--bbmodel", type=Path, required=True)
    ap.add_argument("--textures-dir", type=Path, required=True)
    ap.add_argument("--out-board", type=Path, required=True)
    ap.add_argument("--mode", choices=["clay", "unlit", "labpbr", "dual"], default="dual")
    ap.add_argument("--title", type=str, default="")
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--tile-size", type=int, default=640)
    ap.add_argument("--pose-anim", type=str, default="")
    ap.add_argument("--pose-time", type=float, default=0.0)
    args = ap.parse_args()

    args.out_board.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mc3d_rf_") as tmp:
        tmp_p = Path(tmp)
        py_path = tmp_p / "build_scene.py"
        blend_path = tmp_p / "scene.blend"
        py_path.write_text(BLENDER_SCENE_BUILDER, encoding="utf-8")

        b_res = subprocess.run(
            [
                str(BLENDER_BIN), "--background", "--factory-startup",
                "--python", str(py_path), "--",
                str(args.bbmodel.resolve()), str(args.textures_dir.resolve()), str(blend_path), args.mode,
                args.pose_anim, str(args.pose_time),
            ],
            capture_output=True, text=True, timeout=90,
        )
        if b_res.returncode != 0 or not blend_path.is_file():
            raise RuntimeError(f"Blender scene build failed:\n{b_res.stdout[-800:]}\n{b_res.stderr[-800:]}")

        if args.mode in ("dual", "labpbr"):
            cams = [
                ("Cam_Hero34", "3/4 Hero (Cycles Lit)"),
                ("Cam_Unlit34", "3/4 Unlit (Pure Pixel)"),
                ("Cam_Front", "Front (+Z)"),
                ("Cam_Side", "Side (+X)"),
                ("Cam_Back", "Back (-Z)"),
                ("Cam_Top34", "Top-3/4 Back-Angle"),
            ]
            cols, rows = 3, 2
        else:
            cams = [
                ("Cam_Hero34", f"3/4 Hero ({args.mode})"),
                ("Cam_Front", "Front (+Z)"),
                ("Cam_Side", "Side (+X)"),
                ("Cam_Back", "Back (-Z)"),
            ]
            cols, rows = 2, 2

        jobs = []
        for cname, _ in cams:
            jobs.append({
                "blend": str(blend_path),
                "out": str(tmp_p / f"{cname}.png"),
                "camera": cname,
                "width": args.tile_size,
                "height": args.tile_size,
                "samples": args.samples,
                "mode": "STILL_SINGLE",
                "format": "PNG",
                "name": f"{args.bbmodel.stem}_{cname}",
            })
        jobs_json = tmp_p / "jobs.json"
        jobs_json.write_text(json.dumps(jobs, indent=2), encoding="utf-8")

        r_res = subprocess.run(
            ["/usr/bin/python3", str(RAYFLOCK_HELPER), "--jobs-json", str(jobs_json), "--max-workers", "4"],
            capture_output=True, text=True, timeout=360,
        )
        if r_res.returncode != 0:
            raise RuntimeError(f"RayFlock render failed:\n{r_res.stdout[-800:]}\n{r_res.stderr[-800:]}")

        # Stitch crisp labeled review board
        ts = args.tile_size
        header_h = 40
        board = Image.new("RGB", (cols * ts, rows * ts + header_h), (18, 20, 26))
        draw = ImageDraw.Draw(board)
        hdr = args.title or f"{args.bbmodel.stem} | mode={args.mode} | RayFlock Cycles {args.samples}spp"
        draw.text((16, 12), hdr, fill=(235, 240, 248))

        for idx, (cname, label) in enumerate(cams):
            r_idx, c_idx = divmod(idx, cols)
            x0, y0 = c_idx * ts, header_h + r_idx * ts
            tile_p = tmp_p / f"{cname}.png"
            with Image.open(tile_p) as im:
                board.paste(im.convert("RGB").resize((ts, ts), Image.Resampling.LANCZOS), (x0, y0))
            draw.rectangle([x0 + 8, y0 + 8, x0 + 230, y0 + 30], fill=(14, 16, 22))
            draw.text((x0 + 14, y0 + 12), label, fill=(230, 236, 244))

        board.save(args.out_board, format="PNG", optimize=True)
        print(f"[RayFlock Board] wrote {args.out_board} ({board.size[0]}x{board.size[1]})")


if __name__ == "__main__":
    main()
