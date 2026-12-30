#!/usr/bin/env python3
"""
Wildsbound Offline Asset Compiler (MIT-NC)
Compiles Blockbench 5.0/5.2 'free' .bbmodel + 6-channel PBR maps into:
  1. GeckoLib 5 Bedrock .geo.json (assets/<ns>/geckolib/models/<kind>/<id>.geo.json, dynamic swept visible_bounds)
  2. GeckoLib 5 .animation.json (assets/<ns>/geckolib/animations/<kind>/<id>.animation.json, <=4 decimal keyframes)
  3. Companion .mhskin.json for armature_bone weighted membranes (GeoSkinnedMembraneLayer)
  4. Compact server .mhrig.json for headless ServerSkeletonSolver OBB hitboxes
  5. Minecraft Iris LabPBR 1.3 textures (<id>.png, <id>_n.png, <id>_s.png with G in 10..60 | 238..254) + .mcmeta
  6. NeoForge 26.1 client items/<id>.json + models/item/<id>.json + 32x32 isometric icon for --kind block
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


def r4(v: float) -> float:
    out = round(float(v), 4)
    return 0.0 if out == -0.0 else out


def r4_vec(vec: List[float]) -> List[float]:
    return [r4(x) for x in vec]


def count_nonzero_axes(rot: List[float], eps: float = 1e-5) -> int:
    return sum(1 for a in rot if abs(float(a)) > eps)


def euler_zyx_matrix(rot_deg: Sequence[float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in rot_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )


def encode_labpbr_f0(metal: np.ndarray, metal_lut_id: Optional[int] = None) -> np.ndarray:
    """Encode metallic scalar [0..255] into LabPBR 1.3 _s.G without straying into 230..237 metal LUTs."""
    m = metal.astype(np.int32)
    dielectric = 10 + (m * 50) // 179
    if metal_lut_id is not None:
        if not (230 <= int(metal_lut_id) <= 237):
            raise ValueError(f"LabPBR metal LUT ID must be in 230..237, got {metal_lut_id}")
        metal_val = np.full_like(m, int(metal_lut_id))
    else:
        metal_val = 238 + ((m - 180) * 16) // 75
    return np.where(m >= 180, metal_val, dielectric).clip(10, 254).astype(np.uint8)


def rotated_cube_bounds(
    cfrom: List[float],
    cto: List[float],
    pivot: List[float],
    rot_deg: List[float],
    inflate: float = 0.0,
) -> Tuple[List[float], List[float]]:
    """Compute exact tight AABB of a Blockbench cube after inflate + ZYX Euler rotation around pivot."""
    lo = [min(cfrom[i], cto[i]) - inflate for i in range(3)]
    hi = [max(cfrom[i], cto[i]) + inflate for i in range(3)]
    if count_nonzero_axes(rot_deg) == 0:
        return lo, hi
    rx, ry, rz = [math.radians(float(a)) for a in rot_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # Blockbench intrinsic ZYX Euler: R = Rz(rz) @ Ry(ry) @ Rx(rx)
    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx
    px, py, pz = [float(v) for v in pivot]
    xs, ys, zs = [], [], []
    for x in (lo[0], hi[0]):
        dx = x - px
        for y in (lo[1], hi[1]):
            dy = y - py
            for z in (lo[2], hi[2]):
                dz = z - pz
                xs.append(px + r00 * dx + r01 * dy + r02 * dz)
                ys.append(py + r10 * dx + r11 * dy + r12 * dz)
                zs.append(pz + r20 * dx + r21 * dy + r22 * dz)
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


def to_bedrock_pos(pt: List[float]) -> List[float]:
    # Blockbench free (+X west/right, +Y up, +Z south) -> Bedrock entity (-X mirrored pivot convention)
    return [r4(-pt[0]), r4(pt[1]), r4(pt[2])]


def to_bedrock_rot(rot: List[float]) -> List[float]:
    # Blockbench Euler [rx, ry, rz] -> Bedrock bone rotation [-rx, -ry, rz]
    return [r4(-rot[0]), r4(-rot[1]), r4(rot[2])]


def parse_outliner(doc: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Optional[str]], List[Dict[str, Any]]]:
    groups = {g["uuid"]: g for g in doc.get("groups", [])}
    elems = {e["uuid"]: e for e in doc.get("elements", [])}
    nodes: Dict[str, Dict[str, Any]] = {}
    parents: Dict[str, Optional[str]] = {}
    ordered_bones: List[Dict[str, Any]] = []

    def walk(items: List[Any], parent_uuid: Optional[str]) -> None:
        for item in items:
            if isinstance(item, dict):
                uid = item["uuid"]
                src = groups.get(uid) or elems.get(uid) or item
                merged = dict(src)
                merged.update({k: v for k, v in item.items() if k != "children"})
                otype = merged.get("type", "group")
                nodes[uid] = merged
                parents[uid] = parent_uuid
                if otype not in ("cube", "mesh", "armature"):
                    ordered_bones.append(merged)
                walk(item.get("children", src.get("children", [])), uid)
            elif isinstance(item, str):
                src = groups.get(item) or elems.get(item)
                if src:
                    nodes[item] = src
                    parents[item] = parent_uuid
                    if src.get("type", "group") not in ("cube", "mesh", "armature"):
                        ordered_bones.append(src)

    walk(doc.get("outliner", []), None)
    return nodes, parents, ordered_bones


def convert_face_uv(face: Dict[str, Any], tex_w: int, tex_h: int, target_w: int, target_h: int) -> Dict[str, Any]:
    x1, y1, x2, y2 = [float(c) for c in face.get("uv", [0, 0, 0, 0])]
    sx = target_w / max(1.0, float(tex_w))
    sy = target_h / max(1.0, float(tex_h))
    u = r4(x1 * sx)
    v = r4(y1 * sy)
    du = r4((x2 - x1) * sx)
    dv = r4((y2 - y1) * sy)
    out: Dict[str, Any] = {"uv": [u, v], "uv_size": [du, dv]}
    rot = int(face.get("rotation", 0)) % 360
    if rot != 0:
        out["uv_rotation"] = rot
    return out


def compute_swept_visible_bounds(
    doc: Dict[str, Any],
    nodes: Dict[str, Dict[str, Any]],
    parents: Dict[str, Optional[str]],
    crown_scale: float = 1.35,
    margin_bb: float = 4.001,
) -> Tuple[float, float, List[float], Dict[str, Any]]:
    """
    Compute animated 3D swept AABB across bind pose + all animations (96 Hz + exact keyframes + step pre/post)
    and choose Bedrock visible_bounds_width, visible_bounds_height, visible_bounds_offset=[0, offset_y, 0]
    guaranteeing >= 4.0 BB margin at both 1.0x and crown_scale (default 1.35x).
    """
    def driver_uuid(uid: str) -> Optional[str]:
        cur = parents.get(uid)
        while cur is not None and nodes.get(cur, {}).get("type") == "armature":
            cur = parents.get(cur)
        return cur

    # Precompute topological bone order (root -> leaf) and group cube rest corners by driver bone
    bone_rest: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    bone_parent: Dict[str, Optional[str]] = {}
    for uid, nd in nodes.items():
        if nd.get("type", "group") not in ("cube", "mesh", "armature"):
            piv = np.array([float(v) for v in nd.get("origin", [0.0, 0.0, 0.0])], dtype=np.float64)
            rot = np.array([float(v) for v in nd.get("rotation", [0.0, 0.0, 0.0])], dtype=np.float64)
            bone_rest[uid] = (piv, rot)

    for uid in bone_rest:
        p = driver_uuid(uid)
        while p is not None and p not in bone_rest:
            p = driver_uuid(p)
        bone_parent[uid] = p

    topo_bones: List[str] = []
    visited: Dict[str, bool] = {}

    def visit_bone(u: str) -> None:
        if visited.get(u):
            return
        visited[u] = True
        pu = bone_parent.get(u)
        if pu is not None:
            visit_bone(pu)
        topo_bones.append(u)

    for uid in bone_rest:
        visit_bone(uid)

    grouped_corners: Dict[Optional[str], List[np.ndarray]] = {}
    has_any_cubes = False
    for e in doc.get("elements", []):
        if e.get("type", "cube") != "cube":
            continue
        has_any_cubes = True
        cfrom = [float(v) for v in e["from"]]
        cto = [float(v) for v in e["to"]]
        inf = float(e.get("inflate", 0.0))
        lo = [min(cfrom[i], cto[i]) - inf for i in range(3)]
        hi = [max(cfrom[i], cto[i]) + inf for i in range(3)]
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        )
        c_rot = [float(v) for v in e.get("rotation", [0.0, 0.0, 0.0])]
        if count_nonzero_axes(c_rot) > 0:
            cpiv = np.array([float(v) for v in e.get("origin", [0.0, 0.0, 0.0])], dtype=np.float64)
            rmat = euler_zyx_matrix(c_rot)
            corners = cpiv + (corners - cpiv) @ rmat.T
        cur = driver_uuid(e["uuid"])
        while cur is not None and cur not in bone_rest:
            cur = driver_uuid(cur)
        grouped_corners.setdefault(cur, []).append(corners)

    if not has_any_cubes:
        return 6.0, 6.0, [0.0, 1.5, 0.0], {"swept_min_bb": [0.0, 0.0, 0.0], "swept_max_bb": [0.0, 0.0, 0.0]}

    stacked_by_bone: Dict[Optional[str], np.ndarray] = {
        buid: np.concatenate(arrs, axis=0) for buid, arrs in grouped_corners.items()
    }

    g_min = np.array([float("inf"), float("inf"), float("inf")], dtype=np.float64)
    g_max = np.array([float("-inf"), float("-inf"), float("-inf")], dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)

    if None in stacked_by_bone:
        root_pts = stacked_by_bone[None]
        g_min = np.minimum(g_min, root_pts.min(axis=0))
        g_max = np.maximum(g_max, root_pts.max(axis=0))

    def eval_pose(anim_trs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
        nonlocal g_min, g_max
        world_tf: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for buid in topo_bones:
            piv, r0 = bone_rest[buid]
            if buid in anim_trs:
                dp, dr, sc = anim_trs[buid]
                rtot = r0 + dr
                rmat = euler_zyx_matrix(rtot) if (abs(rtot[0]) > 1e-7 or abs(rtot[1]) > 1e-7 or abs(rtot[2]) > 1e-7) else eye3
                a_loc = rmat * sc[None, :]
                t_loc = piv + dp - a_loc @ piv
            else:
                if abs(r0[0]) > 1e-7 or abs(r0[1]) > 1e-7 or abs(r0[2]) > 1e-7:
                    a_loc = euler_zyx_matrix(r0)
                    t_loc = piv - a_loc @ piv
                else:
                    a_loc = eye3
                    t_loc = np.zeros(3, dtype=np.float64)
            puid = bone_parent[buid]
            if puid is not None:
                a_p, t_p = world_tf[puid]
                world_tf[buid] = (a_p @ a_loc, a_p @ t_loc + t_p)
            else:
                world_tf[buid] = (a_loc, t_loc)

        for buid, pts0 in stacked_by_bone.items():
            if buid is None:
                continue
            a_w, t_w = world_tf[buid]
            pts = pts0 @ a_w.T + t_w
            g_min = np.minimum(g_min, pts.min(axis=0))
            g_max = np.maximum(g_max, pts.max(axis=0))

    # 1. Always evaluate bind/rest pose
    eval_pose({})

    # 2. Evaluate all animations at 96 Hz + exact keyframe timestamps (both pre & post sides)
    name_to_uids: Dict[str, List[str]] = {}
    for buid in bone_rest:
        bname = nodes[buid]["name"]
        name_to_uids.setdefault(bname, []).append(buid)

    for clip in doc.get("animations", []):
        length = max(0.0, float(clip.get("length", 0.0)))
        # Parse per-bone channel timelines as sorted segments: (time, pre_vec, post_vec, interp)
        tracks: Dict[str, Dict[str, List[Tuple[float, np.ndarray, np.ndarray, str]]]] = {}
        sample_times = {0.0, length}
        n_steps = max(1, int(math.ceil(length * 96.0)))
        for s_idx in range(n_steps + 1):
            sample_times.add(min(length, s_idx / 96.0))

        for uid, animator in clip.get("animators", {}).items():
            target_uids = [uid] if uid in bone_rest else name_to_uids.get(animator.get("name", ""), [])
            if not target_uids:
                continue
            by_ch: Dict[str, List[Dict[str, Any]]] = {}
            for kf in animator.get("keyframes", []):
                ch = kf.get("channel")
                if ch in ("rotation", "position", "scale") and kf.get("data_points"):
                    by_ch.setdefault(ch, []).append(kf)
            if not by_ch:
                continue
            parsed_ch: Dict[str, List[Tuple[float, np.ndarray, np.ndarray, str]]] = {}
            for ch, ks in by_ch.items():
                default_v = np.ones(3, dtype=np.float64) if ch == "scale" else np.zeros(3, dtype=np.float64)
                ks_sorted = sorted(ks, key=lambda x: float(x.get("time", 0.0)))
                entries: List[Tuple[float, np.ndarray, np.ndarray, str]] = []
                for kf in ks_sorted:
                    t = float(kf.get("time", 0.0))
                    sample_times.add(t)
                    dps = kf["data_points"]
                    v0 = np.array([float(dps[0].get("x", default_v[0])), float(dps[0].get("y", default_v[1])), float(dps[0].get("z", default_v[2]))], dtype=np.float64)
                    v1 = (
                        np.array([float(dps[1].get("x", default_v[0])), float(dps[1].get("y", default_v[1])), float(dps[1].get("z", default_v[2]))], dtype=np.float64)
                        if len(dps) >= 2
                        else v0
                    )
                    interp = str(kf.get("interpolation", "linear"))
                    entries.append((t, v0, v1, interp))
                parsed_ch[ch] = entries
            for tuid in target_uids:
                tracks[tuid] = parsed_ch

        if not tracks:
            continue

        def sample_channel(
            seq: Optional[List[Tuple[float, np.ndarray, np.ndarray, str]]],
            t: float,
            side: str,
            default_v: np.ndarray,
        ) -> np.ndarray:
            if not seq:
                return default_v
            if t < seq[0][0] - 1e-9:
                return seq[0][1]
            if t > seq[-1][0] + 1e-9:
                return seq[-1][2]
            for idx, (kt, v_pre, v_post, interp) in enumerate(seq):
                if abs(t - kt) <= 1e-9:
                    if side == "pre":
                        if idx > 0 and seq[idx - 1][3] == "step":
                            return seq[idx - 1][2]
                        return v_pre
                    return v_post
                if idx + 1 < len(seq):
                    nt, nv_pre, _, _ = seq[idx + 1]
                    if kt < t < nt:
                        if interp == "step" or nt - kt <= 1e-9:
                            return v_post
                        alpha = (t - kt) / (nt - kt)
                        return v_post + alpha * (nv_pre - v_post)
            return seq[-1][2]

        zero3 = np.zeros(3, dtype=np.float64)
        one3 = np.ones(3, dtype=np.float64)
        step_times: set[float] = set()
        for chs in tracks.values():
            for seq in chs.values():
                for idx, (kt, vp, vq, interp) in enumerate(seq):
                    if not np.allclose(vp, vq) or (idx > 0 and seq[idx - 1][3] == "step"):
                        step_times.add(kt)

        for t in sorted(sample_times):
            sides = ("pre", "post") if any(abs(t - st_t) <= 1e-9 for st_t in step_times) else ("post",)
            for side in sides:
                pose_trs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
                for buid, chs in tracks.items():
                    dp = sample_channel(chs.get("position"), t, side, zero3)
                    dr = sample_channel(chs.get("rotation"), t, side, zero3)
                    sc = sample_channel(chs.get("scale"), t, side, one3)
                    pose_trs[buid] = (dp, dr, sc)
                eval_pose(pose_trs)

    req_lo = np.minimum(g_min, crown_scale * g_min) - margin_bb
    req_hi = np.maximum(g_max, crown_scale * g_max) + margin_bb

    horiz_bb = float(max(-req_lo[0], req_hi[0], -req_lo[2], req_hi[2]))
    width = max(6.0, math.ceil(horiz_bb / 4.0) * 0.5)

    span_y_bb = float(req_hi[1] - req_lo[1])
    height = max(6.0, math.ceil(span_y_bb / 8.0) * 0.5)
    # Choose center_y_bb closest to default 1.5 blocks (24.0 BB) on a 0.25-block (4.0 BB) grid
    default_c = 24.0
    while True:
        half_h_bb = height * 8.0
        c_min = req_hi[1] - half_h_bb
        c_max = req_lo[1] + half_h_bb
        lo_grid = math.ceil((c_min - 1e-7) / 4.0) * 4.0
        hi_grid = math.floor((c_max + 1e-7) / 4.0) * 4.0
        if lo_grid <= hi_grid + 1e-7:
            if default_c < lo_grid:
                center_bb = lo_grid
            elif default_c > hi_grid:
                center_bb = hi_grid
            else:
                center_bb = round(default_c / 4.0) * 4.0
            break
        height += 0.5

    offset_y = r4(center_bb / 16.0)
    return r4(width), r4(height), [0.0, offset_y, 0.0], {
        "swept_min_bb": r4_vec(g_min.tolist()),
        "swept_max_bb": r4_vec(g_max.tolist()),
    }


def render_block_item_icon_32(doc: Dict[str, Any], albedo_im: Image.Image) -> Image.Image:
    """Render a crisp 32x32 orthographic isometric pixel-art inventory icon from .bbmodel cubes + albedo."""
    albedo = np.asarray(albedo_im.convert("RGBA"), dtype=np.uint8)
    ah, aw = albedo.shape[:2]
    res = doc.get("resolution", {"width": aw, "height": ah})
    tw = max(1.0, float(res.get("width", aw)))
    th = max(1.0, float(res.get("height", ah)))
    sx, sy = aw / tw, ah / th

    yaw = math.radians(35.0)
    pitch = math.radians(26.0)
    ry = np.array([[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(pitch), -math.sin(pitch)], [0.0, math.sin(pitch), math.cos(pitch)]])
    view_m = rx @ ry

    face_defs = {
        "north": ([3, 2, 1, 0], np.array([0.0, 0.0, -1.0]), 0.86),
        "south": ([4, 5, 6, 7], np.array([0.0, 0.0, 1.0]), 0.92),
        "west": ([0, 1, 5, 4], np.array([-1.0, 0.0, 0.0]), 0.78),
        "east": ([7, 6, 2, 3], np.array([1.0, 0.0, 0.0]), 0.88),
        "up": ([1, 2, 6, 5], np.array([0.0, 1.0, 0.0]), 1.00),
        "down": ([4, 7, 3, 0], np.array([0.0, -1.0, 0.0]), 0.65),
    }

    quads = []
    all_v = []
    for e in doc.get("elements", []):
        if e.get("type", "cube") != "cube" or e.get("visibility") is False:
            continue
        f = [float(v) for v in e["from"]]
        t = [float(v) for v in e["to"]]
        inf = float(e.get("inflate", 0.0))
        x0, y0, z0 = min(f[0], t[0]) - inf, min(f[1], t[1]) - inf, min(f[2], t[2]) - inf
        x1, y1, z1 = max(f[0], t[0]) + inf, max(f[1], t[1]) + inf, max(f[2], t[2]) + inf
        verts = np.array(
            [
                [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0],
                [x0, y0, z1], [x0, y1, z1], [x1, y1, z1], [x1, y0, z1],
            ],
            dtype=np.float64,
        )
        rot = [float(v) for v in e.get("rotation", [0.0, 0.0, 0.0])]
        rmat = np.eye(3, dtype=np.float64)
        if count_nonzero_axes(rot) > 0:
            piv = np.array([float(v) for v in e.get("origin", [0.0, 0.0, 0.0])], dtype=np.float64)
            rmat = euler_zyx_matrix(rot)
            verts = piv + (verts - piv) @ rmat.T
        v_cam = verts @ view_m.T
        all_v.append(v_cam)
        faces = e.get("faces", {})
        for fname, (idxs, n_loc, shade) in face_defs.items():
            fd = faces.get(fname)
            if not fd or fd.get("texture") is None:
                continue
            n_cam = (rmat @ n_loc) @ view_m.T
            if n_cam[2] <= -0.15:
                continue
            uv = [float(v) for v in fd.get("uv", [0, 0, 16, 16])]
            quads.append((v_cam[idxs], uv, shade))

    out = np.zeros((32, 32, 4), dtype=np.uint8)
    if not all_v or not quads:
        out[8:24, 8:24] = [148, 132, 108, 255]
        return Image.fromarray(out)

    pts_all = np.concatenate(all_v, axis=0)
    mn_x, mn_y = pts_all[:, 0].min(), pts_all[:, 1].min()
    mx_x, mx_y = pts_all[:, 0].max(), pts_all[:, 1].max()
    span = max(1e-3, mx_x - mn_x, mx_y - mn_y)
    scale = 28.0 / span
    cx, cy = 0.5 * (mn_x + mx_x), 0.5 * (mn_y + mx_y)

    zbuf = np.full((32, 32), float("-inf"), dtype=np.float64)

    def raster_tri(p0, p1, p2, uv0, uv1, uv2, shade_val: float) -> None:
        xs = [p0[0], p1[0], p2[0]]
        ys = [p0[1], p1[1], p2[1]]
        ix0 = max(0, int(math.floor(min(xs))))
        ix1 = min(31, int(math.ceil(max(xs))))
        iy0 = max(0, int(math.floor(min(ys))))
        iy1 = min(31, int(math.ceil(max(ys))))
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-6:
            return
        for py in range(iy0, iy1 + 1):
            yc = py + 0.5
            for px in range(ix0, ix1 + 1):
                xc = px + 0.5
                w0 = ((p1[1] - p2[1]) * (xc - p2[0]) + (p2[0] - p1[0]) * (yc - p2[1])) / denom
                w1 = ((p2[1] - p0[1]) * (xc - p2[0]) + (p0[0] - p2[0]) * (yc - p2[1])) / denom
                w2 = 1.0 - w0 - w1
                if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                    continue
                z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2]
                if z < zbuf[py, px]:
                    continue
                u = (w0 * uv0[0] + w1 * uv1[0] + w2 * uv2[0]) * sx
                v = (w0 * uv0[1] + w1 * uv1[1] + w2 * uv2[1]) * sy
                tx = min(aw - 1, max(0, int(u)))
                ty = min(ah - 1, max(0, int(v)))
                texel = albedo[ty, tx]
                if texel[3] < 24:
                    continue
                zbuf[py, px] = z
                rgb = np.clip(texel[:3].astype(np.float32) * shade_val, 1.0, 255.0).astype(np.uint8)
                out[py, px] = [int(rgb[0]), int(rgb[1]), int(rgb[2]), 255]

    for qv, uv, shade_val in quads:
        scr = np.empty((4, 3), dtype=np.float64)
        scr[:, 0] = 16.0 + (qv[:, 0] - cx) * scale
        scr[:, 1] = 16.0 - (qv[:, 1] - cy) * scale
        scr[:, 2] = qv[:, 2]
        u0, v0, u1, v1 = uv
        q_uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        raster_tri(scr[0], scr[1], scr[2], q_uv[0], q_uv[1], q_uv[2], shade_val)
        raster_tri(scr[0], scr[2], scr[3], q_uv[0], q_uv[2], q_uv[3], shade_val)

    if int(out[:, :, 3].max()) == 0:
        med = np.median(albedo[albedo[:, :, 3] > 0][:, :3], axis=0) if (albedo[:, :, 3] > 0).any() else np.array([148, 132, 108])
        out[8:24, 8:24] = [max(1, int(med[0])), max(1, int(med[1])), max(1, int(med[2])), 255]
    return Image.fromarray(out)


def build_geckolib_geo(
    doc: Dict[str, Any],
    nodes: Dict[str, Dict[str, Any]],
    parents: Dict[str, Optional[str]],
    ordered_bones: List[Dict[str, Any]],
    asset_id: str,
    crown_scale: float = 1.35,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    textures = doc.get("textures", [])
    res = doc.get("resolution", {"width": 256, "height": 256})
    tex_w = int(textures[0].get("uv_width", res["width"])) if textures else int(res["width"])
    tex_h = int(textures[0].get("uv_height", res["height"])) if textures else int(res["height"])

    bone_by_uuid: Dict[str, Dict[str, Any]] = {}
    geo_bones: List[Dict[str, Any]] = []
    helper_count = 0
    cube_count = 0

    def driver_uuid(uid: str) -> Optional[str]:
        cur = parents.get(uid)
        while cur is not None and nodes.get(cur, {}).get("type") == "armature":
            cur = parents.get(cur)
        return cur

    # Ensure root bone exists for top-level loose cubes
    root_bone = {"name": "wb_root", "pivot": [0.0, 0.0, 0.0], "cubes": []}
    geo_bones.append(root_bone)

    for b in ordered_bones:
        uid = b["uuid"]
        puid = driver_uuid(uid)
        pname = nodes[puid]["name"] if (puid and puid in nodes) else "wb_root"
        entry: Dict[str, Any] = {
            "name": b["name"],
            "parent": pname,
            "pivot": to_bedrock_pos(b.get("origin", [0.0, 0.0, 0.0])),
        }
        rot = b.get("rotation", [0.0, 0.0, 0.0])
        if count_nonzero_axes(rot) > 0:
            entry["rotation"] = to_bedrock_rot(rot)
        entry["cubes"] = []
        bone_by_uuid[uid] = entry
        geo_bones.append(entry)

    # Track per-bone bounding boxes for headless ServerSkeletonSolver (.mhrig.json)
    bone_bounds: Dict[str, List[float]] = {}

    def expand_bound(bname: str, cfrom: List[float], cto: List[float]) -> None:
        mn = [min(cfrom[i], cto[i]) for i in range(3)]
        mx = [max(cfrom[i], cto[i]) for i in range(3)]
        if bname not in bone_bounds:
            bone_bounds[bname] = mn + mx
        else:
            cur = bone_bounds[bname]
            bone_bounds[bname] = [
                min(cur[0], mn[0]), min(cur[1], mn[1]), min(cur[2], mn[2]),
                max(cur[3], mx[0]), max(cur[4], mx[1]), max(cur[5], mx[2]),
            ]

    for e in doc.get("elements", []):
        if e.get("type", "cube") != "cube":
            continue
        cube_count += 1
        puid = driver_uuid(e["uuid"])
        parent_bone = bone_by_uuid[puid] if (puid and puid in bone_by_uuid) else root_bone
        cfrom = [float(v) for v in e["from"]]
        cto = [float(v) for v in e["to"]]
        size = [r4(cto[i] - cfrom[i]) for i in range(3)]
        # Bedrock origin uses negated X corner
        origin = [r4(-cto[0]), r4(cfrom[1]), r4(cfrom[2])]
        rot = [float(v) for v in e.get("rotation", [0.0, 0.0, 0.0])]
        bb_pivot = [float(v) for v in e.get("origin", [0.0, 0.0, 0.0])]
        pivot = to_bedrock_pos(bb_pivot)
        inflate = float(e.get("inflate", 0.0))
        b_lo, b_hi = rotated_cube_bounds(cfrom, cto, bb_pivot, rot, inflate)
        expand_bound(parent_bone["name"], b_lo, b_hi)

        uv_map: Dict[str, Any] = {}
        for side, fdata in e.get("faces", {}).items():
            t_idx = fdata.get("texture")
            if t_idx is None or not isinstance(t_idx, int) or t_idx >= len(textures):
                continue
            t_meta = textures[t_idx]
            src_w = int(t_meta.get("uv_width", res["width"]))
            src_h = int(t_meta.get("uv_height", res["height"]))
            uv_map[side] = convert_face_uv(fdata, src_w, src_h, tex_w, tex_h)

        cube_obj: Dict[str, Any] = {"origin": origin, "size": size, "uv": uv_map}
        if abs(inflate) > 1e-6:
            cube_obj["inflate"] = r4(inflate)

        nonzero = count_nonzero_axes(rot)
        if nonzero == 1:
            cube_obj["pivot"] = pivot
            cube_obj["rotation"] = to_bedrock_rot(rot)
            parent_bone["cubes"].append(cube_obj)
        elif nonzero >= 2:
            # Wrap multi-axis rotated cube in a zero-offset helper bone for 100% Bedrock/GeckoLib fidelity
            helper_count += 1
            helper_name = f"__rot_{e['name']}_{helper_count}"
            geo_bones.append({
                "name": helper_name,
                "parent": parent_bone["name"],
                "pivot": pivot,
                "rotation": to_bedrock_rot(rot),
                "cubes": [cube_obj],
            })
        else:
            parent_bone["cubes"].append(cube_obj)

    # Prune empty cubes arrays for compact JSON
    for b in geo_bones:
        if not b.get("cubes"):
            b.pop("cubes", None)

    vb_width, vb_height, vb_offset, swept_stats = compute_swept_visible_bounds(
        doc, nodes, parents, crown_scale=crown_scale
    )

    geo = {
        "format_version": "1.12.0",
        "minecraft:geometry": [
            {
                "description": {
                    "identifier": f"geometry.wildsbound.{asset_id}",
                    "texture_width": tex_w,
                    "texture_height": tex_h,
                    "visible_bounds_width": vb_width,
                    "visible_bounds_height": vb_height,
                    "visible_bounds_offset": vb_offset,
                },
                "bones": geo_bones,
            }
        ],
    }

    # Build server headless .mhrig.json (compact OBB extents in meters, 16 BB = 1 m)
    rig_parts = []
    for bname, bnd in bone_bounds.items():
        cx = r4(((bnd[0] + bnd[3]) * 0.5) / 16.0)
        cy = r4(((bnd[1] + bnd[4]) * 0.5) / 16.0)
        cz = r4(((bnd[2] + bnd[5]) * 0.5) / 16.0)
        hx = r4(((bnd[3] - bnd[0]) * 0.5) / 16.0)
        hy = r4(((bnd[4] - bnd[1]) * 0.5) / 16.0)
        hz = r4(((bnd[5] - bnd[2]) * 0.5) / 16.0)
        rig_parts.append({
            "bone": bname,
            "local_center_m": [cx, cy, cz],
            "half_extents_m": [hx, hy, hz],
        })

    mhrig = {
        "schema_version": 1,
        "asset_id": asset_id,
        "units": "meters (16 BB = 1.0 m)",
        "parts": rig_parts,
    }

    stats = {
        "cubes": cube_count,
        "bones": len(geo_bones),
        "multi_axis_wrapped_bones": helper_count,
        "server_rig_parts": len(rig_parts),
        "texture_width": tex_w,
        "texture_height": tex_h,
        "visible_bounds": [vb_width, vb_height, vb_offset[1]],
        **swept_stats,
    }
    return geo, mhrig, stats


def build_mhskin(
    doc: Dict[str, Any],
    nodes: Dict[str, Dict[str, Any]],
    parents: Dict[str, Optional[str]],
    asset_id: str,
) -> Optional[Dict[str, Any]]:
    """Extract armature_bone weighted meshes for GeoSkinnedMembraneLayer (RFC-0004)."""
    meshes = []
    textures = doc.get("textures", [])
    res = doc.get("resolution", {"width": 256, "height": 256})

    for e in doc.get("elements", []):
        if e.get("type") != "mesh":
            continue
        puid = parents.get(e["uuid"])
        if not puid or nodes.get(puid, {}).get("type") != "armature":
            continue
        arm_bones = [
            b for b in doc.get("elements", [])
            if b.get("type") == "armature_bone" and parents.get(b["uuid"]) == puid
        ]
        prefix = e["uuid"][:6] + ":"
        origin = [float(v) for v in e.get("origin", [0.0, 0.0, 0.0])]
        v_keys = list(e.get("vertices", {}).keys())
        v_index = {k: i for i, k in enumerate(v_keys)}
        verts = []
        weights = []
        for k in v_keys:
            co = e["vertices"][k]
            verts.append(r4_vec([(co[0] + origin[0]) / 16.0, (co[1] + origin[1]) / 16.0, (co[2] + origin[2]) / 16.0]))
            w_pairs = []
            for b in arm_bones:
                w = float(b.get("vertex_weights", {}).get(prefix + k, 0.0))
                if w > 1e-6:
                    w_pairs.append([b["name"], w])
            w_pairs.sort(key=lambda x: -x[1])
            w_pairs = w_pairs[:4]
            total_w = sum(p[1] for p in w_pairs)
            if total_w > 0:
                w_pairs = [[n, r4(w / total_w)] for n, w in w_pairs]
            weights.append(w_pairs)

        faces = []
        for f in e.get("faces", {}).values():
            f_verts = [v_index[vk] for vk in f.get("vertices", []) if vk in v_index]
            if len(f_verts) < 3:
                continue
            t_idx = f.get("texture", 0)
            tw = float(textures[t_idx].get("uv_width", res["width"])) if isinstance(t_idx, int) and t_idx < len(textures) else float(res["width"])
            th = float(textures[t_idx].get("uv_height", res["height"])) if isinstance(t_idx, int) and t_idx < len(textures) else float(res["height"])
            f_uv = [r4_vec([f["uv"][vk][0] / tw, f["uv"][vk][1] / th]) for vk in f["vertices"] if vk in v_index]
            faces.append({"indices": f_verts, "uv": f_uv, "texture": t_idx})

        meshes.append({
            "name": e["name"],
            "vertex_count": len(verts),
            "face_count": len(faces),
            "vertices_m": verts,
            "weights": weights,
            "faces": faces,
        })

    if not meshes:
        return None
    return {"schema_version": 1, "asset_id": asset_id, "skinned_meshes": meshes}


def build_geckolib_animations(doc: Dict[str, Any], nodes: Dict[str, Dict[str, Any]], asset_id: str) -> Dict[str, Any]:
    anims_out: Dict[str, Any] = {}
    for clip in doc.get("animations", []):
        cname = f"animation.wildsbound.{asset_id}.{clip['name']}"
        loop_mode = clip.get("loop", "once")
        loop_val: Any = True if loop_mode == "loop" else ("hold_on_last_frame" if loop_mode == "hold" else False)
        bones_anim: Dict[str, Any] = {}

        for uid, animator in clip.get("animators", {}).items():
            bname = nodes[uid]["name"] if uid in nodes else animator.get("name", uid)
            ch_map: Dict[str, Dict[str, Any]] = {}
            by_ch: Dict[str, List[Dict[str, Any]]] = {}
            for kf in animator.get("keyframes", []):
                ch = kf.get("channel")
                if ch in ("rotation", "position", "scale") and kf.get("data_points"):
                    by_ch.setdefault(ch, []).append(kf)

            def conv_dp(ch_name: str, dp_obj: Dict[str, Any]) -> List[float]:
                v = [float(dp_obj.get("x", 0.0)), float(dp_obj.get("y", 0.0)), float(dp_obj.get("z", 0.0))]
                if ch_name == "rotation":
                    return to_bedrock_rot(v)
                if ch_name == "position":
                    return to_bedrock_pos(v)
                return r4_vec(v)

            for ch, ks in by_ch.items():
                ks_sorted = sorted(ks, key=lambda x: float(x.get("time", 0.0)))
                prev_interp = "linear"
                prev_post: Optional[List[float]] = None
                for kf in ks_sorted:
                    dps = kf["data_points"]
                    t_key = str(r4(float(kf.get("time", 0.0))))
                    if len(dps) >= 2:
                        v_pre = conv_dp(ch, dps[0])
                        v_post = conv_dp(ch, dps[1])
                        val: Any = {"pre": v_pre, "post": v_post} if v_pre != v_post else v_post
                        cur_post = v_post
                    else:
                        v_cur = conv_dp(ch, dps[0])
                        if prev_interp == "step" and prev_post is not None and v_cur != prev_post:
                            val = {"pre": prev_post, "post": v_cur}
                        else:
                            val = v_cur
                        cur_post = v_cur
                    ch_map.setdefault(ch, {})[t_key] = val
                    prev_interp = str(kf.get("interpolation", "linear"))
                    prev_post = cur_post
            if ch_map:
                bones_anim[bname] = ch_map

        anims_out[cname] = {
            "loop": loop_val,
            "animation_length": r4(float(clip.get("length", 0.0))),
            "bones": bones_anim,
        }

    return {"format_version": "1.8.0", "animations": anims_out}


def load_gray(path: Optional[Path], size: Tuple[int, int], fill: int) -> np.ndarray:
    if path and path.exists():
        im = Image.open(path).convert("L")
        if im.size != size:
            im = im.resize(size, Image.Resampling.NEAREST)
        return np.asarray(im, dtype=np.uint8)
    return np.full((size[1], size[0]), fill, dtype=np.uint8)


def compile_labpbr(
    doc: Dict[str, Any],
    textures_dir: Optional[Path],
    out_tex_dir: Path,
    asset_id: str,
    metal_lut_id: Optional[int] = None,
) -> Tuple[Dict[str, Any], Image.Image]:
    """Pack V2/V3 6-channel PBR maps into Iris LabPBR 1.3 (_n.png, _s.png) + .mcmeta."""
    out_tex_dir.mkdir(parents=True, exist_ok=True)
    emitted: Dict[str, Any] = {}

    albedo_path = (textures_dir / "albedo.png") if textures_dir else None
    if albedo_path and albedo_path.exists():
        albedo_im = Image.open(albedo_path).convert("RGBA")
    elif doc.get("textures"):
        src = doc["textures"][0].get("source", "")
        raw = base64.b64decode(src.split(",", 1)[1])
        albedo_im = Image.open(io.BytesIO(raw)).convert("RGBA")
    else:
        raise ValueError("No albedo texture found in --textures-dir or .bbmodel")

    size = albedo_im.size
    albedo_out = out_tex_dir / f"{asset_id}.png"
    albedo_im.save(albedo_out, format="PNG", optimize=True)
    emitted["albedo"] = str(albedo_out)

    # _n.png (LabPBR 1.3: R=normalX, G=normalY (+Y), B=AO(255), A=height)
    normal_path = (textures_dir / "normal.png") if textures_dir else None
    height_path = (textures_dir / "height.png") if textures_dir else None
    if normal_path and normal_path.exists():
        n_im = Image.open(normal_path).convert("RGB")
        if n_im.size != size:
            n_im = n_im.resize(size, Image.Resampling.NEAREST)
        n_arr = np.asarray(n_im, dtype=np.uint8)
        nx, ny = n_arr[:, :, 0], n_arr[:, :, 1]
    else:
        nx = np.full((size[1], size[0]), 128, dtype=np.uint8)
        ny = np.full((size[1], size[0]), 128, dtype=np.uint8)
    ao = np.full((size[1], size[0]), 255, dtype=np.uint8)
    height = load_gray(height_path, size, 128)
    lab_n = np.stack([nx, ny, ao, height], axis=-1)
    n_out = out_tex_dir / f"{asset_id}_n.png"
    Image.fromarray(lab_n).save(n_out, format="PNG", optimize=True)
    emitted["labpbr_n"] = str(n_out)

    # _s.png (LabPBR 1.3: R=smoothness, G=F0[10..60]|metal[238..254], B=porosity(0), A=emissive[1..254, 255=none])
    rough = load_gray((textures_dir / "roughness.png") if textures_dir else None, size, 160)
    metal = load_gray((textures_dir / "metallic.png") if textures_dir else None, size, 0)
    smooth = (255 - rough.astype(np.int16)).clip(0, 255).astype(np.uint8)

    # Map metallic >= 180 into LabPBR generic albedo-tinted metal range (238..254); dielectrics into 10..60
    f0 = encode_labpbr_f0(metal, metal_lut_id=metal_lut_id)
    porosity = np.zeros((size[1], size[0]), dtype=np.uint8)

    emissive_path = (textures_dir / "emissive.png") if textures_dir else None
    if emissive_path and emissive_path.exists():
        e_im = Image.open(emissive_path).convert("RGB")
        if e_im.size != size:
            e_im = e_im.resize(size, Image.Resampling.NEAREST)
        e_lum = np.asarray(e_im, dtype=np.uint8).max(axis=-1)
        # LabPBR rule: alpha == 255 means ZERO emission; 1..254 encodes emission strength!
        lab_em = np.where(e_lum > 8, np.clip(e_lum, 1, 254), 255).astype(np.uint8)
    else:
        lab_em = np.full((size[1], size[0]), 255, dtype=np.uint8)

    lab_s = np.stack([smooth, f0, porosity, lab_em], axis=-1)
    s_out = out_tex_dir / f"{asset_id}_s.png"
    Image.fromarray(lab_s).save(s_out, format="PNG", optimize=True)
    emitted["labpbr_s"] = str(s_out)

    # Optional 10fps animated emissive strip (e.g. jet_emissive.png / emissive_anim.png)
    if textures_dir:
        anim_src = None
        for cand in ("jet_emissive.png", "emissive_anim.png"):
            p = textures_dir / cand
            if p.exists():
                anim_src = p
                break
        if anim_src:
            aim = Image.open(anim_src).convert("RGB")
            anim_out = out_tex_dir / f"{asset_id}_emissive_anim.png"
            aim.save(anim_out, format="PNG", optimize=True)
            mcmeta = out_tex_dir / f"{asset_id}_emissive_anim.png.mcmeta"
            mcmeta.write_text(
                json.dumps({"animation": {"frametime": 2, "interpolate": False}}, indent=2) + "\n",
                encoding="utf-8",
            )
            emitted["emissive_anim"] = str(anim_out)
            emitted["emissive_mcmeta"] = str(mcmeta)

    return emitted, albedo_im


def emit_block_prop_client_item(
    doc: Dict[str, Any],
    albedo_im: Image.Image,
    assets_ns_dir: Path,
    namespace: str,
    asset_id: str,
) -> Dict[str, str]:
    """Ensure every --kind block 3D prop has NeoForge 26.1 items/<id>.json, models/item/<id>.json, and 32x32 icon."""
    icon_path = assets_ns_dir / "textures" / "item" / f"{asset_id}.png"
    if not icon_path.exists():
        icon_path.parent.mkdir(parents=True, exist_ok=True)
        render_block_item_icon_32(doc, albedo_im).save(icon_path, format="PNG", optimize=True)

    model_item_path = assets_ns_dir / "models" / "item" / f"{asset_id}.json"
    if not model_item_path.exists():
        model_item_path.parent.mkdir(parents=True, exist_ok=True)
        model_item_path.write_text(
            json.dumps(
                {
                    "parent": "minecraft:item/generated",
                    "textures": {"layer0": f"{namespace}:item/{asset_id}"},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    client_item_path = assets_ns_dir / "items" / f"{asset_id}.json"
    if not client_item_path.exists():
        client_item_path.parent.mkdir(parents=True, exist_ok=True)
        client_item_path.write_text(
            json.dumps(
                {
                    "model": {
                        "type": "minecraft:model",
                        "model": f"{namespace}:item/{asset_id}",
                    }
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return {
        "client_item": str(client_item_path),
        "item_model": str(model_item_path),
        "item_icon": str(icon_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Blockbench .bbmodel into Wildsbound GeckoLib 5 + LabPBR assets.")
    parser.add_argument("--input", required=True, type=Path, help="Input .bbmodel file path")
    parser.add_argument("--textures-dir", type=Path, default=None, help="Optional directory containing V2/V3 6-channel PBR PNGs")
    parser.add_argument("--namespace", default="wildsbound_combat", help="Target MC resource namespace")
    parser.add_argument("--asset-id", required=True, help="Target lowercase asset identifier (e.g. wyvern_ignition)")
    parser.add_argument("--kind", choices=["weapon", "entity", "monster", "companion", "armor", "block"], default="weapon")
    parser.add_argument("--out", required=True, type=Path, help="Output root directory")
    parser.add_argument("--crown-scale", type=float, default=1.35, help="Max entity/prop uniform scale for visible_bounds safety")
    parser.add_argument("--metal-lut", type=int, default=None, help="Optional explicit LabPBR metal LUT ID (230..237)")
    parser.add_argument("--geckolib-layout", choices=["v5", "legacy"], default="v5", help="GeckoLib resource path layout")
    parser.add_argument("--no-block-item", action="store_true", help="Skip generating items/<id>.json for state-only --kind block variants")
    args = parser.parse_args()

    doc = json.loads(args.input.read_bytes())
    nodes, parents, ordered_bones = parse_outliner(doc)

    geo, mhrig, stats = build_geckolib_geo(doc, nodes, parents, ordered_bones, args.asset_id, crown_scale=args.crown_scale)
    anims = build_geckolib_animations(doc, nodes, args.asset_id)
    mhskin = build_mhskin(doc, nodes, parents, args.asset_id)

    assets_ns_dir = args.out / "assets" / args.namespace
    if args.geckolib_layout == "v5":
        geo_path = assets_ns_dir / "geckolib" / "models" / args.kind / f"{args.asset_id}.geo.json"
        anim_path = assets_ns_dir / "geckolib" / "animations" / args.kind / f"{args.asset_id}.animation.json"
    else:
        geo_path = assets_ns_dir / "geo" / args.kind / f"{args.asset_id}.geo.json"
        anim_path = assets_ns_dir / "animations" / args.kind / f"{args.asset_id}.animation.json"
    rig_path = args.out / "data" / args.namespace / "wildsbound" / "rigs" / f"{args.asset_id}.mhrig.json"
    tex_dir = assets_ns_dir / "textures" / args.kind

    for p, payload in [(geo_path, geo), (anim_path, anims), (rig_path, mhrig)]:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    skin_path_str = None
    if mhskin is not None:
        skin_path = assets_ns_dir / "skin" / args.kind / f"{args.asset_id}.mhskin.json"
        skin_path.parent.mkdir(parents=True, exist_ok=True)
        skin_path.write_text(json.dumps(mhskin, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        skin_path_str = str(skin_path)

    tex_report, albedo_im = compile_labpbr(doc, args.textures_dir, tex_dir, args.asset_id, metal_lut_id=args.metal_lut)
    item_report: Dict[str, str] = {}
    if args.kind == "block" and not args.no_block_item:
        item_report = emit_block_prop_client_item(doc, albedo_im, assets_ns_dir, args.namespace, args.asset_id)

    summary = {
        "asset_id": args.asset_id,
        "kind": args.kind,
        "geckolib_layout": args.geckolib_layout,
        "stats": stats,
        "animations_count": len(anims["animations"]),
        "skinned_meshes": len(mhskin["skinned_meshes"]) if mhskin else 0,
        "outputs": {
            "geo": str(geo_path),
            "animations": str(anim_path),
            "server_rig": str(rig_path),
            "mhskin": skin_path_str,
            **tex_report,
            **item_report,
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
