#!/usr/bin/env python3
"""Clean-room Biomechanical Kinematics & Modular Boss Primitives (Apache-2.0).

Designed for Wildsbound MC-3D v4.4 (`mc_kinematics.py` v1.0.0).
Provides strictly mathematical/physical animation and sub-assembly helpers
(zero aesthetic handcuffs):
  - Monotonic head-to-tail traveling waves (prevents reversed backward swimming)
  - Shortest-arc Euler keyframe unwrapping (prevents wing gimbal flips)
  - Planted-foot root-Y grounding solver (replaces blind global min_y lift hacks)
  - Per-bone anatomical timestamp staggering (eliminates frozen-statue sync)
  - Dual-shell skinned wing area distortion checker ([0.35x, 2.20x])
  - 2-tier stepped tapered cuboid thorn/crystal cluster generator
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

__version__ = "1.0.0"


def traveling_wave(
    chain_len: int,
    phase_rad: float,
    amp_start_deg: float = 4.0,
    amp_end_deg: float = 22.0,
    total_phase_lag_rad: float = 2.0 * math.pi,
    direction: str = "head_to_tail",
) -> list[float]:
    """Compute anatomical traveling-wave angles (degrees) along a spine/tail chain.

    For forward propulsion (`direction="head_to_tail"`), distal segments strictly
    LAG proximal segments via `sin(phase_rad - k * s_i)` so the wave travels
    from head -> neck -> torso -> tail tip (NEVER `phase_rad + k * s_i`!).
    """
    if chain_len <= 0:
        return []
    if chain_len == 1:
        return [round(float(amp_start_deg) * math.sin(phase_rad), 4)]
    sign = -1.0 if direction == "head_to_tail" else 1.0
    out: list[float] = []
    for i in range(chain_len):
        s = i / float(chain_len - 1)
        amp = amp_start_deg + (amp_end_deg - amp_start_deg) * (s ** 1.15)
        ang = amp * math.sin(phase_rad + sign * total_phase_lag_rad * s)
        out.append(round(ang, 4))
    return out


def verify_wave_phase_sign(
    samples_by_segment: Sequence[Sequence[float]],
    dt: float = 1.0 / 24.0,
) -> dict[str, Any]:
    """Verify via cross-correlation peak lag that a wave propagates from segment 0 -> N-1."""
    n_seg = len(samples_by_segment)
    if n_seg < 2:
        return {"ok": True, "lags_frames": [], "direction": "trivial"}
    lags: list[int] = []
    n_t = min(len(s) for s in samples_by_segment)
    if n_t < 6:
        return {"ok": False, "lags_frames": [], "reason": "too_few_samples"}
    max_lag = max(1, n_t // 3)
    for i in range(n_seg - 1):
        a = [float(v) for v in samples_by_segment[i][:n_t]]
        b = [float(v) for v in samples_by_segment[i + 1][:n_t]]
        # Positive lag d means b(t) ~= a(t - d) -> wave travels forward from i to i+1
        best_d, best_corr = 0, -1e18
        for d in range(-max_lag, max_lag + 1):
            corr = sum(a[(t - d) % n_t] * b[t] for t in range(n_t))
            if corr > best_corr:
                best_corr = corr
                best_d = d
        lags.append(best_d)
    forward_pairs = sum(1 for d in lags if d > 0)
    backward_pairs = sum(1 for d in lags if d < 0)
    ok = forward_pairs >= max(1, (len(lags) + 1) // 2) and backward_pairs == 0
    return {
        "ok": ok,
        "lags_frames": lags,
        "forward_pairs": forward_pairs,
        "backward_pairs": backward_pairs,
        "dt": dt,
    }


def euler_unwrap_keyframes(
    rot_seq: Sequence[Sequence[float]],
    max_step_deg: float = 85.0,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Unwrap ZYX Euler rotation keyframes along the continuous shortest arc.

    Prevents 360-degree wrap jumps and reports any remaining per-step delta
    exceeding `max_step_deg` (which signals gimbal-lock risk on wings/limbs).
    """
    if not rot_seq:
        return [], {"ok": True, "max_step_deg": 0.0, "violations": []}
    out: list[list[float]] = [[round(float(v), 4) for v in rot_seq[0]]]
    worst = 0.0
    violations: list[dict[str, Any]] = []
    for idx in range(1, len(rot_seq)):
        prev = out[-1]
        cur = [float(v) for v in rot_seq[idx]]
        unwrapped = []
        for ax in range(3):
            diff = (cur[ax] - prev[ax] + 180.0) % 360.0 - 180.0
            val = prev[ax] + diff
            step = abs(val - prev[ax])
            if step > worst:
                worst = step
            if step > max_step_deg:
                violations.append({"frame_idx": idx, "axis": ax, "step_deg": round(step, 2)})
            unwrapped.append(round(val, 4))
        out.append(unwrapped)
    return out, {"ok": len(violations) == 0, "max_step_deg": round(worst, 3), "violations": violations}


def solve_planted_root_y(
    fk_foot_min_y: Callable[[float], dict[str, float]],
    planted_foot_bones: Sequence[str],
    target_y: float = 0.0,
    current_root_y: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """Solve `root.posY` strictly from designated planted stance foot bones.

    Replaces blind global-min_y lifting (which lifts off stray wingtips/jaws).
    """
    if not planted_foot_bones:
        return round(float(current_root_y), 4), {}
    foot_ys = fk_foot_min_y(current_root_y)
    active = {b: float(foot_ys[b]) for b in planted_foot_bones if b in foot_ys}
    if not active:
        return round(float(current_root_y), 4), {}
    lowest_planted = min(active.values())
    delta = target_y - lowest_planted
    solved_y = round(float(current_root_y) + delta, 4)
    adjusted = {b: round(v + delta, 4) for b, v in active.items()}
    return solved_y, adjusted


def stagger_chain_timestamps(
    base_times: Sequence[float],
    chain_bones: Sequence[str],
    lag_sec_per_bone: float = 2.0 / 24.0,
    duration: float = 1.0,
    loop: bool = True,
    fps: int = 24,
) -> dict[str, list[float]]:
    """Generate per-bone staggered 24fps-snapped keyframe timestamps along an anatomical chain."""
    out: dict[str, list[float]] = {}
    step = 1.0 / float(fps)
    for idx, bone in enumerate(chain_bones):
        offset = idx * lag_sec_per_bone
        ts: list[float] = []
        for t in base_times:
            nt = float(t) + offset
            if loop and duration > 0:
                nt = nt % duration
            else:
                nt = min(duration, max(0.0, nt))
            snapped = round(round(nt / step) * step, 4)
            if snapped not in ts:
                ts.append(snapped)
        ts.sort()
        out[bone] = ts
    return out


def verify_staggered_timestamps(animators: dict[str, Any]) -> dict[str, Any]:
    """Check that multi-bone clips do not lock 100% of bones to identical timestamps."""
    sig_to_bones: dict[tuple[float, ...], list[str]] = {}
    for bname, adata in (animators or {}).items():
        kfs = adata.get("keyframes", []) if isinstance(adata, dict) else []
        times = tuple(sorted({round(float(kf.get("time", 0.0)), 4) for kf in kfs}))
        if len(times) >= 2:
            sig_to_bones.setdefault(times, []).append(bname)
    unique_schedules = len(sig_to_bones)
    total_moving_bones = sum(len(v) for v in sig_to_bones.values())
    ok = total_moving_bones < 3 or unique_schedules >= 2
    return {
        "ok": ok,
        "unique_schedules": unique_schedules,
        "moving_bones": total_moving_bones,
    }


def check_wing_quad_ratios(
    rest_areas: Sequence[float],
    posed_areas: Sequence[float],
    min_ratio: float = 0.35,
    max_ratio: float = 2.20,
) -> dict[str, Any]:
    """Verify dual-shell skinned wing/fin membrane quad area distortion stays bounded."""
    if len(rest_areas) != len(posed_areas) or not rest_areas:
        return {"ok": False, "reason": "mismatched_or_empty_areas"}
    ratios = []
    flips = 0
    for r, p in zip(rest_areas, posed_areas):
        if r <= 1e-6:
            continue
        if p <= 0.0:
            flips += 1
        ratios.append(p / r)
    if not ratios:
        return {"ok": False, "reason": "no_valid_rest_quads"}
    lo, hi = min(ratios), max(ratios)
    ok = flips == 0 and lo >= min_ratio and hi <= max_ratio
    return {
        "ok": ok,
        "min_ratio": round(lo, 4),
        "max_ratio": round(hi, 4),
        "flipped_quads": flips,
        "quad_count": len(ratios),
    }


def build_tapered_spike_cluster(
    origin: Sequence[float],
    count: int = 5,
    length_range: tuple[float, float] = (3.5, 6.5),
    base_thick: float = 1.2,
    tip_ratio: float = 0.52,
    fan_spread_deg: float = 38.0,
    sweep_pitch_deg: float = -32.0,
    prefix: str = "spike",
) -> list[dict[str, Any]]:
    """Build 2-tier stepped tapered cuboid thorns/crystals (zero bare multi-axis cubes).

    Replaces uniform popsicle-stick bars with a broad root prism + narrower sharp
    tip prism wrapped cleanly under a single-axis rotated bone parent spec.
    """
    ox, oy, oz = [float(v) for v in origin]
    items: list[dict[str, Any]] = []
    for i in range(max(1, count)):
        u = 0.5 if count == 1 else i / float(count - 1)
        length = length_range[0] + (length_range[1] - length_range[0]) * (1.0 - abs(2.0 * u - 1.0) * 0.55)
        yaw = (u - 0.5) * fan_spread_deg
        root_h = round(length * 0.58, 4)
        tip_h = round(length * 0.46, 4)
        bw = round(base_thick, 4)
        tw = round(max(0.35, base_thick * tip_ratio), 4)
        # Single-axis child cubes nested inside parent pivot -> 0 bare multi-axis cubes
        items.append({
            "bone": f"{prefix}_{i+1:02d}",
            "origin": [round(ox, 4), round(oy, 4), round(oz, 4)],
            "rotation": [round(sweep_pitch_deg, 2), round(yaw, 2), 0.0],
            "cubes": [
                {
                    "name": f"{prefix}_{i+1:02d}_root",
                    "from": [round(ox - bw * 0.5, 4), round(oy, 4), round(oz - bw * 0.5, 4)],
                    "to": [round(ox + bw * 0.5, 4), round(oy + root_h, 4), round(oz + bw * 0.5, 4)],
                },
                {
                    "name": f"{prefix}_{i+1:02d}_tip",
                    "from": [round(ox - tw * 0.5, 4), round(oy + root_h - 0.25, 4), round(oz - tw * 0.5, 4)],
                    "to": [round(ox + tw * 0.5, 4), round(oy + root_h + tip_h - 0.25, 4), round(oz + tw * 0.5, 4)],
                },
            ],
        })
    return items
