"""SYSTMS-POSE engine_face_rig -- Simplified musical/procedural Goliath-308 facial feature rig.
16 intuitive macro levers designed for driving coordinated expressions from music stems,
LFOs, beats, and curves (e.g., Cadbury dancing eyebrows) without CGI-level complexity."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .core import curves as C
from .core import goliath308 as G

SYMMETRY_MODES = ("off", "mirror_l_to_r", "opposite_l_to_r")

# Control table: name -> (default, lo, hi)
RIG_PARAMS: dict[str, tuple[float, float, float]] = {
    "brow_l_lift":   (0.0, -1.5, 1.5),
    "brow_r_lift":   (0.0, -1.5, 1.5),
    "brow_furrow":   (0.0, -1.5, 1.5),
    "brow_wave":     (0.0, -1.5, 1.5),
    "eye_l_open":    (0.0, -1.5, 1.5),
    "eye_r_open":    (0.0, -1.5, 1.5),
    "eye_squint":    (0.0,  0.0, 1.5),
    "gaze_x":        (0.0, -1.5, 1.5),
    "gaze_y":        (0.0, -1.5, 1.5),
    "mouth_open":    (0.0,  0.0, 1.5),
    "mouth_smile":   (0.0, -1.5, 1.5),
    "mouth_pucker":  (0.0, -1.5, 1.5),
    "mouth_shift_x": (0.0, -1.5, 1.5),
    "lip_sneer":     (0.0, -1.5, 1.5),
    "nose_scrunch":  (0.0,  0.0, 1.5),
    "ear_wiggle":    (0.0, -1.5, 1.5),
}


def deform_face_frame(
    base_kps: np.ndarray,
    base_sc: np.ndarray,
    ctrl: dict[str, float],
    intensity: float = 1.0,
    pupil_mode: str = "derive_from_iris",
) -> tuple[np.ndarray, np.ndarray]:
    """Apply simplified macro facial controls onto a single Goliath-308 frame (308, 2) + (308,)."""
    o, x_ax, y_ax, s, _ = G.cranial_frame(base_kps, base_sc)
    uv = G.to_canonical(base_kps, o, x_ax, y_ax, s)
    sc = base_sc.copy()
    g_int = float(intensity)

    def get(name: str) -> float:
        return float(ctrl.get(name, 0.0)) * g_int

    # ---- 1. Eyebrows: independent L/R lift, furrow, and Cadbury wave ----
    furrow = get("brow_furrow")
    wave = get("brow_wave")
    for side, brow_up, brow_lo, crease, lift_key in (
        ("l", G.GROUPS["l_brow_upper"], G.GROUPS["l_brow_lower"], G.GROUPS["l_eye_crease"], "brow_l_lift"),
        ("r", G.GROUPS["r_brow_upper"], G.GROUPS["r_brow_lower"], G.GROUPS["r_eye_crease"], "brow_r_lift"),
    ):
        lift = get(lift_key)
        if abs(lift) < 1e-5 and abs(furrow) < 1e-5 and abs(wave) < 1e-5:
            continue
        sgn = 1.0 if side == "l" else -1.0
        for seq in (brow_up, brow_lo):
            n = len(seq)
            for j, idx in enumerate(seq):
                t = j / max(1, n - 1)  # 0 = inner, 1 = outer
                arch = 0.65 + 0.55 * math.sin(t * math.pi)
                dy = -lift * 0.17 * arch
                inner_w = (1.0 - t) ** 1.6
                dy += furrow * 0.11 * inner_w
                dx = -sgn * furrow * 0.09 * inner_w
                dy += -wave * 0.13 * math.cos(t * math.pi)
                uv[idx, 0] += dx
                uv[idx, 1] += dy
        for idx in crease:
            uv[idx, 1] += -lift * 0.048 + furrow * 0.030

    # ---- 2. Eyes: independent open/blink, squint, and clamped iris gaze ----
    squint = max(0.0, get("eye_squint"))
    gaze_x = get("gaze_x")
    gaze_y = get("gaze_y")

    for inner_i, outer_i, up_lid, crease, lo_lid, iris_ids, open_key in (
        (96, 97, G.GROUPS["l_eye_upper_lid"], G.GROUPS["l_eye_crease"], G.GROUPS["l_eye_lower_lid"], G.GROUPS["l_iris"], "eye_l_open"),
        (120, 121, G.GROUPS["r_eye_upper_lid"], G.GROUPS["r_eye_crease"], G.GROUPS["r_eye_lower_lid"], G.GROUPS["r_iris"], "eye_r_open"),
    ):
        e_open = get(open_key)
        c_in, c_out = uv[inner_i], uv[outer_i]
        eye_w = max(0.08, float(np.linalg.norm(c_out - c_in)))
        dx_eye = float(c_out[0] - c_in[0])
        dx_safe = dx_eye if abs(dx_eye) > 1e-5 else 1e-5

        lo_mean_y = float(np.mean(uv[lo_lid, 1]))
        up_mean_y = float(np.mean(uv[up_lid, 1]))
        eye_h = max(0.03, lo_mean_y - up_mean_y)

        def _lid_prof(pt: np.ndarray) -> tuple[float, float]:
            u_t = float(np.clip((pt[0] - c_in[0]) / dx_safe, 0.0, 1.0))
            mid_y = float(c_in[1] * (1.0 - u_t) + c_out[1] * u_t)
            return u_t, mid_y

        if e_open < -1e-5:
            blink = min(1.0, -e_open)
            for idx in up_lid:
                u_t, mid_y = _lid_prof(uv[idx])
                meet_y = mid_y + (lo_mean_y - mid_y) * 0.45
                uv[idx, 1] = uv[idx, 1] * (1.0 - blink) + meet_y * blink
            for idx in crease:
                u_t, _ = _lid_prof(uv[idx])
                uv[idx, 1] += blink * eye_h * 0.55 * math.sin(u_t * math.pi)
            for idx in lo_lid:
                u_t, mid_y = _lid_prof(uv[idx])
                meet_y = mid_y + (lo_mean_y - mid_y) * 0.45
                uv[idx, 1] = uv[idx, 1] * (1.0 - blink * 0.35) + meet_y * (blink * 0.35)
            # Compress iris smoothly inside closed lid and fade out when tightly shut
            ic = uv[iris_ids[0]].copy()
            for idx in iris_ids:
                uv[idx, 1] = ic[1] + (uv[idx, 1] - ic[1]) * max(0.05, 1.0 - blink * 0.95)
                if blink > 0.72:
                    sc[idx] *= max(0.0, 1.0 - (blink - 0.72) / 0.25)
        elif e_open > 1e-5:
            for idx in up_lid:
                u_t, _ = _lid_prof(uv[idx])
                uv[idx, 1] -= e_open * 0.085 * math.sin(u_t * math.pi)
            for idx in crease:
                u_t, _ = _lid_prof(uv[idx])
                uv[idx, 1] -= e_open * 0.075 * math.sin(u_t * math.pi)
            for idx in lo_lid:
                u_t, _ = _lid_prof(uv[idx])
                uv[idx, 1] += e_open * 0.032 * math.sin(u_t * math.pi)

        if squint > 1e-5:
            for idx in lo_lid:
                u_t, _ = _lid_prof(uv[idx])
                uv[idx, 1] -= squint * 0.055 * math.sin(u_t * math.pi)

        if abs(gaze_x) > 1e-5 or abs(gaze_y) > 1e-5:
            # Clamp gaze shift so iris always remains anatomically inside socket
            gx = float(np.clip(gaze_x, -1.25, 1.25)) * eye_w * 0.23
            gy = float(np.clip(gaze_y, -1.25, 1.25)) * eye_h * 0.38
            uv[iris_ids, 0] += gx
            uv[iris_ids, 1] += gy

    # ---- 3. Mouth & Jaw: pucker, smile/frown, open+chin drop, shift_x, Elvis sneer ----
    m_open = max(0.0, get("mouth_open"))
    m_smile = get("mouth_smile")
    m_pucker = get("mouth_pucker")
    m_shift = get("mouth_shift_x")
    m_sneer = get("lip_sneer")

    mc_x = 0.5 * float(uv[188, 0] + uv[189, 0])
    mc_y = 0.5 * float(uv[190, 1] + uv[191, 1])
    mw = max(0.15, float(abs(uv[189, 0] - uv[188, 0])))

    all_lips = list(range(188, 220))
    upper_lips = G.GROUPS["upper_outer_lip"] + G.GROUPS["upper_inner_lip"]
    lower_lips = G.GROUPS["lower_outer_lip"] + G.GROUPS["lower_inner_lip"]

    if abs(m_pucker) > 1e-5:
        sx = max(0.45, 1.0 - 0.40 * m_pucker)
        sy = 1.0 + 0.28 * max(0.0, m_pucker)
        uv[all_lips, 0] = mc_x + (uv[all_lips, 0] - mc_x) * sx
        uv[all_lips, 1] = mc_y + (uv[all_lips, 1] - mc_y) * sy

    if abs(m_smile) > 1e-5:
        for idx in all_lips:
            d = abs(float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6)
            w_c = min(1.0, d) ** 1.35
            uv[idx, 1] -= m_smile * 0.14 * w_c
            uv[idx, 0] += math.copysign(1.0, float(uv[idx, 0]) - mc_x) * max(0.0, m_smile) * 0.10 * w_c
        if m_smile > 0.0:
            uv[G.GROUPS["l_eye_lower_lid"] + G.GROUPS["r_eye_lower_lid"], 1] -= m_smile * 0.022

    if m_open > 1e-5:
        for idx in lower_lips:
            d = abs(float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6)
            arc = math.cos(min(1.0, d) * math.pi * 0.45)
            uv[idx, 1] += m_open * 0.44 * arc
        for idx in upper_lips:
            d = abs(float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6)
            arc = math.cos(min(1.0, d) * math.pi * 0.45)
            uv[idx, 1] -= m_open * 0.06 * arc
        for idx in G.GROUPS["mouth_corners"]:
            uv[idx, 1] += m_open * 0.07
            uv[idx, 0] = mc_x + (uv[idx, 0] - mc_x) * (1.0 - 0.12 * min(1.2, m_open))
        uv[76, 1] += m_open * 0.34
        uv[77, 1] += m_open * 0.36

    if abs(m_shift) > 1e-5:
        uv[all_lips, 0] += m_shift * 0.14
        uv[76, 0] += m_shift * 0.07
        uv[77, 0] += m_shift * 0.05

    if abs(m_sneer) > 1e-5:
        side_sgn = 1.0 if m_sneer > 0 else -1.0
        amt = abs(m_sneer)
        for idx in upper_lips:
            x_rel = (float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6) * side_sgn
            if x_rel > -0.15:
                w_sn = math.sin(min(1.0, max(0.0, (x_rel + 0.15) / 1.15)) * math.pi)
                uv[idx, 1] -= amt * 0.11 * w_sn

    # ---- 4. Nose scrunch & Ear wiggle ----
    scrunch = max(0.0, get("nose_scrunch"))
    if scrunch > 1e-5:
        nb_c = uv[179].copy()
        uv[G.GROUPS["nose_base"], 1] -= scrunch * 0.065
        uv[G.GROUPS["nose_base"], 0] = nb_c[0] + (uv[G.GROUPS["nose_base"], 0] - nb_c[0]) * (1.0 + 0.14 * scrunch)
        uv[72, 1] -= scrunch * 0.04

    wiggle = get("ear_wiggle")
    if abs(wiggle) > 1e-5:
        for ear_ids, sgn in ((G.GROUPS["l_ear"], 1.0), (G.GROUPS["r_ear"], -1.0)):
            uv[ear_ids, 1] -= wiggle * 0.085
            uv[ear_ids, 0] += sgn * abs(wiggle) * 0.035

    out_k = G.from_canonical(uv, o, x_ax, y_ax, s)
    out_k[:70] = base_kps[:70]
    out_k, sc = G.apply_pupil_mode(out_k, sc, mode=pupil_mode)
    G.sync_coarse_head(out_k, sc)
    return out_k, sc


def _resolve_shifted(
    val: Any,
    sf: int,
    F: int,
    lo: float,
    hi: float,
    timing_offset_frames: float,
    what: str,
    warnings: list[str],
) -> tuple[np.ndarray, bool, str]:
    """Resolve a global-frame curve with optional sub-frame timing shift (+N = earlier/lead).
    Preserves exact chunk parity across start_frame boundaries."""
    cv = C.resolve(val, sf, F, lo=lo, hi=hi, what=what, warnings=warnings)
    if abs(float(timing_offset_frames)) <= 1e-5 or not cv.driven:
        return cv.values.copy(), cv.driven, cv.describe()
    raw = C.to_array(val, what=what, warnings=warnings)
    raw = np.clip(raw, lo, hi)
    if raw.size <= 1:
        return cv.values.copy(), cv.driven, cv.describe()
    q = float(sf) + np.arange(F, dtype=np.float64) + float(timing_offset_frames)
    q_clamped = np.clip(q, 0.0, float(raw.size - 1))
    arr = np.interp(q_clamped, np.arange(raw.size, dtype=np.float64), raw)
    return arr, True, f"curve {arr.min():.3g}..{arr.max():.3g}"


def run_face_feature_rig(
    base_pose: Any,
    total_frames: int = 0,
    symmetry_lock: str = "off",
    intensity: Any = 1.0,
    response_smooth: float = 0.0,
    timing_offset_frames: float = 0.0,
    mix: Any = 1.0,
    start_frame: int = 0,
    pupil_mode: str = "derive_from_iris",
    **controls: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply 16 animatable musical macro facial controls to a single or multi-frame POSE_KEYPOINT stream."""
    C.check_choice(symmetry_lock, SYMMETRY_MODES, "symmetry_lock")
    C.check_choice(pupil_mode, G.PUPIL_MODES, "pupil_mode")

    kps_in, sc_in, cw, ch, fmt = G.parse_pose_keypoints(base_pose)
    if fmt != "raw_308":
        raise ValueError(f"Face Feature Rig requires Sapiens2 raw_308 POSE_KEYPOINT input (got {fmt})")

    sf = max(0, int(start_frame))
    t_off = float(timing_offset_frames)
    warnings: list[str] = []

    # Determine output frame count: explicit >0, else max of input pose frames and longest connected curve
    if int(total_frames) > 0:
        F = int(total_frames)
    else:
        max_curve = max(
            [kps_in.shape[0]]
            + [C.length_of(controls.get(k, 0.0)) for k in RIG_PARAMS]
            + [C.length_of(intensity), C.length_of(mix)],
        )
        F = max(1, int(max_curve))

    c_mix = C.resolve(mix, sf, F, lo=0.0, hi=1.0, what="mix", warnings=warnings)
    c_int = C.resolve(intensity, sf, F, lo=0.0, hi=2.5, what="intensity", warnings=warnings)

    # Exact bypass at mix=0 (SYSTMS invariant: bit-exact passthrough!)
    if c_mix.is_zero():
        if F == kps_in.shape[0] and isinstance(base_pose, list):
            return base_pose, {
                "frames": F, "canvas": f"{cw}x{ch}", "mix": "0 (bypass)",
                "active": "none", "warnings": warnings,
            }
        idx_map = np.minimum(np.arange(F), kps_in.shape[0] - 1)
        return G.build_raw308_sequence(kps_in[idx_map], sc_in[idx_map], cw, ch), {
            "frames": F, "canvas": f"{cw}x{ch}", "mix": "0 (bypass)",
            "active": "none", "warnings": warnings,
        }

    # Resolve all 16 controls as global-frame curves (with optional sub-frame timing lead/lag)
    resolved: dict[str, np.ndarray] = {}
    active_desc: list[str] = []
    for name, (default, lo, hi) in RIG_PARAMS.items():
        val = controls.get(name, default)
        arr, driven, desc = _resolve_shifted(val, sf, F, lo, hi, t_off, name, warnings)
        if float(response_smooth) > 1e-4 and driven:
            arr = C.smooth_1d(arr, float(response_smooth))
        resolved[name] = arr
        if float(np.max(np.abs(arr))) > 1e-6:
            active_desc.append(f"{name}={desc}")

    # Apply symmetry_lock (great for 1-curve Cadbury dancing eyebrows!)
    if symmetry_lock == "mirror_l_to_r":
        resolved["brow_r_lift"] = resolved["brow_l_lift"].copy()
        resolved["eye_r_open"] = resolved["eye_l_open"].copy()
    elif symmetry_lock == "opposite_l_to_r":
        resolved["brow_r_lift"] = -resolved["brow_l_lift"]
        resolved["eye_r_open"] = -resolved["eye_l_open"]

    out_k = np.zeros((F, G.NUM_KEYPOINTS, 2), dtype=np.float32)
    out_s = np.zeros((F, G.NUM_KEYPOINTS), dtype=np.float32)

    for t in range(F):
        src_t = min(kps_in.shape[0] - 1, t)
        bk, bs = kps_in[src_t], sc_in[src_t]
        m = float(c_mix[t])
        if m <= 1e-6:
            out_k[t] = bk
            out_s[t] = bs
            continue
        frame_ctrl = {name: float(resolved[name][t]) for name in RIG_PARAMS}
        dk, ds = deform_face_frame(bk, bs, frame_ctrl, intensity=float(c_int[t]), pupil_mode=pupil_mode)
        if m >= 1.0 - 1e-6:
            out_k[t] = dk
            out_s[t] = ds
        else:
            out_k[t] = bk * (1.0 - m) + dk * m
            out_s[t] = bs * (1.0 - m) + ds * m

    seq = G.build_raw308_sequence(out_k, out_s, cw, ch)
    stats = {
        "frames": F,
        "canvas": f"{cw}x{ch}",
        "symmetry": symmetry_lock if symmetry_lock != "off" else None,
        "intensity": c_int.describe(),
        "lead": f"{t_off:+.2f}f" if abs(t_off) > 1e-4 else None,
        "mix": c_mix.describe(),
        "active": ", ".join(active_desc[:6]) + ("..." if len(active_desc) > 6 else "") if active_desc else "neutral",
        "warnings": warnings,
    }
    return seq, stats
