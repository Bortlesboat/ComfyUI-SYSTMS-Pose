"""SYSTMS-POSE engine_face_morph -- Key-pose facial interpolation, anatomical proportion retargeting,
non-linear easing presets + custom splines, holds, curve overrides, and secondary feature lag."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from .core import curves as C
from .core import goliath308 as G
from .core import widgets as Wg
from .engine_extract import entry_arrays

ADAPT_MODES = ("proportion_retarget", "similarity_fit", "canvas_center")
LOOP_MODES = ("once", "loop_closed", "ping_pong")
SIZE_MODES = ("from_target_image", "custom")
PHASE_MODES = ("normalized_0_1", "pose_index", "segment_ease")
EASES = (
    "ease_in_out_cubic",
    "ease_in_out_sine",
    "ease_in_out_expo",
    "snappy_overshoot",
    "anticipate_overshoot",
    "ease_out_cubic",
    "ease_in_cubic",
    "step_hold",
    "linear",
)


def ease_scalar(name: str, t: float, overshoot: float = 0.15) -> float:
    """Evaluate a non-linear easing function for t in [0, 1]."""
    u = max(0.0, min(1.0, float(t)))
    if name == "linear":
        return u
    if name == "step_hold":
        return 1.0 if u >= 1.0 else 0.0
    if name == "ease_in_out_sine":
        return 0.5 * (1.0 - math.cos(math.pi * u))
    if name == "ease_in_cubic":
        return u * u * u
    if name == "ease_out_cubic":
        return 1.0 - (1.0 - u) ** 3
    if name == "ease_in_out_cubic":
        return 4.0 * u * u * u if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) * 0.5
    if name == "ease_in_out_expo":
        if u <= 0.0:
            return 0.0
        if u >= 1.0:
            return 1.0
        return (2.0 ** (20.0 * u - 10.0)) * 0.5 if u < 0.5 else (2.0 - 2.0 ** (-20.0 * u + 10.0)) * 0.5
    if name == "snappy_overshoot":
        # Scaled ease_out_back where overshoot=0.15 gives classic lively settle (~10-15%)
        c1 = max(0.0, float(overshoot)) * 11.3
        c3 = c1 + 1.0
        return 1.0 + c3 * ((u - 1.0) ** 3) + c1 * ((u - 1.0) ** 2)
    if name == "anticipate_overshoot":
        # Scaled ease_in_out_back (pulls back slightly before launching, settles past target)
        c1 = max(0.0, float(overshoot)) * 11.3
        c2 = c1 * 1.525
        if u < 0.5:
            return (((2.0 * u) ** 2) * ((c2 + 1.0) * 2.0 * u - c2)) * 0.5
        return (((2.0 * u - 2.0) ** 2) * ((c2 + 1.0) * (u * 2.0 - 2.0) + c2) + 2.0) * 0.5
    return u


def _scale_pose_to_canvas(kps: np.ndarray, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    """Aspect-preserving center fit of a pose from (src_w, src_h) into (dst_w, dst_h)."""
    if src_w == dst_w and src_h == dst_h:
        return kps.copy()
    scale = min(dst_w / max(1.0, float(src_w)), dst_h / max(1.0, float(src_h)))
    ox = 0.5 * (dst_w - src_w * scale)
    oy = 0.5 * (dst_h - src_h * scale)
    out = kps.copy()
    out[:, 0] = kps[:, 0] * scale + ox
    out[:, 1] = kps[:, 1] * scale + oy
    return out


def adapt_pose_to_target(
    ref_kps: np.ndarray,
    ref_sc: np.ndarray,
    tgt_kps: np.ndarray | None,
    tgt_sc: np.ndarray | None,
    canvas_w: int,
    canvas_h: int,
    adapt_mode: str = "proportion_retarget",
    keep_ref_roll: float = 0.0,
    face_scale: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    pupil_mode: str = "derive_from_iris",
) -> tuple[np.ndarray, np.ndarray]:
    """Adapt a single extracted expression pose onto target anatomy & canvas.
    Validated empirically on photoreal portraits, 16:9 wide shots, and 2D characters."""
    r_o, r_x, r_y, r_s, r_roll = G.cranial_frame(ref_kps, ref_sc)

    if adapt_mode == "canvas_center" or tgt_kps is None or tgt_sc is None:
        r_uv = G.to_canonical(ref_kps, r_o, r_x, r_y, r_s)
        # Canonical face height is ~2.1 IOD; place eye-line slightly above center
        iod_target = max(12.0, float(min(canvas_w, canvas_h)) * 0.24 * float(face_scale))
        t_o = np.array([
            canvas_w * (0.5 + float(offset_x)),
            canvas_h * (0.43 + float(offset_y)),
        ], dtype=np.float32)
        ang = r_roll * float(keep_ref_roll)
        tx = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
        ty = np.array([-tx[1], tx[0]], dtype=np.float32)
        out_k = G.from_canonical(r_uv, t_o, tx, ty, iod_target)
        out_s = ref_sc.copy()
        G.sync_coarse_head(out_k, out_s)
        return G.apply_pupil_mode(out_k, out_s, mode=pupil_mode)

    t_o, t_x, t_y, t_s, t_roll = G.cranial_frame(tgt_kps, tgt_sc)
    eff_o = t_o + np.array([float(offset_x) * canvas_w, float(offset_y) * canvas_h], dtype=np.float32)
    eff_s = t_s * float(face_scale)
    ang = t_roll + (r_roll - t_roll) * float(keep_ref_roll)
    tx = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
    ty = np.array([-tx[1], tx[0]], dtype=np.float32)

    r_uv = G.to_canonical(ref_kps, r_o, r_x, r_y, r_s)
    t_uv = G.to_canonical(tgt_kps, t_o, t_x, t_y, t_s)

    if adapt_mode == "similarity_fit":
        out_k = G.from_canonical(r_uv, eff_o, tx, ty, eff_s)
        out_s = ref_sc.copy()
        # Preserve target ears if reference image had cropped ears
        for ear_grp in (G.GROUPS["l_ear"], G.GROUPS["r_ear"]):
            if ref_sc[ear_grp].mean() < 0.65 and tgt_sc[ear_grp].mean() > 0.65:
                out_k[ear_grp] = G.from_canonical(t_uv[ear_grp], eff_o, tx, ty, eff_s)
                out_s[ear_grp] = tgt_sc[ear_grp]
        out_k[:70] = tgt_kps[:70]
        out_s[:70] = tgt_sc[:70]
        G.sync_coarse_head(out_k, out_s)
        return G.apply_pupil_mode(out_k, out_s, mode=pupil_mode)

    # Default: proportion_retarget (anatomical feature-anchored transfer — preserves target & 2D identity!)
    out_uv = t_uv.copy()
    out_sc = np.maximum(tgt_sc, ref_sc * 0.88).astype(np.float32)

    def _eye_metrics(uv: np.ndarray, inner_i: int, outer_i: int) -> tuple[np.ndarray, float]:
        c = 0.5 * (uv[inner_i] + uv[outer_i])
        w = max(0.08, float(np.linalg.norm(uv[outer_i] - uv[inner_i])))
        return c, w

    rl_c, rl_w = _eye_metrics(r_uv, 96, 97)
    tl_c, tl_w = _eye_metrics(t_uv, 96, 97)
    rr_c, rr_w = _eye_metrics(r_uv, 120, 121)
    tr_c, tr_w = _eye_metrics(t_uv, 120, 121)

    # 1) Eyes (lids, creases, irises) scaled by target eye width around target eye centers
    for grp_ids, rc, rw, tc, tw in (
        (G.GROUPS["l_eye_all"], rl_c, rl_w, tl_c, tl_w),
        (G.GROUPS["r_eye_all"], rr_c, rr_w, tr_c, tr_w),
    ):
        s_eye = tw / rw
        out_uv[grp_ids] = tc[None, :] + (r_uv[grp_ids] - rc[None, :]) * s_eye

    # 2) Brows anchored per eye, blending target's natural brow height with ref's arch/lift
    for brow_ids, rc, rw, tc, tw in (
        (G.GROUPS["l_brow"], rl_c, rl_w, tl_c, tl_w),
        (G.GROUPS["r_brow"], rr_c, rr_w, tr_c, tr_w),
    ):
        s_b = tw / rw
        r_rel = (r_uv[brow_ids] - rc[None, :]) * s_b
        t_base_y = float(np.mean((t_uv[brow_ids] - tc[None, :])[:, 1]))
        brow_shift_y = (t_base_y - (-0.26)) * 0.55
        r_rel[:, 1] += brow_shift_y
        out_uv[brow_ids] = tc[None, :] + r_rel

    # 3) Nose bridge pinned to target length; nose base/nostrils scale to target nostril width
    out_uv[G.GROUPS["nose_bridge"]] = t_uv[G.GROUPS["nose_bridge"]]
    r_nw = max(0.08, float(np.linalg.norm(r_uv[181] - r_uv[180])))
    t_nw = max(0.08, float(np.linalg.norm(t_uv[181] - t_uv[180])))
    out_uv[G.GROUPS["nose_base"]] = t_uv[179][None, :] + (r_uv[G.GROUPS["nose_base"]] - r_uv[179][None, :]) * (t_nw / r_nw)

    # 4) Mouth anchored to target cupid rest & mouth width; chin tracks jaw drop!
    t_mouth_w = max(0.15, float(np.linalg.norm(t_uv[189] - t_uv[188])))
    r_cupid_anchor = np.array([0.0, float(r_uv[179, 1]) + 0.18], dtype=np.float32)
    t_cupid_anchor = t_uv[190].copy()
    m_scale = float(np.clip(t_mouth_w / 0.72, 0.72, 1.35))
    lip_ids = list(range(188, 220))
    out_uv[lip_ids] = t_cupid_anchor[None, :] + (r_uv[lip_ids] - r_cupid_anchor[None, :]) * m_scale

    jaw_drop = max(0.0, float(out_uv[191, 1] - t_uv[191, 1]))
    jaw_shift_x = float(0.5 * (out_uv[188, 0] + out_uv[189, 0]) - 0.5 * (t_uv[188, 0] + t_uv[189, 0]))
    out_uv[76] = t_uv[76] + np.array([jaw_shift_x * 0.50, jaw_drop * 0.92], dtype=np.float32)
    out_uv[77] = t_uv[77] + np.array([jaw_shift_x * 0.40, jaw_drop * 0.96], dtype=np.float32)

    # 5) Ears stay locked to target head shape
    out_uv[G.GROUPS["l_ear"]] = t_uv[G.GROUPS["l_ear"]]
    out_uv[G.GROUPS["r_ear"]] = t_uv[G.GROUPS["r_ear"]]

    out_k = G.from_canonical(out_uv, eff_o, tx, ty, eff_s)
    out_k[:70] = tgt_kps[:70]
    out_sc[:70] = tgt_sc[:70]
    G.sync_coarse_head(out_k, out_sc)
    return G.apply_pupil_mode(out_k, out_sc, mode=pupil_mode)


def _parse_key_timing(text: str, n_poses: int, total_frames: int) -> np.ndarray | None:
    """Parse optional key_timing string into normalized cue positions [0..1] of length n_poses.
    Accepts either:
      - explicit frame numbers (strictly increasing, ending >= 2): '0, 20, 45, 80'
      - relative segment weights (length n_poses-1 or n_poses): '1, 0.5, 2'"""
    s = (text or "").strip()
    if not s or n_poses < 2:
        return None
    try:
        nums = [float(x) for x in re.split(r"[,;\s]+", s) if x.strip()]
    except ValueError as exc:
        raise ValueError(
            "key_timing must be comma- or space-separated numbers "
            "(e.g. '1, 0.5, 2' for relative segment weights or '0, 20, 45, 80' for frame cues)"
        ) from exc
    if not nums:
        return None
    if len(nums) == n_poses and nums[0] <= 0.001 and all(nums[i] < nums[i + 1] for i in range(len(nums) - 1)) and nums[-1] > 1.5:
        # Explicit frame cues
        span = max(1.0, float(nums[-1]))
        return np.array([v / span for v in nums], dtype=np.float64)
    # Relative segment durations
    n_seg = n_poses - 1
    if len(nums) < n_seg:
        nums = nums + [nums[-1]] * (n_seg - len(nums))
    weights = np.maximum(1e-4, np.array(nums[:n_seg], dtype=np.float64))
    cum = np.concatenate([[0.0], np.cumsum(weights)])
    return cum / cum[-1]


def _resolve_bank_canvas_and_poses(
    pose_bank: dict[str, Any],
    adapt_mode: str,
    size_mode: str,
    width: int,
    height: int,
    include_target_as_first: bool,
    keep_ref_roll_val: float,
    face_scale_val: float,
    offset_x_val: float,
    offset_y_val: float,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray | None, np.ndarray | None, int, int, str]:
    """Resolve canvas dimensions and return adapted pose list [(kps, sc), ...] plus neutral base."""
    if not isinstance(pose_bank, dict) or pose_bank.get("type") != Wg.POSE_BANK:
        raise ValueError("pose_bank must come from SYSTMS-POSE · Face Expression Bank")

    raw_poses = list(pose_bank.get("poses") or [])
    tgt_ent = pose_bank.get("target")
    pupil_mode = str(pose_bank.get("pupil_mode", "derive_from_iris"))

    if not raw_poses and tgt_ent is None:
        raise ValueError("pose_bank contains no poses")

    # Resolve canvas size
    if size_mode == "from_target_image" and tgt_ent is not None:
        cw, ch = int(tgt_ent["width"]), int(tgt_ent["height"])
    elif size_mode == "from_target_image" and raw_poses:
        cw, ch = int(raw_poses[0]["width"]), int(raw_poses[0]["height"])
    else:
        cw, ch = max(64, int(width)), max(64, int(height))

    tgt_k: np.ndarray | None = None
    tgt_s: np.ndarray | None = None
    if tgt_ent is not None:
        tk0, ts0 = entry_arrays(tgt_ent)
        tgt_k = _scale_pose_to_canvas(tk0, int(tgt_ent["width"]), int(tgt_ent["height"]), cw, ch)
        tgt_s = ts0.copy()

    adapted: list[tuple[np.ndarray, np.ndarray]] = []
    if include_target_as_first and tgt_k is not None and tgt_s is not None:
        ak, asc = adapt_pose_to_target(
            tgt_k, tgt_s, tgt_k, tgt_s, cw, ch,
            adapt_mode="similarity_fit" if adapt_mode != "canvas_center" else "canvas_center",
            keep_ref_roll=1.0,
            face_scale=face_scale_val,
            offset_x=offset_x_val,
            offset_y=offset_y_val,
            pupil_mode=pupil_mode,
        )
        adapted.append((ak, asc))

    for ent in raw_poses:
        rk, rs = entry_arrays(ent)
        ak, asc = adapt_pose_to_target(
            rk, rs, tgt_k, tgt_s, cw, ch,
            adapt_mode=adapt_mode,
            keep_ref_roll=keep_ref_roll_val,
            face_scale=face_scale_val,
            offset_x=offset_x_val,
            offset_y=offset_y_val,
            pupil_mode=pupil_mode,
        )
        adapted.append((ak, asc))

    if not adapted:
        # Only target image was provided
        ak, asc = adapt_pose_to_target(
            tgt_k, tgt_s, tgt_k, tgt_s, cw, ch,
            adapt_mode="similarity_fit",
            keep_ref_roll=1.0,
            face_scale=face_scale_val,
            offset_x=offset_x_val,
            offset_y=offset_y_val,
            pupil_mode=pupil_mode,
        )
        adapted.append((ak, asc))

    base_k = adapted[0][0].copy() if (tgt_k is not None and include_target_as_first) else (
        adapt_pose_to_target(tgt_k, tgt_s, tgt_k, tgt_s, cw, ch, adapt_mode="similarity_fit",
                             keep_ref_roll=1.0, face_scale=face_scale_val,
                             offset_x=offset_x_val, offset_y=offset_y_val, pupil_mode=pupil_mode)[0]
        if tgt_k is not None else np.mean(np.stack([p[0] for p in adapted], axis=0), axis=0)
    )
    base_s = tgt_s.copy() if tgt_s is not None else adapted[0][1].copy()
    return adapted, base_k, base_s, cw, ch, pupil_mode


def _eval_timeline_pos(
    u: float,
    n_seq: int,
    cues: np.ndarray | None,
    ease: str,
    hold_ratio: float,
    overshoot: float,
    custom_ease_curve: Any,
    seg_ease_curve_vals: np.ndarray | None,
) -> float:
    """Map normalized timeline u in [0, 1] into continuous pose index [0 .. n_seq-1]
    with per-pose holds and non-linear easing."""
    if n_seq <= 1:
        return 0.0
    u = max(0.0, min(1.0, float(u)))
    if cues is not None and len(cues) == n_seq:
        seg = int(np.searchsorted(cues, u, side="right")) - 1
        seg = max(0, min(n_seq - 2, seg))
        c0, c1 = float(cues[seg]), float(cues[seg + 1])
        local = (u - c0) / max(1e-7, c1 - c0)
    else:
        scaled = u * (n_seq - 1)
        seg = min(n_seq - 2, max(0, int(math.floor(scaled))))
        local = scaled - seg

    # Apply symmetric hold at key poses: stay on seg for hold/2, transition in middle, settle on seg+1 for hold/2
    h = max(0.0, min(0.92, float(hold_ratio)))
    half_h = 0.5 * h
    if local <= half_h:
        trans = 0.0
    elif local >= 1.0 - half_h:
        trans = 1.0
    else:
        trans = (local - half_h) / max(1e-6, 1.0 - h)

    if custom_ease_curve is not None:
        eased = float(C.eval_spline_curve(custom_ease_curve, np.array([trans]))[0])
    elif seg_ease_curve_vals is not None and seg_ease_curve_vals.size >= 2:
        idx_f = trans * (seg_ease_curve_vals.size - 1)
        eased = float(np.interp(idx_f, np.arange(seg_ease_curve_vals.size), seg_ease_curve_vals))
    else:
        eased = ease_scalar(ease, trans, overshoot=overshoot)

    return float(seg) + eased


def _sample_pose_at(poses_k: np.ndarray, poses_s: np.ndarray, idx_f: float) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate (or lightly extrapolate on overshoot!) pose array [M, 308, 2] at continuous index idx_f."""
    M = poses_k.shape[0]
    if M == 1:
        return poses_k[0].copy(), poses_s[0].copy()
    # Allow overshoot outside [i0, i1] while anchoring segment endpoints cleanly
    if idx_f < 0.0:
        i0, i1, alpha = 0, 1, idx_f
    elif idx_f >= M - 1:
        i0, i1, alpha = M - 2, M - 1, 1.0 + (idx_f - (M - 1))
    else:
        i0 = int(math.floor(idx_f))
        i1 = min(M - 1, i0 + 1)
        alpha = idx_f - i0
    # Clamp extrapolation modestly so extreme overshoot never explodes landmarks
    alpha_c = max(-0.35, min(1.35, float(alpha)))
    k = poses_k[i0] + (poses_k[i1] - poses_k[i0]) * alpha_c
    a_sc = max(0.0, min(1.0, alpha_c))
    s = poses_s[i0] * (1.0 - a_sc) + poses_s[i1] * a_sc
    return k.astype(np.float32), s.astype(np.float32)


def run_face_keypose_morph(
    pose_bank: dict[str, Any],
    total_frames: int = 81,
    include_target_as_first: bool = True,
    loop_mode: str = "once",
    ease: str = "ease_in_out_cubic",
    hold_ratio: Any = 0.25,
    overshoot: Any = 0.15,
    speed: Any = 1.0,
    feature_lag_frames: Any = 2.0,
    adapt_mode: str = "proportion_retarget",
    expression_strength: Any = 1.0,
    keep_ref_roll: Any = 0.0,
    size_mode: str = "from_target_image",
    width: int = 832,
    height: int = 480,
    face_scale: Any = 1.0,
    offset_x: Any = 0.0,
    offset_y: Any = 0.0,
    key_timing: str = "",
    phase_curve: Any = None,
    phase_mode: str = "normalized_0_1",
    custom_ease_curve: Any = None,
    start_frame: int = 0,
) -> tuple[list[dict[str, Any]], list[float], dict[str, Any]]:
    """Interpolate expression poses from pose_bank across total_frames into raw_308 POSE_KEYPOINT."""
    C.check_choice(loop_mode, LOOP_MODES, "loop_mode")
    C.check_choice(ease, EASES, "ease")
    C.check_choice(adapt_mode, ADAPT_MODES, "adapt_mode")
    C.check_choice(size_mode, SIZE_MODES, "size_mode")
    C.check_choice(phase_mode, PHASE_MODES, "phase_mode")

    F = max(1, int(total_frames))
    sf = max(0, int(start_frame))
    warnings: list[str] = []

    c_hold = C.resolve(hold_ratio, sf, F, lo=0.0, hi=0.92, what="hold_ratio", warnings=warnings)
    c_over = C.resolve(overshoot, sf, F, lo=0.0, hi=0.60, what="overshoot", warnings=warnings)
    c_speed = C.resolve(speed, sf, F, lo=0.0, hi=8.0, what="speed", warnings=warnings)
    c_lag = C.resolve(feature_lag_frames, sf, F, lo=-12.0, hi=12.0, what="feature_lag_frames", warnings=warnings)
    c_expr = C.resolve(expression_strength, sf, F, lo=0.0, hi=2.5, what="expression_strength", warnings=warnings)
    c_roll = C.resolve(keep_ref_roll, sf, F, lo=0.0, hi=1.0, what="keep_ref_roll", warnings=warnings)
    c_scale = C.resolve(face_scale, sf, F, lo=0.1, hi=3.0, what="face_scale", warnings=warnings)
    c_ox = C.resolve(offset_x, sf, F, lo=-1.0, hi=1.0, what="offset_x", warnings=warnings)
    c_oy = C.resolve(offset_y, sf, F, lo=-1.0, hi=1.0, what="offset_y", warnings=warnings)

    # Check whether custom_ease_curve is actually non-linear / non-default
    use_custom_spline = False
    if custom_ease_curve is not None:
        probe = np.array([0.25, 0.5, 0.75], dtype=np.float64)
        ev = C.eval_spline_curve(custom_ease_curve, probe)
        if float(np.max(np.abs(ev - probe))) > 1e-3:
            use_custom_spline = True

    # Build adapted poses (re-evaluated with base static transform; dynamic scale/offset/roll applied per frame!)
    adapted, base_k, base_s, cw, ch, pupil_mode = _resolve_bank_canvas_and_poses(
        pose_bank, adapt_mode, size_mode, width, height, include_target_as_first,
        keep_ref_roll_val=0.0 if c_roll.driven else float(c_roll[0]),
        face_scale_val=1.0 if c_scale.driven else float(c_scale[0]),
        offset_x_val=0.0 if c_ox.driven else float(c_ox[0]),
        offset_y_val=0.0 if c_oy.driven else float(c_oy[0]),
    )

    # Build playback sequence according to loop_mode
    seq_list = list(adapted)
    if len(seq_list) >= 2:
        if loop_mode == "loop_closed":
            seq_list.append(seq_list[0])
        elif loop_mode == "ping_pong":
            seq_list = seq_list + list(reversed(seq_list[1:-1])) + [seq_list[0]]

    poses_k = np.stack([p[0] for p in seq_list], axis=0)  # [M, 308, 2]
    poses_s = np.stack([p[1] for p in seq_list], axis=0)  # [M, 308]
    M = poses_k.shape[0]
    cues = _parse_key_timing(key_timing, M, F)

    # Resolve optional phase_curve
    phase_vals: np.ndarray | None = None
    seg_ease_vals: np.ndarray | None = None
    if phase_curve is not None:
        if phase_mode == "segment_ease":
            seg_ease_vals = C.to_array(phase_curve, "phase_curve", warnings=warnings)
        else:
            p_res = C.resolve(phase_curve, sf, F, what="phase_curve", warnings=warnings)
            phase_vals = p_res.values

    # Compute continuous normalized timeline u[t] over global frames 0 .. sf+F-1 so chunking is exact!
    total_g = sf + F
    if phase_vals is not None and phase_mode == "pose_index":
        pose_idx_seq = np.clip(phase_vals, 0.0, max(0.0, float(M - 1)))
    elif phase_vals is not None and phase_mode == "normalized_0_1":
        pose_idx_seq = np.array([
            _eval_timeline_pos(
                float(phase_vals[t]), M, cues, ease, float(c_hold[t]), float(c_over[t]),
                custom_ease_curve if use_custom_spline else None, seg_ease_vals,
            )
            for t in range(F)
        ], dtype=np.float64)
    else:
        # Integrate speed from global frame 0 so chunked renders match single-pass renders exactly
        c_speed_full = C.resolve(speed, 0, total_g, lo=0.0, hi=8.0, what="speed")
        if total_g <= 1:
            u_full = np.zeros((1,), dtype=np.float64)
        else:
            # Standard global-frame ramp: base rate = 1 / max(1, total_frames - 1)
            dt_base = 1.0 / max(1.0, float(F - 1))
            increments = np.zeros((total_g,), dtype=np.float64)
            increments[1:] = c_speed_full.values[:-1] * dt_base
            u_full = np.cumsum(increments)
            if loop_mode in ("loop_closed", "ping_pong"):
                u_full = np.where(u_full > 1.0, np.mod(u_full, 1.0), u_full)
            else:
                u_full = np.clip(u_full, 0.0, 1.0)
        u_slice = u_full[sf:sf + F]
        pose_idx_seq = np.array([
            _eval_timeline_pos(
                float(u_slice[t]), M, cues, ease, float(c_hold[t]), float(c_over[t]),
                custom_ease_curve if use_custom_spline else None, seg_ease_vals,
            )
            for t in range(F)
        ], dtype=np.float64)

    # Evaluate frames (with optional feature_lag_frames: eyes & brows lead mouth/jaw!)
    out_k = np.zeros((F, G.NUM_KEYPOINTS, 2), dtype=np.float32)
    out_s = np.zeros((F, G.NUM_KEYPOINTS), dtype=np.float32)
    base_o, _, _, _, _ = G.cranial_frame(base_k, base_s)

    for t in range(F):
        idx_main = float(pose_idx_seq[t])
        k_main, s_main = _sample_pose_at(poses_k, poses_s, idx_main)

        lag = float(c_lag[t])
        if abs(lag) > 1e-3 and F > 1:
            # Sample upper face (eyes + brows) at t + lag (positive lag = eyes/brows anticipate mouth!)
            t_lead = float(np.clip(t + lag, 0.0, F - 1.0))
            i0 = int(math.floor(t_lead))
            i1 = min(F - 1, i0 + 1)
            frac = t_lead - i0
            idx_lead = float(pose_idx_seq[i0] * (1.0 - frac) + pose_idx_seq[i1] * frac)
            k_lead, s_lead = _sample_pose_at(poses_k, poses_s, idx_lead)
            k_main[G.UPPER_FACE_LEAD_INDICES] = k_lead[G.UPPER_FACE_LEAD_INDICES]
            s_main[G.UPPER_FACE_LEAD_INDICES] = s_lead[G.UPPER_FACE_LEAD_INDICES]

        # Expression strength (exaggerate or damp facial deformation around neutral base_k)
        expr = float(c_expr[t])
        if abs(expr - 1.0) > 1e-4:
            k_main[70:290] = base_k[70:290] + (k_main[70:290] - base_k[70:290]) * expr

        # Dynamic per-frame face_scale / offset if curve-driven
        if c_scale.driven or c_ox.driven or c_oy.driven:
            sc_f = float(c_scale[t]) if c_scale.driven else 1.0
            dx_f = float(c_ox[t]) * cw if c_ox.driven else 0.0
            dy_f = float(c_oy[t]) * ch if c_oy.driven else 0.0
            k_main[70:290] = base_o[None, :] + (k_main[70:290] - base_o[None, :]) * sc_f
            k_main[70:290, 0] += dx_f
            k_main[70:290, 1] += dy_f

        k_main, s_main = G.apply_pupil_mode(k_main, s_main, mode=pupil_mode)
        G.sync_coarse_head(k_main, s_main)
        out_k[t] = k_main
        out_s[t] = s_main

    seq = G.build_raw308_sequence(out_k, out_s, cw, ch)
    phase_out = [float(v) for v in pose_idx_seq]
    stats = {
        "poses": len(adapted),
        "seq_poses": M,
        "frames": F,
        "canvas": f"{cw}x{ch}",
        "adapt": adapt_mode,
        "ease": "custom_spline" if use_custom_spline else ease,
        "hold": c_hold.describe(),
        "speed": c_speed.describe(),
        "lag": c_lag.describe(),
        "expr": c_expr.describe(),
        "phase_src": phase_mode if phase_curve is not None else "timeline",
        "warnings": warnings,
    }
    return seq, phase_out, stats
