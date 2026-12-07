"""SYSTMS-POSE engine_face_mixer -- Curve-driven facial expression blendshape mixer.
Drives photographic expressions from SYSTMS_POSE_BANK with per-expression FLOAT curves
(LFOs, Beats, Music Bands) and optional per-pose facial region routing."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from .core import curves as C
from .core import goliath308 as G
from .engine_face_morph import ADAPT_MODES, SIZE_MODES, _resolve_bank_canvas_and_poses

BLEND_MODES = ("additive_deltas", "normalized_softmax", "winner_take_all")


def _parse_region_routes(text: str, n_poses: int) -> list[list[int]]:
    """Parse optional region_routes string like '0:eyes,brows; 1:mouth; 2:all' into per-pose
    Goliath-308 index lists. Unspecified poses default to all face landmarks (70..290)."""
    default_ids = list(range(70, 290))
    routes = [list(default_ids) for _ in range(n_poses)]
    s = (text or "").strip()
    if not s:
        return routes

    for clause in re.split(r"[;\n]+", s):
        clause = clause.strip()
        if not clause or ":" not in clause:
            continue
        idx_str, reg_str = clause.split(":", 1)
        try:
            p_idx = int(idx_str.strip())
        except ValueError:
            continue
        if not (0 <= p_idx < n_poses):
            continue
        chosen: set[int] = set()
        for tok in re.split(r"[,+\s]+", reg_str.strip().lower()):
            if tok in G.REGION_INDICES:
                chosen.update(i for i in G.REGION_INDICES[tok] if i < 290)
        if chosen:
            routes[p_idx] = sorted(chosen)
    return routes


def run_face_expression_mixer(
    pose_bank: dict[str, Any],
    weights_list: list[Any],
    total_frames: int = 0,
    blend_mode: str = "additive_deltas",
    adapt_mode: str = "proportion_retarget",
    size_mode: str = "from_target_image",
    width: int = 832,
    height: int = 480,
    region_routes: str = "",
    response_smooth: float = 0.0,
    start_frame: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Blend extracted expressions from pose_bank driven by per-pose FLOAT curves."""
    C.check_choice(blend_mode, BLEND_MODES, "blend_mode")
    C.check_choice(adapt_mode, ADAPT_MODES, "adapt_mode")
    C.check_choice(size_mode, SIZE_MODES, "size_mode")

    sf = max(0, int(start_frame))
    warnings: list[str] = []

    adapted, base_k, base_s, cw, ch, pupil_mode = _resolve_bank_canvas_and_poses(
        pose_bank, adapt_mode, size_mode, width, height,
        include_target_as_first=False,
        keep_ref_roll_val=0.0,
        face_scale_val=1.0,
        offset_x_val=0.0,
        offset_y_val=0.0,
    )
    n_poses = len(adapted)

    # Determine frame count: explicit >0, else longest connected weight curve, else 81
    if int(total_frames) > 0:
        F = int(total_frames)
    else:
        max_len = max((C.length_of(w) for w in weights_list if w is not None), default=1)
        F = max_len if max_len > 1 else 81

    # Resolve weights per pose
    W_mat = np.zeros((n_poses, F), dtype=np.float64)
    w_descs: list[str] = []
    for i in range(n_poses):
        raw_w = weights_list[i] if i < len(weights_list) and weights_list[i] is not None else 0.0
        cv = C.resolve(raw_w, sf, F, lo=-1.5, hi=2.5, what=f"weight_{i}", warnings=warnings)
        W_mat[i] = cv.values
        w_descs.append(cv.describe())

    if float(response_smooth) > 1e-4:
        W_mat = C.smooth_1d(W_mat.T, float(response_smooth)).T

    routes = _parse_region_routes(region_routes, n_poses)
    deltas = np.stack([adapted[i][0] - base_k for i in range(n_poses)], axis=0)  # [N, 308, 2]
    pose_scores = np.stack([adapted[i][1] for i in range(n_poses)], axis=0)      # [N, 308]

    out_k = np.repeat(base_k[None, :, :], F, axis=0).astype(np.float32)
    out_s = np.repeat(base_s[None, :], F, axis=0).astype(np.float32)

    for t in range(F):
        ws = W_mat[:, t]
        if float(np.max(np.abs(ws))) <= 1e-6:
            k_f, s_f = G.apply_pupil_mode(out_k[t], out_s[t], mode=pupil_mode)
            G.sync_coarse_head(k_f, s_f)
            out_k[t], out_s[t] = k_f, s_f
            continue

        k_acc = base_k.copy()
        s_acc = base_s.copy()

        if blend_mode == "additive_deltas":
            for i in range(n_poses):
                wi = float(ws[i])
                if abs(wi) <= 1e-6:
                    continue
                idxs = routes[i]
                k_acc[idxs] += deltas[i, idxs] * wi
                if wi > 0.0:
                    w_cl = min(1.0, wi)
                    s_acc[idxs] = s_acc[idxs] * (1.0 - w_cl) + pose_scores[i, idxs] * w_cl

        elif blend_mode == "normalized_softmax":
            # Smooth weighted blend where total weight > 1 normalizes; total weight < 1 blends with base neutral
            pos_w = np.maximum(0.0, ws)
            total_w = float(pos_w.sum())
            if total_w > 1e-6:
                scale_w = 1.0 / total_w if total_w > 1.0 else 1.0
                for i in range(n_poses):
                    wi = float(pos_w[i] * scale_w)
                    if wi <= 1e-6:
                        continue
                    idxs = routes[i]
                    k_acc[idxs] += deltas[i, idxs] * wi
                    s_acc[idxs] = s_acc[idxs] * (1.0 - wi) + pose_scores[i, idxs] * wi

        elif blend_mode == "winner_take_all":
            best_i = int(np.argmax(ws))
            wi = float(max(0.0, min(1.5, ws[best_i])))
            if wi > 1e-4:
                idxs = routes[best_i]
                k_acc[idxs] += deltas[best_i, idxs] * wi
                w_cl = min(1.0, wi)
                s_acc[idxs] = s_acc[idxs] * (1.0 - w_cl) + pose_scores[best_i, idxs] * w_cl

        k_acc, s_acc = G.apply_pupil_mode(k_acc, s_acc, mode=pupil_mode)
        G.sync_coarse_head(k_acc, s_acc)
        out_k[t] = k_acc
        out_s[t] = s_acc

    seq = G.build_raw308_sequence(out_k, out_s, cw, ch)
    stats = {
        "poses": n_poses,
        "frames": F,
        "canvas": f"{cw}x{ch}",
        "blend": blend_mode,
        "adapt": adapt_mode,
        "weights": ", ".join(w_descs[:6]) + ("..." if len(w_descs) > 6 else ""),
        "warnings": warnings,
    }
    return seq, stats
