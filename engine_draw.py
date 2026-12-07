"""SYSTMS-POSE engine_draw -- Exact Sapiens2 coloured-dot renderer for video control models,
with optional background alignment overlay."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .core import curves as C
from .core import goliath308 as G
from .core import widgets as Wg

try:
    import cv2
except ImportError:
    cv2 = None

DRAW_REGIONS = ("face_only", "face_no_ears", "face_and_body", "face_and_skeleton")


def _select_draw_indices(draw_region: str) -> list[int]:
    if draw_region == "face_only":
        return G.FACE_ALL_INDICES
    if draw_region == "face_no_ears":
        return G.FACE_NO_EARS_INDICES
    return list(range(G.NUM_KEYPOINTS))


def _draw_one_frame(
    canvas: np.ndarray,
    kps: np.ndarray,
    sc: np.ndarray,
    indices: list[int],
    radius: int,
    stick_width: int,
    score_threshold: float,
    draw_skeleton: bool,
) -> tuple[np.ndarray, int]:
    H, W = canvas.shape[:2]
    drawn = 0

    if draw_skeleton:
        for a, b, color in G.SAPIENS2_SKELETON:
            if sc[a] < score_threshold or sc[b] < score_threshold:
                continue
            p1 = (int(round(float(kps[a, 0]))), int(round(float(kps[a, 1]))))
            p2 = (int(round(float(kps[b, 0]))), int(round(float(kps[b, 1]))))
            if cv2 is not None:
                cv2.line(canvas, p1, p2, color, stick_width, lineType=cv2.LINE_AA)
            else:
                from PIL import Image, ImageDraw
                im = Image.fromarray(canvas)
                ImageDraw.Draw(im).line([p1, p2], fill=color, width=stick_width)
                canvas = np.asarray(im).copy()

    for i in indices:
        if sc[i] < score_threshold:
            continue
        cx = int(round(float(kps[i, 0])))
        cy = int(round(float(kps[i, 1])))
        if not (0 <= cx < W and 0 <= cy < H):
            continue
        color = G.KP_COLORS[i]
        if cv2 is not None:
            cv2.circle(canvas, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)
        else:
            r = radius
            canvas[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] = color
        drawn += 1

    return canvas, drawn


def render_sapiens2_pose(
    keypoints: Any,
    draw_region: str = "face_only",
    point_radius: float = 2.5,
    scale_radius_to_res: bool = True,
    score_threshold: float = 0.25,
    pupil_mode: str = "derive_from_iris",
    preview_bg: torch.Tensor | None = None,
    bg_opacity: float = 0.45,
    need_overlay: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Render raw_308 POSE_KEYPOINT sequence to exact Sapiens2 coloured dots (+ lazy overlay)."""
    C.check_choice(draw_region, DRAW_REGIONS, "draw_region")
    C.check_choice(pupil_mode, G.PUPIL_MODES, "pupil_mode")

    kps_seq, sc_seq, cw, ch, fmt = G.parse_pose_keypoints(keypoints)
    F_len = kps_seq.shape[0]
    short_edge = min(cw, ch)
    if scale_radius_to_res:
        # Resolution-independent pixel units (calibrated to 1280px short edge)
        eff_r = max(1, int(round(float(point_radius) * (short_edge / 1280.0) * 1.45)))
    else:
        eff_r = max(1, int(round(float(point_radius))))
    stick_w = max(1, eff_r)

    indices = _select_draw_indices(draw_region)
    draw_skel = (draw_region == "face_and_skeleton")

    # Apply pupil_mode cleanly across all frames
    k_clean = np.empty_like(kps_seq)
    s_clean = np.empty_like(sc_seq)
    for t in range(F_len):
        k_clean[t], s_clean[t] = G.apply_pupil_mode(kps_seq[t], sc_seq[t], mode=pupil_mode)

    # Prepare optional background frames when preview_bg is wired
    bg_u8: np.ndarray | None = None
    if need_overlay and preview_bg is not None:
        bg_t = preview_bg[..., :3].detach().cpu().float().clamp(0.0, 1.0)
        if bg_t.shape[1] != ch or bg_t.shape[2] != cw:
            bg_t = F.interpolate(bg_t.movedim(-1, 1), size=(ch, cw), mode="bilinear", align_corners=False).movedim(1, -1)
        bg_u8 = (bg_t.numpy() * (255.0 * float(np.clip(bg_opacity, 0.0, 1.0)))).astype(np.uint8)

    pose_frames = np.zeros((F_len, ch, cw, 3), dtype=np.uint8)
    overlay_frames = np.zeros((F_len, ch, cw, 3), dtype=np.uint8) if (need_overlay and bg_u8 is not None) else None
    total_drawn = 0

    for t in range(F_len):
        Wg.check_interrupt()
        dots_c, n_drawn = _draw_one_frame(
            np.zeros((ch, cw, 3), dtype=np.uint8),
            k_clean[t], s_clean[t],
            indices=indices, radius=eff_r, stick_width=stick_w,
            score_threshold=float(score_threshold), draw_skeleton=draw_skel,
        )
        pose_frames[t] = dots_c
        total_drawn += n_drawn

        if overlay_frames is not None and bg_u8 is not None:
            bg_f = bg_u8[min(t, bg_u8.shape[0] - 1)].copy()
            mask = (dots_c.max(axis=-1) > 0)
            bg_f[mask] = dots_c[mask]
            overlay_frames[t] = bg_f

    # Keep IMAGE outputs as CPU float32 (ComfyUI standard; avoids wasting VRAM on video batches)
    pose_tensor = torch.from_numpy(pose_frames.astype(np.float32) / 255.0)
    if overlay_frames is not None:
        overlay_tensor = torch.from_numpy(overlay_frames.astype(np.float32) / 255.0)
    elif need_overlay:
        # Zero-copy mirror of pose_tensor when preview_bg is unconnected
        overlay_tensor = pose_tensor
    else:
        overlay_tensor = torch.zeros((1, 8, 8, 3), dtype=torch.float32)

    stats = {
        "frames": F_len,
        "canvas": f"{cw}x{ch}",
        "region": draw_region,
        "radius_px": eff_r,
        "avg_dots": round(total_drawn / max(1, F_len), 1),
        "fmt": fmt,
    }
    return pose_tensor, overlay_tensor, stats
