"""SYSTMS-POSE engine_extract -- Sapiens2 raw_308 extraction with auto tight-crop padding,
clean pupil derivation, and cached SYSTMS_POSE_BANK construction."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .core import curves as C
from .core import goliath308 as G
from .core import plot as Pl
from .core import widgets as Wg

CROP_MODES = ("auto_pad_tight", "direct", "pad_40", "zoom_head")
IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)


def _to_model_input(img_bhwc: torch.Tensor, target_h: int = 1024, target_w: int = 768,
                    device=None, dtype=None):
    """Aspect-preserving letterbox resize + ImageNet normalization matching ComfyUI-Sapiens2."""
    h, w = int(img_bhwc.shape[1]), int(img_bhwc.shape[2])
    x = img_bhwc[..., :3].movedim(-1, 1).contiguous()  # (B, 3, H, W)
    if device is not None:
        x = x.to(device=device, dtype=dtype or torch.float16, non_blocking=True)
    elif dtype is not None:
        x = x.to(dtype=dtype)
    x = x * 255.0

    scale = min(target_h / max(1, h), target_w / max(1, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    if (new_h, new_w) != (h, w):
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)

    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left
    if pad_top or pad_bottom or pad_left or pad_right:
        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)

    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std, (h, w), (pad_top, pad_bottom, pad_left, pad_right)


def _decode_heatmaps(hm_bkhw: torch.Tensor, input_h: int = 1024, input_w: int = 768, blur_ks: int = 11):
    """Vectorised DARK + UDP heatmap decoder matching ComfyUI-Sapiens2 bit-for-bit."""
    hm = hm_bkhw.to(torch.float32)
    B, K, H, W = hm.shape
    flat = hm.reshape(B, K, H * W)
    scores, idx = flat.max(dim=2)
    xs = (idx % W).to(torch.float32)
    ys = (idx // W).to(torch.float32)

    sigma = 0.3 * ((blur_ks - 1) * 0.5 - 1) + 0.8 if blur_ks > 1 else 1.0
    coords = torch.arange(blur_ks, dtype=hm.dtype, device=hm.device) - (blur_ks - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = (g / g.sum()).to(hm.dtype)
    pad = blur_ks // 2
    hm_blur = hm.reshape(B * K, 1, H, W)
    hm_blur = F.conv2d(hm_blur, g.view(1, 1, 1, -1), padding=(0, pad))
    hm_blur = F.conv2d(hm_blur, g.view(1, 1, -1, 1), padding=(pad, 0))
    hm_blur = hm_blur.reshape(B, K, H, W)

    hm_log = hm_blur.clamp_(min=1e-3, max=50.0).log()
    hm_pad = F.pad(hm_log, (1, 1, 1, 1), mode="replicate")
    H2, W2 = H + 2, W + 2

    def neighbour(dx: int, dy: int):
        x_idx = (xs.long() + 1 + dx).clamp(0, W2 - 1)
        y_idx = (ys.long() + 1 + dy).clamp(0, H2 - 1)
        flat_idx = (y_idx * W2 + x_idx).unsqueeze(-1)
        return torch.gather(hm_pad.reshape(B, K, -1), 2, flat_idx).squeeze(-1)

    i_ = neighbour(0, 0)
    ix1 = neighbour(1, 0)
    ix1_ = neighbour(-1, 0)
    iy1 = neighbour(0, 1)
    iy1_ = neighbour(0, -1)
    ix1y1 = neighbour(1, 1)
    ix1_y1_ = neighbour(-1, -1)

    dx = 0.5 * (ix1 - ix1_)
    dy = 0.5 * (iy1 - iy1_)
    dxx = ix1 - 2.0 * i_ + ix1_
    dyy = iy1 - 2.0 * i_ + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + 2.0 * i_ - ix1_ - iy1_ + ix1_y1_)
    det = dxx * dyy - dxy * dxy + 1e-7
    nx = (dyy * dx - dxy * dy) / det
    ny = (-dxy * dx + dxx * dy) / det
    xs = (xs - nx) / max(W - 1, 1) * input_w
    ys = (ys - ny) / max(H - 1, 1) * input_h
    return torch.stack([xs, ys], dim=-1), scores


def _model_dtype(patcher, device) -> torch.dtype:
    """Detect the loaded Sapiens2 model's actual parameter dtype (supports fp16, bf16, fp32, CPU/MPS)."""
    try:
        param = next(patcher.model.parameters())
        dt = param.dtype
        if dt in (torch.float16, torch.bfloat16, torch.float32):
            return dt
    except Exception:
        pass
    return torch.float16 if getattr(device, "type", "") == "cuda" else torch.float32


def _run_direct(patcher, img_1hwc: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    device = patcher.load_device
    dtype = _model_dtype(patcher, device)
    x, orig_hw, padding = _to_model_input(img_1hwc, 1024, 768, device=device, dtype=dtype)
    pad_top, pad_bottom, pad_left, pad_right = padding
    sx = orig_hw[1] / max(1.0, float(768 - pad_left - pad_right))
    sy = orig_hw[0] / max(1.0, float(1024 - pad_top - pad_bottom))
    with torch.no_grad():
        hm = patcher.model(x.to(device=device, dtype=dtype))
        kps, scores = _decode_heatmaps(hm, 1024, 768)
    kps[..., 0] = (kps[..., 0] - pad_left) * sx
    kps[..., 1] = (kps[..., 1] - pad_top) * sy
    return (
        kps[0].detach().cpu().float().numpy(),
        scores[0].detach().cpu().float().numpy(),
    )


def _run_padded(patcher, img_1hwc: torch.Tensor, pad_frac: float = 0.38) -> tuple[np.ndarray, np.ndarray]:
    _, H, W, _ = img_1hwc.shape
    py = max(8, int(round(H * pad_frac)))
    px = max(8, int(round(W * pad_frac)))
    rgb = img_1hwc[0, :, :, :3]
    border = torch.cat([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], dim=0)
    fill = border.median(dim=0).values
    canvas = fill.view(1, 1, 1, 3).expand(1, H + 2 * py, W + 2 * px, 3).clone()
    canvas[:, py:py + H, px:px + W, :] = img_1hwc[..., :3]
    kps, sc = _run_direct(patcher, canvas)
    kps[:, 0] -= float(px)
    kps[:, 1] -= float(py)
    return kps, sc


def _run_zoom_head(patcher, img_1hwc: torch.Tensor, kps0: np.ndarray, sc0: np.ndarray,
                   pad_mult: float = 2.2) -> tuple[np.ndarray, np.ndarray]:
    _, H, W, _ = img_1hwc.shape
    bb = G.face_bbox(kps0, sc0, thresh=0.2)
    if bb is None:
        return kps0, sc0
    x1, y1, x2, y2 = bb
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = max(16.0, x2 - x1), max(16.0, y2 - y1)
    half = max(bw, bh) * 0.5 * pad_mult
    rx1 = max(0, int(round(cx - half * 0.9)))
    rx2 = min(W, int(round(cx + half * 0.9)))
    ry1 = max(0, int(round(cy - half * 1.1)))
    ry2 = min(H, int(round(cy + half * 1.3)))
    if rx2 - rx1 < 48 or ry2 - ry1 < 48:
        return kps0, sc0
    crop = img_1hwc[:, ry1:ry2, rx1:rx2, :].contiguous()
    kps_z, sc_z = _run_direct(patcher, crop)
    kps_z[:, 0] += float(rx1)
    kps_z[:, 1] += float(ry1)
    return kps_z, sc_z


def extract_single_image(
    sapiens2_model: Any,
    img_1hwc: torch.Tensor,
    crop_mode: str = "auto_pad_tight",
    pupil_mode: str = "derive_from_iris",
) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract (308, 2) kps + (308,) scores from a single [1, H, W, C] image tensor.
    Returns (kps, scores, applied_mode_tag)."""
    C.check_choice(crop_mode, CROP_MODES, "crop_mode")
    C.check_choice(pupil_mode, G.PUPIL_MODES, "pupil_mode")

    patcher, task = sapiens2_model
    if task != "pose":
        raise ValueError(f"loaded Sapiens2 checkpoint is task={task!r}, expected 'pose'")

    try:
        import comfy.model_management as mm  # type: ignore
        mm.load_model_gpu(patcher)
    except ImportError:
        pass

    _, H, W, _ = img_1hwc.shape
    applied = crop_mode

    if crop_mode == "pad_40":
        kps, sc = _run_padded(patcher, img_1hwc, pad_frac=0.40)
    elif crop_mode == "direct":
        kps, sc = _run_direct(patcher, img_1hwc)
    else:
        kps, sc = _run_direct(patcher, img_1hwc)
        mean_direct = float(sc[70:220].mean())
        bb = G.face_bbox(kps, sc, thresh=0.2)

        if crop_mode == "auto_pad_tight" and bb is not None:
            fw_ratio = (bb[2] - bb[0]) / max(1.0, float(W))
            fh_ratio = (bb[3] - bb[1]) / max(1.0, float(H))
            # Tight face crop: face spans >50% width or >40% height; border padding boosts Sapiens2 significantly
            if (fw_ratio > 0.50 or fh_ratio > 0.40) and mean_direct < 0.96:
                kps_p, sc_p = _run_padded(patcher, img_1hwc, pad_frac=0.38)
                if float(sc_p[70:220].mean()) > mean_direct + 0.015:
                    kps, sc = kps_p, sc_p
                    applied = "auto_padded"
                else:
                    applied = "auto_direct"
            else:
                applied = "auto_direct"
        elif crop_mode == "zoom_head" and bb is not None:
            fh_ratio = (bb[3] - bb[1]) / max(1.0, float(H))
            if fh_ratio < 0.28:
                kps_z, sc_z = _run_zoom_head(patcher, img_1hwc, kps, sc, pad_mult=2.2)
                if float(sc_z[70:220].mean()) >= mean_direct:
                    kps, sc = kps_z, sc_z
                    applied = "zoom_head"
                else:
                    applied = "zoom_kept_direct"
            else:
                applied = "zoom_skipped"

    kps, sc = G.apply_pupil_mode(kps, sc, mode=pupil_mode)
    G.sync_coarse_head(kps, sc)
    return kps, sc, applied


def make_pose_entry(kps: np.ndarray, sc: np.ndarray, width: int, height: int,
                    label: str, crop_tag: str = "direct") -> dict[str, Any]:
    """Pack a single extracted face pose into a plain-dict SYSTMS_POSE_BANK entry."""
    o, x_ax, y_ax, iod, roll = G.cranial_frame(kps, sc)
    yaw, pitch = G.estimate_head_yaw_pitch(kps, sc)
    return {
        "label": str(label),
        "width": int(width),
        "height": int(height),
        "kps": kps.astype(np.float32).tolist(),
        "scores": sc.astype(np.float32).tolist(),
        "face_mean_score": float(sc[70:220].mean()),
        "iod_px": float(iod),
        "roll_deg": float(np.degrees(roll)),
        "yaw_deg": float(yaw),
        "pitch_deg": float(pitch),
        "crop_applied": str(crop_tag),
    }


def entry_arrays(entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(entry["kps"], dtype=np.float32),
        np.asarray(entry["scores"], dtype=np.float32),
    )


def build_face_bank(
    sapiens2_model: Any,
    images_list: list[tuple[str, torch.Tensor]],
    target_image: torch.Tensor | None = None,
    crop_mode: str = "auto_pad_tight",
    pupil_mode: str = "derive_from_iris",
    score_floor: float = 0.30,
    make_preview: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], torch.Tensor | None, dict[str, Any]]:
    """Extract all expression images + optional target image into SYSTMS_POSE_BANK.
    Also returns single-frame target_pose (POSE_KEYPOINT) and optional contact-sheet preview tensor."""
    if not images_list and target_image is None:
        raise ValueError("connect at least one expression image or a target_image")

    entries: list[dict[str, Any]] = []
    thumbs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]] = []
    warnings: list[str] = []

    target_entry: dict[str, Any] | None = None
    if target_image is not None:
        Wg.check_interrupt()
        t_img = target_image[:1]
        H, W = int(t_img.shape[1]), int(t_img.shape[2])
        kps, sc, tag = extract_single_image(sapiens2_model, t_img, crop_mode=crop_mode, pupil_mode=pupil_mode)
        target_entry = make_pose_entry(kps, sc, W, H, label="target", crop_tag=tag)
        if target_entry["face_mean_score"] < float(score_floor):
            warnings.append(f"target low face conf ({target_entry['face_mean_score']:.2f})")
        if make_preview:
            rgb = (t_img[0, :, :, :3].detach().cpu().float().clamp(0, 1).numpy() * 255.0).astype(np.uint8)
            thumbs.append(("TARGET", rgb, kps, sc, target_entry["face_mean_score"]))

    for slot_name, tensor in images_list:
        if tensor is None:
            continue
        B = int(tensor.shape[0])
        for b in range(B):
            Wg.check_interrupt()
            single = tensor[b:b + 1]
            H, W = int(single.shape[1]), int(single.shape[2])
            lbl = slot_name if B == 1 else f"{slot_name}[{b}]"
            kps, sc, tag = extract_single_image(sapiens2_model, single, crop_mode=crop_mode, pupil_mode=pupil_mode)
            ent = make_pose_entry(kps, sc, W, H, label=lbl, crop_tag=tag)
            entries.append(ent)
            if ent["face_mean_score"] < float(score_floor):
                warnings.append(f"{lbl} low face conf ({ent['face_mean_score']:.2f})")
            if make_preview:
                rgb = (single[0, :, :, :3].detach().cpu().float().clamp(0, 1).numpy() * 255.0).astype(np.uint8)
                thumbs.append((lbl, rgb, kps, sc, ent["face_mean_score"]))

    # Guard against all-None expression slots when no target_image was provided
    if target_entry is None and not entries:
        raise ValueError("connect at least one expression image or a target_image")

    # Determine target_pose output: target_image if given, else first expression pose
    anchor = target_entry if target_entry is not None else entries[0]
    ak, asc = entry_arrays(anchor)
    target_pose = [G.build_raw308_frame(ak, asc, anchor["width"], anchor["height"])]

    bank: dict[str, Any] = {
        "type": Wg.POSE_BANK,
        "version": 1,
        "crop_mode": crop_mode,
        "pupil_mode": pupil_mode,
        "score_floor": float(score_floor),
        "target": target_entry,
        "poses": entries,
    }
    preview = Pl.plot_bank_contact_sheet(thumbs) if (make_preview and thumbs) else None
    stats = {
        "n_poses": len(entries),
        "has_target": target_entry is not None,
        "canvas": f"{anchor['width']}x{anchor['height']}",
        "mean_conf": float(np.mean([e["face_mean_score"] for e in entries])) if entries else anchor["face_mean_score"],
        "padded": sum(1 for e in ([target_entry] if target_entry else []) + entries if "pad" in e["crop_applied"]),
        "warnings": warnings,
    }
    return bank, target_pose, preview, stats
