"""SYSTMS-POSE engine_head_motion -- Depth-guided 3D head rotation, hidden-ear bilateral
reconstruction/reveal, driving-video head transfer (foreshortening-compensated), and
direct 1-wire musical groove rotation (nod_and_sway / bipolar_swing / bipolar_alternate)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import engine_curve_shaper as EShape
from .core import curves as C
from .core import goliath308 as G

HEAD_MODES = ("relative_to_frame0", "absolute_match")
LENGTH_MATCHES = ("loop", "ping_pong", "hold", "stretch")
GROOVE_STYLES = ("nod_and_sway", "bipolar_swing", "bipolar_alternate", "direct")

_FACE_IDS = list(range(70, 290))
_NOSE_BRIDGE_IDX = list(G.GROUPS["nose_bridge"])
_EYE_ALL_SET = set(G.GROUPS["l_eye_all"] + G.GROUPS["r_eye_all"])
_BROW_ALL_SET = set(G.GROUPS["l_brow"] + G.GROUPS["r_brow"])
_MOUTH_ALL_SET = set(range(188, 220))
_L_EAR_IDS = list(G.GROUPS["l_ear"])   # 220..245 (26 landmarks, 1:1 mirror with r_ear 246..271)
_R_EAR_IDS = list(G.GROUPS["r_ear"])   # 246..271
_EAR_ALL_SET = set(_L_EAR_IDS + _R_EAR_IDS)

_PIVOT_CX = 0.0
_PIVOT_CY = 0.25
_PIVOT_CZ = 0.28   # C1/C2 cervical neck pivot sits slightly ahead of ear back, keeping head centered over neck
_Z_REF = 0.90
_F_CAM = 7.0


def _sample_index(t: int, F_len: int, D: int, mode: str) -> float:
    if D <= 1:
        return 0.0
    if mode == "hold":
        return float(min(D - 1, max(0, t)))
    if mode == "loop":
        return float(t % D)
    if mode == "ping_pong":
        period = 2 * (D - 1)
        m = t % period
        return float(m if m < D else period - m)
    if F_len <= 1:
        return 0.0
    return float(t) * (D - 1) / float(F_len - 1)


def _interp_1d_seq(arr: np.ndarray, idx_f: float) -> np.ndarray:
    D = arr.shape[0]
    i0 = max(0, min(D - 1, int(math.floor(idx_f))))
    i1 = max(0, min(D - 1, i0 + 1))
    a = idx_f - i0
    return arr[i0] * (1.0 - a) + arr[i1] * a


def _rot_xyz(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    yaw_deg: float, pitch_deg: float, roll_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply yaw (around Y), pitch (around X), roll (around Z) in canonical skull coordinates.
    +yaw turns face toward image-right (+X); +pitch nods chin down (+Y); +roll tilts clockwise."""
    cyw, syw = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cpt, spt = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    crl, srl = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))

    x1 = x * cyw + z * syw
    z1 = -x * syw + z * cyw
    y2 = y * cpt - z1 * spt
    z2 = y * spt + z1 * cpt
    x3 = x1 * crl - y2 * srl
    y3 = x1 * srl + y2 * crl
    return x3, y3, z2


def _anatomical_face_z(uv: np.ndarray) -> np.ndarray:
    """Anthropometrically calibrated 3D cranial relief Z (in IOD units around skull pivot z=0)
    for landmarks 70..289 (220 points). Gives real nose-over-eye parallax, recessed eye sockets,
    curved dental-arc lips, and ears anchored back near the inter-auricular pivot."""
    fuv = uv[_FACE_IDS]
    rx = fuv[:, 0] - _PIVOT_CX
    ry = fuv[:, 1] - _PIVOT_CY

    # Curved 3D cranial cylinder/ellipsoid (center ~+1.04 IOD, temples ~+0.72 IOD)
    r2 = (rx / 1.15) ** 2 + (ry / 1.65) ** 2
    z = np.sqrt(np.clip(1.0 - np.minimum(r2, 0.98), 0.02, 1.0)) * 1.05

    for loc_i, idx in enumerate(_FACE_IDS):
        if idx == 178:
            # Nose tip: proud ~+0.48 IOD ahead of eye sockets (~30mm real nose projection)
            z[loc_i] = 1.48
        elif idx in _NOSE_BRIDGE_IDX:
            # Smooth slope down nose bridge from nasion (70) to tip (75)
            pos = _NOSE_BRIDGE_IDX.index(idx) / 5.0
            z[loc_i] = 1.12 + 0.30 * pos
        elif idx in G.GROUPS["nose_base"]:
            # Columella (179) prouder than outer nostril wings (180, 181)
            z[loc_i] = 1.32 if idx == 179 else (1.16 if idx in (180, 181) else 1.24)
        elif idx in _EYE_ALL_SET:
            # Eye sockets sit slightly recessed behind brow ridge and nose bridge
            z[loc_i] -= 0.08
        elif idx in _BROW_ALL_SET:
            # Supraorbital brow ridge slightly proud, tapering at outer tail
            z[loc_i] += 0.07 * max(0.2, 1.0 - abs(float(rx[loc_i])) * 0.6)
        elif idx in _MOUTH_ALL_SET:
            # Curved dental cylinder: central lips protrude ahead of tucked mouth corners
            corner_t = min(1.0, abs(float(rx[loc_i])) / 0.45)
            z[loc_i] += 0.18 * (1.0 - corner_t * corner_t) - 0.04 * corner_t
        elif idx == 76:
            z[loc_i] += 0.08   # labiomental groove
        elif idx == 77:
            z[loc_i] += 0.16   # chin tip
        elif idx in _EAR_ALL_SET:
            # Ears sit back near the inter-auricular skull pivot: front tragus ~+0.04, helix rim ~-0.20
            ear_edge = min(1.0, max(0.0, (abs(float(rx[loc_i])) - 0.85) / 0.35))
            z[loc_i] = 0.04 - 0.24 * ear_edge

    return z


def _sample_depth_map_z(
    depth_map: torch.Tensor,
    kps0: np.ndarray,
    sc0: np.ndarray,
    uv0: np.ndarray,
    cw: int,
    ch: int,
    iod0: float,
    z_prior: np.ndarray,
    invert_depth: bool = False,
) -> tuple[np.ndarray, float | None, str]:
    """Sample per-landmark 3D Z values from an input depth map IMAGE (white=near by default),
    calibrated into IOD units and fused safely with the anatomical head prior to reject
    background depth cliffs behind ears and jawline."""
    dm = depth_map.detach().cpu().float()
    if dm.ndim == 4:
        dm = dm[0]
    if dm.ndim == 3:
        if dm.shape[-1] >= 3:
            # Rec.709 luminance (handles RGB or grayscale-as-RGB depth images)
            lum = 0.2126 * dm[..., 0] + 0.7152 * dm[..., 1] + 0.0722 * dm[..., 2]
        else:
            lum = dm[..., 0]
    else:
        lum = dm
    if lum.shape[0] != ch or lum.shape[1] != cw:
        lum = F.interpolate(lum[None, None], size=(ch, cw), mode="bilinear", align_corners=False)[0, 0]
    d_arr = lum.numpy().astype(np.float64)
    if invert_depth:
        d_arr = 1.0 - d_arr

    # Foreground-preserving local patch sampling per landmark
    r_px = max(2, int(round(0.035 * max(20.0, iod0))))
    d_vals = np.full(len(_FACE_IDS), np.nan, dtype=np.float64)
    for loc_i, idx in enumerate(_FACE_IDS):
        if sc0[idx] < 0.15:
            continue
        px = int(round(float(kps0[idx, 0])))
        py = int(round(float(kps0[idx, 1])))
        if not (0 <= px < cw and 0 <= py < ch):
            continue
        x0, x1 = max(0, px - r_px), min(cw, px + r_px + 1)
        y0, y1 = max(0, py - r_px), min(ch, py + r_px + 1)
        patch = d_arr[y0:y1, x0:x1].reshape(-1)
        if patch.size == 0:
            continue
        # Silhouette landmarks (ears, chin) use 80th percentile (nearest surface) to reject background cliffs!
        if idx in _EAR_ALL_SET or idx in (76, 77):
            d_vals[loc_i] = float(np.percentile(patch, 80.0))
        else:
            d_vals[loc_i] = float(np.median(patch))

    # Calibrate depth map range using face core (eyes -> nose tip -> outer face)
    eye_locs = [_FACE_IDS.index(i) for i in (96, 97, 120, 121, 272, 281) if not np.isnan(d_vals[_FACE_IDS.index(i)])]
    core_locs = [li for li, idx in enumerate(_FACE_IDS) if idx < 220 and not np.isnan(d_vals[li])]
    if len(eye_locs) < 2 or len(core_locs) < 10:
        return z_prior.copy(), None, "fallback_prior"

    d_eyes = float(np.median(d_vals[eye_locs]))
    nose_loc = _FACE_IDS.index(178)
    d_nose = float(d_vals[nose_loc]) if not np.isnan(d_vals[nose_loc]) else float(np.percentile(d_vals[core_locs], 98.0))
    d_outer = float(np.percentile(d_vals[core_locs], 12.0))
    d_span = d_nose - d_outer
    if d_span < 0.008:
        return z_prior.copy(), None, "flat_depth_fallback"

    z_eyes_prior = float(np.median(z_prior[eye_locs]))
    z_span_prior = float(z_prior[nose_loc] - np.percentile(z_prior[core_locs], 12.0))
    scale_to_iod = max(0.35, z_span_prior) / d_span

    z_fused = z_prior.copy()
    for loc_i, idx in enumerate(_FACE_IDS):
        dv = d_vals[loc_i]
        if np.isnan(dv):
            continue
        z_m = z_eyes_prior + (dv - d_eyes) * scale_to_iod
        # Soft clamp against prior so background leaks can never shoot a landmark to infinity
        if idx in _EAR_ALL_SET:
            delta = float(np.clip(z_m - z_prior[loc_i], -0.35, 0.35))
            z_fused[loc_i] = z_prior[loc_i] + 0.65 * delta
        else:
            delta = float(np.clip(z_m - z_prior[loc_i], -0.55, 0.55))
            z_fused[loc_i] = z_prior[loc_i] + 0.82 * delta

    # Optional resting yaw refinement from L/R eye depth difference
    l_eye_locs = [_FACE_IDS.index(i) for i in (96, 97, 272) if not np.isnan(d_vals[_FACE_IDS.index(i)])]
    r_eye_locs = [_FACE_IDS.index(i) for i in (120, 121, 281) if not np.isnan(d_vals[_FACE_IDS.index(i)])]
    yaw_hint: float | None = None
    if l_eye_locs and r_eye_locs:
        z_l = float(np.median(z_fused[l_eye_locs]))
        z_r = float(np.median(z_fused[r_eye_locs]))
        # Subject's right eye closer (+z_r > z_l) means face is turned toward image-right (+yaw)
        yaw_hint = float(np.clip(math.degrees(math.atan2(z_r - z_l, 1.0)), -48.0, 48.0))

    return z_fused, yaw_hint, f"depth_map(span={d_span:.3f})"


def _build_3d_head_rig(
    kps0: np.ndarray,
    sc0: np.ndarray,
    cw: int,
    ch: int,
    depth_map: torch.Tensor | None = None,
    depth_strength: float = 1.0,
    invert_depth: bool = False,
    reconstruct_hidden_ear: bool = True,
) -> dict[str, Any]:
    """Precompute the subject's calibrated 3D head geometry from frame 0 (+ optional depth_map),
    including bilateral 3D reconstruction of any occluded/hidden ear for smooth reveal during turns."""
    o0, x0_ax, y0_ax, iod0, _ = G.cranial_frame(kps0, sc0)
    uv0 = G.to_canonical(kps0, o0, x0_ax, y0_ax, iod0)

    z_prior = _anatomical_face_z(uv0)
    depth_src = "anatomical_3d"
    yaw_depth_hint: float | None = None
    if depth_map is not None:
        z_raw, yaw_depth_hint, depth_src = _sample_depth_map_z(
            depth_map, kps0, sc0, uv0, cw, ch, float(iod0), z_prior, invert_depth=invert_depth
        )
    else:
        z_raw = z_prior

    # Scale relief around z_ref so depth_strength=0 is flat, 1.0 is true human relief
    ds = float(np.clip(depth_strength, 0.0, 2.5))
    z0 = _Z_REF + (z_raw - _Z_REF) * ds

    # Estimate still's resting head yaw & pitch at frame 0
    base_yaw0, base_pitch0 = G.estimate_head_yaw_pitch(kps0, sc0)
    if yaw_depth_hint is not None:
        base_yaw0 = 0.65 * base_yaw0 + 0.35 * yaw_depth_hint

    # Back-project frame-0 2D face landmarks onto 3D skull surface (exact pinhole inverse!)
    rx0 = uv0[_FACE_IDS, 0] - _PIVOT_CX
    ry0 = uv0[_FACE_IDS, 1] - _PIVOT_CY
    unproj0 = np.clip(_F_CAM - z0, 2.5, 12.0) / (_F_CAM - _Z_REF)
    X0 = rx0 * unproj0
    Y0 = ry0 * unproj0
    Z0 = z0.copy()

    # Reconstruct hidden/occluded ear by mirroring visible ear across canonical 3D skull sagittal plane!
    synth_side: str | None = None
    ear_syn_xyz: np.ndarray | None = None
    if reconstruct_hidden_ear:
        l_locs = [_FACE_IDS.index(i) for i in _L_EAR_IDS]
        r_locs = [_FACE_IDS.index(i) for i in _R_EAR_IDS]
        sc_l = float(sc0[_L_EAR_IDS].mean())
        sc_r = float(sc0[_R_EAR_IDS].mean())

        # Check ear compression (far ear gets narrow/collapsed in 3/4 poses even if Sapiens2 guesses it)
        l_span_x = float(np.ptp(uv0[_L_EAR_IDS, 0])) if sc_l > 0.15 else 0.0
        r_span_x = float(np.ptp(uv0[_R_EAR_IDS, 0])) if sc_r > 0.15 else 0.0

        l_hidden = (sc_l < 0.45) or (base_yaw0 > 12.0 and (sc_l < 0.72 or l_span_x < r_span_x * 0.65))
        r_hidden = (sc_r < 0.45) or (base_yaw0 < -12.0 and (sc_r < 0.72 or r_span_x < l_span_x * 0.65))

        if l_hidden and sc_r >= 0.40:
            # Un-rotate visible R ear around neck pivot into canonical frontal skull frame, mirror X -> -X, rotate back!
            Xc, Yc, Zc = _rot_xyz(X0[r_locs], Y0[r_locs], Z0[r_locs] - _PIVOT_CZ, -base_yaw0, -base_pitch0, 0.0)
            Xm, Ym, Zm = -Xc, Yc, Zc
            X_back, Y_back, Z_back = _rot_xyz(Xm, Ym, Zm, base_yaw0, base_pitch0, 0.0)
            ear_syn_xyz = np.stack([X_back, Y_back, Z_back + _PIVOT_CZ], axis=-1)
            synth_side = "l_ear"
        elif r_hidden and sc_l >= 0.40:
            Xc, Yc, Zc = _rot_xyz(X0[l_locs], Y0[l_locs], Z0[l_locs] - _PIVOT_CZ, -base_yaw0, -base_pitch0, 0.0)
            Xm, Ym, Zm = -Xc, Yc, Zc
            X_back, Y_back, Z_back = _rot_xyz(Xm, Ym, Zm, base_yaw0, base_pitch0, 0.0)
            ear_syn_xyz = np.stack([X_back, Y_back, Z_back + _PIVOT_CZ], axis=-1)
            synth_side = "r_ear"

    return {
        "z0": z0,
        "uv0": uv0,
        "base_yaw0": float(base_yaw0),
        "base_pitch0": float(base_pitch0),
        "depth_src": depth_src,
        "depth_strength": ds,
        "synth_side": synth_side,
        "ear_syn_xyz": ear_syn_xyz,
        "sc0": sc0.copy(),
    }


def _extract_driving_trajectory(driving_pose: Any) -> dict[str, Any]:
    """Extract per-frame (origin, foreshortening-compensated scale, roll, yaw, pitch) from driving pose."""
    dk, ds, dw, dh, fmt = G.parse_pose_keypoints(driving_pose)
    D = dk.shape[0]
    origins = np.zeros((D, 2), dtype=np.float64)
    scales_3d = np.zeros((D,), dtype=np.float64)
    rolls = np.zeros((D,), dtype=np.float64)
    yaws = np.zeros((D,), dtype=np.float64)
    pitches = np.zeros((D,), dtype=np.float64)

    for i in range(D):
        o, _, _, iod_2d, roll = G.cranial_frame(dk[i], ds[i])
        yaw, pitch = G.estimate_head_yaw_pitch(dk[i], ds[i])
        origins[i] = o
        rolls[i] = math.degrees(roll)
        yaws[i] = yaw
        pitches[i] = pitch

        # Foreshortening-compensated true 3D head scale:
        # Turning 35 deg sideways shrinks 2D IOD by cos(35 deg) even when camera distance is constant!
        cos_y = max(0.50, math.cos(math.radians(yaw)))
        iod_3d = max(1.0, float(iod_2d)) / cos_y
        # Cross-check with vertical eye-to-nose height (compensated by cos(pitch)) if available
        if ds[i, 178] > 0.25:
            h_2d = float(np.linalg.norm(dk[i, 178] - o))
            cos_p = max(0.55, math.cos(math.radians(pitch)))
            h_3d = max(1.0, h_2d / cos_p) / 0.56  # normalize to IOD units (~0.56 IOD neutral)
            scales_3d[i] = math.sqrt(iod_3d * h_3d)
        else:
            scales_3d[i] = iod_3d

    rolls = np.degrees(np.unwrap(np.radians(rolls)))
    return {
        "origins": origins,
        "scales_3d": scales_3d,
        "rolls": rolls,
        "yaws": yaws,
        "pitches": pitches,
        "width": dw,
        "height": dh,
        "frames": D,
        "fmt": fmt,
    }


def _build_groove_curves(
    groove_driver: Any,
    sf: int,
    F_len: int,
    groove_style: str,
    groove_yaw_deg: float,
    groove_pitch_deg: float,
    groove_roll_deg: float,
    warnings: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a single 0..1 music/LFO groove_driver curve into natural 3D yaw, pitch, roll degree curves
    that always start smoothly at 0 deg on frame 0 (zero frame-0 pop for Wan 2.2 I2V)."""
    C.check_choice(groove_style, GROOVE_STYLES, "groove_style")
    cv = C.resolve(groove_driver, sf, F_len, lo=-2.0, hi=2.0, what="groove_driver", warnings=warnings)
    x = cv.values.copy()
    x01 = np.clip(x, 0.0, 1.0)

    if groove_style == "direct":
        y_u = x
        p_u = x
        r_u = x
    elif groove_style == "bipolar_alternate":
        bip = EShape._make_bipolar_alternate(x01, thresh=0.32)
        y_u, p_u, r_u = bip, bip, bip
    elif groove_style == "bipolar_swing":
        sw = EShape._make_bipolar_swing(x01, thresh=0.32)
        y_u, p_u, r_u = sw, sw, sw
    else:  # "nod_and_sway" (default!) -- yaw & roll swing alternating L/R, pitch nods down on EVERY beat!
        sw = EShape._make_bipolar_swing(x01, thresh=0.32)
        y_u = sw
        r_u = sw * 0.85
        p_u = x01.copy()
        if F_len > 1:
            p_u[0] = 0.0

    # Gentle frame-0 anchor fade over first frame if frame 0 was non-zero
    if F_len > 1 and sf == 0:
        y_u[0] = 0.0
        p_u[0] = 0.0
        r_u[0] = 0.0

    return (
        y_u * float(groove_yaw_deg),
        p_u * float(groove_pitch_deg),
        r_u * float(groove_roll_deg),
    )


def apply_25d_head_transform(
    kps: np.ndarray,
    sc: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    shift_x_iod: float = 0.0,
    shift_y_iod: float = 0.0,
    scale_mul: float = 1.0,
    hide_occluded_ear: bool = True,
    pupil_mode: str = "derive_from_iris",
    rig: dict[str, Any] | None = None,
    depth_strength: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply calibrated 3D skull-pivot rotation (yaw/pitch/roll), depth relief, hidden-ear
    bilateral reveal, shift, and scale to one frame. Zero-angle is a C-infinity exact identity."""
    o, x_ax, y_ax, s, _ = G.cranial_frame(kps, sc)
    uv = G.to_canonical(kps, o, x_ax, y_ax, s)
    out_sc = sc.copy()

    if rig is not None:
        z_surf = rig["z0"]
        base_yaw0 = rig["base_yaw0"]
        synth_side = rig["synth_side"]
        ear_syn_xyz = rig["ear_syn_xyz"]
    else:
        z_raw = _anatomical_face_z(uv)
        z_surf = _Z_REF + (z_raw - _Z_REF) * float(np.clip(depth_strength, 0.0, 2.5))
        base_yaw0 = 0.0
        synth_side = None
        ear_syn_xyz = None

    has_motion = (
        abs(yaw_deg) > 1e-4
        or abs(pitch_deg) > 1e-4
        or abs(roll_deg) > 1e-4
        or abs(shift_x_iod) > 1e-5
        or abs(shift_y_iod) > 1e-5
        or abs(scale_mul - 1.0) > 1e-5
    )

    if has_motion:
        fuv = uv[_FACE_IDS].copy()
        rx, ry = fuv[:, 0] - _PIVOT_CX, fuv[:, 1] - _PIVOT_CY

        # Exact pinhole back-projection -> 0 deg is a bit-exact identity (zero frame-0 ear/scale pop!)
        unproj = np.clip(_F_CAM - z_surf, 2.5, 12.0) / (_F_CAM - _Z_REF)
        x0 = rx * unproj
        y0 = ry * unproj
        z0 = z_surf.copy()

        # Substitute 3D-mirrored hidden ear coordinates so it swings out cleanly when revealed!
        total_yaw = base_yaw0 + float(yaw_deg)
        if synth_side == "l_ear" and ear_syn_xyz is not None:
            l_locs = [_FACE_IDS.index(i) for i in _L_EAR_IDS]
            x0[l_locs] = ear_syn_xyz[:, 0]
            y0[l_locs] = ear_syn_xyz[:, 1]
            z0[l_locs] = ear_syn_xyz[:, 2]
        elif synth_side == "r_ear" and ear_syn_xyz is not None:
            r_locs = [_FACE_IDS.index(i) for i in _R_EAR_IDS]
            x0[r_locs] = ear_syn_xyz[:, 0]
            y0[r_locs] = ear_syn_xyz[:, 1]
            z0[r_locs] = ear_syn_xyz[:, 2]

        x3, y3, z2_rel = _rot_xyz(x0, y0, z0 - _PIVOT_CZ, yaw_deg, pitch_deg, roll_deg)
        z2 = z2_rel + _PIVOT_CZ

        persp = (_F_CAM - _Z_REF) / np.clip(_F_CAM - z2, 2.5, 12.0)
        uv[_FACE_IDS, 0] = _PIVOT_CX + (x3 * persp) * float(scale_mul) + float(shift_x_iod)
        uv[_FACE_IDS, 1] = _PIVOT_CY + (y3 * persp) * float(scale_mul) + float(shift_y_iod)

        # True-world-angle ear visibility: hides far ear behind cheek AND smoothly REVEALS
        # a reconstructed hidden ear as the head turns to expose that side!
        if hide_occluded_ear:
            # Left ear (subject's left / viewer's right) hides when total_yaw > +15..+26 deg
            vis_l = float(np.clip(1.0 - (total_yaw - 15.0) / 11.0, 0.0, 1.0))
            # Right ear (subject's right / viewer's left) hides when total_yaw < -15..-26 deg
            vis_r = float(np.clip(1.0 - (-total_yaw - 15.0) / 11.0, 0.0, 1.0))

            if synth_side == "l_ear":
                # Reconstructed hidden ear starts at original low conf on frame 0 and fades IN cleanly up to 0.90!
                reveal_blend = float(np.clip(abs(yaw_deg) / 6.0, 0.0, 1.0))
                target_sc = 0.90 * vis_l
                out_sc[_L_EAR_IDS] = out_sc[_L_EAR_IDS] * (1.0 - reveal_blend) + target_sc * reveal_blend
            else:
                out_sc[_L_EAR_IDS] *= vis_l

            if synth_side == "r_ear":
                reveal_blend = float(np.clip(abs(yaw_deg) / 6.0, 0.0, 1.0))
                target_sc = 0.90 * vis_r
                out_sc[_R_EAR_IDS] = out_sc[_R_EAR_IDS] * (1.0 - reveal_blend) + target_sc * reveal_blend
            else:
                out_sc[_R_EAR_IDS] *= vis_r

    out_k = G.from_canonical(uv, o, x_ax, y_ax, s)
    out_k[:70] = kps[:70]
    out_k, out_sc = G.apply_pupil_mode(out_k, out_sc, mode=pupil_mode)
    G.sync_coarse_head(out_k, out_sc)
    return out_k, out_sc


def run_attach_head_motion(
    face_pose: Any,
    driving_pose: Any = None,
    depth_map: torch.Tensor | None = None,
    depth_strength: float = 1.0,
    invert_depth: bool = False,
    reconstruct_hidden_ear: bool = True,
    mode: str = "relative_to_frame0",
    roll_strength: Any = 1.0,
    yaw_pitch_strength: Any = 1.0,
    translation_strength: Any = 0.75,
    scale_strength: Any = 0.5,
    length_match: str = "loop",
    smoothing: float = 0.35,
    groove_driver: Any = None,
    groove_style: str = "nod_and_sway",
    groove_yaw_deg: float = 12.0,
    groove_pitch_deg: float = 6.0,
    groove_roll_deg: float = 6.0,
    yaw_deg: Any = 0.0,
    pitch_deg: Any = 0.0,
    roll_deg: Any = 0.0,
    bob_x: Any = 0.0,
    bob_y: Any = 0.0,
    hide_occluded_ear: bool = True,
    mix: Any = 1.0,
    start_frame: int = 0,
    pupil_mode: str = "derive_from_iris",
) -> tuple[list[dict[str, Any]], list[float], list[float], list[float], dict[str, Any]]:
    """Attach depth-guided 3D head rotation, hidden-ear reveal, driving video motion, and/or
    1-wire musical groove rotation onto face_pose."""
    C.check_choice(mode, HEAD_MODES, "mode")
    C.check_choice(length_match, LENGTH_MATCHES, "length_match")
    C.check_choice(groove_style, GROOVE_STYLES, "groove_style")
    C.check_choice(pupil_mode, G.PUPIL_MODES, "pupil_mode")

    kps_in, sc_in, cw, ch, fmt = G.parse_pose_keypoints(face_pose)
    if fmt != "raw_308":
        raise ValueError(f"Attach Head Motion requires Sapiens2 raw_308 face_pose (got {fmt})")

    sf = max(0, int(start_frame))
    warnings: list[str] = []

    # Pre-extract driving trajectory so a single-frame target_pose automatically expands to match
    # a driving video or connected music/degree curve!
    tr: dict[str, Any] | None = None
    if driving_pose is not None:
        tr = _extract_driving_trajectory(driving_pose)

    if kps_in.shape[0] > 1:
        F_len = int(kps_in.shape[0])
    else:
        lens = [
            1,
            tr["frames"] if tr is not None else 1,
            C.length_of(groove_driver),
            C.length_of(yaw_deg),
            C.length_of(pitch_deg),
            C.length_of(roll_deg),
            C.length_of(bob_x),
            C.length_of(bob_y),
            C.length_of(mix),
        ]
        F_len = max(1, int(max(lens)))

    c_mix = C.resolve(mix, sf, F_len, lo=0.0, hi=1.0, what="mix", warnings=warnings)
    if c_mix.is_zero():
        zeros = [0.0] * F_len
        if F_len == kps_in.shape[0] and isinstance(face_pose, list):
            return (
                face_pose,
                zeros, zeros, zeros,
                {"frames": F_len, "canvas": f"{cw}x{ch}", "mix": "0 (bypass)", "warnings": warnings},
            )
        idx_map = np.minimum(np.arange(F_len), kps_in.shape[0] - 1)
        return (
            G.build_raw308_sequence(kps_in[idx_map], sc_in[idx_map], cw, ch),
            zeros, zeros, zeros,
            {"frames": F_len, "canvas": f"{cw}x{ch}", "mix": "0 (bypass)", "warnings": warnings},
        )

    # Precompute subject's 3D head rig (+ optional depth map + hidden ear reconstruction) from frame 0
    rig = _build_3d_head_rig(
        kps_in[0], sc_in[0], cw, ch,
        depth_map=depth_map,
        depth_strength=depth_strength,
        invert_depth=invert_depth,
        reconstruct_hidden_ear=reconstruct_hidden_ear,
    )

    c_rstr = C.resolve(roll_strength, sf, F_len, lo=0.0, hi=2.5, what="roll_strength", warnings=warnings)
    c_ypstr = C.resolve(yaw_pitch_strength, sf, F_len, lo=0.0, hi=2.5, what="yaw_pitch_strength", warnings=warnings)
    c_tstr = C.resolve(translation_strength, sf, F_len, lo=0.0, hi=2.5, what="translation_strength", warnings=warnings)
    c_sstr = C.resolve(scale_strength, sf, F_len, lo=0.0, hi=2.5, what="scale_strength", warnings=warnings)

    c_yaw_add = C.resolve(yaw_deg, sf, F_len, lo=-55.0, hi=55.0, what="yaw_deg", warnings=warnings)
    c_pitch_add = C.resolve(pitch_deg, sf, F_len, lo=-45.0, hi=45.0, what="pitch_deg", warnings=warnings)
    c_roll_add = C.resolve(roll_deg, sf, F_len, lo=-60.0, hi=60.0, what="roll_deg", warnings=warnings)
    c_bx = C.resolve(bob_x, sf, F_len, lo=-2.0, hi=2.0, what="bob_x", warnings=warnings)
    c_by = C.resolve(bob_y, sf, F_len, lo=-2.0, hi=2.0, what="bob_y", warnings=warnings)

    # Optional 1-wire musical groove rotation
    if groove_driver is not None:
        g_yaw, g_pitch, g_roll = _build_groove_curves(
            groove_driver, sf, F_len, groove_style,
            groove_yaw_deg, groove_pitch_deg, groove_roll_deg, warnings,
        )
        groove_desc = f"{groove_style}(y={groove_yaw_deg:g},p={groove_pitch_deg:g},r={groove_roll_deg:g})"
    else:
        g_yaw = np.zeros(F_len, dtype=np.float64)
        g_pitch = np.zeros(F_len, dtype=np.float64)
        g_roll = np.zeros(F_len, dtype=np.float64)
        groove_desc = None

    # Extract driving video trajectory if wired
    drv_yaw = np.zeros((F_len,), dtype=np.float64)
    drv_pitch = np.zeros((F_len,), dtype=np.float64)
    drv_roll = np.zeros((F_len,), dtype=np.float64)
    drv_dx_iod = np.zeros((F_len,), dtype=np.float64)
    drv_dy_iod = np.zeros((F_len,), dtype=np.float64)
    drv_scale = np.ones((F_len,), dtype=np.float64)
    drv_src = "procedural_only"

    if tr is not None:
        D = tr["frames"]
        drv_src = f"{tr['fmt']}({D}f)"

        sm = float(np.clip(smoothing, 0.0, 0.95))
        if sm > 1e-4 and D >= 3:
            tr["rolls"] = C.smooth_1d(tr["rolls"], sm)
            tr["yaws"] = C.smooth_1d(tr["yaws"], sm)
            tr["pitches"] = C.smooth_1d(tr["pitches"], sm)
            tr["scales_3d"] = C.smooth_1d(tr["scales_3d"], sm)
            tr["origins"][:, 0] = C.smooth_1d(tr["origins"][:, 0], sm)
            tr["origins"][:, 1] = C.smooth_1d(tr["origins"][:, 1], sm)

        base_o0, _, _, base_iod0, base_roll0 = G.cranial_frame(kps_in[0], sc_in[0])
        base_roll0_deg = math.degrees(base_roll0)
        base_yaw0 = rig["base_yaw0"]
        base_pitch0 = rig["base_pitch0"]

        o_ref = tr["origins"][0]
        sc_ref = max(1.0, float(tr["scales_3d"][0]))
        r_ref = float(tr["rolls"][0])
        y_ref = float(tr["yaws"][0])
        p_ref = float(tr["pitches"][0])

        for t in range(F_len):
            idx_f = _sample_index(sf + t, sf + F_len, D, length_match)
            o_t = _interp_1d_seq(tr["origins"], idx_f)
            sc_t = float(_interp_1d_seq(tr["scales_3d"], idx_f))
            r_t = float(_interp_1d_seq(tr["rolls"], idx_f))
            y_t = float(_interp_1d_seq(tr["yaws"], idx_f))
            p_t = float(_interp_1d_seq(tr["pitches"], idx_f))

            if mode == "relative_to_frame0":
                drv_roll[t] = r_t - r_ref
                drv_yaw[t] = y_t - y_ref
                drv_pitch[t] = p_t - p_ref
                drv_dx_iod[t] = float(o_t[0] - o_ref[0]) / sc_ref
                drv_dy_iod[t] = float(o_t[1] - o_ref[1]) / sc_ref
                drv_scale[t] = sc_t / sc_ref
            else:
                drv_roll[t] = r_t - base_roll0_deg
                drv_yaw[t] = y_t - base_yaw0
                drv_pitch[t] = p_t - base_pitch0
                sx_c = float(cw) / max(1.0, float(tr["width"]))
                sy_c = float(ch) / max(1.0, float(tr["height"]))
                drv_dx_iod[t] = (float(o_t[0]) * sx_c - float(base_o0[0])) / max(1.0, float(base_iod0))
                drv_dy_iod[t] = (float(o_t[1]) * sy_c - float(base_o0[1])) / max(1.0, float(base_iod0))
                drv_scale[t] = (sc_t * min(sx_c, sy_c)) / max(1.0, float(base_iod0))

    out_k = np.zeros((F_len, G.NUM_KEYPOINTS, 2), dtype=np.float32)
    out_s = np.zeros((F_len, G.NUM_KEYPOINTS), dtype=np.float32)
    yaw_out: list[float] = []
    pitch_out: list[float] = []
    roll_out: list[float] = []

    for t in range(F_len):
        m = float(c_mix[t])
        tot_yaw = drv_yaw[t] * float(c_ypstr[t]) + float(g_yaw[t]) + float(c_yaw_add[t])
        tot_pitch = drv_pitch[t] * float(c_ypstr[t]) + float(g_pitch[t]) + float(c_pitch_add[t])
        tot_roll = drv_roll[t] * float(c_rstr[t]) + float(g_roll[t]) + float(c_roll_add[t])
        tot_dx = drv_dx_iod[t] * float(c_tstr[t]) + float(c_bx[t]) * 0.25
        tot_dy = drv_dy_iod[t] * float(c_tstr[t]) + float(c_by[t]) * 0.25
        tot_sc = 1.0 + (drv_scale[t] - 1.0) * float(c_sstr[t])
        tot_sc = float(np.clip(tot_sc, 0.35, 2.5))

        yaw_out.append(float(tot_yaw * m))
        pitch_out.append(float(tot_pitch * m))
        roll_out.append(float(tot_roll * m))

        src_t = min(kps_in.shape[0] - 1, t)
        if m <= 1e-6:
            out_k[t] = kps_in[src_t]
            out_s[t] = sc_in[src_t]
            continue

        tk, ts = apply_25d_head_transform(
            kps_in[src_t], sc_in[src_t],
            yaw_deg=tot_yaw * m,
            pitch_deg=tot_pitch * m,
            roll_deg=tot_roll * m,
            shift_x_iod=tot_dx * m,
            shift_y_iod=tot_dy * m,
            scale_mul=1.0 + (tot_sc - 1.0) * m,
            hide_occluded_ear=hide_occluded_ear,
            pupil_mode=pupil_mode,
            rig=rig,
            depth_strength=depth_strength,
        )
        out_k[t] = tk
        out_s[t] = ts

    seq = G.build_raw308_sequence(out_k, out_s, cw, ch)
    stats = {
        "frames": F_len,
        "canvas": f"{cw}x{ch}",
        "driving": drv_src,
        "depth": rig["depth_src"],
        "ear_synth": rig["synth_side"],
        "groove": groove_desc,
        "mode": mode if driving_pose is not None else ("groove" if groove_driver is not None else "procedural"),
        "yaw_range": f"{min(yaw_out):.1f}..{max(yaw_out):.1f}deg",
        "pitch_range": f"{min(pitch_out):.1f}..{max(pitch_out):.1f}deg",
        "roll_range": f"{min(roll_out):.1f}..{max(roll_out):.1f}deg",
        "mix": c_mix.describe(),
        "warnings": warnings,
    }
    return seq, yaw_out, pitch_out, roll_out, stats
