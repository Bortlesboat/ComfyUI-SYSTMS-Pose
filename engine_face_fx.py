"""SYSTMS-POSE engine_face_fx -- Multi-feature facial choreography & soundwave motion templates.
Operates directly on Goliath-308 canonical landmarks so spatial traveling waves, orbital cycles,
coordinated unilateral winks, and surreal/non-human movements (independent crossed eyes,
chameleon eyes, rubber vortex, bass shockwaves) layer non-destructively onto any POSE_KEYPOINT."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .core import curves as C
from .core import goliath308 as G

FX_MOTIONS = (
    "eyebrow_wave_wink",
    "mouth_wave",
    "rodent_chew_circle",
    "strong_wink",
    "soundwave_ripple",
    "bass_shockwave",
    "audio_eq_face",
    "vocal_vibrato_trill",
    "crossed_eyes_goofy",
    "wall_eyed_derp",
    "rubber_vortex",
    "inhale_squash_pop",
)

FX_DIRECTIONS = ("left_to_right", "right_to_left", "center_out", "outside_in")
FX_PLAYBACKS = ("loop", "ping_pong", "once", "driver_phase")

PROMPT_HINTS: dict[str, str] = {
    "eyebrow_wave_wink": (
        "playful rhythmic eyebrow wave rippling from side to side across the forehead, "
        "with each eye winking smoothly shut in sync as the eyebrow above it dips to its lowest point"
    ),
    "mouth_wave": (
        "surreal elastic mouth rippling sideways into a smooth fluid sine-wave shape, "
        "rubbery lips undulating continuously across the face"
    ),
    "rodent_chew_circle": (
        "playful puckered lips nibbling and orbiting in tight circular rodent-like chewing motions, "
        "with the nose tip and nostrils twitching and circling subtly in sync"
    ),
    "strong_wink": (
        "emphatic exaggerated one-eyed wink with the eyebrow pulled down low, tightly squeezed shut eye "
        "with prominent crow's-feet wrinkles, raised bunched cheekbone, flared nostril, and the same-side "
        "mouth corner pulled sharply upward toward the cheek"
    ),
    "soundwave_ripple": (
        "surreal rubbery face rippling smoothly like a living audio soundwave, elastic undulation "
        "traveling continuously across eyebrows, eyes, cheeks, nose, and lips"
    ),
    "bass_shockwave": (
        "dramatic concentric shockwave ripple expanding radially outward from the mouth across cheeks, "
        "eyes, eyebrows, and ears like a heavy bass-drop pressure wave"
    ),
    "audio_eq_face": (
        "rhythmic musical face pulsing across separate horizontal zones — ears, eyebrows, eyes, and lips "
        "bouncing in staggered harmonic sequence like an animated audio equalizer"
    ),
    "vocal_vibrato_trill": (
        "rapid expressive mouth vibrato and fluttering elastic lips quivering rhythmically like an "
        "energetic vocal trill or synth wobble with animated jaw and cheeks"
    ),
    "crossed_eyes_goofy": (
        "goofy cross-eyed expression with both pupils sharply converged inward toward the bridge of the nose, "
        "wide playful eyelids, raised eyebrows, and a cheeky scrunched nose and puckered smirk"
    ),
    "wall_eyed_derp": (
        "surreal cartoon chameleon eyes drifting and rolling independently in opposite outward directions "
        "with quirky asymmetrical brows and wide unblinking stare"
    ),
    "rubber_vortex": (
        "surreal elastic cartoon face twisting and swirling playfully around the nose tip like stretchy "
        "taffy while the head silhouette stays locked"
    ),
    "inhale_squash_pop": (
        "exaggerated cartoon squash-and-stretch expression, pinching tightly inward toward the nose "
        "like sucking a sour lemon before bursting outward into wide-eyed shocked surprise"
    ),
}

_ALL_LIPS = list(range(188, 220))
_UPPER_LIPS = G.GROUPS["upper_outer_lip"] + G.GROUPS["upper_inner_lip"]
_LOWER_LIPS = G.GROUPS["lower_outer_lip"] + G.GROUPS["lower_inner_lip"]
_L_BROW = G.GROUPS["l_brow"]
_R_BROW = G.GROUPS["r_brow"]
_ALL_BROWS = _R_BROW + _L_BROW
_ALL_FACE_NO_PUPIL = list(range(70, 290))


def _close_eye(
    uv: np.ndarray,
    sc: np.ndarray,
    side: str,
    amount: float,
    cheek_lift: float = 0.0,
) -> None:
    """Close (>0) or widen (<0) one eye cleanly. `side` is 'l' (image-right) or 'r' (image-left)."""
    if abs(amount) < 1e-5 and abs(cheek_lift) < 1e-5:
        return
    if side == "l":
        inner_i, outer_i = 96, 97
        up_lid, crease, lo_lid, iris_ids = (
            G.GROUPS["l_eye_upper_lid"], G.GROUPS["l_eye_crease"],
            G.GROUPS["l_eye_lower_lid"], G.GROUPS["l_iris"],
        )
    else:
        inner_i, outer_i = 120, 121
        up_lid, crease, lo_lid, iris_ids = (
            G.GROUPS["r_eye_upper_lid"], G.GROUPS["r_eye_crease"],
            G.GROUPS["r_eye_lower_lid"], G.GROUPS["r_iris"],
        )

    c_in, c_out = uv[inner_i], uv[outer_i]
    dx = float(c_out[0] - c_in[0])
    dx_safe = dx if abs(dx) > 1e-5 else 1e-5
    lo_mean_y = float(np.mean(uv[lo_lid, 1]))
    up_mean_y = float(np.mean(uv[up_lid, 1]))
    eye_h = max(0.03, lo_mean_y - up_mean_y)

    def _prof(pt: np.ndarray) -> tuple[float, float]:
        u_t = float(np.clip((pt[0] - c_in[0]) / dx_safe, 0.0, 1.0))
        return u_t, float(c_in[1] * (1.0 - u_t) + c_out[1] * u_t)

    if amount > 1e-5:
        blink = min(1.0, amount)
        # Higher cheek_lift raises the lid-meeting line (squeezed wink vs relaxed sleep blink!)
        meet_bias = max(0.10, 0.45 - 0.30 * cheek_lift)
        for idx in up_lid:
            u_t, mid_y = _prof(uv[idx])
            meet_y = mid_y + (lo_mean_y - mid_y) * meet_bias
            uv[idx, 1] = uv[idx, 1] * (1.0 - blink) + meet_y * blink
        for idx in crease:
            u_t, _ = _prof(uv[idx])
            uv[idx, 1] += blink * eye_h * 0.55 * math.sin(u_t * math.pi)
        for idx in lo_lid:
            u_t, mid_y = _prof(uv[idx])
            meet_y = mid_y + (lo_mean_y - mid_y) * meet_bias
            lo_pull = min(0.85, blink * (0.35 + 0.45 * cheek_lift))
            uv[idx, 1] = uv[idx, 1] * (1.0 - lo_pull) + meet_y * lo_pull
        ic = uv[iris_ids[0]].copy()
        for idx in iris_ids:
            uv[idx, 1] = ic[1] + (uv[idx, 1] - ic[1]) * max(0.05, 1.0 - blink * 0.95)
            if blink > 0.70:
                sc[idx] *= max(0.0, 1.0 - (blink - 0.70) / 0.25)
    elif amount < -1e-5:
        wide = min(1.5, -amount)
        for idx in up_lid:
            u_t, _ = _prof(uv[idx])
            uv[idx, 1] -= wide * 0.085 * math.sin(u_t * math.pi)
        for idx in crease:
            u_t, _ = _prof(uv[idx])
            uv[idx, 1] -= wide * 0.075 * math.sin(u_t * math.pi)
        for idx in lo_lid:
            u_t, _ = _prof(uv[idx])
            uv[idx, 1] += wide * 0.032 * math.sin(u_t * math.pi)

    if cheek_lift > 1e-5:
        for idx in lo_lid:
            u_t, _ = _prof(uv[idx])
            uv[idx, 1] -= cheek_lift * 0.055 * math.sin(u_t * math.pi)


def _spatial_coord(x_norm: float, direction: str) -> float:
    """Map normalized horizontal coordinate x_norm in [0, 1] (0=image-left, 1=image-right)
    according to wave travel direction."""
    if direction == "left_to_right":
        return x_norm
    if direction == "right_to_left":
        return 1.0 - x_norm
    if direction == "center_out":
        return abs(x_norm - 0.5) * 2.0
    # outside_in
    return 1.0 - abs(x_norm - 0.5) * 2.0


def _apply_fx_frame(
    base_kps: np.ndarray,
    base_sc: np.ndarray,
    motion: str,
    phase: float,
    direction: str,
    wave_cycles: float,
    amp: float,
    sec: float,
    ping_dir_sign: float = 1.0,
    pupil_mode: str = "derive_from_iris",
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one frame of a multi-feature facial choreography template in canonical skull space."""
    if abs(amp) < 1e-6:
        return base_kps.copy(), base_sc.copy()

    o, x_ax, y_ax, s, _ = G.cranial_frame(base_kps, base_sc)
    uv = G.to_canonical(base_kps, o, x_ax, y_ax, s)
    sc = base_sc.copy()

    wc = max(0.2, float(wave_cycles))
    two_pi = 2.0 * math.pi
    mc_x = 0.5 * float(uv[188, 0] + uv[189, 0])
    mc_y = 0.5 * float(uv[190, 1] + uv[191, 1])
    mw = max(0.15, float(abs(uv[189, 0] - uv[188, 0])))

    # ---- 1. Eyebrow Mexican Wave + Synced Eye Winks at Troughs ----
    if motion == "eyebrow_wave_wink":
        bx_min = float(np.min(uv[_ALL_BROWS, 0]))
        bx_max = float(np.max(uv[_ALL_BROWS, 0]))
        bx_span = max(0.2, bx_max - bx_min)

        def _wave_at(u_x: float) -> float:
            xn = float(np.clip((u_x - bx_min) / bx_span, 0.0, 1.0))
            sp = _spatial_coord(xn, direction)
            return math.sin(two_pi * (phase - sp * wc))

        for idx in _ALL_BROWS:
            u0 = float(uv[idx, 0])
            xn = float(np.clip((u0 - bx_min) / bx_span, 0.0, 1.0))
            sp = _spatial_coord(xn, direction)
            w = math.sin(two_pi * (phase - sp * wc))
            # Lift up cleanly at crest (-y), dip down decisively at trough (+y)
            uv[idx, 1] -= w * 0.24 * amp
            # Subtle horizontal caterpillar stretch at wave slopes
            uv[idx, 0] = u0 + math.cos(two_pi * (phase - sp * wc)) * 0.025 * amp

        # Eye creases follow brow subtly
        for idx in G.GROUPS["l_eye_crease"] + G.GROUPS["r_eye_crease"]:
            w = _wave_at(float(uv[idx, 0]))
            uv[idx, 1] -= w * 0.055 * amp

        # Synced eye winks right when the brow directly above each eye hits its LOWEST point!
        if sec > 1e-4:
            for side, iris_i in (("r", 281), ("l", 272)):
                w_eye = _wave_at(float(uv[iris_i, 0]))
                if w_eye < -0.15:
                    # Smooth bell peaking to 1.0 right at the brow trough (w_eye == -1.0)
                    wink_t = min(1.0, ((-w_eye - 0.15) / 0.85) ** 0.85) * min(1.3, amp * sec)
                    _close_eye(uv, sc, side, min(1.0, wink_t), cheek_lift=0.25 * min(1.0, wink_t))
                elif w_eye > 0.35:
                    # Subtle wide pop at brow peak
                    wide_t = ((w_eye - 0.35) / 0.65) * 0.35 * amp * sec
                    _close_eye(uv, sc, side, -wide_t)

    # ---- 2. Traveling Sinusoidal Mouth Wave ----
    elif motion == "mouth_wave":
        lx_min = float(np.min(uv[_ALL_LIPS, 0]))
        lx_max = float(np.max(uv[_ALL_LIPS, 0]))
        lx_span = max(0.15, lx_max - lx_min)

        for idx in _ALL_LIPS:
            u0 = float(uv[idx, 0])
            xn = float(np.clip((u0 - lx_min) / lx_span, 0.0, 1.0))
            sp = _spatial_coord(xn, direction)
            # Soft taper near extreme mouth corners so lips stay continuous (0.45 at corners, 1.0 inside)
            taper = 0.45 + 0.55 * math.sin(xn * math.pi)
            w = math.sin(two_pi * (phase - sp * wc))
            uv[idx, 1] -= w * 0.17 * amp * taper
            # Secondary: elastic lip parting/thickness pulsing along the wave crests
            if sec > 1e-4:
                part = (0.5 + 0.5 * math.cos(two_pi * (phase - sp * wc))) * 0.045 * amp * sec * taper
                if idx in _UPPER_LIPS:
                    uv[idx, 1] -= part * 0.45
                elif idx in _LOWER_LIPS:
                    uv[idx, 1] += part * 0.95
                # Slight lateral rubber travel
                uv[idx, 0] = u0 + math.cos(two_pi * (phase - sp * wc)) * 0.025 * amp * taper

        # Chin gently follows center mouth wave
        w_mid = math.sin(two_pi * (phase - _spatial_coord(0.5, direction) * wc))
        uv[76, 1] -= w_mid * 0.08 * amp
        uv[77, 1] -= w_mid * 0.06 * amp
        uv[76, 0] += math.cos(two_pi * phase) * 0.03 * amp

    # ---- 3. Rodent Chew Circles (Puckered Mouth Orbit + Following Nose Twitch) ----
    elif motion == "rodent_chew_circle":
        ang = two_pi * phase * (1.0 if direction in ("left_to_right", "center_out") else -1.0)
        # Constant pucker + rhythmic 2x bite compression
        puck = min(1.3, 0.72 * amp)
        bite = 0.5 + 0.5 * math.sin(2.0 * ang)
        sx = max(0.46, 1.0 - 0.36 * puck - 0.06 * bite * amp)
        sy = 1.0 + 0.22 * puck - 0.14 * bite * amp
        dx_m = math.cos(ang) * 0.14 * amp
        dy_m = math.sin(ang) * 0.11 * amp

        uv[_ALL_LIPS, 0] = mc_x + (uv[_ALL_LIPS, 0] - mc_x) * sx + dx_m
        uv[_ALL_LIPS, 1] = mc_y + (uv[_ALL_LIPS, 1] - mc_y) * sy + dy_m
        # Slight cyclic mouth nibbling aperture on bottom of orbit
        nib = max(0.0, math.sin(ang)) * 0.11 * amp
        uv[_LOWER_LIPS, 1] += nib
        # Chin tracks jaw orbit cleanly
        uv[76, 0] += dx_m * 0.75
        uv[76, 1] += dy_m * 0.75 + nib * 0.65
        uv[77, 0] += dx_m * 0.60
        uv[77, 1] += dy_m * 0.65 + nib * 0.75

        # Nose trails ~35 deg behind mouth in a smaller matching orbital circle + cute bunny scrunch!
        if sec > 1e-4:
            n_ang = ang - 0.62
            dx_n = math.cos(n_ang) * 0.070 * amp * sec
            dy_n = math.sin(n_ang) * 0.055 * amp * sec
            nb_c = uv[179].copy()
            flare = 1.0 + (0.08 + 0.08 * math.sin(2.0 * n_ang)) * amp * sec
            uv[G.GROUPS["nose_base"], 0] = nb_c[0] + (uv[G.GROUPS["nose_base"], 0] - nb_c[0]) * flare + dx_n
            uv[G.GROUPS["nose_base"], 1] += dy_n - 0.025 * amp * sec
            uv[72, 0] += dx_n * 0.45
            uv[72, 1] += dy_n * 0.45
            uv[75, 0] += dx_n * 0.70
            uv[75, 1] += dy_n * 0.70

    # ---- 4. Strong Emphatic Cheek Wink (Eye Slam + Brow Drop + Mouth Corner Yank Up + Nostril Pull) ----
    elif motion == "strong_wink":
        # Smooth bell envelope over cycle 0..1 (peaks at phase=0.5 in loop/once, or tracks direct phase in driver_phase!)
        if ping_dir_sign < 0.0:
            # In ping_pong, alternate between image-left ('r') and image-right ('l') eye!
            side = "l" if direction in ("left_to_right", "center_out") else "r"
        else:
            side = "r" if direction in ("left_to_right", "center_out") else "l"

        # Smooth emphatic pulse (quick snap in, juicy hold at peak, smooth release)
        env = math.sin(math.pi * max(0.0, min(1.0, phase))) ** 0.65
        w_amt = env * amp
        side_sgn = 1.0 if side == "l" else -1.0  # +1 = image-right (subject left), -1 = image-left (subject right)

        # 1. Target eye slams shut with strong lower-lid cheek push & outer-corner crow's-feet pinch!
        _close_eye(uv, sc, side, min(1.0, w_amt * 1.15), cheek_lift=min(1.5, w_amt * (0.85 + 0.50 * sec)))
        outer_c = 97 if side == "l" else 121
        outer_lo = 145 if side == "l" else 162
        uv[[outer_c, outer_lo], 1] -= w_amt * 0.035 * (0.5 + 0.5 * sec)
        uv[[outer_c, outer_lo], 0] -= side_sgn * w_amt * 0.025 * (0.5 + 0.5 * sec)
        # Opposite eye stays bright / slightly wide in playful contrast
        opp_side = "r" if side == "l" else "l"
        _close_eye(uv, sc, opp_side, -0.25 * w_amt * sec)

        # 2. Same-side eyebrow slams DOWN over shut eye; opposite brow cocks cheekily UP!
        same_brow = _L_BROW if side == "l" else _R_BROW
        opp_brow = _R_BROW if side == "l" else _L_BROW
        uv[same_brow, 1] += w_amt * 0.16
        uv[same_brow, 0] -= side_sgn * w_amt * 0.03
        uv[opp_brow, 1] -= w_amt * 0.08 * sec

        # 3. Same-side mouth corner yanks SHARPLY UP & OUT toward cheekbone (+ upper lip smirk!)
        if sec > 1e-4:
            cheek_pull = w_amt * sec
            for idx in _ALL_LIPS:
                # 0 at opposite corner -> 1 at target wink-side corner
                x_side = ((float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6)) * side_sgn
                t_c = float(np.clip((x_side + 0.45) / 1.45, 0.0, 1.0))
                w_lip = t_c ** 1.45
                uv[idx, 1] -= cheek_pull * 0.25 * w_lip
                uv[idx, 0] += side_sgn * cheek_pull * 0.13 * w_lip
            # Subtle chin follow toward wink side
            uv[76, 0] += side_sgn * cheek_pull * 0.05
            uv[76, 1] -= cheek_pull * 0.06
            uv[77, 0] += side_sgn * cheek_pull * 0.04
            # 4. Same-side nostril wing pulls up toward bunched cheek!
            nostril_ids = [181, 185, 186, 187] if side == "l" else [180, 182, 183, 184]
            uv[nostril_ids, 1] -= cheek_pull * 0.075
            uv[nostril_ids, 0] += side_sgn * cheek_pull * 0.035
            uv[178, 0] += side_sgn * cheek_pull * 0.025
            uv[178, 1] -= cheek_pull * 0.025

    # ---- 5. Whole-Face Soundwave Oscilloscope Ripple ----
    elif motion == "soundwave_ripple":
        # Vertical or horizontal traveling sine distortion across every facial landmark
        horiz = direction in ("left_to_right", "right_to_left")
        sgn_d = 1.0 if direction in ("left_to_right", "center_out") else -1.0
        for idx in _ALL_FACE_NO_PUPIL:
            if horiz:
                coord = (float(uv[idx, 0]) + 1.1) / 2.2
                w = math.sin(two_pi * (phase - sgn_d * coord * wc))
                uv[idx, 1] += w * 0.19 * amp
                uv[idx, 0] += math.cos(two_pi * (phase - sgn_d * coord * wc)) * 0.045 * amp * sec
            else:
                coord = (float(uv[idx, 1]) + 0.6) / 2.0
                w = math.sin(two_pi * (phase - sgn_d * coord * wc))
                uv[idx, 0] += w * 0.21 * amp
                uv[idx, 1] += math.cos(two_pi * (phase - sgn_d * coord * wc)) * 0.05 * amp * sec

    # ---- 6. Radial Concentric Bass Shockwave ----
    elif motion == "bass_shockwave":
        cx, cy = float(uv[178, 0]), float(uv[178, 1]) + 0.12
        outward = direction in ("left_to_right", "center_out")
        ring_r = (phase if outward else (1.0 - phase)) * 1.45
        ring_w = 0.32 / max(0.5, wc)

        for idx in _ALL_FACE_NO_PUPIL:
            dx = float(uv[idx, 0]) - cx
            dy = float(uv[idx, 1]) - cy
            r = math.hypot(dx, dy)
            # Gaussian pulse ring centered at ring_r
            dr = (r - ring_r) / ring_w
            pulse = math.exp(-0.5 * dr * dr)
            if pulse > 1e-3 and r > 1e-4:
                push = pulse * 0.17 * amp
                uv[idx, 0] += (dx / r) * push
                uv[idx, 1] += (dy / r) * push

        # Secondary: mouth pops open as shockwave launches from center!
        if sec > 1e-4:
            launch = math.exp(-0.5 * ((phase - 0.12) / 0.16) ** 2) if outward else math.exp(-0.5 * ((phase - 0.88) / 0.16) ** 2)
            m_pop = launch * 0.30 * amp * sec
            uv[_LOWER_LIPS, 1] += m_pop
            uv[76, 1] += m_pop * 0.75
            uv[77, 1] += m_pop * 0.80

    # ---- 7. 4-Band Graphic Audio Equalizer Face ----
    elif motion == "audio_eq_face":
        eff_sgn = 1.0 if direction in ("left_to_right", "center_out") else -1.0
        bands = [
            (G.GROUPS["r_ear"], 0.00, 0.14),
            (_R_BROW, 0.18, 0.20),
            (_ALL_LIPS, 0.38, 0.16),
            (_L_BROW, 0.58, 0.20),
            (G.GROUPS["l_ear"], 0.78, 0.14),
        ]
        for ids, ph_off, gain in bands:
            val = max(0.0, math.sin(two_pi * (phase - eff_sgn * ph_off * wc))) ** 1.3
            if ids is _ALL_LIPS:
                # Mouth pulses vertically open like a center subwoofer bar!
                uv[_LOWER_LIPS, 1] += val * 0.34 * amp
                uv[_UPPER_LIPS, 1] -= val * 0.06 * amp
                uv[76, 1] += val * 0.25 * amp
                uv[77, 1] += val * 0.28 * amp
            else:
                uv[ids, 1] -= val * gain * amp
        if sec > 1e-4:
            # Eyes pulse wide/squint on intermediate harmonic
            e_r = math.sin(two_pi * (phase - eff_sgn * 0.28 * wc))
            e_l = math.sin(two_pi * (phase - eff_sgn * 0.68 * wc))
            _close_eye(uv, sc, "r", -e_r * 0.55 * amp * sec)
            _close_eye(uv, sc, "l", -e_l * 0.55 * amp * sec)

    # ---- 8. Opera Vocal Vibrato / Synth Wobble Trill ----
    elif motion == "vocal_vibrato_trill":
        # Fast multi-harmonic flutter inside each cycle
        trill = math.sin(two_pi * phase * max(2.0, 3.0 * wc))
        trill2 = math.cos(two_pi * phase * max(2.0, 3.0 * wc))
        base_open = (0.45 + 0.32 * trill) * amp
        # Open mouth + alternating horizontal stretch/pucker (wa-wa-wa / synth wobble!)
        sx = max(0.58, 1.0 - 0.26 * trill2 * amp)
        uv[_ALL_LIPS, 0] = mc_x + (uv[_ALL_LIPS, 0] - mc_x) * sx
        for idx in _LOWER_LIPS:
            d = abs(float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6)
            uv[idx, 1] += base_open * 0.38 * math.cos(min(1.0, d) * math.pi * 0.45)
        for idx in _UPPER_LIPS:
            uv[idx, 1] -= base_open * 0.06
        uv[76, 1] += base_open * 0.28
        uv[77, 1] += base_open * 0.30
        if sec > 1e-4:
            # Subtle brow & eyelid vibrato shimmer
            uv[_ALL_BROWS, 1] -= (0.06 + 0.045 * trill) * amp * sec
            _close_eye(uv, sc, "l", max(0.0, -trill) * 0.28 * amp * sec)
            _close_eye(uv, sc, "r", max(0.0, -trill) * 0.28 * amp * sec)

    # ---- 9. Crossed Eyes Goofy (Independent Converging Pupils!) ----
    elif motion == "crossed_eyes_goofy":
        env = math.sin(math.pi * max(0.0, min(1.0, phase))) ** 0.65
        c_amt = env * amp
        # Open eyelids FIRST so iris has clear room inside socket and reads unmistakable in Wan!
        _close_eye(uv, sc, "l", -0.55 * c_amt)
        _close_eye(uv, sc, "r", -0.55 * c_amt)

        # Dynamically converge each iris center right up to its inner corner (+safe radius margin)
        for iris_ids, inner_i, outer_i, sgn_in in (
            (G.GROUPS["l_iris"], 96, 97, -1.0),   # left eye (image-right) pulls inward (-x) toward 96
            (G.GROUPS["r_iris"], 120, 121, +1.0),  # right eye (image-left) pulls inward (+x) toward 120
        ):
            ic = uv[iris_ids[0]].copy()
            ew = max(0.08, abs(float(uv[outer_i, 0] - uv[inner_i, 0])))
            ir_r = float(np.mean(np.linalg.norm(uv[iris_ids[1:]] - ic[None, :], axis=1)))
            # Target x sits right next to inner tear duct without escaping eye socket!
            target_x = float(uv[inner_i, 0]) - sgn_in * max(ir_r * 0.92, ew * 0.16)
            t_pull = min(1.0, 0.95 * c_amt)
            dx = (target_x - float(ic[0])) * t_pull
            dy = (float(uv[inner_i, 1]) - float(ic[1])) * 0.35 * t_pull
            uv[iris_ids, 0] += dx
            uv[iris_ids, 1] += dy

        if sec > 1e-4:
            g_amt = c_amt * sec
            # Goofy lifted arches + cute nose scrunch + lopsided puckered goofy mouth
            uv[_ALL_BROWS, 1] -= 0.12 * g_amt
            uv[G.GROUPS["nose_base"], 1] -= 0.055 * g_amt
            uv[_ALL_LIPS, 0] = mc_x + (uv[_ALL_LIPS, 0] - mc_x) * max(0.60, 1.0 - 0.24 * g_amt) + 0.06 * g_amt
            for idx in _LOWER_LIPS:
                d = abs(float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6)
                uv[idx, 1] += 0.18 * g_amt * math.cos(min(1.0, d) * math.pi * 0.45)
            uv[76, 1] += 0.13 * g_amt
            uv[77, 1] += 0.15 * g_amt

    # ---- 10. Wall-Eyed Chameleon Derp (Opposite Independent Eye Orbits!) ----
    elif motion == "wall_eyed_derp":
        ang = two_pi * phase * (1.0 if direction in ("left_to_right", "center_out") else -1.0)
        _close_eye(uv, sc, "l", -0.50 * amp)
        _close_eye(uv, sc, "r", -0.50 * amp)

        # Left eye drifts OUTWARD (+x) & orbits CW; Right eye drifts OUTWARD (-x) & orbits CCW — strictly clamped inside lids!
        for iris_ids, inner_i, outer_i, up_ids, lo_ids, sgn_out, y_sgn in (
            (G.GROUPS["l_iris"], 96, 97, G.GROUPS["l_eye_upper_lid"], G.GROUPS["l_eye_lower_lid"], +1.0, +1.0),
            (G.GROUPS["r_iris"], 120, 121, G.GROUPS["r_eye_upper_lid"], G.GROUPS["r_eye_lower_lid"], -1.0, -1.0),
        ):
            ic = uv[iris_ids[0]].copy()
            ir_r = float(np.mean(np.linalg.norm(uv[iris_ids[1:]] - ic[None, :], axis=1)))
            ew = max(0.08, abs(float(uv[outer_i, 0] - uv[inner_i, 0])))
            up_y = float(np.mean(uv[up_ids, 1]))
            lo_y = float(np.mean(uv[lo_ids, 1]))
            eh_half = max(0.015, 0.5 * (lo_y - up_y) - ir_r * 0.35)
            # Bias strongly toward outer temple corner + circular orbit inside safe socket bounds
            max_out_x = float(uv[outer_i, 0]) - sgn_out * max(ir_r * 0.90, ew * 0.16)
            out_span = (max_out_x - float(ic[0]))
            dx = out_span * (0.58 + 0.38 * math.cos(ang)) * min(1.0, amp)
            dy = y_sgn * math.sin(ang) * eh_half * min(1.0, amp)
            uv[iris_ids, 0] += dx
            uv[iris_ids, 1] += dy

        if sec > 1e-4:
            # Asymmetric seesaw brows + weird mouth shift
            uv[_L_BROW, 1] -= math.sin(ang) * 0.15 * amp * sec
            uv[_R_BROW, 1] += math.sin(ang) * 0.15 * amp * sec
            uv[_ALL_LIPS, 0] += math.cos(ang) * 0.09 * amp * sec

    # ---- 11. Rubber Vortex / Elastic Face Swirl ----
    elif motion == "rubber_vortex":
        cx, cy = float(uv[178, 0]), float(uv[178, 1]) + 0.08
        sgn_d = 1.0 if direction in ("left_to_right", "center_out") else -1.0
        twist_max = math.radians(32.0 * amp) * math.sin(two_pi * phase) * sgn_d
        sigma = 0.72 / max(0.5, wc * 0.7)
        for idx in _ALL_FACE_NO_PUPIL:
            if idx in G.GROUPS["l_ear"] or idx in G.GROUPS["r_ear"]:
                continue  # keep ears anchored to skull silhouette!
            dx = float(uv[idx, 0]) - cx
            dy = float(uv[idx, 1]) - cy
            r2 = dx * dx + dy * dy
            theta = twist_max * math.exp(-r2 / (2.0 * sigma * sigma))
            ct, st_a = math.cos(theta), math.sin(theta)
            uv[idx, 0] = cx + dx * ct - dy * st_a
            uv[idx, 1] = cy + dx * st_a + dy * ct

    # ---- 12. Cartoon Vacuum Squash -> Explosive Pop ----
    elif motion == "inhale_squash_pop":
        # First half (0..0.5): sour-lemon inward squash (-1); second half (0.5..1): explosive wide pop (+1)!
        # Using smooth asymmetric wave: negative squash then snappy positive burst
        s_val = -math.sin(two_pi * phase) * amp
        cx, cy = float(uv[178, 0]), float(uv[178, 1]) + 0.05
        if s_val < 0.0:
            sq = min(1.4, -s_val)
            # Pull all core face features inward toward the nose center
            for idx in range(70, 220):
                uv[idx, 0] = cx + (uv[idx, 0] - cx) * max(0.55, 1.0 - 0.28 * sq)
                uv[idx, 1] = cy + (uv[idx, 1] - cy) * max(0.58, 1.0 - 0.25 * sq)
            for idx in G.GROUPS["l_iris"] + G.GROUPS["r_iris"]:
                uv[idx, 0] = cx + (uv[idx, 0] - cx) * max(0.55, 1.0 - 0.28 * sq)
                uv[idx, 1] = cy + (uv[idx, 1] - cy) * max(0.58, 1.0 - 0.25 * sq)
            _close_eye(uv, sc, "l", min(1.0, sq * 1.05), cheek_lift=0.65 * sq)
            _close_eye(uv, sc, "r", min(1.0, sq * 1.05), cheek_lift=0.65 * sq)
        elif s_val > 0.0:
            pop = min(1.5, s_val)
            uv[_ALL_BROWS, 1] -= 0.24 * pop
            _close_eye(uv, sc, "l", -0.85 * pop)
            _close_eye(uv, sc, "r", -0.85 * pop)
            uv[_LOWER_LIPS, 1] += 0.40 * pop
            uv[_UPPER_LIPS, 1] -= 0.07 * pop
            uv[76, 1] += 0.30 * pop
            uv[77, 1] += 0.34 * pop
            if sec > 1e-4:
                uv[G.GROUPS["l_ear"], 0] += 0.06 * pop * sec
                uv[G.GROUPS["r_ear"], 0] -= 0.06 * pop * sec
                uv[G.GROUPS["l_ear"] + G.GROUPS["r_ear"], 1] -= 0.06 * pop * sec

    out_k = G.from_canonical(uv, o, x_ax, y_ax, s)
    out_k[:70] = base_kps[:70]
    out_k, sc = G.apply_pupil_mode(out_k, sc, mode=pupil_mode)
    G.sync_coarse_head(out_k, sc)
    return out_k, sc


def run_face_motion_fx(
    base_pose: Any,
    motion: str = "eyebrow_wave_wink",
    total_frames: int = 0,
    direction: str = "left_to_right",
    playback: str = "loop",
    cycle_frames: float = 24.0,
    bpm: float = 0.0,
    beats_per_cycle: float = 2.0,
    fps: float = 16.0,
    phase_offset: float = 0.0,
    wave_cycles: float = 1.0,
    amplitude: Any = 1.0,
    secondary: Any = 1.0,
    envelope_f0_lock: bool = True,
    mix: Any = 1.0,
    start_frame: int = 0,
    phase_driver: Any = None,
    pupil_mode: str = "derive_from_iris",
) -> tuple[list[dict[str, Any]], list[float], str, dict[str, Any]]:
    """Run a multi-feature facial choreography template across a POSE_KEYPOINT sequence."""
    C.check_choice(motion, FX_MOTIONS, "motion")
    C.check_choice(direction, FX_DIRECTIONS, "direction")
    C.check_choice(playback, FX_PLAYBACKS, "playback")
    C.check_choice(pupil_mode, G.PUPIL_MODES, "pupil_mode")

    kps_in, sc_in, cw, ch, fmt = G.parse_pose_keypoints(base_pose)
    if fmt != "raw_308":
        raise ValueError(f"Face Motion FX requires Sapiens2 raw_308 POSE_KEYPOINT input (got {fmt})")

    sf = max(0, int(start_frame))
    warnings: list[str] = []
    hint = PROMPT_HINTS.get(motion, "")

    if int(total_frames) > 0:
        F = int(total_frames)
    else:
        lens = [kps_in.shape[0], C.length_of(amplitude), C.length_of(secondary), C.length_of(mix)]
        if phase_driver is not None:
            lens.append(C.length_of(phase_driver))
        F = max(1, int(max(lens)))

    c_mix = C.resolve(mix, sf, F, lo=0.0, hi=1.0, what="mix", warnings=warnings)
    if c_mix.is_zero():
        zeros = [0.0] * F
        if F == kps_in.shape[0] and isinstance(base_pose, list):
            return base_pose, zeros, hint, {
                "frames": F, "canvas": f"{cw}x{ch}", "motion": motion, "mix": "0 (bypass)", "warnings": warnings
            }
        idx_map = np.minimum(np.arange(F), kps_in.shape[0] - 1)
        return G.build_raw308_sequence(kps_in[idx_map], sc_in[idx_map], cw, ch), zeros, hint, {
            "frames": F, "canvas": f"{cw}x{ch}", "motion": motion, "mix": "0 (bypass)", "warnings": warnings
        }

    c_amp = C.resolve(amplitude, sf, F, lo=0.0, hi=2.5, what="amplitude", warnings=warnings)
    c_sec = C.resolve(secondary, sf, F, lo=0.0, hi=2.0, what="secondary", warnings=warnings)
    c_drv = C.resolve(phase_driver, sf, F, lo=-100.0, hi=100.0, what="phase_driver", warnings=warnings) if phase_driver is not None else None

    # Resolve cycle length in frames (tempo-locked when bpm > 0)
    if float(bpm) > 1e-4:
        eff_cyc = max(2.0, float(beats_per_cycle) * 60.0 * max(1.0, float(fps)) / float(bpm))
        cyc_desc = f"{eff_cyc:.2f}f ({float(bpm):g}bpm)"
    else:
        eff_cyc = max(2.0, float(cycle_frames))
        cyc_desc = f"{eff_cyc:g}f"

    out_k = np.zeros((F, G.NUM_KEYPOINTS, 2), dtype=np.float32)
    out_s = np.zeros((F, G.NUM_KEYPOINTS), dtype=np.float32)
    phase_out: list[float] = []

    for t in range(F):
        g_idx = sf + t
        src_t = min(kps_in.shape[0] - 1, t)
        bk, bs = kps_in[src_t], sc_in[src_t]

        # Compute cycle phase in [0, 1] + ping-pong direction flip sign
        ping_sign = 1.0
        if playback == "driver_phase" and c_drv is not None:
            raw_p = float(c_drv[t]) + float(phase_offset)
            # For one-shot/trigger curves (0..1), map 0->0 and 1->0.5 peak for bell-shaped motions
            # (strong_wink, crossed_eyes_goofy) so wiring beat_pulse (0..1) directly hits PEAK at 1.0!
            if motion in ("strong_wink", "crossed_eyes_goofy"):
                ph = float(np.clip(raw_p, 0.0, 1.0)) * 0.5
            else:
                ph = raw_p % 1.0
        elif playback == "once":
            raw_cyc = (g_idx / eff_cyc) + float(phase_offset)
            if c_drv is not None:
                raw_cyc += float(c_drv[t])
            ph = float(np.clip(raw_cyc, 0.0, 1.0))
        elif playback == "ping_pong":
            raw_cyc = (g_idx / eff_cyc) + float(phase_offset)
            if c_drv is not None:
                raw_cyc += float(c_drv[t])
            cyc_i = int(math.floor(raw_cyc))
            frac = raw_cyc - cyc_i
            if cyc_i % 2 == 1:
                ping_sign = -1.0
                # Strong wink is neutral at ph=0 and ph=1, so flipping side on odd cycles alternates L/R cleanly;
                # traveling waves & orbits reverse smoothly with zero seam pop via 1.0 - frac!
                ph = frac if motion == "strong_wink" else (1.0 - frac)
            else:
                ph = frac
        else:  # loop
            raw_cyc = (g_idx / eff_cyc) + float(phase_offset)
            if c_drv is not None:
                raw_cyc += float(c_drv[t])
            ph = raw_cyc % 1.0

        phase_out.append(float(ph))

        a_val = float(c_amp[t])
        # Frame-0 smooth ramp-in so Wan 2.2 I2V / VACE starts locked cleanly to the input portrait
        if envelope_f0_lock and playback != "driver_phase" and g_idx < 3:
            a_val *= float(g_idx) / 3.0

        m = float(c_mix[t])
        if m <= 1e-6 or a_val <= 1e-6:
            out_k[t] = bk
            out_s[t] = bs
            continue

        dk, ds = _apply_fx_frame(
            bk, bs,
            motion=motion,
            phase=ph,
            direction=direction,
            wave_cycles=wave_cycles,
            amp=a_val,
            sec=float(c_sec[t]),
            ping_dir_sign=ping_sign,
            pupil_mode=pupil_mode,
        )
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
        "motion": motion,
        "dir": direction,
        "play": playback,
        "cycle": cyc_desc if playback in ("loop", "ping_pong") else playback,
        "amp": c_amp.describe(),
        "mix": c_mix.describe(),
        "warnings": warnings,
    }
    return seq, phase_out, hint, stats
