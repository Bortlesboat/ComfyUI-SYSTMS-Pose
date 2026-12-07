"""SYSTMS-POSE engine_music -- Pure-PyTorch STFT 6-band musical envelope & beat driver.
Extracts 6 synchronized SYSTMS global-frame FLOAT curves (kick_sub, bass, vocals_mid,
snare_crack, hihat_air, beat_pulse) from a single ComfyUI AUDIO clip.

Timing design (built for animation & Wan 2.2 Fun VACE / Fun Control):
  - Strictly locked to real wall-clock audio time (never time-stretches a long song into `frames`).
  - Supports `envelope_mode="peak_on_beat"` (non-causal anticipation ramp *before* each beat so the
    facial pose hits 100% peak ON the beat and decays smoothly after) alongside `"causal_trigger"`.
  - Supports sub-frame `lead_frames` (+1.0..+2.0 frames makes visuals lead audio to counter both
    human visual-vs-audio perceptual latency and Wan's 4x temporal VAE smoothing).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .core import curves as C
from .core import plot as Pl

ENVELOPE_MODES = ("peak_on_beat", "causal_trigger")

BAND_RANGES_HZ: tuple[tuple[str, float, float, tuple[int, int, int]], ...] = (
    ("kick_sub",    20.0,   100.0,   (213,  85,  85)),  # SYSTMS coral red
    ("bass",       100.0,   280.0,   (240, 168,  64)),  # warm amber
    ("vocals_mid", 280.0,  2200.0,   (146, 200,  46)),  # SYSTMS acid lime
    ("snare_crack", 2200.0, 5500.0,  ( 64, 198, 224)),  # ice cyan
    ("hihat_air",  5500.0, 16000.0,  (192, 112, 232)),  # electric violet
)


def _envelope_causal(x: np.ndarray, atk_steps: float, rel_steps: float) -> np.ndarray:
    """Traditional causal attack/release follower (triggers *after* sound arrives)."""
    atk = max(0.0, float(atk_steps))
    rel = max(0.0, float(rel_steps))
    if atk <= 1e-4 and rel <= 1e-4:
        return x.copy()
    a_up = 1.0 if atk <= 0.5 else 1.0 - math.exp(-1.0 / atk)
    a_dn = 1.0 if rel <= 0.5 else 1.0 - math.exp(-1.5 / rel)
    out = np.empty_like(x, dtype=np.float64)
    cur = float(x[0]) if len(x) > 0 else 0.0
    for i in range(len(x)):
        v = float(x[i])
        cur = cur + (a_up if v > cur else a_dn) * (v - cur)
        out[i] = cur
    return out


def _envelope_peak_on_beat(x: np.ndarray, atk_steps: float, rel_steps: float) -> np.ndarray:
    """Non-causal animator envelope: ramps UP *before* each hit (finite-horizon ease-in
    anticipation over `atk_steps`), lands at 100% PEAK dead-on the beat, and decays cleanly
    afterward over `rel_steps`."""
    n = len(x)
    if n == 0:
        return x.copy()

    # 1. Post-beat follow-through decay (zero attack lag -> peak lands at exact hit step)
    rel = max(0.0, float(rel_steps))
    if rel > 0.5:
        decay_mul = math.exp(-1.6 / rel)
        post = np.empty(n, dtype=np.float64)
        cur = 0.0
        for i in range(n):
            v = float(x[i])
            cur = v if v >= cur * decay_mul else cur * decay_mul
            post[i] = cur
    else:
        post = x.copy()

    # 2. Pre-beat anticipation ramp (finite horizon H with crisp ease-in acceleration into peak)
    H = int(round(max(0.0, float(atk_steps))))
    if H >= 1:
        pre = x.copy()
        # Morphological max-plus dilation looking forward k in 1..H steps
        for k in range(1, H + 1):
            w = (1.0 - float(k) / float(H + 1)) ** 1.65
            if w <= 1e-4 or k >= n:
                continue
            shifted = x[k:] * w
            pre[:-k] = np.maximum(pre[:-k], shifted)
    else:
        pre = x

    return np.maximum(pre, post)


def _shape_highres(
    raw: np.ndarray,
    active_mask: np.ndarray,
    threshold: float,
    punch: float,
    atk_steps: float,
    rel_steps: float,
    envelope_mode: str,
) -> np.ndarray:
    if raw.size == 0:
        return np.zeros((1,), dtype=np.float64)
    ref = raw[active_mask] if np.any(active_mask) else raw
    hi = float(np.percentile(ref, 99.0))
    lo = float(np.percentile(ref, 5.0))
    if hi - lo < 1e-9:
        norm = np.zeros_like(raw, dtype=np.float64)
    else:
        norm = np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
    thr = max(0.0, min(0.95, float(threshold)))
    if thr > 1e-4:
        norm = np.clip((norm - thr) / max(1e-5, 1.0 - thr), 0.0, 1.0)
    gam = max(0.1, float(punch))
    if abs(gam - 1.0) > 1e-4:
        norm = np.power(norm, gam)
    if envelope_mode == "peak_on_beat":
        env = _envelope_peak_on_beat(norm, atk_steps, rel_steps)
    else:
        env = _envelope_causal(norm, atk_steps, rel_steps)
    return np.clip(env, 0.0, 1.0)


def _sample_at_frame_times(
    sig: np.ndarray,
    t_steps: np.ndarray,
    t_query: np.ndarray,
    frame_dt: float,
    zero_envelope: bool = False,
) -> np.ndarray:
    """Sample high-res STFT envelope at exact real-time video frame timestamps (0.0 outside audio)."""
    F = len(t_query)
    if F == 0 or sig.size == 0:
        return np.zeros((F,), dtype=np.float64)
    t_min, t_max = float(t_steps[0]), float(t_steps[-1])
    if zero_envelope:
        # Without attack/release smoothing, peak-pool each frame bin so brief hits aren't missed
        out = np.zeros((F,), dtype=np.float64)
        half = 0.5 * frame_dt
        for fi in range(F):
            tq = float(t_query[fi])
            if tq + half < t_min or tq - half > t_max:
                continue
            i0 = int(np.searchsorted(t_steps, tq - half, side="left"))
            i1 = int(np.searchsorted(t_steps, tq + half, side="right"))
            i0 = max(0, min(sig.size - 1, i0))
            i1 = max(i0 + 1, min(sig.size, i1))
            out[fi] = float(np.max(sig[i0:i1]))
        return out

    # Smooth sub-frame sampling: blend exact linear sample with tight +/-0.25f local peak
    # so sub-frame lead_frames glides smoothly without attenuating sharp peaks.
    lin = np.interp(t_query, t_steps, sig, left=0.0, right=0.0)
    q_half = 0.25 * frame_dt
    out = lin.copy()
    for fi in range(F):
        tq = float(t_query[fi])
        if tq < t_min - q_half or tq > t_max + q_half:
            out[fi] = 0.0
            continue
        i0 = int(np.searchsorted(t_steps, tq - q_half, side="left"))
        i1 = int(np.searchsorted(t_steps, tq + q_half, side="right"))
        if i1 > i0:
            pk = float(np.max(sig[max(0, i0):min(sig.size, i1)]))
            out[fi] = max(float(lin[fi]), pk)
    return out


def _estimate_bpm(onset_hi: np.ndarray, step_fps: float) -> float:
    """Autocorrelation tempo estimate in 65..185 BPM on high-res onset signal."""
    if onset_hi.size < int(step_fps * 1.5):
        return 0.0
    f = onset_hi - float(onset_hi.mean())
    if float(np.std(f)) < 1e-6:
        return 0.0
    ac = np.correlate(f, f, mode="full")[len(f) - 1:]
    min_lag = max(2, int(round(step_fps * 60.0 / 185.0)))
    max_lag = min(len(ac) - 1, int(round(step_fps * 60.0 / 65.0)))
    if max_lag <= min_lag:
        return 0.0
    best_lag = min_lag + int(np.argmax(ac[min_lag:max_lag + 1]))
    if ac[best_lag] <= 0.1 * ac[0]:
        return 0.0
    return float(60.0 * step_fps / best_lag)


def extract_music_bands(
    audio: dict[str, Any],
    fps: float = 16.0,
    frames: int = 0,
    punch: float = 1.5,
    threshold: float = 0.15,
    attack_frames: float = 1.5,
    release_frames: float = 3.5,
    lead_frames: float = 1.0,
    envelope_mode: str = "peak_on_beat",
    audio_offset_sec: float = 0.0,
    start_frame: int = 0,
) -> tuple[dict[str, list[float]], torch.Tensor, dict[str, Any]]:
    """Extract 6 real-time-locked SYSTMS global-frame FLOAT curves from ComfyUI AUDIO."""
    C.check_choice(envelope_mode, ENVELOPE_MODES, "envelope_mode")
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("audio must be a ComfyUI AUDIO dict with 'waveform' and 'sample_rate'")

    wf = audio["waveform"]
    sr = max(8000, int(audio["sample_rate"]))
    if not torch.is_tensor(wf):
        wf = torch.as_tensor(wf, dtype=torch.float32)
    wf = wf.detach().cpu().float()
    if wf.ndim == 3:
        mono = wf[0].mean(dim=0)
    elif wf.ndim == 2:
        mono = wf.mean(dim=0)
    else:
        mono = wf.reshape(-1)

    n_samples = int(mono.numel())
    fps_f = max(1.0, float(fps))
    frame_dt = 1.0 / fps_f
    total_dur_s = n_samples / float(sr)
    off_s = max(0.0, float(audio_offset_sec))
    rem_dur_s = max(0.0, total_dur_s - off_s)
    auto_F = max(1, int(round(rem_dur_s * fps_f)))
    F = int(frames) if int(frames) > 0 else auto_F
    sf = max(0, int(start_frame))
    lead_f = float(lead_frames)

    # Exact target video frame timestamps in audio seconds:
    # +lead_frames reads ahead in the audio so visuals land `lead_frames` EARLIER than the sound!
    t_query = off_s + (np.arange(F, dtype=np.float64) + lead_f) * frame_dt
    clip_start_s = off_s
    clip_end_s = off_s + max(frame_dt, F * frame_dt)

    # Slice mono audio to active clip + generous lookahead/lookbehind margin (fast on full songs!)
    margin_s = max(1.0, (abs(lead_f) + float(attack_frames) + float(release_frames) + 8.0) * frame_dt)
    buf_start_s = max(0.0, clip_start_s - margin_s)
    buf_end_s = min(total_dur_s, clip_end_s + margin_s)
    s0 = min(n_samples, max(0, int(math.floor(buf_start_s * sr))))
    s1 = min(n_samples, max(s0, int(math.ceil(buf_end_s * sr))))
    mono_seg = mono[s0:s1]
    actual_buf_start_s = s0 / float(sr)

    # High-res 75%-overlap STFT (~11.6ms hop @ 44.1kHz = ~86 Hz)
    n_fft = 2048 if sr >= 22050 else 1024
    hop = max(64, min(512, n_fft // 4))
    if int(mono_seg.numel()) < n_fft:
        mono_seg = torch.nn.functional.pad(mono_seg, (0, n_fft - int(mono_seg.numel())))
    win = torch.hann_window(n_fft, dtype=torch.float32)
    spec = torch.stft(mono_seg, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
    mag = spec.abs().numpy().astype(np.float64)  # [n_freq, n_steps]
    freqs = np.linspace(0.0, sr * 0.5, mag.shape[0], dtype=np.float64)
    n_steps = mag.shape[1]

    step_fps = float(sr) / float(hop)
    steps_per_frame = step_fps / fps_f
    t_steps = actual_buf_start_s + (np.arange(n_steps, dtype=np.float64) * hop) / float(sr)
    active_mask = (t_steps >= clip_start_s - 0.5 * frame_dt) & (t_steps <= clip_end_s + 0.5 * frame_dt)

    atk_steps = float(attack_frames) * steps_per_frame
    rel_steps = float(release_frames) * steps_per_frame
    zero_env = (float(attack_frames) <= 1e-4 and float(release_frames) <= 1e-4)

    shaped_frames: dict[str, np.ndarray] = {}
    band_steps_log: list[np.ndarray] = []
    band_weights = (1.4, 1.0, 0.7, 1.3, 0.6)

    for (name, f_lo, f_hi, _), bw in zip(BAND_RANGES_HZ, band_weights):
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            band_e = np.zeros((n_steps,), dtype=np.float64)
        else:
            band_e = np.sqrt(np.mean(mag[mask] ** 2, axis=0))
        env_hi = _shape_highres(band_e, active_mask, threshold, punch, atk_steps, rel_steps, envelope_mode)
        shaped_frames[name] = _sample_at_frame_times(env_hi, t_steps, t_query, frame_dt, zero_envelope=zero_env)

        ref_e = band_e[active_mask] if np.any(active_mask) else band_e
        b_hi = float(np.percentile(ref_e, 99.0)) + 1e-9
        band_steps_log.append(bw * np.log1p((band_e / b_hi) * 12.0))

    # High-res band-balanced onset flux + local peak picking (eliminates ghost double-peaks!)
    flux_steps = np.zeros((n_steps,), dtype=np.float64)
    if n_steps > 1 and band_steps_log:
        stacked = np.stack(band_steps_log, axis=0)
        diff = np.maximum(0.0, stacked[:, 1:] - stacked[:, :-1])
        flux_steps[1:] = diff.sum(axis=0) / sum(band_weights)

    win_r = max(3, int(round(step_fps * 0.25)))
    pad_f = np.pad(flux_steps, (win_r, win_r), mode="edge")
    local_mean = np.convolve(pad_f, np.ones(2 * win_r + 1) / (2 * win_r + 1), mode="valid")
    ref_flux = flux_steps[active_mask] if np.any(active_mask) else flux_steps
    flux_floor = 0.12 * float(np.percentile(ref_flux, 99.0)) if ref_flux.size else 0.0
    onset_hi = np.maximum(0.0, flux_steps - np.maximum(local_mean * 1.25, flux_floor))

    # Non-maximum suppression (~125ms refractory window) so each drum hit produces ONE crisp beat peak
    nms_r = max(2, int(round(step_fps * 0.125)))
    spikes = np.zeros_like(onset_hi)
    for i in range(n_steps):
        v = onset_hi[i]
        if v <= 1e-6:
            continue
        lo_i = max(0, i - nms_r)
        hi_i = min(n_steps, i + nms_r + 1)
        if v >= float(np.max(onset_hi[lo_i:hi_i])):
            spikes[i] = v

    active_spikes = spikes[active_mask] if np.any(active_mask) else spikes
    pos_spikes = active_spikes[active_spikes > 1e-6]
    if pos_spikes.size > 0:
        scale_hi = float(np.percentile(pos_spikes, 85.0)) + 1e-9
        onset_norm = np.clip(spikes / scale_hi, 0.0, 1.0)
        thr_b = max(0.0, min(0.9, float(threshold) * 0.6))
        onset_norm = np.clip((onset_norm - thr_b) / max(1e-5, 1.0 - thr_b), 0.0, 1.0)
        onset_norm = np.power(onset_norm, max(0.7, float(punch) * 0.75))
        b_rel = max(1.5, min(float(release_frames), 3.0)) * steps_per_frame
        if envelope_mode == "peak_on_beat":
            beat_hi = _envelope_peak_on_beat(onset_norm, atk_steps, b_rel)
        else:
            beat_hi = _envelope_causal(onset_norm, min(atk_steps, 0.35 * steps_per_frame), b_rel)
        beat_pulse = np.clip(_sample_at_frame_times(beat_hi, t_steps, t_query, frame_dt, zero_envelope=False), 0.0, 1.0)
    else:
        beat_pulse = np.zeros((F,), dtype=np.float64)

    est_bpm = _estimate_bpm(onset_hi[active_mask] if np.any(active_mask) else onset_hi, step_fps)
    if F >= 3:
        is_peak = (beat_pulse[1:-1] >= beat_pulse[:-2]) & (beat_pulse[1:-1] > beat_pulse[2:]) & (beat_pulse[1:-1] > 0.35)
        hits = int(np.sum(is_peak))
    else:
        hits = 0

    pad = [0.0] * sf
    curves_out: dict[str, list[float]] = {
        name: pad + [float(v) for v in shaped_frames[name]]
        for name, _, _, _ in BAND_RANGES_HZ
    }
    curves_out["beat_pulse"] = pad + [float(v) for v in beat_pulse]

    plot_lanes = [(name, shaped_frames[name].tolist(), col) for name, _, _, col in BAND_RANGES_HZ]
    plot_lanes.append(("beat_pulse", beat_pulse.tolist(), (240, 240, 240)))
    hdr_txt = f"{envelope_mode} | lead {lead_f:+.2f}f | {F}f @ {fps_f:g}fps" + (f" | off {off_s:.2f}s" if off_s > 0 else "")
    preview = Pl.plot_music_bands(plot_lanes, fps=fps_f, header=hdr_txt)

    stats = {
        "duration_s": round(F * frame_dt, 2),
        "audio_s": round(total_dur_s, 2),
        "frames": F,
        "sr": sr,
        "fps": fps_f,
        "mode": envelope_mode,
        "lead": f"{lead_f:+.2f}f",
        "offset": f"{off_s:.2f}s" if off_s > 0 else None,
        "hits": hits,
        "est_bpm": round(est_bpm, 1) if est_bpm > 0 else None,
        "start_frame": sf or None,
    }
    return curves_out, preview, stats
