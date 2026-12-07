"""SYSTMS-POSE core.curves -- Per-frame FLOAT curve resolution and ComfyUI native CURVE
spline evaluation (pure PyTorch/NumPy)."""
from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np
import torch


def check_choice(value: str, options: tuple[str, ...] | list[str], name: str) -> str:
    if value not in options:
        raise ValueError(f"{name} '{value}' unknown; valid: {', '.join(options)}")
    return value


def _is_number(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and not torch.is_tensor(v)


def _warn(warnings: list[str] | None, msg: str) -> None:
    if warnings is not None and msg not in warnings:
        warnings.append(msg)


def to_array(value: Any, what: str = "curve", warnings: list[str] | None = None) -> np.ndarray:
    """Convert a scalar, list[float], tuple, ndarray, torch.Tensor, or curve dict into 1D float64 ndarray."""
    while isinstance(value, tuple) and len(value) == 1:
        value = value[0]
    if isinstance(value, dict):
        if "values" in value:
            value = value["values"]
        elif "curve" in value:
            value = value["curve"]
        elif "points" in value:
            # ComfyUI CURVE dict sampled to 256 points
            return eval_spline_curve(value, np.linspace(0.0, 1.0, 256))
    if _is_number(value):
        return np.array([float(value)], dtype=np.float64)
    if torch.is_tensor(value):
        t = value.detach().cpu().to(torch.float64)
        if t.ndim == 0:
            arr = t.reshape(1).numpy()
        elif sum(1 for s in t.shape if s != 1) <= 1:
            arr = t.reshape(-1).numpy()
        else:
            _warn(warnings, f"{what}: tensor {list(t.shape)} reduced to per-frame mean")
            arr = t.reshape(t.shape[0], -1).mean(dim=1).numpy()
    elif isinstance(value, np.ndarray):
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    elif isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{what} is empty")
        flat = []
        for item in value:
            while isinstance(item, (list, tuple)) and len(item) == 1:
                item = item[0]
            if torch.is_tensor(item) and item.numel() == 1:
                item = item.item()
            flat.append(float(item))
        arr = np.asarray(flat, dtype=np.float64)
    elif hasattr(value, "to_lut") and callable(value.to_lut):
        arr = np.asarray(value.to_lut(256), dtype=np.float64)
    else:
        raise ValueError(f"{what}: unsupported curve type {type(value).__name__}")

    if arr.size == 0:
        raise ValueError(f"{what} is empty")
    bad = ~np.isfinite(arr)
    if np.any(bad):
        _warn(warnings, f"{what} had non-finite values replaced with 0")
        arr = np.where(bad, 0.0, arr)
    return arr


def length_of(value: Any) -> int:
    """Number of frames carried by a widget value (1 for scalar/None, D for a curve)."""
    if value is None:
        return 0
    while isinstance(value, tuple) and len(value) == 1:
        value = value[0]
    if _is_number(value):
        return 1
    try:
        return int(to_array(value).size)
    except Exception:
        return 1


class CurveValues:
    """One animatable widget resolved over batch frames sf .. sf+F-1 (float64 CPU ndarray)."""

    __slots__ = ("values", "driven", "clamped", "_c")

    def __init__(self, values: np.ndarray, driven: bool, clamped: int = 0, constant: float | None = None):
        self.values = values
        self.driven = bool(driven)
        self.clamped = int(clamped)
        self._c = constant

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __getitem__(self, t: int) -> float:
        if self._c is not None:
            return self._c
        return float(self.values[t])

    def is_zero(self, eps: float = 1e-6) -> bool:
        if self._c is not None:
            return abs(self._c) <= eps
        return float(np.max(np.abs(self.values))) <= eps

    def describe(self) -> str:
        if not self.driven:
            return f"{self._c:.4g}"
        lo, hi = float(self.values.min()), float(self.values.max())
        return f"{lo:.4g}" if abs(hi - lo) < 1e-9 else f"curve {lo:.4g}..{hi:.4g}"


def resolve(
    value: Any,
    sf: int,
    F: int,
    *,
    lo: float | None = None,
    hi: float | None = None,
    kind: str = "float",
    what: str = "param",
    warnings: list[str] | None = None,
) -> CurveValues:
    """Resolve a scalar or per-frame FLOAT curve over frames sf .. sf+F-1.
    Single-element curves act as constants; multi-frame curves index g = sf + t clamped to [0, D-1]."""
    sf, F = int(sf), max(1, int(F))
    while isinstance(value, tuple) and len(value) == 1:
        value = value[0]
    if value is None:
        raise ValueError(f"{what} is missing")

    def _clamp_scalar(c: float) -> tuple[float, bool]:
        if not math.isfinite(c):
            _warn(warnings, f"{what} is not finite; using 0")
            c = 0.0
        r = float(math.floor(c + 0.5)) if kind == "int" else c
        k = r
        if lo is not None and k < lo:
            k = float(lo)
        if hi is not None and k > hi:
            k = float(hi)
        return k, (k != r)

    if _is_number(value):
        k, clipped = _clamp_scalar(float(value))
        if clipped:
            _warn(warnings, f"{what} clamped on {F} frames")
        return CurveValues(np.full((F,), k, dtype=np.float64), False, F if clipped else 0, k)

    arr = to_array(value, what, warnings=warnings)
    D = int(arr.size)
    if D == 1:
        k, clipped = _clamp_scalar(float(arr[0]))
        return CurveValues(np.full((F,), k, dtype=np.float64), True, F if clipped else 0, k)

    idx = np.clip(sf + np.arange(F, dtype=np.int64), 0, D - 1)
    if D < sf + F:
        _warn(warnings, f"{what} holds last value after frame {D - 1}")
    vals = arr[idx].copy()
    if kind == "int":
        vals = np.floor(vals + 0.5)
    raw = vals.copy()
    if lo is not None:
        vals = np.maximum(vals, float(lo))
    if hi is not None:
        vals = np.minimum(vals, float(hi))
    clamped = int(np.sum(vals != raw))
    if clamped:
        _warn(warnings, f"{what} clamped on {clamped} frames")
    return CurveValues(vals, True, clamped, None)


def smooth_1d(arr: np.ndarray, strength: float) -> np.ndarray:
    """Zero-phase exponential/Gaussian-like smoothing along axis 0 (strength in 0..0.95)."""
    s = float(np.clip(strength, 0.0, 0.95))
    if s <= 1e-4 or arr.shape[0] < 3:
        return arr
    # Convert strength 0..0.95 into Gaussian kernel sigma 0..8 frames
    sigma = s * 7.5
    radius = max(1, int(math.ceil(sigma * 2.5)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (xs / max(0.25, sigma)) ** 2)
    kern /= kern.sum()
    orig_shape = arr.shape
    flat = arr.reshape(arr.shape[0], -1).astype(np.float64)
    pad = np.pad(flat, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        out[:, c] = np.convolve(pad[:, c], kern, mode="valid")
    return out.reshape(orig_shape).astype(arr.dtype)


def eval_spline_curve(curve_obj: Any, xs: np.ndarray) -> np.ndarray:
    """Evaluate a ComfyUI io.Curve object (CurveInput, dict{'points', 'interpolation'}, or list of (x,y))
    at normalized x positions in [0, 1]. Pure-NumPy monotone cubic Hermite fallback matches ComfyUI exactly."""
    xs_arr = np.asarray(xs, dtype=np.float64)
    if hasattr(curve_obj, "interp_array") and callable(curve_obj.interp_array):
        return np.asarray(curve_obj.interp_array(xs_arr), dtype=np.float64)

    if isinstance(curve_obj, dict):
        raw_pts = curve_obj.get("points") or [(0.0, 0.0), (1.0, 1.0)]
        interp = str(curve_obj.get("interpolation", "monotone_cubic"))
    elif isinstance(curve_obj, (list, tuple)) and len(curve_obj) >= 2:
        raw_pts = curve_obj
        interp = "monotone_cubic"
    else:
        return xs_arr.copy()

    pts = sorted(((float(p[0]), float(p[1])) for p in raw_pts), key=lambda p: p[0])
    cx = np.array([p[0] for p in pts], dtype=np.float64)
    cy = np.array([p[1] for p in pts], dtype=np.float64)
    n = len(cx)
    if n < 2:
        return np.full_like(xs_arr, cy[0] if n == 1 else 0.0)
    if interp == "linear":
        return np.interp(xs_arr, cx, cy)

    # Fritsch-Carlson monotone cubic Hermite (matches ComfyUI MonotoneCubicCurve verbatim)
    dx = np.diff(cx)
    dy = np.diff(cy)
    dx_safe = np.where(dx == 0, 1.0, dx)
    deltas = np.where(dx == 0, 0.0, dy / dx_safe)
    slopes = np.empty(n, dtype=np.float64)
    slopes[0] = deltas[0]
    slopes[-1] = deltas[-1]
    for i in range(1, n - 1):
        slopes[i] = 0.0 if deltas[i - 1] * deltas[i] <= 0 else 0.5 * (deltas[i - 1] + deltas[i])
    for i in range(n - 1):
        if deltas[i] == 0:
            slopes[i] = 0.0
            slopes[i + 1] = 0.0
        else:
            a = slopes[i] / deltas[i]
            b = slopes[i + 1] / deltas[i]
            s = a * a + b * b
            if s > 9.0:
                t_s = 3.0 / math.sqrt(s)
                slopes[i] = t_s * a * deltas[i]
                slopes[i + 1] = t_s * b * deltas[i]

    hi = np.searchsorted(cx, xs_arr, side="right").clip(1, n - 1)
    lo = hi - 1
    seg_dx = cx[hi] - cx[lo]
    seg_safe = np.where(seg_dx == 0, 1.0, seg_dx)
    t = np.where(seg_dx == 0, 0.0, (xs_arr - cx[lo]) / seg_safe)
    t2 = t * t
    t3 = t2 * t
    res = (
        (2 * t3 - 3 * t2 + 1) * cy[lo]
        + (t3 - 2 * t2 + t) * seg_dx * slopes[lo]
        + (-2 * t3 + 3 * t2) * cy[hi]
        + (t3 - t2) * seg_dx * slopes[hi]
    )
    res = np.where(xs_arr <= cx[0], cy[0], res)
    res = np.where(xs_arr >= cx[-1], cy[-1], res)
    return res
