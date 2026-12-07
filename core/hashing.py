"""SYSTMS-POSE core.hashing -- deterministic integer hashing across CPU, GPU, and chunks."""
from __future__ import annotations

_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF


def _mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def hash32(seed: int, salt: int, frame: int, item_id: int = 0) -> int:
    h = _mix64(int(seed) & _MASK64)
    h = _mix64(h ^ (int(salt) & _MASK64))
    h = _mix64(h ^ (int(frame) & _MASK64))
    h = _mix64(h ^ (int(item_id) & _MASK64))
    return int(h & _MASK32)


def hash_float(seed: int, salt: int, frame: int, item_id: int = 0) -> float:
    return hash32(seed, salt, frame, item_id) / 4294967296.0
