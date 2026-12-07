"""SYSTMS-POSE core.widgets -- guarded ComfyUI plumbing & shared SYSTMS conventions.
All comfy.* imports are wrapped so engines and CPU unit tests run cleanly in plain Python."""
from __future__ import annotations

import functools
import math
import os
import random
import re
from typing import Any

import numpy as np
import torch

# Shared ComfyUI & SYSTMS-POSE socket type names
POSE_KEYPOINT = "POSE_KEYPOINT"
SAPIENS2_MODEL = "SAPIENS2_MODEL"
POSE_BANK = "SYSTMS_POSE_BANK"
ANIM_TIP = "Animatable: connect a FLOAT curve (e.g. from Music Band Drivers or Curve Shaper), or set a fixed value. "


def pose_aliases(*extra: str) -> list[str]:
    return ["systms", "systms-pose", "pose", "sapiens2", "face", "rig", "video"] + list(extra)


def check_interrupt() -> None:
    try:
        import sys
        mm = sys.modules.get("comfy.model_management")
        if mm is not None:
            mm.throw_exception_if_processing_interrupted()
    except Exception:
        pass


def intermediate_device() -> torch.device:
    try:
        import sys
        mm = sys.modules.get("comfy.model_management")
        if mm is not None:
            return mm.intermediate_device()
    except Exception:
        pass
    return torch.device("cpu")


def intermediate_dtype() -> torch.dtype:
    try:
        import sys
        mm = sys.modules.get("comfy.model_management")
        if mm is not None:
            return mm.intermediate_dtype()
    except Exception:
        pass
    return torch.float32


def node_entry(display_name: str):
    """Decorator for node execute(): runs under torch.no_grad() and prefixes ValueErrors."""
    prefix = f"{display_name}:"

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with torch.no_grad():
                try:
                    return fn(*args, **kwargs)
                except ValueError as exc:
                    msg = str(exc)
                    if msg.startswith(prefix):
                        raise
                    raise ValueError(f"{display_name}: {msg}") from exc
                except TypeError as exc:
                    if any(isinstance(v, (list, tuple)) for v in kwargs.values()) and "list" in str(exc):
                        raise ValueError(
                            f"{display_name}: a curve was linked onto a widget that is not animatable "
                            f"(only widgets whose tooltip starts 'Animatable' accept curves)"
                        ) from exc
                    raise
        return wrapper
    return deco


def requested_outputs(unique_id=None, prompt=None, dynprompt=None, n: int = 1) -> tuple[bool, ...]:
    """Which of this node's n outputs are linked in the queued graph (tuple of bools).
    Direct Python calls (no hidden context) request everything."""
    n = int(n)
    if unique_id is None:
        return (True,) * n
    requested: set[int] = set()
    source_id = str(unique_id)

    def inspect(value: Any) -> None:
        if isinstance(value, (list, tuple)):
            if len(value) == 2 and str(value[0]) == source_id and isinstance(value[1], int):
                requested.add(value[1])
            else:
                for item in value:
                    inspect(item)
        elif isinstance(value, dict):
            for item in value.values():
                inspect(item)

    nodes = None
    if dynprompt is not None:
        try:
            nodes = [dynprompt.get_node(nid) for nid in dynprompt.all_node_ids()]
        except (AttributeError, KeyError, TypeError):
            nodes = None
    if nodes is None:
        if not isinstance(prompt, dict) or not prompt:
            return (True,) * n
        nodes = prompt.values()
    for node in nodes:
        if isinstance(node, dict):
            inspect(node.get("inputs", {}))
    return tuple(i in requested for i in range(n))


def preview_ui(images: torch.Tensor | None, prefix: str = "systms_pose") -> dict[str, Any]:
    """Save small preview PNG(s) into ComfyUI temp dir and return UI dict (empty outside ComfyUI)."""
    if images is None:
        return {}
    try:
        from PIL import Image
        import folder_paths  # type: ignore

        x = images if images.dim() == 4 else images[None]
        out_dir = folder_paths.get_temp_directory()
        os.makedirs(out_dir, exist_ok=True)
        tag = "".join(random.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(8))
        items = []
        for i in range(x.shape[0]):
            arr = (x[i].detach().float().clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            name = f"{prefix}_{tag}_{i:03d}.png"
            Image.fromarray(arr).save(os.path.join(out_dir, name), compress_level=1)
            items.append({"filename": name, "subfolder": "", "type": "temp"})
        return {"images": items}
    except Exception:
        return {}


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return ",".join(_fmt(x) for x in v)
    return str(v)


_COLON_PAIR = re.compile(r"^([A-Za-z_][\w%]*): (.+)$", re.S)


def info_string(name: str, items=None, **kv) -> str:
    parts = [str(name)]
    pairs = list(items.items()) if isinstance(items, dict) else list(items or [])
    pairs += list(kv.items())
    for k, v in pairs:
        if v is None:
            continue
        if k is None:
            s = _fmt(v).strip()
            m = _COLON_PAIR.match(s)
            parts.append(f"{m.group(1)}={m.group(2)}" if (m and "=" not in m.group(1)) else s)
        else:
            parts.append(f"{k}={_fmt(v)}")
    return " | ".join(parts)
