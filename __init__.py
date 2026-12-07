"""ComfyUI-SYSTMS-Pose -- Modular pose rig & facial expression control pack for ComfyUI.

Auto-discovers all `nodes_*.py` modules with isolated LOAD_ERRORS tracking and registers
all V3 ComfyNodes via `comfy_entrypoint()` (enabling native io.Autogrow and io.Curve).
"""
from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("SYSTMS-POSE")

LOAD_ERRORS: dict[str, str] = {}
V3_NODE_CLASSES: list[type] = []


def _discover_nodes() -> None:
    if V3_NODE_CLASSES or LOAD_ERRORS:
        return
    pkg_dir = Path(__file__).resolve().parent
    for path in sorted(pkg_dir.glob("nodes_*.py")):
        mod_name = path.stem
        try:
            mod = importlib.import_module(f".{mod_name}", package=__name__)
            nodes = getattr(mod, "V3_NODES", [])
            V3_NODE_CLASSES.extend(nodes)
        except Exception as exc:
            LOAD_ERRORS[mod_name] = f"{type(exc).__name__}: {exc}"
            log.warning("[SYSTMS-POSE] failed to load %s: %s", mod_name, LOAD_ERRORS[mod_name])


try:
    from comfy_api.latest import ComfyExtension, io
    from typing_extensions import override

    _discover_nodes()

    class SystmsPoseExtension(ComfyExtension):
        @override
        async def get_node_list(self) -> list[type[io.ComfyNode]]:
            return list(V3_NODE_CLASSES)

    async def comfy_entrypoint() -> SystmsPoseExtension:
        return SystmsPoseExtension()

except ImportError as _exc:
    # Plain-Python import (e.g. CPU unit tests outside ComfyUI): engines & core remain directly importable.
    LOAD_ERRORS["_comfy_api"] = f"ImportError: {_exc}"
