"""SYSTMS-POSE ComfyUI V3 schema & convention verification tests.
Skipped cleanly in plain Python outside ComfyUI; runs fully under ComfyUI's Python venv."""
from __future__ import annotations

import asyncio
import importlib.util
import sys
import unittest
from pathlib import Path

PACK_ROOT = Path(__file__).resolve().parent.parent


def _has_comfy_api() -> bool:
    try:
        import comfy_api.latest  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_has_comfy_api(), "comfy_api.latest not on sys.path (run under ComfyUI Python)")
class TestComfyV3Conventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pkg_name = "systms_pose_v3_test"
        if pkg_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                pkg_name,
                PACK_ROOT / "__init__.py",
                submodule_search_locations=[str(PACK_ROOT)],
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[pkg_name] = mod
            spec.loader.exec_module(mod)
        cls.mod = sys.modules[pkg_name]
        ext = asyncio.run(cls.mod.comfy_entrypoint())
        cls.nodes = asyncio.run(ext.get_node_list())

    def test_no_load_errors_and_all_9_nodes_registered(self):
        self.assertEqual(self.mod.LOAD_ERRORS, {})
        self.assertEqual(len(self.nodes), 9)

    def test_systms_schema_conventions(self):
        for node_cls in self.nodes:
            schema = node_cls.GET_SCHEMA()
            self.assertTrue(schema.node_id.startswith("SystmsPose"), schema.node_id)
            self.assertTrue(schema.display_name.startswith("SYSTMS-POSE · "), schema.display_name)
            self.assertTrue(schema.category.startswith("SYSTMS-POSE/"), schema.category)
            self.assertTrue(bool(schema.description), schema.node_id)
            self.assertTrue(len(schema.search_aliases) >= 3, schema.node_id)
            # Last output must always be diagnostic 'info' STRING
            self.assertEqual(schema.outputs[-1].display_name, "info", schema.node_id)
            self.assertEqual(schema.outputs[-1].io_type, "STRING", schema.node_id)
            # Every top-level input & output must have a tooltip
            for inp in schema.inputs:
                self.assertTrue(bool(inp.tooltip), f"{schema.node_id}.{inp.id} missing tooltip")
            for out in schema.outputs:
                self.assertTrue(bool(out.tooltip), f"{schema.node_id}.{out.display_name} missing tooltip")
            # V1 compatibility info serialization succeeds cleanly
            v1_info = node_cls.GET_NODE_INFO_V1()
            self.assertEqual(v1_info["name"], schema.node_id)

    def test_nodes_2_0_advanced_inputs_defined(self):
        """Verify every node exposes a clean primary UI with secondary parameters marked advanced=True."""
        for node_cls in self.nodes:
            schema = node_cls.GET_SCHEMA()
            adv_count = sum(1 for inp in schema.inputs if getattr(inp, "advanced", False))
            self.assertGreaterEqual(adv_count, 1, f"{schema.node_id} should mark secondary inputs advanced=True")

    def test_no_frontend_migrate_widgets_values_shift(self):
        """Regression guard for ComfyUI frontend migrateWidgetsValues bug:
        Any INT input named 'seed'/'noise_seed' must explicitly set control_after_generate,
        otherwise combining it with a forceInput socket makes len(widgets) == len(o) and
        causes ComfyUI to drop widgets_values[0] (shifting fields into NaN) on duplicate/reload."""
        widget_types = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "CURVE"}
        for node_cls in self.nodes:
            v1 = node_cls.GET_NODE_INFO_V1()
            inputs = {}
            for bucket in ("required", "optional"):
                for k, spec in v1["input"].get(bucket, {}).items():
                    inputs[k] = spec
            n_widgets = 0
            o = []
            for name, spec in inputs.items():
                typ = spec[0]
                opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                force_in = bool(opts.get("forceInput", False))
                is_widget = isinstance(typ, list) or typ in widget_types
                cag_schema = opts.get("control_after_generate", None)
                if name in ("seed", "noise_seed") and typ == "INT" and not force_in:
                    self.assertIsNotNone(
                        cag_schema,
                        f"{v1['name']}.{name} must explicitly declare control_after_generate",
                    )
                cag_actual = cag_schema if cag_schema is not None else (
                    name in ("seed", "noise_seed") and typ == "INT" and not force_in
                )
                if is_widget and not force_in:
                    n_widgets += 1
                    if cag_actual:
                        n_widgets += 1
                if (is_widget and not force_in) or force_in:
                    if cag_schema:
                        o.extend([force_in, False])
                    else:
                        o.append(force_in)
            if True in o:
                self.assertNotEqual(
                    n_widgets,
                    len(o),
                    f"{v1['name']} triggers ComfyUI migrateWidgetsValues shift (widgets={n_widgets}, o={len(o)})",
                )


if __name__ == "__main__":
    unittest.main()
