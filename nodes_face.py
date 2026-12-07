"""SYSTMS-POSE nodes_face -- Face Expression Bank, Face Keypose Morph, Face Expression Mixer,
Face Feature Rig, and Face Motion FX (ComfyUI Nodes 2.0 / V3 schema)."""
from __future__ import annotations

import re
from typing import Any

from comfy_api.latest import io

from . import engine_extract as EEx
from . import engine_face_fx as EFX
from . import engine_face_mixer as EMix
from . import engine_face_morph as EMorph
from . import engine_face_rig as ERig
from .core import goliath308 as G
from .core import widgets as Wg

CATEGORY = "SYSTMS-POSE/Face"


def _sorted_autogrow_items(d: dict[str, Any] | None) -> list[tuple[str, Any]]:
    if not d:
        return []

    def _key(kv):
        m = re.search(r"(\d+)$", kv[0])
        return (int(m.group(1)) if m else 999999, kv[0])

    return sorted(((k, v) for k, v in d.items() if v is not None), key=_key)


def _anim_float(
    id: str,
    default: float,
    lo: float,
    hi: float,
    step: float,
    tooltip: str,
    *,
    advanced: bool = False,
    slider: bool = False,
) -> io.Float.Input:
    kwargs: dict[str, Any] = dict(
        default=float(default),
        min=float(lo),
        max=float(hi),
        step=float(step),
        tooltip=Wg.ANIM_TIP + tooltip,
    )
    if advanced:
        kwargs["advanced"] = True
    if slider:
        kwargs["display_mode"] = io.NumberDisplay.slider
    return io.Float.Input(id, **kwargs)


# ============================================================================== 1. Face Expression Bank
class SystmsPoseFaceBank(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        img_template = io.Autogrow.TemplatePrefix(
            input=io.Image.Input(
                "image",
                optional=True,
                tooltip="Expression reference image (any resolution or aspect ratio).",
            ),
            prefix="image_",
            min=1,
            max=32,
        )
        return io.Schema(
            node_id="SystmsPoseFaceBank",
            display_name="SYSTMS-POSE · Face Expression Bank",
            category=CATEGORY,
            description=(
                "Extracts Sapiens2 raw_308 facial landmarks from any number of expression images "
                "plus an optional target portrait. Cached by ComfyUI so downstream timing, easing, "
                "and rig tweaks update without re-running Sapiens2."
            ),
            search_aliases=Wg.pose_aliases("bank", "extract", "expression", "keyposes", "autogrow", "references"),
            inputs=[
                io.Custom(Wg.SAPIENS2_MODEL).Input(
                    "sapiens2_model",
                    tooltip="Sapiens2 pose checkpoint from Sapiens2Loader (e.g. sapiens2_1b_pose.safetensors).",
                ),
                io.Autogrow.Input(
                    "expression_images",
                    template=img_template,
                    optional=True,
                    tooltip="Connect as many facial expression images as you like (sockets grow up to 32). Mixed sizes and aspect ratios are fine.",
                ),
                io.Image.Input(
                    "target_image",
                    optional=True,
                    tooltip="Optional portrait to adapt expressions onto. Sets the default output canvas size and provides target_pose for standalone rigging.",
                ),
                io.Combo.Input(
                    "crop_mode",
                    options=list(EEx.CROP_MODES),
                    default="auto_pad_tight",
                    advanced=True,
                    tooltip="auto_pad_tight adds border padding on tight face close-ups to improve Sapiens2 accuracy while leaving normal framing untouched.",
                ),
                io.Combo.Input(
                    "pupil_mode",
                    options=list(G.PUPIL_MODES),
                    default="derive_from_iris",
                    advanced=True,
                    tooltip="derive_from_iris replaces noisy Sapiens2 pupil points (290..307) with clean rings centered on the irises. hide removes them; passthrough keeps raw output.",
                ),
                io.Float.Input(
                    "score_floor",
                    default=0.30,
                    min=0.0,
                    max=0.95,
                    step=0.01,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Logs a warning in info if any image's average facial landmark confidence falls below this threshold.",
                ),
            ],
            outputs=[
                io.Custom(Wg.POSE_BANK).Output(
                    display_name="pose_bank",
                    tooltip="Cached facial pose bank. Connect to Face Keypose Morph or Face Expression Mixer.",
                ),
                io.Custom(Wg.POSE_KEYPOINT).Output(
                    display_name="target_pose",
                    tooltip="Single-frame raw_308 pose of target_image (or image_0). Wire straight into Face Feature Rig, Face Motion FX, or Attach Head Motion.",
                ),
                io.String.Output(
                    display_name="info",
                    tooltip="Summary of extracted poses, canvas size, average confidence, and any warnings.",
                ),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Face Expression Bank")
    def execute(
        cls,
        sapiens2_model,
        crop_mode: str = "auto_pad_tight",
        pupil_mode: str = "derive_from_iris",
        score_floor: float = 0.30,
        expression_images: dict[str, Any] | None = None,
        target_image=None,
    ) -> io.NodeOutput:
        imgs = _sorted_autogrow_items(expression_images)
        bank, target_pose, preview, st = EEx.build_face_bank(
            sapiens2_model=sapiens2_model,
            images_list=imgs,
            target_image=target_image,
            crop_mode=crop_mode,
            pupil_mode=pupil_mode,
            score_floor=float(score_floor),
            make_preview=True,
        )
        info = Wg.info_string(
            "face_bank",
            [
                ("poses", st["n_poses"]),
                ("target", "yes" if st["has_target"] else "none"),
                ("canvas", st["canvas"]),
                ("mean_conf", round(st["mean_conf"], 3)),
                ("crop", crop_mode),
                ("auto_padded", st["padded"] or None),
                ("pupils", pupil_mode),
                ("warn", "; ".join(st["warnings"]) if st["warnings"] else None),
            ],
        )
        return io.NodeOutput(bank, target_pose, info, ui=Wg.preview_ui(preview, prefix="systms_pose_bank"))


# ============================================================================== 2. Face Keypose Morph
class SystmsPoseFaceMorph(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SystmsPoseFaceMorph",
            display_name="SYSTMS-POSE · Face Keypose Morph",
            category=CATEGORY,
            description=(
                "Interpolates expression poses from Face Expression Bank across total_frames with "
                "anatomical target retargeting (photoreal and stylized/2D), non-linear easing presets, "
                "custom spline override, holds, and eye/brow anticipation."
            ),
            search_aliases=Wg.pose_aliases("morph", "interpolate", "keypose", "ease", "retarget", "sequence"),
            inputs=[
                io.Custom(Wg.POSE_BANK).Input(
                    "pose_bank",
                    tooltip="Pose bank from SYSTMS-POSE · Face Expression Bank.",
                ),
                io.Int.Input(
                    "total_frames",
                    default=81,
                    min=2,
                    max=10000,
                    step=1,
                    tooltip="Total output frames (e.g. 81 for Wan 2.2, 65 or 97 for LTX 2.5, 73 or 124 for MiniMax H3).",
                ),
                io.Boolean.Input(
                    "include_target_as_first",
                    default=True,
                    tooltip="Prepends target_image as Pose 0 so frame 0 matches your I2V starting frame with zero jump.",
                ),
                io.Combo.Input(
                    "loop_mode",
                    options=list(EMorph.LOOP_MODES),
                    default="once",
                    tooltip="once plays Pose 0 to N-1; loop_closed returns smoothly to Pose 0; ping_pong plays forward then back.",
                ),
                io.Combo.Input(
                    "ease",
                    options=list(EMorph.EASES),
                    default="ease_in_out_cubic",
                    tooltip="Transition easing preset between key poses (ignored if custom_ease_curve is edited away from a straight line).",
                ),
                _anim_float("hold_ratio", 0.25, 0.0, 0.90, 0.01, "Fraction of each pose slot held still before moving to the next pose.", slider=True),
                _anim_float("speed", 1.0, 0.0, 8.0, 0.05, "Playback speed multiplier (ignored when phase_curve drives normalized_0_1 or pose_index)."),
                io.Combo.Input(
                    "adapt_mode",
                    options=list(EMorph.ADAPT_MODES),
                    default="proportion_retarget",
                    tooltip="proportion_retarget preserves the target face's eye/nose/mouth/ear proportions (best for cross-identity and 2D characters). similarity_fit scales rigidly; canvas_center ignores target.",
                ),
                _anim_float("expression_strength", 1.0, 0.0, 2.5, 0.05, "Amplifies (>1.0) or softens (<1.0) expression movement relative to neutral."),
                io.Combo.Input(
                    "size_mode",
                    options=list(EMorph.SIZE_MODES),
                    default="from_target_image",
                    tooltip="from_target_image matches target_image resolution; custom uses the width and height fields under Advanced.",
                ),
                # Advanced controls
                _anim_float("overshoot", 0.15, 0.0, 0.60, 0.01, "Overshoot and anticipation amount for snappy_overshoot and anticipate_overshoot eases.", advanced=True, slider=True),
                _anim_float("feature_lag_frames", 2.0, -12.0, 12.0, 0.25, "Secondary acting stagger: positive makes eyes and brows move before the mouth by N frames.", advanced=True),
                _anim_float("keep_ref_roll", 0.0, 0.0, 1.0, 0.05, "0 removes head tilt from reference photos; 1 keeps the reference photos' head roll.", advanced=True, slider=True),
                io.Int.Input("width", default=832, min=64, max=8192, step=16, advanced=True, tooltip="Output canvas width when size_mode is custom."),
                io.Int.Input("height", default=480, min=64, max=8192, step=16, advanced=True, tooltip="Output canvas height when size_mode is custom."),
                _anim_float("face_scale", 1.0, 0.1, 3.0, 0.02, "Overall face scale multiplier.", advanced=True),
                _anim_float("offset_x", 0.0, -1.0, 1.0, 0.01, "Horizontal shift as a fraction of canvas width.", advanced=True),
                _anim_float("offset_y", 0.0, -1.0, 1.0, 0.01, "Vertical shift as a fraction of canvas height.", advanced=True),
                io.String.Input(
                    "key_timing",
                    default="",
                    advanced=True,
                    tooltip="Optional relative segment weights (e.g. '1, 0.5, 2') or explicit frame cues ('0, 20, 45, 80'). Leave blank for equal spacing.",
                ),
                io.Combo.Input(
                    "phase_mode",
                    options=list(EMorph.PHASE_MODES),
                    default="normalized_0_1",
                    advanced=True,
                    tooltip="How phase_curve is interpreted: normalized_0_1 (0..1 across all poses), pose_index (0..N-1 direct), or segment_ease (custom transition curve).",
                ),
                io.Int.Input(
                    "start_frame",
                    default=0,
                    min=0,
                    max=1000000,
                    step=1,
                    advanced=True,
                    tooltip="Starting frame offset when rendering a long clip in chunks.",
                ),
                io.Float.Input(
                    "phase_curve",
                    optional=True,
                    force_input=True,
                    tooltip="Optional FLOAT curve overriding timeline progression (e.g. audio envelope, LFO, or custom curve).",
                ),
                io.Curve.Input(
                    "custom_ease_curve",
                    optional=True,
                    default=[(0.0, 0.0), (1.0, 1.0)],
                    tooltip="Optional custom easing spline. Leave straight to use the ease preset; drag points to shape transitions directly.",
                ),
            ],
            outputs=[
                io.Custom(Wg.POSE_KEYPOINT).Output(
                    display_name="keypoints",
                    tooltip="Animated Sapiens2 raw_308 pose sequence.",
                ),
                io.Float.Output(
                    display_name="phase_out",
                    tooltip="Per-frame pose index curve (0..N-1) for syncing other nodes.",
                ),
                io.String.Output(
                    display_name="info",
                    tooltip="Summary of pose count, frames, canvas size, retarget mode, and easing settings.",
                ),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Face Keypose Morph")
    def execute(
        cls,
        pose_bank,
        total_frames: int = 81,
        include_target_as_first: bool = True,
        loop_mode: str = "once",
        ease: str = "ease_in_out_cubic",
        hold_ratio=0.25,
        speed=1.0,
        adapt_mode: str = "proportion_retarget",
        expression_strength=1.0,
        size_mode: str = "from_target_image",
        overshoot=0.15,
        feature_lag_frames=2.0,
        keep_ref_roll=0.0,
        width: int = 832,
        height: int = 480,
        face_scale=1.0,
        offset_x=0.0,
        offset_y=0.0,
        key_timing: str = "",
        phase_mode: str = "normalized_0_1",
        start_frame: int = 0,
        phase_curve=None,
        custom_ease_curve=None,
    ) -> io.NodeOutput:
        seq, phase_out, st = EMorph.run_face_keypose_morph(
            pose_bank=pose_bank,
            total_frames=total_frames,
            include_target_as_first=include_target_as_first,
            loop_mode=loop_mode,
            ease=ease,
            hold_ratio=hold_ratio,
            overshoot=overshoot,
            speed=speed,
            feature_lag_frames=feature_lag_frames,
            adapt_mode=adapt_mode,
            expression_strength=expression_strength,
            keep_ref_roll=keep_ref_roll,
            size_mode=size_mode,
            width=width,
            height=height,
            face_scale=face_scale,
            offset_x=offset_x,
            offset_y=offset_y,
            key_timing=key_timing,
            phase_curve=phase_curve,
            phase_mode=phase_mode,
            custom_ease_curve=custom_ease_curve,
            start_frame=start_frame,
        )
        info = Wg.info_string(
            "face_morph",
            [
                ("poses", f"{st['poses']} (seq {st['seq_poses']})"),
                ("frames", st["frames"]),
                ("canvas", st["canvas"]),
                ("adapt", st["adapt"]),
                ("ease", st["ease"]),
                ("hold", st["hold"]),
                ("speed", st["speed"]),
                ("lag", st["lag"]),
                ("expr", st["expr"]),
                ("phase", st["phase_src"]),
                ("warn", "; ".join(st["warnings"]) if st["warnings"] else None),
            ],
        )
        return io.NodeOutput(seq, phase_out, info)


# ============================================================================== 3. Face Expression Mixer
class SystmsPoseFaceMixer(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        w_template = io.Autogrow.TemplatePrefix(
            input=io.Float.Input(
                "weight",
                default=0.0,
                min=-1.5,
                max=2.5,
                step=0.01,
                optional=True,
                tooltip=Wg.ANIM_TIP + "Expression weight (0 = neutral, 1 = full expression from pose_bank).",
            ),
            prefix="weight_",
            min=2,
            max=16,
        )
        return io.Schema(
            node_id="SystmsPoseFaceMixer",
            display_name="SYSTMS-POSE · Face Expression Mixer",
            category=CATEGORY,
            description=(
                "Treats poses from Face Expression Bank as blendshapes driven by FLOAT curves. "
                "Trigger or mix photographed expressions on audio beats, with optional region routing "
                "(e.g. '0:eyes,brows; 1:mouth')."
            ),
            search_aliases=Wg.pose_aliases("mixer", "blendshape", "blend", "weights", "music", "regions"),
            inputs=[
                io.Custom(Wg.POSE_BANK).Input(
                    "pose_bank",
                    tooltip="Pose bank from SYSTMS-POSE · Face Expression Bank.",
                ),
                io.Autogrow.Input(
                    "weights",
                    template=w_template,
                    optional=True,
                    tooltip="Connect FLOAT curves (Music Band Drivers, Curve Shaper, or LFOs) to weight_0..weight_N matching the pose order in pose_bank.",
                ),
                io.Int.Input(
                    "total_frames",
                    default=0,
                    min=0,
                    max=10000,
                    step=1,
                    tooltip="Output frame count (0 automatically matches the longest connected weight curve, or defaults to 81).",
                ),
                io.Combo.Input(
                    "blend_mode",
                    options=list(EMix.BLEND_MODES),
                    default="additive_deltas",
                    tooltip="additive_deltas layers expression deltas together (great with region_routes); normalized_softmax blends proportionally; winner_take_all snaps to the strongest active weight.",
                ),
                io.String.Input(
                    "region_routes",
                    default="",
                    tooltip="Optional per-pose face mask, e.g. '0:brows,eyes; 1:mouth'. Valid regions: brows, l_brow, r_brow, eyes, l_eye, r_eye, nose, mouth, ears, all.",
                ),
                # Advanced
                io.Combo.Input(
                    "adapt_mode",
                    options=list(EMorph.ADAPT_MODES),
                    default="proportion_retarget",
                    advanced=True,
                    tooltip="How poses in pose_bank are adapted to target_image proportions.",
                ),
                io.Combo.Input(
                    "size_mode",
                    options=list(EMorph.SIZE_MODES),
                    default="from_target_image",
                    advanced=True,
                    tooltip="Canvas size from target_image or custom width/height.",
                ),
                io.Int.Input("width", default=832, min=64, max=8192, step=16, advanced=True, tooltip="Output width when size_mode is custom."),
                io.Int.Input("height", default=480, min=64, max=8192, step=16, advanced=True, tooltip="Output height when size_mode is custom."),
                io.Float.Input(
                    "response_smooth",
                    default=0.0,
                    min=0.0,
                    max=0.95,
                    step=0.02,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Smooths incoming weight curves to soften sharp transients.",
                ),
                io.Int.Input("start_frame", default=0, min=0, max=1000000, step=1, advanced=True, tooltip="Starting frame offset for chunked renders."),
            ],
            outputs=[
                io.Custom(Wg.POSE_KEYPOINT).Output(display_name="keypoints", tooltip="Blended Sapiens2 raw_308 pose sequence."),
                io.String.Output(display_name="info", tooltip="Summary of poses, frames, canvas size, blend mode, and active weights."),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Face Expression Mixer")
    def execute(
        cls,
        pose_bank,
        total_frames: int = 0,
        blend_mode: str = "additive_deltas",
        region_routes: str = "",
        adapt_mode: str = "proportion_retarget",
        size_mode: str = "from_target_image",
        width: int = 832,
        height: int = 480,
        response_smooth: float = 0.0,
        start_frame: int = 0,
        weights: dict[str, Any] | None = None,
    ) -> io.NodeOutput:
        w_items = _sorted_autogrow_items(weights)
        max_idx = max((int(re.search(r"(\d+)$", k).group(1)) for k, _ in w_items if re.search(r"(\d+)$", k)), default=-1)
        w_list: list[Any] = [0.0] * (max_idx + 1)
        for k, v in w_items:
            m = re.search(r"(\d+)$", k)
            if m:
                w_list[int(m.group(1))] = v
        seq, st = EMix.run_face_expression_mixer(
            pose_bank=pose_bank,
            weights_list=w_list,
            total_frames=total_frames,
            blend_mode=blend_mode,
            adapt_mode=adapt_mode,
            size_mode=size_mode,
            width=width,
            height=height,
            region_routes=region_routes,
            response_smooth=response_smooth,
            start_frame=start_frame,
        )
        info = Wg.info_string(
            "face_mixer",
            [
                ("poses", st["poses"]),
                ("frames", st["frames"]),
                ("canvas", st["canvas"]),
                ("blend", st["blend"]),
                ("adapt", st["adapt"]),
                ("weights", st["weights"]),
                ("warn", "; ".join(st["warnings"]) if st["warnings"] else None),
            ],
        )
        return io.NodeOutput(seq, info)


# ============================================================================== 4. Face Feature Rig
class SystmsPoseFaceRig(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SystmsPoseFaceRig",
            display_name="SYSTMS-POSE · Face Feature Rig",
            category=CATEGORY,
            description=(
                "16 simplified facial controls grouped by anatomy (brows, eyes, gaze, mouth, nose, ears). "
                "Drive features directly from Music Band Drivers, Curve Shaper, or LFOs — standalone on a "
                "single target pose or layered on top of Keypose Morph / Face Motion FX."
            ),
            search_aliases=Wg.pose_aliases("rig", "eyebrows", "musical", "lfo", "blink", "mouth", "puppet"),
            inputs=[
                io.Custom(Wg.POSE_KEYPOINT).Input(
                    "base_pose",
                    tooltip="Single-frame target_pose from Face Expression Bank (or any raw_308 pose sequence to layer on top of).",
                ),
                io.Int.Input(
                    "total_frames",
                    default=0,
                    min=0,
                    max=10000,
                    step=1,
                    tooltip="Output frame count (0 automatically matches base_pose or the longest connected curve).",
                ),
                # Brows (4)
                _anim_float("brow_l_lift", 0.0, -1.5, 1.5, 0.02, "Subject's left (viewer's right) eyebrow lift (-1 drop, +1 high arch)."),
                _anim_float("brow_r_lift", 0.0, -1.5, 1.5, 0.02, "Subject's right (viewer's left) eyebrow lift (-1 drop, +1 high arch; overridden when symmetry_lock is active)."),
                _anim_float("brow_furrow", 0.0, -1.5, 1.5, 0.02, "Inner brow knit (+1 furrowed, -1 wide surprised flare)."),
                _anim_float("brow_wave", 0.0, -1.5, 1.5, 0.02, "S-wave ripple across both eyebrows."),
                # Eyes & Gaze (5)
                _anim_float("eye_l_open", 0.0, -1.5, 1.5, 0.02, "Subject's left (viewer's right) eye opening (-1 closed blink/wink, 0 neutral, +1 wide)."),
                _anim_float("eye_r_open", 0.0, -1.5, 1.5, 0.02, "Subject's right (viewer's left) eye opening (-1 closed blink/wink, 0 neutral, +1 wide)."),
                _anim_float("eye_squint", 0.0, 0.0, 1.5, 0.02, "Lower eyelid cheek-squint (0..1)."),
                _anim_float("gaze_x", 0.0, -1.5, 1.5, 0.02, "Horizontal eye gaze (-1 viewer's left, +1 viewer's right; clamped inside eye sockets)."),
                _anim_float("gaze_y", 0.0, -1.5, 1.5, 0.02, "Vertical eye gaze (-1 look up, +1 look down)."),
                # Mouth & Jaw (5)
                _anim_float("mouth_open", 0.0, 0.0, 1.5, 0.02, "Jaw and chin drop mouth opening (0 closed to 1 wide open)."),
                _anim_float("mouth_smile", 0.0, -1.5, 1.5, 0.02, "Mouth corners (+1 smile with cheek lift, -1 frown)."),
                _anim_float("mouth_pucker", 0.0, -1.5, 1.5, 0.02, "Lip width (+1 puckered O-shape, -1 wide stretch)."),
                _anim_float("mouth_shift_x", 0.0, -1.5, 1.5, 0.02, "Horizontal mouth and chin side-shift."),
                _anim_float("lip_sneer", 0.0, -1.5, 1.5, 0.02, "Asymmetrical upper-lip curl (+1 subject left lift, -1 subject right lift)."),
                # Bonus (2)
                _anim_float("nose_scrunch", 0.0, 0.0, 1.5, 0.02, "Nose tip lift and nostril flare."),
                _anim_float("ear_wiggle", 0.0, -1.5, 1.5, 0.02, "Rhythmic vertical ear wiggle."),
                # Feel & Routing
                io.Combo.Input(
                    "symmetry_lock",
                    options=list(ERig.SYMMETRY_MODES),
                    default="off",
                    tooltip="off = independent L/R; mirror_l_to_r copies left brow and eye onto right; opposite_l_to_r inverts left onto right for a 1-curve alternating eyebrow seesaw.",
                ),
                _anim_float("intensity", 1.0, 0.0, 2.5, 0.05, "Global scale multiplier for all rig movements (>1.0 pushes cartoon exaggeration)."),
                # Advanced
                io.Float.Input(
                    "response_smooth",
                    default=0.0,
                    min=0.0,
                    max=0.90,
                    step=0.02,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Smooths incoming curves to soften harsh audio transients.",
                ),
                io.Float.Input(
                    "timing_offset_frames",
                    default=0.0,
                    min=-12.0,
                    max=12.0,
                    step=0.25,
                    advanced=True,
                    tooltip="Shifts all connected curves earlier (+frames) or later (-frames) to fine-tune audiovisual sync.",
                ),
                _anim_float("mix", 1.0, 0.0, 1.0, 0.02, "Blends rig output with base_pose (0 = exact bypass).", advanced=True, slider=True),
                io.Int.Input("start_frame", default=0, min=0, max=1000000, step=1, advanced=True, tooltip="Starting frame offset for chunked renders."),
            ],
            outputs=[
                io.Custom(Wg.POSE_KEYPOINT).Output(display_name="keypoints", tooltip="Animated Sapiens2 raw_308 pose sequence."),
                io.String.Output(display_name="info", tooltip="Summary of frame count, canvas size, symmetry, intensity, and active controls."),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Face Feature Rig")
    def execute(
        cls,
        base_pose,
        total_frames: int = 0,
        brow_l_lift=0.0,
        brow_r_lift=0.0,
        brow_furrow=0.0,
        brow_wave=0.0,
        eye_l_open=0.0,
        eye_r_open=0.0,
        eye_squint=0.0,
        gaze_x=0.0,
        gaze_y=0.0,
        mouth_open=0.0,
        mouth_smile=0.0,
        mouth_pucker=0.0,
        mouth_shift_x=0.0,
        lip_sneer=0.0,
        nose_scrunch=0.0,
        ear_wiggle=0.0,
        symmetry_lock: str = "off",
        intensity=1.0,
        response_smooth: float = 0.0,
        timing_offset_frames: float = 0.0,
        mix=1.0,
        start_frame: int = 0,
    ) -> io.NodeOutput:
        seq, st = ERig.run_face_feature_rig(
            base_pose=base_pose,
            total_frames=total_frames,
            symmetry_lock=symmetry_lock,
            intensity=intensity,
            response_smooth=response_smooth,
            timing_offset_frames=timing_offset_frames,
            mix=mix,
            start_frame=start_frame,
            brow_l_lift=brow_l_lift,
            brow_r_lift=brow_r_lift,
            brow_furrow=brow_furrow,
            brow_wave=brow_wave,
            eye_l_open=eye_l_open,
            eye_r_open=eye_r_open,
            eye_squint=eye_squint,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            mouth_open=mouth_open,
            mouth_smile=mouth_smile,
            mouth_pucker=mouth_pucker,
            mouth_shift_x=mouth_shift_x,
            lip_sneer=lip_sneer,
            nose_scrunch=nose_scrunch,
            ear_wiggle=ear_wiggle,
        )
        info = Wg.info_string(
            "face_rig",
            [
                ("frames", st["frames"]),
                ("canvas", st["canvas"]),
                ("symmetry", st.get("symmetry")),
                ("intensity", st.get("intensity")),
                ("lead", st.get("lead")),
                ("mix", st["mix"]),
                ("active", st["active"]),
                ("warn", "; ".join(st["warnings"]) if st["warnings"] else None),
            ],
        )
        return io.NodeOutput(seq, info)


# ============================================================================== 5. Face Motion FX
class SystmsPoseFaceFX(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SystmsPoseFaceFX",
            display_name="SYSTMS-POSE · Face Motion FX",
            category=CATEGORY,
            description=(
                "12 multi-feature facial motion templates (eyebrow Mexican wave with synced winks, "
                "mouth wave, rodent chew circles, strong cheek-lift wink, soundwave ripple, bass shockwave, "
                "audio EQ, vocal vibrato, crossed eyes, wall-eyed chameleon roll, rubber vortex, and squash-pop). "
                "Supports BPM lock, ping-pong, music-driven amplitude/phase, and outputs a matching prompt_hint."
            ),
            search_aliases=Wg.pose_aliases(
                "fx", "wave", "eyebrow", "mouth", "wink", "rodent", "chew",
                "crossed", "eyes", "soundwave", "shockwave", "template",
            ),
            inputs=[
                io.Custom(Wg.POSE_KEYPOINT).Input(
                    "base_pose",
                    tooltip="Single-frame target_pose or multi-frame raw_308 pose sequence to layer the template onto.",
                ),
                io.Combo.Input(
                    "motion",
                    options=list(EFX.FX_MOTIONS),
                    default="eyebrow_wave_wink",
                    tooltip="Select a coordinated multi-feature motion template.",
                ),
                io.Int.Input(
                    "total_frames",
                    default=0,
                    min=0,
                    max=10000,
                    step=1,
                    tooltip="Output frame count (0 automatically matches base_pose or the longest connected curve).",
                ),
                io.Combo.Input(
                    "direction",
                    options=list(EFX.FX_DIRECTIONS),
                    default="left_to_right",
                    tooltip="Travel direction for waves (left_to_right, right_to_left, center_out, outside_in), orbit direction for circles, or active eye for strong_wink.",
                ),
                io.Combo.Input(
                    "playback",
                    options=list(EFX.FX_PLAYBACKS),
                    default="loop",
                    tooltip="loop repeats continuously; ping_pong reverses smoothly back and forth (alternates L/R eye on strong_wink); once plays one cycle; driver_phase tracks phase_driver directly.",
                ),
                io.Float.Input(
                    "cycle_frames",
                    default=24.0,
                    min=2.0,
                    max=1000.0,
                    step=1.0,
                    tooltip="Frames per full motion cycle (ignored when bpm > 0 or playback is driver_phase).",
                ),
                io.Float.Input(
                    "bpm",
                    default=0.0,
                    min=0.0,
                    max=300.0,
                    step=0.5,
                    tooltip="Optional tempo lock in BPM (>0 overrides cycle_frames using beats_per_cycle and fps).",
                ),
                io.Float.Input(
                    "beats_per_cycle",
                    default=2.0,
                    min=0.25,
                    max=32.0,
                    step=0.25,
                    tooltip="Musical beats per full cycle when bpm > 0.",
                ),
                io.Float.Input(
                    "fps",
                    default=16.0,
                    min=1.0,
                    max=240.0,
                    step=0.5,
                    tooltip="Target video FPS used for BPM timing (16 for Wan 2.2, 24 for LTX 2.5 / MiniMax H3).",
                ),
                _anim_float("amplitude", 1.0, 0.0, 2.5, 0.05, "Overall effect strength. Wire Music Band Drivers or Curve Shaper here to pump any template to audio."),
                _anim_float("secondary", 1.0, 0.0, 2.0, 0.05, "Secondary coordinated motion (synced eye winks in eyebrow_wave_wink, nose circle in rodent_chew_circle, cheek/mouth pull in strong_wink)."),
                # Advanced
                io.Float.Input(
                    "phase_offset",
                    default=0.0,
                    min=-4.0,
                    max=4.0,
                    step=0.02,
                    advanced=True,
                    tooltip="Starting phase offset in cycles (0..1).",
                ),
                io.Float.Input(
                    "wave_cycles",
                    default=1.0,
                    min=0.25,
                    max=4.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Spatial wave density across the face (1.0 = one crest and trough across brows/lips; higher = tighter ripples).",
                ),
                io.Boolean.Input(
                    "envelope_f0_lock",
                    default=True,
                    advanced=True,
                    tooltip="Ramps motion smoothly in over frames 0..3 so frame 0 matches your I2V start portrait with zero pop.",
                ),
                _anim_float("mix", 1.0, 0.0, 1.0, 0.02, "Blends effect with base_pose (0 = exact bypass).", advanced=True, slider=True),
                io.Int.Input(
                    "start_frame",
                    default=0,
                    min=0,
                    max=1000000,
                    step=1,
                    advanced=True,
                    tooltip="Starting frame offset for chunked renders.",
                ),
                io.Float.Input(
                    "phase_driver",
                    optional=True,
                    force_input=True,
                    tooltip="Optional FLOAT curve driving cycle phase directly (with playback=driver_phase, a 0..1 beat pulse peaks strong_wink / crossed_eyes_goofy at 1.0).",
                ),
            ],
            outputs=[
                io.Custom(Wg.POSE_KEYPOINT).Output(
                    display_name="keypoints",
                    tooltip="Animated Sapiens2 raw_308 pose sequence.",
                ),
                io.Float.Output(
                    display_name="phase_out",
                    tooltip="Per-frame cycle phase (0..1) for syncing downstream nodes.",
                ),
                io.String.Output(
                    display_name="prompt_hint",
                    tooltip="Suggested prompt snippet describing the active motion (e.g. raised cheekbone and crow's-feet on strong_wink). Append to your video model prompt.",
                ),
                io.String.Output(
                    display_name="info",
                    tooltip="Summary of frames, canvas, active template, direction, playback, and cycle length.",
                ),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Face Motion FX")
    def execute(
        cls,
        base_pose,
        motion: str = "eyebrow_wave_wink",
        total_frames: int = 0,
        direction: str = "left_to_right",
        playback: str = "loop",
        cycle_frames: float = 24.0,
        bpm: float = 0.0,
        beats_per_cycle: float = 2.0,
        fps: float = 16.0,
        amplitude=1.0,
        secondary=1.0,
        phase_offset: float = 0.0,
        wave_cycles: float = 1.0,
        envelope_f0_lock: bool = True,
        mix=1.0,
        start_frame: int = 0,
        phase_driver=None,
    ) -> io.NodeOutput:
        seq, phase_out, hint, st = EFX.run_face_motion_fx(
            base_pose=base_pose,
            motion=motion,
            total_frames=total_frames,
            direction=direction,
            playback=playback,
            cycle_frames=cycle_frames,
            bpm=bpm,
            beats_per_cycle=beats_per_cycle,
            fps=fps,
            phase_offset=phase_offset,
            wave_cycles=wave_cycles,
            amplitude=amplitude,
            secondary=secondary,
            envelope_f0_lock=envelope_f0_lock,
            mix=mix,
            start_frame=start_frame,
            phase_driver=phase_driver,
        )
        info = Wg.info_string(
            "face_fx",
            [
                ("frames", st["frames"]),
                ("canvas", st["canvas"]),
                ("motion", st["motion"]),
                ("dir", st.get("dir")),
                ("play", st.get("play")),
                ("cycle", st.get("cycle")),
                ("amp", st.get("amp")),
                ("mix", st["mix"]),
                ("warn", "; ".join(st["warnings"]) if st["warnings"] else None),
            ],
        )
        return io.NodeOutput(seq, phase_out, hint, info)


V3_NODES = [
    SystmsPoseFaceBank,
    SystmsPoseFaceMorph,
    SystmsPoseFaceMixer,
    SystmsPoseFaceRig,
    SystmsPoseFaceFX,
]
