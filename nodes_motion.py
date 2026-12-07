"""SYSTMS-POSE nodes_motion -- Attach Head Motion (depth-guided 3D head rig, hidden-ear reveal,
driving video POSE_KEYPOINT transfer, and 1-wire musical groove rotation; Nodes 2.0 / V3 schema)."""
from __future__ import annotations

from typing import Any

from comfy_api.latest import io

from . import engine_head_motion as EHead
from .core import widgets as Wg

CATEGORY = "SYSTMS-POSE/Motion"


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


class SystmsPoseAttachHead(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SystmsPoseAttachHead",
            display_name="SYSTMS-POSE · Attach Head Motion",
            category=CATEGORY,
            description=(
                "Adds 3D skull-pivot head rotation (yaw, pitch, roll), translation, and foreshortening-free "
                "scale from a driving pose video, a 1-wire music groove_driver, or explicit degree curves. "
                "Optionally uses a depth_map of your portrait for subject-accurate 3D relief and reconstructs "
                "hidden ears so they emerge cleanly during head turns."
            ),
            search_aliases=Wg.pose_aliases(
                "head", "rotation", "yaw", "pitch", "roll", "attach", "video", "nod", "bob",
                "depth", "3d", "ear", "groove", "music",
            ),
            inputs=[
                io.Custom(Wg.POSE_KEYPOINT).Input(
                    "face_pose",
                    tooltip="Sapiens2 raw_308 pose stream (single-frame poses expand automatically to match driving_pose or connected curves).",
                ),
                io.Combo.Input(
                    "mode",
                    options=list(EHead.HEAD_MODES),
                    default="relative_to_frame0",
                    tooltip="relative_to_frame0 transfers only motion deltas from frame 0 (no start pop on I2V); absolute_match copies the driving pose's exact angle and position.",
                ),
                # 1-Wire Musical 3D Head Groove
                io.Combo.Input(
                    "groove_style",
                    options=list(EHead.GROOVE_STYLES),
                    default="nod_and_sway",
                    tooltip="How optional groove_driver rotates the head: nod_and_sway swings yaw/roll side-to-side while nodding pitch on every beat; bipolar_swing, bipolar_alternate, or direct.",
                ),
                io.Float.Input("groove_yaw_deg", default=12.0, min=-45.0, max=45.0, step=0.5, tooltip="Max head yaw angle (degrees) driven by groove_driver."),
                io.Float.Input("groove_pitch_deg", default=6.0, min=-35.0, max=35.0, step=0.5, tooltip="Max head pitch nod angle (degrees) driven by groove_driver."),
                io.Float.Input("groove_roll_deg", default=6.0, min=-45.0, max=45.0, step=0.5, tooltip="Max head tilt roll angle (degrees) driven by groove_driver."),
                # Direct per-axis degree & bob controls
                _anim_float("yaw_deg", 0.0, -55.0, 55.0, 0.5, "Additive 3D head yaw in degrees (+ turns face toward viewer's right). Use Curve Shaper with strength 10..25 to feed music curves here."),
                _anim_float("pitch_deg", 0.0, -45.0, 45.0, 0.5, "Additive 3D head pitch in degrees (+ nods chin down)."),
                _anim_float("roll_deg", 0.0, -60.0, 60.0, 0.5, "Additive head roll tilt in degrees."),
                _anim_float("bob_x", 0.0, -2.0, 2.0, 0.02, "Additive horizontal head sway."),
                _anim_float("bob_y", 0.0, -2.0, 2.0, 0.02, "Additive vertical head bob."),
                # Advanced controls (driving weights, 3D depth tuning, ear reveal, mix)
                _anim_float("roll_strength", 1.0, 0.0, 2.5, 0.05, "Scale factor on driving video head roll.", advanced=True),
                _anim_float("yaw_pitch_strength", 1.0, 0.0, 2.5, 0.05, "Scale factor on driving video 3D head yaw and pitch.", advanced=True),
                _anim_float("translation_strength", 0.75, 0.0, 2.5, 0.05, "Scale factor on driving video XY head translation.", advanced=True),
                _anim_float("scale_strength", 0.50, 0.0, 2.5, 0.05, "Scale factor on foreshortening-compensated driving head distance scale.", advanced=True),
                io.Combo.Input(
                    "length_match",
                    options=list(EHead.LENGTH_MATCHES),
                    default="loop",
                    advanced=True,
                    tooltip="How to match driving_pose when its frame count differs from face_pose.",
                ),
                io.Float.Input(
                    "smoothing",
                    default=0.35,
                    min=0.0,
                    max=0.95,
                    step=0.02,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Temporal smoothing on the driving head trajectory to reduce video jitter.",
                ),
                io.Float.Input(
                    "depth_strength",
                    default=1.0,
                    min=0.0,
                    max=2.5,
                    step=0.05,
                    advanced=True,
                    tooltip="3D facial depth multiplier (0 = flat card, 1.0 = natural 3D relief, >1.0 = stronger parallax).",
                ),
                io.Boolean.Input(
                    "invert_depth",
                    default=False,
                    advanced=True,
                    tooltip="Enable if your depth_map uses black=near instead of white=near (Depth Anything uses white=near, so leave off).",
                ),
                io.Boolean.Input(
                    "reconstruct_hidden_ear",
                    default=True,
                    advanced=True,
                    tooltip="Mirrors the visible ear in 3D skull space when the input portrait is turned, so the hidden ear emerges naturally when turning the other way.",
                ),
                io.Boolean.Input(
                    "hide_occluded_ear",
                    default=True,
                    advanced=True,
                    tooltip="Smoothly fades out the far ear behind the cheek on strong yaw turns (>15 deg).",
                ),
                _anim_float("mix", 1.0, 0.0, 1.0, 0.02, "Blends head motion with face_pose (0 = exact bypass).", advanced=True, slider=True),
                io.Int.Input("start_frame", default=0, min=0, max=1000000, step=1, advanced=True, tooltip="Starting frame offset for chunked renders."),
                # Optional external inputs
                io.Custom(Wg.POSE_KEYPOINT).Input(
                    "driving_pose",
                    optional=True,
                    tooltip="Optional driving video POSE_KEYPOINT (Sapiens2 raw_308 or OpenPose/DWPose) supplying head rotation and position.",
                ),
                io.Image.Input(
                    "depth_map",
                    optional=True,
                    tooltip="Optional depth map IMAGE of the target portrait (e.g. Depth Anything, MoGe-2, or Sapiens2) for subject-accurate 3D depth during head turns.",
                ),
                io.Float.Input(
                    "groove_driver",
                    optional=True,
                    force_input=True,
                    tooltip="Optional 0..1 music/beat FLOAT curve (e.g. beat_pulse or kick_sub from Music Band Drivers) for instant 1-wire 3D musical head rotation.",
                ),
            ],
            outputs=[
                io.Custom(Wg.POSE_KEYPOINT).Output(display_name="keypoints", tooltip="3D head-motion-driven raw_308 pose sequence."),
                io.Float.Output(display_name="yaw_out", tooltip="Per-frame head yaw curve (degrees)."),
                io.Float.Output(display_name="pitch_out", tooltip="Per-frame head pitch curve (degrees)."),
                io.Float.Output(display_name="roll_out", tooltip="Per-frame head roll curve (degrees)."),
                io.String.Output(display_name="info", tooltip="Summary of frame count, driving source, depth mode, synthesized ear, and angle ranges."),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Attach Head Motion")
    def execute(
        cls,
        face_pose,
        mode: str = "relative_to_frame0",
        groove_style: str = "nod_and_sway",
        groove_yaw_deg: float = 12.0,
        groove_pitch_deg: float = 6.0,
        groove_roll_deg: float = 6.0,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        bob_x=0.0,
        bob_y=0.0,
        roll_strength=1.0,
        yaw_pitch_strength=1.0,
        translation_strength=0.75,
        scale_strength=0.50,
        length_match: str = "loop",
        smoothing: float = 0.35,
        depth_strength: float = 1.0,
        invert_depth: bool = False,
        reconstruct_hidden_ear: bool = True,
        hide_occluded_ear: bool = True,
        mix=1.0,
        start_frame: int = 0,
        driving_pose=None,
        depth_map=None,
        groove_driver=None,
    ) -> io.NodeOutput:
        seq, y_out, p_out, r_out, st = EHead.run_attach_head_motion(
            face_pose=face_pose,
            driving_pose=driving_pose,
            depth_map=depth_map,
            depth_strength=depth_strength,
            invert_depth=invert_depth,
            reconstruct_hidden_ear=reconstruct_hidden_ear,
            mode=mode,
            roll_strength=roll_strength,
            yaw_pitch_strength=yaw_pitch_strength,
            translation_strength=translation_strength,
            scale_strength=scale_strength,
            length_match=length_match,
            smoothing=smoothing,
            groove_driver=groove_driver,
            groove_style=groove_style,
            groove_yaw_deg=groove_yaw_deg,
            groove_pitch_deg=groove_pitch_deg,
            groove_roll_deg=groove_roll_deg,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            bob_x=bob_x,
            bob_y=bob_y,
            hide_occluded_ear=hide_occluded_ear,
            mix=mix,
            start_frame=start_frame,
        )
        info = Wg.info_string(
            "attach_head",
            [
                ("frames", st["frames"]),
                ("canvas", st["canvas"]),
                ("driving", st.get("driving")),
                ("depth", st.get("depth")),
                ("ear_synth", st.get("ear_synth")),
                ("groove", st.get("groove")),
                ("yaw", st.get("yaw_range")),
                ("pitch", st.get("pitch_range")),
                ("roll", st.get("roll_range")),
                ("mix", st["mix"]),
                ("warn", "; ".join(st["warnings"]) if st["warnings"] else None),
            ],
        )
        return io.NodeOutput(seq, y_out, p_out, r_out, info)


V3_NODES = [SystmsPoseAttachHead]
