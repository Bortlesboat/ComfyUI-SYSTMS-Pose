# ComfyUI-SYSTMS-Pose

ComfyUI custom nodes for building and animating Sapiens2 (`raw_308`) facial pose rigs. Designed for driving pose-conditioned video models such as **Wan 2.2 Fun VACE / Fun Control**, **LTX 2.5**, and **MiniMax H3**, or exporting standalone Sapiens2 dot sequences to use in your own pipelines.

Built on ComfyUI's V3 / Nodes 2.0 schema — secondary parameters are tucked under each node's **Advanced** section, and every input/output carries hover tooltips.

---

## Examples

All video examples below were generated from a single still portrait using `ComfyUI-SYSTMS-Pose` + **Wan 2.2 Fun VACE** (left: Sapiens2 pose dots, middle: alignment overlay, right: generated output).

**Keypose Morph (expression references -> target retargeting -> Wan 2.2 Fun VACE)**
![Keypose morph example](assets/demo_keypose_morph.gif)

**Face Motion FX (`eyebrow_wave_wink` ping-pong -> Wan 2.2 Fun VACE)**
![Face Motion FX Wan 2.2 Fun VACE example](assets/demo_face_fx_vace.gif)

**Audio-Reactive Face Rig + Curve Shaper + 3D Depth Head Groove -> Wan 2.2 Fun VACE**
![Audio-reactive face rig example](assets/demo_music_rig.gif)

**Face Motion FX pose templates (`eyebrow_wave_wink`, `mouth_wave`, `rodent_chew_circle`, `strong_wink`, `crossed_eyes_goofy`, `rubber_vortex`)**
![Face Motion FX templates](assets/demo_face_fx.gif)

**Depth-guided 3D head turns and Curve Shaper modes**
![3D depth head turns and curve shaper](assets/demo_3d_depth_and_shaper.png)

---

## Requirements

1. **ComfyUI** (recent build with V3 / Nodes 2.0 support).
2. **[kijai/ComfyUI-Sapiens2](https://github.com/kijai/ComfyUI-Sapiens2)** — used to load Sapiens2 pose checkpoints via `Sapiens2Loader`.
3. A **Sapiens2 Pose** checkpoint placed in `ComfyUI/models/sapiens2/`:
   - [facebook/sapiens2-pose-0.4b](https://huggingface.co/facebook/sapiens2-pose-0.4b) (lightest)
   - [facebook/sapiens2-pose-0.8b](https://huggingface.co/facebook/sapiens2-pose-0.8b)
   - [facebook/sapiens2-pose-1b](https://huggingface.co/facebook/sapiens2-pose-1b) (recommended balance of accuracy and speed)
   - [facebook/sapiens2-pose-5b](https://huggingface.co/facebook/sapiens2-pose-5b)

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/systms-ai/ComfyUI-SYSTMS-Pose.git
cd ComfyUI-SYSTMS-Pose
pip install -r requirements.txt
```

Restart ComfyUI. All nodes appear under `SYSTMS-POSE/` (`Face`, `Motion`, `Drivers`, `Render`).

---

## Nodes

### Face (`SYSTMS-POSE/Face`)

- **Face Expression Bank** (`SystmsPoseFaceBank`)
  Extracts Sapiens2 `raw_308` facial landmarks from any number of expression images (auto-growing inputs, mixed resolutions/aspect ratios supported) plus an optional `target_image`. Cached by ComfyUI so downstream timing and rig edits run without re-running Sapiens2. Automatically pads tight close-ups and cleans up noisy Sapiens2 pupil points (`290..307`).
- **Face Keypose Morph** (`SystmsPoseFaceMorph`)
  Interpolates poses from `Face Expression Bank` across `total_frames`. Includes anatomical proportion retargeting (works across different identities and 2D/stylized characters), 9 easing presets, custom spline curve override, per-pose holds, and eye/brow lead stagger. Prepends `target_image` on frame 0 by default so I2V clips start without a pop.
- **Face Expression Mixer** (`SystmsPoseFaceMixer`)
  Uses extracted poses from `Face Expression Bank` as curve-driven blendshapes (`weight_0..weight_N`) with optional per-pose facial region routing (e.g. `0:brows,eyes; 1:mouth`).
- **Face Feature Rig** (`SystmsPoseFaceRig`)
  16 grouped facial controls (independent L/R brows, furrow, brow wave, L/R eye open/blink, squint, gaze X/Y, mouth open, smile/frown, pucker, mouth shift, lip sneer, nose scrunch, ear wiggle) plus `symmetry_lock` (`mirror_l_to_r` / `opposite_l_to_r`). Every slider accepts a FLOAT curve or fixed value, and layers cleanly on top of a single `target_pose` or an existing pose sequence.
- **Face Motion FX** (`SystmsPoseFaceFX`)
  12 coordinated multi-feature choreography templates that go beyond macro sliders:
  - `eyebrow_wave_wink` — Mexican-wave ripple across both eyebrows with each eye winking shut at its brow trough.
  - `mouth_wave` — traveling sine wave across the lips.
  - `rodent_chew_circle` — puckered orbiting lips with trailing nose twitch.
  - `strong_wink` — unilateral eye squeeze, low brow, lifted nostril, and mouth corner pulled up toward the cheekbone.
  - `soundwave_ripple`, `bass_shockwave`, `audio_eq_face`, `vocal_vibrato_trill` — audio/wave-inspired whole-face and rhythmic patterns.
  - `crossed_eyes_goofy`, `wall_eyed_derp`, `rubber_vortex`, `inhale_squash_pop` — surreal/exaggerated cartoon movements.
  Supports `left_to_right` / `right_to_left` / `center_out` / `outside_in`, `loop` / `ping_pong` / `once` / `driver_phase`, BPM lock, curve-driven `amplitude`/`secondary`, and outputs a `prompt_hint` string you can append to your video model prompt.

### Motion (`SYSTMS-POSE/Motion`)

- **Attach Head Motion** (`SystmsPoseAttachHead`)
  Applies 3D skull-pivot head rotation (`yaw`, `pitch`, `roll`), translation, and foreshortening-compensated scale from a driving pose video (`Sapiens2` or `OpenPose`/`DWPose`), a single music/beat `groove_driver` (`nod_and_sway`, `bipolar_swing`, `bipolar_alternate`), or explicit degree curves. Optionally accepts a `depth_map` (`IMAGE` from Depth Anything, MoGe-2, or Sapiens2) for subject-specific 3D relief and mirrors visible ears in 3D so occluded ears emerge during head turns.

### Drivers (`SYSTMS-POSE/Drivers`)

- **Music Band Drivers** (`SystmsPoseMusicBands`)
  Splits an `AUDIO` clip into 6 real-time-locked `FLOAT` curves (`kick_sub`, `bass`, `vocals_mid`, `snare_crack`, `hihat_air`, `beat_pulse`) with an on-node multi-lane plot. Defaults to `peak_on_beat` (ramps up *before* each hit so poses peak on the beat) with a `+1.0` frame visual lead to compensate for audiovisual latency and video VAE smoothing.
- **Curve Shaper** (`SystmsPoseCurveShaper`)
  Drop-in curve tweaker placed between any driver and target input. Supports per-feature strength scaling (up to `±60` for driving head-rotation degrees directly), `invert` (`1 - x`), `drop_pulse` (fires on falling edges), and beat-alternating bipolar modes (`bipolar_alternate`, `bipolar_swing`, `bipolar_centered`, `bipolar_random`) so gaze, mouth shift, and head rotation move on both sides of zero. Outputs both the shaped `curve` and an `inverted` companion curve.

### Render (`SYSTMS-POSE/Render`)

- **Draw Sapiens2 Pose** (`SystmsPoseDrawSapiens2`)
  Renders `raw_308` pose sequences to Sapiens2 coloured dots on pure black (`pose_image`), plus a lazy `preview_overlay` composited over `preview_bg` for checking alignment.

---

## Example Workflows

Ready-to-drop workflows live in [`examples/workflows/`](examples/workflows/):

| Workflow | Description | Models Needed |
|---|---|---|
| [`01_pose_only_keypose_morph.json`](examples/workflows/01_pose_only_keypose_morph.json) | Multi-image expression morph with retargeting & easing (pose video only) | Sapiens2 Pose |
| [`02_pose_only_music_rig_and_3d_head.json`](examples/workflows/02_pose_only_music_rig_and_3d_head.json) | Audio-reactive facial rig + Curve Shaper + 3D head groove with muxed audio (pose video only) | Sapiens2 Pose |
| [`03_pose_only_face_fx_templates.json`](examples/workflows/03_pose_only_face_fx_templates.json) | 12 multi-feature motion FX templates + `prompt_hint` preview (pose video only) | Sapiens2 Pose |
| [`04_wan22_fun_vace_face_pose.json`](examples/workflows/04_wan22_fun_vace_face_pose.json) | Full portrait-to-video pipeline using native **Wan 2.2 Fun VACE** (FP8 + 4-step LightX2V, 512×704, tiled VAE) | Sapiens2 + Wan 2.2 VACE-Fun A14B |
| [`05_ltx25_ic_lora_face_pose.json`](examples/workflows/05_ltx25_ic_lora_face_pose.json) | Single-stage distilled **LTX 2.5** + Union Control IC-LoRA (INT8 weights, 512×704, 65f @ 24fps) | Sapiens2 + LTX 2.5 + Union Control IC-LoRA |
| [`06_minimax_h3_fun_controlnet_pose.json`](examples/workflows/06_minimax_h3_fun_controlnet_pose.json) | Native **MiniMax H3** Ref2V + Fun ControlNet-Union (INT8 + 4-step Turbo, 576×768, 73f @ 24fps) | Sapiens2 + MiniMax H3 + Fun ControlNet-Union |

Each generative workflow includes a note with direct model links and lower-VRAM alternatives (e.g. GGUF / disabling optional stages).

---

## Tips

- **Chaining:** All pose nodes pass standard Sapiens2 `POSE_KEYPOINT` (`raw_308`), so you can stack them in any order — e.g. `Face Keypose Morph -> Face Motion FX -> Face Feature Rig -> Attach Head Motion -> Draw Sapiens2 Pose`.
- **Prompting:** Generic prompts usually work well with Wan 2.2 Fun VACE / Fun Control since the dots drive the geometry, but for skin-deformation cues that aren't purely landmark positions (like bunched cheekbones on `strong_wink`, heavy wrinkles, or sticking the tongue out), appending `Face Motion FX`'s `prompt_hint` helps noticeably.
- **Beat sync:** If audio-driven hits still feel a touch late in a video model with heavy temporal compression, nudge `lead_frames` on `Music Band Drivers` up to `1.5–2.0`.

---

## Testing

```bash
python -m unittest discover -s tests -v
```

## License

MIT — [SYSTMS](https://github.com/systms-ai)
