# Sculta Shorts — 3D Tech & Engineering YouTube Shorts Pipeline

Generate **1080×1920, 60 fps** Zack D. Films–style 3D explainer YouTube Shorts built from accurate, watertight **Sculta** CAD models, rendered in **Three.js (WebGL)**, narrated with **Kokoro ONNX TTS**, and streamed straight into **FFmpeg** with zero intermediate frame files on disk.

See [`SKILL.md`](SKILL.md) for the reusable AI Agent Skill instructions.

---

## Demo: Mechanical Keyboard Switch & Contact Bounce (60 fps)

Continuous optical zoom-in inside a unified 3-switch + `5ms` debounce MCU PCB assembly built from watertight Sculta CAD parts (`keycap`, translucent `top_housing`, MX `+` `stem`, helical `spring`, flexing phosphor-bronze `leaf_flex` & `leaf_fixed`, `pcb_board`, and `mcu_chip`):

<table>
  <tr>
    <td align="center"><img src="assets/switch_01_press.jpg" width="175" alt="1. Keypress & Exploded Housing" /><br /><sub><b>1. Keypress &amp; Housing Reveal</b></sub></td>
    <td align="center"><img src="assets/switch_02_stem.jpg" width="175" alt="2. Cutaway Stem & Spring" /><br /><sub><b>2. Cutaway Stem &amp; Spring</b></sub></td>
    <td align="center"><img src="assets/switch_03_bounce.jpg" width="175" alt="3. Macro 4x Contact Bounce" /><br /><sub><b>3. Macro 4× Contact Bounce</b></sub></td>
    <td align="center"><img src="assets/switch_04_debounce.jpg" width="175" alt="4. 5ms MCU Debounce" /><br /><sub><b>4. 5ms MCU Debounce</b></sub></td>
    <td align="center"><img src="assets/switch_05_typing.jpg" width="175" alt="5. 3-Switch Typing Finale" /><br /><sub><b>5. 3-Switch Typing Finale</b></sub></td>
  </tr>
</table>

---

## Included Examples

- **Mechanical Keyboard Switch & Contact Bounce** (`prep_switch_audio.py`, `switch_scene.html`)
  - Unified 3-switch + `5ms` debounce MCU PCB assembly with continuous optical zoom-in from outer keycap → cutaway MX stem & helical spring → ultra-macro 4× copper contact bounce → PCB trace → pull-out typing cluster.
- **AI Transformer 3D Attention Machine** (`prep_transformer_v2.py`, `transformer_v2_scene.html`, plus v1 `prep_transformer_audio.py` / `transformer_scene.html`)
  - Multi-location 3D explanation across chute bottleneck, 3D semantic vector space, self-attention gyroscope ring, neural core cutaway, and output logit arena.
- **2:1 Meshing Spur Gears** (`prep_audio.py`, `scene.html`, `generate_short.py`)
  - Collision jam demo, involute pitch circles, exploded assembly + 6-hole laser punch, live core cutaway, and 2:1 hero mesh.

---

## Prerequisites

1. **Node.js `>= 18`** and **Sculta (`sculta-3d`)**:
   ```bash
   npm install -g sculta-3d
   npm install
   ```
2. **Python `>= 3.10`** with `kokoro-onnx`, `soundfile`, `numpy`, `scipy`, `pillow`:
   ```bash
   pip install kokoro-onnx soundfile numpy scipy pillow
   ```
3. **FFmpeg** on `PATH` and **Google Chrome** (used by `puppeteer-core` in `render_cinematic.mjs`).
4. **Kokoro v1.0 ONNX Models** placed in `models/`:
   - `models/kokoro-v1.0.onnx`
   - `models/voices-v1.0.bin`
   Download from [thewh1teagle/kokoro-onnx releases (`model-files-v1.0`)](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0).

---

## Quickstart

```bash
# 1. Export the Sculta CAD .glb (or use Sculta MCP / CLI)
#    e.g., output/switch.glb

# 2. Generate Kokoro TTS narration + SFX + timeline
python prep_switch_audio.py

# 3. Render 5 fast preview frames first
node render_cinematic.mjs --scene switch_scene.html --timeline output/switch_timeline.json --audio output/switch_audio.wav --out output/switch_short.mp4 --preview

# 4. Stream full 60 fps MP4 directly to FFmpeg
node render_cinematic.mjs --fps 60 --scene switch_scene.html --timeline output/switch_timeline.json --audio output/switch_audio.wav --out output/switch_short.mp4
```

*(Note: On Linux/macOS without Windows MediaFoundation, replace `h264_mf` in `render_cinematic.mjs` with `libx264`.)*
