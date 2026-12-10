---
name: shortglb
description: >-
  Generate Zack D. Films-style 1080x1920 60fps 3D explainer YouTube Shorts using
  Sculta CAD geometry (.glb), Three.js WebGL GPU rendering on pure #000000 black,
  Kokoro ONNX TTS voiceover + procedural SFX, and zero-disk FFmpeg streaming.
  Use when the user asks to create 3D tech, AI, coding, or mechanical engineering
  YouTube Shorts with accurate 3D models, zoom-in cutaways, and voiceover.
---

# shortglb — 3D Explainer Shorts Skill

Build full-screen **1080×1920 (9:16), 60 fps** 3D explainer Shorts from watertight **Sculta** CAD parts, rendered in **Three.js** via headless Chrome and streamed directly into **FFmpeg** with **Kokoro ONNX** narration and procedural sound effects.

---

## Core Architecture

1. **Watertight 3D CAD Parts (`sculta`)**
   - Model every mechanical, hardware, or conceptual component in `units("mm")` using Sculta (`gear`, `thread`, `loft`, `shell`, `bevel`, `cut`/`add`, `text3d`).
   - Verify `WT=ok NM=0` with `strict: true` and export as a multi-node `.glb` (`--scene` / `scene: true`).
   - Keep individual moving parts centered cleanly or positioned for articulation (springs, hinged contacts, rotating gears, stacked vector layers).

2. **Voiceover & Procedural SFX (`kokoro-onnx` + `scipy`)**
   - Generate tight, curiosity-driven 5-beat scripts (25–35 s total, `0.08–0.10 s` inter-beat gaps) using `kokoro-onnx` (`am_fenrir` or `am_adam` at `1.12–1.15×`).
   - Synthesize synchronized mechanical/sci-fi SFX (impacts, *thock* keypresses, bounce pings, whooshes, sweeps) with `numpy` + `scipy.signal` and mix under voiceover (`~0.44` SFX gain).
   - Export `<name>_audio.wav` and `<name>_timeline.json` with exact per-scene start/end/speech durations and 1–3 word kinetic caption chunks.

3. **Unified 3D Scene & Optical Zoom Transitions (`Three.js` + `RoomEnvironment`)**
   - Use a pure `#000000` black void (`scene.background = 0x000000`) with subtle floating dust motes.
   - Prefer **one unified 3D assembly** with **continuous optical zoom-in / dive-down / pull-out** camera choreography (e.g., outer keycap → cutaway stem/spring → ultra-macro contact crosspoints → copper PCB trace → `5ms` debounce MCU → pull-out 3-switch cluster) rather than jumping to disconnected copies.
   - Use realistic hardware PBR tuning:
     - Avoid washed-out self-emission on plastics; use real roughness/metalness (`metalness: 0.04–0.12`, `roughness: 0.30–0.62`) and real metals (`metalness: 0.92–0.96`, `roughness: 0.18–0.24`).
     - Keep `RoomEnvironment` moderate (`environmentIntensity: 0.65`, `toneMappingExposure: 1.02`) and enable `2048×2048` directional shadows with `shadow.normalBias = 0.08` to avoid shadow acne.
   - Render kinetic scale-pop captions on the 2D compositing canvas (`1080×1920`, bold stroke + color highlights, no top overlay pills).

4. **Preview-First Gate & Zero-Disk 60 fps Streaming (`render_cinematic.mjs`)**
   - Always run `--preview` first (~4–6 s) to capture 5 representative frames across all scenes and visually inspect them before full rendering:
     ```bash
     node render_cinematic.mjs \
       --scene switch_scene.html \
       --timeline output/switch_timeline.json \
       --audio output/switch_audio.wav \
       --out output/switch_short.mp4 \
       --preview
     ```
   - After verification/approval, stream all 60 fps frames directly from Chrome's `<canvas>` via `POST /frame` into `ffmpeg` `image2pipe` (`-c:v h264_mf` on Windows or `libx264` on Linux/macOS):
     ```bash
     node render_cinematic.mjs \
       --fps 60 \
       --scene switch_scene.html \
       --timeline output/switch_timeline.json \
       --audio output/switch_audio.wav \
       --out output/switch_short.mp4
     ```
