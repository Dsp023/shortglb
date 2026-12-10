import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
FRAMES_RAW_DIR = ROOT / "frames" / "raw"
FRAMES_COMP_DIR = ROOT / "frames" / "comp"
OUTPUT_DIR = ROOT / "output"

WIDTH = 1080
HEIGHT = 1920
FPS = 30

COMMON_HEADER = """units("mm")
m = 2.0
z1 = 12
z2 = 24
h = 8.0
cd = m * (z1 + z2) / 2
def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]
"""

BEATS = [
    {
        "id": "hook",
        "step_label": "1 / 5  OVERVIEW",
        "step_idx": 0,
        "text": "How do you build mathematically accurate meshing gears in pure code, with zero Blender?",
        "code": [
            'units("mm"); m = 2.0; z1 = 12; z2 = 24',
            "cd = m * (z1 + z2) / 2  # 36.0 mm",
        ],
        "telemetry": "RATIO 2:1  |  MODULE 2.0mm  |  WT=ok",
        "view": "top",
    },
    {
        "id": "pinion",
        "step_label": "2 / 5  12T PINION",
        "step_idx": 1,
        "text": "Meet Sculta. Start with a two-millimeter module, and generate a twelve-tooth steel pinion with a three-millimeter bore.",
        "code": [
            "pinion = gear(12, module=2.0, h=8.0, bore=3.0)",
            '  | mat("steel", metallic=0.9, roughness=0.24)',
        ],
        "telemetry": "12 TEETH  |  PITCH DIA 24.0mm  |  BORE 3mm",
        "view": "iso",
    },
    {
        "id": "wheel",
        "step_label": "3 / 5  24T WHEEL",
        "step_idx": 2,
        "text": "Next, build a twenty-four-tooth brass wheel, and batch-cut six radial weight-reduction holes in a single pipe.",
        "code": [
            "wheel = gear(24, module=2.0, h=8.0, bore=4.0)",
            "  | cut(cyl(2.8, 12), at=ring(6, 13.5, 4.0))",
        ],
        "telemetry": "24 TEETH  |  PITCH DIA 48.0mm  |  6x RADIAL CUT",
        "view": "iso",
    },
    {
        "id": "verify",
        "step_label": "4 / 5  VERIFY & MESH",
        "step_idx": 3,
        "text": "Position it at the exact thirty-six millimeter center distance, rotate half a tooth pitch, and verify watertightness and clearance.",
        "code": [
            "wheel | rot(0, 0, 180 / 24) | move(36.0, 0, 0)",
            "clearance(pinion, wheel)  # CLEAR: 0.071 mm",
        ],
        "telemetry": "QUAD VIEW  |  WT=ok NM=0  |  CLEAR=0.071mm",
        "view": "quad",
    },
    {
        "id": "finale",
        "step_label": "5 / 5  READY TO EXPORT",
        "step_idx": 4,
        "text": "Two-to-one gear ratio, zero tooth collisions, ready for glTF, STEP, or 3D printing in milliseconds.",
        "code": [
            "sculta eval --strict --scene --out gears.glb",
            "exports: .glb  .step  .3mf  .stl  .svg  .png",
        ],
        "telemetry": "2:1 SYNC MESH  |  WATERTIGHT B-REP  |  0ms GPU",
        "view": "iso",
    },
]


def make_sculta_code(beat_id: str, progress: float) -> str:
    theta = progress * 120.0
    if beat_id in ("hook", "verify", "finale"):
        if beat_id == "hook":
            theta = progress * 150.0
        elif beat_id == "verify":
            theta = progress * 30.0
        else:
            theta = progress * 180.0
        return (
            COMMON_HEADER
            + f"""theta = {theta:.3f}
base = box(92, 62, 5, at=(cd / 2, 0, -2.5))
  | bevel(vertical, 4, segs=3)
  | cut(cyl(2.0, 10), at=[(-24, -23, -2.5), (-24, 23, -2.5), (cd + 24, -23, -2.5), (cd + 24, 23, -2.5)])
  | mat("anodized_slate", color=(0.16, 0.20, 0.26), metallic=0.75, roughness=0.4)
shaft1 = cyl(2.85, 11, z0=0) | mat("chrome", color=(0.82, 0.85, 0.90), metallic=0.95, roughness=0.18)
shaft2 = cyl(3.85, 11, z0=0, at=(cd, 0, 0)) | mat("chrome", color=(0.82, 0.85, 0.90), metallic=0.95, roughness=0.18)
_hole = cyl(2.8, h + 4)
pinion = gear(z1, module=m, h=h, bore=3.0, z0=0.5)
  | rot(0, 0, theta)
  | mat("steel", color=(0.56, 0.68, 0.84), metallic=0.9, roughness=0.24)
wheel = gear(z2, module=m, h=h, bore=4.0, z0=0.5)
  | cut(_hole, at=ring(6, 13.5, 0.5 + h / 2))
  | rot(0, 0, (180 / z2) - theta * (z1 / z2))
  | move(cd, 0, 0)
  | mat("brass", color=(0.86, 0.68, 0.28), metallic=0.88, roughness=0.26)
"""
        )
    if beat_id == "pinion":
        return (
            COMMON_HEADER
            + f"""theta = {progress * 150.0:.3f}
pinion = gear(z1, module=m, h=h, bore=3.0, z0=0)
  | rot(0, 0, theta)
  | mat("steel", color=(0.56, 0.68, 0.84), metallic=0.9, roughness=0.24)
"""
        )
    if beat_id == "wheel":
        if progress < 0.42:
            return (
                COMMON_HEADER
                + f"""theta = {progress * 120.0:.3f}
wheel = gear(z2, module=m, h=h, bore=4.0, z0=0)
  | rot(0, 0, theta)
  | mat("brass", color=(0.86, 0.68, 0.28), metallic=0.88, roughness=0.26)
"""
            )
        return (
            COMMON_HEADER
            + f"""theta = {progress * 120.0:.3f}
_hole = cyl(2.8, h + 4)
wheel = gear(z2, module=m, h=h, bore=4.0, z0=0)
  | cut(_hole, at=ring(6, 13.5, h / 2))
  | rot(0, 0, theta)
  | mat("brass", color=(0.86, 0.68, 0.28), metallic=0.88, roughness=0.26)
"""
        )
    raise ValueError(f"Unknown beat: {beat_id}")


def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    font_path = Path("C:/Windows/Fonts") / name
    return ImageFont.truetype(str(font_path), size)


def split_caption_chunks(text: str, words_per_chunk: int = 4) -> list[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), words_per_chunk):
        chunks.append(" ".join(words[i : i + words_per_chunk]))
    return chunks


def draw_grid_bg() -> Image.Image:
    bg = Image.new("RGB", (WIDTH, HEIGHT), (11, 16, 23))
    draw = ImageDraw.Draw(bg)
    step = 48
    for x in range(0, WIDTH, step):
        col = (24, 34, 48) if x % (step * 4) == 0 else (16, 23, 33)
        draw.line([(x, 0), (x, HEIGHT)], fill=col, width=1)
    for y in range(0, HEIGHT, step):
        col = (24, 34, 48) if y % (step * 4) == 0 else (16, 23, 33)
        draw.line([(0, y), (WIDTH, y)], fill=col, width=1)
    # Subtle top glow accent line
    draw.rectangle([60, 68, WIDTH - 60, 72], fill=(56, 189, 248))
    return bg


def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    mask = Image.new("L", size, 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([0, 0, size[0], size[1]], radius=radius, fill=255)
    return mask


def composite_frame(
    base_bg: Image.Image,
    raw_png_path: Path,
    beat: dict,
    caption_text: str,
    progress: float,
    fonts: dict,
) -> Image.Image:
    canvas = base_bg.copy()
    draw = ImageDraw.Draw(canvas)

    # Top pill badge
    pill_box = [60, 96, 470, 146]
    draw.rounded_rectangle(pill_box, radius=25, fill=(20, 35, 52), outline=(56, 189, 248), width=2)
    draw.text((86, 108), "SCULTA 3D  •  PURE-RUST CAD", font=fonts["badge"], fill=(125, 211, 252))

    # Step badge on top right
    step_box = [730, 96, 1020, 146]
    draw.rounded_rectangle(step_box, radius=25, fill=(30, 41, 59), outline=(234, 179, 8), width=2)
    draw.text((756, 108), beat["step_label"], font=fonts["badge"], fill=(250, 204, 21))

    # Main title
    draw.text((60, 168), "2:1 Meshing Spur Gears", font=fonts["title"], fill=(248, 250, 252))
    draw.text(
        (60, 240),
        "Zero-Blender Parametric CAD + Watertight Verification",
        font=fonts["subtitle"],
        fill=(148, 163, 184),
    )

    # 5-step progress indicator
    labels = ["Hook", "Pinion", "Wheel", "Verify", "Mesh"]
    px0 = 60
    pw = (WIDTH - 120 - 4 * 12) // 5
    for idx, lbl in enumerate(labels):
        x1 = px0 + idx * (pw + 12)
        x2 = x1 + pw
        active = idx == beat["step_idx"]
        done = idx < beat["step_idx"]
        fill = (56, 189, 248) if active else ((22, 101, 52) if done else (24, 33, 47))
        txt_col = (11, 16, 23) if active else ((187, 247, 208) if done else (148, 163, 184))
        draw.rounded_rectangle([x1, 290, x2, 332], radius=12, fill=fill)
        bbox = draw.textbbox((0, 0), lbl, font=fonts["step"])
        tw = bbox[2] - bbox[0]
        draw.text((x1 + (pw - tw) // 2, 298), lbl, font=fonts["step"], fill=txt_col)

    # 3D Viewport Card (960x960 at x=60, y=360)
    raw_img = Image.open(raw_png_path).convert("RGB").resize((960, 960), Image.Resampling.LANCZOS)
    if beat["view"] != "quad":
        # Clean the tiny corner view label (top-left) with Sculta's studio bg color
        rd = ImageDraw.Draw(raw_img)
        rd.rectangle([0, 0, 72, 40], fill=(240, 242, 245))

    card_x, card_y = 60, 358
    mask = rounded_mask((960, 960), radius=28)
    canvas.paste(raw_img, (card_x, card_y), mask)
    draw.rounded_rectangle(
        [card_x, card_y, card_x + 960, card_y + 960],
        radius=28,
        outline=(56, 189, 248),
        width=3,
    )

    # Telemetry pill overlaid at bottom of 3D viewport card
    draw.rounded_rectangle(
        [card_x + 24, card_y + 894, card_x + 936, card_y + 940],
        radius=14,
        fill=(15, 23, 42),
        outline=(51, 65, 85),
        width=2,
    )
    draw.text((card_x + 44, card_y + 905), beat["telemetry"], font=fonts["mono_sm"], fill=(74, 222, 128))

    # Live Sculta-Pipe code block
    code_y = 1344
    draw.rounded_rectangle(
        [60, code_y, 1020, code_y + 160],
        radius=20,
        fill=(17, 24, 39),
        outline=(51, 65, 85),
        width=2,
    )
    draw.text((88, code_y + 18), "SCULTA-PIPE", font=fonts["badge"], fill=(56, 189, 248))
    draw.text((88, code_y + 58), beat["code"][0], font=fonts["code"], fill=(226, 232, 240))
    draw.text((88, code_y + 104), beat["code"][1], font=fonts["code"], fill=(250, 204, 21))

    # Progress bar under code block
    draw.rounded_rectangle([60, 1522, 1020, 1532], radius=5, fill=(30, 41, 59))
    fill_w = max(16, int(960 * progress))
    draw.rounded_rectangle([60, 1522, 60 + fill_w, 1532], radius=5, fill=(56, 189, 248))

    # Subtitles in safe upper-bottom area (y=1560..1775) with auto-wrap
    if caption_text:
        cap_upper = caption_text.upper()
        words = cap_upper.split()
        lines = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if draw.textbbox((0, 0), cand, font=fonts["caption"])[2] <= 900 or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)

        line_heights = [draw.textbbox((0, 0), ln, font=fonts["caption"])[3] for ln in lines]
        line_widths = [draw.textbbox((0, 0), ln, font=fonts["caption"])[2] for ln in lines]
        gap = 12
        max_w = max(line_widths)
        total_h = sum(line_heights) + gap * (len(lines) - 1)
        box_x1 = (WIDTH - max_w) // 2 - 32
        box_x2 = (WIDTH + max_w) // 2 + 32
        cy = 1650 - total_h // 2
        draw.rounded_rectangle(
            [box_x1, cy - 20, box_x2, cy + total_h + 24],
            radius=22,
            fill=(15, 23, 42),
            outline=(250, 204, 21),
            width=3,
        )
        cur_y = cy
        for ln, lw, lh in zip(lines, line_widths, line_heights):
            lx = (WIDTH - lw) // 2
            draw.text((lx + 3, cur_y + 3), ln, font=fonts["caption"], fill=(0, 0, 0))
            draw.text((lx, cur_y), ln, font=fonts["caption"], fill=(255, 255, 255))
            cur_y += lh + gap

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="am_michael")
    parser.add_argument("--speed", type=float, default=1.08)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_RAW_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_COMP_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "kokoro-v1.0.onnx"
    voices_path = MODELS_DIR / "voices-v1.0.bin"
    if not model_path.exists() or not voices_path.exists():
        raise FileNotFoundError(f"Missing Kokoro models in {MODELS_DIR}")

    print("[1/4] Generating Kokoro TTS narration segments...")
    kokoro = Kokoro(str(model_path), str(voices_path))
    available_voices = kokoro.get_voices()
    voice = args.voice if args.voice in available_voices else available_voices[0]
    print(f"Using Kokoro voice: {voice} (from {len(available_voices)} voices)")

    audio_chunks = []
    beat_schedules = []
    sample_rate = 24000
    gap_samples = int(0.20 * sample_rate)
    gap_audio = np.zeros(gap_samples, dtype=np.float32)

    for beat in BEATS:
        samples, sr = kokoro.create(beat["text"], voice=voice, speed=args.speed, lang="en-us")
        sample_rate = sr
        samples = np.asarray(samples, dtype=np.float32)
        seg_audio = np.concatenate([samples, gap_audio])
        dur_sec = len(seg_audio) / sr
        n_frames = max(1, round(dur_sec * FPS))
        audio_chunks.append(seg_audio)
        beat_schedules.append(
            {
                "beat": beat,
                "dur_sec": dur_sec,
                "speech_sec": len(samples) / sr,
                "n_frames": n_frames,
            }
        )
        print(f"  - {beat['id']}: {dur_sec:.2f}s ({n_frames} frames)")

    full_audio = np.concatenate(audio_chunks)
    # Append 0.5s clean tail hold on final frame
    tail_sec = 0.5
    full_audio = np.concatenate([full_audio, np.zeros(int(tail_sec * sample_rate), dtype=np.float32)])
    beat_schedules[-1]["n_frames"] += round(tail_sec * FPS)

    wav_path = OUTPUT_DIR / "narration_kokoro.wav"
    sf.write(str(wav_path), full_audio, sample_rate)
    total_frames = sum(s["n_frames"] for s in beat_schedules)
    print(f"Saved {wav_path} ({len(full_audio)/sample_rate:.2f}s, {total_frames} total frames)")

    print("[2/4] Building Sculta frame manifest & rendering 3D frames...")
    jobs = []
    frame_meta = []
    frame_idx = 0
    for sched in beat_schedules:
        beat = sched["beat"]
        n = sched["n_frames"]
        chunks = split_caption_chunks(beat["text"], words_per_chunk=4)
        speech_frames = max(1, round(sched["speech_sec"] * FPS))
        for local_i in range(n):
            progress = local_i / max(1, n - 1)
            raw_path = FRAMES_RAW_DIR / f"raw_{frame_idx:04d}.png"
            # For static-camera quad verify beat, step smoothly at half rate or every frame (WASM is ~30ms/frame!)
            jobs.append(
                {
                    "code": make_sculta_code(beat["id"], progress),
                    "out": str(raw_path),
                    "size": 960,
                    "view": beat["view"],
                    "scene": True,
                }
            )
            chunk_idx = min(len(chunks) - 1, int((local_i / max(1, speech_frames)) * len(chunks)))
            frame_meta.append(
                {
                    "frame_idx": frame_idx,
                    "raw_path": raw_path,
                    "beat": beat,
                    "caption": chunks[chunk_idx],
                    "progress": progress,
                }
            )
            frame_idx += 1

    manifest_path = ROOT / "frames_manifest.json"
    manifest_path.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")

    t0 = time.time()
    subprocess.run(["node", str(ROOT / "render_frames.mjs"), str(manifest_path)], check=True)
    print(f"Sculta batch render finished in {time.time() - t0:.2f}s")

    print("[3/4] Compositing 1080x1920 vertical frames...")
    fonts = {
        "badge": load_font("seguisb.ttf", 22),
        "title": load_font("seguibl.ttf", 58),
        "subtitle": load_font("seguisb.ttf", 28),
        "step": load_font("seguisb.ttf", 22),
        "mono_sm": load_font("consolab.ttf", 24),
        "code": load_font("consolab.ttf", 30),
        "caption": load_font("seguibl.ttf", 48),
    }
    bg = draw_grid_bg()
    for item in frame_meta:
        comp = composite_frame(
            bg,
            item["raw_path"],
            item["beat"],
            item["caption"],
            item["progress"],
            fonts,
        )
        comp.save(FRAMES_COMP_DIR / f"frame_{item['frame_idx']:04d}.png", compress_level=1)

    print("[4/4] Encoding MP4 YouTube Short with FFmpeg...")
    mp4_path = OUTPUT_DIR / "meshing_gears_short.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(FRAMES_COMP_DIR / "frame_%04d.png"),
            "-i",
            str(wav_path),
            "-c:v",
            "h264_mf",
            "-b:v",
            "8M",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ],
        check=True,
    )
    print(f"DONE! YouTube Short written to: {mp4_path}")


if __name__ == "__main__":
    main()
