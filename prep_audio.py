import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from scipy import signal

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"

FPS = 30
SAMPLE_RATE = 24000

SCENES = [
    {
        "id": "jam_hook",
        "text": "If two gears aren't spaced to the exact millimeter, they'll shred each other in seconds.",
        "chunks": [
            (0.00, 0.30, "SPACED TO THE"),
            (0.30, 0.56, "EXACT MILLIMETER"),
            (0.56, 0.80, "THEY'LL SHRED"),
            (0.80, 1.00, "IN SECONDS"),
        ],
    },
    {
        "id": "involute",
        "text": "Instead of grinding flat edges, real gears use an involute curve, so the teeth smoothly roll across each other.",
        "chunks": [
            (0.00, 0.28, "NOT FLAT EDGES"),
            (0.28, 0.54, "AN INVOLUTE CURVE"),
            (0.54, 0.78, "TEETH SMOOTHLY"),
            (0.78, 1.00, "ROLL TOGETHER"),
        ],
    },
    {
        "id": "build_cut",
        "text": "Start with a twelve-tooth steel pinion, drop in a twenty-four-tooth brass wheel, and punch six holes to cut weight.",
        "chunks": [
            (0.00, 0.30, "12-TOOTH STEEL PINION"),
            (0.30, 0.62, "24-TOOTH BRASS WHEEL"),
            (0.62, 1.00, "PUNCH 6 HOLES"),
        ],
    },
    {
        "id": "cutaway",
        "text": "Offset one gear by half a tooth pitch, slice through the core, and every tooth clears by seventy microns.",
        "chunks": [
            (0.00, 0.34, "HALF TOOTH OFFSET"),
            (0.34, 0.66, "SLICE THE CORE"),
            (0.66, 1.00, "70 MICRONS CLEAR"),
        ],
    },
    {
        "id": "finale",
        "text": "That locks in a two-to-one ratio. Double the speed in, double the torque out.",
        "chunks": [
            (0.00, 0.38, "EXACT 2:1 RATIO"),
            (0.38, 0.70, "2X SPEED IN"),
            (0.70, 1.00, "2X TORQUE OUT"),
        ],
    },
]


def env_perc(n: int, attack_s: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(n, dtype=np.float32) / sr
    atk = max(1, int(attack_s * sr))
    env = np.exp(-t * 14.0)
    env[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
    return env


def synth_snap(sr: int = SAMPLE_RATE) -> np.ndarray:
    dur = 0.16
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    tone = (
        0.55 * np.sin(2 * np.pi * 1150 * t) * np.exp(-t * 38.0)
        + 0.35 * np.sin(2 * np.pi * 2400 * t) * np.exp(-t * 55.0)
        + 0.25 * np.sin(2 * np.pi * 160 * t) * np.exp(-t * 28.0)
    )
    rng = np.random.default_rng(7)
    click = rng.normal(0, 0.25, n).astype(np.float32) * np.exp(-t * 90.0)
    return (tone + click) * 0.6


def synth_whoosh(dur: float = 0.45, f0: float = 180, f1: float = 750, sr: int = SAMPLE_RATE) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 1, n).astype(np.float32)
    sos = signal.butter(3, [f0, f1], btype="bandpass", fs=sr, output="sos")
    filtered = signal.sosfilt(sos, noise).astype(np.float32)
    win = np.sin(np.pi * t / dur).astype(np.float32) ** 1.6
    return filtered * win * 0.35


def synth_jam_grind(dur: float = 1.4, sr: int = SAMPLE_RATE) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    # Metallic grating rumble + impact thud
    saw = signal.sawtooth(2 * np.pi * 78.0 * t).astype(np.float32)
    mod = 0.5 + 0.5 * np.sin(2 * np.pi * 18.0 * t)
    rng = np.random.default_rng(99)
    grit = rng.normal(0, 0.4, n).astype(np.float32)
    sos = signal.butter(2, [90, 900], btype="bandpass", fs=sr, output="sos")
    grit_f = signal.sosfilt(sos, grit).astype(np.float32)
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.7
    return (saw * 0.22 * mod + grit_f * 0.45) * env * 0.55


def synth_laser_punch(dur: float = 0.55, sr: int = SAMPLE_RATE) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    freq = 920.0 * np.exp(-t * 3.8) + 140.0
    phase = 2 * np.pi * np.cumsum(freq) / sr
    sweep = np.sin(phase).astype(np.float32) * np.exp(-t * 4.5)
    thump = np.sin(2 * np.pi * 95.0 * t).astype(np.float32) * np.exp(-t * 14.0)
    return (sweep * 0.45 + thump * 0.5) * 0.55


def synth_gear_hum(dur: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    base = 0.4 * np.sin(2 * np.pi * 110.0 * t) + 0.2 * np.sin(2 * np.pi * 220.0 * t)
    pulse = 0.5 + 0.5 * np.sin(2 * np.pi * 16.0 * t)
    env = np.minimum(1.0, t / 0.35) * np.minimum(1.0, (dur - t) / 0.4)
    return (base * pulse * env * 0.14).astype(np.float32)


def add_sfx(track: np.ndarray, sfx: np.ndarray, t_sec: float, gain: float = 1.0) -> None:
    idx = int(t_sec * SAMPLE_RATE)
    if idx < 0 or idx >= len(track):
        return
    end = min(len(track), idx + len(sfx))
    track[idx:end] += sfx[: end - idx] * gain


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="am_adam")
    parser.add_argument("--speed", type=float, default=1.12)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    kokoro = Kokoro(str(MODELS_DIR / "kokoro-v1.0.onnx"), str(MODELS_DIR / "voices-v1.0.bin"))
    voices = kokoro.get_voices()
    voice = args.voice if args.voice in voices else "am_michael"
    print(f"Synthesizing Kokoro narration with voice={voice}, speed={args.speed}")

    gap_samples = int(0.10 * SAMPLE_RATE)
    gap = np.zeros(gap_samples, dtype=np.float32)

    voice_parts = []
    timeline = []
    cur_t = 0.0

    for sc in SCENES:
        samples, sr = kokoro.create(sc["text"], voice=voice, speed=args.speed, lang="en-us")
        assert sr == SAMPLE_RATE
        samples = np.asarray(samples, dtype=np.float32)
        speech_dur = len(samples) / sr
        seg = np.concatenate([samples, gap])
        seg_dur = len(seg) / sr
        voice_parts.append(seg)
        timeline.append(
            {
                "id": sc["id"],
                "start": round(cur_t, 4),
                "end": round(cur_t + seg_dur, 4),
                "speech_dur": round(speech_dur, 4),
                "dur": round(seg_dur, 4),
                "chunks": sc["chunks"],
            }
        )
        print(f"  {sc['id']}: {cur_t:.2f}s -> {cur_t + seg_dur:.2f}s ({seg_dur:.2f}s)")
        cur_t += seg_dur

    tail_s = 0.6
    voice_parts.append(np.zeros(int(tail_s * SAMPLE_RATE), dtype=np.float32))
    timeline[-1]["end"] = round(timeline[-1]["end"] + tail_s, 4)
    timeline[-1]["dur"] = round(timeline[-1]["dur"] + tail_s, 4)
    total_dur = cur_t + tail_s

    voice_track = np.concatenate(voice_parts)
    # Normalize voice cleanly
    peak = np.max(np.abs(voice_track)) + 1e-6
    voice_track = voice_track * (0.88 / peak)

    sfx_track = np.zeros_like(voice_track)
    t_hook = timeline[0]["start"]
    d_hook = timeline[0]["dur"]
    t_inv = timeline[1]["start"]
    t_bld = timeline[2]["start"]
    d_bld = timeline[2]["dur"]
    t_cut = timeline[3]["start"]
    t_fin = timeline[4]["start"]
    d_fin = timeline[4]["dur"]

    # Hook: jam buzz then clean snap
    add_sfx(sfx_track, synth_jam_grind(min(1.5, d_hook * 0.48)), t_hook + 0.18, gain=0.65)
    add_sfx(sfx_track, synth_snap(), t_hook + d_hook * 0.52, gain=0.75)

    # Transitions + build snaps + laser punch
    add_sfx(sfx_track, synth_whoosh(0.40, 200, 900), t_inv, gain=0.65)
    add_sfx(sfx_track, synth_whoosh(0.40, 180, 750), t_bld, gain=0.60)
    add_sfx(sfx_track, synth_snap(), t_bld + d_bld * 0.15, gain=0.70)  # pinion drop
    add_sfx(sfx_track, synth_snap(), t_bld + d_bld * 0.42, gain=0.70)  # wheel drop
    add_sfx(sfx_track, synth_laser_punch(0.55), t_bld + d_bld * 0.64, gain=0.75)  # 6-hole punch
    add_sfx(sfx_track, synth_snap(), t_bld + d_bld * 0.85, gain=0.55)  # bolts seat

    add_sfx(sfx_track, synth_whoosh(0.45, 300, 1100), t_cut, gain=0.60)
    add_sfx(sfx_track, synth_snap(), t_fin, gain=0.65)
    add_sfx(sfx_track, synth_gear_hum(d_fin), t_fin, gain=0.65)

    mixed = np.clip(voice_track + sfx_track * 0.42, -0.98, 0.98)
    wav_path = OUTPUT_DIR / "zack_audio.wav"
    sf.write(str(wav_path), mixed, SAMPLE_RATE)

    total_frames = int(round(total_dur * FPS))
    meta = {
        "fps": FPS,
        "duration": round(total_dur, 4),
        "total_frames": total_frames,
        "voice": voice,
        "scenes": timeline,
    }
    meta_path = OUTPUT_DIR / "zack_timeline.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {wav_path} ({total_dur:.2f}s, {total_frames} frames) and {meta_path}")


if __name__ == "__main__":
    main()
