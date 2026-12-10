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

SAMPLE_RATE = 24000

SCENES = [
    {
        "id": "parallel_hook",
        "text": "AI doesn't read your prompt word by word. It slams every word into a 3D machine at once.",
        "chunks": [
            (0.00, 0.25, "NOT WORD BY WORD"),
            (0.25, 0.52, "IT SLAMS"),
            (0.52, 0.78, "EVERY TOKEN IN"),
            (0.78, 1.00, "AT ONCE"),
        ],
    },
    {
        "id": "embeddings",
        "text": "First, each word expands into a tall vector stack, packing its hidden meanings into numbers.",
        "chunks": [
            (0.00, 0.26, "EACH WORD BECOMES"),
            (0.26, 0.54, "A VECTOR STACK"),
            (0.54, 0.78, "PACKING MEANING"),
            (0.78, 1.00, "INTO NUMBERS"),
        ],
    },
    {
        "id": "attention",
        "text": "Next comes self-attention. Every token fires query lasers at every other token to see who matters.",
        "chunks": [
            (0.00, 0.28, "SELF-ATTENTION"),
            (0.28, 0.56, "FIRES QUERY LASERS"),
            (0.56, 0.80, "AT EVERY TOKEN"),
            (0.80, 1.00, "TO FIND CONTEXT"),
        ],
    },
    {
        "id": "context_mix",
        "text": "Those bright scores fuse river and steep straight into bank, locking onto water, not money.",
        "chunks": [
            (0.00, 0.30, "SCORES FUSE"),
            (0.30, 0.60, "RIVER + STEEP INTO BANK"),
            (0.60, 0.82, "LOCKING ONTO WATER"),
            (0.82, 1.00, "NOT MONEY"),
        ],
    },
    {
        "id": "logits_output",
        "text": "Finally, it scores thousands of next words, and fires out the single highest bar.",
        "chunks": [
            (0.00, 0.34, "SCORES THOUSANDS"),
            (0.34, 0.68, "OF NEXT WORDS"),
            (0.68, 1.00, "HIGHEST BAR WINS"),
        ],
    },
]


def synth_snap(freq: float = 1100.0) -> np.ndarray:
    n = int(0.18 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    tone = (
        0.5 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 32.0)
        + 0.35 * np.sin(2 * np.pi * (freq * 1.9) * t) * np.exp(-t * 48.0)
        + 0.35 * np.sin(2 * np.pi * 110.0 * t) * np.exp(-t * 24.0)
    )
    return tone.astype(np.float32) * 0.65


def synth_slam() -> np.ndarray:
    n = int(0.42 * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    sub = np.sin(2 * np.pi * (140 * np.exp(-t * 7.0) + 42) * t) * np.exp(-t * 8.0)
    rng = np.random.default_rng(11)
    burst = rng.normal(0, 0.35, n).astype(np.float32) * np.exp(-t * 25.0)
    shimmer = np.sin(2 * np.pi * 660 * t) * np.exp(-t * 10.0) * 0.25
    return (sub * 0.75 + burst + shimmer).astype(np.float32) * 0.75


def synth_whoosh(dur: float = 0.42, f0: float = 220, f1: float = 950) -> np.ndarray:
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    rng = np.random.default_rng(33)
    noise = rng.normal(0, 1, n).astype(np.float32)
    sos = signal.butter(3, [f0, f1], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    flt = signal.sosfilt(sos, noise).astype(np.float32)
    win = np.sin(np.pi * t / dur).astype(np.float32) ** 1.5
    return flt * win * 0.32


def synth_chord_rise(dur: float = 0.75) -> np.ndarray:
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.9
    freqs = [261.6, 329.6, 392.0, 523.2]
    sig = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    return (sig * env * 0.30).astype(np.float32)


def synth_laser_sweep(dur: float = 0.55) -> np.ndarray:
    n = int(dur * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    f = 420.0 + 780.0 * (t / dur)
    phase = 2 * np.pi * np.cumsum(f) / SAMPLE_RATE
    env = np.sin(np.pi * t / dur)
    return (np.sin(phase) * env * 0.28).astype(np.float32)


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
    print(f"Synthesizing Transformer narration with voice={voice}, speed={args.speed}")

    gap = np.zeros(int(0.10 * SAMPLE_RATE), dtype=np.float32)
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

    tail_s = 0.55
    voice_parts.append(np.zeros(int(tail_s * SAMPLE_RATE), dtype=np.float32))
    timeline[-1]["end"] = round(timeline[-1]["end"] + tail_s, 4)
    timeline[-1]["dur"] = round(timeline[-1]["dur"] + tail_s, 4)
    total_dur = cur_t + tail_s

    voice_track = np.concatenate(voice_parts)
    voice_track *= 0.88 / (np.max(np.abs(voice_track)) + 1e-6)

    sfx_track = np.zeros_like(voice_track)
    t0, d0 = timeline[0]["start"], timeline[0]["dur"]
    t1, d1 = timeline[1]["start"], timeline[1]["dur"]
    t2, d2 = timeline[2]["start"], timeline[2]["dur"]
    t3, d3 = timeline[3]["start"], timeline[3]["dur"]
    t4, d4 = timeline[4]["start"], timeline[4]["dur"]

    # Hook: 2 word ticks then 5-token parallel slam
    add_sfx(sfx_track, synth_snap(720), t0 + 0.15, 0.55)
    add_sfx(sfx_track, synth_snap(720), t0 + 0.65, 0.55)
    add_sfx(sfx_track, synth_slam(), t0 + d0 * 0.55, 0.85)

    # Embeddings: whoosh + rising vector chord
    add_sfx(sfx_track, synth_whoosh(), t1, 0.65)
    add_sfx(sfx_track, synth_chord_rise(0.9), t1 + d1 * 0.25, 0.70)

    # Attention: laser sweep + matrix piston snaps
    add_sfx(sfx_track, synth_laser_sweep(0.65), t2 + d2 * 0.25, 0.75)
    add_sfx(sfx_track, synth_snap(1350), t2 + d2 * 0.55, 0.60)
    add_sfx(sfx_track, synth_snap(1550), t2 + d2 * 0.72, 0.60)

    # Context mix: energy surge + cutaway sweep
    add_sfx(sfx_track, synth_whoosh(0.5, 280, 1200), t3, 0.65)
    add_sfx(sfx_track, synth_chord_rise(0.8), t3 + d3 * 0.35, 0.65)

    # Logits: ascending cascade + final winner slam
    add_sfx(sfx_track, synth_whoosh(0.45, 200, 900), t4, 0.65)
    add_sfx(sfx_track, synth_snap(980), t4 + d4 * 0.28, 0.55)
    add_sfx(sfx_track, synth_snap(1240), t4 + d4 * 0.48, 0.60)
    add_sfx(sfx_track, synth_slam(), t4 + d4 * 0.68, 0.80)

    mixed = np.clip(voice_track + sfx_track * 0.42, -0.98, 0.98)
    wav_path = OUTPUT_DIR / "transformer_audio.wav"
    sf.write(str(wav_path), mixed, SAMPLE_RATE)

    meta = {
        "duration": round(total_dur, 4),
        "voice": voice,
        "scenes": timeline,
    }
    meta_path = OUTPUT_DIR / "transformer_timeline.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {wav_path} ({total_dur:.2f}s) and {meta_path}")


if __name__ == "__main__":
    main()
