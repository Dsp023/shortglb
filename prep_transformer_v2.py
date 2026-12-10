import json
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from scipy import signal

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
SR = 24000

SCENES = [
    {
        "id": "chute_slam",
        "text": "When you type a prompt, AI doesn't read it one word at a time. It blasts every word in together, all at once.",
        "chunks": [
            (0.00, 0.16, "TYPE A PROMPT"),
            (0.16, 0.34, "NOT ONE BY ONE"),
            (0.34, 0.54, "AI BLASTS"),
            (0.54, 0.78, "EVERY WORD IN"),
            (0.78, 1.00, "ALL AT ONCE"),
        ],
    },
    {
        "id": "vector_space",
        "text": "Each word explodes into a 3D coordinate. Similar ideas like river and steep cluster close together, while unrelated ones sit far away.",
        "chunks": [
            (0.00, 0.22, "EACH WORD"),
            (0.22, 0.44, "3D COORDINATE"),
            (0.44, 0.68, "RIVER + STEEP"),
            (0.68, 0.84, "CLUSTER CLOSE"),
            (0.84, 1.00, "MONEY FAR AWAY"),
        ],
    },
    {
        "id": "attention_ring",
        "text": "Inside the attention core, every word fires beams across the ring. Bank locks hardest onto river and steep.",
        "chunks": [
            (0.00, 0.24, "ATTENTION CORE"),
            (0.24, 0.48, "FIRES BEAMS"),
            (0.48, 0.72, "BANK LOCKS ON"),
            (0.72, 1.00, "RIVER & STEEP"),
        ],
    },
    {
        "id": "neural_cutaway",
        "text": "Those links pulse through the neural core and rewrite the vector, pulling bank straight into water, and away from money.",
        "chunks": [
            (0.00, 0.24, "NEURAL CORE"),
            (0.24, 0.48, "REWRITES VECTOR"),
            (0.48, 0.76, "PULLS BANK"),
            (0.76, 1.00, "INTO WATER"),
        ],
    },
    {
        "id": "logit_arena",
        "text": "Finally, the stack scores thousands of next words, until one winner rockets up and completes your sentence.",
        "chunks": [
            (0.00, 0.28, "SCORES THOUSANDS"),
            (0.28, 0.56, "OF NEXT WORDS"),
            (0.56, 0.78, "ONE WINNER"),
            (0.78, 1.00, "ROCKETS UP"),
        ],
    },
]


def synth_slam() -> np.ndarray:
    n = int(0.48 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sub = np.sin(2 * np.pi * (160 * np.exp(-t * 8.0) + 38) * t) * np.exp(-t * 7.5)
    rng = np.random.default_rng(12)
    snap = rng.normal(0, 0.35, n).astype(np.float32) * np.exp(-t * 28.0)
    return (sub * 0.8 + snap).astype(np.float32) * 0.8


def synth_whoosh(dur: float = 0.48, f0: float = 180, f1: float = 1100) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    rng = np.random.default_rng(77)
    noise = rng.normal(0, 1, n).astype(np.float32)
    sos = signal.butter(3, [f0, f1], btype="bandpass", fs=SR, output="sos")
    flt = signal.sosfilt(sos, noise).astype(np.float32)
    win = np.sin(np.pi * t / dur).astype(np.float32) ** 1.4
    return flt * win * 0.4


def synth_tick(freq: float = 920.0) -> np.ndarray:
    n = int(0.12 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    return (np.sin(2 * np.pi * freq * t) * np.exp(-t * 42.0) * 0.55).astype(np.float32)


def synth_shimmer(dur: float = 0.85) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    env = np.sin(np.pi * t / dur) ** 0.8
    sig = sum(np.sin(2 * np.pi * f * t) for f in (293.66, 369.99, 440.0, 587.33)) / 4.0
    return (sig * env * 0.28).astype(np.float32)


def synth_laser_zap(dur: float = 0.5) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = 350.0 + 950.0 * (t / dur)
    phase = 2 * np.pi * np.cumsum(f) / SR
    return (np.sin(phase) * np.sin(np.pi * t / dur) * 0.30).astype(np.float32)


def add_sfx(track: np.ndarray, sfx: np.ndarray, t_sec: float, gain: float = 1.0) -> None:
    idx = int(t_sec * SR)
    if idx < 0 or idx >= len(track):
        return
    end = min(len(track), idx + len(sfx))
    track[idx:end] += sfx[: end - idx] * gain


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    kokoro = Kokoro(str(MODELS_DIR / "kokoro-v1.0.onnx"), str(MODELS_DIR / "voices-v1.0.bin"))
    voice = "am_fenrir" if "am_fenrir" in kokoro.get_voices() else "am_adam"
    speed = 1.14
    print(f"Synthesizing Transformer v2 narration with voice={voice}, speed={speed}")

    gap = np.zeros(int(0.08 * SR), dtype=np.float32)
    voice_parts = []
    timeline = []
    cur_t = 0.0

    for sc in SCENES:
        samples, sr = kokoro.create(sc["text"], voice=voice, speed=speed, lang="en-us")
        assert sr == SR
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

    tail_s = 0.5
    voice_parts.append(np.zeros(int(tail_s * SR), dtype=np.float32))
    timeline[-1]["end"] = round(timeline[-1]["end"] + tail_s, 4)
    timeline[-1]["dur"] = round(timeline[-1]["dur"] + tail_s, 4)
    total_dur = cur_t + tail_s

    voice_track = np.concatenate(voice_parts)
    voice_track *= 0.88 / (np.max(np.abs(voice_track)) + 1e-6)

    sfx = np.zeros_like(voice_track)
    t0, d0 = timeline[0]["start"], timeline[0]["dur"]
    t1, d1 = timeline[1]["start"], timeline[1]["dur"]
    t2, d2 = timeline[2]["start"], timeline[2]["dur"]
    t3, d3 = timeline[3]["start"], timeline[3]["dur"]
    t4, d4 = timeline[4]["start"], timeline[4]["dur"]

    add_sfx(sfx, synth_tick(680), t0 + 0.20, 0.6)
    add_sfx(sfx, synth_tick(680), t0 + 0.70, 0.6)
    add_sfx(sfx, synth_whoosh(0.35, 220, 900), t0 + d0 * 0.45, 0.7)
    add_sfx(sfx, synth_slam(), t0 + d0 * 0.58, 0.85)

    add_sfx(sfx, synth_whoosh(0.45, 250, 1200), t1, 0.75)
    add_sfx(sfx, synth_shimmer(0.95), t1 + d1 * 0.25, 0.75)

    add_sfx(sfx, synth_whoosh(0.45, 200, 1000), t2, 0.75)
    add_sfx(sfx, synth_laser_zap(0.55), t2 + d2 * 0.35, 0.75)
    add_sfx(sfx, synth_tick(1320), t2 + d2 * 0.68, 0.7)

    add_sfx(sfx, synth_whoosh(0.45, 300, 1300), t3, 0.75)
    add_sfx(sfx, synth_shimmer(0.85), t3 + d3 * 0.35, 0.70)

    add_sfx(sfx, synth_whoosh(0.42, 200, 950), t4, 0.75)
    add_sfx(sfx, synth_tick(880), t4 + d4 * 0.28, 0.6)
    add_sfx(sfx, synth_tick(1100), t4 + d4 * 0.46, 0.6)
    add_sfx(sfx, synth_slam(), t4 + d4 * 0.66, 0.85)
    add_sfx(sfx, synth_shimmer(0.75), t4 + d4 * 0.70, 0.75)

    mixed = np.clip(voice_track + sfx * 0.44, -0.98, 0.98)
    wav_path = OUTPUT_DIR / "transformer_v2_audio.wav"
    sf.write(str(wav_path), mixed, SR)

    meta = {"duration": round(total_dur, 4), "voice": voice, "scenes": timeline}
    meta_path = OUTPUT_DIR / "transformer_v2_timeline.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {wav_path} ({total_dur:.2f}s) and {meta_path}")


if __name__ == "__main__":
    main()
