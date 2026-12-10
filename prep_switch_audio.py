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
        "id": "press_explode",
        "text": "Every time you press a key, metal doesn't just click once. It bounces like a basketball.",
        "chunks": [
            (0.00, 0.22, "PRESS A KEY"),
            (0.22, 0.50, "IT DOESN'T JUST"),
            (0.50, 0.72, "CLICK ONCE"),
            (0.72, 1.00, "IT BOUNCES"),
        ],
    },
    {
        "id": "stem_spring",
        "text": "As the cross-stem plunges four millimeters, it crushes a steel spring and slides past a copper leaf.",
        "chunks": [
            (0.00, 0.26, "CROSS-STEM PLUNGES"),
            (0.26, 0.52, "4 MILLIMETERS"),
            (0.52, 0.76, "CRUSHES SPRING"),
            (0.76, 1.00, "BENDS COPPER LEAF"),
        ],
    },
    {
        "id": "macro_bounce",
        "text": "In slow motion, that metal leaf slams shut and rebounds four times in two milliseconds, firing fake clicks.",
        "chunks": [
            (0.00, 0.22, "IN SLOW MOTION"),
            (0.22, 0.48, "SLAMS & REBOUNDS"),
            (0.48, 0.76, "4 TIMES IN 2MS"),
            (0.76, 1.00, "FAKE CLICKS"),
        ],
    },
    {
        "id": "mcu_debounce",
        "text": "Without a fix, one tap types four letters. So your keyboard chip waits five milliseconds for the bounce to die.",
        "chunks": [
            (0.00, 0.26, "WITHOUT A FIX"),
            (0.26, 0.50, "4 FAKE LETTERS"),
            (0.50, 0.78, "CHIP WAITS 5MS"),
            (0.78, 1.00, "BOUNCE DIES OUT"),
        ],
    },
    {
        "id": "clean_typing",
        "text": "Every bounce vanishes, and your computer gets one crystal-clear keypress.",
        "chunks": [
            (0.00, 0.34, "BOUNCE VANISHES"),
            (0.34, 0.68, "CRYSTAL CLEAR"),
            (0.68, 1.00, "ONE KEYPRESS"),
        ],
    },
]


def synth_thock(pitch: float = 175.0) -> np.ndarray:
    n = int(0.14 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    body = np.sin(2 * np.pi * (pitch * np.exp(-t * 14.0) + 65.0) * t) * np.exp(-t * 30.0)
    click = np.sin(2 * np.pi * 2400.0 * t) * np.exp(-t * 95.0) * 0.45
    rng = np.random.default_rng(5)
    snap = rng.normal(0, 0.25, n).astype(np.float32) * np.exp(-t * 110.0)
    return (body * 0.8 + click + snap).astype(np.float32) * 0.85


def synth_ping(freq: float = 2800.0, amp: float = 0.6) -> np.ndarray:
    n = int(0.12 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sig = np.sin(2 * np.pi * freq * t) * np.exp(-t * 44.0) + 0.35 * np.sin(2 * np.pi * 190.0 * t) * np.exp(-t * 30.0)
    return (sig * amp).astype(np.float32)


def synth_whoosh(dur: float = 0.42, f0: float = 200, f1: float = 1100) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    rng = np.random.default_rng(44)
    noise = rng.normal(0, 1, n).astype(np.float32)
    sos = signal.butter(3, [f0, f1], btype="bandpass", fs=SR, output="sos")
    flt = signal.sosfilt(sos, noise).astype(np.float32)
    return flt * (np.sin(np.pi * t / dur).astype(np.float32) ** 1.4) * 0.38


def synth_chime(dur: float = 0.7) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    env = np.sin(np.pi * t / dur) ** 0.8
    sig = (np.sin(2 * np.pi * 523.25 * t) + np.sin(2 * np.pi * 659.25 * t) + np.sin(2 * np.pi * 783.99 * t)) / 3.0
    return (sig * env * 0.28).astype(np.float32)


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
    speed = 1.15
    print(f"Synthesizing Switch narration with voice={voice}, speed={speed}")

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

    tail_s = 0.55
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

    # Scene 1: keypress thock + housing explode whoosh
    add_sfx(sfx, synth_thock(185), t0 + d0 * 0.25, 0.9)
    add_sfx(sfx, synth_whoosh(0.45, 220, 1100), t0 + d0 * 0.58, 0.75)

    # Scene 2: stem plunge + spring compress
    add_sfx(sfx, synth_whoosh(0.40, 180, 900), t1, 0.7)
    add_sfx(sfx, synth_thock(155), t1 + d1 * 0.55, 0.7)

    # Scene 3: 4 slow-mo metallic contact bounce pings!
    add_sfx(sfx, synth_whoosh(0.35, 300, 1400), t2, 0.7)
    for k, frac in enumerate((0.28, 0.44, 0.58, 0.70)):
        add_sfx(sfx, synth_ping(2600 + k * 240, 0.7 - k * 0.1), t2 + d2 * frac, 0.8)

    # Scene 4: dive into PCB + 5ms debounce chime
    add_sfx(sfx, synth_whoosh(0.42, 200, 950), t3, 0.7)
    add_sfx(sfx, synth_chime(0.85), t3 + d3 * 0.55, 0.75)

    # Scene 5: 3 crisp mechanical thock-thock-thock keypresses!
    add_sfx(sfx, synth_whoosh(0.38, 220, 1000), t4, 0.65)
    add_sfx(sfx, synth_thock(190), t4 + d4 * 0.22, 0.9)
    add_sfx(sfx, synth_thock(175), t4 + d4 * 0.44, 0.9)
    add_sfx(sfx, synth_thock(165), t4 + d4 * 0.66, 0.95)

    mixed = np.clip(voice_track + sfx * 0.45, -0.98, 0.98)
    wav_path = OUTPUT_DIR / "switch_audio.wav"
    sf.write(str(wav_path), mixed, SR)

    meta = {"duration": round(total_dur, 4), "voice": voice, "scenes": timeline}
    meta_path = OUTPUT_DIR / "switch_timeline.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {wav_path} ({total_dur:.2f}s) and {meta_path}")


if __name__ == "__main__":
    main()
