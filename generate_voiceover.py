# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "kokoro==0.9.4", "misaki[en]==0.9.4", "transformers==4.57.6", "torch==2.15.0",
#   "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
#   "matplotlib==3.11.2", "pillow==13.0.0", "num2words==0.5.14",
#   "soundfile==0.14.0", "pyloudnorm==0.2.0", "imageio-ffmpeg==0.8.2",
# ]
# ///
"""Optional voice session. Normal film builds use the checked-in FLAC masters."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel, KPipeline
from num2words import num2words

from motion_film import load_film

ROOT = Path(__file__).resolve().parent
MODEL = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
VOICE = "af_heart"
RATE = 24000
# Hold the passenger counts a little longer than the setup and scene change.
PACE = (1.01, 1.02, 0.92, 0.97, 0.99, 1.02, 0.95)


def spoken(text):
    """Read whole numbers as American English, but keep digits in the captions."""
    return re.sub(
        r"\b\d+(?:,\d{3})*\b",
        lambda m: num2words(int(m[0].replace(",", ""))).replace(" and ", " "),
        text.replace("TabPFN", "Tab P F N"),
    )


def session(model_dir=None, voice=VOICE):
    def asset(name):
        return (
            str(model_dir / name)
            if model_dir
            else hf_hub_download(repo_id=MODEL, filename=name, revision=REVISION)
        )

    torch.set_num_threads(4)
    model = KModel(
        repo_id=MODEL, config=asset("config.json"), model=asset("kokoro-v1_0.pth")
    ).eval()
    return KPipeline("a", repo_id=MODEL, model=model), asset(f"voices/{voice}.pt")


def record(pipeline, voice, captions, speed):
    lines = [spoken(s) for s in captions]
    paragraph = " ".join(lines)
    # Do not join separately voiced sentences: the model sees the entire scene.
    results = list(pipeline(paragraph, voice=voice, speed=speed, split_pattern=None))
    if len(results) != 1:
        raise ValueError("Chapter exceeds the single-take limit; shorten the script.")
    take = results[0]
    audio = np.asarray(take.audio, dtype=np.float32).reshape(-1)
    if "".join(t.text + t.whitespace for t in take.tokens).strip() != paragraph:
        raise ValueError("Tokenizer changed the script; alignment needs review.")
    words = []
    pos = 0
    for token in take.tokens:
        if any(c.isalnum() for c in token.text):
            if not token.phonemes or token.start_ts is None or token.end_ts is None:
                raise ValueError(f"Unvoiced or unaligned word: {token.text}")
            words.append((pos, token.start_ts, token.end_ts))
        pos += len(token.text + token.whitespace)
    starts, ends, pos = [], [], 0
    for line in lines:
        region = [w for w in words if pos <= w[0] < pos + len(line)]
        starts.append(region[0][1])
        ends.append(region[-1][2])
        pos += len(line) + 1
    if not all(0 <= a < b <= len(audio) / RATE for a, b in zip(starts, ends)):
        raise ValueError("Bad model timings")
    return audio, {"text": list(captions), "starts": starts, "ends": ends}


def master(samples, gain):
    # Oversampled look-ahead catches isolated consonant peaks; compensation keeps
    # the performance at the original sample positions, including the first word.
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    filters = (
        f"volume={gain:.9f},aresample=96000,"
        "alimiter=limit=0.81:attack=5:release=65:level=0:latency=1,"
        f"aresample={RATE}"
    )
    result = subprocess.run(
        [
            ff,
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            filters,
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=np.asarray(samples, dtype="<f4").tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    out = np.frombuffer(result.stdout, dtype="<f4")
    if len(out) != len(samples):
        raise RuntimeError(
            f"Mastering changed take length: {len(samples)} -> {len(out)}"
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="optional pre-downloaded pinned Kokoro model tree",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "media/voiceover")
    args = parser.parse_args()
    pipeline, voice = session(args.model_dir)
    tracks, chapters = [], []
    for i, (captions, pace) in enumerate(zip(load_film().script, PACE, strict=True), 1):
        torch.manual_seed(1600 + i)
        samples, marks = record(pipeline, voice, captions, pace)
        print(f"Take {i:02}: {len(samples) / RATE:.2f} s", flush=True)
        tracks.append(samples)
        chapters.append(marks)
    # Keep the relative dynamics across scenes. No per-line normalization.
    meter = pyln.Meter(RATE)
    gain = 10 ** ((-17 - meter.integrated_loudness(np.concatenate(tracks))) / 20)
    tracks = [master(t, gain) for t in tracks]
    print(
        f"Master: {meter.integrated_loudness(np.concatenate(tracks)):.1f} LUFS (mono)"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        for i, samples in enumerate(tracks, 1):
            sf.write(stage / f"{i:02}.flac", samples, RATE, subtype="PCM_16")
        (stage / "alignment.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "model": MODEL,
                    "revision": REVISION,
                    "voice": VOICE,
                    "chapters": chapters,
                },
                indent=2,
            )
            + "\n"
        )
        for src in sorted(stage.iterdir()):
            src.replace(args.output / src.name)


if __name__ == "__main__":
    main()
