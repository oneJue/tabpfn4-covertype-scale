#!/usr/bin/env python3
"""Synthesize narration and encode the slide deck into an MP4."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "media"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def audio_duration(path: Path) -> float:
    result = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", result.stderr)
    if not match:
        raise RuntimeError(f"Cannot read duration of {path}")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def main():
    narrations = json.loads((MEDIA / "narration.json").read_text())
    segments = []
    for index, narration in enumerate(narrations, 1):
        voice = MEDIA / f"voice_{index}.aiff"
        segment = MEDIA / f"segment_{index}.mp4"
        subprocess.run(
            [
                "say",
                "-v",
                "Samantha",
                "-r",
                "178",
                "-o",
                str(voice),
                narration,
            ],
            check=True,
        )
        duration = audio_duration(voice)
        subprocess.run(
            [
                FFMPEG,
                "-y",
                "-loop",
                "1",
                "-framerate",
                "30",
                "-i",
                str(MEDIA / f"slide_{index}.png"),
                "-i",
                str(voice),
                "-filter_complex",
                f"[0:v]scale=1920:1080,fade=t=in:st=0:d=0.35[v];"
                f"[1:a]apad=pad_dur=0.65[a]",
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-t",
                f"{duration + 0.65:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-tune",
                "stillimage",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                str(segment),
            ],
            check=True,
        )
        segments.append(segment)
        print(f"segment {index}: {duration:.1f}s")

    concat_list = MEDIA / "concat.txt"
    concat_list.write_text("".join(f"file '{segment.name}'\n" for segment in segments))
    output = ROOT / "tabpfn4_covertype_story.mp4"
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )
    print("wrote", output)


if __name__ == "__main__":
    main()
