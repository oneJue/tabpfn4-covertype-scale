#!/usr/bin/env python3
"""Synthesize the narration and encode the short Day 1 explainer.

The script reads measured JSON through make_video.py, renders the overview and
all slides, writes every intermediate file (AIFF, MP4 segments, extracted
verification frames) to a system temporary directory, and leaves only the
requested PNG, final MP4 and English SRT in the repository.

Run: python build_video.py (requires ffmpeg or imageio-ffmpeg, Pillow, numpy and matplotlib).
Supply --audio-dir for prerecorded English WAVs; otherwise macOS say writes audio offline.
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
import shutil
import tempfile
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageStat

import make_video as mv

ROOT = Path(__file__).resolve().parent
FFMPEG = shutil.which("ffmpeg")
if FFMPEG is None:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
TAIL_PADDING = 0.50
VOICE = "Samantha"
RATE = 165


def run(cmd: list[str], *, capture: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, capture_output=capture, text=True)
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(cmd)}\n{stderr[-4000:]}")
    return result


def media_probe(path: Path) -> dict:
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
    )
    text = result.stderr
    duration_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", text)
    if not duration_match:
        raise RuntimeError(f"cannot read duration from {path}")
    hours, minutes, seconds = duration_match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    video_match = re.search(r"Stream #\S+.*?: Video: ([^,\n]+).*?(\d{3,4})x(\d{3,4})", text)
    audio_match = re.search(r"Stream #\S+.*?: Audio: ([^,\n]+)", text)
    return {
        "duration": duration,
        "video_codec": video_match.group(1) if video_match else None,
        "width": int(video_match.group(2)) if video_match else None,
        "height": int(video_match.group(3)) if video_match else None,
        "audio_codec": audio_match.group(1) if audio_match else None,
    }


def audio_duration(path: Path) -> float:
    return media_probe(path)["duration"]


def audio_levels(path: Path) -> tuple[float, float]:
    result = subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr or b"").decode("utf-8", "replace")[-4000:])
    raw = result.stdout
    if len(raw) < 2:
        raise RuntimeError(f"decoded audio is empty: {path}")
    samples = np.frombuffer(raw[: len(raw) - (len(raw) % 2)], dtype="<i2").astype(np.float64) / 32768.0
    return float(np.sqrt(np.mean(samples * samples))), float(np.max(np.abs(samples)))


def synthesize_voice(text: str, path: Path) -> None:
    # say -o writes to a file and never takes over the foreground audio session.
    result = subprocess.run(
        ["say", "-v", VOICE, "-r", str(RATE), "-o", str(path), text],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr or "").strip() or "say failed")


def subtitle_cues(text):
    # Pause at sentence/clause boundaries; never split a decimal or a thousands separator.
    return [chunk for sentence in re.split(r"(?<=[.!?;])\s+", text)
            for chunk in textwrap.wrap(sentence, width=88, break_long_words=False,
                                       break_on_hyphens=False)]


def narrated_chapter(text, target):
    # Record complete sentences for natural prosody. Their decoded durations anchor the captions.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    spans, paths = [], []
    for i, sentence in enumerate(sentences):
        part = target.with_name(f"{target.stem}_{i}.aiff")
        synthesize_voice(sentence, part)
        paths.append(part)
        spans.append((sentence, audio_duration(part)))
    manifest = target.with_suffix(".txt")
    manifest.write_text("".join(f"file '{p.name}'\n" for p in paths))
    run([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(manifest), "-c", "copy", str(target)])
    return spans


def caption_block(spans, start, total):
    cursor = start
    out = []
    time_scale = total / sum(d for _, d in spans)
    for sentence, duration in spans:
        parts = subtitle_cues(sentence)
        words = sum(len(p.split()) for p in parts)
        for part in parts:
            end = cursor + time_scale * duration * len(part.split()) / words
            out.append((cursor, end, textwrap.fill(part, 44, break_long_words=False, break_on_hyphens=False)))
            cursor = end
    return out


def write_srt(path, cues):
    def stamp(t):
        sec, ms = divmod(round(t * 1000), 1000)
        mins, sec = divmod(sec, 60)
        hrs, mins = divmod(mins, 60)
        return f"{hrs:02}:{mins:02}:{sec:02},{ms:03}"
    path.write_text("\n\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{text}"
                                for i, (a,b,text) in enumerate(cues, 1)) + "\n", encoding="utf-8")


def encode_segment(slide: Path, voice: Path, output: Path, duration: float) -> None:
    total = duration + TAIL_PADDING
    fade_out = max(0.0, total - 0.30)
    video_filter = (
        "[0:v]scale=1920:1080:flags=lanczos,setsar=1,"
        "fade=t=in:st=0:d=0.25,"
        f"fade=t=out:st={fade_out:.3f}:d=0.30,"
        "format=yuv420p[v]"
    )
    audio_filter = "[1:a]apad=pad_dur=0.50[a]"
    run(
        [
            FFMPEG,
            "-y",
            "-loop",
            "1",
            "-framerate",
            "30",
            "-i",
            str(slide),
            "-i",
            str(voice),
            "-filter_complex",
            f"{video_filter};{audio_filter}",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            f"{total:.3f}",
            "-r",
            "30",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-profile:v",
            "high",
            "-level",
            "4.0",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )


def concat_segments(segments: list[Path], output: Path) -> None:
    concat_file = segments[0].parent / "concat.txt"
    concat_file.write_text(
        "".join(f"file '{segment.name}'\n" for segment in segments),
        encoding="utf-8",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            FFMPEG,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-profile:v",
            "high",
            "-level",
            "4.0",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )


def verify_final(output: Path, durations: list[float], verification_dir: Path) -> None:
    expected_duration = sum(durations)
    if not output.is_file() or output.stat().st_size < 500_000:
        raise RuntimeError(f"final MP4 is missing or implausibly small: {output}")
    probe = media_probe(output)
    if not (probe["video_codec"] or "").startswith("h264"):
        raise RuntimeError(f"expected H.264 video, got {probe['video_codec']!r}")
    if (probe["width"], probe["height"]) != (1920, 1080):
        raise RuntimeError(f"expected 1920x1080, got {probe['width']}x{probe['height']}")
    if probe["audio_codec"] is None:
        raise RuntimeError("final MP4 has no audio stream")
    if abs(probe["duration"] - expected_duration) > 2.0:
        raise RuntimeError(
            f"duration mismatch: expected {expected_duration:.2f}s, got {probe['duration']:.2f}s"
        )
    if not (100.0 <= probe["duration"] <= 140.0):
        raise RuntimeError(f"video duration outside the approximately-two-minute target: {probe['duration']:.2f}s")
    rms, peak = audio_levels(output)
    if rms < 0.004 or peak < 0.03:
        raise RuntimeError(f"audio appears silent or near-silent (RMS={rms:.5f}, peak={peak:.5f})")

    decode = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(output), "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    if decode.returncode != 0 or decode.stderr.strip():
        raise RuntimeError(f"decode validation failed:\n{decode.stderr[-4000:]}")

    # Read a frame from every actual chapter, not fixed fractions of the film.
    elapsed = 0.0
    for index, duration in enumerate(durations, start=1):
        frame = verification_dir / f"frame_{index:02d}.jpg"
        timestamp = elapsed + duration / 2
        elapsed += duration
        run(
            [
                FFMPEG,
                "-y",
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(output),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(frame),
            ]
        )
        with Image.open(frame) as image:
            if image.size != (1920, 1080):
                raise RuntimeError(f"sampled frame has wrong size: {image.size}")
            stat = ImageStat.Stat(image.convert("L"))
            if stat.stddev[0] < 8.0:
                raise RuntimeError(f"sampled frame looks blank: {frame} stddev={stat.stddev[0]:.2f}")

    print(
        "verified: "
        f"{probe['width']}x{probe['height']} {probe['video_codec']}/{probe['audio_codec']}, "
        f"{probe['duration']:.2f}s, audio RMS={rms:.4f}, peak={peak:.3f}, "
        f"size={output.stat().st_size / 1_000_000:.1f} MB"
    )


def main() -> None:
    global VOICE, RATE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taxi-summary", type=Path, default=mv.TAXI_SUMMARY_JSON)
    parser.add_argument("--overview", type=Path, default=mv.OVERVIEW_PNG)
    parser.add_argument("--output", type=Path, default=ROOT / "tabpfn4_covertype_story.mp4")
    parser.add_argument("--voice", default=VOICE)
    parser.add_argument("--rate", type=int, default=RATE)
    parser.add_argument("--audio-dir", type=Path, help="use voice_01.wav, voice_02.wav, ... instead of macOS say")
    args = parser.parse_args()
    if not args.audio_dir and not shutil.which("say"):
        parser.error("provide --audio-dir with recorded narration or run on macOS with say")

    VOICE = args.voice
    RATE = args.rate

    story = mv.load_story(args.taxi_summary)
    narrations = mv.build_narrations(story)
    if len(narrations) != len(mv.SLIDE_BUILDERS):
        raise RuntimeError("narration and slide counts do not match")

    mv.write_overview(story, args.overview)
    print(f"overview: {args.overview}")

    with tempfile.TemporaryDirectory(prefix="tabpfn4_day1_") as temp_name:
        temp = Path(temp_name)
        slide_dir = temp / "slides"
        audio_dir = temp / "audio"
        segment_dir = temp / "segments"
        verify_dir = temp / "verify"
        for directory in (slide_dir, audio_dir, segment_dir, verify_dir):
            directory.mkdir(parents=True)

        slides = mv.write_slides(story, slide_dir)
        segments: list[Path] = []
        durations = []
        cues = []
        for index, (slide, narration) in enumerate(zip(slides, narrations), start=1):
            voice = audio_dir / f"voice_{index:02d}.aiff"
            segment = segment_dir / f"segment_{index:02d}.mp4"
            if args.audio_dir:
                voice = args.audio_dir / f"voice_{index:02d}.wav"
                if not voice.is_file():
                    raise SystemExit(f"missing narration: {voice}")
                spans = [(narration, audio_duration(voice))]
            else:
                spans = narrated_chapter(narration, voice)
            duration = audio_duration(voice)
            cues.extend(caption_block(spans, sum(durations), duration))
            durations.append(duration + TAIL_PADDING)
            encode_segment(slide, voice, segment, duration)
            segments.append(segment)
            print(f"slide {index}: {duration:5.1f}s narration + {TAIL_PADDING:.2f}s pad")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
            candidate = Path(staging) / "story.mp4"
            concat_segments(segments, candidate)
            verify_final(candidate, durations, verify_dir)
            subtitle = candidate.with_suffix(".srt")
            write_srt(subtitle, cues)
            candidate.replace(args.output)
            subtitle.replace(args.output.with_suffix(".srt"))
        print(f"wrote {args.output} ({sum(durations):.2f}s target)")


if __name__ == "__main__":
    main()
