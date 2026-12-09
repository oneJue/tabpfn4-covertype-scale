#!/usr/bin/env python3
"""Encode the Day 1 motion film, narration, sound design, subtitles, and QA.

The visual side is owned by ``motion_film.py`` and follows this contract::

    from motion_film import load_film, render_frame
    film = load_film()                 # film.script is list[list[str]]
    frame = render_frame(
        film,
        chapter_index,                 # zero-based
        local_seconds,                 # seconds from this chapter's start
        sentence_starts,               # chapter-relative, includes the head
        chapter_seconds,               # frame-aligned chapter duration
    )                                  # -> PIL RGB image, 1920x1080

This script owns recorded chapter timing, lightweight chapter-transition SFX,
SRT generation, frame-accurate H.264/AAC encoding, verification, and atomic
replacement of the requested outputs.

Examples::

    .venv/bin/python outputs/day1-tabpfn4-scale/build_video.py \
        --output /tmp/day1.mp4 --timing-json /tmp/day1.timing.json

    .venv/bin/python outputs/day1-tabpfn4-scale/build_video.py \
        --audio-dir path/to/recorded --no-sfx --timing-json /tmp/day1.timing.json

The default build reads ``media/voiceover/01.flac`` through ``07.flac`` and
requires ``media/voiceover/alignment.json``. Custom ``--audio-dir`` recordings
may use ``01.flac``, ``01.wav`` or ``voice_01.wav``; an alignment file beside
them is optional. When present, its sentence text and measured
``starts``/``ends`` must match the film narration exactly, and subtitles and
visual cues use those measured intervals. Without one, custom recordings keep
the proportional timing fallback. Sound design is limited to quiet
chapter-transition cues by default. No network, account, or API is used.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parent
FPS = 24
WIDTH = 1920
HEIGHT = 1080
SAMPLE_RATE = 48_000
CHANNELS = 2
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS
HEAD_SECONDS = 0.25
TAIL_SECONDS = 0.50
DEFAULT_MIN_SECONDS = 70.0
DEFAULT_MAX_SECONDS = 125.0
DEFAULT_VOICEOVER_DIR = ROOT / "media" / "voiceover"
ALIGNMENT_FILENAME = "alignment.json"

FFMPEG: str | None = None
_ACTIVE_FILM = None
_ACTIVE_TIMELINE: "FilmTimeline | None" = None
_RENDER_FRAME: Callable[..., Image.Image] | None = None


# ---------------------------------------------------------------------------
# Process and media helpers


def _run(cmd: Sequence[str], *, binary: bool = False) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, capture_output=True, text=not binary)
    if result.returncode != 0:
        if binary:
            stderr = (result.stderr or b"").decode("utf-8", "replace")
        else:
            stderr = result.stderr or ""
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(map(str, cmd))}\n"
            f"{stderr.strip()[-6000:]}"
        )
    return result


def _resolve_ffmpeg(explicit: Path | None = None) -> str:
    candidates: list[str] = []
    if explicit:
        candidates.append(str(explicit.expanduser()))
    if os.environ.get("FFMPEG"):
        candidates.append(os.environ["FFMPEG"])
    system = shutil.which("ffmpeg")
    if system:
        candidates.append(system)

    if not candidates:
        try:
            import imageio_ffmpeg

            candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
        except ImportError as exc:
            raise RuntimeError(
                "ffmpeg was not found; provide --ffmpeg or install imageio-ffmpeg"
            ) from exc

    for candidate in candidates:
        path = shutil.which(candidate) if not Path(candidate).is_file() else candidate
        if not path:
            continue
        try:
            probe = subprocess.run(
                [path, "-version"], capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if probe.returncode == 0:
            return str(path)
    raise RuntimeError("no working ffmpeg executable was found")


def _probe(path: Path) -> dict:
    assert FFMPEG is not None
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
    )
    text = result.stderr
    duration_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if not duration_match:
        raise RuntimeError(f"cannot read media duration from {path}")
    hours, minutes, seconds = duration_match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    video_match = re.search(
        r"Stream #\S+.*?: Video:\s*([^,\s]+).*?(\d{2,5})x(\d{2,5})",
        text,
    )
    audio_match = re.search(r"Stream #\S+.*?: Audio:\s*([^,\s]+)", text)
    fps_match = re.search(r"Stream #\S+.*?: Video:.*?(\d+(?:\.\d+)?)\s+fps", text)
    return {
        "duration": duration,
        "video_codec": video_match.group(1) if video_match else None,
        "width": int(video_match.group(2)) if video_match else None,
        "height": int(video_match.group(3)) if video_match else None,
        "fps": float(fps_match.group(1)) if fps_match else None,
        "audio_codec": audio_match.group(1) if audio_match else None,
    }


def _decode_audio(path: Path) -> np.ndarray:
    """Decode any ffmpeg-readable audio file to float32 stereo at 48 kHz."""
    assert FFMPEG is not None
    result = subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            str(CHANNELS),
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        stderr = (result.stderr or b"").decode("utf-8", "replace")
        raise RuntimeError(f"cannot decode audio {path}:\n{stderr[-6000:]}")
    raw = result.stdout
    usable = len(raw) - (len(raw) % (4 * CHANNELS))
    if usable <= 0:
        raise RuntimeError(f"decoded audio is empty: {path}")
    samples = np.frombuffer(raw[:usable], dtype="<f4").reshape(-1, CHANNELS).copy()
    return samples


def _audio_levels(samples: np.ndarray) -> tuple[float, float]:
    if samples.size == 0:
        return 0.0, 0.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    peak = float(np.max(np.abs(samples)))
    return rms, peak


# ---------------------------------------------------------------------------
# Timing and frame sequence


@dataclass(frozen=True)
class ChapterTiming:
    index: int
    start: float
    frames: int
    sentence_starts: tuple[float, ...]
    sentence_ends: tuple[float, ...]
    sentences: tuple[str, ...]
    recorded: bool
    aligned: bool = False

    @property
    def duration(self) -> float:
        return self.frames / FPS


@dataclass(frozen=True)
class FilmTimeline:
    chapters: tuple[ChapterTiming, ...]
    total_frames: int

    @property
    def total_seconds(self) -> float:
        return self.total_frames / FPS

    @property
    def start_times(self) -> tuple[float, ...]:
        return tuple(chapter.start for chapter in self.chapters)


def _validate_frame(frame) -> Image.Image:
    if not isinstance(frame, Image.Image):
        raise TypeError(
            "render_frame must return a PIL.Image.Image, "
            f"got {type(frame).__name__}"
        )
    if frame.size != (WIDTH, HEIGHT):
        raise ValueError(
            f"render_frame returned {frame.size[0]}x{frame.size[1]}; "
            f"expected {WIDTH}x{HEIGHT}"
        )
    if frame.mode != "RGB":
        frame = frame.convert("RGB")
    return frame


def sequence(t: float) -> Image.Image:
    """Render the global film frame at time ``t`` (seconds).

    The function is intentionally minimal: chapter lookup, frame-local time,
    and delegation to ``motion_film.render_frame``. Visual transitions at the
    end of a chapter are implemented by the film module, not here.
    """
    if _ACTIVE_FILM is None or _ACTIVE_TIMELINE is None or _RENDER_FRAME is None:
        raise RuntimeError("sequence() is not configured; call _activate_sequence first")
    if not math.isfinite(float(t)):
        raise ValueError("sequence() time must be finite")
    t = float(t)
    if t < 0.0:
        t = 0.0
    if t >= _ACTIVE_TIMELINE.total_seconds:
        t = max(0.0, _ACTIVE_TIMELINE.total_seconds - 1.0 / FPS)

    starts = _ACTIVE_TIMELINE.start_times
    index = bisect.bisect_right(starts, t + 1e-12) - 1
    index = max(0, min(index, len(_ACTIVE_TIMELINE.chapters) - 1))
    chapter = _ACTIVE_TIMELINE.chapters[index]
    local_seconds = max(0.0, min(t - chapter.start, chapter.duration))
    return _validate_frame(
        _RENDER_FRAME(
            _ACTIVE_FILM,
            chapter.index,
            local_seconds,
            list(chapter.sentence_starts),
            chapter.duration,
        )
    )


def _activate_sequence(
    film,
    timeline: FilmTimeline,
    render_frame: Callable[..., Image.Image],
) -> None:
    global _ACTIVE_FILM, _ACTIVE_TIMELINE, _RENDER_FRAME
    _ACTIVE_FILM = film
    _ACTIVE_TIMELINE = timeline
    _RENDER_FRAME = render_frame


# ---------------------------------------------------------------------------
# Narration timing


def _validate_script(film) -> tuple[tuple[str, ...], ...]:
    script = getattr(film, "script", None)
    if not isinstance(script, (list, tuple)) or not script:
        raise ValueError("film.script must be a non-empty list[list[str]]")
    chapters: list[tuple[str, ...]] = []
    for chapter_index, chapter in enumerate(script):
        if not isinstance(chapter, (list, tuple)) or not chapter:
            raise ValueError(f"film.script[{chapter_index}] must be a non-empty list[str]")
        sentences: list[str] = []
        for sentence_index, sentence in enumerate(chapter):
            if not isinstance(sentence, str) or not sentence.strip():
                raise ValueError(
                    f"film.script[{chapter_index}][{sentence_index}] "
                    "must be a non-empty string"
                )
            sentences.append(" ".join(sentence.split()))
        chapters.append(tuple(sentences))
    return tuple(chapters)


def _chapter_audio_candidates(audio_dir: Path, chapter_index: int) -> tuple[Path, ...]:
    number = chapter_index + 1
    return tuple(
        audio_dir / name
        for name in (
            f"{number:02d}.flac",
            f"{number:02d}.wav",
            f"voice_{number:02d}.flac",
            f"voice_{number:02d}.wav",
        )
    )


def _recorded_path(audio_dir: Path, chapter_index: int) -> Path:
    candidates = _chapter_audio_candidates(audio_dir, chapter_index)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = " or ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"missing recorded chapter {chapter_index + 1:02d}: expected {expected}"
    )


def _load_alignment(
    path: Path,
    script: Sequence[Sequence[str]],
    audio_seconds: Sequence[float],
) -> tuple[tuple[tuple[float, ...], tuple[float, ...]], ...]:
    """Validate strict alignment JSON and return head-padded spans per chapter."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(raw, dict)
        or type(raw.get("version")) is not int
        or raw["version"] != 1
    ):
        raise ValueError(f"{path}: expected alignment version 1")
    chapters = raw.get("chapters")
    if not isinstance(chapters, list) or len(chapters) != len(script):
        raise ValueError(f"{path}: expected {len(script)} chapters")
    spans = []
    for index, (entry, lines, duration) in enumerate(
        zip(chapters, script, audio_seconds, strict=True), 1
    ):
        source = f"{path}, chapter {index}"
        if not isinstance(entry, dict) or entry.get("text") != list(lines):
            raise ValueError(f"{source}: aligned text does not match the narration")
        starts, ends = entry.get("starts"), entry.get("ends")
        if not all(
            isinstance(v, list) and len(v) == len(lines) for v in (starts, ends)
        ):
            raise ValueError(f"{source}: expected one start and end per narration beat")
        previous_end = 0.0
        for beat, (start, end) in enumerate(zip(starts, ends), 1):
            if not all(
                type(v) in (int, float) and math.isfinite(v) for v in (start, end)
            ):
                raise ValueError(f"{source}, beat {beat}: invalid timestamp")
            if not previous_end <= start < end <= duration + 0.001:
                raise ValueError(
                    f"{source}, beat {beat}: overlapping or out-of-range interval {start}–{end}"
                )
            previous_end = end
        spans.append(
            (
                tuple(HEAD_SECONDS + v for v in starts),
                tuple(HEAD_SECONDS + v for v in ends),
            )
        )
    return tuple(spans)


def _sentence_weights(sentences: Sequence[str]) -> list[float]:
    weights: list[float] = []
    for sentence in sentences:
        words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", sentence)
        clauses = len(re.findall(r"[,;:]", sentence))
        weights.append(float(max(1, len(words))) + 0.35 * clauses)
    return weights


def _proportional_spans(
    sentences: Sequence[str], speech_seconds: float, head_seconds: float
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    weights = _sentence_weights(sentences)
    total_weight = sum(weights)
    starts: list[float] = []
    ends: list[float] = []
    for index, weight in enumerate(weights):
        start = head_seconds + speech_seconds * sum(weights[:index]) / total_weight
        end = head_seconds + speech_seconds * sum(weights[: index + 1]) / total_weight
        starts.append(start)
        ends.append(end)
    return tuple(starts), tuple(ends)


def _build_timeline(
    film,
    *,
    audio_dir: Path,
    alignment: Path | None = None,
) -> tuple[FilmTimeline, np.ndarray]:
    script = _validate_script(film)
    sources = tuple(_recorded_path(audio_dir, index) for index in range(len(script)))
    speeches = tuple(_decode_audio(source) for source in sources)
    audio_seconds = tuple(len(speech) / SAMPLE_RATE for speech in speeches)
    aligned_spans = (
        _load_alignment(alignment, script, audio_seconds) if alignment else None
    )
    head_samples = int(round(HEAD_SECONDS * SAMPLE_RATE))
    tail_samples = int(round(TAIL_SECONDS * SAMPLE_RATE))
    chapters: list[ChapterTiming] = []
    chapter_audio: list[np.ndarray] = []
    start_frame = 0

    for chapter_index, (sentences, speech) in enumerate(zip(script, speeches)):
        if aligned_spans is not None:
            starts, ends = aligned_spans[chapter_index]
        else:
            starts, ends = _proportional_spans(
                sentences, audio_seconds[chapter_index], HEAD_SECONDS
            )

        raw_samples = head_samples + len(speech) + tail_samples
        frames = max(1, math.ceil(raw_samples / SAMPLES_PER_FRAME))
        chapter_samples = frames * SAMPLES_PER_FRAME
        padded = np.zeros((chapter_samples, CHANNELS), dtype=np.float32)
        speech_end = head_samples + len(speech)
        padded[head_samples:speech_end] = speech
        chapter_audio.append(padded)

        chapter_seconds = frames / FPS
        if any(start < 0.0 or start >= chapter_seconds for start in starts):
            raise RuntimeError(
                f"chapter {chapter_index + 1}: sentence start outside chapter duration"
            )
        if any(end > chapter_seconds + 1e-9 for end in ends):
            raise RuntimeError(
                f"chapter {chapter_index + 1}: narration exceeds chapter duration"
            )
        chapters.append(
            ChapterTiming(
                index=chapter_index,
                start=start_frame / FPS,
                frames=frames,
                sentence_starts=starts,
                sentence_ends=ends,
                sentences=sentences,
                recorded=True,
                aligned=aligned_spans is not None,
            )
        )
        start_frame += frames

    timeline = FilmTimeline(chapters=tuple(chapters), total_frames=start_frame)
    soundtrack = np.concatenate(chapter_audio, axis=0)
    expected = timeline.total_frames * SAMPLES_PER_FRAME
    if len(soundtrack) != expected:
        raise RuntimeError(
            f"audio/video sample mismatch: {len(soundtrack)} != {expected}"
        )
    return timeline, soundtrack


# ---------------------------------------------------------------------------
# Lightweight original sound design


def _normalise_peak(waveform: np.ndarray, peak: float = 1.0) -> np.ndarray:
    current = float(np.max(np.abs(waveform))) if waveform.size else 0.0
    if current <= 1e-12:
        return waveform
    return waveform * (peak / current)


def _ticket_turn(rng: np.random.Generator) -> np.ndarray:
    seconds = 0.170
    count = int(seconds * SAMPLE_RATE)
    t = np.arange(count, dtype=np.float64) / SAMPLE_RATE
    noise = rng.normal(0.0, 1.0, count)
    # Crude high-pass difference to keep the event airy and paper-like.
    noise = np.diff(noise, prepend=noise[0])
    env = (
        0.80 * np.exp(-((t - 0.055) / 0.040) ** 2)
        + 0.35 * np.exp(-((t - 0.120) / 0.030) ** 2)
    )
    flutter = 0.72 + 0.28 * np.sin(2.0 * np.pi * 19.0 * t + 0.7)
    return _normalise_peak((noise * env * flutter).astype(np.float32), 0.80)


def _add_stereo_event(
    track: np.ndarray,
    start_sample: int,
    waveform: np.ndarray,
    gain: float,
    *,
    left: float = 1.0,
    right: float = 1.0,
) -> None:
    if start_sample < 0 or start_sample >= len(track):
        return
    end = min(len(track), start_sample + len(waveform))
    length = end - start_sample
    if length <= 0:
        return
    track[start_sample:end, 0] += waveform[:length] * gain * left
    track[start_sample:end, 1] += waveform[:length] * gain * right


def _build_sfx(timeline: FilmTimeline, temp: Path) -> np.ndarray:
    """Make sparse, original cue hits; narration remains the foreground."""
    total_samples = timeline.total_frames * SAMPLES_PER_FRAME
    sfx = np.zeros((total_samples, CHANNELS), dtype=np.float32)
    rng = np.random.default_rng(20261209)
    turn = _ticket_turn(rng)

    for chapter in timeline.chapters:
        chapter_sample = int(round(chapter.start * SAMPLE_RATE))
        # A short paper/ticket gesture marks each chapter break.
        _add_stereo_event(
            sfx,
            chapter_sample + int(0.015 * SAMPLE_RATE),
            turn,
            gain=0.020 if chapter.index else 0.016,
            left=0.90 + 0.05 * (chapter.index % 2),
            right=1.05 - 0.05 * (chapter.index % 2),
        )
    return sfx


def _write_wav(path: Path, samples: np.ndarray) -> None:
    if samples.ndim != 2 or samples.shape[1] != CHANNELS:
        raise ValueError("soundtrack must be stereo")
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def _mix_soundtrack(
    timeline: FilmTimeline,
    voice_track: np.ndarray,
    temp: Path,
    *,
    use_sfx: bool,
) -> Path:
    mixed = voice_track.copy()
    if use_sfx:
        mixed += _build_sfx(timeline, temp)
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.96:
        mixed *= 0.96 / peak
    output = temp / "soundtrack.wav"
    _write_wav(output, mixed)
    return output


# ---------------------------------------------------------------------------
# Subtitles


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


MAX_CUE_CHARS = 86
MAX_LINE_CHARS = 45


def _cue_count(words: Sequence[str]) -> int:
    count = len(words)
    if count <= 3:
        return 1
    chars = sum(len(word) + 1 for word in words)
    desired = max(1, math.ceil(chars / MAX_CUE_CHARS), math.ceil(count / 18))
    return max(1, min(desired, count // 2))


def _partition_words(words: Sequence[str], parts: int) -> list[list[str]]:
    """Balance caption chunks by characters while keeping >=2 words each."""
    count = len(words)
    if parts <= 1 or count < 4:
        return [list(words)]
    parts = max(1, min(parts, count // 2))
    weights = [len(word) + 1 for word in words]
    prefix = [0]
    for weight in weights:
        prefix.append(prefix[-1] + weight)

    # dp[g][i] = (largest group, sum of squared groups) for words[:i], g groups.
    dp: list[list[tuple[int, int] | None]] = [
        [None] * (count + 1) for _ in range(parts + 1)
    ]
    split_at: list[list[int | None]] = [
        [None] * (count + 1) for _ in range(parts + 1)
    ]
    for end in range(2, count + 1):
        dp[1][end] = (prefix[end], prefix[end] ** 2)
        split_at[1][end] = 0
    for groups in range(2, parts + 1):
        for end in range(groups * 2, count + 1):
            best: tuple[int, int] | None = None
            best_start: int | None = None
            for start in range((groups - 1) * 2, end - 1):
                previous = dp[groups - 1][start]
                if previous is None:
                    continue
                group_size = prefix[end] - prefix[start]
                candidate = (
                    max(previous[0], group_size),
                    previous[1] + group_size * group_size,
                )
                if best is None or candidate < best:
                    best = candidate
                    best_start = start
            dp[groups][end] = best
            split_at[groups][end] = best_start

    if dp[parts][count] is None:
        return [list(words)]
    bounds: list[int] = [count]
    end = count
    for groups in range(parts, 0, -1):
        start = split_at[groups][end]
        if start is None:
            return [list(words)]
        bounds.append(start)
        end = start
    bounds.reverse()
    return [
        list(words[bounds[index] : bounds[index + 1]])
        for index in range(parts)
    ]


def _wrap_caption(words: Sequence[str]) -> str:
    text = " ".join(words)
    if len(text) <= MAX_LINE_CHARS or len(words) < 4:
        return text
    candidates = range(2, len(words) - 1)
    split = min(
        candidates,
        key=lambda index: (
            max(
                len(" ".join(words[:index])),
                len(" ".join(words[index:])),
            ),
            abs(
                len(" ".join(words[:index]))
                - len(" ".join(words[index:]))
            ),
        ),
    )
    return " ".join(words[:split]) + "\n" + " ".join(words[split:])


def _build_cues(timeline: FilmTimeline) -> list[Cue]:
    cues: list[Cue] = []
    for chapter in timeline.chapters:
        for sentence, sentence_start, sentence_end in zip(
            chapter.sentences, chapter.sentence_starts, chapter.sentence_ends
        ):
            start = chapter.start + sentence_start
            end = chapter.start + sentence_end
            words = sentence.split()
            chunks = _partition_words(words, _cue_count(words))
            weights = [max(1, len(chunk)) for chunk in chunks]
            total_weight = sum(weights)
            sentence_duration = max(0.0, end - start)
            cursor = start
            for chunk_index, (chunk, weight) in enumerate(zip(chunks, weights)):
                cue_end = start + sentence_duration * sum(weights[: chunk_index + 1]) / total_weight
                if cue_end <= cursor:  # survive pathological 0-duration sentences
                    cue_end = cursor + 1e-3
                cues.append(Cue(cursor, cue_end, _wrap_caption(chunk)))
                cursor = cue_end
    return cues


def _srt_stamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    sec, milliseconds = divmod(milliseconds, 1000)
    minutes, sec = divmod(sec, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d},{milliseconds:03d}"


def _validate_cues(cues: Sequence[Cue], total_seconds: float) -> None:
    if not cues:
        raise RuntimeError("no subtitle cues were generated")
    previous_end = -1.0
    for index, cue in enumerate(cues, start=1):
        if not (0.0 <= cue.start < cue.end <= total_seconds + 1e-6):
            raise RuntimeError(
                f"invalid subtitle timing at cue {index}: "
                f"{cue.start:.3f}-{cue.end:.3f}s"
            )
        if cue.start < previous_end - 1e-6:
            raise RuntimeError(
                f"subtitle cues overlap or are out of order at cue {index}: "
                f"start={cue.start:.3f}s, previous_end={previous_end:.3f}s"
            )
        previous_end = cue.end
        lines = cue.text.splitlines()
        if not lines or any(not line.strip() for line in lines):
            raise RuntimeError(f"empty subtitle text at cue {index}")
        words = cue.text.split()
        if len(words) < 2 and len(lines) > 1:
            raise RuntimeError(f"orphan-word subtitle at cue {index}: {cue.text!r}")
        if len(words) >= 4 and any(len(line.split()) < 2 for line in lines):
            raise RuntimeError(f"orphan-word line at cue {index}: {cue.text!r}")


def _write_srt(path: Path, cues: Sequence[Cue]) -> None:
    blocks = [
        f"{index}\n{_srt_stamp(cue.start)} --> {_srt_stamp(cue.end)}\n{cue.text}"
        for index, cue in enumerate(cues, start=1)
    ]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Encoding and verification


def _encode(timeline: FilmTimeline, soundtrack: Path, output: Path) -> None:
    assert FFMPEG is not None
    if _ACTIVE_TIMELINE is None:
        raise RuntimeError("sequence is not active")
    total_seconds = timeline.total_seconds
    command = [
        FFMPEG,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(soundtrack),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-frames:v",
        str(timeline.total_frames),
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "26",
        "-profile:v",
        "high",
        "-level",
        "4.1",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(FPS),
        "-g",
        str(FPS * 2),
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        str(CHANNELS),
        "-t",
        f"{total_seconds:.9f}",
        "-movflags",
        "+faststart",
        "-map_metadata",
        "-1",
        str(output),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for frame_index in range(timeline.total_frames):
            frame = sequence(frame_index / FPS)
            process.stdin.write(frame.tobytes())
        process.stdin.close()
    except BaseException:
        if process.poll() is None:
            process.kill()
        try:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
        except OSError:
            pass
        process.wait()
        raise
    stderr = (process.stderr.read() if process.stderr else b"").decode(
        "utf-8", "replace"
    )
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg encode failed ({return_code}):\n{stderr[-6000:]}")


def _mp4_atom_order(path: Path) -> list[tuple[str, int]]:
    """Return top-level MP4 atoms up to moov and mdat."""
    found: list[tuple[str, int]] = []
    size = path.stat().st_size
    with path.open("rb") as handle:
        offset = 0
        while offset + 8 <= size:
            handle.seek(offset)
            header = handle.read(8)
            if len(header) < 8:
                break
            atom_size = int.from_bytes(header[:4], "big")
            atom_type = header[4:8].decode("latin-1")
            if atom_size == 1:
                extended = handle.read(8)
                if len(extended) < 8:
                    break
                atom_size = int.from_bytes(extended, "big")
            if atom_size < 8:
                break
            if atom_type in {"moov", "mdat"}:
                found.append((atom_type, offset))
                if {kind for kind, _ in found} >= {"moov", "mdat"}:
                    break
            offset += atom_size
    return found


def _count_video_frames(path: Path) -> int:
    assert FFMPEG is not None
    result = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"video decode failed:\n{(result.stderr or '')[-6000:]}")
    matches = re.findall(r"frame=\s*(\d+)", result.stderr)
    if not matches:
        raise RuntimeError("could not count decoded video frames")
    return int(matches[-1])


def _verify_audio(video: Path) -> tuple[float, float]:
    assert FFMPEG is not None
    result = subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            str(video),
            "-map",
            "0:a:0",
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
        raise RuntimeError(
            "audio decode failed:\n"
            + (result.stderr or b"").decode("utf-8", "replace")[-6000:]
        )
    raw = result.stdout
    if len(raw) < 2:
        raise RuntimeError("decoded final audio is empty")
    samples = (
        np.frombuffer(raw[: len(raw) - (len(raw) % 2)], dtype="<i2").astype(np.float64)
        / 32768.0
    )
    return float(np.sqrt(np.mean(samples * samples))), float(np.max(np.abs(samples)))


def _verify_final(
    video: Path,
    timeline: FilmTimeline,
    *,
    min_seconds: float,
    max_seconds: float,
    verify_dir: Path,
) -> None:
    if not video.is_file() or video.stat().st_size < 20_000:
        raise RuntimeError(f"final MP4 is missing or implausibly small: {video}")
    probe = _probe(video)
    if not (probe["video_codec"] or "").startswith("h264"):
        raise RuntimeError(f"expected H.264 video, got {probe['video_codec']!r}")
    if (probe["width"], probe["height"]) != (WIDTH, HEIGHT):
        raise RuntimeError(
            f"expected {WIDTH}x{HEIGHT}, got {probe['width']}x{probe['height']}"
        )
    if probe["fps"] is None or abs(probe["fps"] - FPS) > 0.02:
        raise RuntimeError(f"expected {FPS} fps, got {probe['fps']!r}")
    if probe["audio_codec"] != "aac":
        raise RuntimeError(f"expected AAC audio, got {probe['audio_codec']!r}")
    expected = timeline.total_seconds
    if abs(probe["duration"] - expected) > 0.10:
        raise RuntimeError(
            f"duration mismatch: expected {expected:.3f}s, got {probe['duration']:.3f}s"
        )
    if not (min_seconds <= probe["duration"] <= max_seconds):
        raise RuntimeError(
            f"video duration {probe['duration']:.2f}s is outside "
            f"the requested {min_seconds:.1f}-{max_seconds:.1f}s range"
        )

    frames = _count_video_frames(video)
    if frames != timeline.total_frames:
        raise RuntimeError(
            f"frame count mismatch: encoded {frames}, expected {timeline.total_frames}"
        )

    atoms = _mp4_atom_order(video)
    order = [kind for kind, _ in atoms]
    if "moov" not in order or "mdat" not in order or order.index("moov") > order.index("mdat"):
        raise RuntimeError(f"MP4 is not faststart (atom order: {order})")

    rms, peak = _verify_audio(video)
    if rms < 0.004 or peak < 0.03:
        raise RuntimeError(
            f"audio appears silent (RMS={rms:.5f}, peak={peak:.5f})"
        )

    for chapter in timeline.chapters:
        timestamp = chapter.start + chapter.duration / 2.0
        frame_path = verify_dir / f"chapter_{chapter.index + 1:02d}.jpg"
        assert FFMPEG is not None
        _run(
            [
                FFMPEG,
                "-y",
                "-v",
                "error",
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(frame_path),
            ]
        )
        with Image.open(frame_path) as image:
            if image.size != (WIDTH, HEIGHT):
                raise RuntimeError(
                    f"sampled frame {frame_path.name} has wrong size: {image.size}"
                )
            stat = ImageStat.Stat(image.convert("L"))
            if stat.stddev[0] < 5.0:
                raise RuntimeError(
                    f"sampled frame looks blank: {frame_path.name} "
                    f"stddev={stat.stddev[0]:.2f}"
                )

    print(
        "QA passed: "
        f"{probe['width']}x{probe['height']} {probe['video_codec']}/{probe['audio_codec']} "
        f"{probe['fps']:.0f}fps, {probe['duration']:.3f}s, "
        f"{frames} frames, faststart, audio RMS={rms:.4f}, peak={peak:.3f}"
    )


# ---------------------------------------------------------------------------
# Atomic writes


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temp = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


# ---------------------------------------------------------------------------
# CLI


def _timing_document(timeline: FilmTimeline, cues: Sequence[Cue]) -> dict:
    return {
        "fps": FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "total_frames": timeline.total_frames,
        "duration": round(timeline.total_seconds, 6),
        "head_seconds": HEAD_SECONDS,
        "tail_seconds": TAIL_SECONDS,
        "chapters": [
            {
                "index": chapter.index,
                "number": chapter.index + 1,
                "start": round(chapter.start, 6),
                "duration": round(chapter.duration, 6),
                "sentence_starts": [round(value, 6) for value in chapter.sentence_starts],
                "sentence_ends": [round(value, 6) for value in chapter.sentence_ends],
                "sentences": list(chapter.sentences),
                "recorded": chapter.recorded,
                "aligned": chapter.aligned,
            }
            for chapter in timeline.chapters
        ],
        "subtitle_cues": len(cues),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tabpfn4_covertype_story.mp4",
        help="final MP4 path (SRT is written beside it)",
    )
    parser.add_argument(
        "--timing-json",
        type=Path,
        help="write frame-aligned chapter starts, durations, sentence starts and ends",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        help=(
            "custom chapter directory; default is media/voiceover, which requires "
            "alignment.json; accepts 01.flac, 01.wav or voice_01.wav"
        ),
    )
    parser.add_argument(
        "--no-sfx",
        action="store_true",
        help="disable chapter-transition sound effects",
    )
    parser.add_argument("--ffmpeg", type=Path, help="explicit ffmpeg executable")
    parser.add_argument(
        "--min-seconds",
        type=float,
        default=DEFAULT_MIN_SECONDS,
        help="QA lower duration bound (default: 70)",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=DEFAULT_MAX_SECONDS,
        help="QA upper duration bound (default: 125)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    global FFMPEG
    args = _parse_args(argv)
    if args.min_seconds > args.max_seconds:
        raise SystemExit("--min-seconds must not exceed --max-seconds")

    try:
        from motion_film import load_film, render_frame
    except ImportError as exc:
        raise SystemExit(
            "cannot import motion_film.load_film/render_frame; "
            f"run from the project containing motion_film.py ({exc})"
        ) from exc

    film = load_film()
    script = _validate_script(film)

    if args.audio_dir is not None:
        audio_dir = args.audio_dir.expanduser().resolve()
        if not audio_dir.is_dir():
            raise SystemExit(f"audio directory does not exist: {args.audio_dir}")
    else:
        audio_dir = DEFAULT_VOICEOVER_DIR
        if not audio_dir.is_dir():
            raise SystemExit(f"voiceover directory does not exist: {audio_dir}")

    for chapter_index in range(len(script)):
        _recorded_path(audio_dir, chapter_index)

    candidate = audio_dir / ALIGNMENT_FILENAME
    if candidate.is_file():
        alignment = candidate
    elif candidate.exists():
        raise SystemExit(f"alignment path is not a file: {candidate}")
    elif args.audio_dir is not None:
        alignment = None
    else:
        raise SystemExit(f"missing required alignment file: {candidate}")

    FFMPEG = _resolve_ffmpeg(args.ffmpeg)

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    subtitle = output.with_suffix(".srt")
    timing_path = args.timing_json.expanduser().resolve() if args.timing_json else None
    if timing_path:
        timing_path.parent.mkdir(parents=True, exist_ok=True)
        if timing_path in {output, subtitle}:
            raise SystemExit("--timing-json must differ from the MP4 and SRT paths")

    with tempfile.TemporaryDirectory(prefix="tabpfn4_day1_motion_") as temp_name:
        temp = Path(temp_name)
        timeline, voice_track = _build_timeline(
            film,
            audio_dir=audio_dir,
            alignment=alignment,
        )
        _activate_sequence(film, timeline, render_frame)
        soundtrack = _mix_soundtrack(
            timeline,
            voice_track,
            temp,
            use_sfx=not args.no_sfx,
        )
        cues = _build_cues(timeline)
        _validate_cues(cues, timeline.total_seconds)

        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".build_") as stage_name:
            stage = Path(stage_name)
            candidate_mp4 = stage / "candidate.mp4"
            candidate_srt = stage / "candidate.srt"
            verify_dir = stage / "verify"
            verify_dir.mkdir()

            _write_srt(candidate_srt, cues)
            timing_doc = _timing_document(timeline, cues)
            timing_text = json.dumps(timing_doc, indent=2, ensure_ascii=False) + "\n"
            _encode(timeline, soundtrack, candidate_mp4)
            _verify_final(
                candidate_mp4,
                timeline,
                min_seconds=args.min_seconds,
                max_seconds=args.max_seconds,
                verify_dir=verify_dir,
            )

            if timing_path:
                _atomic_write_text(timing_path, timing_text)
            os.replace(candidate_mp4, output)
            os.replace(candidate_srt, subtitle)

    print(
        f"wrote {output} ({timeline.total_seconds:.3f}s, {timeline.total_frames} frames)\n"
        f"wrote {subtitle}\n"
        + (f"wrote {timing_path}\n" if timing_path else "")
        + f"sound design: {'off' if args.no_sfx else 'chapter transitions'}"
    )


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from None
