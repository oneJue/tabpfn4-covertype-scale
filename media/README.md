# Film and figures

[Download the finished film (MP4 · 1:43)](https://raw.githubusercontent.com/oneJue/tabpfn4-covertype-scale/b1a50950e7b55602289743527aa69d381a2717d0/tabpfn4_covertype_story.mp4) · [English subtitles](day1.srt) · [Storyboard](storyboard.jpg)

The film starts with a taxi ride and then visits a forest plot. Both the film and the [two-case overview](overview.png) read the published case results through [records.py](records.py); neither runs a model. The [scene renderer](scenes.py) combines those records with the [narration script](narration.json). The [encoder](build_film.py) aligns the visuals and subtitles to the [seven recorded voice tracks](voiceover/).

From the repository root, with the main Python dependencies installed:

```bash
.venv/bin/python media/overview.py       # rebuild the README figure only
.venv/bin/python media/build_film.py     # rebuild media/day1.mp4 and media/day1.srt
```

The film build uses system `ffmpeg`, or install the bundled encoder with `.venv/bin/python -m pip install -r media/requirements-video.txt`. It uses the checked-in audio offline. `--no-sfx` omits the scene-transition sounds; `--output /path/to/film.mp4` writes a separate copy.

To change the narration, edit [narration.json](narration.json), run `uv run --script media/record_voiceover.py`, then rebuild. Recording new takes downloads the pinned Kokoro model on first use; it is not part of reproducing the results or rebuilding from the saved audio.
