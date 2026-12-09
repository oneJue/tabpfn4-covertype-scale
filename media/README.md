# Film and figures

[Film (MP4 · 1:43)](day1.mp4) · [English subtitles](day1.srt) · [Seven-scene storyboard](storyboard.jpg)

The film follows the taxi experiment, then asks what the same scaling test reveals about forest cover. Both the film and the [two-case overview](overview.png) read the saved experiment records. Neither needs an API key or runs a model.

From the repository root, after [installing the project dependencies](../README.md#reproduce-either-case):

```bash
.venv/bin/python media/overview.py       # writes overview.png
.venv/bin/python media/build_film.py     # writes day1.mp4 and day1.srt under media/
```

The film build uses `ffmpeg`. If it is not on your path, install the pinned bundled encoder with `.venv/bin/python -m pip install -r media/requirements-video.txt`. The [saved recordings and cue times](voiceover/) are all the audio inputs the build needs.

To revise the voiceover, edit the [narration script](narration.json), run `uv run --script media/record_voiceover.py`, then rebuild the film. Only recording new takes needs the Kokoro model download.
