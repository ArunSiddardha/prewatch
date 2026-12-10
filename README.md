# prewatch

[![CI](https://github.com/ArunSiddardha/prewatch/actions/workflows/ci.yml/badge.svg)](https://github.com/ArunSiddardha/prewatch/actions/workflows/ci.yml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/ArunSiddardha/prewatch/blob/main/LICENSE)

**Watch your video before your audience does.**

prewatch is open-source video QC. Point it at a rendered video and it finds the mistakes a viewer would notice: text cut off at the edge, text hidden under the Shorts / Reels / TikTok buttons, captions that are late or say the wrong word, black or frozen picture, audio that is too quiet or cut mid-word. Every finding has a timestamp, a reason and, for picture problems, the frame with the problem boxed in red.

It runs on your machine. Nothing is uploaded.

![prewatch finds the mistakes in a Short, then passes the fixed version](https://raw.githubusercontent.com/ArunSiddardha/prewatch/main/docs/demo/demo.gif)

```bash
pipx install "prewatch[all] @ git+https://github.com/ArunSiddardha/prewatch"   # needs FFmpeg; PyPI release coming
prewatch check my_short.mp4 --platform shorts
```

```
prewatch  bad_short.mp4  1080x1920 30 fps 14.0 s  profile: shorts

  FAIL  whole video     integrated loudness -28.0 LUFS is 14.0 LU quieter than the YouTube Shorts target of -14 LUFS
  FAIL  00:00.0-00:00.6 video opens on black for 0.6 s
  FAIL  00:02.0-00:05.5 text "SUBSCRIBEN" touches the right edge of the frame and may be cut off
  FAIL  00:02.0-00:09.0 text "Link in bio for the full guide" sits under the YouTube Shorts channel and title area (100% of it covered)
  WARN  00:02.5-00:04.0 silence for 1.5 s mid-video
  WARN  00:03.0-00:03.5 "These ten tipswill change how you editv..." is on screen about 0.5 s; 51 characters need about 3.0 s to read
  WARN  00:04.0-00:06.5 caption says "Today we rest the video checker." but the speech says "Today we test the video checker." (rest → test)
  WARN  00:05.7-00:08.0 silence for 2.3 s mid-video
  WARN  00:07.0-00:09.5 picture frozen for 2.5 s
  WARN  00:09.5-00:11.0 caption "Every mistake gets a timestamp." shows 1.50 s late
  WARN  00:10.8-00:11.2 sudden loud moment: 10 LU above the video's level

  FAIL  4 errors, 7 warnings  (6.5 s)
  report: bad_short-prewatch/report.html
```

That is real output on the test video built by `tests/fixtures.py`, which has those mistakes planted on purpose (OCR typos such as "SUBSCRIBEN" included: text that runs off the frame cannot be read whole).

## Tested on real videos

Before release, prewatch was run on 26 published YouTube Shorts and two long videos from one channel. False alarms were the main thing we tuned out:

- 26 Shorts: no errors, about one warning each, most of them worth a look.
- It found real problems in videos that had already been published: a final caption covered by the end card after half a second, and a column of numbers sitting where the Shorts like and comment buttons go.
- A 12-minute 4K explainer: 3 findings, all labels on 3D objects that the framing cuts off.
- Screen recordings are the weak spot. Scrolling web pages are full of small text, so the reading-time check gets noisy; use `--skip text` for those for now.

## What it checks

| Check | How | Needs |
|---|---|---|
| Black opening, black or frozen stretches, flat first frame | FFmpeg `blackdetect` / `freezedetect` | FFmpeg |
| Loudness and true peak against the platform target | FFmpeg `ebur128` (EBU R128 / ITU BS.1770) | FFmpeg |
| Sudden loud moments, dead air, clipping, audio cut at the start or end | FFmpeg + NumPy | FFmpeg |
| Text cut off at the frame edge | OCR on sampled frames ([RapidOCR](https://github.com/RapidAI/RapidOCR)) | `prewatch[ocr]` |
| Text under the platform's UI (Shorts, Reels, TikTok) | OCR boxes against an open UI-zone data file | `prewatch[ocr]` |
| Text on screen too briefly to read | OCR text events, about 17 characters per second | `prewatch[ocr]` |
| Captions late or early, captions that say the wrong words | Speech with word timings ([faster-whisper](https://github.com/SYSTRAN/faster-whisper)), compared with an SRT/VTT file or with captions burned into the picture | `prewatch[asr]` (+ `[ocr]` for burned-in) |

## Use it in a pipeline

```bash
prewatch check out.mp4 --json            # machine-readable report on stdout
prewatch check out.mp4 --strict          # exit 1 on warnings too
```

Exit codes: `0` pass, `1` problems found, `2` could not run. A `report.json` and a self-contained `report.html` are written next to the video (or to `--out`).

From Python:

```python
import prewatch
rep = prewatch.check("out.mp4", "reels", captions="out.srt")
rep.passed, rep.findings
```

## Let your agent check its own videos (MCP)

If an AI agent renders your videos, give it prewatch so it checks its work before publishing:

```bash
pipx install "prewatch[all] @ git+https://github.com/ArunSiddardha/prewatch"
claude mcp add prewatch -- prewatch-mcp          # Claude Code; any MCP client works
```

The agent gets a `check_video` tool that returns pass/fail, every finding with its timestamp, and the report paths.

## GitHub Action

```yaml
- uses: ArunSiddardha/prewatch@v0
  with:
    videos: "out/*.mp4"
    platform: shorts
```

Each finding becomes an error or warning annotation on the run, the job fails on errors, and the HTML reports are uploaded as an artifact.

## What it does not do (yet)

- **UI zones are approximate.** No platform publishes official margins for organic posts. The numbers in `src/prewatch/zones/profiles.json` are conservative estimates with their sources. Corrections with a phone screenshot are very welcome.
- **OCR misses** very small, stylised or low-contrast text, and text that is only half on screen may not be read at all.
- **Speech recognition** is best in English. Other languages work but need testing; pass `--language`.
- **AI-video artefacts** (morphing hands, flicker) are not checked. Current models are not reliable at it, and a noisy check is worse than none.
- **Burned-in captions only warn.** They are read with OCR from 2 frames a second, so their timing is approximate and OCR can misread. A caption file (`--captions`) is exact and can fail a video.

## Develop

```bash
uv venv && uv pip install -e ".[all,dev]"
python tests/fixtures.py tests/_fixtures   # builds the test videos (needs FFmpeg with drawtext)
pytest
```

## Licence

Apache-2.0. prewatch calls FFmpeg as a separate program and uses RapidOCR (Apache-2.0) and faster-whisper (MIT) as libraries.
