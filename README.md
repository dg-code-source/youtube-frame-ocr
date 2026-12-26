# youtube-frame-ocr

Extract text from videos that have no transcript, by OCR-ing the video frames.
Works with YouTube URLs (downloaded with `yt-dlp`) or local video files.

Typical use case: discourse/lecture/pravachan videos where the speaker's text is shown as slides or text overlays on the video, but no captions exist.

## Resume Work (Start Here)

```bash
cd /mnt/sdcard/Download/code/youtube-frame-ocr

# Channel OCR pipeline (remaining/skipped videos)
python3 pipeline.py --dry-run
python3 pipeline.py --limit 0

# Incremental Gemini feedback workflow
cat GEMINI_PLAN.md
python3 gemini_feedback.py status
python3 gemini_feedback.py next
```

## Features

- YouTube URL or local video input
- Automatic slide/frame change detection (pixel diff sampling)
- Configurable crop region (pixels or percentages)
- Text colour masking:
  - `auto` — detects coloured text on dark backgrounds, or dark neutral text on light backgrounds
  - `none` — grayscale/autocontrast fallback
  - explicit colours: `yellow`, `white`, `red`, `green`, `blue`, `orange`, `cyan`, `magenta`, or `#rrggbb`
- Tesseract OCR with confidence filtering, punctuation-safe cleanup, and word/line boxes
- Automatic tight text crop, deskew, CLAHE/adaptive/gray preprocessing, and Lanczos upscaling
- Optional comparison/merging of multiple Tesseract PSM modes (`--psms`)
- Second offline OCR engine: RapidOCR (PP-OCRv6 detection + Devanagari PP-OCRv5 recognition) on the tight text frame
- Third offline OCR pass: Tesseract with the `tessdata_best` Hindi model, run on every slide
- Geometry-aware line alignment and line-level adjudication: majority vote, weighted character consensus, and calibrated heuristic tie-break
- Low-agreement retry using an alternate preprocessing variant
- Conservative Devanagari post-correction using a bundled Hindi lexicon (`models/hindi_dict/hi_IN.dic`)
- Cross-slide deduplication and repeated title-card removal
- Gemini OCR feedback import/overlay: corrected discourse text is applied while raw OCR is preserved
- Outputs:
  - `transcript.txt` — single merged document (corrected version when Gemini feedback exists)
  - `transcript_ocr.txt` — original OCR transcript retained when feedback is applied
  - `transcript_timestamped.txt` — slides with `[MM:SS]` timestamps
  - `slides.json` — per-slide metadata and text
  - `ocr_comparison.json` — per-slide Tesseract/RapidOCR/Tesseract-best texts, confidences, decisions and reasons
  - `disagreement_report.txt` — human-readable list of lines where the engines differed
  - `slides/` — extracted key frames

## Requirements

System tools:

- `ffmpeg` and `ffprobe`
- `tesseract` + the language data you need (e.g. `tesseract-ocr-hin` for Hindi)
- `yt-dlp` (only for YouTube URLs)

Python packages: `numpy`, `Pillow`, `opencv-python-headless` (for tight crop/deskew/adaptive threshold), and for the default second OCR engine:
`rapidocr` and `onnxruntime` (RapidOCR downloads its ONNX models on first use).

Hindi post-correction uses `models/hindi_dict/hi_IN.dic` (from the LibreOffice Hindi Hunspell dictionary).

Third OCR pass model: `models/tessdata_best/hin.traineddata` (Hindi, from Tesseract `tessdata_best`).
The third pass is disabled automatically when that file is missing, for non-Hindi languages, or with `--third-engine none`.

### Install (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y ffmpeg tesseract-ocr tesseract-ocr-hin python3 python3-pip
pip install -r requirements.txt yt-dlp
# or, on PEP 668 systems: pip install --break-system-packages -r requirements.txt yt-dlp
```

### Install (Termux/PRoot)

```bash
pkg install ffmpeg tesseract tesseract-data-hin python
pip install -r requirements.txt yt-dlp
```

Check available OCR languages with `tesseract --list-langs`.

## Usage

YouTube video, Hindi text on the right side of a 1280x720 frame:

```bash
python3 yt_frame_ocr.py "https://www.youtube.com/watch?v=EnRusS1VYGA" \
  -o out --lang hin \
  --crop 38%:4%:61%:90% \
  --text-color yellow,white
```

Local file with automatic colour detection:

```bash
python3 yt_frame_ocr.py lecture.mp4 -o out --lang hin+eng --crop 0:0:100%:100%
```

Full-frame video with English slides:

```bash
python3 yt_frame_ocr.py video.mp4 -o out --lang eng
```

Run `python3 yt_frame_ocr.py --help` for all options.

## Options

| Option | Default | Description |
|---|---|---|
| `input` | required | YouTube URL or local video path |
| `-o`, `--output` | `out` | Output directory |
| `-l`, `--lang` | `eng` | Tesseract languages, e.g. `hin`, `hin+eng` |
| `--psm` | `6` | Tesseract page segmentation mode |
| `--crop` | full frame | Text region `X:Y:W:H` (pixels or percent, e.g. `38%:4%:61%:90%`) or `auto` to detect from yellow/white text |
| `--text-color` | `auto` | `auto`, `none`, or comma-separated colour names/hex |
| `--color-tol` | `100` | RGB distance tolerance for explicit colours |
| `--bg-distance` | `90` | Distance from background median for `auto` |
| `--mask-margin` | `1.5` | Percent border of crop ignored while masking |
| `--scale` | `3` | Upscale factor before OCR (Lanczos) |
| `--preprocess-variant` | `mask` | Tesseract preprocessing: `mask`, `gray`, or `adaptive` |
| `--no-tight-crop` | off | Disable automatic tight crop around text |
| `--no-deskew` | off | Disable automatic skew correction |
| `--psms` | single `--psm` | Comma-separated Tesseract PSMs to run and merge (e.g. `4,6`) |
| `--low-agreement-threshold` | `0.72` | Retry Tesseract with an alternate preprocessing variant below this engine agreement |
| `--retry-variant` | `gray` | Alternate variant for low-agreement retry (`none`, `mask`, `gray`, `adaptive`) |
| `--post-correct` | `lexicon` | Devanagari correction: `off`, `patterns`, or `lexicon` (restricted confusion-pair repair) |
| `--hindi-dict` | `models/hindi_dict/hi_IN.dic` | Hindi Hunspell `.dic` file for post-correction |
| `--interval` | `1.0` | Seconds between sampled frames for change detection |
| `--change-threshold` | `0.01` | Fraction of changed pixels needed to treat a frame as a new slide |
| `--dedupe-threshold` | `0.9` | Similarity above which consecutive OCR results are merged |
| `--min-conf` | `45` | Minimum Tesseract word confidence (0–100) |
| `--second-engine` | `rapidocr` | Second OCR engine (`rapidocr` or `none`); RapidOCR is used for Hindi (`hin`) |
| `--min-conf-rapid` | `0.45` | Minimum RapidOCR line confidence (0–1) |
| `--third-engine` | `tessdata-best` | Third OCR pass (`tessdata-best` or `none`); Tesseract with `tessdata_best` Hindi model, run on every slide |
| `--third-tessdata-dir` | `models/tessdata_best` | Directory containing `hin.traineddata` for the third pass |
| `--min-letter-ratio` | `0.6` | Drop lines with fewer letters/marks relative to other characters |
| `--max-height` | `720` | Max download height for YouTube |
| `--format` | auto | Custom `yt-dlp` format selector |
| `--cookies` | none | Cookies file for `yt-dlp` |
| `--keep-download` | off | Save downloaded video into output directory |
| `--keep-work` | off | Keep temporary sampled frames |

## How it works

1. Downloads the video (video-only stream, up to `--max-height`) or opens a local file.
2. Samples frames every `--interval` seconds, cropped to `--crop`, and selects frames whose pixels changed enough (`--change-threshold`) to indicate new text.
3. Extracts those frames at full resolution.
4. Tight-crops to the text region (unless `--no-tight-crop`), deskews (unless `--no-deskew`), builds the selected preprocessing variant (`--preprocess-variant`), removes a small border margin, and upscales.
5. Runs Tesseract (`--lang`, `--psm`/`--psms`) on the processed image and keeps words above `--min-conf`; line/word boxes are preserved and multiple PSM runs are merged per line.
6. Runs RapidOCR (detection + Devanagari recognition) on the tight text frame, groups boxes into lines, and keeps lines above `--min-conf-rapid`.
7. Runs a third Tesseract pass with the `tessdata_best` Hindi model on every slide.
8. Aligns lines from all OCR passes by geometry and text using sequence alignment, adjudicates differences by majority vote, weighted character consensus, or calibrated heuristic tie-break, and records every decision.
9. Retries Tesseract with an alternate preprocessing variant when cross-engine agreement is low, keeping the retry if agreement improves.
10. Applies conservative Hindi post-correction (pattern cleanup plus restricted lexicon confusion-pair repair), cleans OCR lines, and merges consecutive/near-duplicate slides (`--dedupe-threshold`).
11. Writes merged/timestamped transcripts plus `ocr_comparison.json` and `disagreement_report.txt`.

## Tips

- Cropping to just the text box gives much cleaner OCR than full-frame, especially when the video also shows a speaker, logos, or moving backgrounds.
- `--text-color yellow,white` is usually cleaner than `auto` when your slides use known colours. Use `auto` when colours vary.
- If slides change slowly with fades, increase `--interval` or lower `--change-threshold` slightly.
- If a slide's text is missed, try `--preprocess-variant gray` or `--adaptive`, `--psms 4,6`, or a tighter `--crop`.
- Use `--post-correct patterns` if lexicon repair ever over-corrects; use `--post-correct off` for raw adjudicated text.
- OCR is not perfect; expect occasional spelling errors or stray short lines.

## Benchmark

`benchmark/labeled_lines.jsonl` contains 100 manually corrected lines (Tesseract/RapidOCR/Tesseract-best candidates and final output).
Evaluate CER for engines, adjudication decisions, and per-video results:

```bash
python3 benchmark/evaluate.py --output benchmark/metrics.json
python3 benchmark/evaluate.py --post-correct lexicon --output benchmark/postcorrect_metrics.json
```

## Gemini OCR feedback

For an incremental, resumable one-video-at-a-time workflow, see
[`GEMINI_PLAN.md`](GEMINI_PLAN.md).

Track progress and prepare the next prompt:

```bash
python3 gemini_feedback.py status
python3 gemini_feedback.py next
# writes /tmp/gemini_prompt_<video_id>.txt for pasting into Gemini
```

Import a shared Gemini chat that corrects an OCR transcript:

```bash
python3 gemini_feedback.py apply --video-id Y7Yz2C3i3CM --url "https://share.gemini.google/..."
```

The command extracts the embedded Gemini conversation, detects the target video when `--video-id` is omitted,
stores the full feedback (corrected text, notes, source URL) in `feedback/<video_id>.json` plus a short
`feedback/<video_id>.md`, and overlays the corrected text onto `transcripts/<video_id>/transcript.txt`.
The raw OCR text is preserved as `transcript_ocr.txt`; `videos.json`, the index, and
`master_transcripts.txt` are refreshed automatically. Existing feedback is reapplied whenever the pipeline
re-syncs transcript artifacts, so a later pipeline run will not overwrite corrections.
If Gemini reports a retrieval cutoff or returns a substantially shorter correction, the uncorrected raw
tail is appended automatically and the transcript header marks the correction as partial.

Saved share HTML or plain corrected text files are also accepted with `--file` (or as the positional source).
Use `--turn` to select a specific Gemini conversation turn and `--no-sync` to only save feedback.

## Limitations

- Only works on text that is visibly rendered in the video frames (no audio transcription).
- OCR quality depends on frame resolution, font, contrast, and language data.
- Moving backgrounds or multi-coloured backgrounds may produce noise with `auto` masking; prefer explicit `--text-color` or a tighter crop.

## Channel pipeline (incremental, resumable)

`pipeline.py` runs the OCR tool over a whole YouTube channel in an incremental,
pausable way. Plan: `pipeline/PLAN.md`. Settings: `pipeline/config.json`.
Progress is tracked in git (`pipeline/state.json`, `pipeline/progress.md`).

Default channel: `@SwamiSharnanandJiMaharaj` — all videos older than the current
calendar year are processed (uploads from the current year are skipped and
re-evaluated in later years).

```bash
# Discover channel videos and show the pending plan (no OCR)
python3 pipeline.py --dry-run

# Process up to 3 pending videos; safe to stop with Ctrl+C and re-run
python3 pipeline.py --limit 3

# Retry failed videos
python3 pipeline.py --retry-failed --limit 1

# Process one specific video ID
python3 pipeline.py --video-id fTQassXOzHk

# Reprocess a completed video (e.g. after changing crop/OCR settings)
python3 pipeline.py --video-id fTQassXOzHk --force --limit 1

# Use custom output directory / no git (testing)
python3 pipeline.py --no-git --output /tmp/ocr_out --limit 1
```

Outputs go to `pipeline/config.json` -> `output_dir` (default
`/mnt/sdcard/Download/code/video/pipeline_out`):

- `<video_id>/transcript.txt`
- `<video_id>/transcript_timestamped.txt`
- `<video_id>/slides.json`
- `<video_id>/ocr_comparison.json`
- `<video_id>/disagreement_report.txt`
- `<video_id>/slides/`
- `master_transcripts.txt` — combined document of all completed videos

The default config uses `"crop": "auto"`, which detects the text region per
video (so both right-side slide layouts and full-width slide layouts work).

After each video the pipeline atomically saves `pipeline/state.json` and
`pipeline/progress.md`, rebuilds the master document, and commits/pushes the
progress files to git. Interrupted videos are retried on the next run.

### Text outputs stored in git

The pipeline also mirrors text-only outputs into the repository (never videos
or extracted frames):

- `videos.json` — full channel video list with metadata, status, and links to stored transcripts/reports
- `transcripts/index.md` — human-readable video/transcript index
- `transcripts/<video_id>/transcript.txt`
- `transcripts/<video_id>/transcript_timestamped.txt`
- `transcripts/<video_id>/ocr_comparison.json`
- `transcripts/<video_id>/disagreement_report.txt`
- `transcripts/master_transcripts.txt`

Raw videos, extracted `slides/` frames, and the local `pipeline_out/` directory
are not committed (and are excluded by `.gitignore`).
