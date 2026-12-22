# Channel OCR Pipeline Plan

## Goal

Incrementally extract Hindi text from all eligible videos on the channel
[Swami Sharnanand Ji Maharaj](https://www.youtube.com/@SwamiSharnanandJiMaharaj/videos)
using frame OCR, with resumable/pausable runs and progress tracked in git.

## Scope / Eligibility

- Source: channel **Videos** tab (`pipeline/config.json` -> `channel_url`).
- **Skip videos uploaded in the current calendar year** (2026 at the time of setup).
  Previously skipped videos are re-evaluated automatically in later years.
- Older uploads (upload year < current year) are eligible.
- Videos with unknown upload date are skipped until a date is resolved.
- Already completed videos are never reprocessed.
- Failed videos are skipped by default and can be retried with `--retry-failed`.

## Pipeline Steps

1. **Discover**: list channel videos with `yt-dlp --flat-playlist`; fetch/cached
   upload date, title, and duration for any new videos.
2. **Plan**: compute eligible/pending/skipped status; write `pipeline/progress.md`.
3. **Process** (oldest first by default): for each pending video, run
   `yt_frame_ocr.py` into `<output_dir>/<video_id>/` with settings from config.
   The default `crop: auto` detects the text region per video from yellow/white
   text pixels, so layouts that differ from the usual right-side slide box work.
4. **Checkpoint**: after each completed/failed video, atomically update
   `pipeline/state.json` and `pipeline/progress.md`, then commit and push to git.
5. **Master document**: rebuild `<output_dir>/master_transcripts.txt` after each
   video from all completed transcripts, grouped chronologically by upload date.

## Pause / Resume

- State is saved after every video; stopping with `Ctrl+C` is safe.
- An interrupted video is not marked done; its partial output directory is
  deleted and the video is processed again on the next run.
- `--limit N` processes at most N videos per invocation.
- Re-running the same command resumes with the next pending video.

## Outputs (outside git)

Default output root: `/mnt/sdcard/Download/code/video/pipeline_out`

- `<video_id>/transcript.txt` — merged transcript
- `<video_id>/transcript_timestamped.txt` — slides with `[MM:SS]` timestamps
- `<video_id>/slides.json` — structured slide text
- `<video_id>/slides/` — extracted key frames
- `master_transcripts.txt` — combined document of all completed videos

## Git-tracked Files

- `pipeline.py` — pipeline runner
- `pipeline/config.json` — channel + OCR + git settings
- `pipeline/PLAN.md` — this plan
- `pipeline/state.json` — machine-readable discovery + progress state
- `pipeline/progress.md` — generated human-readable progress table

Media, extracted transcripts, and frames are not committed.

## Commands

```bash
# Initialize / refresh discovery and show plan without OCR
python3 pipeline.py --dry-run

# Process up to 3 pending videos (resumable)
python3 pipeline.py --limit 3

# Retry failed videos
python3 pipeline.py --retry-failed --limit 1

# Process a specific video ID
python3 pipeline.py --video-id VIDEO_ID

# Reprocess a completed video with current settings
python3 pipeline.py --video-id VIDEO_ID --force --limit 1

# Run without committing/pushing (for testing)
python3 pipeline.py --no-git --limit 1
```
