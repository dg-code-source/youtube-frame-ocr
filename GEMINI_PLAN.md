# Incremental Gemini OCR Feedback Plan

## Start / Resume Here

Everything needed to resume is in this repository; chat history is not required.

```bash
cd /mnt/sdcard/Download/code/youtube-frame-ocr
cat GEMINI_PLAN.md
python3 gemini_feedback.py status
python3 gemini_feedback.py next
```

`next` prepares one ready-to-paste prompt in `/tmp/gemini_prompt_<video_id>.txt`.
After Gemini returns a share link, apply it, review, and commit:

```bash
python3 gemini_feedback.py apply --video-id VIDEO_ID --url "https://share.gemini.google/..."
git add feedback/VIDEO_ID.json feedback/VIDEO_ID.md \
  transcripts/VIDEO_ID transcripts/master_transcripts.txt videos.json
git commit -m "Apply Gemini feedback to VIDEO_ID"
git push origin main
```

Persistent state lives in:

- `pipeline/state.json` — completed OCR videos and metadata
- `feedback/` — applied Gemini feedback and notes
- `transcripts/` — corrected and raw OCR transcripts
- `GEMINI_PLAN.md` — this workflow guide

## Goal

Incrementally improve completed OCR transcripts using Gemini corrections, one
video per session. Work can stop after any video and resume later without
losing progress.

## Scope

- **Candidates:** videos marked `done` in `pipeline/state.json`.
- **Corrected:** candidate has `feedback/<video_id>.json`.
- **Pending:** completed video without a feedback file.
- The current 3 skipped videos are excluded until they become eligible.
- Queue state is derived from `pipeline/state.json` and `feedback/`, so there is
  no separate queue file to maintain or commit.

At the time this plan was created:

- 86 completed OCR videos
- 2 already corrected (`Y7Yz2C3i3CM`, `EnRusS1VYGA`)
- 84 pending Gemini feedback

## One-Video Session Loop

Run these commands from the repo root:

```bash
cd /mnt/sdcard/Download/code/youtube-frame-ocr
```

1. **Check progress**

   ```bash
   python3 gemini_feedback.py status
   ```

2. **Prepare the next pending transcript**

   ```bash
   python3 gemini_feedback.py next
   ```

   This writes a ready-to-paste prompt to
   `/tmp/gemini_prompt_<video_id>.txt` and prints the apply command.
   Options:

   ```bash
   python3 gemini_feedback.py next --order newest
   python3 gemini_feedback.py next --video-id VIDEO_ID
   python3 gemini_feedback.py next --out-dir /tmp
   python3 gemini_feedback.py next --print-prompt
   ```

3. **Ask Gemini to correct the transcript**

   Open the generated prompt file, copy its full contents into Gemini, and wait
   for the complete corrected transcript plus a separate notes section.

   - Prefer pasting the full text over a GitHub link; long GitHub retrievals can
     be cut off by Gemini.
   - If Gemini reports a retrieval cutoff, ask it to continue the remaining
     portion or provide the full corrected text in a follow-up conversation.
   - Share the Gemini conversation and copy the `https://share.gemini.google/...`
     link.

4. **Apply the feedback**

   ```bash
   python3 gemini_feedback.py apply --video-id VIDEO_ID --url "https://share.gemini.google/..."
   ```

   Alternative sources:

   ```bash
   python3 gemini_feedback.py apply --video-id VIDEO_ID --file saved.html
   python3 gemini_feedback.py apply --video-id VIDEO_ID --file corrected.txt
   python3 gemini_feedback.py apply --video-id VIDEO_ID --url "..." --no-sync
   python3 gemini_feedback.py apply --video-id VIDEO_ID --url "..." --turn 0
   ```

   The apply command:

   - saves `feedback/<video_id>.json` and `feedback/<video_id>.md`
   - preserves raw OCR in `transcripts/<video_id>/transcript_ocr.txt`
   - writes corrected text to `transcripts/<video_id>/transcript.txt`
   - refreshes `transcripts/master_transcripts.txt` and `videos.json`
   - detects partial Gemini corrections and appends the uncorrected raw tail,
     marking the transcript header `Correction scope: partial`

5. **Review**

   ```bash
   cat feedback/VIDEO_ID.md
   git diff --stat
   head -30 transcripts/VIDEO_ID/transcript.txt
   ```

   Check for:

   - no Gemini notes/headings leaked into `transcript.txt`
   - no unintended truncation; partial corrections are clearly marked
   - corrected text covers the full transcript

6. **Commit and push upstream**

   ```bash
   git add feedback/VIDEO_ID.json feedback/VIDEO_ID.md \
     transcripts/VIDEO_ID transcripts/master_transcripts.txt videos.json
   git commit -m "Apply Gemini feedback to VIDEO_ID"
   git push origin main
   ```

7. **Stop or continue**

   - Stop here: progress is already saved and pushed. Resume later with
     `python3 gemini_feedback.py status`.
   - Continue: run `python3 gemini_feedback.py next` again.

## Pause / Resume Behavior

- This is a human-in-the-loop workflow; there is no background daemon to stop.
- Stopping before applying feedback leaves the video pending, so `next` returns
  the same video next time.
- If applying is interrupted, rerun the same `apply` command; raw OCR remains
  preserved and feedback files are rewritten cleanly.
- If a partial correction is later replaced with a full Gemini correction, run
  `apply` again with the same `--video-id` and new link. The full correction
  replaces the partial version.
- Stored feedback is automatically reapplied during future channel pipeline
  syncs, so reprocessing or syncing will not overwrite Gemini corrections.

## Useful Checks

```bash
# Progress summary and next 10 pending videos
python3 gemini_feedback.py status

# Show all pending videos in newest-first order
python3 gemini_feedback.py status --order newest --limit 0

# Verify local state and upstream sync
git status --short
git log --oneline -5
```
