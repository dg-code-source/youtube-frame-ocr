# Gemini Workflow Reference

Stored workflow locations:

- `/mnt/sdcard/Download/code/START_HERE.md` — quick entry point
- `/mnt/sdcard/Download/code/youtube-frame-ocr/GEMINI_PLAN.md` — full resumable guide
- Top of `README.md` — “Resume Work (Start Here)” section
- `GEMINI_REFERENCE.md` — this reference

## Invoke the Gemini workflow

```bash
cd /mnt/sdcard/Download/code/youtube-frame-ocr

# 1. See progress and next pending videos
python3 gemini_feedback.py status

# 2. Generate the next ready-to-paste prompt
python3 gemini_feedback.py next

# 3. After Gemini gives a share link, apply it
python3 gemini_feedback.py apply --video-id VIDEO_ID --url "https://share.gemini.google/..."

# 4. Review and submit
git add feedback/VIDEO_ID.json feedback/VIDEO_ID.md \
  transcripts/VIDEO_ID transcripts/master_transcripts.txt videos.json
git commit -m "Apply Gemini feedback to VIDEO_ID"
git push origin main
```

No chat history is needed: progress lives in `pipeline/state.json`, `feedback/`, and `transcripts/`.
