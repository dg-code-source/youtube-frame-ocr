#!/usr/bin/env python3
"""Incremental, resumable channel OCR pipeline.

Discovers videos on a YouTube channel, skips uploads from the current calendar
year, runs yt_frame_ocr.py for eligible videos, and checkpoints plan/progress
to git after every video.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import gemini_feedback

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = REPO_DIR / "pipeline" / "config.json"
DEFAULT_STATE = REPO_DIR / "pipeline" / "state.json"
DEFAULT_PROGRESS = REPO_DIR / "pipeline" / "progress.md"
DEFAULT_VIDEOS_JSON = REPO_DIR / "videos.json"
TRANSCRIPTS_DIR = REPO_DIR / "transcripts"
OCR_SCRIPT = REPO_DIR / "yt_frame_ocr.py"


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fmt_duration(seconds):
    if seconds is None:
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return "%d:%02d:%02d" % (h, m, s)
    return "%d:%02d" % (m, s)


def fmt_date(upload_date):
    if not upload_date or len(upload_date) < 8:
        return "unknown"
    return "%s-%s-%s" % (upload_date[:4], upload_date[4:6], upload_date[6:8])


def upload_year(video):
    d = video.get("upload_date") or ""
    if len(d) >= 4 and d[:4].isdigit():
        return int(d[:4])
    return None


def load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_text_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def run_ytdlp(args, timeout=None):
    proc = subprocess.run(["yt-dlp", "--no-warnings"] + args,
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError("yt-dlp failed: %s" % (proc.stderr.strip() or proc.stdout.strip()))
    return proc.stdout


def parse_flat_line(line):
    parts = line.split("\t")
    if len(parts) < 2 or not parts[0].strip():
        return None
    vid = parts[0].strip()
    title = parts[1].strip() if len(parts) > 1 else ""
    duration = None
    if len(parts) > 2 and parts[2].strip().isdigit():
        duration = int(parts[2].strip())
    return {"id": vid, "title": title, "duration": duration}


def flat_list(channel_url):
    out = run_ytdlp(["--flat-playlist", "--print",
                     "%(id)s\t%(title)s\t%(duration)s", channel_url])
    entries = []
    for line in out.splitlines():
        e = parse_flat_line(line)
        if e:
            entries.append(e)
    return entries


def parse_meta_line(line):
    parts = line.split("\t")
    if len(parts) < 3:
        return None
    vid = parts[0].strip()
    date = parts[1].strip()
    title = "\t".join(parts[2:-1]) if len(parts) > 3 else parts[2].strip()
    duration = None
    if len(parts) >= 4 and parts[-1].strip().isdigit():
        duration = int(parts[-1].strip())
    return {
        "id": vid,
        "upload_date": date if date.isdigit() and len(date) == 8 else None,
        "title": title,
        "duration": duration,
    }


def full_metadata(channel_url):
    out = run_ytdlp(["--skip-download", "--print",
                     "%(id)s\t%(upload_date)s\t%(title)s\t%(duration)s", channel_url])
    meta = {}
    for line in out.splitlines():
        m = parse_meta_line(line)
        if m:
            meta[m["id"]] = m
    return meta


def single_metadata(video_id):
    url = "https://www.youtube.com/watch?v=" + video_id
    out = run_ytdlp(["--skip-download", "--print",
                     "%(id)s\t%(upload_date)s\t%(title)s\t%(duration)s", url])
    for line in out.splitlines():
        m = parse_meta_line(line)
        if m:
            return m
    return None


def merge_video_record(videos, entry, meta=None):
    vid = entry["id"]
    rec = videos.get(vid)
    if rec is None:
        rec = {"id": vid, "title": "", "upload_date": None, "duration": None}
        changed = True
    else:
        changed = False
    source = dict(entry)
    if meta:
        source.update({k: v for k, v in meta.items() if v})
    for key in ("title", "duration", "upload_date"):
        val = source.get(key)
        if val and rec.get(key) != val:
            rec[key] = val
            changed = True
    if "status" not in rec:
        rec["status"] = "pending"
    if "attempts" not in rec:
        rec["attempts"] = 0
    videos[vid] = rec
    return changed


def discover(state, config, use_git):
    entries = flat_list(config["channel_url"])
    videos = state.setdefault("videos", {})
    changed = False

    for e in entries:
        if merge_video_record(videos, e):
            changed = True

    need_meta = [e for e in entries
                 if not videos[e["id"]].get("upload_date")
                 and videos[e["id"]].get("status") != "done"]
    if need_meta:
        log("Fetching metadata for %d new/incomplete video(s)..." % len(need_meta))
        if len(need_meta) > 5:
            meta = full_metadata(config["channel_url"])
        else:
            meta = {}
            for e in need_meta:
                m = single_metadata(e["id"])
                if m:
                    meta[e["id"]] = m
        for e in entries:
            if merge_video_record(videos, e, meta.get(e["id"])):
                changed = True

    state["channel_url"] = config["channel_url"]
    return changed


def video_status(video, current_year, exclude_current_year):
    status = video.get("status", "pending")
    if status == "done":
        return "done"
    if status == "failed":
        return "failed"
    year = upload_year(video)
    if year is None:
        return "unknown-date"
    if exclude_current_year and year >= current_year:
        return "skipped-current-year" if year == current_year else "skipped-future"
    return "pending"


STATUS_LABEL = {
    "done": "done",
    "failed": "failed",
    "pending": "pending",
    "unknown-date": "skipped (unknown date)",
    "skipped-current-year": "skipped (current year)",
    "skipped-future": "skipped (future)",
}


def eligibility_counts(videos, current_year, exclude_current_year):
    counts = {"done": 0, "failed": 0, "pending": 0, "unknown-date": 0,
              "skipped-current-year": 0, "skipped-future": 0}
    for v in videos.values():
        counts[video_status(v, current_year, exclude_current_year)] += 1
    return counts


def select_candidates(videos, current_year, exclude_current_year, retry_failed, order, force=False):
    candidates = []
    for v in videos.values():
        st = video_status(v, current_year, exclude_current_year)
        if st == "pending" or (retry_failed and st == "failed") or (force and st == "done"):
            candidates.append(v)
    if order == "newest":
        candidates.sort(key=lambda v: (v.get("upload_date") or "", v["id"]), reverse=True)
    else:
        candidates.sort(key=lambda v: (v.get("upload_date") or "", v["id"]))
    return candidates


def render_progress(state, config, current_year):
    video_map = state.get("videos", {})
    videos = list(video_map.values())
    exclude_current = config.get("exclude_current_year", True)
    counts = eligibility_counts(video_map, current_year, exclude_current)
    total = len(videos)

    lines = [
        "# Channel OCR Pipeline Progress",
        "",
        "- Channel: %s" % config["channel_url"],
        "- Last updated: %s" % state.get("updated_at", "unknown"),
        "- Rule: %s" % (
            "skip videos uploaded in current calendar year (%d); process older uploads" % current_year
            if exclude_current else "process all uploads"),
        "- Output directory: `%s`" % config["output_dir"],
        "",
        "## Counts",
        "",
        "| Metric | Count |",
        "|---|---:|",
        "| Discovered | %d |" % total,
        "| Done | %d |" % counts["done"],
        "| Pending (eligible) | %d |" % counts["pending"],
        "| Failed (retry with --retry-failed) | %d |" % counts["failed"],
        "| Skipped (current year) | %d |" % counts["skipped-current-year"],
        "| Skipped (future) | %d |" % counts["skipped-future"],
        "| Skipped (unknown date) | %d |" % counts["unknown-date"],
        "",
        "## Videos",
        "",
        "| Status | Uploaded | Duration | Video | Title | Details |",
        "|---|---|---|---|---|---|",
    ]

    def sort_key(v):
        return (v.get("upload_date") or "00000000", v["id"])

    for v in sorted(videos, key=sort_key, reverse=True):
        st = video_status(v, current_year, exclude_current)
        label = STATUS_LABEL.get(st, st)
        if st == "done":
            details = "%s slides, processed %s" % (v.get("slides", "?"), v.get("processed_at", "?"))
        elif st == "failed":
            details = "attempts: %s; error: %s" % (
                v.get("attempts", 0), (v.get("error") or "").replace("|", "/").replace("\n", " ")[:120])
        elif st == "pending":
            details = "queued"
        else:
            details = "-"
        title = (v.get("title") or "").replace("|", "\\|").replace("\n", " ")
        link = "https://www.youtube.com/watch?v=%s" % v["id"]
        lines.append("| %s | %s | %s | [%s](%s) | %s | %s |" % (
            label, fmt_date(v.get("upload_date")), fmt_duration(v.get("duration")),
            v["id"], link, title, details))
    lines.append("")
    return "\n".join(lines)


def rebuild_master(output_root, state, current_year):
    output_root = Path(output_root)
    videos = [v for v in state.get("videos", {}).values() if v.get("status") == "done"]
    videos.sort(key=lambda v: (v.get("upload_date") or "00000000", v["id"]))
    sections = []

    for v in videos:
        transcript_path = output_root / v["id"] / "transcript.txt"
        if not transcript_path.is_file():
            log("Warning: missing transcript for completed video %s: %s" % (v["id"], transcript_path))
            continue
        text = transcript_path.read_text(encoding="utf-8")
        feedback = gemini_feedback.load_feedback(v["id"])
        if feedback:
            text = gemini_feedback.build_corrected_transcript(text, feedback)
        body = text
        marker = "=" * 60
        if marker in text:
            body = text.split(marker, 1)[1].lstrip("\n")
        title = v.get("title") or v["id"]
        header = [
            "=" * 72,
            "%s" % title,
            "Video: https://www.youtube.com/watch?v=%s" % v["id"],
            "Uploaded: %s | Duration: %s | OCR language: %s" % (
                fmt_date(v.get("upload_date")), fmt_duration(v.get("duration")),
                v.get("ocr_language", "?")),
            "=" * 72,
            "",
        ]
        sections.append("\n".join(header) + body.rstrip() + "\n")

    output_root.mkdir(parents=True, exist_ok=True)
    master = output_root / "master_transcripts.txt"
    write_text_atomic(master, "\n\n".join(sections).rstrip() + "\n" if sections else "")
    return master


def sync_text_artifacts(output_root, state, config, current_year, enabled=True):
    if not enabled:
        return []
    output_root = Path(output_root)
    exclude_current = config.get("exclude_current_year", True)
    video_map = state.get("videos", {})
    exported = []
    entries = []
    for v in sorted(video_map.values(),
                    key=lambda x: (x.get("upload_date") or "00000000", x["id"])):
        vid = v["id"]
        st = video_status(v, current_year, exclude_current)
        rel_dir = Path("transcripts") / vid
        names = {
            "transcript": "transcript.txt",
            "transcript_timestamped": "transcript_timestamped.txt",
            "ocr_comparison": "ocr_comparison.json",
            "disagreement_report": "disagreement_report.txt",
        }
        rec = {
            "id": vid,
            "title": v.get("title") or "",
            "url": "https://www.youtube.com/watch?v=" + vid,
            "upload_date": v.get("upload_date"),
            "duration": v.get("duration"),
            "status": st,
            "slides": v.get("slides") if st == "done" else None,
            "processed_at": v.get("processed_at") if st == "done" else None,
            "ocr_language": v.get("ocr_language") if st == "done" else None,
            "ocr_corrected": False,
        }
        feedback = gemini_feedback.load_feedback(vid) if st == "done" else None
        if feedback:
            rec["ocr_corrected"] = True
            rec["correction_source"] = feedback.get("url") or feedback.get("source")
            if feedback.get("conversation_title"):
                rec["correction_title"] = feedback["conversation_title"]
        for key, filename in names.items():
            target = REPO_DIR / rel_dir / filename
            if st == "done":
                src = output_root / vid / filename
                if key == "transcript" and feedback and src.is_file():
                    raw_text = src.read_text(encoding="utf-8")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    write_text_atomic(target, gemini_feedback.build_corrected_transcript(raw_text, feedback))
                    exported.append(target)
                    raw_target = REPO_DIR / rel_dir / "transcript_ocr.txt"
                    write_text_atomic(raw_target, raw_text)
                    exported.append(raw_target)
                    rec["transcript_ocr"] = (rel_dir / "transcript_ocr.txt").as_posix()
                elif src.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    write_text_atomic(target, src.read_text(encoding="utf-8"))
                    exported.append(target)
                if target.is_file():
                    rec[key] = (rel_dir / filename).as_posix()
                else:
                    rec[key] = None
            else:
                rec[key] = None
        entries.append(rec)

    videos_doc = {
        "channel_url": config["channel_url"],
        "updated_at": state.get("updated_at"),
        "exclude_current_year": exclude_current,
        "videos": entries,
    }
    write_json_atomic(DEFAULT_VIDEOS_JSON, videos_doc)
    exported.append(DEFAULT_VIDEOS_JSON)

    index = [
        "# Videos and Transcripts",
        "",
        "- Channel: %s" % config["channel_url"],
        "- Updated: %s" % state.get("updated_at", "unknown"),
        "- Stored in git: video list and text transcripts/reports only (no videos or frames).",
        "",
        "| Status | Uploaded | Duration | Video | Title | Transcript |",
        "|---|---|---|---|---|---|",
    ]
    for rec in sorted(entries, key=lambda x: (x.get("upload_date") or "00000000", x["id"]),
                      reverse=True):
        title = (rec["title"] or "").replace("|", "\\|").replace("\n", " ")
        tr = "[txt](%s/transcript.txt)" % rec["id"] if rec.get("transcript") else "-"
        index.append("| %s | %s | %s | [%s](%s) | %s | %s |" % (
            STATUS_LABEL.get(rec["status"], rec["status"]),
            fmt_date(rec.get("upload_date")), fmt_duration(rec.get("duration")),
            rec["id"], rec["url"], title, tr))
    index.append("")
    index_path = TRANSCRIPTS_DIR / "index.md"
    write_text_atomic(index_path, "\n".join(index))
    exported.append(index_path)

    master_src = output_root / "master_transcripts.txt"
    if master_src.is_file():
        master_dst = TRANSCRIPTS_DIR / "master_transcripts.txt"
        write_text_atomic(master_dst, master_src.read_text(encoding="utf-8"))
        exported.append(master_dst)
    return exported


def git_commit_push(config, files, message, no_git=False, no_push=False):
    if no_git:
        return
    git_cfg = config.get("git", {})
    if not git_cfg.get("auto_commit", True):
        return
    rel_files = []
    for f in files:
        p = Path(f)
        try:
            rel_files.append(str(p.resolve().relative_to(REPO_DIR)))
        except ValueError:
            continue
    if not rel_files:
        return
    subprocess.run(["git", "-C", str(REPO_DIR), "add", "--"] + rel_files, check=True)
    diff = subprocess.run(["git", "-C", str(REPO_DIR), "diff", "--cached", "--quiet"])
    if diff.returncode == 0:
        return
    commit = subprocess.run(["git", "-C", str(REPO_DIR), "commit", "-m", message],
                            capture_output=True, text=True)
    if commit.returncode != 0:
        log("Warning: git commit failed: %s" % (commit.stderr.strip() or commit.stdout.strip()))
        return
    log("Git committed: %s" % message)
    if no_push or not git_cfg.get("auto_push", True):
        return
    push = subprocess.run(["git", "-C", str(REPO_DIR), "push"], capture_output=True, text=True)
    if push.returncode != 0:
        log("Warning: git push failed (run `git push` manually): %s"
            % (push.stderr.strip() or push.stdout.strip()))
    else:
        log("Git pushed")


def build_ocr_command(video_id, outdir, config, args):
    ocr_cfg = config.get("ocr", {})
    cmd = [
        sys.executable, str(OCR_SCRIPT),
        "https://www.youtube.com/watch?v=" + video_id,
        "-o", str(outdir),
        "--lang", str(ocr_cfg.get("lang", "hin")),
        "--text-color", str(ocr_cfg.get("text_color", "auto")),
        "--min-conf", str(ocr_cfg.get("min_conf", 45)),
        "--second-engine", str(ocr_cfg.get("second_engine", "rapidocr")),
        "--min-conf-rapid", str(ocr_cfg.get("min_conf_rapid", 0.45)),
        "--third-engine", str(ocr_cfg.get("third_engine", "tessdata-best")),
        "--scale", str(ocr_cfg.get("scale", 3)),
        "--interval", str(ocr_cfg.get("interval", 1.0)),
        "--change-threshold", str(ocr_cfg.get("change_threshold", 0.01)),
        "--max-height", str(config.get("max_height", 720)),
    ]
    crop = ocr_cfg.get("crop")
    if crop:
        cmd += ["--crop", str(crop)]
    if ocr_cfg.get("third_tessdata_dir"):
        cmd += ["--third-tessdata-dir", str(ocr_cfg["third_tessdata_dir"])]
    if ocr_cfg.get("preprocess_variant"):
        cmd += ["--preprocess-variant", str(ocr_cfg["preprocess_variant"])]
    if ocr_cfg.get("tight_crop") is False:
        cmd += ["--no-tight-crop"]
    if ocr_cfg.get("deskew") is False:
        cmd += ["--no-deskew"]
    if ocr_cfg.get("psm"):
        cmd += ["--psm", str(ocr_cfg["psm"])]
    if ocr_cfg.get("psms"):
        cmd += ["--psms", str(ocr_cfg["psms"])]
    if "low_agreement_threshold" in ocr_cfg:
        cmd += ["--low-agreement-threshold", str(ocr_cfg["low_agreement_threshold"])]
    if ocr_cfg.get("retry_variant"):
        cmd += ["--retry-variant", str(ocr_cfg["retry_variant"])]
    if ocr_cfg.get("post_correct"):
        cmd += ["--post-correct", str(ocr_cfg["post_correct"])]
    if ocr_cfg.get("hindi_dict"):
        cmd += ["--hindi-dict", str(ocr_cfg["hindi_dict"])]
    return cmd


def process_one(video, config, args, current_year):
    output_root = Path(args.output or config["output_dir"]).expanduser().resolve()
    outdir = output_root / video["id"]
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_ocr_command(video["id"], outdir, config, args)
    log("Processing %s: %s" % (video["id"], video.get("title", "")))
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError("yt_frame_ocr.py exited with code %d" % proc.returncode)
    slides = None
    slides_json = outdir / "slides.json"
    if slides_json.is_file():
        data = load_json(slides_json, {})
        slides = len(data.get("slides", []))
    if not (outdir / "transcript.txt").is_file():
        raise RuntimeError("transcript.txt was not produced")
    return outdir, slides


def main():
    parser = argparse.ArgumentParser(
        description="Incremental resumable channel OCR pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to pipeline config JSON")
    parser.add_argument("--state", default=str(DEFAULT_STATE), help="Path to state JSON")
    parser.add_argument("--progress", default=str(DEFAULT_PROGRESS), help="Path to progress markdown")
    parser.add_argument("--output", default=None, help="Override output directory")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N videos this run (0 = all)")
    parser.add_argument("--dry-run", action="store_true", help="Discover/update state and show plan only")
    parser.add_argument("--retry-failed", action="store_true", help="Include failed videos")
    parser.add_argument("--force", action="store_true", help="Reprocess completed videos too (use with --video-id)")
    parser.add_argument("--video-id", action="append", default=[], help="Only process this video ID (repeatable)")
    parser.add_argument("--order", choices=["oldest", "newest"], default=None, help="Processing order")
    parser.add_argument("--no-git", action="store_true", help="Do not commit or push state/progress")
    parser.add_argument("--no-push", action="store_true", help="Commit locally but do not push")
    args = parser.parse_args()

    for tool in ("yt-dlp", "ffmpeg", "tesseract", "git"):
        if not shutil.which(tool):
            raise SystemExit("Required tool not found: %s" % tool)

    config = load_json(args.config, None)
    if not config:
        raise SystemExit("Config not found: %s" % args.config)
    if args.order:
        config["order"] = args.order
    state = load_json(args.state, {"version": 1, "channel_url": config["channel_url"], "videos": {}})
    if "videos" not in state:
        state["videos"] = {}

    current_year = datetime.now().year
    exclude_current = config.get("exclude_current_year", True)

    output_root = Path(args.output or config["output_dir"]).expanduser().resolve()
    log("Discovering channel videos...")
    changed = discover(state, config, not args.no_git)
    progress_missing = not Path(args.progress).is_file()
    state_updated = changed or progress_missing
    if state_updated:
        if changed or not state.get("updated_at"):
            state["updated_at"] = now_iso()
        write_json_atomic(args.state, state)
        write_text_atomic(args.progress, render_progress(state, config, current_year))
    exported = sync_text_artifacts(output_root, state, config, current_year,
                                   enabled=not args.no_git)
    if state_updated:
        git_commit_push(config, [args.state, args.progress] + exported,
                        "pipeline: discover channel videos", args.no_git, args.no_push)
    elif exported:
        git_commit_push(config, exported,
                        "pipeline: sync video list and transcripts", args.no_git, args.no_push)

    videos = state["videos"]
    counts = eligibility_counts(videos, current_year, exclude_current)
    log("Discovered %d videos: %d done, %d pending, %d failed, %d skipped (current year), "
        "%d skipped (other)"
        % (len(videos), counts["done"], counts["pending"], counts["failed"],
           counts["skipped-current-year"], counts["skipped-future"] + counts["unknown-date"]))

    candidates = select_candidates(videos, current_year, exclude_current,
                                   args.retry_failed, config.get("order", "oldest"),
                                   args.force)
    if args.video_id:
        wanted = set(args.video_id)
        candidates = [v for v in candidates if v["id"] in wanted]
        missing = wanted - {v["id"] for v in candidates}
        for vid in sorted(missing):
            log("Skipping %s: not pending/failed/eligible" % vid)

    if args.dry_run:
        log("Dry run: %d candidate(s) selected, nothing processed" % len(candidates))
        for v in candidates:
            log("  %s  %s  %s  %s" % (fmt_date(v.get("upload_date")), v["id"],
                                       fmt_duration(v.get("duration")), v.get("title", "")))
        return

    limit = args.limit if args.limit and args.limit > 0 else len(candidates)
    processed = 0
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        for video in candidates[:limit]:
            vid = video["id"]
            video["attempts"] = int(video.get("attempts", 0)) + 1
            video["last_attempt"] = now_iso()
            try:
                outdir, slides = process_one(video, config, args, current_year)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                video["status"] = "failed"
                video["error"] = str(exc)
                state["updated_at"] = now_iso()
                write_json_atomic(args.state, state)
                write_text_atomic(args.progress, render_progress(state, config, current_year))
                exported = sync_text_artifacts(output_root, state, config, current_year,
                                               enabled=not args.no_git)
                git_commit_push(config, [args.state, args.progress] + exported,
                                "pipeline: failed %s" % vid, args.no_git, args.no_push)
                log("Failed %s: %s" % (vid, exc))
                continue

            video["status"] = "done"
            video["error"] = None
            video["processed_at"] = now_iso()
            video["slides"] = slides
            video["ocr_language"] = config.get("ocr", {}).get("lang", "hin")
            state["updated_at"] = now_iso()
            write_json_atomic(args.state, state)
            write_text_atomic(args.progress, render_progress(state, config, current_year))
            rebuild_master(output_root, state, current_year)
            exported = sync_text_artifacts(output_root, state, config, current_year,
                                           enabled=not args.no_git)
            title = (video.get("title") or vid)[:60]
            git_commit_push(config, [args.state, args.progress] + exported,
                            "pipeline: process %s %s" % (vid, title), args.no_git, args.no_push)
            processed += 1
            log("Done %s (%d slides): %s" % (vid, slides if slides is not None else -1, outdir))

        rebuild_master(output_root, state, current_year)
        exported = sync_text_artifacts(output_root, state, config, current_year,
                                       enabled=not args.no_git)
        if exported:
            git_commit_push(config, exported, "pipeline: sync text artifacts",
                            args.no_git, args.no_push)
        log("Run complete: processed %d video(s)" % processed)
        log("Master transcript: %s" % (output_root / "master_transcripts.txt"))
    except KeyboardInterrupt:
        log("Paused by user (Ctrl+C). Progress saved after the last completed video.")
        log("Re-run the same command to resume; any interrupted video will be retried.")
        sys.exit(130)


if __name__ == "__main__":
    main()
