#!/usr/bin/env python3
"""Import Gemini OCR feedback and apply the corrected text to transcripts."""

import argparse
import json
import re
import sys
import unicodedata
import urllib.request
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
FEEDBACK_DIR = REPO_DIR / "feedback"
TRANSCRIPTS_DIR = REPO_DIR / "transcripts"
DEFAULT_CONFIG = REPO_DIR / "pipeline" / "config.json"
DEFAULT_STATE = REPO_DIR / "pipeline" / "state.json"


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def fetch_url(url):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", "ignore")


def _collect_text_nodes(node, out):
    if isinstance(node, dict):
        if node.get("__typename", "").endswith("_Text") and isinstance(node.get("text"), str):
            text = node["text"].strip()
            if text:
                out.append(text)
            return
        for key, value in node.items():
            if key == "annotatedRanges":
                continue
            _collect_text_nodes(value, out)
    elif isinstance(node, list):
        for item in node:
            _collect_text_nodes(item, out)


def _find_shared_conversation(obj):
    if isinstance(obj, dict):
        sc = obj.get("sharedConversation")
        if isinstance(sc, dict) and "content" in sc:
            return sc
        for value in obj.values():
            found = _find_shared_conversation(value)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_shared_conversation(item)
            if found is not None:
                return found
    return None


def parse_gemini_html(html, turn_index=-1):
    scripts = re.findall(
        r"<script[^>]*data-bg3-relay-preload[^>]*>(.*?)</script>", html, re.S)
    chunks = {}
    for raw in scripts:
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError:
            continue
        for event in doc.get("events", []):
            if event.get("kind") == "chunk" and isinstance(event.get("chunk"), str):
                chunks.setdefault(event.get("id", ""), []).append(event["chunk"])
    if not chunks:
        raise ValueError("No embedded Gemini conversation data found in the share HTML")
    shared = None
    for parts in chunks.values():
        try:
            data = json.loads("".join(parts))
        except json.JSONDecodeError:
            continue
        shared = _find_shared_conversation(data)
        if shared is not None:
            break
    if shared is None:
        raise ValueError("Gemini share data found, but no shared conversation was present")
    title = (shared.get("landingPageMetadata") or {}).get("title") or ""
    turns = (((shared.get("content") or {}).get("conversation") or {}).get("turns") or [])
    if not turns:
        raise ValueError("The shared Gemini conversation has no turns")
    if turn_index < -len(turns) or turn_index >= len(turns):
        raise ValueError("Turn %d is out of range (%d turns)" % (turn_index, len(turns)))
    turn = turns[turn_index]
    request = turn.get("request") or {}
    user_request = ((request.get("query") or {}).get("text") or "").strip()
    response = turn.get("response") or {}
    nodes = []
    _collect_text_nodes(response.get("selectedParsedResponse") or {}, nodes)
    if not nodes:
        _collect_text_nodes(response.get("modelResponses") or {}, nodes)
    if not nodes:
        raise ValueError("The selected Gemini response has no text")
    intro = ""
    body_nodes = list(nodes)
    if body_nodes and re.search(r"\b(here is|below is|this is)\b", body_nodes[0], re.I) \
            and re.search(r"\b(corrected|fixed|proofread|cleaned|revised)\b", body_nodes[0], re.I):
        intro = body_nodes.pop(0)
    notes_nodes = []
    for i, text in enumerate(body_nodes):
        if re.match(
            r"^(notes?|corrections?|changes?|ocr notes?|notable fixes|fixes?|items to verify|verification notes|key corrections|verified against|timestamp notes|missing frames)\b",
            text.strip(), re.I,
        ) or "Notes on OCR" in text:
            notes_nodes = body_nodes[i:]
            body_nodes = body_nodes[:i]
            break
    corrected = "\n\n".join(body_nodes).strip()
    corrected = re.sub(
        r"^(?:corrected|cleaned|proofread|revised)[^\n]{0,40}(?:transcript|text|version)\s*\n+",
        "", corrected, flags=re.I,
    ).strip()
    if not corrected:
        raise ValueError("No corrected transcript text found in the Gemini response")
    return {
        "source": "gemini_share",
        "conversation_title": title,
        "turn_index": turn_index,
        "user_request": user_request,
        "intro": intro,
        "corrected_text": corrected,
        "notes": "\n\n".join(notes_nodes).strip(),
        "raw_response": "\n\n".join(nodes),
    }


def extract_feedback(source, turn_index=-1):
    if re.match(r"^https?://", source, re.I):
        html = fetch_url(source)
        result = parse_gemini_html(html, turn_index=turn_index)
        result["url"] = source
        return result
    path = Path(source).expanduser()
    if not path.is_file():
        raise ValueError("Feedback source not found: %s" % source)
    text = path.read_text(encoding="utf-8", errors="ignore")
    if "data-bg3-relay-preload" in text:
        result = parse_gemini_html(text, turn_index=turn_index)
        result["url"] = None
        return result
    if not text.strip():
        raise ValueError("Feedback file is empty: %s" % source)
    return {
        "source": "text_file",
        "url": None,
        "conversation_title": "",
        "turn_index": None,
        "user_request": "",
        "intro": "",
        "corrected_text": text.strip(),
        "notes": "",
        "raw_response": text,
    }


def norm_text(text):
    text = unicodedata.normalize("NFKC", text or "")
    return "".join(c for c in text.lower() if unicodedata.category(c)[0] in ("L", "N", "M"))


def transcript_body(text):
    marker = "=" * 60
    if marker in text:
        return text.split(marker, 1)[1]
    return text


def discover_video_id(corrected_text):
    target = norm_text(corrected_text)
    if not target:
        raise ValueError("Cannot detect video ID: corrected text is empty")
    best_id = None
    best_ratio = 0.0
    for path in sorted(TRANSCRIPTS_DIR.glob("*/transcript*.txt")):
        if path.name == "transcript_timestamped.txt":
            continue
        body = norm_text(transcript_body(path.read_text(encoding="utf-8", errors="ignore")))
        if not body:
            continue
        ratio = SequenceMatcher(None, target, body, autojunk=False).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_id = path.parent.name
    if best_id is None or best_ratio < 0.4:
        raise ValueError(
            "Could not confidently match the feedback to a video transcript (best ratio %.2f); pass --video-id" % best_ratio)
    return best_id, best_ratio


def feedback_path(video_id):
    return FEEDBACK_DIR / (video_id + ".json")


def load_feedback(video_id):
    path = feedback_path(video_id)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        log("Warning: ignored invalid feedback JSON: %s" % path)
        return None


def render_feedback_markdown(video_id, feedback):
    title = feedback.get("conversation_title") or "Gemini OCR feedback"
    lines = [
        "# %s — `%s`" % (title, video_id),
        "",
        "- Provider: Gemini",
        "- Applied: %s" % feedback.get("applied_at", ""),
    ]
    if feedback.get("url"):
        lines.append("- Source: %s" % feedback["url"])
    lines += [
        "- Raw OCR transcript: `transcripts/%s/transcript_ocr.txt`" % video_id,
        "- Corrected transcript: `transcripts/%s/transcript.txt`" % video_id,
        "",
        "## Correction notes",
        "",
        feedback.get("notes") or "No notes provided.",
        "",
    ]
    return "\n".join(lines)


def save_feedback(video_id, feedback):
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    path = feedback_path(video_id)
    payload = {"video_id": video_id, "applied_at": now_iso()}
    payload.update(feedback)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(str(path)[:-5] + ".md").write_text(
        render_feedback_markdown(video_id, payload), encoding="utf-8")
    return path


def _raw_body(raw_text):
    marker = "=" * 60
    if marker in raw_text:
        return raw_text.split(marker, 1)[1].strip()
    return raw_text.strip()


def _partial_correction_tail(raw_text, corrected, notes):
    raw_body = _raw_body(raw_text)
    if not raw_body:
        return ""
    notes_lower = (notes or "").lower()
    cutoff_hint = any(
        phrase in notes_lower
        for phrase in ("length cutoff", "paste the remaining", "more text after",
                       "truncated", "cut off", "cutoff")
    )
    length_ratio = len(norm_text(corrected)) / max(1, len(norm_text(raw_body)))
    if not cutoff_hint and length_ratio >= 0.85:
        return ""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", corrected) if p.strip()]
    if not paragraphs:
        return ""
    anchor = paragraphs[-1]
    if len(norm_text(anchor)) < 30 and len(paragraphs) > 1:
        anchor = paragraphs[-2] + " " + anchor
    anchor_norm = norm_text(anchor)
    if not anchor_norm:
        return ""
    raw_lines = raw_body.splitlines()
    best_idx = -1
    best_ratio = 0.0
    for i, line in enumerate(raw_lines):
        line_norm = norm_text(line)
        if not line_norm:
            continue
        ratio = SequenceMatcher(None, anchor_norm, line_norm, autojunk=False).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = i
    if best_idx < 0 or best_ratio < 0.55:
        return ""
    tail = "\n".join(raw_lines[best_idx + 1:]).strip()
    if not tail:
        return ""
    if norm_text(tail)[:120] in norm_text(corrected):
        return ""
    return tail


def build_corrected_transcript(raw_text, feedback):
    marker = "=" * 60
    title = feedback.get("conversation_title") or ""
    url = feedback.get("url") or ""
    if marker in raw_text:
        header, _ = raw_text.split(marker, 1)
        header_lines = [
            line for line in header.splitlines()
            if not line.startswith(("Correction:", "Correction source:", "Feedback title:"))
        ]
        header = "\n".join(header_lines).rstrip()
    else:
        header = raw_text.rstrip()
    body = (feedback.get("corrected_text") or "").strip()
    tail = _partial_correction_tail(raw_text, body, feedback.get("notes") or "")
    correction_lines = ["Correction: Gemini OCR feedback"]
    if title:
        correction_lines.append("Feedback title: " + title)
    if url:
        correction_lines.append("Correction source: " + url)
    if tail:
        correction_lines.append("Correction scope: partial; remaining raw OCR appended")
        body = body.rstrip() + "\n\n" + tail.lstrip()
    return header + "\n" + "\n".join(correction_lines) + "\n" + marker + "\n\n" + body + "\n"


def resolve_raw_transcript(video_id, output_root):
    candidates = [
        Path(output_root) / video_id / "transcript.txt",
        TRANSCRIPTS_DIR / video_id / "transcript_ocr.txt",
        TRANSCRIPTS_DIR / video_id / "transcript.txt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def apply_to_repo(video_id, feedback, config_path, state_path, output_override=None, sync=True):
    save_path = save_feedback(video_id, feedback)
    if not sync:
        return save_path
    import pipeline
    config = pipeline.load_json(config_path, None)
    if not config:
        raise ValueError("Pipeline config not found: %s" % config_path)
    state = pipeline.load_json(state_path, {"version": 1, "videos": {}})
    output_root = Path(output_override or config["output_dir"]).expanduser().resolve()
    raw_path = resolve_raw_transcript(video_id, output_root)
    if raw_path is None:
        raise ValueError("No transcript found for video %s to apply feedback to" % video_id)
    raw_text = raw_path.read_text(encoding="utf-8")
    corrected = build_corrected_transcript(raw_text, feedback)
    outdir = output_root / video_id
    if outdir.is_dir():
        pipeline.write_text_atomic(outdir / "transcript_corrected.txt", corrected)
    current_year = datetime.now().year
    pipeline.rebuild_master(output_root, state, current_year)
    pipeline.sync_text_artifacts(output_root, state, config, current_year, enabled=True)
    return save_path


def main():
    parser = argparse.ArgumentParser(
        description="Import Gemini OCR feedback (share URL, saved HTML, or corrected text) and apply it to a video transcript.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    ap = sub.add_parser("apply", help="Fetch feedback and apply its corrected text to the transcript")
    ap.add_argument("source", nargs="?", help="Gemini share URL, saved share HTML, or corrected text file")
    ap.add_argument("--url", default=None, help="Gemini share URL")
    ap.add_argument("--file", default=None, help="Saved share HTML or corrected text file")
    ap.add_argument("--video-id", default=None, help="Target video ID (auto-detected from transcript similarity if omitted)")
    ap.add_argument("--turn", type=int, default=-1, help="Gemini conversation turn index (default: last)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Pipeline config path")
    ap.add_argument("--state", default=str(DEFAULT_STATE), help="Pipeline state path")
    ap.add_argument("--output", default=None, help="Override pipeline output directory")
    ap.add_argument("--no-sync", action="store_true", help="Only store feedback JSON; do not update transcripts")
    args = parser.parse_args()

    source = args.url or args.file or args.source
    if not source:
        raise SystemExit("Provide a Gemini share URL/file or corrected text file")
    feedback = extract_feedback(source, turn_index=args.turn)
    video_id = args.video_id
    if not video_id:
        video_id, ratio = discover_video_id(feedback["corrected_text"])
        log("Matched feedback to %s (similarity %.2f)" % (video_id, ratio))
    if not (TRANSCRIPTS_DIR / video_id).is_dir():
        raise SystemExit("Unknown video ID / no transcript directory: %s" % video_id)
    save_path = apply_to_repo(
        video_id, feedback, args.config, args.state,
        output_override=args.output, sync=not args.no_sync)
    print("Feedback saved: %s" % save_path)
    print("Video: %s" % video_id)
    print("Corrected characters: %d | notes characters: %d" % (
        len(feedback.get("corrected_text", "")), len(feedback.get("notes", ""))))
    if not args.no_sync:
        print("Updated transcript: %s" % (TRANSCRIPTS_DIR / video_id / "transcript.txt"))


if __name__ == "__main__":
    main()
