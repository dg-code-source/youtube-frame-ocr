#!/usr/bin/env python3
"""Extract text from video frames with OCR.

Works with a YouTube URL (via yt-dlp) or a local video file. The script samples
frames, detects text changes, masks text colours, runs Tesseract OCR, removes
duplicate slides and writes timestamped and merged transcripts.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

try:
    import numpy as np
    from PIL import Image, ImageOps
except ImportError as exc:
    sys.exit("Missing Python dependency: %s\nInstall with: pip install -r requirements.txt" % exc.name)


NAMED_COLORS = {
    "yellow": (255, 215, 0),
    "white": (245, 245, 245),
    "red": (220, 40, 40),
    "green": (40, 200, 60),
    "blue": (40, 80, 220),
    "orange": (255, 140, 0),
    "cyan": (0, 220, 220),
    "magenta": (230, 40, 200),
}

SUSPICIOUS = re.compile(r"[_*<>|&~^=\u0951-\u0954]")


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def run(cmd, capture=False):
    if capture:
        return subprocess.run(cmd, check=True, capture_output=True, text=True)
    return subprocess.run(cmd, check=True)


def is_url(value):
    return re.match(r"^https?://", value) is not None


def parse_color_spec(spec):
    """Return (mode, colors). mode is 'auto', 'none' or 'colors'."""
    spec = spec.strip().lower()
    if spec == "auto":
        return "auto", []
    if spec in ("none", "off", "grayscale"):
        return "none", []
    colors = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if token in NAMED_COLORS:
            colors.append(NAMED_COLORS[token])
        elif re.match(r"^#?[0-9a-f]{6}$", token):
            h = token.lstrip("#")
            colors.append(tuple(int(h[i:i + 2], 16) for i in (0, 2, 4)))
        else:
            raise ValueError("Unknown colour %r (use auto, none, a name from %s or #rrggbb)"
                             % (token, ", ".join(sorted(NAMED_COLORS))))
    if not colors:
        raise ValueError("Empty --text-color value")
    return "colors", colors


def parse_crop(spec, width, height):
    """Parse X:Y:W:H. Values may be pixels or percentages (e.g. 38%:4%:61%:90%)."""
    if not spec:
        return None
    parts = [p.strip() for p in spec.replace(",", ":").split(":")]
    if len(parts) != 4:
        raise ValueError("--crop must be X:Y:W:H")
    vals = []
    for part in parts:
        if part.endswith("%"):
            vals.append(("pct", float(part[:-1]) / 100.0))
        else:
            vals.append(("px", float(part)))
    def val(item, dim):
        kind, v = item
        return int(round(v * dim)) if kind == "pct" else int(round(v))
    x = val(vals[0], width)
    y = val(vals[1], height)
    w = val(vals[2], width)
    h = val(vals[3], height)
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(2, min(w, width - x))
    h = max(2, min(h, height - y))
    w -= w % 2
    h -= h % 2
    return x, y, w, h


def crop_expr(crop):
    x, y, w, h = crop
    return "crop=%d:%d:%d:%d" % (w, h, x, y)


def probe_size(video):
    out = run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
        capture=True,
    ).stdout.strip()
    try:
        w, h = [int(v) for v in out.splitlines()[0].split(",")[:2]]
    except Exception:
        raise RuntimeError("Could not read video dimensions from ffprobe output: %r" % out)
    return w, h


def download_video(url, workdir, args):
    if not shutil.which("yt-dlp"):
        raise RuntimeError("yt-dlp is not installed")
    template = str(workdir / "source.%(ext)s")
    fmt = args.format or "bv*[height<=%d]/b[height<=%d]/b" % (args.max_height, args.max_height)
    cmd = ["yt-dlp", "--no-warnings", "--no-playlist", "-f", fmt, "-o", template]
    if args.cookies:
        cmd += ["--cookies", args.cookies]
    cmd.append(url)
    log("Downloading video...")
    run(cmd)
    candidates = [p for p in workdir.iterdir()
                  if p.name.startswith("source.") and p.suffix not in (".part", ".ytdl", ".json")]
    if not candidates:
        raise RuntimeError("yt-dlp did not produce a video file")
    return candidates[0]


def detect_auto_crop(samples, video_w, video_h):
    """Find the text region from sampled frames using bright yellow/white pixels."""
    if not samples:
        return None, None

    def collect(mask_fn, exclude_bottom=0.0):
        xs, ys, shape = [], [], None
        for path in samples:
            a = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
            h, w = a.shape[:2]
            shape = (h, w)
            m = mask_fn(a[..., 0], a[..., 1], a[..., 2])
            my = max(1, int(h * 0.02))
            mx = max(1, int(w * 0.02))
            m[:my, :] = False
            m[-my:, :] = False
            m[:, :mx] = False
            m[:, -mx:] = False
            if exclude_bottom:
                m[int(h * (1.0 - exclude_bottom)):, :] = False
            yy, xx = np.nonzero(m)
            if len(xx) >= 30:
                xs.append(xx)
                ys.append(yy)
        return xs, ys, shape

    xs, ys, shape = collect(
        lambda R, G, B: (R > 190) & (G > 160) & (B < 90) & ((R - B) > 120))
    if not xs:
        xs, ys, shape = collect(
            lambda R, G, B: (R > 210) & (G > 210) & (B > 210), exclude_bottom=0.07)
    if not xs or shape is None:
        return None, None
    sh, sw = shape
    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    x0, x1 = np.percentile(X, [1, 99])
    y0, y1 = np.percentile(Y, [1, 99])
    pad_x, pad_y = 0.02, 0.02
    x0 = max(0.0, x0 / sw - pad_x)
    x1 = min(1.0, x1 / sw + pad_x)
    y0 = max(0.0, y0 / sh - pad_y)
    y1 = min(1.0, y1 / sh + pad_y)
    if x1 - x0 < 0.05 or y1 - y0 < 0.03:
        return None, None
    x = max(0, min(int(round(x0 * video_w)), video_w - 2))
    y = max(0, min(int(round(y0 * video_h)), video_h - 2))
    w = max(2, min(int(round((x1 - x0) * video_w)), video_w - x))
    h = max(2, min(int(round((y1 - y0) * video_h)), video_h - y))
    w -= w % 2
    h -= h % 2
    if w < 2 or h < 2:
        return None, None
    return (x, y, w, h), (x0, y0, x1, y1)


def sample_frames(video, workdir, crop, interval):
    sample_dir = workdir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    vf = []
    if crop:
        vf.append(crop_expr(crop))
    vf.append("fps=1/%s" % interval)
    vf.append("scale=480:-1")
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(video),
           "-vf", ",".join(vf), "-q:v", "4", str(sample_dir / "sample_%06d.jpg")]
    log("Sampling frames every %ss..." % interval)
    run(cmd)
    return sorted(sample_dir.glob("sample_*.jpg"))


def detect_change_times(samples, interval, threshold, frac_box=None):
    prev = None
    times = []
    for idx, path in enumerate(samples):
        img = np.asarray(Image.open(path).convert("L"), dtype=np.int16)
        if frac_box:
            h, w = img.shape
            x0, y0, x1, y1 = frac_box
            img = img[int(y0 * h):max(int(y1 * h), int(y0 * h) + 1),
                      int(x0 * w):max(int(x1 * w), int(x0 * w) + 1)]
        if prev is None:
            changed = True
        else:
            if img.shape != prev.shape:
                changed = True
            else:
                frac = float(np.mean(np.abs(img - prev) > 25))
                changed = frac >= threshold
        if changed:
            times.append(idx * interval)
        prev = img
    return times


def extract_frame(video, t, crop, outpath):
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", ("%.3f" % t), "-i", str(video),
           "-frames:v", "1"]
    if crop:
        cmd += ["-vf", crop_expr(crop)]
    cmd += [str(outpath)]
    run(cmd)


def make_ocr_image(frame_path, out_png, args, color_mode, colors):
    im = Image.open(frame_path).convert("RGB")
    if color_mode == "none":
        gray = im.convert("L")
        arr = np.asarray(gray)
        if arr.mean() < 128:
            gray = ImageOps.invert(gray)
        img = ImageOps.autocontrast(gray)
    else:
        a = np.asarray(im).astype(np.int32)
        if color_mode == "auto":
            bg = np.median(a.reshape(-1, 3), axis=0)
            dist = np.sqrt(((a - bg) ** 2).sum(axis=-1))
            mask = dist > args.bg_distance
        else:
            mask = np.zeros(a.shape[:2], dtype=bool)
            for rgb in colors:
                dist = np.sqrt(((a - np.array(rgb)) ** 2).sum(axis=-1))
                mask |= dist < args.color_tol
        h, w = mask.shape
        my = int(round(h * args.mask_margin / 100.0))
        mx = int(round(w * args.mask_margin / 100.0))
        if my or mx:
            mask[:my, :] = False
            mask[-my:, :] = False
            mask[:, :mx] = False
            mask[:, -mx:] = False
        img = Image.fromarray(np.where(mask, 0, 255).astype("uint8"))
    if args.scale != 1:
        img = img.resize((img.width * args.scale, img.height * args.scale), Image.LANCZOS)
    img.save(out_png)


def ocr_image(img_path, lang, psm, extra, min_conf):
    cmd = ["tesseract", str(img_path), "-", "-l", lang, "--psm", str(psm)]
    cmd += list(extra) + ["tsv"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("tesseract failed: %s" % proc.stderr.strip())
    lines = {}
    order = []
    for row in proc.stdout.splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        key = (cols[2], cols[3], cols[4])
        word = cols[11].strip()
        if not word:
            continue
        try:
            conf = float(cols[10])
        except ValueError:
            conf = -1.0
        if key not in lines:
            lines[key] = []
            order.append(key)
        if conf >= min_conf:
            lines[key].append(word)
    out = []
    for key in order:
        if lines[key]:
            out.append(" ".join(lines[key]))
    return "\n".join(out)


def is_text_char(c):
    cat = unicodedata.category(c)
    return cat.startswith("L") or cat.startswith("M")


def clean_text(text, min_letter_ratio):
    out = []
    for raw in text.splitlines():
        ln = raw.strip().strip("|").strip()
        if not ln or ln in ("-", "।", "॥"):
            continue
        if SUSPICIOUS.search(ln) or ".." in ln and len(ln) < 15:
            continue
        chars = [c for c in ln if not c.isspace()]
        text_chars = [c for c in chars if is_text_char(c)]
        if not text_chars:
            continue
        if len(text_chars) / len(chars) < min_letter_ratio:
            continue
        if ln.endswith("॥") and len(text_chars) < 10:
            continue
        ln = re.sub(r"\s+", " ", ln)
        out.append(ln)
    return "\n".join(out)


def norm_text(text):
    return "".join(c for c in text if unicodedata.category(c)[0] in ("L", "N", "M"))


def group_slides(results, threshold):
    groups = []
    for t, text in results:
        if not text:
            continue
        n = norm_text(text)
        if not n:
            continue
        if groups:
            g = groups[-1]
            ratio = SequenceMatcher(None, norm_text(g["text"]), n).ratio()
            if ratio >= threshold:
                g["times"].append(t)
                if len(n) > len(norm_text(g["text"])):
                    g["text"] = text
                continue
        groups.append({"times": [t], "text": text})
    return groups


def fmt_time(seconds):
    seconds = int(round(seconds))
    return "%02d:%02d" % (seconds // 60, seconds % 60)


def write_outputs(outdir, source, args, groups):
    timestamped = [
        "Video: %s" % source,
        "OCR language: %s" % args.lang,
        "OCR extracted from video frames (%d unique slides)" % len(groups),
        "=" * 60,
    ]
    for g in groups:
        timestamped.append("\n[%s]\n%s" % (fmt_time(g["times"][0]), g["text"]))
    (outdir / "transcript_timestamped.txt").write_text(
        "\n".join(timestamped).rstrip() + "\n", encoding="utf-8")

    seen = []
    paragraphs = []
    for g in groups:
        n = norm_text(g["text"])
        if len(n) >= 80 and any(
                SequenceMatcher(None, p, n).ratio() >= 0.9 for p in seen if len(p) >= 80):
            continue
        seen.append(n)
        paragraphs.append(" ".join(line.strip() for line in g["text"].splitlines() if line.strip()))

    merged = [
        "Video: %s" % source,
        "OCR language: %s" % args.lang,
        "Text extracted from video frames",
        "=" * 60,
        "",
    ]
    for p in paragraphs:
        merged.append(p + "\n")
    (outdir / "transcript.txt").write_text(
        "\n".join(merged).rstrip() + "\n", encoding="utf-8")

    slides = [
        {"time": g["times"][0], "timestamp": fmt_time(g["times"][0]),
         "all_times": g["times"], "text": g["text"]}
        for g in groups
    ]
    (outdir / "slides.json").write_text(
        json.dumps({"source": source, "language": args.lang, "slides": slides},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Extract text from video frames using Tesseract OCR.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input", help="YouTube URL or local video file")
    parser.add_argument("-o", "--output", default="out", help="Output directory")
    parser.add_argument("-l", "--lang", default="eng", help="Tesseract language(s), e.g. hin or hin+eng")
    parser.add_argument("--psm", type=int, default=6, help="Tesseract page segmentation mode")
    parser.add_argument("--tesseract-arg", action="append", default=[],
                        help="Extra argument passed to tesseract (repeatable)")
    parser.add_argument("--min-conf", type=float, default=45,
                        help="Minimum Tesseract word confidence (0-100) to keep")
    parser.add_argument("--crop", default=None,
                        help="Text region X:Y:W:H in pixels or percentages, or 'auto' to detect it")
    parser.add_argument("--text-color", default="auto",
                        help="auto, none, or comma-separated colours: yellow,white,red,green,blue,orange,cyan,magenta or #rrggbb")
    parser.add_argument("--color-tol", type=float, default=100,
                        help="RGB distance tolerance for explicit --text-color values")
    parser.add_argument("--bg-distance", type=float, default=90,
                        help="RGB distance from background median for --text-color auto")
    parser.add_argument("--mask-margin", type=float, default=1.5,
                        help="Ignore this %% border of the crop when masking")
    parser.add_argument("--scale", type=int, default=2, help="Upscale factor before OCR")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="Seconds between sampled frames used for change detection")
    parser.add_argument("--change-threshold", type=float, default=0.01,
                        help="Fraction of pixels that must change to treat frame as new slide")
    parser.add_argument("--dedupe-threshold", type=float, default=0.9,
                        help="Text similarity (0-1) above which consecutive slides are merged")
    parser.add_argument("--min-letter-ratio", type=float, default=0.6,
                        help="Drop OCR lines with a lower ratio of letters/marks to non-space chars")
    parser.add_argument("--max-height", type=int, default=720,
                        help="Maximum download height for YouTube videos")
    parser.add_argument("--format", default=None,
                        help="yt-dlp format selector (overrides --max-height)")
    parser.add_argument("--cookies", default=None, help="Cookies file for yt-dlp")
    parser.add_argument("--keep-download", action="store_true",
                        help="Keep downloaded video in the output directory")
    parser.add_argument("--keep-work", action="store_true", help="Keep temporary sampled frames")
    args = parser.parse_args()

    for tool in ("ffmpeg", "ffprobe", "tesseract"):
        if not shutil.which(tool):
            raise SystemExit("Required tool not found: %s" % tool)
    if is_url(args.input) and not shutil.which("yt-dlp"):
        raise SystemExit("Required tool not found: yt-dlp")

    try:
        color_mode, colors = parse_color_spec(args.text_color)
    except ValueError as exc:
        raise SystemExit(str(exc))

    outdir = Path(args.output).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    slides_dir = outdir / "slides"
    slides_dir.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="frame_ocr_"))

    try:
        source = args.input
        if is_url(args.input):
            video = download_video(args.input, workdir, args)
            source = args.input
        else:
            video = Path(args.input).expanduser().resolve()
            if not video.is_file():
                raise SystemExit("Video file not found: %s" % video)
        width, height = probe_size(video)
        auto_crop = bool(args.crop) and args.crop.strip().lower() == "auto"
        frac_box = None
        if auto_crop:
            samples = sample_frames(video, workdir, None, args.interval)
            crop, frac_box = detect_auto_crop(samples, width, height)
            if crop:
                log("Auto crop X:Y:W:H = %d:%d:%d:%d" % (crop[0], crop[1], crop[2], crop[3]))
            else:
                log("Auto crop failed; using full frame")
        else:
            crop = parse_crop(args.crop, width, height)
            samples = sample_frames(video, workdir, crop, args.interval)

        times = detect_change_times(samples, args.interval, args.change_threshold, frac_box)
        log("Detected %d candidate text frames" % len(times))

        results = []
        for idx, t in enumerate(times):
            frame_path = slides_dir / ("frame_%05d.png" % idx)
            extract_frame(video, t, crop, frame_path)
            ocr_img = workdir / ("ocr_%05d.png" % idx)
            make_ocr_image(frame_path, ocr_img, args, color_mode, colors)
            text = ocr_image(ocr_img, args.lang, args.psm, args.tesseract_arg, args.min_conf)
            cleaned = clean_text(text, args.min_letter_ratio)
            results.append((t, cleaned))
            if (idx + 1) % 10 == 0 or idx + 1 == len(times):
                log("OCR %d/%d frames" % (idx + 1, len(times)))

        groups = group_slides(results, args.dedupe_threshold)
        write_outputs(outdir, source, args, groups)
        log("Done: %d unique slides written to %s" % (len(groups), outdir))
        log("  %s" % (outdir / "transcript.txt"))
        log("  %s" % (outdir / "transcript_timestamped.txt"))
        log("  %s" % (outdir / "slides.json"))

        if args.keep_download and is_url(args.input):
            dest = outdir / ("video" + video.suffix)
            shutil.copy2(video, dest)
            log("Downloaded video saved to %s" % dest)
    finally:
        if args.keep_work:
            log("Temporary work directory kept at %s" % workdir)
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
