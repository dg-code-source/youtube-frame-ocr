#!/usr/bin/env python3
"""Extract text from video frames with OCR.

Works with a YouTube URL (via yt-dlp) or a local video file. The script samples
frames, detects text changes, masks text colours, runs Tesseract and RapidOCR,
adjudicates disagreements, removes duplicate slides and writes timestamped and
merged transcripts plus comparison and disagreement reports.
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

try:
    import cv2
except ImportError:
    cv2 = None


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

SUSPICIOUS = re.compile(r"[_*<>|&~^]")

ENGINE_CONF_FACTOR = {
    "rapidocr": 1.0,
    "tesseract_best": 0.88,
    "tesseract": 0.86,
}
HINDI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

ENGINE_ORDER = ("tesseract", "rapidocr", "tesseract_best")
ENGINE_LABELS = {
    "tesseract": "Tesseract",
    "rapidocr": "RapidOCR",
    "tesseract_best": "Tesseract (best)",
}
ENGINE_PREF = {"rapidocr": 0, "tesseract_best": 1, "tesseract": 2}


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
    selectors = [fmt]
    if not args.format:
        selectors.append(
            "bv*[height<=%d][protocol^=m3u8]/b[height<=%d][protocol^=m3u8]/b[height<=%d]/b"
            % (args.max_height, args.max_height, args.max_height))
    log("Downloading video...")
    for i, selector in enumerate(selectors):
        for stale in workdir.glob("source.*"):
            stale.unlink()
        cmd = ["yt-dlp", "--no-warnings", "--no-playlist", "-f", selector, "-o", template]
        if args.cookies:
            cmd += ["--cookies", args.cookies]
        cmd.append(url)
        try:
            run(cmd)
            break
        except subprocess.CalledProcessError:
            if i + 1 == len(selectors):
                raise
            log("Default yt-dlp formats failed (HTTP 403/DASH restriction); retrying with HLS/fallback formats")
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


def mask_text(a, color_mode, colors, args, margin_pct=None):
    if color_mode == "none":
        luma = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        bg = float(np.median(luma))
        mask = np.abs(luma - bg) > max(40.0, args.bg_distance * 0.5)
    else:
        if color_mode == "auto":
            bg = np.median(a.reshape(-1, 3), axis=0)
            luma_bg = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
            if luma_bg > 140:
                luma = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
                sat = a.max(axis=-1) - a.min(axis=-1)
                mask = (luma < 100) & (sat < 70)
            else:
                dist = np.sqrt(((a - bg) ** 2).sum(axis=-1))
                mask = dist > args.bg_distance
        else:
            mask = np.zeros(a.shape[:2], dtype=bool)
            for rgb in colors:
                dist = np.sqrt(((a - np.array(rgb)) ** 2).sum(axis=-1))
                mask |= dist < args.color_tol
    margin = args.mask_margin if margin_pct is None else margin_pct
    if margin:
        h, w = mask.shape
        my = int(round(h * margin / 100.0))
        mx = int(round(w * margin / 100.0))
        if my:
            mask[:my, :] = False
            mask[-my:, :] = False
        if mx:
            mask[:, :mx] = False
            mask[:, -mx:] = False
    return mask


def bbox_from_mask(mask, pad=0.015):
    if not mask.any():
        return None
    h, w = mask.shape
    if cv2 is not None:
        num, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        if num > 1:
            st = stats[1:]
            keep = st[:, cv2.CC_STAT_AREA] >= max(12, int(0.00012 * h * w))
            if keep.any():
                st = st[keep]
                x0 = int(st[:, cv2.CC_STAT_LEFT].min())
                y0 = int(st[:, cv2.CC_STAT_TOP].min())
                x1 = int((st[:, cv2.CC_STAT_LEFT] + st[:, cv2.CC_STAT_WIDTH]).max())
                y1 = int((st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT]).max())
            else:
                ys, xs = np.nonzero(mask)
                x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        else:
            ys, xs = np.nonzero(mask)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    else:
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    px = max(2, int(round(w * pad)))
    py = max(2, int(round(h * pad)))
    x0 = max(0, int(x0) - px)
    y0 = max(0, int(y0) - py)
    x1 = min(w, int(x1) + px)
    y1 = min(h, int(y1) + py)
    if x1 - x0 < max(8, int(w * 0.01)) or y1 - y0 < max(8, int(h * 0.01)):
        return None
    return x0, y0, x1, y1


def estimate_skew_angle(mask, max_angle=6.0):
    if cv2 is None or mask.sum() < 50:
        return 0.0
    h, w = mask.shape
    scale = min(1.0, 700.0 / max(1, w))
    sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(mask.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
    best = 0.0
    best_score = -1.0
    center = (sw / 2.0, sh / 2.0)
    for angle in np.arange(-max_angle, max_angle + 0.01, 0.5):
        mat = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rot = cv2.warpAffine(small, mat, (sw, sh), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rows = rot.sum(axis=1, dtype=np.float64)
        score = float(np.var(rows))
        if score > best_score:
            best_score = score
            best = float(angle)
    return 0.0 if abs(best) < 0.5 else best


def rotate_image(img, angle):
    if abs(angle) < 0.25:
        return img
    a = np.asarray(img)
    h, w = a.shape[:2]
    border = np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]), axis=0)
    fill = tuple(int(v) for v in border)
    if cv2 is not None:
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
        out = cv2.warpAffine(a, mat, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        return Image.fromarray(out)
    return img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=fill)


def make_tight_frame(frame_path, out_path, args, color_mode, colors):
    img = Image.open(frame_path).convert("RGB")
    meta = {"tight_crop": None, "deskew": 0.0}
    if getattr(args, "tight_crop", True):
        a = np.asarray(img).astype(np.int32)
        mask = mask_text(a, color_mode, colors, args, margin_pct=0.0)
        bbox = bbox_from_mask(mask)
        if bbox:
            img = img.crop(bbox)
            meta["tight_crop"] = bbox
    if getattr(args, "deskew", True):
        a = np.asarray(img).astype(np.int32)
        mask = mask_text(a, color_mode, colors, args, margin_pct=0.0)
        angle = estimate_skew_angle(mask)
        if angle:
            img = rotate_image(img, angle)
            meta["deskew"] = angle
    img.save(out_path)
    return meta


def apply_clahe(gray):
    gray = np.ascontiguousarray(gray.astype(np.uint8))
    if cv2 is None:
        return np.asarray(ImageOps.autocontrast(Image.fromarray(gray)))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def make_ocr_image(frame_path, out_png, args, color_mode, colors, variant=None):
    variant = variant or getattr(args, "preprocess_variant", "mask")
    im = Image.open(frame_path).convert("RGB")
    a = np.asarray(im).astype(np.int32)
    if variant in ("gray", "adaptive"):
        gray = np.asarray(im.convert("L"))
        dark_bg = gray.mean() < 128
        if dark_bg:
            gray = 255 - gray
        gray = np.asarray(ImageOps.autocontrast(Image.fromarray(gray)))
        gray = apply_clahe(gray)
        if variant == "gray":
            img = Image.fromarray(gray)
        else:
            h, w = gray.shape
            block = max(15, int(min(h, w) / 24))
            if block % 2 == 0:
                block += 1
            if cv2 is not None:
                th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY, block, 15)
                img = Image.fromarray(th)
            else:
                img = Image.fromarray(gray)
    elif variant == "mask":
        mask = mask_text(a, color_mode, colors, args)
        img = Image.fromarray(np.where(mask, 0, 255).astype("uint8"))
    else:
        raise ValueError("Unknown preprocess variant: %s" % variant)
    scale = float(getattr(args, "scale", 2))
    if abs(scale - 1.0) > 1e-6:
        img = img.resize((max(1, int(round(img.width * scale))),
                          max(1, int(round(img.height * scale)))), Image.LANCZOS)
    img.save(out_png)
    return variant


def tesseract_lines(img_path, lang, psm, extra, min_conf, scale=1, tessdata_dir=None):
    cmd = ["tesseract", str(img_path), "-", "-l", lang, "--psm", str(psm)]
    if tessdata_dir:
        cmd += ["--tessdata-dir", str(tessdata_dir)]
    cmd += ["-c", "preserve_interword_spaces=1"] + list(extra) + ["-c", "tessedit_create_tsv=1"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("tesseract failed: %s" % proc.stderr.strip())
    lines = {}
    order = []
    sc = float(scale) if scale else 1.0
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
            left = float(cols[6])
            top = float(cols[7])
            width = float(cols[8])
            height = float(cols[9])
        except ValueError:
            continue
        if conf < min_conf:
            continue
        if key not in lines:
            lines[key] = []
            order.append(key)
        lines[key].append({
            "text": word, "conf": conf, "x0": left, "x1": left + width,
            "top": top, "bottom": top + height, "height": height,
        })
    out = []
    for key in order:
        words = lines[key]
        if not words:
            continue
        x0 = min(w["x0"] for w in words) / sc
        x1 = max(w["x1"] for w in words) / sc
        top = min(w["top"] for w in words) / sc
        bottom = max(w["bottom"] for w in words) / sc
        conf = sum(w["conf"] for w in words) / len(words) / 100.0
        clean_words = []
        for w in words:
            clean_words.append({
                "text": w["text"], "conf": max(0.0, min(1.0, w["conf"] / 100.0)),
                "x0": w["x0"] / sc, "x1": w["x1"] / sc,
                "top": w["top"] / sc, "bottom": w["bottom"] / sc,
                "height": max(1.0, w["height"] / sc),
            })
        out.append({
            "text": " ".join(w["text"] for w in words),
            "conf": max(0.0, min(1.0, conf)),
            "cy": (top + bottom) / 2.0,
            "height": max(1.0, bottom - top),
            "top": top, "bottom": bottom, "x0": x0, "x1": x1,
            "words": clean_words, "psm": psm,
        })
    return out


def is_text_char(c):
    cat = unicodedata.category(c)
    return cat.startswith("L") or cat.startswith("M")


def clean_line(raw, min_letter_ratio):
    ln = raw.strip().strip("|").strip()
    if not ln or ln in ("-", "।", "॥"):
        return None
    ln = re.sub(r"\s+", " ", SUSPICIOUS.sub(" ", ln)).strip()
    if not ln or ln in ("-", "।", "॥"):
        return None
    if ".." in ln and len(ln) < 15:
        return None
    chars = [c for c in ln if not c.isspace()]
    text_chars = [c for c in chars if is_text_char(c)]
    if len(text_chars) < 2:
        return None
    if len(text_chars) / len(chars) < min_letter_ratio:
        return None
    if ln.endswith("॥") and len(text_chars) < 10:
        return None
    return ln


def clean_lines(lines, min_letter_ratio):
    out = []
    for i, item in enumerate(lines):
        cleaned = clean_line(item["text"], min_letter_ratio)
        if cleaned:
            entry = {"text": cleaned, "conf": item["conf"]}
            entry["cy"] = item.get("cy", float(i))
            entry["height"] = item.get("height", 1.0)
            for key in ("top", "bottom", "x0", "x1", "words", "psm"):
                if key in item:
                    entry[key] = item[key]
            out.append(entry)
    return out


def clean_text(text, min_letter_ratio):
    out = []
    for raw in text.splitlines():
        ln = clean_line(raw, min_letter_ratio)
        if ln:
            out.append(ln)
    return "\n".join(out)


_RAPID_ENGINE = None


def get_rapid_engine():
    global _RAPID_ENGINE
    if _RAPID_ENGINE is not None:
        return _RAPID_ENGINE
    try:
        from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR
        import logging
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    except ImportError as exc:
        raise SystemExit(
            "Missing second OCR engine dependency: %s\nInstall with: pip install -r requirements.txt"
            % exc.name)
    _RAPID_ENGINE = RapidOCR(params={
        "Global.use_cls": False,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.model_type": ModelType.SMALL,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.lang_type": "devanagari",
        "Rec.model_type": ModelType.MOBILE,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
    })
    return _RAPID_ENGINE


def rapid_lines(frame_path, engine, min_conf, min_letter_ratio):
    res = engine(str(frame_path))
    txts = getattr(res, "txts", None) if res is not None else None
    if not txts:
        return []
    scores = getattr(res, "scores", None) or [0.0] * len(txts)
    boxes = getattr(res, "boxes", None)
    items = []
    for i, text in enumerate(txts):
        text = (text or "").strip()
        if not text:
            continue
        try:
            score = float(scores[i])
        except (IndexError, TypeError, ValueError):
            score = 0.0
        if boxes is not None and len(boxes) == len(txts):
            box = np.asarray(boxes[i], dtype=float)
            xs = box[:, 0]
            ys = box[:, 1]
            x0 = float(xs.min())
            x1 = float(xs.max())
            top = float(ys.min())
            bottom = float(ys.max())
            cy = float((top + bottom) / 2.0)
            height = float(max(1.0, bottom - top))
        else:
            x0 = float(i)
            x1 = x0 + 1.0
            top = cy = float(i)
            bottom = top + 1.0
            height = 1.0
        items.append({
            "text": text, "conf": score, "x0": x0, "x1": x1,
            "top": top, "bottom": bottom, "cy": cy, "height": height,
        })
    if not items:
        return []
    items.sort(key=lambda it: it["cy"])
    rows = []
    for item in items:
        placed = None
        for row in rows:
            overlap = max(0.0, min(item["bottom"], row["bottom"]) - max(item["top"], row["top"]))
            min_h = max(1.0, min(item["height"], row["height"]))
            if overlap / min_h >= 0.45 or abs(item["cy"] - row["cy"]) <= max(4.0, 0.45 * min_h):
                placed = row
                break
        if placed is None:
            rows.append({
                "cy": item["cy"], "height": item["height"],
                "top": item["top"], "bottom": item["bottom"], "items": [item],
            })
        else:
            placed["items"].append(item)
            xs0 = min(it["x0"] for it in placed["items"])
            xs1 = max(it["x1"] for it in placed["items"])
            top = min(it["top"] for it in placed["items"])
            bottom = max(it["bottom"] for it in placed["items"])
            placed.update({
                "x0": xs0, "x1": xs1, "top": top, "bottom": bottom,
                "cy": (top + bottom) / 2.0, "height": max(1.0, bottom - top),
            })
    out = []
    for row in sorted(rows, key=lambda r: r["cy"]):
        ordered = sorted(row["items"], key=lambda it: it["x0"])
        text = " ".join(it["text"] for it in ordered)
        cleaned = clean_line(text, min_letter_ratio)
        if not cleaned:
            continue
        conf = sum(it["conf"] for it in ordered) / len(ordered)
        conf = max(0.0, min(1.0, conf))
        if conf >= min_conf:
            out.append({
                "text": cleaned, "conf": conf,
                "cy": row["cy"], "height": row["height"],
                "top": row.get("top", row["cy"] - row["height"] / 2.0),
                "bottom": row.get("bottom", row["cy"] + row["height"] / 2.0),
                "x0": row.get("x0", min(it["x0"] for it in ordered)),
                "x1": row.get("x1", max(it["x1"] for it in ordered)),
                "words": ordered,
            })
    return out


def avg_conf(lines):
    if not lines:
        return 0.0
    return sum(line["conf"] for line in lines) / len(lines)


def engine_label(source):
    return ENGINE_LABELS.get(source, source)


def active_engine_sources(args):
    sources = ["tesseract"]
    if getattr(args, "second_engine", "none") == "rapidocr":
        sources.append("rapidocr")
    if getattr(args, "third_engine", "none") == "tessdata-best":
        sources.append("tesseract_best")
    return [s for s in ENGINE_ORDER if s in sources]


def keep_single_line(source, line):
    nt = norm_text(line["text"])
    if source in ("tesseract", "tesseract_best"):
        return line["conf"] >= 0.65 and not (len(nt) < 4 and line["conf"] < 0.9)
    return True


def calibrate_conf(source, conf):
    try:
        c = float(conf)
    except (TypeError, ValueError):
        c = 0.0
    return max(0.0, min(1.0, c * ENGINE_CONF_FACTOR.get(source, 0.86)))


def graphemes(text):
    out = []
    for ch in text or "":
        if unicodedata.category(ch).startswith("M") and out and not out[-1].isspace():
            out[-1] += ch
        else:
            out.append(ch)
    return out


def vote_text(cands):
    if not cands:
        return ""
    if len(cands) == 1:
        return cands[0]["text"]
    anchor = max(cands, key=lambda c: (
        calibrate_conf(c["source"], c.get("conf", 0.0)),
        -ENGINE_PREF.get(c["source"], 9)))
    ag = graphemes(anchor["text"])
    if not ag:
        return anchor["text"]
    columns = [{} for _ in ag]
    boundary = [[] for _ in range(len(ag) + 1)]
    total_weight = 0.0
    for cand in cands:
        cg = graphemes(cand["text"])
        ratio = SequenceMatcher(None, ag, cg, autojunk=False).ratio() if cg else 0.0
        weight = max(0.05, calibrate_conf(cand["source"], cand.get("conf", 0.0)))
        weight *= 0.5 + 0.5 * ratio
        total_weight += weight
        sm = SequenceMatcher(None, ag, cg, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("equal", "replace"):
                n = min(i2 - i1, j2 - j1)
                for k in range(n):
                    ch = cg[j1 + k]
                    col = columns[i1 + k]
                    col[ch] = col.get(ch, 0.0) + weight
            elif tag == "insert":
                boundary[i1].append(("".join(cg[j1:j2]), weight))
    out = []
    for i, col in enumerate(columns):
        if boundary[i]:
            phrases = {}
            for phrase, w in boundary[i]:
                phrases[phrase] = phrases.get(phrase, 0.0) + w
            phrase, w = max(phrases.items(), key=lambda kv: (kv[1], len(kv[0])))
            if total_weight > 0 and w >= 0.5 * total_weight and phrase.strip():
                out.append(phrase)
        if not col:
            out.append(ag[i])
        else:
            best = max(col.items(), key=lambda kv: (round(kv[1], 6), kv[0] == ag[i]))[0]
            out.append(best)
    if boundary[len(ag)]:
        phrases = {}
        for phrase, w in boundary[len(ag)]:
            phrases[phrase] = phrases.get(phrase, 0.0) + w
        phrase, w = max(phrases.items(), key=lambda kv: (kv[1], len(kv[0])))
        if total_weight > 0 and w >= 0.5 * total_weight and phrase.strip():
            out.append(phrase)
    text = re.sub(r"\s+", " ", "".join(out)).strip()
    return text or anchor["text"]


def line_geometry(line):
    cy = float(line.get("cy", 0.0))
    height = float(line.get("height", 1.0) or 1.0)
    top = float(line.get("top", cy - height / 2.0))
    bottom = float(line.get("bottom", cy + height / 2.0))
    x0 = float(line.get("x0", 0.0))
    x1 = float(line.get("x1", x0 + 1.0))
    return x0, x1, top, bottom, cy, max(1.0, height)


def line_match_score(a, b):
    ax0, ax1, atop, abot, acy, ah = line_geometry(a)
    bx0, bx1, btop, bbot, bcy, bh = line_geometry(b)
    if ah <= 1.0 and bh <= 1.0 and acy == 0.0 and bcy == 0.0:
        return 1.0
    y_overlap = max(0.0, min(abot, bbot) - max(atop, btop))
    y_frac = y_overlap / max(1.0, min(ah, bh))
    cy_score = max(0.0, 1.0 - abs(acy - bcy) / max(ah, bh, 1.0))
    y_score = max(y_frac, cy_score)
    x_overlap = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    x_score = x_overlap / max(1.0, min(max(1.0, ax1 - ax0), max(1.0, bx1 - bx0)))
    text_sim = SequenceMatcher(None, norm_text(a["text"]), norm_text(b["text"])).ratio()
    return 0.55 * y_score + 0.15 * x_score + 0.30 * text_sim


def align_line_lists(anchor, other):
    n, m = len(anchor), len(other)
    if n == 0 or m == 0:
        return []
    gap = 0.18
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = -i * gap
    for j in range(1, m + 1):
        dp[0][j] = -j * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            score = line_match_score(anchor[i - 1], other[j - 1])
            match = dp[i - 1][j - 1] + (score if score >= 0.25 else -gap)
            dp[i][j] = max(match, dp[i - 1][j] - gap, dp[i][j - 1] - gap)
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            score = line_match_score(anchor[i - 1], other[j - 1])
            match = dp[i - 1][j - 1] + (score if score >= 0.25 else -gap)
            if abs(dp[i][j] - match) < 1e-9 and score >= 0.25:
                pairs.append((i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and abs(dp[i][j] - (dp[i - 1][j] - gap)) < 1e-9:
            i -= 1
        elif j > 0:
            j -= 1
        else:
            break
    pairs.reverse()
    return pairs


def merge_psm_lines(psm_runs):
    runs = [(psm, lines or []) for psm, lines in psm_runs if lines]
    if not runs:
        return []
    if len(runs) == 1:
        return runs[0][1]
    anchor_psm, anchor = max(runs, key=lambda r: (
        sum(line.get("conf", 0.0) for line in r[1]) / max(1, len(r[1])) * len(r[1]),
        len(r[1])))
    clusters = []
    for line in anchor:
        item = dict(line)
        item["psm"] = anchor_psm
        clusters.append({"line": item, "candidates": [item]})
    for psm, lines in runs:
        if psm == anchor_psm:
            continue
        pairs = align_line_lists(anchor, lines)
        matched = set()
        for ai, bi in pairs:
            item = dict(lines[bi])
            item["psm"] = psm
            clusters[ai]["candidates"].append(item)
            matched.add(bi)
        for bi, line in enumerate(lines):
            if bi in matched:
                continue
            item = dict(line)
            item["psm"] = psm
            clusters.append({"line": item, "candidates": [item]})
    out = []
    for c in clusters:
        best = max(c["candidates"], key=lambda l: (
            l.get("conf", 0.0), len(norm_text(l.get("text", "")))))
        out.append(best)
    return out


def run_tesseract_psms(img_path, psms, lang, extra, min_conf, scale, tessdata_dir, min_letter_ratio):
    runs = []
    for psm in psms:
        lines = clean_lines(
            tesseract_lines(img_path, lang, psm, extra, min_conf, scale, tessdata_dir),
            min_letter_ratio)
        runs.append((psm, lines))
    return merge_psm_lines(runs)


def judge_between(a, b):
    na = norm_text(a["text"])
    nb = norm_text(b["text"])
    la = engine_label(a.get("source", "A"))
    lb = engine_label(b.get("source", "B"))
    if not na:
        return "b", "%s line has no text characters" % la
    if not nb:
        return "a", "%s line has no text characters" % lb
    if na == nb:
        if ENGINE_PREF.get(a.get("source"), 9) <= ENGINE_PREF.get(b.get("source"), 9):
            return "a", "same characters; preferred source"
        return "b", "same characters; preferred source"
    ca = calibrate_conf(a.get("source"), a.get("conf", 0.0))
    cb = calibrate_conf(b.get("source"), b.get("conf", 0.0))
    if nb in na and len(na) > len(nb) and ca >= cb - 0.08:
        return "a", "contains the %s result (more complete)"
    if na in nb and len(nb) > len(na) and cb >= ca - 0.08:
        return "b", "contains the %s result (more complete)"
    qa = ca - 0.03 * (len(SUSPICIOUS.findall(a["text"])) > 0)
    qb = cb - 0.03 * (len(SUSPICIOUS.findall(b["text"])) > 0)
    if qb - qa > 0.05:
        return "b", "higher calibrated confidence (+%.2f)" % (qb - qa)
    if qa - qb > 0.05:
        return "a", "higher calibrated confidence (+%.2f)" % (qa - qb)
    if ENGINE_PREF.get(a.get("source"), 9) <= ENGINE_PREF.get(b.get("source"), 9):
        return "a", "near tie; preferred %s" % la
    return "b", "near tie; preferred %s" % lb


def make_disagreement(cnum, cand_by_source, sources, winner, decision, reason):
    item = {
        "line": cnum,
        "chosen": winner["source"],
        "decision": decision,
        "reason": reason,
        "final": winner["text"],
        "candidates": {},
    }
    for src in sources:
        cand = cand_by_source.get(src)
        if cand is not None:
            item["candidates"][src] = {
                "text": cand["text"], "conf": round(cand["conf"], 3),
                "calibrated_conf": round(calibrate_conf(src, cand.get("conf", 0.0)), 3)}
        else:
            item["candidates"][src] = {"text": "", "conf": None, "calibrated_conf": None}
    for src in ENGINE_ORDER:
        cand = cand_by_source.get(src)
        item[src] = cand["text"] if cand is not None else ""
    item["tess_conf"] = round(cand_by_source["tesseract"]["conf"], 3) if "tesseract" in cand_by_source else 0.0
    item["rapid_conf"] = round(cand_by_source["rapidocr"]["conf"], 3) if "rapidocr" in cand_by_source else 0.0
    item["tess_best_conf"] = round(cand_by_source["tesseract_best"]["conf"], 3) if "tesseract_best" in cand_by_source else 0.0
    return item


def adjudicate(engine_lines):
    by_source = {}
    for source, lines in engine_lines:
        by_source[source] = lines or []
    sources = [s for s in ENGINE_ORDER if s in by_source]
    for source, _ in engine_lines:
        if source not in sources:
            sources.append(source)
    all_texts = {s: "\n".join(line["text"] for line in by_source[s]) for s in sources}
    comp = {
        "method": "empty", "agreement": 1.0,
        "tesseract": all_texts.get("tesseract", ""),
        "rapidocr": all_texts.get("rapidocr", ""),
        "tesseract_best": all_texts.get("tesseract_best", ""),
        "final": "", "disagreements": [],
    }
    nonempty = [s for s in sources if by_source[s]]
    if not nonempty:
        return "", comp
    if len(nonempty) == 1:
        only = nonempty[0]
        final = all_texts[only]
        comp.update({"method": only + "-only", "agreement": 1.0, "final": final})
        return final, comp

    anchor_source = max(nonempty, key=lambda s: (
        len(by_source[s]), -ENGINE_PREF.get(s, 9)))
    anchor_lines = by_source[anchor_source]
    clusters = []
    for line in anchor_lines:
        item = dict(line)
        item["source"] = anchor_source
        clusters.append({
            "cy": item.get("cy", 0.0), "height": item.get("height", 1.0),
            "entries": {anchor_source: item},
        })
    for src in nonempty:
        if src == anchor_source:
            continue
        pairs = align_line_lists(anchor_lines, by_source[src])
        matched_other = set()
        for ai, bi in pairs:
            item = dict(by_source[src][bi])
            item["source"] = src
            clusters[ai]["entries"][src] = item
            matched_other.add(bi)
        for bi, line in enumerate(by_source[src]):
            if bi in matched_other:
                continue
            item = dict(line)
            item["source"] = src
            clusters.append({
                "cy": item.get("cy", 0.0), "height": item.get("height", 1.0),
                "entries": {src: item},
            })
    clusters.sort(key=lambda c: c["cy"])

    final_lines = []
    disagreements = []
    for cnum, c in enumerate(clusters, 1):
        cand_by_source = c["entries"]
        cands = [cand_by_source[s] for s in sources if s in cand_by_source]
        if not cands:
            continue
        if len(cands) == 1:
            winner = cands[0]
            if not keep_single_line(winner["source"], winner):
                continue
            final_lines.append(winner["text"])
            disagreements.append(make_disagreement(
                cnum, cand_by_source, sources, winner, "single",
                "only %s detected this line" % engine_label(winner["source"])))
            continue
        groups = []
        for cand in cands:
            nc = norm_text(cand["text"])
            placed = None
            for group in groups:
                if any(
                        nc == norm_text(other["text"]) or
                        SequenceMatcher(None, nc, norm_text(other["text"])).ratio() >= 0.985
                        for other in group):
                    placed = group
                    break
            if placed is None:
                groups.append([cand])
            else:
                placed.append(cand)
        if len(groups) == 1:
            if len({norm_text(c["text"]) for c in cands}) == 1:
                winner = min(cands, key=lambda c: (
                    ENGINE_PREF.get(c["source"], 9), -c["conf"]))
                final_lines.append(winner["text"])
            else:
                voted = vote_text(cands)
                anchor = max(cands, key=lambda c: (
                    calibrate_conf(c["source"], c.get("conf", 0.0)),
                    -ENGINE_PREF.get(c["source"], 9)))
                winner = dict(anchor)
                winner["text"] = voted
                final_lines.append(winner["text"])
                disagreements.append(make_disagreement(
                    cnum, cand_by_source, sources, winner, "consensus",
                    "all %d candidates near-identical; weighted character consensus" % len(cands)))
            continue
        majority = [g for g in groups if len(g) >= 2]
        if majority:
            group = max(majority, key=len)
            voted = vote_text(group)
            anchor = max(group, key=lambda c: (
                calibrate_conf(c["source"], c.get("conf", 0.0)),
                -ENGINE_PREF.get(c["source"], 9)))
            winner = dict(anchor)
            winner["text"] = voted
            if len({norm_text(c["text"]) for c in group}) == 1:
                reason = "majority (%d/%d agree on normalized text)" % (len(group), len(cands))
            else:
                reason = "majority (%d/%d near-identical; weighted character consensus)" % (
                    len(group), len(cands))
            member_ids = {id(c) for c in group}
            minority = [c for c in cands if id(c) not in member_ids]
            decision = "majority"
            if len(minority) == 1:
                m = minority[0]
                wn = norm_text(winner["text"])
                mn = norm_text(m["text"])
                if wn and wn in mn and len(mn) >= len(wn) + 4 and calibrate_conf(
                        m["source"], m.get("conf", 0.0)) >= calibrate_conf(
                        winner["source"], winner.get("conf", 0.0)) - 0.10:
                    winner = m
                    decision = "heuristic"
                    reason = "lone result is more complete and contains the majority text (confidence comparable)"
            final_lines.append(winner["text"])
            disagreements.append(make_disagreement(
                cnum, cand_by_source, sources, winner, decision, reason))
            continue
        candidate_sources = [c["source"] for c in cands]
        best_sim = 0.0
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                sim = SequenceMatcher(None, norm_text(cands[i]["text"]), norm_text(cands[j]["text"])).ratio()
                if sim > best_sim:
                    best_sim = sim
        if len(cands) >= 3 and best_sim >= 0.55:
            voted = vote_text(cands)
            anchor = max(cands, key=lambda c: (
                calibrate_conf(c["source"], c.get("conf", 0.0)),
                -ENGINE_PREF.get(c["source"], 9)))
            winner = dict(anchor)
            winner["text"] = voted
            reason = "weighted character consensus after sequence alignment (max similarity %.2f)" % best_sim
            decision = "consensus"
        elif len(cands) == 2:
            which, reason = judge_between(cands[0], cands[1])
            winner = cands[0] if which == "a" else cands[1]
            decision = "heuristic"
        else:
            wins = [0] * len(cands)
            reasons = []
            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    which, _ = judge_between(cands[i], cands[j])
                    wins[i if which == "a" else j] += 1
            best = max(wins)
            top = [i for i, w in enumerate(wins) if w == best]
            if len(top) == 1:
                winner = cands[top[0]]
                reason = "heuristic pairwise wins: %d/%d pair comparisons" % (
                    best, len(cands) - 1)
            else:
                tied = [cands[i] for i in top]
                winner = min(tied, key=lambda c: (
                    -calibrate_conf(c["source"], c.get("conf", 0.0)),
                    ENGINE_PREF.get(c["source"], 9)))
                reason = "heuristic pairwise tie (%d pair wins each); chose highest calibrated confidence/preferred source" % best
            decision = "heuristic"
        final_lines.append(winner["text"])
        disagreements.append(make_disagreement(
            cnum, cand_by_source, sources, winner, decision, reason))

    final = "\n".join(final_lines)
    had_majority = any(d["decision"] == "majority" for d in disagreements)
    had_heuristic = any(d["decision"] == "heuristic" for d in disagreements)
    had_consensus = any(d["decision"] == "consensus" for d in disagreements)
    parts = []
    if had_majority:
        parts.append("majority")
    if had_consensus:
        parts.append("consensus")
    if had_heuristic:
        parts.append("heuristic")
    if not parts:
        method = "identical"
    else:
        method = "+".join(parts) if len(parts) > 1 else parts[0]
    pair = [s for s in ("tesseract", "rapidocr") if by_source.get(s)]
    if len(pair) < 2:
        pair = nonempty[:2]
    agreement = round(SequenceMatcher(
        None, norm_text(all_texts[pair[0]]), norm_text(all_texts[pair[1]])).ratio(), 3) if len(pair) >= 2 else 1.0
    comp.update({"method": method, "agreement": agreement, "final": final,
                 "disagreements": disagreements})
    return final, comp


def norm_text(text):
    return "".join(c for c in text if unicodedata.category(c)[0] in ("L", "N", "M"))


_HINDI_LEXICON_CACHE = {}


def load_hindi_lexicon(path):
    key = str(path)
    if key in _HINDI_LEXICON_CACHE:
        return _HINDI_LEXICON_CACHE[key]
    lex = set()
    p = Path(path)
    if p.is_file():
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            word = line.split("/", 1)[0].strip()
            word = unicodedata.normalize("NFKC", word)
            if word and all(unicodedata.category(c)[0] in ("L", "M") for c in word):
                lex.add(word)
    _HINDI_LEXICON_CACHE[key] = lex
    return lex


def _split_token(token):
    i, j = 0, len(token)
    while i < j and not is_text_char(token[i]) and not token[i].isdigit():
        i += 1
    while j > i and not is_text_char(token[j - 1]) and not token[j - 1].isdigit():
        j -= 1
    return token[:i], token[i:j], token[j:]


def _edit1_candidates(word, alphabet):
    out = set()
    chars = list(word)
    n = len(chars)
    for i in range(n):
        out.add("".join(chars[:i] + chars[i + 1:]))
        for ch in alphabet:
            if ch != chars[i]:
                out.add("".join(chars[:i] + [ch] + chars[i + 1:]))
        if i + 1 < n:
            out.add("".join(chars[:i] + [chars[i + 1], chars[i]] + chars[i + 2:]))
    for i in range(n + 1):
        for ch in alphabet:
            out.add("".join(chars[:i] + [ch] + chars[i:]))
    return out


_CONFUSABLE_PAIRS = {
    frozenset(pair) for pair in (
        ("ि", "ी"), ("ु", "ू"), ("े", "ै"), ("ो", "ौ"),
        ("ं", "ँ"), ("श", "ष"), ("त", "ट"), ("द", "ड"),
        ("न", "ण"), ("ब", "व"), ("स", "श"), ("र", "न"),
    )
}
_DEVANAGARI_ALPHABET = (
    "अआइईउऊऋएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह"
    "ािीुूृेैोौंँः्"
)


def _conservative_lexicon_fix(core, lexicon):
    base = unicodedata.normalize("NFKC", core)
    if base in lexicon or len(base) < 4:
        return core
    if not all(unicodedata.category(c)[0] in ("L", "M") for c in base):
        return core
    candidates = [w for w in _edit1_candidates(base, _DEVANAGARI_ALPHABET) if w in lexicon]
    if len(candidates) != 1:
        return core
    cand = candidates[0]
    if len(cand) != len(base):
        return core
    diffs = [i for i in range(len(base)) if base[i] != cand[i]]
    if len(diffs) != 1:
        return core
    i = diffs[0]
    if frozenset((base[i], cand[i])) not in _CONFUSABLE_PAIRS:
        return core
    return cand


def post_correct_text(text, mode, lexicon=None):
    if not text or mode in (None, "off"):
        return text
    mode = mode.lower()

    def fix_token(match):
        token = match.group(0)
        pre, core, post = _split_token(token)
        if not core or not all(unicodedata.category(c)[0] in ("L", "M") for c in core):
            return token
        fixed = re.sub(r"([\u093e-\u094c\u0902\u0903\u094d])\1+", r"\1", core)
        if lexicon:
            for pat, repl in (("श्ष", "श्व"), ("श्ा", "शा")):
                if pat in fixed:
                    cand = fixed.replace(pat, repl)
                    if cand in lexicon:
                        fixed = cand
                        break
        if mode == "lexicon" and lexicon:
            fixed = _conservative_lexicon_fix(fixed, lexicon)
        return pre + fixed + post

    return re.sub(r"\S+", fix_token, text)


def group_slides(results, threshold):
    groups = []
    for item in results:
        t = item["time"]
        text = item["text"]
        comp = item.get("comp")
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
                    g["comp"] = comp
                continue
        if len(n) >= 80:
            duplicate = None
            for g in groups:
                gn = norm_text(g["text"])
                if len(gn) < 80:
                    continue
                if SequenceMatcher(None, gn, n).ratio() >= max(threshold, 0.97):
                    duplicate = g
                    break
            if duplicate is not None:
                duplicate["times"].append(t)
                if len(n) > len(norm_text(duplicate["text"])):
                    duplicate["text"] = text
                    duplicate["comp"] = comp
                continue
        groups.append({"times": [t], "text": text, "comp": comp})
    return groups


def fmt_time(seconds):
    seconds = int(round(seconds))
    return "%02d:%02d" % (seconds // 60, seconds % 60)


def write_outputs(outdir, source, args, groups):
    sources = active_engine_sources(args)
    engine_label_text = " + ".join(engine_label(s) for s in sources)
    timestamped = [
        "Video: %s" % source,
        "OCR language: %s" % args.lang,
        "OCR engines: %s" % engine_label_text,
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
        "OCR engines: %s" % engine_label_text,
        "Text extracted from video frames",
        "=" * 60,
        "",
    ]
    for p in paragraphs:
        merged.append(p + "\n")
    (outdir / "transcript.txt").write_text(
        "\n".join(merged).rstrip() + "\n", encoding="utf-8")

    slides = []
    comparison_slides = []
    for g in groups:
        comp = g.get("comp") or {}
        slides.append({
            "time": g["times"][0], "timestamp": fmt_time(g["times"][0]),
            "all_times": g["times"], "text": g["text"],
        })
        entry = {
            "time": g["times"][0], "timestamp": fmt_time(g["times"][0]),
            "all_times": g["times"], "final": g["text"],
            "method": comp.get("method", ""),
            "agreement": comp.get("agreement"),
            "disagreements": comp.get("disagreements", []),
        }
        for src in ENGINE_ORDER:
            entry[src] = comp.get(src, "")
        for key in ("preprocess_variant", "tight_crop", "deskew", "psms",
                    "retry_used", "retry_attempted", "retry_agreement", "post_correct"):
            if key in comp:
                entry[key] = comp[key]
        comparison_slides.append(entry)
    (outdir / "slides.json").write_text(
        json.dumps({"source": source, "language": args.lang, "slides": slides},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (outdir / "ocr_comparison.json").write_text(
        json.dumps({
            "source": source, "language": args.lang, "engines": sources,
            "slides": comparison_slides,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    n_disagree = sum(1 for s in comparison_slides if s["disagreements"])
    n_major = sum(1 for s in comparison_slides if any(
        d["decision"] == "majority" for d in s["disagreements"]))
    n_heur = sum(1 for s in comparison_slides if any(
        d["decision"] == "heuristic" for d in s["disagreements"]))
    n_cons = sum(1 for s in comparison_slides if any(
        d["decision"] == "consensus" for d in s["disagreements"]))
    report = [
        "Video: %s" % source,
        "Engines: %s" % engine_label_text,
        "Slides: %d | with disagreements: %d | majority-resolved slides: %d | consensus slides: %d | heuristic tie-break slides: %d" % (
            len(comparison_slides), n_disagree, n_major, n_cons, n_heur),
        "=" * 60,
        "",
    ]
    for cs in comparison_slides:
        if not cs["disagreements"]:
            continue
        report.append("[%s] method=%s agreement=%.3f" % (
            cs["timestamp"], cs["method"], cs["agreement"] or 0.0))
        for d in cs["disagreements"]:
            if d.get("line") is None:
                report.append("Whole slide:")
            else:
                report.append("Line %s:" % d["line"])
            for src in sources:
                cand = (d.get("candidates") or {}).get(src)
                label = engine_label(src).ljust(18)
                if cand and cand.get("text"):
                    report.append("  %s [%.2f]: %s" % (label, cand["conf"], cand["text"]))
                else:
                    report.append("  %s: (no line)" % label)
            decision = d.get("decision", "")
            if decision == "heuristic":
                decision = "heuristic tie-break"
            elif decision == "consensus":
                decision = "weighted character consensus"
            report.append("  Decision: %s" % decision)
            report.append("  Chosen: %s" % engine_label(d["chosen"]))
            report.append("  Reason: %s" % d["reason"])
            report.append("  Final: %s" % d["final"])
        report.append("")
    (outdir / "disagreement_report.txt").write_text(
        "\n".join(report).rstrip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Extract text from video frames using Tesseract and RapidOCR.",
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
    parser.add_argument("--second-engine", choices=("rapidocr", "none"), default="rapidocr",
                        help="Second offline OCR engine for cross-checking (RapidOCR currently supports Hindi)")
    parser.add_argument("--min-conf-rapid", type=float, default=0.45,
                        help="Minimum RapidOCR line confidence (0-1) to keep")
    parser.add_argument("--third-engine", choices=("tessdata-best", "none"), default="tessdata-best",
                        help="Third OCR pass: Tesseract using the tessdata_best Hindi model (currently Hindi only)")
    parser.add_argument("--third-tessdata-dir", default=None,
                        help="Directory containing hin.traineddata for the third OCR pass (default: models/tessdata_best beside the script)")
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
    parser.add_argument("--scale", type=int, default=3, help="Upscale factor before OCR")
    parser.add_argument("--preprocess-variant", choices=("mask", "gray", "adaptive"), default="mask",
                        help="Image preprocessing used before Tesseract OCR")
    parser.add_argument("--no-tight-crop", action="store_false", dest="tight_crop", default=True,
                        help="Disable automatic tight crop around detected text")
    parser.add_argument("--no-deskew", action="store_false", dest="deskew", default=True,
                        help="Disable automatic skew correction")
    parser.add_argument("--psms", default=None,
                        help="Comma-separated Tesseract PSMs to compare/merge (default: just --psm)")
    parser.add_argument("--low-agreement-threshold", type=float, default=0.72,
                        help="Retry Tesseract with an alternate preprocessing variant when cross-engine agreement is below this")
    parser.add_argument("--retry-variant", choices=("none", "mask", "gray", "adaptive"), default="gray",
                        help="Alternate preprocessing variant for low-agreement retry")
    parser.add_argument("--post-correct", choices=("off", "patterns", "lexicon"), default="lexicon",
                        help="Conservative Devanagari post-correction (patterns safe; lexicon uses restricted confusion-pair repair)")
    parser.add_argument("--hindi-dict", default=str(Path(__file__).resolve().parent / "models" / "hindi_dict" / "hi_IN.dic"),
                        help="Hindi Hunspell .dic file used for post-correction")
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

    if args.second_engine == "rapidocr" and "hin" not in args.lang.lower():
        log("RapidOCR second engine currently supports Hindi (hin) only; disabling it")
        args.second_engine = "none"
    if args.third_engine == "tessdata-best":
        if "hin" not in args.lang.lower():
            log("Third OCR pass currently supports Hindi (hin) only; disabling it")
            args.third_engine = "none"
        else:
            if not args.third_tessdata_dir:
                args.third_tessdata_dir = str(
                    Path(__file__).resolve().parent / "models" / "tessdata_best")
            if not (Path(args.third_tessdata_dir) / "hin.traineddata").is_file():
                log("Third OCR model not found in %s; disabling third pass" % args.third_tessdata_dir)
                args.third_engine = "none"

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

        rapid_engine = get_rapid_engine() if args.second_engine == "rapidocr" else None
        psms = [args.psm]
        if args.psms:
            try:
                psms = [int(x.strip()) for x in args.psms.split(",") if x.strip()]
            except ValueError:
                raise SystemExit("--psms must be comma-separated integers")
            if not psms:
                psms = [args.psm]
        lexicon = None
        if args.post_correct != "off":
            lexicon = load_hindi_lexicon(args.hindi_dict)
            if args.post_correct == "lexicon" and not lexicon:
                log("Hindi dictionary not found/empty at %s; using pattern-only correction" % args.hindi_dict)
                args.post_correct = "patterns"

        results = []
        for idx, t in enumerate(times):
            frame_path = slides_dir / ("frame_%05d.png" % idx)
            extract_frame(video, t, crop, frame_path)
            if args.tight_crop or args.deskew:
                ocr_frame = workdir / ("tight_%05d.png" % idx)
                meta = make_tight_frame(frame_path, ocr_frame, args, color_mode, colors)
            else:
                ocr_frame = frame_path
                meta = {"tight_crop": None, "deskew": 0.0}
            ocr_img = workdir / ("ocr_%05d.png" % idx)
            variant = make_ocr_image(ocr_frame, ocr_img, args, color_mode, colors)
            t_lines = run_tesseract_psms(
                ocr_img, psms, args.lang, args.tesseract_arg, args.min_conf,
                args.scale, None, args.min_letter_ratio)
            r_lines = []
            engine_lines = [("tesseract", t_lines)]
            if rapid_engine is not None:
                r_lines = rapid_lines(
                    ocr_frame, rapid_engine, args.min_conf_rapid, args.min_letter_ratio)
                engine_lines.append(("rapidocr", r_lines))
            if args.third_engine == "tessdata-best":
                b_lines = run_tesseract_psms(
                    ocr_img, psms, args.lang, args.tesseract_arg, args.min_conf,
                    args.scale, args.third_tessdata_dir, args.min_letter_ratio)
                engine_lines.append(("tesseract_best", b_lines))
            final_text, comp = adjudicate(engine_lines)
            comp["preprocess_variant"] = variant
            comp["tight_crop"] = meta.get("tight_crop")
            comp["deskew"] = meta.get("deskew", 0.0)
            comp["psms"] = psms
            if args.retry_variant != "none" and comp.get("agreement", 1.0) < args.low_agreement_threshold:
                alt_variant = args.retry_variant
                if alt_variant == variant:
                    alt_variant = "adaptive" if variant == "gray" else "gray"
                alt_img = workdir / ("ocr_retry_%05d.png" % idx)
                make_ocr_image(ocr_frame, alt_img, args, color_mode, colors, variant=alt_variant)
                alt_t = run_tesseract_psms(
                    alt_img, psms, args.lang, args.tesseract_arg, args.min_conf,
                    args.scale, None, args.min_letter_ratio)
                alt_engine_lines = [("tesseract", alt_t)]
                if rapid_engine is not None:
                    alt_engine_lines.append(("rapidocr", r_lines))
                if args.third_engine == "tessdata-best":
                    alt_b = run_tesseract_psms(
                        alt_img, psms, args.lang, args.tesseract_arg, args.min_conf,
                        args.scale, args.third_tessdata_dir, args.min_letter_ratio)
                    alt_engine_lines.append(("tesseract_best", alt_b))
                alt_final, alt_comp = adjudicate(alt_engine_lines)
                if alt_comp.get("agreement", 0.0) > comp.get("agreement", 0.0) + 0.02:
                    alt_comp["preprocess_variant"] = alt_variant
                    alt_comp["tight_crop"] = meta.get("tight_crop")
                    alt_comp["deskew"] = meta.get("deskew", 0.0)
                    alt_comp["psms"] = psms
                    alt_comp["retry_used"] = True
                    final_text, comp = alt_final, alt_comp
                else:
                    comp["retry_attempted"] = alt_variant
                    comp["retry_agreement"] = alt_comp.get("agreement")
            if args.post_correct != "off":
                final_text = post_correct_text(final_text, args.post_correct, lexicon)
                comp["final"] = final_text
                comp["post_correct"] = args.post_correct
                for d in comp.get("disagreements", []):
                    d["final"] = post_correct_text(d["final"], args.post_correct, lexicon)
            results.append({"time": t, "text": final_text, "comp": comp})
            if (idx + 1) % 10 == 0 or idx + 1 == len(times):
                log("OCR %d/%d frames" % (idx + 1, len(times)))

        groups = group_slides(results, args.dedupe_threshold)
        write_outputs(outdir, source, args, groups)
        log("Done: %d unique slides written to %s" % (len(groups), outdir))
        log("  %s" % (outdir / "transcript.txt"))
        log("  %s" % (outdir / "transcript_timestamped.txt"))
        log("  %s" % (outdir / "slides.json"))
        log("  %s" % (outdir / "ocr_comparison.json"))
        log("  %s" % (outdir / "disagreement_report.txt"))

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
