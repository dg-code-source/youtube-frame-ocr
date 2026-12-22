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


def tesseract_lines(img_path, lang, psm, extra, min_conf, scale=1, tessdata_dir=None):
    cmd = ["tesseract", str(img_path), "-", "-l", lang, "--psm", str(psm)]
    if tessdata_dir:
        cmd += ["--tessdata-dir", str(tessdata_dir)]
    cmd += list(extra) + ["-c", "tessedit_create_tsv=1"]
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
            top = float(cols[7])
            height = float(cols[9])
        except ValueError:
            conf = -1.0
            top = 0.0
            height = 1.0
        if key not in lines:
            lines[key] = []
            order.append(key)
        if conf >= min_conf:
            lines[key].append((word, conf, top, height))
    out = []
    for key in order:
        if lines[key]:
            words = [w for w, _, _, _ in lines[key]]
            conf = sum(c for _, c, _, _ in lines[key]) / len(lines[key]) / 100.0
            top = sum(t for _, _, t, _ in lines[key]) / len(lines[key])
            height = sum(h for _, _, _, h in lines[key]) / len(lines[key])
            out.append({
                "text": " ".join(words), "conf": max(0.0, min(1.0, conf)),
                "cy": (top + height / 2.0) / max(1, scale),
                "height": max(1.0, height / max(1, scale)),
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
            cy = float((ys.min() + ys.max()) / 2.0)
            height = float(max(1.0, ys.max() - ys.min()))
        else:
            x0 = float(i)
            cy = 0.0
            height = 1.0
        items.append({"text": text, "conf": score, "x0": x0, "cy": cy, "height": height})
    if not items:
        return []
    items.sort(key=lambda it: it["cy"])
    rows = []
    for item in items:
        placed = None
        for row in rows:
            tol = max(6.0, 0.5 * min(item["height"], row["height"]))
            if abs(item["cy"] - row["cy"]) <= tol:
                placed = row
                break
        if placed is None:
            rows.append({"cy": item["cy"], "height": item["height"], "items": [item]})
        else:
            placed["items"].append(item)
            n = len(placed["items"])
            placed["cy"] = (placed["cy"] * (n - 1) + item["cy"]) / n
            placed["height"] = (placed["height"] * (n - 1) + item["height"]) / n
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
            out.append({"text": cleaned, "conf": conf, "cy": row["cy"], "height": row["height"]})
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
    if nb in na and len(na) > len(nb):
        return "a", "contains the %s result (more complete)" % lb
    if na in nb and len(nb) > len(na):
        return "b", "contains the %s result (more complete)" % la
    la_len, lb_len = len(na), len(nb)
    ca, cb = a["conf"], b["conf"]
    ratio = SequenceMatcher(None, na, nb).ratio()
    if la_len >= lb_len + 4 and ca >= cb - 0.05:
        return "a", "much longer text with comparable confidence"
    if lb_len >= la_len + 4 and cb >= ca - 0.05:
        return "b", "much longer text with comparable confidence"
    if la_len >= lb_len + 2 and ratio >= 0.7 and ca >= cb - 0.05:
        return "a", "longer similar text with comparable confidence"
    if lb_len >= la_len + 2 and ratio >= 0.7 and cb >= ca - 0.05:
        return "b", "longer similar text with comparable confidence"
    if cb - ca > 0.10:
        return "b", "higher confidence (+%.2f)" % (cb - ca)
    if ca - cb > 0.10:
        return "a", "higher confidence (+%.2f)" % (ca - cb)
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
                "text": cand["text"], "conf": round(cand["conf"], 3)}
        else:
            item["candidates"][src] = {"text": "", "conf": None}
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
    all_texts = {
        s: "\n".join(line["text"] for line in by_source[s]) for s in sources}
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

    entries = []
    for source in sources:
        for line in by_source[source]:
            item = dict(line)
            item["source"] = source
            entries.append({
                "cy": item.get("cy", 0.0), "height": item.get("height", 1.0),
                "source": source, "line": item,
            })
    entries.sort(key=lambda e: e["cy"])
    clusters = []
    for e in entries:
        if clusters:
            c = clusters[-1]
            tol = max(6.0, 0.6 * min(e["height"], c["height"]))
            same_source = any(x["source"] == e["source"] for x in c["entries"])
            if abs(e["cy"] - c["cy"]) <= tol and not same_source:
                c["entries"].append(e)
                c["cy"] = sum(x["cy"] for x in c["entries"]) / len(c["entries"])
                c["height"] = sum(x["height"] for x in c["entries"]) / len(c["entries"])
                continue
        clusters.append({"cy": e["cy"], "height": e["height"], "entries": [e]})

    final_lines = []
    disagreements = []
    for cnum, c in enumerate(clusters, 1):
        cand_by_source = {}
        for x in c["entries"]:
            cand_by_source.setdefault(x["source"], x["line"])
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
            if len(cands) == 1 or len({
                    norm_text(c["text"]) for c in cands}) == 1:
                winner = min(cands, key=lambda c: (
                    ENGINE_PREF.get(c["source"], 9), -c["conf"]))
            else:
                top_conf = max(c["conf"] for c in cands)
                near = [c for c in cands if c["conf"] >= top_conf - 0.08]
                winner = max(near, key=lambda c: (
                    len(norm_text(c["text"])), -ENGINE_PREF.get(c["source"], 9), c["conf"]))
            final_lines.append(winner["text"])
            continue
        majority = [g for g in groups if len(g) >= 2]
        if majority:
            group = max(majority, key=len)
            norms = {norm_text(c["text"]) for c in group}
            if len(norms) == 1:
                winner = min(group, key=lambda c: (
                    ENGINE_PREF.get(c["source"], 9), -c["conf"]))
                reason = "majority (%d/%d agree on normalized text)" % (len(group), len(cands))
            else:
                top_conf = max(c["conf"] for c in group)
                near = [c for c in group if c["conf"] >= top_conf - 0.08]
                winner = max(near, key=lambda c: (
                    len(norm_text(c["text"])), -ENGINE_PREF.get(c["source"], 9), c["conf"]))
                reason = "majority (%d/%d have near-identical text, similarity >= 0.985)" % (
                    len(group), len(cands))
            member_ids = {id(c) for c in group}
            minority = [c for c in cands if id(c) not in member_ids]
            decision = "majority"
            if len(minority) == 1:
                m = minority[0]
                wn = norm_text(winner["text"])
                mn = norm_text(m["text"])
                if wn and wn in mn and len(mn) >= len(wn) + 4 and m["conf"] >= winner["conf"] - 0.15:
                    winner = m
                    decision = "heuristic"
                    reason = "lone result is more complete and contains the majority text (confidence comparable)"
            final_lines.append(winner["text"])
            disagreements.append(make_disagreement(
                cnum, cand_by_source, sources, winner, decision, reason))
            continue
        if len(cands) == 2:
            which, reason = judge_between(cands[0], cands[1])
            winner = cands[0] if which == "a" else cands[1]
        else:
            wins = [0] * len(cands)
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
                    -c["conf"], ENGINE_PREF.get(c["source"], 9)))
                reason = "heuristic pairwise tie (%d pair wins each); chose highest confidence/preferred source" % best
        final_lines.append(winner["text"])
        disagreements.append(make_disagreement(
            cnum, cand_by_source, sources, winner, "heuristic", reason))

    final = "\n".join(final_lines)
    had_majority = any(d["decision"] == "majority" for d in disagreements)
    had_heuristic = any(d["decision"] == "heuristic" for d in disagreements)
    if not disagreements:
        method = "identical"
    elif had_majority and had_heuristic:
        method = "majority+heuristic"
    elif had_majority:
        method = "majority"
    elif had_heuristic:
        method = "heuristic"
    else:
        method = "single-engine"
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
    report = [
        "Video: %s" % source,
        "Engines: %s" % engine_label_text,
        "Slides: %d | with disagreements: %d | majority-resolved slides: %d | heuristic tie-break slides: %d" % (
            len(comparison_slides), n_disagree, n_major, n_heur),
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
        results = []
        for idx, t in enumerate(times):
            frame_path = slides_dir / ("frame_%05d.png" % idx)
            extract_frame(video, t, crop, frame_path)
            ocr_img = workdir / ("ocr_%05d.png" % idx)
            make_ocr_image(frame_path, ocr_img, args, color_mode, colors)
            t_lines = clean_lines(
                tesseract_lines(ocr_img, args.lang, args.psm, args.tesseract_arg, args.min_conf, args.scale),
                args.min_letter_ratio)
            engine_lines = [("tesseract", t_lines)]
            if rapid_engine is not None:
                r_lines = rapid_lines(
                    frame_path, rapid_engine, args.min_conf_rapid, args.min_letter_ratio)
                engine_lines.append(("rapidocr", r_lines))
            if args.third_engine == "tessdata-best":
                b_lines = clean_lines(
                    tesseract_lines(ocr_img, args.lang, args.psm, args.tesseract_arg,
                                    args.min_conf, args.scale, args.third_tessdata_dir),
                    args.min_letter_ratio)
                engine_lines.append(("tesseract_best", b_lines))
            final_text, comp = adjudicate(engine_lines)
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
