#!/usr/bin/env python3
import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path


def norm_text(text):
    text = unicodedata.normalize("NFKC", text or "")
    return "".join(c for c in text if unicodedata.category(c)[0] in ("L", "N", "M"))


def edit_distance(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def cer(pred, gt):
    g = norm_text(gt)
    p = norm_text(pred)
    if not g:
        return 0.0 if not p else float(len(p))
    return edit_distance(p, g) / len(g)


def candidate_text(row, source):
    val = (row.get("candidates") or {}).get(source)
    if isinstance(val, dict):
        return val.get("text", "") or ""
    return val or ""


def summarize(rows, key_fn):
    out = {}
    buckets = defaultdict(list)
    for r in rows:
        buckets[key_fn(r)].append(r)
    for k, items in sorted(buckets.items(), key=lambda kv: str(kv[0])):
        out[str(k)] = {
            "count": len(items),
            "cer": round(sum(i["cer"] for i in items) / len(items), 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="?", default="benchmark/labeled_lines.jsonl")
    ap.add_argument("--output", default="benchmark/metrics.json")
    ap.add_argument("--predictions", default=None,
                    help="Optional JSONL with id/final override predictions")
    ap.add_argument("--post-correct", choices=("off", "patterns", "lexicon"), default="off",
                    help="Apply yt_frame_ocr post-correction to final predictions before scoring")
    ap.add_argument("--hindi-dict", default="models/hindi_dict/hi_IN.dic",
                    help="Hindi Hunspell .dic path for post-correction")
    args = ap.parse_args()
    fixer = None
    if args.post_correct != "off":
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from yt_frame_ocr import load_hindi_lexicon, post_correct_text
        lex = load_hindi_lexicon(args.hindi_dict) if args.post_correct == "lexicon" else None
        fixer = lambda text: post_correct_text(text, args.post_correct, lex)
    rows = [json.loads(line) for line in Path(args.labels).read_text(encoding="utf-8").splitlines() if line.strip()]
    overrides = {}
    if args.predictions:
        for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = json.loads(line)
                overrides[p["id"]] = p
    sources = set()
    for r in rows:
        sources.update((r.get("candidates") or {}).keys())
    result = {"n": len(rows), "post_correct": args.post_correct,
              "engines": {}, "final": {}, "by_decision": {}, "by_video": {}, "oracle_engine": 0.0}
    for src in sorted(sources):
        vals = [{"cer": cer(candidate_text(r, src), r["corrected"])} for r in rows]
        result["engines"][src] = {
            "count": len(vals),
            "cer": round(sum(v["cer"] for v in vals) / len(vals), 4),
        }
    final_rows = []
    for r in rows:
        pred = overrides.get(r["id"], {}).get("final", r.get("final", ""))
        if fixer is not None:
            pred = fixer(pred)
        final_rows.append({**r, "pred_final": pred, "cer": cer(pred, r["corrected"])})
    result["final"] = {
        "count": len(final_rows),
        "cer": round(sum(v["cer"] for v in final_rows) / len(final_rows), 4),
    }
    result["by_decision"] = summarize(final_rows, lambda r: r.get("decision", "unknown"))
    result["by_video"] = summarize(final_rows, lambda r: r.get("video_id", "unknown"))
    oracle = []
    for r in rows:
        best = 1e9
        for src in sources:
            best = min(best, cer(candidate_text(r, src), r["corrected"]))
        oracle.append(best)
    result["oracle_engine"] = round(sum(oracle) / len(oracle), 4) if oracle else 0.0
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
