#!/usr/bin/env python3
"""Evaluate PP-OCRv6_small_rec ONNX models using exact BetterGI C# preprocessing & CTC decoding.

Mirrors:
  - OcrUtils.ResizeNormImg (BGR, height=48, resized_w = max(1, ceil(48*w/h)), INTER_LINEAR, (x-127.5)*(2/255), NCHW)
  - Rec.cs + OcrUtils.GetLabelByIndex (argmax CTC greedy decode with BaseLoader YAML parsing)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import requests
import yaml

HF_STOCK_BASE = "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/main"
DEFAULT_STOCK_DIR = Path("pretrained/stock_v6_small_onnx")
MODEL_HEIGHT = 48


def download_stock_onnx(out_dir: Path = DEFAULT_STOCK_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for filename in ("inference.onnx", "inference.yml"):
        dest = out_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[cache] {dest} ({dest.stat().st_size:,} bytes)")
        else:
            url = f"{HF_STOCK_BASE}/{filename}"
            print(f"[download] {url} -> {dest}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "Mozilla/5.0"}) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            print(f"[saved] {dest} ({dest.stat().st_size:,} bytes)")
        paths.append(dest)
    return paths[0], paths[1]


def load_labels(yml_path: Path) -> list[str]:
    """Use BaseLoader so tokens like '0', 'on', 'no', 'y' remain strings (matches YamlDotNet)."""
    loader = getattr(yaml, "CBaseLoader", yaml.BaseLoader)
    with yml_path.open("r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=loader)
    return list(data["PostProcess"]["character_dict"])


def preprocess_bettergi(img_bgr: np.ndarray) -> np.ndarray:
    """Exact match to BetterGI OcrUtils.ResizeNormImg for single-line dynamic-width inference."""
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
    h, w = img_bgr.shape[:2]
    ratio = w / float(h)
    resized_w = max(1, int(math.ceil(MODEL_HEIGHT * ratio)))
    resized = cv2.resize(img_bgr, (resized_w, MODEL_HEIGHT), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) - 127.5) * (2.0 / 255.0)
    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def get_label_by_index(idx: int, labels: list[str]) -> str:
    n = len(labels)
    if 0 < idx <= n:
        return labels[idx - 1]
    if idx == n + 1:
        return " "
    raise IndexError(f"Index {idx} out of range for label count {n}")


def ctc_decode_bettergi(probs: np.ndarray, labels: list[str]) -> tuple[str, float]:
    """Exact match to Rec.cs argmax CTC greedy decode."""
    # probs shape: [T, C]
    max_indices = np.argmax(probs, axis=-1)
    max_vals = probs[np.arange(probs.shape[0]), max_indices]

    chars: list[str] = []
    score = 0.0
    last_index = 0
    for n, max_index in enumerate(max_indices):
        idx = int(max_index)
        if idx > 0 and not (n > 0 and idx == last_index):
            score += float(max_vals[n])
            chars.append(get_label_by_index(idx, labels))
        last_index = idx

    text = "".join(chars)
    mean_score = score / len(text) if text else 0.0
    return text, mean_score


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def load_label_file(data_dir: Path, label_file: Path) -> list[tuple[Path, str, str]]:
    items: list[tuple[Path, str, str]] = []
    with label_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            rel, gt = line.split("\t", 1)
            items.append((data_dir / rel, rel, gt))
    return items


def load_meta_map(label_file: Path) -> dict[str, dict[str, str]]:
    # Convention: hard_eval_list.txt -> hard_eval_meta.jsonl
    name = label_file.name
    if name.endswith("_list.txt"):
        meta_path = label_file.with_name(name[: -len("_list.txt")] + "_meta.jsonl")
    else:
        meta_path = label_file.with_suffix(".meta.jsonl")
    meta: dict[str, dict[str, str]] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    meta[rec["path"]] = rec
    return meta


def create_session(onnx_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)


def infer_image(sess: ort.InferenceSession, labels: list[str], img_bgr: np.ndarray) -> tuple[str, float, float]:
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    tensor = preprocess_bettergi(img_bgr)
    t0 = time.perf_counter()
    output = sess.run([out_name], {inp_name: tensor})[0]
    ms = (time.perf_counter() - t0) * 1000.0
    text, score = ctc_decode_bettergi(output[0], labels)
    return text, score, ms


def evaluate_model(
    onnx_path: Path,
    yml_path: Path,
    data_dir: Path,
    label_file: Path,
    threads: int = 4,
) -> dict[str, Any]:
    labels = load_labels(yml_path)
    sess = create_session(onnx_path, threads=threads)
    samples = load_label_file(data_dir, label_file)
    meta_map = load_meta_map(label_file)

    exact = 0
    norm_exact = 0
    total_edits = 0
    total_chars = 0
    total_ms = 0.0
    records: list[dict[str, Any]] = []
    by_style: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "exact": 0, "edits": 0, "chars": 0})
    by_bucket: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "exact": 0, "edits": 0, "chars": 0})

    for img_path, rel, gt in samples:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        pred, score, ms = infer_image(sess, labels, img)
        total_ms += ms

        is_exact = pred == gt
        is_norm = "".join(pred.split()) == "".join(gt.split())
        edits = levenshtein(pred, gt)
        chars = max(len(gt), 1)
        exact += int(is_exact)
        norm_exact += int(is_norm)
        total_edits += edits
        total_chars += chars

        info = meta_map.get(rel, {})
        style = info.get("style", "unknown")
        bucket = info.get("bucket", "unknown")
        by_style[style]["total"] += 1
        by_style[style]["exact"] += int(is_exact)
        by_style[style]["edits"] += edits
        by_style[style]["chars"] += chars
        by_bucket[bucket]["total"] += 1
        by_bucket[bucket]["exact"] += int(is_exact)
        by_bucket[bucket]["edits"] += edits
        by_bucket[bucket]["chars"] += chars

        records.append(
            {
                "path": rel,
                "gt": gt,
                "pred": pred,
                "score": round(score, 4),
                "exact": is_exact,
                "edits": edits,
                "style": style,
                "bucket": bucket,
            }
        )

    n = len(samples)
    summary = {
        "model": str(onnx_path),
        "label_file": str(label_file),
        "count": n,
        "exact_acc": exact / n if n else 0.0,
        "norm_exact_acc": norm_exact / n if n else 0.0,
        "cer": total_edits / total_chars if total_chars else 0.0,
        "avg_latency_ms": total_ms / n if n else 0.0,
        "by_style": {
            k: {
                "count": v["total"],
                "exact_acc": v["exact"] / v["total"] if v["total"] else 0.0,
                "cer": v["edits"] / v["chars"] if v["chars"] else 0.0,
            }
            for k, v in sorted(by_style.items())
        },
        "by_bucket": {
            k: {
                "count": v["total"],
                "exact_acc": v["exact"] / v["total"] if v["total"] else 0.0,
                "cer": v["edits"] / v["chars"] if v["chars"] else 0.0,
            }
            for k, v in sorted(by_bucket.items())
        },
        "records": records,
    }
    return summary


def print_single_report(res: dict[str, Any], max_errors: int = 20) -> None:
    print(f"\n=== Evaluation: {res['model']} on {res['label_file']} ({res['count']} samples) ===")
    print(f"  Exact Match Acc : {res['exact_acc'] * 100:.2f}%")
    print(f"  Norm Exact Acc  : {res['norm_exact_acc'] * 100:.2f}%")
    print(f"  CER (edit/char) : {res['cer'] * 100:.2f}%")
    print(f"  Avg Latency     : {res['avg_latency_ms']:.2f} ms/image (CPU ORT)")

    if list(res["by_style"].keys()) != ["unknown"]:
        print("  By Style:")
        for st, m in res["by_style"].items():
            print(f"    {st:14s}: n={m['count']:4d} | exact={m['exact_acc']*100:6.2f}% | cer={m['cer']*100:5.2f}%")
    if list(res["by_bucket"].keys()) != ["unknown"]:
        print("  By Bucket:")
        for bk, m in res["by_bucket"].items():
            print(f"    {bk:14s}: n={m['count']:4d} | exact={m['exact_acc']*100:6.2f}% | cer={m['cer']*100:5.2f}%")

    errors = [r for r in res["records"] if not r["exact"]]
    print(f"  Errors ({len(errors)}/{res['count']}):")
    for r in errors[:max_errors]:
        print(f"    [{r['style']}|{r['bucket']}] GT={r['gt']!r} -> PRED={r['pred']!r} (score={r['score']:.3f})")


def print_comparison_report(base: dict[str, Any], cand: dict[str, Any], max_show: int = 20) -> None:
    print("\n=== Side-by-Side Comparison ===")
    print(f"  Dataset   : {base['label_file']} ({base['count']} samples)")
    print(f"  Baseline  : {base['model']}")
    print(f"  Candidate : {cand['model']}")
    print(
        f"  Exact Acc : {base['exact_acc']*100:.2f}% -> {cand['exact_acc']*100:.2f}% "
        f"({(cand['exact_acc']-base['exact_acc'])*100:+.2f} pp)"
    )
    print(
        f"  CER       : {base['cer']*100:.2f}% -> {cand['cer']*100:.2f}% "
        f"({(cand['cer']-base['cer'])*100:+.2f} pp)"
    )
    print(
        f"  Latency   : {base['avg_latency_ms']:.2f} ms -> {cand['avg_latency_ms']:.2f} ms"
    )

    if list(base["by_style"].keys()) != ["unknown"]:
        print("\n  By Style:")
        for st in sorted(base["by_style"].keys()):
            b = base["by_style"][st]
            c = cand["by_style"][st]
            print(
                f"    {st:14s}: exact {b['exact_acc']*100:6.2f}% -> {c['exact_acc']*100:6.2f}% "
                f"({(c['exact_acc']-b['exact_acc'])*100:+6.2f} pp) | "
                f"cer {b['cer']*100:5.2f}% -> {c['cer']*100:5.2f}%"
            )

    base_map = {r["path"]: r for r in base["records"]}
    cand_map = {r["path"]: r for r in cand["records"]}
    fixed, regressed, still_wrong = [], [], []
    for path, br in base_map.items():
        cr = cand_map[path]
        if not br["exact"] and cr["exact"]:
            fixed.append((br, cr))
        elif br["exact"] and not cr["exact"]:
            regressed.append((br, cr))
        elif not br["exact"] and not cr["exact"]:
            still_wrong.append((br, cr))

    print(f"\n  Fixed={len(fixed)} | Regressed={len(regressed)} | StillWrong={len(still_wrong)}")
    if fixed:
        print("  Sample Fixed:")
        for br, cr in fixed[:max_show]:
            print(f"    [{br['style']}] GT={br['gt']!r} | base={br['pred']!r} -> cand={cr['pred']!r}")
    if regressed:
        print("  Sample Regressed:")
        for br, cr in regressed[:max_show]:
            print(f"    [{br['style']}] GT={br['gt']!r} | base={br['pred']!r} -> cand={cr['pred']!r}")
    if still_wrong:
        print("  Sample Still Wrong:")
        for br, cr in still_wrong[:max_show]:
            print(f"    [{br['style']}] GT={br['gt']!r} | base={br['pred']!r} -> cand={cr['pred']!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-stock", action="store_true", help="Download stock PP-OCRv6_small_rec ONNX from HuggingFace")
    parser.add_argument("--stock-dir", type=Path, default=DEFAULT_STOCK_DIR)
    parser.add_argument("--model", type=Path, default=None, help="Single ONNX model to evaluate")
    parser.add_argument("--baseline", type=Path, default=None, help="Baseline ONNX model for comparison")
    parser.add_argument("--candidate", type=Path, default=None, help="Candidate ONNX model for comparison")
    parser.add_argument("--yml", type=Path, default=None, help="Shared inference.yml (or baseline yml)")
    parser.add_argument("--candidate-yml", type=Path, default=None, help="Optional separate yml for candidate")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--label-file", type=Path, default=Path("data/hard_eval_list.txt"))
    parser.add_argument("--single-image", type=Path, default=None, help="Run OCR on a single image file and print result")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-errors", type=int, default=20)
    args = parser.parse_args()

    if args.download_stock:
        onnx_p, yml_p = download_stock_onnx(args.stock_dir)
        print(f"[stock] Ready: {onnx_p}, {yml_p}")
        if not (args.model or args.baseline or args.single_image):
            return 0

    if args.single_image is not None:
        onnx_path = args.model or (args.stock_dir / "inference.onnx")
        yml_path = args.yml or onnx_path.with_name("inference.yml")
        labels = load_labels(yml_path)
        sess = create_session(onnx_path, threads=args.threads)
        img = cv2.imread(str(args.single_image), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {args.single_image}")
        text, score, ms = infer_image(sess, labels, img)
        print(f"[single] {args.single_image} ({img.shape[1]}x{img.shape[0]}) -> {text!r} (score={score:.4f}, {ms:.2f} ms)")
        return 0

    if args.baseline and args.candidate:
        base_yml = args.yml or args.baseline.with_name("inference.yml")
        cand_yml = args.candidate_yml or (args.candidate.with_name("inference.yml") if args.candidate.with_name("inference.yml").exists() else base_yml)
        base_res = evaluate_model(args.baseline, base_yml, args.data_dir, args.label_file, threads=args.threads)
        cand_res = evaluate_model(args.candidate, cand_yml, args.data_dir, args.label_file, threads=args.threads)
        print_comparison_report(base_res, cand_res, max_show=args.max_errors)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps({"baseline": base_res, "candidate": cand_res}, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[saved] {args.out_json}")
        return 0

    if args.model:
        yml_path = args.yml or args.model.with_name("inference.yml")
        res = evaluate_model(args.model, yml_path, args.data_dir, args.label_file, threads=args.threads)
        print_single_report(res, max_errors=args.max_errors)
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[saved] {args.out_json}")
        return 0

    parser.error("Provide --download-stock, --single-image, --model, or --baseline + --candidate")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
