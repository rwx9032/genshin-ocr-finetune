#!/usr/bin/env python3
"""Export a fine-tuned PP-OCRv6_small_rec checkpoint to BetterGI-compatible slim.onnx.

Also supports --verify-only mode to validate any existing ONNX + inference.yml pair
against BetterGI's exact OrtOcrInferenceSession.HasBatchContract:
  - 1 float32 input, 4D shape [dynamic, 3, 48, dynamic]
  - output 0 float32, 3D shape [dynamic, seq_len, len(character_dict) + 2]
  - live ONNX Runtime forward passes for batch=1 ([1, 3, 48, 160]) and batch=4 ([4, 3, 48, 320])
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import yaml

EXPECTED_HEIGHT = 48
EXPECTED_CHANNELS = 3
EXPECTED_DICT_COUNT = 18708


def load_character_dict(yml_path: Path) -> list[str]:
    """Parse PostProcess.character_dict using BaseLoader (matches BetterGI YamlDotNet raw strings)."""
    if not yml_path.exists():
        raise FileNotFoundError(f"inference.yml not found: {yml_path}")
    loader = getattr(yaml, "CBaseLoader", yaml.BaseLoader)
    with yml_path.open("r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=loader)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML root in {yml_path}")
    post = data.get("PostProcess")
    if not isinstance(post, dict) or "character_dict" not in post:
        raise ValueError(f"Missing PostProcess.character_dict in {yml_path}")
    char_dict = post["character_dict"]
    if not isinstance(char_dict, list) or not all(isinstance(x, str) for x in char_dict):
        raise ValueError(f"Invalid character_dict format in {yml_path}")
    return char_dict


def _is_dynamic_dim(dim: Any) -> bool:
    return dim is None or isinstance(dim, str) or (isinstance(dim, int) and dim < 0)


def verify_bettergi_contract(onnx_path: Path, yml_path: Path, check_dict_len: bool = True) -> dict[str, Any]:
    """Verify exact BetterGI OrtOcrInferenceSession.HasBatchContract + live forward passes."""
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    labels = load_character_dict(yml_path)
    dict_len = len(labels)
    expected_classes = dict_len + 2  # index 0 = CTC blank, 1..dict_len = dict, dict_len+1 = space
    print(f"[yml] {yml_path}: {dict_len:,} character_dict entries (expected classes={expected_classes:,})")
    if check_dict_len and dict_len != EXPECTED_DICT_COUNT:
        print(
            f"[warn] Expected {EXPECTED_DICT_COUNT:,} official PP-OCRv6 dict entries, got {dict_len:,}."
        )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()

    if len(inputs) != 1:
        raise RuntimeError(f"BetterGI contract violation: expected 1 input, got {len(inputs)}")
    inp = inputs[0]
    out = outputs[0]

    print(f"[onnx] input : name={inp.name!r}, type={inp.type}, shape={inp.shape}")
    print(f"[onnx] output: name={out.name!r}, type={out.type}, shape={out.shape}")

    if inp.type != "tensor(float)":
        raise RuntimeError(f"Expected input type tensor(float), got {inp.type}")
    if out.type != "tensor(float)":
        raise RuntimeError(f"Expected output type tensor(float), got {out.type}")

    if len(inp.shape) != 4:
        raise RuntimeError(f"Expected 4D NCHW input, got {inp.shape}")
    in_b, in_c, in_h, in_w = inp.shape
    if not _is_dynamic_dim(in_b) or in_c != EXPECTED_CHANNELS or in_h != EXPECTED_HEIGHT or not _is_dynamic_dim(in_w):
        raise RuntimeError(
            f"BetterGI HasBatchContract failed on input shape {inp.shape}: "
            f"expected [dynamic, {EXPECTED_CHANNELS}, {EXPECTED_HEIGHT}, dynamic]"
        )

    if len(out.shape) != 3:
        raise RuntimeError(f"Expected 3D CTC output [batch, seq_len, classes], got {out.shape}")
    out_b, out_t, out_classes = out.shape
    if not _is_dynamic_dim(out_b):
        raise RuntimeError(f"Expected dynamic batch dim in output shape, got {out.shape}")
    if isinstance(out_classes, int) and out_classes != expected_classes:
        raise RuntimeError(
            f"Output class dim mismatch: model outputs {out_classes}, "
            f"but inference.yml dict+2 = {expected_classes}"
        )

    # Live forward passes for batch=1 and batch=4
    results: dict[str, list[int]] = {}
    for shape in ([1, 3, 48, 160], [4, 3, 48, 320]):
        dummy = np.random.default_rng(0).uniform(-1.0, 1.0, size=shape).astype(np.float32)
        y = sess.run([out.name], {inp.name: dummy})[0]
        if y.ndim != 3 or y.shape[0] != shape[0] or y.shape[2] != expected_classes:
            raise RuntimeError(
                f"Live forward pass shape mismatch for input {shape}: got {list(y.shape)}, "
                f"expected [{shape[0]}, T, {expected_classes}]"
            )
        if not np.all(np.isfinite(y)):
            raise RuntimeError(f"Non-finite output detected for input shape {shape}")
        row_sums = y.sum(axis=-1)
        is_prob = bool(np.allclose(row_sums, 1.0, atol=1e-2) and y.min() >= -1e-4)
        results[f"b{shape[0]}_w{shape[3]}"] = list(y.shape)
        print(
            f"[pass] forward {shape} -> {list(y.shape)} "
            f"(finite=True, min={y.min():.4f}, max={y.max():.4f}, softmax_probs={is_prob})"
        )

    print("[ok] BetterGI OrtOcrInferenceSession.HasBatchContract PASSED.")
    return {
        "input_name": inp.name,
        "input_shape": inp.shape,
        "output_name": out.name,
        "output_shape": out.shape,
        "dict_len": dict_len,
        "expected_classes": expected_classes,
        "forward_shapes": results,
    }


def export_model(
    config_path: Path,
    checkpoint: str,
    infer_dir: Path,
    out_dir: Path,
    opset: int,
    paddleocr_dir: Path,
    use_gpu: bool,
) -> tuple[Path, Path]:
    export_script = paddleocr_dir / "tools" / "export_model.py"
    if not export_script.exists():
        raise FileNotFoundError(f"PaddleOCR export_model.py not found: {export_script}")

    infer_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    # PaddlePaddle 3.3 CUDA exports linear layers as linear_v2, which Paddle2ONNX cannot convert.
    env["FLAGS_use_legacy_linear"] = "1"
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"

    cmd_export = [
        sys.executable,
        str(export_script),
        "-c",
        str(config_path),
        "-o",
        f"Global.use_gpu={'True' if use_gpu else 'False'}",
        f"Global.pretrained_model={checkpoint}",
        f"Global.save_inference_dir={infer_dir}",
    ]
    print(f"[export] {' '.join(cmd_export)}")
    subprocess.run(cmd_export, check=True, env=env)

    # Patch Paddle 3.3 float64 attributes in PIR inference.json -> float32 for Paddle2ONNX 2.0
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        patched = Path(tmp) / infer_dir.name
        shutil.copytree(infer_dir, patched)
        graph_json = patched / "inference.json"
        if graph_json.exists():
            text = graph_json.read_text(encoding="utf-8")
            patched_text = text.replace('"0.a_f64","D":', '"0.a_f32","D":')
            if patched_text != text:
                print("[patch] Rewrote 0.a_f64 -> 0.a_f32 in temporary inference.json")
                graph_json.write_text(patched_text, encoding="utf-8")

        cmd_onnx = [
            "paddlex",
            "--paddle2onnx",
            "--paddle_model_dir",
            str(patched),
            "--onnx_model_dir",
            str(out_dir),
            "--opset_version",
            str(opset),
        ]
        print(f"[paddle2onnx] {' '.join(cmd_onnx)}")
        subprocess.run(cmd_onnx, check=True, env=env)

    raw_onnx = out_dir / "inference.onnx"
    if not raw_onnx.exists():
        raise FileNotFoundError(f"Expected Paddle2ONNX output missing: {raw_onnx}")

    slim_onnx = out_dir / "slim.onnx"
    onnxslim_bin = shutil.which("onnxslim", path=env["PATH"])
    if onnxslim_bin:
        print(f"[onnxslim] {raw_onnx} -> {slim_onnx}")
        subprocess.run([onnxslim_bin, str(raw_onnx), str(slim_onnx)], check=True, env=env)
    else:
        print(f"[warn] onnxslim not found; copying {raw_onnx} -> {slim_onnx}")
        shutil.copy2(raw_onnx, slim_onnx)

    yml_out = out_dir / "inference.yml"
    yml_src = infer_dir / "inference.yml"
    if not yml_out.exists() and yml_src.exists():
        shutil.copy2(yml_src, yml_out)

    return slim_onnx, yml_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Only verify an existing ONNX + inference.yml pair")
    parser.add_argument("--onnx", type=Path, default=None, help="ONNX path for --verify-only")
    parser.add_argument("--yml", type=Path, default=None, help="inference.yml path for --verify-only")
    parser.add_argument("--config", type=Path, default=Path("configs/rec_ppocrv6_small_genshin.yml"))
    parser.add_argument("--checkpoint", type=str, default="output/rec_genshin/best_accuracy")
    parser.add_argument("--infer-dir", type=Path, default=Path("output/inference/rec_genshin"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/bettergi_onnx"))
    parser.add_argument("--paddleocr-dir", type=Path, default=Path("third_party/PaddleOCR"))
    parser.add_argument("--opset", type=int, default=11)
    parser.add_argument("--cpu", action="store_true", help="Export using CPU instead of GPU")
    args = parser.parse_args()

    if args.verify_only:
        if args.onnx is None or args.yml is None:
            parser.error("--verify-only requires both --onnx and --yml")
        verify_bettergi_contract(args.onnx, args.yml)
        return 0

    slim_onnx, yml_out = export_model(
        config_path=args.config,
        checkpoint=args.checkpoint,
        infer_dir=args.infer_dir,
        out_dir=args.out_dir,
        opset=args.opset,
        paddleocr_dir=args.paddleocr_dir,
        use_gpu=not args.cpu,
    )
    verify_bettergi_contract(slim_onnx, yml_out)
    print(f"\n[done] BetterGI package ready in {args.out_dir} ({slim_onnx.name}, {yml_out.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
