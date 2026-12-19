#!/usr/bin/env python3
"""Generate realistic single-line Genshin Impact UI OCR datasets for PP-OCRv6_small_rec.

Simulates BetterGI's actual input crop distributions:
  - pickup_normal (35%): translucent dark pickup strip over varied scene bg, white text + shadow, loose crop
  - pickup_stress (25%): fade-in translucency or press-glow halo (Issue #2664), bright bg bleed-through
  - light_ui      (20%): warm parchment/cream artifact/menu background, dark brown/charcoal text, tight crop
  - dark_ui       (20%): dark translucent HUD/dialog background, white/gold/orange highlight text, tight crop
"""

from __future__ import annotations

import argparse
import io
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

STYLE_WEIGHTS: list[tuple[str, float]] = [
    ("pickup_normal", 0.35),
    ("pickup_stress", 0.25),
    ("light_ui", 0.20),
    ("dark_ui", 0.20),
]

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_FONT_CANDIDATES = [
    str(REPO_ROOT / "assets" / "fonts" / "zh-cn.ttf"),
    "assets/fonts/zh-cn.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]

# Scene palettes simulating Genshin biomes/lighting for procedural backgrounds
SCENE_PALETTES = [
    # Grass / Mondstadt meadow
    ((72, 118, 56), (112, 152, 74)),
    # Sky / gliding
    ((118, 174, 232), (176, 214, 248)),
    # Snow / Dragonspine glare (hard case for fixed threshold 160!)
    ((205, 218, 235), (242, 247, 252)),
    # Desert sand glare
    ((212, 186, 138), (240, 224, 186)),
    # Night / ruins
    ((24, 34, 54), (52, 66, 92)),
    # Sunset / Liyue
    ((192, 116, 76), (242, 178, 112)),
    # Water / Fontaine
    ((48, 128, 168), (118, 198, 222)),
]

# Worker-local globals (populated by initializer)
_WORKER_FONT_PATH: str = ""
_WORKER_FONT_INDEX: int = 0
_WORKER_BG_FILES: list[str] = []
_WORKER_PILL_OVERLAY: str | None = None


def detect_font_and_index(font_path: str | None) -> tuple[str, int, str]:
    """Select a CJK font and pick the Simplified Chinese (SC) face index for .ttc collections."""
    candidates = [font_path] if font_path else DEFAULT_FONT_CANDIDATES
    chosen = None
    for cand in candidates:
        if cand and Path(cand).exists():
            chosen = cand
            break
    if chosen is None:
        raise FileNotFoundError(
            "No CJK font found. Please pass --font /path/to/zh-cn.ttf (e.g. Genshin's HYWenHei font)."
        )

    best_idx = 0
    best_name = ""
    if chosen.lower().endswith(".ttc"):
        # Inspect faces in the TTC collection so we pick SC instead of JP/KR/TC
        names = []
        for idx in range(16):
            try:
                f = ImageFont.truetype(chosen, 24, index=idx)
                name = " ".join(x for x in f.getname() if x)
                names.append((idx, name))
            except OSError:
                break
        for idx, name in names:
            if "SC" in name.upper() or "CHS" in name.upper() or "SIMPLIFIED" in name.upper():
                best_idx, best_name = idx, name
                break
        if not best_name and names:
            best_idx, best_name = names[0]
    else:
        f = ImageFont.truetype(chosen, 24)
        best_name = " ".join(x for x in f.getname() if x)

    return chosen, best_idx, best_name


def load_corpus_tsv(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) == 2 and parts[1]:
                rows.append((parts[0], parts[1]))
    return rows


def make_procedural_bg(w: int, h: int, rng: random.Random, np_rng: np.random.Generator, force_bright: bool = False) -> Image.Image:
    if force_bright:
        c1, c2 = rng.choice([SCENE_PALETTES[1], SCENE_PALETTES[2], SCENE_PALETTES[3]])
    else:
        c1, c2 = rng.choice(SCENE_PALETTES)

    # Smooth horizontal/vertical gradient
    xs = np.linspace(0.0, 1.0, max(w, 1), dtype=np.float32)[None, :, None]
    ys = np.linspace(0.0, 1.0, max(h, 1), dtype=np.float32)[:, None, None]
    mix = xs * rng.uniform(0.3, 0.8) + ys * rng.uniform(0.2, 0.7)
    mix = np.clip(mix, 0.0, 1.0)
    col1 = np.array(c1, dtype=np.float32)[None, None, :]
    col2 = np.array(c2, dtype=np.float32)[None, None, :]
    arr = col1 * (1.0 - mix) + col2 * mix

    # Subtle low-frequency bokeh/texture blobs
    small_w, small_h = max(4, w // 12), max(4, h // 12)
    blob = np_rng.normal(0.0, rng.uniform(6.0, 22.0), (small_h, small_w, 3)).astype(np.float32)
    blob = cv2.resize(blob, (w, h), interpolation=cv2.INTER_CUBIC)
    arr = np.clip(arr + blob, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def sample_background(w: int, h: int, rng: random.Random, np_rng: np.random.Generator, force_bright: bool = False) -> Image.Image:
    if _WORKER_BG_FILES:
        bg_file = rng.choice(_WORKER_BG_FILES)
        try:
            with Image.open(bg_file) as im:
                im = im.convert("RGB")
                if im.width >= w and im.height >= h:
                    x0 = rng.randint(0, im.width - w)
                    y0 = rng.randint(0, im.height - h)
                    return im.crop((x0, y0, x0 + w, y0 + h))
                return im.resize((w, h), Image.Resampling.BILINEAR)
        except Exception:
            pass
    return make_procedural_bg(w, h, rng, np_rng, force_bright=force_bright)


def apply_degradations(img: Image.Image, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    # Mild aspect jitter & game resolution resampling simulation
    if rng.random() < 0.7:
        scale = rng.uniform(0.72, 1.25)
        ax = rng.uniform(0.94, 1.06)
        nw = max(12, int(round(img.width * scale * ax)))
        nh = max(16, int(round(img.height * scale)))
        interp = rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC])
        img = img.resize((nw, nh), interp)

    # Slight Gaussian blur (anti-aliasing / motion / scaling blur)
    if rng.random() < 0.45:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.85)))

    # Subtle sensor/quantization noise
    if rng.random() < 0.55:
        arr = np.asarray(img, dtype=np.float32)
        sigma = rng.uniform(1.0, 5.0)
        arr = arr + np_rng.normal(0.0, sigma, arr.shape).astype(np.float32)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    # Occasional JPEG compression artifacts
    if rng.random() < 0.35:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(75, 98))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    return img


def build_genshin_pill_overlay(
    cw: int,
    pill_h: int,
    rng: random.Random,
    stress: bool = False,
    pill_overlay_path: str | None = None,
) -> Image.Image:
    """Build a pixel-matched RGBA Genshin interaction/dialog pill overlay.

    Calibrated from a real 299x71 in-game screenshot (text height ~25px centered at y=24..48):
      - Core fill: semi-transparent dark slate-blue RGB ≈ (41, 52, 65)
      - Inner top/bottom soft bevel glow: cool-gray RGB ≈ (95..135, 105..142, 115..152) over ~8-14px
      - Border: thin cream-gold line RGB ≈ (216, 210, 189) / #D8D2BD with thin dark outer rim (90, 100, 112)
      - Smooth horizontal fade-out toward the right edge
    """
    if pill_overlay_path:
        try:
            with Image.open(pill_overlay_path) as raw:
                sprite = raw.convert("RGBA")
                # Simple 3-slice horizontal stretch to preserve rounded/vertical borders
                sw, sh = sprite.size
                if sw >= 16 and cw >= 16:
                    cap = min(sw // 4, 24)
                    left = sprite.crop((0, 0, cap, sh)).resize((cap, pill_h), Image.Resampling.BILINEAR)
                    right = sprite.crop((sw - cap, 0, sw, sh)).resize((cap, pill_h), Image.Resampling.BILINEAR)
                    mid_w = max(1, cw - 2 * cap)
                    mid = sprite.crop((cap, 0, sw - cap, sh)).resize((mid_w, pill_h), Image.Resampling.BILINEAR)
                    out = Image.new("RGBA", (cw, pill_h), (0, 0, 0, 0))
                    out.paste(left, (0, 0))
                    out.paste(mid, (cap, 0))
                    out.paste(right, (cap + mid_w, 0))
                    return out
                return sprite.resize((cw, pill_h), Image.Resampling.BILINEAR)
        except Exception:
            pass

    arr = np.zeros((pill_h, cw, 4), dtype=np.float32)

    # Vertical coordinate relative to outer top/bottom edges
    ys = np.arange(pill_h, dtype=np.float32)
    dist_edge = np.minimum(ys, (pill_h - 1) - ys)

    # Core fill RGB ≈ (41, 52, 65)
    core_rgb = np.array(
        [
            41 + rng.randint(-6, 7),
            52 + rng.randint(-6, 7),
            65 + rng.randint(-7, 8),
        ],
        dtype=np.float32,
    )
    # Bevel cool-gray glow RGB ≈ (95..135, 105..142, 115..152)
    bevel_rgb = np.array(
        [
            rng.uniform(95, 135),
            rng.uniform(105, 142),
            rng.uniform(115, 152),
        ],
        dtype=np.float32,
    )
    # Cream-gold inner border (#D8D2BD ≈ 216, 210, 189)
    gold_rgb = np.array(
        [
            216 + rng.randint(-8, 10),
            210 + rng.randint(-8, 8),
            189 + rng.randint(-10, 8),
        ],
        dtype=np.float32,
    )
    # Thin outer dark rim RGB ≈ (90, 100, 112)
    rim_rgb = np.array(
        [
            90 + rng.randint(-8, 10),
            100 + rng.randint(-8, 10),
            112 + rng.randint(-8, 10),
        ],
        dtype=np.float32,
    )

    bevel_span = max(6.0, pill_h * rng.uniform(0.14, 0.22))  # ~8-14px at pill_h=60
    rim_end = max(1.0, pill_h * 0.032)     # ~1.5-2px outer rim
    gold_end = rim_end + max(1.5, pill_h * 0.038)  # ~1.5-2.5px cream-gold border

    # Start with core color across entire interior
    base_rgb = np.broadcast_to(core_rgb[None, :], (pill_h, cw, 3)).copy()
    left_alpha = rng.uniform(115, 175) if stress else rng.uniform(160, 225)
    base_alpha = np.full((pill_h, cw), left_alpha, dtype=np.float32)

    # Soft bevel gradient fading inward from border toward core
    bevel_t = np.clip(1.0 - (dist_edge - gold_end) / bevel_span, 0.0, 1.0) ** 1.65
    inside_mask = dist_edge >= gold_end
    for c in range(3):
        base_rgb[inside_mask, :, c] = (
            core_rgb[c] * (1.0 - bevel_t[inside_mask, None])
            + bevel_rgb[c] * bevel_t[inside_mask, None]
        )

    # Cream-gold inner line (anti-aliased blend)
    gold_center = (rim_end + gold_end) * 0.5
    gold_half = max(0.9, (gold_end - rim_end) * 0.65)
    gold_w = np.clip(1.0 - np.abs(dist_edge - gold_center) / gold_half, 0.0, 1.0) ** 0.85
    gold_w_2d = gold_w[:, None]
    for c in range(3):
        base_rgb[:, :, c] = base_rgb[:, :, c] * (1.0 - gold_w_2d) + gold_rgb[c] * gold_w_2d
    gold_alpha = rng.uniform(180, 235) if not stress else rng.uniform(135, 200)
    base_alpha = np.maximum(base_alpha, gold_w_2d * gold_alpha)

    # Thin outer dark rim
    rim_mask = dist_edge < rim_end
    if np.any(rim_mask):
        rim_t = np.clip(1.0 - dist_edge[rim_mask] / rim_end, 0.0, 1.0)
        for c in range(3):
            base_rgb[rim_mask, :, c] = (
                base_rgb[rim_mask, :, c] * (1.0 - rim_t[:, None] * 0.75)
                + rim_rgb[c] * (rim_t[:, None] * 0.75)
            )
        base_alpha[rim_mask, :] = base_alpha[rim_mask, :] * rng.uniform(0.65, 0.9)

    # Horizontal fade-out smoothly toward right edge (alpha 160..225 -> 15..55)
    xs = np.linspace(0.0, 1.0, max(cw, 1), dtype=np.float32)
    fade_start = rng.uniform(0.42, 0.72)
    right_alpha = rng.uniform(15.0, 55.0)
    end_ratio = min(0.9, right_alpha / max(left_alpha, 1.0))
    t = np.clip((xs - fade_start) / max(1.0 - fade_start, 1e-3), 0.0, 1.0)
    # Smoothstep fade
    smooth_t = t * t * (3.0 - 2.0 * t)
    h_fade = 1.0 - smooth_t * (1.0 - end_ratio)
    base_alpha *= h_fade[None, :]

    arr[:, :, :3] = np.clip(base_rgb, 0, 255)
    arr[:, :, 3] = np.clip(base_alpha, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def render_sample(
    text: str,
    style: str,
    font_path: str,
    font_index: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    pill_overlay_path: str | None = None,
) -> Image.Image:
    font_size = rng.randint(20, 32) if style.startswith("pickup") else rng.randint(18, 34)
    font = ImageFont.truetype(font_path, font_size, index=font_index)

    # Measure text bounding box accurately
    dummy = Image.new("RGB", (8, 8))
    d0 = ImageDraw.Draw(dummy)
    bbox = d0.textbbox((0, 0), text, font=font)
    tw = max(4, bbox[2] - bbox[0])
    th = max(8, bbox[3] - bbox[1])

    if style in ("pickup_normal", "pickup_stress"):
        is_stress = style == "pickup_stress"
        # Full pill geometry matching real 299x71 screenshot (text height ~25px, pill ~56-62px + thin outer bg)
        outer_pad_y = rng.randint(3, 8)
        pill_h = max(th + 22, int(round(th * rng.uniform(2.25, 2.65))))
        full_h = pill_h + outer_pad_y * 2

        pad_left = rng.randint(2, 10)
        # Simulate TextRectExtractor.cs loose right margin & pill fade tail
        pad_right = rng.randint(10, 52) if is_stress else rng.randint(8, 46)
        cw = tw + pad_left + pad_right

        force_bright = rng.random() < (0.65 if is_stress else 0.28)
        bg = sample_background(cw, full_h, rng, np_rng, force_bright=force_bright).convert("RGBA")

        pill = build_genshin_pill_overlay(
            cw,
            pill_h,
            rng,
            stress=is_stress,
            pill_overlay_path=pill_overlay_path,
        )
        pill_layer = Image.new("RGBA", (cw, full_h), (0, 0, 0, 0))
        pill_layer.paste(pill, (0, outer_pad_y))
        canvas = Image.alpha_composite(bg, pill_layer)

        # Center text vertically inside the pill
        tx = pad_left - bbox[0]
        ty = outer_pad_y + (pill_h - th) // 2 - bbox[1]

        # Subtle dark drop shadow
        shadow_layer = Image.new("RGBA", (cw, full_h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow_layer)
        sd.text((tx + 1, ty + 1), text, font=font, fill=(0, 0, 0, rng.randint(110, 180)))
        canvas = Image.alpha_composite(canvas, shadow_layer)

        if is_stress:
            mode = rng.choice(["fade_in", "press_glow", "both"])
            if mode in ("press_glow", "both"):
                glow = Image.new("RGBA", (cw, full_h), (0, 0, 0, 0))
                gd = ImageDraw.Draw(glow)
                glow_color = rng.choice([(255, 255, 255), (255, 245, 210), (235, 245, 255)])
                glow_alpha = rng.randint(145, 240)
                gd.text(
                    (tx, ty),
                    text,
                    font=font,
                    fill=(*glow_color, glow_alpha),
                    stroke_width=rng.randint(1, 2),
                    stroke_fill=(*glow_color, glow_alpha),
                )
                glow = glow.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.2, 2.6)))
                canvas = Image.alpha_composite(canvas, glow)
            text_alpha = rng.randint(115, 217) if mode in ("fade_in", "both") else rng.randint(230, 255)
        else:
            text_alpha = 255

        text_layer = Image.new("RGBA", (cw, full_h), (0, 0, 0, 0))
        td = ImageDraw.Draw(text_layer)
        w_val = rng.randint(242, 255)
        td.text((tx, ty), text, font=font, fill=(w_val, w_val, rng.randint(238, 255), text_alpha))
        canvas = Image.alpha_composite(canvas, text_layer).convert("RGB")

        # 50/50 crop tightness variation:
        #   - inner crop: matches AutoPickTrigger foundRectArea height (inside pill, slight bevel edge)
        #   - full pill-height crop: includes cream-gold border lines & soft bevel (dialog/Det crops)
        if rng.random() < 0.50:
            top_margin = rng.randint(4, 12)
            bot_margin = rng.randint(4, 12)
            y0 = max(0, outer_pad_y + (pill_h - th) // 2 - top_margin)
            y1 = min(full_h, outer_pad_y + (pill_h + th) // 2 + bot_margin)
            canvas = canvas.crop((0, y0, canvas.width, y1))

        # Occasional mild edge clipping on stress mode (Issue #2664 missing edge pixels)
        if is_stress and rng.random() < 0.18 and canvas.width > 24:
            clip_left = rng.randint(0, 2)
            clip_right = rng.randint(0, 2)
            canvas = canvas.crop((clip_left, 0, canvas.width - clip_right, canvas.height))

    elif style == "light_ui":
        pad_x = rng.randint(3, 8)
        pad_y = rng.randint(2, 6)
        cw = tw + pad_x * 2
        ch = th + pad_y * 2
        br = rng.randint(225, 245)
        bg_g = rng.randint(215, min(238, br))
        bg_b = rng.randint(195, min(220, bg_g))
        arr = np.full((ch, cw, 3), (br, bg_g, bg_b), dtype=np.float32)
        arr += np_rng.normal(0.0, 2.5, arr.shape).astype(np.float32)
        # Gentle vertical gradient like parchment menu rows
        g_line = np.linspace(rng.uniform(-4, 4), rng.uniform(-6, 4), ch, dtype=np.float32)[:, None, None]
        canvas = Image.fromarray(np.clip(arr + g_line, 0, 255).astype(np.uint8), mode="RGB")

        td = ImageDraw.Draw(canvas)
        tone = rng.randint(55, 95)
        text_color = (tone + rng.randint(0, 12), tone, max(35, tone - rng.randint(4, 14)))
        td.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font, fill=text_color)

    else:  # dark_ui
        pad_x = rng.randint(3, 8)
        pad_y = rng.randint(2, 6)
        cw = tw + pad_x * 2
        ch = th + pad_y * 2
        base_v = rng.randint(20, 55)
        arr = np.full((ch, cw, 3), (base_v, base_v + rng.randint(0, 6), base_v + rng.randint(2, 12)), dtype=np.float32)
        arr += np_rng.normal(0.0, 3.0, arr.shape).astype(np.float32)
        canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

        td = ImageDraw.Draw(canvas)
        fg_kind = rng.choice(["white", "gold", "orange"])
        if fg_kind == "white":
            text_color = (rng.randint(232, 255), rng.randint(232, 255), rng.randint(232, 255))
        elif fg_kind == "gold":
            text_color = (rng.randint(240, 255), rng.randint(200, 225), rng.randint(110, 150))
        else:  # Katheryne orange option
            text_color = (rng.randint(245, 255), rng.randint(165, 195), rng.randint(70, 100))
        td.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font, fill=text_color)

    return apply_degradations(canvas, rng, np_rng)


def _init_worker(font_path: str, font_index: int, bg_files: list[str], pill_overlay_path: str | None) -> None:
    global _WORKER_FONT_PATH, _WORKER_FONT_INDEX, _WORKER_BG_FILES, _WORKER_PILL_OVERLAY
    _WORKER_FONT_PATH = font_path
    _WORKER_FONT_INDEX = font_index
    _WORKER_BG_FILES = bg_files
    _WORKER_PILL_OVERLAY = pill_overlay_path


def _render_job(args: tuple[str, str, str, str, int]) -> dict[str, str]:
    out_path_str, rel_path, bucket, text, seed = args
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    style = rng.choices([s for s, _ in STYLE_WEIGHTS], weights=[w for _, w in STYLE_WEIGHTS], k=1)[0]
    img = render_sample(
        text,
        style,
        _WORKER_FONT_PATH,
        _WORKER_FONT_INDEX,
        rng,
        np_rng,
        pill_overlay_path=_WORKER_PILL_OVERLAY,
    )
    img.save(out_path_str, format="PNG")
    return {"path": rel_path, "text": text, "bucket": bucket, "style": style}


def _render_job_fixed_style(args: tuple[str, str, str, str, str, int]) -> dict[str, str]:
    out_path_str, rel_path, bucket, text, style, seed = args
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    img = render_sample(
        text,
        style,
        _WORKER_FONT_PATH,
        _WORKER_FONT_INDEX,
        rng,
        np_rng,
        pill_overlay_path=_WORKER_PILL_OVERLAY,
    )
    img.save(out_path_str, format="PNG")
    return {"path": rel_path, "text": text, "bucket": bucket, "style": style}


def build_split_jobs(
    rows: list[tuple[str, str]],
    split_name: str,
    target_num: int,
    out_dir: Path,
    rng: random.Random,
    balanced_styles: bool = False,
) -> list[tuple]:
    split_dir = out_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale PNGs if re-running with a smaller count
    for old in split_dir.glob("*.png"):
        old.unlink()

    if not rows:
        raise ValueError(f"Empty corpus rows for split {split_name}")

    # Weight sampling slightly toward items & entities for better Genshin pickup/UI coverage
    bucket_weights = {"items": 2.4, "entities": 1.6, "ui_short": 1.2, "general_mix": 1.0, "hard_curated": 2.0}
    weights = [bucket_weights.get(b, 1.0) for b, _ in rows]

    selected: list[tuple[str, str]] = []
    if balanced_styles:
        # Ensure all curated hard cases appear first, then fill deterministically
        curated = [r for r in rows if r[0] == "hard_curated"]
        others = [r for r in rows if r[0] != "hard_curated"]
        selected.extend(curated[:target_num])
        rng.shuffle(others)
        while len(selected) < target_num:
            batch = curated + others if others else curated
            need = target_num - len(selected)
            selected.extend(batch[:need])
    else:
        selected = rng.choices(rows, weights=weights, k=target_num)

    styles = [s for s, _ in STYLE_WEIGHTS]
    jobs = []
    for i, (bucket, text) in enumerate(selected):
        rel_path = f"{split_name}/{i:06d}.png"
        out_path_str = str(out_dir / rel_path)
        job_seed = rng.randint(0, 2**31 - 1)
        if balanced_styles:
            style = styles[i % len(styles)]
            jobs.append((out_path_str, rel_path, bucket, text, style, job_seed))
        else:
            jobs.append((out_path_str, rel_path, bucket, text, job_seed))
    return jobs


def save_preview_grid(
    out_dir: Path,
    meta: list[dict[str, str]],
    font_path: str,
    font_index: int,
    cols: int = 4,
    rows: int = 8,
) -> Path:
    cell_w, cell_h = 340, 84
    grid = Image.new("RGB", (cols * cell_w, rows * cell_h), (28, 30, 34))
    draw = ImageDraw.Draw(grid)
    label_font = ImageFont.truetype(font_path, 13, index=font_index)

    # Pick balanced mix across styles so visual check shows every rendering mode
    by_style: dict[str, list[dict[str, str]]] = {}
    for m in meta:
        by_style.setdefault(m["style"], []).append(m)
    picks: list[dict[str, str]] = []
    style_order = ["pickup_normal", "pickup_stress", "light_ui", "dark_ui"]
    idx = 0
    while len(picks) < cols * rows and any(by_style.values()):
        st = style_order[idx % len(style_order)]
        idx += 1
        if by_style.get(st):
            picks.append(by_style[st].pop(0))

    for i, item in enumerate(picks):
        r, c = divmod(i, cols)
        x0, y0 = c * cell_w, r * cell_h
        im = Image.open(out_dir / item["path"]).convert("RGB")
        # Fit into upper part of cell preserving aspect ratio
        max_w, max_h = cell_w - 16, 48
        scale = min(max_w / im.width, max_h / im.height, 1.35)
        nw = max(1, int(round(im.width * scale)))
        nh = max(1, int(round(im.height * scale)))
        im_resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
        grid.paste(im_resized, (x0 + 8, y0 + 8))
        tag = f"[{item['style']}] {item['text']}"
        draw.text((x0 + 8, y0 + 60), tag[:28], font=label_font, fill=(210, 220, 232))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=(58, 62, 70))

    grid_path = out_dir / "preview_grid.png"
    grid.save(grid_path, format="PNG")
    return grid_path


def run_split(
    split_name: str,
    rows: list[tuple[str, str]],
    target_num: int,
    out_dir: Path,
    font_path: str,
    font_index: int,
    bg_files: list[str],
    pill_overlay_path: str | None,
    workers: int,
    seed: int,
    balanced_styles: bool = False,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    jobs = build_split_jobs(rows, split_name, target_num, out_dir, rng, balanced_styles=balanced_styles)
    worker_fn = _render_job_fixed_style if balanced_styles else _render_job
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(font_path, font_index, bg_files, pill_overlay_path),
        ) as ex:
            meta = list(ex.map(worker_fn, jobs, chunksize=32))
    else:
        _init_worker(font_path, font_index, bg_files, pill_overlay_path)
        meta = [worker_fn(j) for j in jobs]

    label_path = out_dir / f"{split_name}_list.txt"
    with label_path.open("w", encoding="utf-8", newline="\n") as f:
        for item in meta:
            f.write(f"{item['path']}\t{item['text']}\n")

    if split_name in ("val", "hard_eval"):
        meta_path = out_dir / f"{split_name}_meta.jsonl"
        with meta_path.open("w", encoding="utf-8", newline="\n") as f:
            for item in meta:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    style_counts = Counter(m["style"] for m in meta)
    bucket_counts = Counter(m["bucket"] for m in meta)
    print(f"[{split_name}] {len(meta):,} images -> {label_path} | styles={dict(style_counts)} | buckets={dict(bucket_counts)}")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--font", type=str, default=None, help="Path to TTF/OTF/TTC font (recommend Genshin zh-cn.ttf / HYWenHei)")
    parser.add_argument("--bg-dir", type=Path, default=None, help="Optional directory of real Genshin screenshots for backgrounds")
    parser.add_argument("--pill-overlay", type=str, default=None, help="Optional extracted RGBA Genshin pill sprite PNG for compositing")
    parser.add_argument("--train-num", type=int, default=8000)
    parser.add_argument("--val-num", type=int, default=800)
    parser.add_argument("--hard-num", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    font_path, font_index, font_name = detect_font_and_index(args.font)
    print(f"[font] Using {font_path} (index={font_index}, name='{font_name}')")
    if args.font is None and Path(font_path).name.lower() != "zh-cn.ttf":
        print(
            "[tip] System CJK fallback font selected. In Colab/production training, pass "
            "--font /path/to/zh-cn.ttf (Genshin HYWenHei UI font) for maximum accuracy gain!"
        )

    bg_files: list[str] = []
    if args.bg_dir is not None and args.bg_dir.exists():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"):
            bg_files.extend(str(p) for p in args.bg_dir.rglob(ext))
        print(f"[bg] Loaded {len(bg_files):,} background screenshots from {args.bg_dir}")
    else:
        print("[bg] Using procedural Genshin biome/glare backgrounds (pass --bg-dir for real screenshots).")

    pill_overlay_path: str | None = None
    if args.pill_overlay:
        p = Path(args.pill_overlay)
        if p.exists():
            pill_overlay_path = str(p)
            print(f"[pill] Using custom RGBA pill sprite overlay: {pill_overlay_path}")
        else:
            print(f"[warn] --pill-overlay not found: {p}, falling back to pixel-matched parametric pill.")
    else:
        print("[pill] Using pixel-matched parametric Genshin pill renderer (pass --pill-overlay to use extracted sprite).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = load_corpus_tsv(args.corpus_dir / "train_texts.tsv")
    val_rows = load_corpus_tsv(args.corpus_dir / "val_texts.tsv")
    hard_rows = load_corpus_tsv(args.corpus_dir / "hard_eval_texts.tsv")

    run_split("train", train_rows, args.train_num, args.out_dir, font_path, font_index, bg_files, pill_overlay_path, args.workers, args.seed)
    run_split("val", val_rows, args.val_num, args.out_dir, font_path, font_index, bg_files, pill_overlay_path, args.workers, args.seed + 1)
    hard_meta = run_split(
        "hard_eval",
        hard_rows,
        args.hard_num,
        args.out_dir,
        font_path,
        font_index,
        bg_files,
        pill_overlay_path,
        args.workers,
        args.seed + 2,
        balanced_styles=True,
    )

    grid_path = save_preview_grid(args.out_dir, hard_meta, font_path, font_index)
    print(f"[preview] Saved visual check grid -> {grid_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
