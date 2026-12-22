#!/usr/bin/env python3
"""Render synthetic Yap pickup text crops with normal, fade-in and glow styles."""
from __future__ import annotations

import argparse
import json
import random
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from fontTools.ttLib import TTFont

STABLE_GROUPS = ("normal", "weak", "extreme", "blank")
STYLES = ("pickup_normal", "pickup_fade", "pickup_glow") + STABLE_GROUPS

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


def render_stable(text, group, font_path, font_index, rng, np_rng):
    """Render a 285 x 32 pickup crop, then apply BetterGI input geometry."""
    w, h = 285, 32
    scene = sample_background(w, h, rng, np_rng)
    bg = np.asarray(scene.convert("L"), dtype=np.float32)
    bg = (bg - bg.mean()) * rng.uniform(0.65, 1.5) + rng.uniform(57, 116)
    bg += np.linspace(rng.uniform(-12, 6), rng.uniform(-4, 22), w)[None, :]
    pixels = np.clip(bg, 12, 190)
    if group != "blank":
        font = ImageFont.truetype(font_path, 3 * rng.randint(25, 31), index=font_index)
        mask = Image.new("L", (w * 3, h * 3), 0)
        draw = ImageDraw.Draw(mask)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        x = 3 * rng.randint(2, 10) - left
        y = (h * 3 - (bottom - top)) // 2 - top + 3 * rng.randint(-2, 2)
        draw.text((x, y), text, font=font, fill=255)
        alpha = np.asarray(mask.resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255
        ranges = {"normal": (0.84, 1.0), "weak": (0.12, 0.24), "extreme": (0.065, 0.12)}
        opacity = rng.uniform(*ranges[group])
        gradient = np.linspace(rng.uniform(0.75, 1.05), rng.uniform(0.72, 1.05), w)
        pixels += (rng.uniform(200, 248) - pixels) * alpha * opacity * gradient
    pixels += np_rng.normal(0, rng.uniform(0.25, 1.5), pixels.shape)
    pixels = np.uint8(np.clip(pixels, 0, 255))
    if rng.random() < 0.25:
        pixels = cv2.GaussianBlur(pixels, (3, 3), rng.uniform(0.25, 0.6))
    crop = cv2.resize(pixels, (221, 32), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(np.pad(crop, ((0, 0), (0, 163))))


def render_sample(
    text: str,
    style: str,
    font_path: str,
    font_index: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    pill_overlay_path: str | None = None,
) -> Image.Image:
    if style in STABLE_GROUPS:
        return render_stable(text, style, font_path, font_index, rng, np_rng)
    if style not in STYLES:
        raise ValueError(f"Unknown pickup style: {style}")

    # Yap's upstream generator renders 85–103 px glyphs on a roughly
    # 2000x120 surface, then resizes to its fixed 384x32 input. Keep the
    # character width and left alignment independent of the label length.
    width, height = 384, 32
    source_width = rng.randint(1920, 2080)
    font = ImageFont.truetype(font_path, rng.randint(85, 103), index=font_index)
    mask = Image.new("L", (source_width, 120), 0)
    draw = ImageDraw.Draw(mask)
    bbox = draw.textbbox((0, 0), text, font=font)
    x = rng.randint(10, 90) - bbox[0]
    y = (120 - (bbox[3] - bbox[1])) // 2 - bbox[1] + rng.randint(-8, 8)
    draw.text((x, y), text, font=font, fill=255, stroke_width=rng.randint(0, 1))
    mask = mask.resize((width, height), Image.Resampling.BILINEAR)
    alpha = np.asarray(mask, dtype=np.float32) / 255

    # Simulate the horizontal pickup background gradient, with optional real
    # background images and an optional user-provided translucent overlay.
    scene = sample_background(width, height, rng, np_rng, force_bright=style != "pickup_normal").convert("RGBA")
    if pill_overlay_path:
        overlay = build_genshin_pill_overlay(width, height, rng, style != "pickup_normal", pill_overlay_path)
        scene = Image.alpha_composite(scene, overlay)
    bg = np.asarray(scene.convert("L"), dtype=np.float32)
    ramp = np.linspace(8, rng.uniform(75, 160), width, dtype=np.float32)[None, :]
    bg = bg * rng.uniform(0.16, 0.35) + ramp * 0.48
    if style == "pickup_normal" and rng.random() < 0.35:
        bg *= rng.uniform(0.05, 0.25)
    text_intensity = rng.uniform(205, 255)
    opacity = rng.uniform(0.35, 0.83) if style == "pickup_fade" else rng.uniform(0.84, 1.0)
    if style == "pickup_glow":
        halo = np.asarray(mask.filter(ImageFilter.GaussianBlur(rng.uniform(0.7, 1.5))), dtype=np.float32) / 255
        bg = bg + (255 - bg) * halo * rng.uniform(0.25, 0.6)
    pixels = bg + (text_intensity - bg) * alpha * opacity
    if rng.random() < 0.35:
        # Standalone Yap may pad the 199/221 px crop with black. Preserve
        # every glyph and vary only the background after the text.
        occupied = np.flatnonzero(np.max(alpha, axis=0) > 0.01)
        right = int(occupied[-1]) + 2 if len(occupied) else 0
        pixels[:, max(rng.choice([199, 221]), right):] = 0
    if rng.random() < 0.35:
        pixels += np_rng.normal(0, rng.uniform(0.7, 2.5), pixels.shape)
    image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="L")
    if rng.random() < 0.28:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.55)))
    if rng.random() < 0.15:
        image = Image.fromarray(255 - np.asarray(image), mode="L")
    return image


def _init_worker(font_path: str, font_index: int, bg_files: list[str], pill_overlay_path: str | None) -> None:
    global _WORKER_FONT_PATH, _WORKER_FONT_INDEX, _WORKER_BG_FILES, _WORKER_PILL_OVERLAY
    _WORKER_FONT_PATH = font_path
    _WORKER_FONT_INDEX = font_index
    _WORKER_BG_FILES = bg_files
    _WORKER_PILL_OVERLAY = pill_overlay_path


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
    style_order = list(STYLES)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--font", type=str)
    parser.add_argument("--bg-dir", type=Path)
    parser.add_argument("--pill-overlay", type=str)
    parser.add_argument("--train-variants", type=int, default=2)
    parser.add_argument("--eval-variants", type=int, default=2)
    parser.add_argument("--rare-threshold", type=int, default=5)
    parser.add_argument("--rare-extra-variants", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stable", action="store_true",
                        help="Render normal, weak, extreme and background samples for stable.py")
    args = parser.parse_args()
    if min(args.train_variants, args.eval_variants, args.workers) < 1:
        parser.error("Variants and workers must be positive")
    if min(args.rare_threshold, args.rare_extra_variants) < 0:
        parser.error("Rare-character settings must be nonnegative")

    font, index, name = detect_font_and_index(args.font)
    with TTFont(font, fontNumber=index) as tt:
        glyphs = set(tt.getBestCmap())
    print(f"[font] {name} ({font})")
    backgrounds = []
    if args.bg_dir:
        backgrounds = sorted(str(p) for p in args.bg_dir.rglob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})
    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        rows = load_corpus_tsv(args.corpus_dir / f"{split}_texts.tsv")
        texts = list(dict.fromkeys(t for _, t in rows))
        eligible = [t for t in texts if all(ord(c) in glyphs for c in t)]
        if not eligible:
            raise ValueError(f"No glyph-supported strings in {split}")
        folder = args.out_dir / split
        folder.mkdir(exist_ok=True)
        variants = args.train_variants if split == "train" else args.eval_variants
        frequencies = Counter(c for text in eligible for c in set(text)
                              if "CJK UNIFIED IDEOGRAPH" in unicodedata.name(c, ""))
        jobs = []
        boosted = 0
        for index_text, text in enumerate(eligible):
            rare = split == "train" and any(0 < frequencies[c] <= args.rare_threshold for c in text)
            extra = args.rare_extra_variants if rare else 0
            boosted += extra
            if args.stable:
                # Keep the three renditions together in the same text split.
                styles = ["normal", "weak", "extreme"] * (1 + extra)
                if index_text % 5 == 0:
                    styles.append("blank")
                for style in styles:
                    relative = f"{split}/{len(jobs):07d}.png"
                    jobs.append((str(args.out_dir / relative), relative, split, text, style, rng.randrange(2**31)))
                continue
            for variant in range(variants + extra):
                # Always include a gradual fade; cycle other appearances by text.
                style = "pickup_fade" if variant % 2 else STYLES[2 if index_text % 3 == 0 else 0]
                relative = f"{split}/{len(jobs):07d}.png"
                jobs.append((str(args.out_dir / relative), relative, split, text, style, rng.randrange(2**31)))
        meta = []
        if args.workers == 1:
            _init_worker(font, index, backgrounds, args.pill_overlay)
            iterator = map(_render_job_fixed_style, jobs)
            meta.extend(iterator)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                    initargs=(font, index, backgrounds, args.pill_overlay)) as executor:
                for i, row in enumerate(executor.map(_render_job_fixed_style, jobs, chunksize=32), 1):
                    meta.append(row)
                    if i % 5000 == 0:
                        print(f"[{split}] {i}/{len(jobs)}", flush=True)
        good = []
        for row in meta:
            with Image.open(args.out_dir / row["path"]) as im:
                if round(im.width * 32 / im.height) <= 384:
                    good.append(row)
        if args.stable:
            for row in good:
                if row["style"] == "blank":
                    row["text"] = ""
            (args.out_dir / f"{split}.tsv").write_text(
                "".join(f"{r['path']}\t{r['text']}\t{r['style']}\n" for r in good), encoding="utf-8")
        (args.out_dir / f"{split}_list.txt").write_text(
            "".join(f"{r['path']}\t{r['text']}\n" for r in good), encoding="utf-8")
        (args.out_dir / f"{split}_meta.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in good), encoding="utf-8")
        print(f"[{split}] {len(good)} images, {len(texts)-len(eligible)} texts without glyph coverage, "
              f"{len(meta)-len(good)} over-width images, {boosted} extra low-frequency samples", flush=True)
        if split == "val":
            save_preview_grid(args.out_dir, good, font, index, cols=3, rows=6)

if __name__ == "__main__":
    main()
