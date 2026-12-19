#!/usr/bin/env python3
"""Fetch unpacked Genshin Impact Chinese text data and build leak-free OCR corpora.

Default source: Dimbreath/AnimeGameData on GitLab (TextMapCHS.json + key ExcelBinOutput JSONs).
Filters all strings against PaddleOCR's official ppocrv6_dict.txt (plus ASCII space).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

import requests

DEFAULT_BASE_URL = "https://gitlab.com/Dimbreath/AnimeGameData/-/raw/master"
DEFAULT_DICT_URL = (
    "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/"
    "ppocr/utils/dict/ppocrv6_dict.txt"
)

EXCEL_SPECS: list[tuple[str, str, list[str]]] = [
    (
        "MaterialExcelConfigData.json",
        "items",
        ["nameTextMapHash", "interactionTitleTextMapHash", "typeDescTextMapHash"],
    ),
    ("WeaponExcelConfigData.json", "items", ["nameTextMapHash"]),
    ("ReliquaryExcelConfigData.json", "items", ["nameTextMapHash"]),
    (
        "GadgetExcelConfigData.json",
        "items",
        ["nameTextMapHash", "interactNameTextMapHash"],
    ),
    ("AvatarExcelConfigData.json", "entities", ["nameTextMapHash"]),
    ("MonsterExcelConfigData.json", "entities", ["nameTextMapHash"]),
    (
        "DungeonExcelConfigData.json",
        "entities",
        ["nameTextMapHash", "displayNameTextMapHash"],
    ),
    ("AchievementExcelConfigData.json", "entities", ["titleTextMapHash"]),
]

# Known BetterGI OCR failure cases & rare-character Genshin terms
CURATED_HARD_EVAL: list[str] = [
    "天地万象",
    "名刀镡",
    "破旧的刀镡",
    "影打刀镡",
    "史莱姆清",
    "史莱姆凝液",
    "史莱姆原浆",
    "珐露珊",
    "蕴光异兽",
    "凯瑟琳",
    "每日委托",
    "探索派遣",
    "挑战达成",
    "地脉异常",
    "自动退出",
    "点击任意位置关闭",
    "二星圣遗物",
    "琉璃百合",
    "霓裳花",
    "血斛",
    "绯樱绣球",
    "清心",
    "慕风蘑菇",
    "骗骗花蜜",
    "微光花蜜",
    "原素花蜜",
    "混沌机关",
    "混沌枢纽",
    "混沌真眼",
    "「天地万象」",
    "「名刀镡」",
    "暴击伤害+21.8%",
    "元素充能效率+11.0%",
    "Lv.90",
    "×128",
]

RICH_TAG_RE = re.compile(r"</?(?:color|i|b|size)(?:=[^>]*)?>", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")
HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
MIXED_RE = re.compile(r"[A-Za-z0-9]")


def download_file(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[cache] {dest} ({dest.stat().st_size:,} bytes)")
        return dest
    print(f"[download] {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    print(f"[saved] {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def resolve_file(
    rel_path: str,
    base_url: str,
    cache_dir: Path,
    local_dir: Path | None,
) -> Path:
    if local_dir is not None:
        local_path = local_dir / rel_path
        if local_path.exists():
            return local_path
        print(f"[warn] Local file missing: {local_path}, falling back to download.")
    cache_path = cache_dir / "anime_game_data" / rel_path
    url = f"{base_url.rstrip('/')}/{rel_path.lstrip('/')}"
    return download_file(url, cache_path)


def load_allowed_chars(dict_path: Path) -> set[str]:
    lines = dict_path.read_text(encoding="utf-8").splitlines()
    chars = set(lines)
    # BetterGI sets use_space_char: true, so ASCII space is supported.
    chars.add(" ")
    print(f"[dict] Loaded {len(lines):,} entries from {dict_path} (+ space)")
    return chars


def clean_text(raw: object, allowed_chars: set[str], min_len: int = 1, max_len: int = 24) -> str | None:
    if not isinstance(raw, str):
        return None
    if "\n" in raw or "\r" in raw or "\t" in raw or "\\n" in raw or "\\r" in raw:
        return None
    text = RICH_TAG_RE.sub("", raw)
    # Reject unresolved Genshin template expressions and placeholders
    if "{" in text or "}" in text or "#" in text:
        return None
    text = SPACE_RE.sub(" ", text).strip()
    if not (min_len <= len(text) <= max_len):
        return None
    if any(ch not in allowed_chars for ch in text):
        return None
    return text


def iter_records(data: object) -> Iterable[dict]:
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                yield item
    elif isinstance(data, dict):
        for item in data.values():
            if isinstance(item, dict):
                yield item


def generate_ui_numeric_phrases(rng: random.Random, count: int = 1200) -> list[str]:
    phrases: list[str] = [
        "暴击率+3.9%",
        "暴击伤害+7.8%",
        "元素充能效率+5.8%",
        "元素精通+23",
        "攻击力+4.7%",
        "生命值+5.3%",
        "防御力+6.6%",
        "160/200",
        "200/200",
        "Lv.90",
        "Lv.80",
        "+20",
        "+16",
    ]
    stat_pct = [
        "暴击率",
        "暴击伤害",
        "元素充能效率",
        "攻击力",
        "生命值",
        "防御力",
        "物理伤害加成",
        "治疗加成",
        "火元素伤害加成",
        "水元素伤害加成",
        "风元素伤害加成",
        "雷元素伤害加成",
        "草元素伤害加成",
        "冰元素伤害加成",
        "岩元素伤害加成",
    ]
    stat_flat = ["元素精通", "攻击力", "生命值", "防御力"]
    ui_fixed = [
        "每日委托奖励",
        "领取委托奖励",
        "重新派遣",
        "挑战成功",
        "秘境挑战",
        "强化成功",
        "一键选择",
        "快速分解",
        "确定",
        "取消",
        "跳过",
        "传送",
        "烹饪",
        "合成",
        "制作",
        "开始挑战",
        "退出秘境",
        "再次挑战",
        "查看详情",
        "升级",
        "突破",
        "精炼",
        "装备",
        "卸下",
        "锁定",
        "解锁",
    ]
    phrases.extend(ui_fixed)

    for _ in range(count):
        kind = rng.randint(0, 6)
        if kind == 0:
            phrases.append(f"+{rng.randint(0, 20)}")
        elif kind == 1:
            phrases.append(f"×{rng.randint(1, 9999)}")
        elif kind == 2:
            phrases.append(f"Lv.{rng.randint(1, 90)}")
        elif kind == 3:
            cur = rng.randint(0, 200)
            mx = rng.choice([40, 80, 120, 160, 200])
            phrases.append(f"{cur}/{mx}")
        elif kind == 4:
            phrases.append(f"UID: {rng.randint(100000001, 899999999)}")
        elif kind == 5:
            stat = rng.choice(stat_pct)
            val = rng.uniform(2.7, 62.2)
            phrases.append(f"{stat}+{val:.1f}%")
        else:
            stat = rng.choice(stat_flat)
            val = rng.randint(14, 1200)
            phrases.append(f"{stat}+{val}")
    return phrases


def write_tsv(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for bucket, text in rows:
            f.write(f"{bucket}\t{text}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="AnimeGameData raw base URL")
    parser.add_argument("--dict-url", default=DEFAULT_DICT_URL, help="ppocrv6_dict.txt URL")
    parser.add_argument("--local-dir", type=Path, default=None, help="Optional local AnimeGameData directory")
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"), help="Download cache directory")
    parser.add_argument("--out-dir", type=Path, default=Path("corpus"), help="Output corpus directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--hard-extra-num", type=int, default=150)
    parser.add_argument("--ui-short-num", type=int, default=3500)
    parser.add_argument("--general-mix-num", type=int, default=4000)
    parser.add_argument(
        "--allow-vocab-in-train",
        action="store_true",
        help="Allow curated hard_eval terms inside train (closed-vocab overfitting mode). Default False.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)

    dict_path = download_file(args.dict_url, args.cache_dir / "ppocrv6_dict.txt")
    allowed_chars = load_allowed_chars(dict_path)

    text_map: dict[str, str] = {}
    for tm_rel in ("TextMap/TextMapCHS.json", "TextMap/TextMap_MediumCHS.json"):
        try:
            textmap_path = resolve_file(tm_rel, args.base_url, args.cache_dir, args.local_dir)
            print(f"[load] Parsing {textmap_path} ...")
            part: dict[str, str] = json.loads(textmap_path.read_text(encoding="utf-8"))
            text_map.update(part)
            print(f"[load] {tm_rel}: +{len(part):,} entries (merged total: {len(text_map):,})")
        except requests.HTTPError as e:
            if tm_rel == "TextMap/TextMap_MediumCHS.json":
                print(f"[warn] Optional split file {tm_rel} unavailable ({e}); continuing with TextMapCHS.json only.")
            else:
                raise

    # Extract items & entities from ExcelBinOutput
    buckets: dict[str, list[str]] = {"items": [], "entities": []}
    seen_structured: set[str] = set()

    for filename, bucket, hash_keys in EXCEL_SPECS:
        json_path = resolve_file(f"ExcelBinOutput/{filename}", args.base_url, args.cache_dir, args.local_dir)
        data = json.loads(json_path.read_text(encoding="utf-8"))
        added = 0
        for rec in iter_records(data):
            for key in hash_keys:
                h = rec.get(key)
                if h is None:
                    continue
                raw = text_map.get(str(h))
                if not raw:
                    continue
                cleaned = clean_text(raw, allowed_chars, min_len=1, max_len=24)
                if cleaned and cleaned not in seen_structured:
                    seen_structured.add(cleaned)
                    buckets[bucket].append(cleaned)
                    added += 1
        print(f"[excel] {filename}: +{added:,} unique strings -> {bucket}")

    # 1. Build hard_eval first (curated + stratified unseen items & entities)
    hard_eval_rows: list[tuple[str, str]] = []
    hard_set: set[str] = set()
    hard_core_set: set[str] = set()

    skipped_curated = []
    for term in CURATED_HARD_EVAL:
        cleaned = clean_text(term, allowed_chars, min_len=1, max_len=24)
        if not cleaned:
            skipped_curated.append(term)
            continue
        if cleaned not in hard_set:
            hard_eval_rows.append(("hard_curated", cleaned))
            hard_set.add(cleaned)
            hard_core_set.add(cleaned.strip("「」"))
    if skipped_curated:
        print(f"[warn] Curated terms skipped by dict/length filter: {skipped_curated}")

    items_pool = [t for t in buckets["items"] if t not in hard_set and t.strip("「」") not in hard_core_set]
    entities_pool = [t for t in buckets["entities"] if t not in hard_set and t.strip("「」") not in hard_core_set]
    rng.shuffle(items_pool)
    rng.shuffle(entities_pool)

    extra_items_n = min(len(items_pool) // 5, args.hard_extra_num // 2)
    extra_entities_n = min(len(entities_pool) // 5, args.hard_extra_num - extra_items_n)

    for t in items_pool[:extra_items_n]:
        hard_eval_rows.append(("items", t))
        hard_set.add(t)
        hard_core_set.add(t.strip("「」"))
    for t in entities_pool[:extra_entities_n]:
        hard_eval_rows.append(("entities", t))
        hard_set.add(t)
        hard_core_set.add(t.strip("「」"))

    remaining_items = items_pool[extra_items_n:]
    remaining_entities = entities_pool[extra_entities_n:]

    # Deduplicate all non-hard candidates into a global seen set to guarantee zero overlap
    excluded_from_train = set() if args.allow_vocab_in_train else set(hard_set)
    # Also forbid quoted duplicates of hard_eval items from leaking into train/val
    def is_blocked(text: str) -> bool:
        if text in excluded_from_train:
            return True
        if not args.allow_vocab_in_train and text.strip("「」") in hard_core_set:
            return True
        return False

    # 2. Build ui_short and general_mix from TextMapCHS values
    short_candidates: list[str] = []
    mixed_candidates: list[str] = []
    seen_tm: set[str] = set(seen_structured)

    for raw in text_map.values():
        cleaned = clean_text(raw, allowed_chars, min_len=2, max_len=22)
        if not cleaned or cleaned in seen_tm or is_blocked(cleaned):
            continue
        seen_tm.add(cleaned)
        if len(cleaned) <= 16:
            short_candidates.append(cleaned)
        if HAS_CJK_RE.search(cleaned) and MIXED_RE.search(cleaned):
            mixed_candidates.append(cleaned)
        elif 2 <= len(cleaned) <= 22:
            # Keep a deterministic subset of pure-CJK general lines as well
            if (hash(cleaned) & 7) == 0:
                mixed_candidates.append(cleaned)

    rng.shuffle(short_candidates)
    rng.shuffle(mixed_candidates)

    ui_short_list: list[str] = []
    seen_ui: set[str] = set()

    def push_ui(s: str) -> None:
        cleaned = clean_text(s, allowed_chars, min_len=1, max_len=24)
        if cleaned and cleaned not in seen_ui and cleaned not in seen_structured and not is_blocked(cleaned):
            seen_ui.add(cleaned)
            ui_short_list.append(cleaned)

    for p in generate_ui_numeric_phrases(rng, count=1200):
        push_ui(p)

    # Add quoted pickup variants 「...」 using non-hard items
    quoted_source = remaining_items[: min(len(remaining_items), 1200)]
    for item in quoted_source:
        if not item.startswith("「") and len(item) <= 22:
            push_ui(f"「{item}」")

    for s in short_candidates:
        if len(ui_short_list) >= args.ui_short_num:
            break
        push_ui(s)

    general_mix_list: list[str] = []
    seen_gen: set[str] = set(seen_structured) | seen_ui
    for s in mixed_candidates:
        if len(general_mix_list) >= args.general_mix_num:
            break
        if s not in seen_gen and not is_blocked(s):
            seen_gen.add(s)
            general_mix_list.append(s)

    # 3. Stratified split of train / val across all buckets
    train_rows: list[tuple[str, str]] = []
    val_rows: list[tuple[str, str]] = []

    def split_bucket(bucket_name: str, texts: list[str]) -> None:
        uniq = [t for t in dict.fromkeys(texts) if not is_blocked(t)]
        rng.shuffle(uniq)
        val_n = max(1, int(len(uniq) * args.val_ratio)) if len(uniq) >= 10 else 0
        for t in uniq[:val_n]:
            val_rows.append((bucket_name, t))
        for t in uniq[val_n:]:
            train_rows.append((bucket_name, t))

    split_bucket("items", remaining_items)
    split_bucket("entities", remaining_entities)
    split_bucket("ui_short", ui_short_list)
    split_bucket("general_mix", general_mix_list)

    # Optional closed-vocab mode explicitly adds curated terms into train
    if args.allow_vocab_in_train:
        for b, t in hard_eval_rows:
            if b == "hard_curated":
                train_rows.append(("items", t))

    # Strict leak check (when allow_vocab_in_train is False)
    train_set = {t for _, t in train_rows}
    val_set = {t for _, t in val_rows}
    hard_exact = {t for _, t in hard_eval_rows}
    tv_overlap = train_set & val_set
    if tv_overlap:
        raise RuntimeError(f"Train/Val overlap detected: {len(tv_overlap)} items, e.g. {list(tv_overlap)[:5]}")
    if not args.allow_vocab_in_train:
        th_overlap = train_set & hard_exact
        vh_overlap = val_set & hard_exact
        if th_overlap or vh_overlap:
            raise RuntimeError(
                f"Hard eval leak detected! train∩hard={len(th_overlap)}, val∩hard={len(vh_overlap)}"
            )

    write_tsv(args.out_dir / "train_texts.tsv", train_rows)
    write_tsv(args.out_dir / "val_texts.tsv", val_rows)
    write_tsv(args.out_dir / "hard_eval_texts.tsv", hard_eval_rows)

    print("\n=== Corpus Summary ===")
    for label, rows in [("train", train_rows), ("val", val_rows), ("hard_eval", hard_eval_rows)]:
        counts = Counter(b for b, _ in rows)
        print(f"  {label:10s}: {len(rows):6,} total | {dict(counts)}")
    print(f"  overlaps  : train∩val={len(train_set & val_set)}, train∩hard={len(train_set & hard_exact)}, val∩hard={len(val_set & hard_exact)}")

    print("\n=== Sample Extracted Items ===")
    sample_items = [t for b, t in train_rows if b == "items"][:12]
    print("  items    :", sample_items)
    sample_entities = [t for b, t in train_rows if b == "entities"][:10]
    print("  entities :", sample_entities)
    sample_ui = [t for b, t in train_rows if b == "ui_short"][:10]
    print("  ui_short :", sample_ui)
    sample_hard = [t for _, t in hard_eval_rows[:12]]
    print("  hard_eval:", sample_hard)

    # Sanity check minimum extraction size
    structured_total = len(buckets["items"]) + len(buckets["entities"])
    if structured_total < 1000:
        print(f"[error] Expected >= 1,000 structured Genshin strings, got {structured_total}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
