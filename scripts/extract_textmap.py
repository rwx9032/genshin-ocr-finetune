#!/usr/bin/env python3
"""Build a Yap-compatible short-text corpus from the Chinese TextMap."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import requests

TEXTMAP_URL = "https://gitlab.com/Dimbreath/AnimeGameData/-/raw/master/TextMap/TextMapCHS.json"
MARKUP = re.compile(r"</?(?:color|i|b|size)(?:=[^>]*)?>", re.I)

def template(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = "".join(c for c in normalized if not c.isspace())
    return re.sub(r"\d+", "#", normalized)

def read_dictionary(path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    words = [raw[str(i)] for i in range(len(raw))]
    if words[0] != "|" or len(set(words)) != len(words):
        raise ValueError("Invalid Yap dictionary")
    return words

def download_textmap(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(TEXTMAP_URL, timeout=120)
    response.raise_for_status()
    # Parse before writing, so a broken download never becomes a cached source.
    data = response.json()
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)
    return data

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dictionary", type=Path, required=True)
    parser.add_argument("--textmap", type=Path, default=Path("cache/TextMapCHS.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("corpus"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    allowed = set(read_dictionary(args.dictionary)) - {"|"}
    source = json.loads(args.textmap.read_text(encoding="utf-8")) if args.textmap.exists() else download_textmap(args.textmap)
    values = set()
    excluded_chars = Counter()
    excluded_texts = 0
    for raw in source.values():
        if not isinstance(raw, str):
            continue
        text = MARKUP.sub("", raw).strip()
        if not 1 <= len(text) <= 8 or any(c in text for c in "{}#<>\n\r\t") or "\\n" in text or "\\r" in text:
            continue
        missing = set(text) - allowed
        if missing:
            excluded_chars.update(missing)
            excluded_texts += 1
            continue
        values.add(text)
    splits = {"train": [], "val": [], "test": []}
    for text in sorted(values):
        key = template(text)
        group = int(sha256(f"{args.seed}:{key}".encode()).hexdigest()[:8], 16) % 100
        split = "test" if group < 5 else "val" if group < 10 else "train"
        splits[split].append(text)
    keys = {name: {template(t) for t in items} for name, items in splits.items()}
    if any(keys[a] & keys[b] for a, b in (("train","val"), ("train","test"), ("val","test"))):
        raise RuntimeError("Template overlap")
    if any(not items for items in splits.values()):
        raise ValueError("Empty split")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        (args.out_dir / f"{name}_texts.tsv").write_text("".join(f"textmap\t{t}\n" for t in items), encoding="utf-8")
    char_frequency = Counter(c for text in splits["train"] for c in set(text)
                             if "CJK UNIFIED IDEOGRAPH" in unicodedata.name(c, ""))
    with (args.out_dir / "character_frequencies.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["character", "train_unique_texts"])
        writer.writerows(sorted(char_frequency.items(), key=lambda item: (item[1], item[0])))
    report = {
        "source_entries": len(source),
        "dictionary_classes": len(allowed) + 1,
        "eligible_unique_texts": len(values),
        "splits": {k: len(v) for k, v in splits.items()},
        "unsupported_text_entries": excluded_texts,
        "train_han_characters": len(char_frequency),
        "train_han_characters_in_at_most_5_texts": sum(n <= 5 for n in char_frequency.values()),
        "unsupported_character_counts": dict(excluded_chars.most_common()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "unsupported_character_counts"}, ensure_ascii=False))

if __name__ == "__main__":
    main()
