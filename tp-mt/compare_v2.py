"""Collects runs/*/eval_v2.json into one markdown table (chrF++, plus BLEU where noted).

    uv run python compare_v2.py > runs/comparison_v2.md
"""

import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = [
    ("tatoeba tok→en", "tatoeba/tok-en", "chrf++"), ("tatoeba en→tok", "tatoeba/en-tok", "chrf++"),
    ("lit tok→en", "lit/plain/tok-en", "chrf++"), ("lit tok→en BLEU", "lit/plain/tok-en", "bleu"),
    ("lit en→tok", "lit/plain/en-tok", "chrf++"), ("lit en→tok BLEU", "lit/plain/en-tok", "bleu"),
    ("lit+ctx+names tok→en", "lit/ctx+nm/tok-en", "chrf++"), ("lit+ctx+names en→tok", "lit/ctx+nm/en-tok", "chrf++"),
    ("sense hit", "sense/en-tok", "sense_word_hit"),
    ("unknown name copied", "names", "tok-en/no_glossary/copied"),
    ("glossary name tok→en", "names", "tok-en/glossary/exact"),
    ("glossary name en→tok", "names", "en-tok/glossary/exact"),
    ("stock-name rate (lit)", "lit/plain/tok-en", "stock_name_rate"),
]


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(HERE, "runs", "*", "eval_v2.json"))):
        m = json.load(open(path))["metrics"]
        cells = []
        for _, key, field in COLS:
            v = m.get(key, {}).get(field)
            cells.append("—" if v is None else f"{100 * v:.1f}%" if field not in ("chrf++", "bleu") else f"{v:.1f}")
        rows.append((os.path.basename(os.path.dirname(path)), cells))
    print("| run | " + " | ".join(c for c, _, _ in COLS) + " |")
    print("|---|" + "---|" * len(COLS))
    for name, cells in rows:
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
