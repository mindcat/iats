"""Heuristic junk scan over every pair source (literature beads + corpus/parallel.jsonl), before a build.

Flags a pair when:
  script       non-Latin letters (Cyrillic, CJK, ...) on either side
  url          a URL, e-mail, "CC-BY"/Creative Commons, Patreon, copyright, beta readers (credits pages)
  list         a name/credits list: many " - " / "," separated capitalised items, few verbs
  untranslated en == tok (after normalising)
  tok_in_en    the English side is mostly toki pona words
  en_in_tok    the toki pona side is mostly non-toki-pona lowercase words
  ratio        character length ratio outside [1/4, 4] (both sides >= 20 chars)
  no_words     one side has no word of two letters or more (sound effects: "PA-", "SHH")
  conflict     the same tok text has >= 3 different English translations within one source (kept for info)

Writes cache/junk_scan.jsonl (every flagged pair) and prints counts by source x flag, plus how many flagged pairs
reach a built cache's train.jsonl (substring match of the tok side), e.g. --cache v4e.
"""
import argparse
import collections
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(HERE, "..", "tp-dataset")

WORDS = {json.loads(l)["word"] for l in open(os.path.join(DS, "corpus", "dictionary.jsonl"))}
WORDS |= {"ali", "kin", "oko", "namako", "tonsi", "kijetesantakalu", "leko", "monsuta", "misikeke", "soko",
          "epiku", "lanpan", "n", "meso", "majuna", "linluwi", "su", "ku", "jasima", "kipisi", "apeja", "pake"}
NONLATIN = re.compile(r"[\u0400-\u04FF\u0370-\u03FF\u0590-\u06FF\u0900-\u0DFF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")
URL = re.compile(r"https?://|www\.|\.com\b|\.org\b|@\w+\.\w|\bCC[- ]BY|Creative Commons|\bpatreon\b|©|\bcopyright\b|"
                 r"\bproofread|\bbeta readers?\b|Art & scenario|\bisbn\b", re.I)
TOKEN = re.compile(r"[A-Za-z]+")
NORM = re.compile(r"[^a-z]+")


def tp_share(s):
    """Share of lowercase word tokens that are toki pona words (proper names, capitalised, are ignored)."""
    ws = [w for w in TOKEN.findall(s) if w[0].islower()]
    return (sum(w in WORDS for w in ws) / len(ws), len(ws)) if ws else (None, 0)


def is_list(s):
    parts = re.split(r"\s+-\s+|,\s*|\s*/\s*|\n", s)
    caps = [p for p in parts if p.strip() and p.strip()[0].isupper() and len(p.split()) <= 3]
    return len(parts) >= 8 and len(caps) / len(parts) > 0.7


def flags(tok, en):
    f = []
    if NONLATIN.search(tok) or NONLATIN.search(en):
        f.append("script")
    if URL.search(tok) or URL.search(en):
        f.append("url")
    if is_list(tok) or is_list(en):
        f.append("list")
    nt, ne = NORM.sub("", tok.lower()), NORM.sub("", en.lower())
    if nt and nt == ne and len(nt) > 6:
        f.append("untranslated")
    else:
        share_en, n_en = tp_share(en)
        if share_en is not None and n_en >= 4 and share_en > 0.7:
            f.append("tok_in_en")
    share_tok, n_tok = tp_share(tok)
    if share_tok is not None and n_tok >= 4 and share_tok < 0.5:
        f.append("en_in_tok")
    if len(tok) >= 20 and len(en) >= 20 and not 0.25 <= len(tok) / len(en) <= 4:
        f.append("ratio")
    if not re.search(r"[A-Za-z]{2,}", tok) or not re.search(r"[A-Za-z]{2,}", en):  # "PA-", "SHH", "!!"
        f.append("no_words")
    return f


# Flags that make a literature bead junk for training (build_v2 --junk). "conflict" is informational only.
JUNK = {"script", "url", "list", "untranslated", "tok_in_en", "en_in_tok", "ratio", "no_words"}
BAND_LO, BAND_HI, BAND_MIN_SIM = 0.4, 2.5, 0.4


def band(tok, en, sim):
    """The 2.5-4x length band below the "ratio" flag (sampled 2026-12-31: ~1/3 fair condensations, ~40% misaligned
    with low sim, the rest toki pona with extra content). Returns "junk", "en_tok_only" (English much longer but
    aligned: a fair lossy condensation, which as tok->en would teach inventing the detail) or None."""
    if len(tok) < 20 or len(en) < 20:
        return None
    q = len(tok) / len(en)
    if BAND_LO < q < BAND_HI:
        return None
    if q >= BAND_HI or (sim is not None and sim < BAND_MIN_SIM):
        return "junk"
    return "en_tok_only"


def pairs():
    for path in sorted(glob.glob(os.path.join(DS, "literature", "aligned", "*.jsonl"))):
        for l in open(path):
            r = json.loads(l)
            if r.get("tok") and r.get("en"):
                yield f"lit/{r['source']}", r.get("work_tok", ""), r["tok"], r["en"]
    for l in open(os.path.join(DS, "corpus", "parallel.jsonl")):
        r = json.loads(l)
        if r.get("tok") and r.get("en") and r.get("split") == "train":
            yield f"par/{r['source']}", "", r["tok"], r["en"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="v4e", help="also count flagged pairs that reach cache/<name>/train.jsonl")
    args = ap.parse_args()
    table, flagged = collections.Counter(), []
    per_src, tok_en = collections.Counter(), collections.defaultdict(set)
    for src, work, tok, en in pairs():
        per_src[src] += 1
        tok_en[(src, tok.strip())].add(en.strip())
        f = flags(tok, en)
        for x in f:
            table[(src, x)] += 1
        if f:
            flagged.append({"source": src, "work": work, "flags": f, "tok": tok, "en": en})
    for (src, tok), ens in tok_en.items():
        if len(ens) >= 3 and len(tok) > 15:
            table[(src, "conflict")] += 1
    blob = ""
    if args.cache:
        blob = open(os.path.join(HERE, "cache", args.cache, "train.jsonl")).read()
    reach = collections.Counter()
    for r in flagged:
        key = json.dumps(r["tok"].strip(), ensure_ascii=False)[1:-1]
        r["in_train"] = bool(blob) and len(key) >= 12 and key in blob
        for x in r["flags"]:
            reach[(r["source"], x)] += r["in_train"]
    with open(os.path.join(HERE, "cache", "junk_scan.jsonl"), "w") as f:
        for r in flagged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    names = ["script", "url", "list", "untranslated", "tok_in_en", "en_in_tok", "ratio", "conflict"]
    print(f"{'source':28s} {'pairs':>7s} " + " ".join(f"{n[:11]:>11s}" for n in names))
    for src in sorted(per_src):
        cells = [f"{table[(src, n)]}/{reach[(src, n)]}" if table[(src, n)] else "." for n in names]
        print(f"{src:28s} {per_src[src]:7d} " + " ".join(f"{c:>11s}" for c in cells))
    print(f"(cell = flagged / of those reaching {args.cache} train; conflict has no reach count)")
    print(f"flagged pairs: {len(flagged)}, in train: {sum(r['in_train'] for r in flagged)}")


if __name__ == "__main__":
    main()
