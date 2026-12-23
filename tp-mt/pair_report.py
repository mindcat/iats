"""Joins cache/pair_scores/*.jsonl into one table and summarizes quality per source.

Flags (any one marks a row "suspect"):
  dual      dual conditional cross-entropy under the scorer that never saw literature (v1):
            mean of both directions + |difference|, high = the two sides don't predict each other
  labse     LaBSE-tokipona cosine below LABSE_MIN
  length    word-count ratio en/tok outside [LEN_LO, LEN_HI]
  names     a capitalized name on the toki pona side whose head word is not a sentence start and that
            has no capitalized counterpart in the English (or vice versa)
Thresholds are calibrated on gold human Tatoeba (the cleanest data we have): a cutoff is the value that
only CAL_Q of gold Tatoeba rows exceed.

    .venv/bin/python pair_report.py            # writes cache/pair_scores/table.jsonl + prints summary
"""
import collections
import json
import os
import random
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "cache", "pair_scores")
CAL_Q = 0.05
EXACT = {"pepper", "bible", "kemeka"}
LEN_LO, LEN_HI = 0.5, 3.5
NUM = re.compile(r"\d+")
TOK_NAME = re.compile(r"(?<![.!?:\"“] )(?<!^)\b[A-Z][a-z]+")


def load(name):
    p = os.path.join(D, name)
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def dual(n):
    if not n or n["en_given_tok"] is None or n["tok_given_en"] is None:
        return None
    a, b = n["en_given_tok"], n["tok_given_en"]
    return (a + b) / 2 + abs(a - b)


def main():
    rows = [json.loads(l) for l in open(os.path.join(D, "rows.jsonl"))]
    lab, v1, v3 = load("labse.jsonl"), load("nll-v1.jsonl"), load("nll-v3b.jsonl")
    for r in rows:
        r["labse"] = lab.get(r["id"], {}).get("labse")
        r["dual_v1"] = dual(v1.get(r["id"]))
        r["dual_v3b"] = dual(v3.get(r["id"]))
        nt, ne = len(r["tok"].split()), len(r["en"].split())
        r["len_ratio"] = round((ne + 1) / (nt + 1), 3)
        tok_names = {m for m in TOK_NAME.findall(r["tok"])}
        r["names_tok"] = len(tok_names)
        r["names_en"] = len([w for w in re.findall(r"(?<![.!?\"“] )(?<!^)\b[A-Z][a-z]+", r["en"])
                             if w not in ("I", "Mr", "Mrs", "Miss")])
        r["num_mismatch"] = bool(NUM.findall(r["tok"])) != bool(NUM.findall(r["en"]))

    # calibration: pairs aligned exactly by construction. Literature is judged against literary exact pairs
    # (Pepper&Carrot speech bubbles, Bible verses, Kemeka examples), sentences against gold human Tatoeba.
    cal = {"lit": [r for r in rows if r["kind"] == "lit" and r["source"] in EXACT],
           "par": [r for r in rows if r["kind"] == "par" and r["source"] == "tatoeba" and r["en_quality"] == "gold"]}
    cuts = {k: {"dual_v1": quantile([r["dual_v1"] for r in g if r["dual_v1"] is not None], 1 - CAL_Q),
                "labse": quantile([r["labse"] for r in g if r["labse"] is not None], CAL_Q)} for k, g in cal.items()}
    for k, c in cuts.items():
        print(f"cutoffs ({k}, from {len(cal[k])} exact pairs):", {a: round(b, 3) if b is not None else None for a, b in c.items()})

    for r in rows:
        cut = cuts[r["kind"]]
        f = []
        if r["dual_v1"] is not None and cut["dual_v1"] is not None and r["dual_v1"] > cut["dual_v1"]:
            f.append("dual")
        if r["labse"] is not None and cut["labse"] is not None and r["labse"] < cut["labse"]:
            f.append("labse")
        if not LEN_LO <= r["len_ratio"] <= LEN_HI:
            f.append("length")
        if r["num_mismatch"]:
            f.append("number")
        r["flags"] = f
        strong = [x for x in f if x in ("dual", "labse")]
        r["verdict"] = "bad" if len(strong) == 2 or (strong and len(f) >= 2) else "suspect" if f else "ok"

    with open(os.path.join(D, "table.jsonl"), "w") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    groups = collections.defaultdict(list)
    for r in rows:
        key = r["source"] + (f"/{r['en_quality']}" if r["kind"] == "par" and r["source"].startswith("tatoeba") else "")
        groups[r["kind"], key].append(r)
    print(f"\n{'kind':4s} {'source':28s} {'rows':>7s} {'ok':>6s} {'suspect':>8s} {'bad':>6s}  "
          f"{'labse':>6s} {'dual_v1':>8s} {'dual_v3b':>8s}")
    for (kind, key), rs in sorted(groups.items()):
        c = collections.Counter(r["verdict"] for r in rs)
        med = lambda k: statistics.median([r[k] for r in rs if r[k] is not None] or [float("nan")])
        print(f"{kind:4s} {key:28s} {len(rs):7d} {c['ok'] / len(rs):6.0%} {c['suspect'] / len(rs):8.0%} "
              f"{c['bad'] / len(rs):6.0%}  {med('labse'):6.3f} {med('dual_v1'):8.3f} {med('dual_v3b'):8.3f}")
    fl = collections.Counter(x for r in rows for x in r["flags"])
    print("\nflag counts:", dict(fl))


if __name__ == "__main__":
    main()
