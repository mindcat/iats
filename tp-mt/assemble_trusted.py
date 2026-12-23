"""Trusted test set, step 3: candidates + judge + human review -> cache/trusted/test_trusted.jsonl.

    .venv/bin/python assemble_trusted.py

Rules:
  - any item whose tok or en text occurs in cache/v4c training (leak) is excluded;
  - tatoeba / multiref / verse: exact sources, kept;
  - lit_sent / lit_para: kept when the judge's score >= KEEP and its verdict is match or partial (partial
    at >= 0.7 was read as free translation on a sample); dropped on mismatch or score < DROP; the
    borderline rest is EXCLUDED unless a human keeps it. review_sheet.jsonl holds the borderline items
    (paragraphs first) plus SPOT random judge-kept items for a spot check of the judge.
    A human decision in review.jsonl ({id, decision: keep|drop}) overrides the judge.
Also prints the judge's accuracy on the controls (judge_controls.jsonl), the precondition for trusting it.
"""
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "cache", "trusted")
KEEP, DROP = 0.7, 0.5
SPOT = 40


def load(name):
    p = os.path.join(D, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def controls_report():
    ctrl = {c["id"]: c for c in load("controls.jsonl")}
    res = load("judge_controls.jsonl")
    if not res:
        print("no judge_controls.jsonl yet")
        return
    conf = Counter((ctrl[r["id"]]["label"], r["verdict"]) for r in res if r["id"] in ctrl)
    print("judge on controls (label -> verdict):")
    for lab in ("match", "partial", "mismatch"):
        row = {v: conf[(lab, v)] for v in ("match", "partial", "mismatch")}
        print(f"  {lab:9s}", row)


def main():
    controls_report()
    cands = load("candidates.jsonl")
    judged = {r["id"]: r for r in load("judge_candidates.jsonl")}
    human = {r["id"]: r["decision"] for r in load("review.jsonl")}
    test, sheet, why, kept_by_judge = [], [], Counter(), []
    for c in cands:
        if c["leak"]:
            why[c["set"], "leak"] += 1
            continue
        if c["trust"] == "exact":
            keep = True
        else:
            j = judged.get(c["id"])
            if c["id"] in human:
                keep = human[c["id"]] == "keep"
                why[c["set"], "human-" + human[c["id"]]] += 1
            elif j is None:
                why[c["set"], "unjudged"] += 1
                continue
            else:
                s = float(j.get("score") or 0)
                if j["verdict"] in ("match", "partial") and s >= KEEP:
                    keep = True
                elif j["verdict"] == "mismatch" or s < DROP:
                    keep = False
                else:
                    sheet.append({**c, "judge": j, "kind": "borderline"})
                    why[c["set"], "borderline-excluded"] += 1
                    continue
                if keep:
                    kept_by_judge.append({**c, "judge": j, "kind": "spot"})
                why[c["set"], "judge-" + ("keep" if keep else "drop")] += 1
        if keep:
            row = {k: c[k] for k in ("id", "set", "source", "work", "tok", "en")}
            if "refs" in c:
                row["refs"] = c["refs"]
            if c["set"] == "tatoeba":
                row["post2023"] = c["signals"]["post2023"]
            test.append(row)
    with open(os.path.join(D, "test_trusted.jsonl"), "w") as f:
        for r in test:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import random
    sheet.sort(key=lambda r: (r["set"] != "lit_para", r["source"], r["work"]))
    sheet += random.Random(7).sample(kept_by_judge, min(SPOT, len(kept_by_judge)))
    with open(os.path.join(D, "review_sheet.jsonl"), "w") as f:
        for r in sheet:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("test_trusted:", Counter(r["set"] for r in test))
    print("review sheet:", len(sheet))
    for k, v in sorted(why.items()):
        print(" ", k, v)


if __name__ == "__main__":
    main()
