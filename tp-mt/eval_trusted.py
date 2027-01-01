"""Score a run or checkpoint on the trusted test set (cache/trusted/test_trusted.jsonl, from assemble_trusted.py).

    .venv/bin/python eval_trusted.py runs/v4c-0.5b-align/ckpt/step-04500 [--out eval_trusted.json]

Sets (no context, no glossary; one item per input):
  tatoeba   human Tatoeba test sentences (also reported for the post-2023 subset)
  multiref  tok->en against all references
  verse     Luke 15, exact verse alignment
  lit_sent  literature sentences that passed the judge (and the human check where one was made)
  lit_para  whole literature paragraphs that passed the judge: the paragraph-level test
Both directions for every set except multiref. Corpus chrF++ per set; per-item hypotheses are saved too,
so two runs can be compared item by item.

tok->en also reports (see add_tok_en_metrics):
  gender_rate / ref_gender_rate   share of outputs / references stating a gender the toki pona lacks
  <key>/neutral                   chrF++ against gender-neutral references (cache/neutral_test, from
                                  neutralize.py collect-test); the original reference where there is no rewrite

    .venv/bin/python eval_trusted.py <ckpt> --rescore     recompute metrics from a saved eval_trusted.json (no GPU)
"""
import argparse
import json
import os

from gender_check import rate as gender_rate
from neutralize import key as norm_en, neutral_refs

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "cache", "trusted", "test_trusted.jsonl")
MAX_NEW = {"lit_para": 900}  # generate() still caps at 3x the source length


def add_tok_en_metrics(report, key, rs, hyps, neutral):
    """Gender rate (output and reference) and chrF++ against neutral references, for a tok->en key."""
    from eval_mt import score
    tgt_refs = [r["en"] if "en" in r else r["refs"][0] for r in rs]
    report[key]["gender_rate"] = round(gender_rate([(r["tok"], h) for r, h in zip(rs, hyps)])[0], 4)
    report[key]["ref_gender_rate"] = round(gender_rate([(r["tok"], e) for r, e in zip(rs, tgt_refs)])[0], 4)
    if neutral:
        neu = [neutral.get(norm_en(e), e) for e in tgt_refs]
        report[key + "/neutral"] = {**score(hyps, neu, "en"),
                                    "rewritten_refs": sum(n != e for n, e in zip(neu, tgt_refs)),
                                    "ref_gender_rate": round(gender_rate([(r["tok"], e) for r, e in zip(rs, neu)])[0], 4)}


def rescore(run_dir, out):
    """Recompute the report from the hypotheses saved in <run_dir>/<out> (no model)."""
    from eval_mt import score
    from eval_v2 import multiref_score
    path = os.path.join(run_dir, out)
    d = json.load(open(path))
    rows = {r["id"]: r for r in map(json.loads, open(TEST))}
    neutral = neutral_refs()
    report = {}
    for key, items in d["items"].items():
        s, direction = key.split("/")
        src, tgt = direction.split("-")
        rs = [rows[i["id"]] for i in items]
        hyps = [i["hyp"] for i in items]
        if s == "multiref":
            report[key] = multiref_score(hyps, [r["refs"] for r in rs], tgt)
        else:
            report[key] = score(hyps, [r[tgt] for r in rs], tgt)
            report[key]["len_ratio"] = round(sum(len(h.split()) for h in hyps) / max(1, sum(len(r[tgt].split()) for r in rs)), 3)
        if s == "tatoeba":
            post = [j for j, r in enumerate(rs) if r.get("post2023")]
            report[key + "/post2023"] = score([hyps[j] for j in post], [rs[j][tgt] for j in post], tgt)
        if tgt == "en":
            add_tok_en_metrics(report, key, rs, hyps, neutral)
        print(key, report[key], report.get(key + "/neutral", ""), flush=True)
    d["metrics"] = report
    with open(path, "w") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="eval_trusted.json")
    ap.add_argument("--rescore", action="store_true", help="recompute metrics from the saved outputs (no GPU)")
    args = ap.parse_args()
    if args.rescore:
        return rescore(args.run_dir, args.out)
    from eval_mt import load_run, score, translate
    from eval_v2 import multiref_score
    neutral = neutral_refs()
    rows = [json.loads(l) for l in open(TEST)]
    model, encoder = load_run(args.run_dir)
    report, items = {}, {}

    def flush():
        with open(os.path.join(args.run_dir, args.out), "w") as f:
            json.dump({"metrics": report, "items": items, "test": TEST}, f, ensure_ascii=False, indent=1)

    for s in ("tatoeba", "multiref", "verse", "lit_sent", "lit_para"):
        rs = [r for r in rows if r["set"] == s]
        if not rs:
            continue
        dirs = [("tok", "en")] if s == "multiref" else [("tok", "en"), ("en", "tok")]
        bs = 8 if s == "lit_para" else 48
        for src, tgt in dirs:
            hyps = translate(model, encoder, src, tgt, [r[src] for r in rs], batch_size=bs,
                             max_new_tokens=MAX_NEW.get(s, 192))
            key = f"{s}/{src}-{tgt}"
            if s == "multiref":
                report[key] = multiref_score(hyps, [r["refs"] for r in rs], tgt)
            else:
                report[key] = score(hyps, [r[tgt] for r in rs], tgt)
                hl = sum(len(h.split()) for h in hyps)
                rl = sum(len(r[tgt].split()) for r in rs)
                report[key]["len_ratio"] = round(hl / max(1, rl), 3)
            if s == "tatoeba":
                post = [i for i, r in enumerate(rs) if r.get("post2023")]
                report[key + "/post2023"] = score([hyps[i] for i in post], [rs[i][tgt] for i in post], tgt)
            if tgt == "en":
                add_tok_en_metrics(report, key, rs, hyps, neutral)
            items[key] = [{"id": r["id"], "hyp": h} for r, h in zip(rs, hyps)]
            print(key, report[key], flush=True)
            flush()


if __name__ == "__main__":
    main()
