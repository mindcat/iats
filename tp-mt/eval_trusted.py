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
"""
import argparse
import json
import os

from eval_mt import load_run, score, translate
from eval_v2 import multiref_score

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(HERE, "cache", "trusted", "test_trusted.jsonl")
MAX_NEW = {"lit_para": 900}  # generate() still caps at 3x the source length


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="eval_trusted.json")
    args = ap.parse_args()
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
            items[key] = [{"id": r["id"], "hyp": h} for r, h in zip(rs, hyps)]
            print(key, report[key], flush=True)
            flush()


if __name__ == "__main__":
    main()
