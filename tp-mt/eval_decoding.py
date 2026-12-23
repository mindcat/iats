"""Decoding settings compared on one checkpoint, without retraining:
  greedy (current), no-repeat n-gram 4 / 6, per-example length cap 2.5x, and n-gram 6 + cap.
Tests: trusted lit_para (both directions), lit_sent tok->en, tatoeba tok->en, and the unpunctuated passages
three ways (raw: one run-on input; split: restore punctuation, then sentence by sentence with 2 sentences of
context; oracle: true sentence boundaries). Metrics: chrF++, length ratio, runaway (output > 2x ref + 10 words)
and loop rate (a word 4-gram occurring 3+ times when the reference has none).
Appends one line per (config, test) to <ckpt>/eval_decoding.jsonl and skips lines already there.

    .venv/bin/python eval_decoding.py runs/v4c-0.5b-align/ckpt/step-04000
"""
import collections
import json
import os
import sys

import sacrebleu

from build_v2 import punct_example, tok_sentences, unpunct, window_example
from eval_mt import generate, load_run, translate
from eval_v2 import sequential

HERE = os.path.dirname(os.path.abspath(__file__))
TRUSTED = os.path.join(HERE, "cache", "trusted", "test_trusted.jsonl")
UNPUNCT = os.path.join(HERE, "cache", "v4c", "test_unpunct.jsonl")
CONFIGS = {"greedy": {}, "nr4": {"no_repeat_ngram": 4}, "nr6": {"no_repeat_ngram": 6},
           "cap2.5": {"len_cap": 2.5}, "nr6+cap2.5": {"no_repeat_ngram": 6, "len_cap": 2.5}}


def loops(text):
    w = text.split()
    c = collections.Counter(tuple(w[i:i + 4]) for i in range(len(w) - 3))
    return bool(c) and max(c.values()) >= 3


def metrics(hyps, refs):
    return {"chrf++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
            "len_ratio": round(sum(len(h.split()) for h in hyps) / max(1, sum(len(r.split()) for r in refs)), 3),
            "runaway": round(sum(len(h.split()) > 2 * len(r.split()) + 10 for h, r in zip(hyps, refs)) / len(refs), 4),
            "loops": round(sum(loops(h) and not loops(r) for h, r in zip(hyps, refs)) / len(refs), 4),
            "n": len(refs)}


def main():
    ckpt = sys.argv[1]
    out = os.path.join(ckpt, "eval_decoding.jsonl")
    done = {(r["config"], r["test"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    rows = [json.loads(l) for l in open(TRUSTED)]
    up = [json.loads(l) for l in open(UNPUNCT)]
    model, enc = load_run(ckpt)
    tests = {}
    for s, src, tgt in (("lit_para", "tok", "en"), ("lit_para", "en", "tok"), ("lit_sent", "tok", "en"),
                        ("tatoeba", "tok", "en")):
        rs = [r for r in rows if r["set"] == s]
        tests[f"{s}/{src}-{tgt}"] = (lambda rs=rs, src=src, tgt=tgt, s=s, **d: translate(
            model, enc, src, tgt, [r[src] for r in rs], batch_size=8 if s == "lit_para" else 48,
            max_new_tokens=900 if s == "lit_para" else 192, **d), [r[tgt] for r in rs])
    up_refs = [r["en"] for r in up]
    tests["unpunct/raw"] = (lambda **d: generate(model, enc, [window_example("tok", "en", [{"tok": r["tok"], "en": ""}],
                                                                             [], []) for r in up], False,
                                                 max_new_tokens=512, **d), up_refs)
    gold = [[unpunct(s) for line in r["tok_punct"].split("\n") for s in tok_sentences(line)] for r in up]
    tests["unpunct/oracle"] = (lambda **d: sequential(model, enc, gold, **d), up_refs)
    restored = None

    def split_run(**d):
        nonlocal restored
        if restored is None:  # punctuation restoration is greedy and shared by all configs
            restored = generate(model, enc, [punct_example([{"tok": r["tok"]}]) for r in up], True, max_new_tokens=512)
        sents = [[ln.strip() for ln in t.split("\n") if ln.strip()] or [r["tok"]] for t, r in zip(restored, up)]
        return sequential(model, enc, sents, **d)
    tests["unpunct/split"] = (split_run, up_refs)

    for cname, cfg in CONFIGS.items():
        for tname, (fn, refs) in tests.items():
            if (cname, tname) in done:
                continue
            hyps = fn(**cfg)
            m = metrics(hyps, refs)
            with open(out, "a") as f:
                f.write(json.dumps({"config": cname, "test": tname, **m,
                                    "samples": [{"ref": r, "hyp": h} for r, h in list(zip(refs, hyps))[:10]]},
                                   ensure_ascii=False) + "\n")
            print(cname, tname, m, flush=True)


if __name__ == "__main__":
    main()
