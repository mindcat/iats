"""Prior baselines (M2M-100, GPT-2 Alpaca) vs our runs on the same inputs, no context, no glossary:
  tatoeba_post2023   gold test sentences first seen on Tatoeba after 2023-05-02 (no baseline trained on them)
  lit                literature test sentences (cache/v3b/test_lit.jsonl), sentence by sentence
  unpunct            OCR-like unpunctuated multi-sentence passages, tok->en
Appends one JSON line per (model, test, direction) to runs/bench_baselines.jsonl; reruns skip done rows.

    .venv/bin/python bench_baselines.py
"""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

import eval_baselines as eb
from compare import CUTOFF, first_seen, norm
from eval_mt import load_run, score, test_pairs, translate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs", "bench_baselines.jsonl")
RUNS = {"v2c-1.5b": "runs/v2c-1.5b-align", "v3b-1.5b@4000": "runs/v3b-1.5b-align/ckpt/step-04000"}


def tests():
    first = first_seen()
    t = {}
    for src, tgt in (("tok", "en"), ("en", "tok")):
        srcs, refs = test_pairs(src, tgt)
        tok_side = srcs if src == "tok" else refs
        keep = [i for i, x in enumerate(tok_side) if first.get(norm(x), "0000") > CUTOFF]
        t["tatoeba_post2023", src] = ([srcs[i] for i in keep], [refs[i] for i in keep])
    lit = [json.loads(l) for l in open(os.path.join(HERE, "cache", "v3b", "test_lit.jsonl"))]
    t["lit", "tok"] = ([r["tok"] for r in lit], [r["en"] for r in lit])
    t["lit", "en"] = ([r["en"] for r in lit], [r["tok"] for r in lit])
    up = [json.loads(l) for l in open(os.path.join(HERE, "cache", "v3b", "test_unpunct.jsonl"))]
    t["unpunct", "tok"] = ([r["tok"] for r in up], [r["en"] for r in up])
    return t


def main():
    done = {(r["model"], r["test"], r["dir"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    T = tests()

    def bench(name, fn):
        for (test, src), (srcs, refs) in T.items():
            tgt = "en" if src == "tok" else "tok"
            if (name, test, f"{src}-{tgt}") in done:
                continue
            hyps = fn(srcs, src, tgt)
            m = score(hyps, refs, tgt)
            m["len_ratio"] = round(sum(len(h.split()) for h in hyps) / max(1, sum(len(r.split()) for r in refs)), 3)
            with open(OUT, "a") as f:
                f.write(json.dumps({"model": name, "test": test, "dir": f"{src}-{tgt}", **m,
                                    "samples": [{"src": s, "ref": r, "hyp": h} for s, r, h in
                                                list(zip(srcs, refs, hyps))[:30]]}, ensure_ascii=False) + "\n")
            print(name, test, f"{src}-{tgt}", m, flush=True)

    code = {"tok": "tl", "en": "en"}
    tok = AutoTokenizer.from_pretrained("facebook/m2m100_418M")
    model = AutoModelForSeq2SeqLM.from_pretrained("Jayyydyyy/m2m100_418m_tokipona").cuda().eval()
    bench("m2m100", lambda x, s, t: eb.translate(model, tok, x, code[s], code[t], batch_size=16))
    del model
    tok = AutoTokenizer.from_pretrained("vicgalle/gpt2-alpaca-gpt4")
    model = AutoModelForCausalLM.from_pretrained("adamthekiwi/toki-pona-gpt2-alpaca-best").cuda().eval()
    bench("gpt2-alpaca", lambda x, s, t: eb.translate_gpt2(model, tok, [" ".join(y.split()[:300]) for y in x], s, t,
                                                           batch_size=16))  # GPT-2 context is 1024 tokens
    del model
    for name, path in RUNS.items():
        torch.cuda.empty_cache()
        model, enc = load_run(path)
        bench(name, lambda x, s, t: translate(model, enc, s, t, x, batch_size=16, max_new_tokens=512))
        del model


if __name__ == "__main__":
    main()
