"""Prior models (M2M-100, GPT-2 Alpaca) vs ours on the trusted set's sentence-level sets and the names probe.
  tatoeba_post2023  trusted Tatoeba items first seen after 2023-05-02 (no baseline trained on them)
  lit_sent          trusted literature sentences
  probe             the 15+15 names / numbers / gender probe sentences (outputs only, no reference)
Appends to runs/bench_trusted.jsonl, skipping (model, test, dir) already there.

    .venv/bin/python bench_trusted.py
"""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

import eval_baselines as eb
from eval_mt import load_run, score, translate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs", "bench_trusted.jsonl")
TRUSTED = os.path.join(HERE, "cache", "trusted", "test_trusted.jsonl")
RUNS = {"v3b-1.5b@4000": "runs/v3b-1.5b-align/ckpt/step-04000", "v4c-0.5b@4000": "runs/v4c-0.5b-align/ckpt/step-04000"}
PROBE_TOK = ["jan Sopija li tawa ma Kanata.", "mi tan ma tomo Pali.", "jan Mawijo li toki e toki Inli.",
             "ma Nijon li suli ala.", "jan Lisa en jan Tomasi li lon ma tomo Lonton.", "mi wile tawa ma Mesiko.",
             "ma tomo Towano li lon ma Kanata.", "jan Kiwakon li jan pona mi.", "mi jo e soweli tu.",
             "jan luka luka tu li kama.", "mama mama mi li pona.", "jan lili li pilin pona.", "ona li tawa tomo.",
             "jan sona li toki tawa jan lili.", "jan pona mi li kama tan ma Sonko."]
PROBE_EN = ["Sophia went to Canada.", "I am from Paris.", "Mario speaks English.", "Japan is not big.",
            "Lisa and Thomas are in London.", "I want to go to Mexico.", "Toronto is in Canada.",
            "My name is Gregory.", "Berlin is the capital of Germany.", "Priyanka lives in Mumbai.",
            "I have 3 cats.", "Twenty people came.", "My grandfather is kind.", "She is a doctor.",
            "Olusegun visited Nigeria and Kenya."]


def tests():
    rows = [json.loads(l) for l in open(TRUSTED)]
    t = {}
    for name, sel in (("tatoeba_post2023", lambda r: r["set"] == "tatoeba" and r.get("post2023")),
                      ("lit_sent", lambda r: r["set"] == "lit_sent")):
        rs = [r for r in rows if sel(r)]
        t[name, "tok"] = ([r["tok"] for r in rs], [r["en"] for r in rs])
        t[name, "en"] = ([r["en"] for r in rs], [r["tok"] for r in rs])
    t["probe", "tok"] = (PROBE_TOK, None)
    t["probe", "en"] = (PROBE_EN, None)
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
            m = score(hyps, refs, tgt) if refs else {}
            row = {"model": name, "test": test, "dir": f"{src}-{tgt}", **m,
                   "outputs" if not refs else "samples": [{"src": s, "hyp": h, **({"ref": r} if refs else {})}
                                                          for s, h, r in zip(srcs, hyps, refs or [None] * len(srcs))
                                                          ][:None if not refs else 20]}
            with open(OUT, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(name, test, f"{src}-{tgt}", m, flush=True)

    code = {"tok": "tl", "en": "en"}
    tok = AutoTokenizer.from_pretrained("facebook/m2m100_418M")
    model = AutoModelForSeq2SeqLM.from_pretrained("Jayyydyyy/m2m100_418m_tokipona").cuda().eval()
    bench("m2m100", lambda x, s, t: eb.translate(model, tok, x, code[s], code[t], batch_size=16))
    del model
    tok = AutoTokenizer.from_pretrained("vicgalle/gpt2-alpaca-gpt4")
    model = AutoModelForCausalLM.from_pretrained("adamthekiwi/toki-pona-gpt2-alpaca-best").cuda().eval()
    bench("gpt2-alpaca", lambda x, s, t: eb.translate_gpt2(model, tok, [" ".join(y.split()[:300]) for y in x], s, t,
                                                           batch_size=16))
    del model
    for name, path in RUNS.items():
        torch.cuda.empty_cache()
        model, enc = load_run(path)
        bench(name, lambda x, s, t: translate(model, enc, s, t, x, batch_size=16, max_new_tokens=256))
        del model


if __name__ == "__main__":
    main()
