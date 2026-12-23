"""Back-check decoding: n candidates per input, each scored by how well it predicts the source.

  forward   mean log P(hyp | src) per target token   (what greedy/beam already optimize)
  reverse   mean log P(src | hyp) per source token   (does the output carry the source's content? an invented
            or dropped clause makes the source hard to predict back)
  rerank    pick argmax(forward + LAMBDA * reverse) among the candidates (noisy-channel reranking)
  confidence = reverse score of the chosen output; low = the app should mark the translation as uncertain

    .venv/bin/python rerank.py runs/v4c-0.5b-align/ckpt/step-04000
writes <ckpt>/eval_rerank.jsonl (one line per test and method, resumable) and <ckpt>/rerank_items.jsonl
(per item: candidates, scores, sentence chrF++) for the confidence analysis.
"""
import json
import os
import sys

import sacrebleu
import torch

import mt_data
from eval_mt import load_run

HERE = os.path.dirname(os.path.abspath(__file__))
TRUSTED = os.path.join(HERE, "cache", "trusted", "test_trusted.jsonl")
LAMBDA = 1.0
N = 4


@torch.no_grad()
def pair_nll(model, enc, src, tgt, srcs, tgts, budget=16000):
    """Mean per-token NLL of each tgts[i] given srcs[i] under the translate prompt (lower = more likely)."""
    pad = enc.tok.pad_token_id if enc.tok.pad_token_id is not None else enc.tok.eos_token_id
    exs = [mt_data.example(mt_data.translate_prompt(src, tgt), s, t, f"{src}-{tgt}", tp_user=src == "tok",
                           tp_assistant=tgt == "tok") for s, t in zip(srcs, tgts)]
    old, enc.max_len = enc.max_len, 4096
    encs = [enc.encode(e) for e in exs]
    enc.max_len = old
    out = [float("nan")] * len(exs)
    order = sorted((i for i, e in enumerate(encs) if e), key=lambda i: len(encs[i]["input_ids"]))
    b = 0
    while b < len(order):
        size = max(1, budget // len(encs[order[min(b + 7, len(order) - 1)]]["input_ids"]))
        idx = order[b:b + size]
        n = max(len(encs[i]["input_ids"]) for i in idx)
        ids = torch.full((len(idx), n), pad, dtype=torch.long)
        lab = torch.full((len(idx), n), -100, dtype=torch.long)
        att = torch.zeros((len(idx), n), dtype=torch.long)
        for k, i in enumerate(idx):
            L = len(encs[i]["input_ids"])
            ids[k, :L], lab[k, :L], att[k, :L] = torch.tensor(encs[i]["input_ids"]), torch.tensor(encs[i]["labels"]), 1
        ids, lab, att = ids.to(model.device), lab.to(model.device), att.to(model.device)
        hidden = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
        tgt_ids = lab[:, 1:]
        sel = tgt_ids != -100
        lp = torch.nn.functional.cross_entropy(model.lm_head(hidden[sel]).float(), tgt_ids[sel], reduction="none")
        tot = torch.zeros(len(idx), device=lp.device).index_add_(0, sel.nonzero()[:, 0], lp)
        for k, v in zip(idx, (tot / sel.sum(1).clamp(min=1)).tolist()):
            out[k] = v
        b += len(idx)
    return out


@torch.no_grad()
def candidates(model, enc, src, tgt, texts, n=N, batch_size=8, max_new_tokens=192):
    """n beam-search candidates per text (same prompt and token suppression as eval_mt.generate)."""
    tok = enc.tok
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prompt = mt_data.translate_prompt(src, tgt)
    exs = [{"prompt": prompt, "text": t, "tp_user": src == "tok"} for t in texts]
    prompts = [enc.prompt_ids(enc.user_text(e)) for e in exs]
    overhead = len(enc.prompt_ids(""))
    tp_only = enc.tp.tp_ids + [enc.tp.cart_open_id, enc.tp.cart_close_id]
    order = sorted(range(len(exs)), key=lambda i: len(prompts[i]))
    res = {}
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        L = max(len(prompts[i]) for i in idx)
        ids = torch.tensor([[pad] * (L - len(prompts[i])) + prompts[i] for i in idx], device=model.device)
        att = (ids != pad).long()
        for k, i in enumerate(idx):
            att[k, L - len(prompts[i]):] = 1
        cap = min(max_new_tokens, 3 * max(max(len(prompts[i]) for i in idx) - overhead, 8) + 24)
        gen = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=cap, num_beams=n,
                             num_return_sequences=n, do_sample=False, pad_token_id=pad, early_stopping=True,
                             suppress_tokens=None if tgt == "tok" else tp_only)
        gen = gen[:, L:].tolist()
        for k, i in enumerate(idx):
            cands = []
            for row in gen[k * n:(k + 1) * n]:
                stop = [j for j, t in enumerate(row) if t in enc.stop_ids]
                row = row[:stop[0]] if stop else row
                h = enc.decode_tok(row) if tgt == "tok" else tok.decode(row, skip_special_tokens=True).strip()
                if h and h not in cands:
                    cands.append(h)
            res[i] = cands or [""]
    return [res[i] for i in range(len(exs))]


def choose(model, enc, src, tgt, texts, cands):
    """Scores every candidate; returns per text a list of (cand, forward, reverse) and the reranked choice."""
    flat = [(i, c) for i, cs in enumerate(cands) for c in cs]
    fwd = pair_nll(model, enc, src, tgt, [texts[i] for i, _ in flat], [c for _, c in flat])
    rev = pair_nll(model, enc, tgt, src, [c for _, c in flat], [texts[i] for i, _ in flat])
    scored = [[] for _ in texts]
    for (i, c), f, r in zip(flat, fwd, rev):
        scored[i].append((c, -f, -r))
    pick = [max(s, key=lambda x: x[1] + LAMBDA * x[2]) for s in scored]
    return scored, pick


def main():
    ckpt = sys.argv[1]
    out = os.path.join(ckpt, "eval_rerank.jsonl")
    done = {(r["test"], r["method"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    rows = [json.loads(l) for l in open(TRUSTED)]
    model, enc = load_run(ckpt)
    from eval_mt import translate
    for s, src, tgt in (("lit_sent", "tok", "en"), ("verse", "tok", "en"), ("tatoeba", "tok", "en"),
                        ("lit_sent", "en", "tok"), ("tatoeba", "en", "tok")):
        test = f"{s}/{src}-{tgt}"
        if (test, "rerank") in done:
            continue
        rs = [r for r in rows if r["set"] == s]
        texts, refs = [r[src] for r in rs], [r[tgt] for r in rs]
        greedy = translate(model, enc, src, tgt, texts, batch_size=48)
        cands = candidates(model, enc, src, tgt, texts)
        scored, pick = choose(model, enc, src, tgt, texts, cands)
        beam = [s_[0][0] for s_ in scored]  # beam's own best (first returned)
        g_rev = pair_nll(model, enc, tgt, src, greedy, texts)
        with open(os.path.join(ckpt, "rerank_items.jsonl"), "a") as f:
            for r, g, gr, sc, p in zip(rs, greedy, g_rev, scored, pick):
                f.write(json.dumps({"test": test, "id": r["id"], "src": r[src], "ref": r[tgt], "greedy": g,
                                    "greedy_reverse": -gr, "cands": sc, "pick": p[0],
                                    "chrf_greedy": sacrebleu.sentence_chrf(g, [r[tgt]], word_order=2).score,
                                    "chrf_pick": sacrebleu.sentence_chrf(p[0], [r[tgt]], word_order=2).score},
                                   ensure_ascii=False) + "\n")
        for method, hyps in (("greedy", greedy), ("beam4", beam), ("rerank", [p[0] for p in pick])):
            m = {"test": test, "method": method, "n": len(refs),
                 "chrf++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
                 "len_ratio": round(sum(len(h.split()) for h in hyps) / max(1, sum(len(x.split()) for x in refs)), 3)}
            with open(out, "a") as f:
                f.write(json.dumps(m) + "\n")
            print(m, flush=True)


if __name__ == "__main__":
    main()
