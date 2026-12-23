"""Quality scores for every training/test pair, without changing any data.

Rows: literature/aligned/*.jsonl (sentence beads) and corpus/parallel.jsonl (all splits).
Signals per row, written to cache/pair_scores/<stage>.jsonl, resumable chunk by chunk:
  nll  per-token NLL of en given tok and of tok given en, under a translation model
       (dual conditional cross-entropy, Junczys-Dowmunt 2018). Two scorers:
         v1   runs/qwen2.5-1.5b              never trained on literature
         v3b  runs/v3b-1.5b-align@4000       trained on all of it (memorization makes it lenient)
  labse  cosine of NetherQuartz/LaBSE-tokipona embeddings (an independent cross-lingual embedder)
  cheap  length ratio, names/numbers present on one side only (computed at report time)

    uv run --project . --with sentence-transformers python score_pairs.py [stage ...]
    stages: rows labse nll-v1 nll-v3b
"""
import glob
import hashlib
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LIT = os.path.join(HERE, "..", "tp-dataset", "literature", "aligned")
OUT = os.path.join(HERE, "cache", "pair_scores")
SCORERS = {"v1": "runs/qwen2.5-1.5b", "v3b": "runs/v3b-1.5b-align/ckpt/step-04000"}
CHUNK = 4096


def rid(r):
    return hashlib.sha1(f"{r['source']}\t{r['tok']}\t{r['en']}".encode()).hexdigest()[:16]


def build_rows():
    rows, seen = [], set()
    for f in sorted(glob.glob(os.path.join(LIT, "*.jsonl"))):
        if f.endswith("_gloss.jsonl"):
            continue
        for line in open(f):
            r = json.loads(line)
            if r.get("level", "sent") != "sent" or not r.get("tok") or not r.get("en"):
                continue
            row = {"kind": "lit", "source": r["source"], "work": r.get("work_tok"), "bead": r.get("bead"),
                   "align_sim": r.get("sim"), "tok": r["tok"], "en": r["en"]}
            row["id"] = rid(row)
            if row["id"] not in seen:
                seen.add(row["id"])
                rows.append(row)
    import mt_data
    for r in mt_data.load_jsonl("parallel.jsonl"):
        if not r.get("en"):
            continue
        row = {"kind": "par", "source": r["source"], "split": r["split"], "en_quality": r["en_quality"],
               "tok": r["tok"], "en": r["en"]}
        row["id"] = rid(row)
        if row["id"] not in seen:
            seen.add(row["id"])
            rows.append(row)
    with open(os.path.join(OUT, "rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("rows", len(rows), flush=True)


def load_rows():
    return [json.loads(l) for l in open(os.path.join(OUT, "rows.jsonl"))]


def done_ids(path):
    return {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()


def labse(rows):
    from sentence_transformers import SentenceTransformer
    path = os.path.join(OUT, "labse.jsonl")
    done = done_ids(path)
    todo = [r for r in rows if r["id"] not in done]
    model = SentenceTransformer("NetherQuartz/LaBSE-tokipona", device="cuda")
    for c in range(0, len(todo), CHUNK):
        part = todo[c:c + CHUNK]
        a = model.encode([r["tok"] for r in part], batch_size=128, normalize_embeddings=True, convert_to_tensor=True)
        b = model.encode([r["en"] for r in part], batch_size=128, normalize_embeddings=True, convert_to_tensor=True)
        sims = (a * b).sum(-1).tolist()
        with open(path, "a") as f:
            for r, s in zip(part, sims):
                f.write(json.dumps({"id": r["id"], "labse": round(s, 4)}) + "\n")
        print("labse", c + len(part), "/", len(todo), flush=True)


@torch.no_grad()
def nll(rows, name):
    import mt_data
    from eval_mt import load_run
    path = os.path.join(OUT, f"nll-{name}.jsonl")
    done = done_ids(path)
    todo = [r for r in rows if r["id"] not in done]
    model, enc = load_run(os.path.join(HERE, SCORERS[name]))
    enc.max_len = 1024
    pad = enc.tok.pad_token_id if enc.tok.pad_token_id is not None else enc.tok.eos_token_id

    def score(exs):
        encs = [enc.encode(e) for e in exs]
        out = [None] * len(exs)
        order = sorted((i for i, e in enumerate(encs) if e), key=lambda i: len(encs[i]["input_ids"]))
        b = 0
        while b < len(order):
            n = len(encs[order[b]]["input_ids"])
            size = max(1, 16000 // max(n, 1))
            idx = order[b:b + size]
            n = max(len(encs[i]["input_ids"]) for i in idx)
            ids = torch.full((len(idx), n), pad, dtype=torch.long)
            lab = torch.full((len(idx), n), -100, dtype=torch.long)
            att = torch.zeros((len(idx), n), dtype=torch.long)
            for k, i in enumerate(idx):
                L = len(encs[i]["input_ids"])
                ids[k, :L] = torch.tensor(encs[i]["input_ids"])
                lab[k, :L] = torch.tensor(encs[i]["labels"])
                att[k, :L] = 1
            ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
            # full-vocab logits for every position don't fit; project only the target positions
            hidden = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            sel = tgt != -100
            lp = torch.nn.functional.cross_entropy(model.lm_head(hidden[sel]).float(), tgt[sel], reduction="none")
            row_of = sel.nonzero()[:, 0]
            tot = torch.zeros(len(idx), device=lp.device).index_add_(0, row_of, lp)
            per = (tot / sel.sum(1).clamp(min=1)).tolist()
            for k, i in enumerate(idx):
                out[i] = round(per[k], 4)
            b += len(idx)
        return out

    for c in range(0, len(todo), CHUNK):
        part = todo[c:c + CHUNK]
        te = score([mt_data.example(mt_data.translate_prompt("tok", "en"), r["tok"], r["en"], "tok-en",
                                    tp_user=True) for r in part])
        et = score([mt_data.example(mt_data.translate_prompt("en", "tok"), r["en"], r["tok"], "en-tok",
                                    tp_assistant=True) for r in part])
        with open(path, "a") as f:
            for r, a, b in zip(part, te, et):
                f.write(json.dumps({"id": r["id"], "en_given_tok": a, "tok_given_en": b}) + "\n")
        print(f"nll-{name}", c + len(part), "/", len(todo), flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    os.makedirs(OUT, exist_ok=True)
    stages = sys.argv[1:] or ["rows", "labse", "nll-v1", "nll-v3b"]
    if "rows" in stages or not os.path.exists(os.path.join(OUT, "rows.jsonl")):
        build_rows()
    rows = load_rows()
    for s in stages:
        if s == "labse":
            labse(rows)
        elif s.startswith("nll-"):
            nll(rows, s[4:])


if __name__ == "__main__":
    main()
