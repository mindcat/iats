"""Several valid English readings of a toki pona sentence: sample, group, compare with the references.

For each held-out Tatoeba sentence with >= 2 English translations (cache/<data>/test_multiref.jsonl):
  greedy     one translation (what the app shows now)
  readings   N samples (temperature T), grouped: two outputs are one reading when chrF >= --same;
             readings ranked by how many samples fell into them
Coverage = share of an item's references that some shown reading matches (chrF >= --match), for the
top-1 / top-2 / top-3 readings, against greedy. Rows are appended per batch to <run>/readings.jsonl.

    uv run python readings.py runs/v2c-1.5b-align --data v3
"""

import argparse
import json
import os

import sacrebleu
import torch

from eval_mt import load_run

HERE = os.path.dirname(os.path.abspath(__file__))


def chrf(a, b):
    return sacrebleu.sentence_chrf(a, [b]).score / 100


def group(samples, same):
    groups = []  # [representative, count, members]
    for s in samples:
        for g in groups:
            if chrf(s, g[0]) >= same:
                g[1] += 1
                g[2].append(s)
                break
        else:
            groups.append([s, 1, [s]])
    return sorted(groups, key=lambda g: -g[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--data", default="v3")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--same", type=float, default=0.6, help="chrF at which two samples are one reading")
    ap.add_argument("--match", type=float, default=0.6, help="chrF at which a reading matches a reference")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    model, enc = load_run(args.run_dir)
    tok = enc.tok
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tp_only = enc.tp.tp_ids + [enc.tp.cart_open_id, enc.tp.cart_close_id]
    import mt_data
    rows = [json.loads(line) for line in open(os.path.join(HERE, "cache", args.data, "test_multiref.jsonl"))]
    out_path = os.path.join(args.run_dir, "readings.jsonl")
    done = {json.loads(line)["tok"] for line in open(out_path)} if os.path.exists(out_path) else set()
    todo = [r for r in rows if r["tok"] not in done]

    def decode(gen, n_prompt):
        res = []
        for row in gen[:, n_prompt:].tolist():
            stop = [k for k, t in enumerate(row) if t in enc.stop_ids]
            res.append(tok.decode(row[:stop[0]] if stop else row, skip_special_tokens=True).strip())
        return res

    for b in range(0, len(todo), args.batch):
        batch = todo[b:b + args.batch]
        prompts = [enc.prompt_ids(mt_data.translate_prompt("tok", "en").replace("{text}", enc.mark_lines(r["tok"])))
                   for r in batch]
        n = max(map(len, prompts))
        ids = torch.tensor([[pad] * (n - len(p)) + p for p in prompts], device=model.device)
        attn = torch.zeros_like(ids)
        for k, p in enumerate(prompts):
            attn[k, n - len(p):] = 1
        kw = dict(input_ids=ids, attention_mask=attn, max_new_tokens=64, pad_token_id=pad, suppress_tokens=tp_only)
        greedy = decode(model.generate(**kw, do_sample=False), n)
        sampled = decode(model.generate(**kw, do_sample=True, temperature=args.temperature, top_p=0.95,
                                        num_return_sequences=args.n), n)
        with open(out_path, "a") as f:
            for k, r in enumerate(batch):
                groups = group(sampled[k * args.n:(k + 1) * args.n], args.same)
                readings = [{"text": g[0], "share": g[1] / args.n} for g in groups]

                def cover(texts):
                    return sum(any(chrf(t, ref) >= args.match for t in texts) for ref in r["refs"]) / len(r["refs"])
                f.write(json.dumps({"tok": r["tok"], "refs": r["refs"], "greedy": greedy[k], "readings": readings,
                                    "cover_greedy": cover([greedy[k]]),
                                    **{f"cover_top{m}": cover([x["text"] for x in readings[:m]]) for m in (1, 2, 3)},
                                    "n_readings": len(readings)}, ensure_ascii=False) + "\n")
        print(f"{b + len(batch)}/{len(todo)}", flush=True)

    res = [json.loads(line) for line in open(out_path)]
    summary = {k: round(sum(r[k] for r in res) / len(res), 3)
               for k in ("cover_greedy", "cover_top1", "cover_top2", "cover_top3", "n_readings")}
    print(json.dumps({"n": len(res), **summary}))


if __name__ == "__main__":
    main()
