"""Pick a checkpoint by translation quality on dev, not by dev loss.

Dev loss keeps rising after the first epoch while translations often keep improving (the model
gets more confident, not worse), so every <run>/ckpt/step-N (train_mt.py) is decoded greedily on
the run's dev set and scored with chrF++ per direction, plus the share of outputs that hit the
length cap (runaway / repetition) and the length ratio. Test sets are never used here.

One JSON line per checkpoint is appended to <run>/ckpt_eval.jsonl as soon as it is scored;
checkpoints already there are skipped, so the script can be re-run while training continues.

    uv run python ckpt_eval.py runs/v3b-1.5b-align [--n 400]
"""

import argparse
import glob
import json
import os
import random

import sacrebleu
import torch

from eval_mt import generate, load_run

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--n", type=int, default=400, help="dev examples per direction")
    args = ap.parse_args()
    with open(os.path.join(args.run_dir, "run.json")) as f:
        data = json.load(f)["args"]["data"]
    dev = [json.loads(line) for line in open(os.path.join(HERE, "cache", data, "dev.jsonl"))]
    rng = random.Random(0)
    sets = {}
    for d in ("tok-en", "en-tok"):
        rows = [r for r in dev if r["task"].startswith(d)]
        sets[d] = rng.sample(rows, min(args.n, len(rows)))
    out = os.path.join(args.run_dir, "ckpt_eval.jsonl")
    done = {json.loads(line)["ckpt"] for line in open(out)} if os.path.exists(out) else set()
    for ckpt in sorted(glob.glob(os.path.join(args.run_dir, "ckpt", "step-*"))):
        name = os.path.basename(ckpt)
        if name in done or not os.path.exists(os.path.join(ckpt, "run.json")):
            continue
        model, encoder = load_run(ckpt)
        with open(os.path.join(ckpt, "run.json")) as f:
            meta = json.load(f)
        rec = {"ckpt": name, "step": meta.get("partial_step"), "dev_loss": meta.get("dev_loss"),
               "dev_acc": meta.get("dev_acc")}
        for d, rows in sets.items():
            hyps = generate(model, encoder, rows, d == "en-tok", max_new_tokens=384)
            refs = [r["assistant"] for r in rows]
            rec[f"{d}/chrf++"] = round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2)
            rec[f"{d}/len_ratio"] = round(sum(len(h.split()) for h in hyps) / sum(len(r.split()) for r in refs), 3)
            rec[f"{d}/runaway"] = round(sum(len(h.split()) > 2 * len(r.split()) + 10 for h, r in zip(hyps, refs))
                                        / len(hyps), 4)
        rec["mean_chrf++"] = round((rec["tok-en/chrf++"] + rec["en-tok/chrf++"]) / 2, 2)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(rec, flush=True)
        del model
        torch.cuda.empty_cache()
    rows = [json.loads(line) for line in open(out)] if os.path.exists(out) else []
    if rows:
        best = max(rows, key=lambda r: r["mean_chrf++"])
        print("best by dev chrF++:", best["ckpt"], best["mean_chrf++"])


if __name__ == "__main__":
    main()
