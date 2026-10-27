"""Back-translation of monolingual toki pona (agent_execution_plan_mt_v2.md, Phase F) -> cache/v2/bt.jsonl.

Each document is translated sentence by sentence with a v2 run, carrying its own last two
(tok, en) pairs as context, so pronouns and names stay consistent. A pair is kept when
  - round trip: en->tok of the synthetic English scores chrF >= --min-chrf against the original
  - the original toki pona parses (Huang & Joo grammar) and is 4-40 words
  - the English / toki pona length ratio is plausible
Rows use the aligned-literature format (document order kept) for build_v2-style windows; only
en->tok examples are made from them, so real toki pona is always the target.

    uv run python bt.py --run runs/v2-0.5b-align [--max-sents 40000]
"""

import argparse
import json
import os
import random
import sys

import sacrebleu

from build_v2 import window_example
from eval_mt import generate, load_run
from grammar import is_grammatical

HERE = os.path.dirname(os.path.abspath(__file__))
PARSED = os.path.join(HERE, "..", "tp-dataset", "literature", "parsed")
sys.path.insert(0, os.path.join(HERE, "..", "tp-dataset", "literature"))
from align import sentences  # noqa: E402

import mt_data  # noqa: E402


def documents(max_sents, rng):
    """[(source, work, [sentences])] from lipu tenpo, poki Lapo and monolingual literature."""
    docs = {}
    for name in ("liputenpo.tok.jsonl", "stories_mono.tok.jsonl"):
        for line in open(os.path.join(PARSED, name)):
            r = json.loads(line)
            docs.setdefault((r["source"], r["work"]), []).extend(sentences(r["text"], "tok"))
    for m in mt_data.load_jsonl("mono.jsonl"):
        if m["source"] == "poki_lapo" and m["n_words"] >= 4:
            docs.setdefault(("poki_lapo", m.get("doc", m["text"][:40])), []).extend(sentences(m["text"], "tok"))
    items = list(docs.items())
    rng.shuffle(items)
    out, n = [], 0
    for (source, work), sents in items:
        sents = [s for s in sents if 4 <= len(s.split()) <= 40]
        if not sents:
            continue
        out.append((source, work, sents))
        n += len(sents)
        if n >= max_sents:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-sents", type=int, default=40000)
    ap.add_argument("--min-chrf", type=float, default=40.0)
    ap.add_argument("--batch", type=int, default=96)
    args = ap.parse_args()
    rng = random.Random(0)
    model, encoder = load_run(args.run)
    docs = documents(args.max_sents, rng)
    print(f"{len(docs)} documents, {sum(len(d[2]) for d in docs)} sentences", flush=True)

    hyps = [[None] * len(s) for _, _, s in docs]
    for t in range(max(len(s) for _, _, s in docs)):
        idx = [d for d, (_, _, s) in enumerate(docs) if t < len(s)]
        exs = []
        for d in idx:
            sents = docs[d][2]
            ctx = [{"tok": sents[k], "en": hyps[d][k]} for k in range(max(0, t - 2), t)]
            exs.append(window_example("tok", "en", [{"tok": sents[t], "en": ""}], ctx, []))
        for d, h in zip(idx, generate(model, encoder, exs, False, batch_size=args.batch)):
            hyps[d][t] = h
        print(f"  position {t}: {len(idx)} sentences", flush=True)

    flat = [(d, k) for d, (_, _, s) in enumerate(docs) for k in range(len(s))]
    back = generate(model, encoder, [window_example("en", "tok", [{"en": hyps[d][k], "tok": ""}], [], [])
                                     for d, k in flat], True, batch_size=args.batch)
    rows, stats = [], {"total": len(flat), "chrf": 0, "grammar": 0, "ratio": 0}
    for (d, k), rt in zip(flat, back):
        source, work, sents = docs[d]
        tok, en = sents[k], hyps[d][k]
        chrf = sacrebleu.sentence_chrf(rt, [tok]).score
        ratio = len(en.split()) / max(1, len(tok.split()))
        if chrf < args.min_chrf:
            stats["chrf"] += 1
            continue
        if not 0.4 <= ratio <= 2.5:
            stats["ratio"] += 1
            continue
        if not is_grammatical(tok):
            stats["grammar"] += 1
            continue
        rows.append({"source": f"bt_{source}", "level": "sent", "work_tok": work, "work_en": work, "bead": k,
                     "tok": tok, "en": en, "sim": round(chrf / 100, 3), "roundtrip": rt})
    with open(os.path.join(HERE, "cache", "v2", "bt.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {len(rows)} of {len(flat)}; rejected {stats}")


if __name__ == "__main__":
    main()
