"""v2 evaluation (agent_execution_plan_mt_v2.md, Phase G) -> <run>/eval_v2.json.

  tatoeba        gold Tatoeba test split (v1 continuity), both directions
  lit            held-out literature works (cache/v2/test_lit.jsonl), sentence beads:
                   plain   no context, no names (what v1 can do)
                   ctx     two previous beads (reference translations) as context
                   ctx+nm  context + the work's name table
  names          templated sentences with fresh people (not in names/synth_names.json):
                   tok->en without glossary: the toki pona name must be copied, no stock name
                   tok->en / en->tok with glossary: the glossary form must appear verbatim
  stock_names    rate of Tom / Mary / John / ... in tok->en output when neither side has them
  sense          held-out lipu Kemeka keywords: en->tok must use the dictionary's word(s) for the
                 sense (bold in the example), plus chrF both ways

    uv run python eval_v2.py runs/v2-0.5b-align [--limit 300]
"""

import argparse
import json
import os
import random
import re
import sys

import sacrebleu

import mt_data
from build_v2 import name_templates, window_example
from eval_mt import generate, load_run, score, test_pairs, translate

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = os.path.join(HERE, "..", "tp-dataset", "names")
STOCK = re.compile(r"\b(?:Tom|Mary|John|Alice|Bob|Jack|Mike|Ken|Tony|Betty|Lucy)\b")


def lit_examples(rows, src, tgt, mode):
    out = []
    for r in rows:
        ctx = r["ctx"] if mode != "plain" else []
        names = [tuple(n) for n in r["names"]] if mode == "ctx+nm" else []
        out.append(window_example(src, tgt, [{"tok": r["tok"], "en": r["en"]}], ctx, names))
    return out


def fresh_people(n, rng):
    sys.path.insert(0, NAMES)
    import tokiponize
    used = json.load(open(os.path.join(NAMES, "synth_names.json")))
    used = set(used["given"]) | set(used["surname"])
    pool = [w.strip() for w in open(os.path.join(NAMES, "raw", "first_names_all.txt"), errors="ignore")]
    pool = [w for w in pool if re.fullmatch(r"[A-Z][a-z]{3,9}", w) and w not in used]
    w = tokiponize.load_weights()
    out = []
    for name in rng.sample(pool, n * 2):
        r = tokiponize.ranked(name, w)
        if r:
            out.append((name, r[0][0]))
        if len(out) == n:
            break
    return out


def names_suite(model, encoder, rng, n=150):
    jan_t = [(tp, et) for cat, tp, et in name_templates() if cat == "jan"]
    people = fresh_people(n, rng)
    items = []
    for en_name, tok_name in people:
        tp, et = rng.choice(jan_t)
        items.append((tp.replace("{name}", f"jan {tok_name}"), et.replace("{name}", en_name), en_name, tok_name))
    res = {}
    # tok->en, no glossary: copy-through
    hyps = generate(model, encoder, [window_example("tok", "en", [{"tok": t, "en": e}], [], []) for t, e, _, _ in items], False)
    res["tok-en/no_glossary/copied"] = sum(tn in h for h, (_, _, _, tn) in zip(hyps, items)) / len(items)
    res["tok-en/no_glossary/stock_name"] = sum(bool(STOCK.search(h)) for h in hyps) / len(items)
    samples = [{"src": t, "hyp": h} for (t, _, _, _), h in zip(items[:8], hyps)]
    # tok->en with glossary
    exs = [window_example("tok", "en", [{"tok": t, "en": e}], [], [(en, f"jan {tn}")]) for t, e, en, tn in items]
    hyps = generate(model, encoder, exs, False)
    res["tok-en/glossary/exact"] = sum(en in h for h, (_, _, en, _) in zip(hyps, items)) / len(items)
    # en->tok with glossary / without
    exs = [window_example("en", "tok", [{"tok": t, "en": e}], [], [(en, f"jan {tn}")]) for t, e, en, tn in items]
    hyps = generate(model, encoder, exs, True)
    res["en-tok/glossary/exact"] = sum(f"jan {tn}" in h for h, (_, _, _, tn) in zip(hyps, items)) / len(items)
    hyps = generate(model, encoder, [window_example("en", "tok", [{"tok": t, "en": e}], [], []) for t, e, _, _ in items], True)
    res["en-tok/no_glossary/rule_top1"] = sum(f"jan {tn}" in h for h, (_, _, _, tn) in zip(hyps, items)) / len(items)
    res["en-tok/no_glossary/has_name"] = sum(bool(re.search(r"jan [A-Z]", h)) for h in hyps) / len(items)
    samples += [{"src": e, "hyp": h, "rule": f"jan {tn}"} for (_, e, _, tn), h in zip(items[:8], hyps)]
    return {k: round(v, 3) for k, v in res.items()}, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", default="", help="comma list of suites to skip")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))
    rng = random.Random(0)
    model, encoder = load_run(args.run_dir)
    report, samples = {}, {}

    if "tatoeba" not in skip:
        for src, tgt in (("tok", "en"), ("en", "tok")):
            srcs, refs = test_pairs(src, tgt)
            if args.limit:
                srcs, refs = srcs[:args.limit], refs[:args.limit]
            hyps = translate(model, encoder, src, tgt, srcs)
            report[f"tatoeba/{src}-{tgt}"] = score(hyps, refs, tgt)
            print(f"tatoeba/{src}-{tgt}", report[f"tatoeba/{src}-{tgt}"], flush=True)

    rows = [json.loads(line) for line in open(os.path.join(HERE, "cache", "v2", "test_lit.jsonl"))]
    if args.limit:
        rows = rng.sample(rows, min(args.limit, len(rows)))
    if "lit" not in skip:
        for mode in ("plain", "ctx", "ctx+nm"):
            for src, tgt in (("tok", "en"), ("en", "tok")):
                hyps = generate(model, encoder, lit_examples(rows, src, tgt, mode), tgt == "tok")
                refs = [r[tgt] for r in rows]
                key = f"lit/{mode}/{src}-{tgt}"
                report[key] = score(hyps, refs, tgt)
                if tgt == "en":
                    bad = [h for h, r in zip(hyps, rows) if STOCK.search(h) and not STOCK.search(r["en"])]
                    report[key]["stock_name_rate"] = round(len(bad) / len(rows), 4)
                samples[key] = [{"src": r[src], "ref": r[tgt], "hyp": h} for r, h in list(zip(rows, hyps))[:25]]
                print(key, report[key], flush=True)
        # per-source breakdown for the plain tok->en setting
        hyps = generate(model, encoder, lit_examples(rows, "tok", "en", "ctx"), False)
        for source in sorted({r["source"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["source"] == source]
            report[f"lit/ctx/tok-en/{source}"] = score([hyps[i] for i in idx], [rows[i]["en"] for i in idx], "en")
    sense_path = os.path.join(HERE, "cache", "v2", "test_sense.jsonl")
    if "sense" not in skip and os.path.exists(sense_path):
        srows = [json.loads(line) for line in open(sense_path)]
        hyps = translate(model, encoder, "en", "tok", [r["en"] for r in srows])
        hit = [all(k.lower() in h.lower() for k in r["key_tok"]) for r, h in zip(srows, hyps) if r["key_tok"]]
        report["sense/en-tok"] = {**score(hyps, [r["tok"] for r in srows], "tok"),
                                  "sense_word_hit": round(sum(hit) / max(1, len(hit)), 4)}
        hyps_en = translate(model, encoder, "tok", "en", [r["tok"] for r in srows])
        report["sense/tok-en"] = score(hyps_en, [r["en"] for r in srows], "en")
        samples["sense"] = [{"en": r["en"], "ref": r["tok"], "hyp": h, "key": r["key_tok"]}
                            for r, h in list(zip(srows, hyps))[:25]]
        print("sense", report["sense/en-tok"], report["sense/tok-en"], flush=True)
    if "names" not in skip:
        report["names"], samples["names"] = names_suite(model, encoder, rng)
        print("names", report["names"], flush=True)

    with open(os.path.join(args.run_dir, "eval_v2.json"), "w") as f:
        json.dump({"metrics": report, "samples": samples}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
