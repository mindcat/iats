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
  unpunct        held-out passages of 3-8 sentences as sitelen pona OCR gives them (no punctuation,
                 one run-on line), tok->en against the joined references:
                   raw     the whole passage in one go (what the app does now)
                   split   the model restores punctuation (tok-punct task, v3b), then translates
                           sentence by sentence with its own last two sentences as context
                   oracle  the same with the true sentence boundaries (upper bound for split)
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
from build_v2 import name_templates, punct_example, tok_sentences, unpunct, window_example
from eval_mt import generate, grammatical_rate, load_run, score, test_pairs, translate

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


PLACE_TYPES = ("COUNTRY", "CONTINENT", "LANG")


def names2_suite(model, encoder, rows):
    """Held-out generated name sentences (build_v2 --v3c test_names.jsonl): people and cities in these
    rows never occur in training. Per name, does the output carry the right form?
      en-tok  person_rule   synthetic person, the tokiponize spelling (jan + name)
              person_real   real person, the community form;  city: ma tomo + community form
              place         country / continent / language: the sona pona name
      tok-en  person_copied no glossary: the toki pona name kept as written (not anglicized)
              place_en      country / continent / language in English
      glossary/exact        with a Names: glossary, every person's form, both directions"""
    res, samples = {}, {}
    win = lambda r, en: [{"tok": t, "en": e} for t, e in zip(r["tok"], en)]

    def rate(hyps, pick, form):
        hit = [form(n) in h for r, h in zip(rows, hyps) for n in r["names"] if pick(n)]
        return round(sum(hit) / max(1, len(hit)), 3), len(hit)

    for gl in (False, True):
        g = lambda r: [(n["en"], n["tok"]) for n in r["names"] if n["type"] == "PERSON"] if gl else []
        tag = "glossary" if gl else "no_glossary"
        hyps = generate(model, encoder, [window_example("en", "tok", win(r, r["en"]), [], g(r)) for r in rows], True)
        if gl:
            res[f"en-tok/{tag}/person_exact"] = rate(hyps, lambda n: n["type"] == "PERSON", lambda n: n["tok"])
        else:
            res[f"en-tok/{tag}/person_rule"] = rate(hyps, lambda n: n.get("kind") == "synth", lambda n: n["tok"])
            res[f"en-tok/{tag}/person_real"] = rate(hyps, lambda n: n.get("kind") == "real", lambda n: n["tok"])
            res[f"en-tok/{tag}/city"] = rate(hyps, lambda n: n["type"] == "CITY", lambda n: n["tok"])
            res[f"en-tok/{tag}/place"] = rate(hyps, lambda n: n["type"] in PLACE_TYPES, lambda n: n["tok"])
            res[f"en-tok/{tag}/chrf++"] = score(hyps, ["\n".join(r["tok"]) for r in rows], "tok")["chrf++"]
            samples["en-tok"] = [{"src": r["en"], "hyp": h, "ref": r["tok"]} for r, h in zip(rows[:12], hyps)]
        exs = [window_example("tok", "en", win(r, r["en"] if gl else r["en_copy"]), [], g(r)) for r in rows]
        hyps = generate(model, encoder, exs, False)
        if gl:
            res[f"tok-en/{tag}/person_exact"] = rate(hyps, lambda n: n["type"] == "PERSON", lambda n: n["en"])
        else:
            res[f"tok-en/{tag}/person_copied"] = rate(hyps, lambda n: n["type"] == "PERSON", lambda n: n["tok"][4:])
            res[f"tok-en/{tag}/place_en"] = rate(hyps, lambda n: n["type"] in PLACE_TYPES, lambda n: n["en"])
            res[f"tok-en/{tag}/chrf++"] = score(hyps, ["\n".join(r["en_copy"]) for r in rows], "en")["chrf++"]
            samples["tok-en"] = [{"src": r["tok"], "hyp": h, "ref": r["en_copy"]} for r, h in zip(rows[:12], hyps)]
    return {k: v[0] if isinstance(v, tuple) else v for k, v in res.items()} | \
        {"n_names": {k: v[1] for k, v in res.items() if isinstance(v, tuple)}}, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", default="", help="comma list of suites to skip")
    ap.add_argument("--data", default="v2", help="cache/<data>/ test files (v3 adds discord and multiref)")
    ap.add_argument("--out", default="eval_v2.json")
    args = ap.parse_args()
    data_dir = os.path.join(HERE, "cache", args.data)
    skip = set(filter(None, args.skip.split(",")))
    rng = random.Random(0)
    model, encoder = load_run(args.run_dir)
    report, samples = {}, {}

    def flush():  # results so far, after every suite
        with open(os.path.join(args.run_dir, args.out), "w") as f:
            json.dump({"metrics": report, "samples": samples, "data": args.data}, f, ensure_ascii=False, indent=1)

    if "tatoeba" not in skip:
        for src, tgt in (("tok", "en"), ("en", "tok")):
            srcs, refs = test_pairs(src, tgt)
            if args.limit:
                srcs, refs = srcs[:args.limit], refs[:args.limit]
            hyps = translate(model, encoder, src, tgt, srcs)
            report[f"tatoeba/{src}-{tgt}"] = score(hyps, refs, tgt)
            print(f"tatoeba/{src}-{tgt}", report[f"tatoeba/{src}-{tgt}"], flush=True)
            flush()

    rows = [json.loads(line) for line in open(os.path.join(data_dir, "test_lit.jsonl"))]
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
                flush()
        # per-source breakdown for the plain tok->en setting
        hyps = generate(model, encoder, lit_examples(rows, "tok", "en", "ctx"), False)
        for source in sorted({r["source"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["source"] == source]
            report[f"lit/ctx/tok-en/{source}"] = score([hyps[i] for i in idx], [rows[i]["en"] for i in idx], "en")
    sense_path = os.path.join(data_dir, "test_sense.jsonl")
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
        flush()
    if "names" not in skip:
        report["names"], samples["names"] = names_suite(model, encoder, rng)
        print("names", report["names"], flush=True)

    nm2_path = os.path.join(data_dir, "test_names.jsonl")
    if "names2" not in skip and os.path.exists(nm2_path):
        rows = [json.loads(line) for line in open(nm2_path)]
        report["names2"], samples["names2"] = names2_suite(model, encoder, rows)
        print("names2", report["names2"], flush=True)
        flush()

    disc_path = os.path.join(data_dir, "test_discord.jsonl")
    if "discord" not in skip and os.path.exists(disc_path):
        drows = [json.loads(line) for line in open(disc_path)]
        hyps = translate(model, encoder, "en", "tok", [r["en"] for r in drows])
        report["discord/en-tok"] = multiref_score(hyps, [r["refs"] for r in drows], "tok")
        pairs = [(t, r["en"]) for r in drows for t in r["refs"]]
        hyps_en = translate(model, encoder, "tok", "en", [t for t, _ in pairs])
        report["discord/tok-en"] = score(hyps_en, [e for _, e in pairs], "en")
        samples["discord"] = [{"en": r["en"], "hyp": h, "refs": r["refs"][:5]} for r, h in zip(drows, hyps)]
        print("discord", report["discord/en-tok"], report["discord/tok-en"], flush=True)
        flush()
    up_path = os.path.join(data_dir, "test_unpunct.jsonl")
    if "unpunct" not in skip and os.path.exists(up_path):
        urows = [json.loads(line) for line in open(up_path)]
        if args.limit:
            urows = urows[:args.limit]
        with open(os.path.join(args.run_dir, "run.json")) as f:
            # every build from v3b on has the tok-punct task (the old check matched only "v3b")
            punct_trained = bool(re.match(r"v3[b-z]|v[4-9]", json.load(f)["args"].get("data") or ""))
        report.update(unpunct_suite(model, encoder, urows, samples, punct_trained))
        flush()
    num_path = os.path.join(data_dir, "test_numbers.jsonl")
    if "numbers" not in skip and os.path.exists(num_path):
        report.update(numbers_suite(model, encoder, [json.loads(line) for line in open(num_path)], samples))
        flush()
    mr_path = os.path.join(data_dir, "test_multiref.jsonl")
    if "multiref" not in skip and os.path.exists(mr_path):
        mrows = [json.loads(line) for line in open(mr_path)]
        hyps = translate(model, encoder, "tok", "en", [r["tok"] for r in mrows])
        report["multiref/tok-en"] = multiref_score(hyps, [r["refs"] for r in mrows], "en")
        samples["multiref"] = [{"tok": r["tok"], "hyp": h, "refs": r["refs"]} for r, h in list(zip(mrows, hyps))[:40]]
        print("multiref", report["multiref/tok-en"], flush=True)
    flush()


EN_UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                        "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
EN_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
EN_ORD = {"first": 1, "second": 2, "third": 3, "fifth": 5, "eighth": 8, "ninth": 9, "twelfth": 12}
TP_NUM = {"ale": 100, "ali": 100, "mute": 20, "luka": 5, "tu": 2, "wan": 1}


def en_numbers(s):
    """Every number in an English sentence: digits, number words ("twenty-one"), ordinals ("ninth", "21st")."""
    out, cur = [], None
    for w in re.findall(r"\d+|[a-z]+", s.lower().replace("-", " ")):
        if w.isdigit():
            out.append(int(w)); cur = None
            continue
        w = EN_ORD.get(w, w)
        if isinstance(w, int):
            out.append((cur or 0) + w if cur and cur % 10 == 0 else w); cur = None
            continue
        if w.endswith("ieth") and w[:-4] + "y" in EN_TENS:  # twentieth
            w = w[:-4] + "y"
        elif w.endswith("th") and w[:-2] in EN_UNITS:  # sixth, seventeenth
            w = w[:-2]
        if w == "hundred" and cur:
            cur *= 100
        elif w in EN_TENS:
            if cur is not None:
                out.append(cur)
            cur = EN_TENS[w]
        elif w in EN_UNITS:
            cur = (cur or 0) + EN_UNITS[w] if cur and cur % 10 == 0 else EN_UNITS[w]
            if cur < 20 or cur % 10:
                out.append(cur); cur = None
        elif cur is not None:
            out.append(cur); cur = None
    if cur is not None:
        out.append(cur)
    return out


def tp_numbers(s):
    """Numbers in toki pona: digits, and runs of number words after "nanpa" or a noun (nasin nanpa pona).
    A lone "mute"/"ale" is "many"/"all", not 20/100, so it is not counted."""
    out = []
    for m in re.finditer(r"\d+|(?:\b(?:ale|ali|mute|luka|tu|wan)\b\s*)+", s):
        run = m.group(0).strip()
        if run.isdigit():
            out.append(int(run))
        elif run not in ("mute", "ale", "ali") or s[:m.start()].rstrip().endswith("nanpa"):  # nanpa mute = 20th
            out.append(sum(TP_NUM[w] for w in run.split()))
    return out


def numbers_suite(model, encoder, rows, samples):
    """test_numbers.jsonl (tp-dataset/numbers): chrF++ and number accuracy (the output has the right number)
    per direction, each direction only on rows generated for it."""
    report = {}
    for src, tgt in (("tok", "en"), ("en", "tok")):
        rs = [r for r in rows if r["dir"] in ("both", f"{src}-{tgt}")]
        hyps = translate(model, encoder, src, tgt, [r[src] for r in rs])
        find = en_numbers if tgt == "en" else tp_numbers
        # n == 0: a vague amount ("many", "all the" / mute, ale): right when the output has no number at all
        ok = [(r["n"] in find(h) or (r["n"] == 1 and tgt == "en" and re.search(r"\b(a|an)\b", h, re.I) is not None))
              if r["n"] else not find(h) for r, h in zip(rs, hyps)]
        by_kind = {}
        for k in sorted({r["kind"] for r in rs}):
            idx = [i for i, r in enumerate(rs) if r["kind"] == k]
            by_kind[k] = round(sum(ok[i] for i in idx) / len(idx), 4)
        report[f"numbers/{src}-{tgt}"] = {**score(hyps, [r[tgt] for r in rs], tgt),
                                          "number_acc": round(sum(ok) / len(ok), 4), "by_kind": by_kind}
        samples[f"numbers/{src}-{tgt}"] = [{"src": r[src], "ref": r[tgt], "hyp": h, "ok": o}
                                           for r, h, o in list(zip(rs, hyps, ok))[:30]]
        print(f"numbers/{src}-{tgt}", report[f"numbers/{src}-{tgt}"], flush=True)
    return report


def sequential(model, encoder, passages, **decode):
    """passages: lists of toki pona sentences. Each sentence is translated with the passage's two
    previous sentences and their translations (the model's own) as context; all passages advance
    one sentence per batch."""
    outs = [[] for _ in passages]
    for j in range(max(map(len, passages))):
        idx = [i for i, p in enumerate(passages) if j < len(p)]
        exs = [window_example("tok", "en", [{"tok": passages[i][j], "en": ""}],
                              [{"tok": passages[i][m], "en": outs[i][m]} for m in range(max(0, j - 2), j)], [])
               for i in idx]
        for i, h in zip(idx, generate(model, encoder, exs, False, **decode)):
            outs[i].append(h)
    return [" ".join(o) for o in outs]


def unpunct_suite(model, encoder, rows, samples, punct_trained):
    refs = [r["en"] for r in rows]
    report = {}

    def add(key, hyps):
        res = score(hyps, refs, "en")
        res["len_ratio"] = round(sum(len(h.split()) for h in hyps) / sum(len(r.split()) for r in refs), 3)
        report[key] = res
        samples[key] = [{"src": r["tok"], "ref": r["en"], "hyp": h} for r, h in list(zip(rows, hyps))[:15]]
        print(key, res, flush=True)

    raw = generate(model, encoder, [window_example("tok", "en", [{"tok": r["tok"], "en": ""}], [], []) for r in rows],
                   False, max_new_tokens=512)
    add("unpunct/raw/tok-en", raw)
    gold_sents = [[unpunct(s) for line in r["tok_punct"].split("\n") for s in tok_sentences(line)] for r in rows]
    add("unpunct/oracle/tok-en", sequential(model, encoder, gold_sents))
    if punct_trained:
        restored = generate(model, encoder, [punct_example([{"tok": r["tok"]}]) for r in rows], True, max_new_tokens=512)
        split = [[ln.strip() for ln in t.split("\n") if ln.strip()] or [r["tok"]] for t, r in zip(restored, rows)]
        n_gold = sum(map(len, gold_sents))
        report["unpunct/restore"] = {
            "chrf++": round(sacrebleu.corpus_chrf(restored, [[r["tok_punct"] for r in rows]], word_order=2).score, 2),
            "sentences_ratio": round(sum(map(len, split)) / n_gold, 3),
            "words_kept": round(sum(len(" ".join(s).split()) for s in split) / sum(len(r["tok"].split()) for r in rows), 3)}
        print("unpunct/restore", report["unpunct/restore"], flush=True)
        add("unpunct/split/tok-en", sequential(model, encoder, split))
    # real app inputs, no reference: outputs saved for reading only
    app = [json.loads(line) for line in open(os.path.join(HERE, "app_examples.jsonl"))]
    out = [{"name": a["name"], "tok": a["tok"], "app_output": a.get("app_output", "")} for a in app]
    for a, h in zip(out, generate(model, encoder, [window_example("tok", "en", [{"tok": a["tok"], "en": ""}], [], [])
                                                   for a in app], False, max_new_tokens=512)):
        a["raw"] = h
    if punct_trained:
        restored = generate(model, encoder, [punct_example([{"tok": a["tok"]}]) for a in app], True, max_new_tokens=512)
        sents = [[ln.strip() for ln in t.split("\n") if ln.strip()] for t in restored]
        for a, t, h in zip(out, restored, sequential(model, encoder, sents)):
            a["restored"], a["split"] = t, h
    samples["unpunct/app"] = out
    return report


def multiref_score(hyps, refs_per_item, tgt):
    """chrF++ / BLEU against every reference of an item, plus the single-reference score (first ref)
    and how often the hypothesis is one of the references (case and final punctuation ignored)."""
    k = max(len(r) for r in refs_per_item)
    streams = [[r[i] if i < len(r) else r[0] for r in refs_per_item] for i in range(k)]
    norm = lambda x: re.sub(r"[.!?\s]+$", "", x.strip().lower())  # noqa: E731
    out = {"chrf++": round(sacrebleu.corpus_chrf(hyps, streams, word_order=2).score, 2),
           "bleu": round(sacrebleu.corpus_bleu(hyps, streams).score, 2),
           "chrf++_first_ref": round(sacrebleu.corpus_chrf(hyps, [streams[0]], word_order=2).score, 2),
           "exact_any_ref": round(sum(norm(h) in {norm(x) for x in r} for h, r in zip(hyps, refs_per_item)) / len(hyps), 4),
           "n": len(hyps), "refs_mean": round(sum(map(len, refs_per_item)) / len(refs_per_item), 2)}
    if tgt == "tok":
        out["grammatical_rate"] = round(grammatical_rate(hyps), 4)
    return out


if __name__ == "__main__":
    main()
