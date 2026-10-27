"""Data v2 (agent_execution_plan_mt_v2.md, Phases C-D) -> cache/v2/{train,dev}.jsonl + test_lit_*.jsonl.

Examples are mt_data.example dicts, or context-window dicts with "parts" (see ChatEncoder.user_text):

  literature   aligned beads (../tp-dataset/literature/aligned) cut into windows of 1-4 sentences
               (one per line), with 0-2 preceding beads as already-translated context and, half the
               time, a "Names:" glossary of the work's name pairs that occur in the window
  parallel     corpus/parallel.jsonl (Tatoeba etc.), Tatoeba stock names (Tom, Mary, ...) swapped
               consistently on both sides for synthetic name pairs
  names        templated sentences (NetherQuartz patterns) with synthetic people and gold places;
               without a glossary, tok->en copies the toki pona name through; multi-sentence items
               use the full name first and the given name after
  dictionary   define / reverse-define (English only), and a little monolingual "continue"

Whole works are held out for test_lit (and dev). Run from tp-mt:

    uv run python build_v2.py         # cache/v2
    uv run python build_v2.py --ft    # cache/v2ft: bt.jsonl (bt.py) + lipu Kemeka + replay, for --init-run
"""

import json
import math
import os
import random
import re
from collections import Counter, defaultdict

import mt_data

HERE = os.path.dirname(os.path.abspath(__file__))
LIT = os.path.join(HERE, "..", "tp-dataset", "literature", "aligned")
NAMES = os.path.join(HERE, "..", "tp-dataset", "names")
OUT = os.path.join(HERE, "cache", "v2")

LIT_SOURCES = ["potter", "oz_ketami", "sitata", "stories", "jan_ne", "pepper", "bible"]
MIN_SIM = 0.25
TEST_WORKS = {("potter", "soweli Penjamin"), ("potter", "waso Jonken"), ("oz_ketami", "ch12"),
              ("oz_ketami", "ch20"), ("sitata", "ch04"), ("stories", "amontillado"),
              ("jan_ne", "jan-sama-Kin/meli_lili_pi_len_lawa_loje"), ("jan_ne", "Esopo/soweli_loje_en_kili_loje"),
              ("jan_ne", "Esopo/soweli_wawa_en_soweli_lili"), ("pepper", "ep38_The-Healer"),
              ("pepper", "ep39_The-Tavern")}
DEV_WORKS = {("potter", "soweli Nija"), ("oz_ketami", "ch06"), ("pepper", "ep37_The-Tears-of-the-Phoenix"),
             ("jan_ne", "Esopo/waso_en_poki")}
LIT_PASSES = 8          # different random segmentations of each training work
PARALLEL_ROWS = 40000   # parallel.jsonl rows kept (each gives two directions)
SYNTH_TEMPLATED = 12000
SYNTH_MULTI = 3000
MONO = 10000
DICT_REPEAT = 2
NAMES_P = 0.5
CTX_SINGLE = False
CTX_MIN_SIM = 0.0  # context only when every window and context bead aligns at least this well
HEADS = {"jan", "ma", "soweli", "waso", "akesi", "kala", "pipi", "meli", "mije", "sewi", "toki", "kulupu",
         "tomo", "nena", "telo", "lipu", "ilo", "kasi", "mun", "musi", "nasin", "kiwen", "mama"}
TOK_NAME_RE = re.compile(r"(?:\b([a-z]+) )?((?:[A-Z][a-z]+)(?: [A-Z][a-z]+)*)")
EN_NAME_RE = re.compile(r"(?:Mr\. |Mrs\. |Miss |Aunt |Uncle )?[A-Z][a-z]+(?:[- ][A-Z][a-z]+)*")


# ---------------------------------------------------------------- names in parallel text

def tok_names(text):
    """{name: surface} for capitalized toki pona spans, with the head noun when there is one."""
    out = {}
    for m in TOK_NAME_RE.finditer(text):
        head, name = m.group(1), m.group(2)
        if m.start(2) == 0 or text[m.start(2) - 2:m.start(2)] in (". ", "! ", "? ", '" ', ': '):
            if head is None and name.lower() in mt_data_words():
                continue  # sentence-initial ordinary word
        out[name] = f"{head} {name}" if head in HEADS else name
    return out


_WORDS = None


def mt_data_words():
    global _WORDS
    if _WORDS is None:
        from tp_tokenizer import tp_word_list
        _WORDS = set(tp_word_list())
    return _WORDS


def en_names(text, common):
    return {m.group() for m in EN_NAME_RE.finditer(text)
            if not all(w.lower() in common for w in re.findall(r"[A-Za-z]+", m.group()) if w not in
                       ("Mr", "Mrs", "Miss", "Aunt", "Uncle"))}


def name_pairs(pairs, min_count=2, min_cos=0.3):
    """Co-occurrence of toki pona names and English names over aligned (tok, en) pairs.

    Returns {tok_name: (en_name, tok_surface)} for mutually best-matching pairs."""
    # a word is a name when it is mostly capitalized mid-sentence (Tom), not just sometimes (But)
    lower = Counter(w for _, en in pairs for w in re.findall(r"\b[a-z]+\b", en))
    cap = Counter(w.lower() for _, en in pairs for w in re.findall(r"(?<=[a-z,;] )[A-Z][a-z]+", en))
    common = {w for w, c in lower.items() if c * 5 >= cap[w]}
    co, ft, fe, surface = Counter(), Counter(), Counter(), {}
    for tok, en in pairs:
        tn, en_ = tok_names(tok), en_names(en, common)
        for t, s in tn.items():
            surface.setdefault(t, Counter())[s] += 1
            ft[t] += 1
        for e in en_:
            fe[e] += 1
        for t in tn:
            for e in en_:
                co[t, e] += 1
    best_t, best_e = {}, {}
    for (t, e), c in sorted(co.items()):  # sorted: ties resolve the same way in every process
        if c < min_count:
            continue
        cos = c / math.sqrt(ft[t] * fe[e])
        if cos >= min_cos:
            if cos > best_t.get(t, (None, 0))[1]:
                best_t[t] = (e, cos)
            if cos > best_e.get(e, (None, 0))[1]:
                best_e[e] = (t, cos)
    return {t: (e, surface[t].most_common(1)[0][0]) for t, (e, _) in best_t.items() if best_e[e][0] == t}


# ---------------------------------------------------------------- example builders

def plain(src, tgt, text, target, task=None):
    return mt_data.example(mt_data.translate_prompt(src, tgt), text, target, task or f"{src}-{tgt}",
                           tp_user=src == "tok", tp_assistant=tgt == "tok")


def window_example(src, tgt, win, ctx, glossary):
    """win / ctx: lists of {"tok", "en"}; glossary: [(en, tok_surface)]."""
    text = "\n".join(b[src] for b in win)
    target = "\n".join(b[tgt] for b in win)
    if not ctx and not glossary:
        return plain(src, tgt, text, target)
    parts = [(f"Translate this {mt_data.LANG[src]} text into {mt_data.LANG[tgt]}.", False)]
    if glossary:
        parts.append(("\n\nNames:", False))
        for en, tok in glossary:
            parts += [(f"\n{en} = ", False), (tok, True)]
    if ctx:
        parts.append(("\n\nContext (already translated):", False))
        for lang in (src, tgt):
            parts += [(f"\n{mt_data.LANG[lang]}:\n", False), ("\n".join(b[lang] for b in ctx), lang == "tok")]
    parts += [("\n\nText:\n", False), (text, src == "tok")]
    return {"parts": parts, "assistant": target, "task": f"{src}-{tgt}-ctx", "tp_assistant": tgt == "tok"}


def glossary_for(win, ctx, table, rng):
    if rng.random() >= NAMES_P:
        return []
    seen = " ".join(b["tok"] for b in win + ctx)
    entries = [(en, surf) for t, (en, surf) in table.items() if re.search(rf"\b{re.escape(t)}\b", seen)]
    rng.shuffle(entries)
    return entries


def literature(rng):
    works = defaultdict(list)
    for src in LIT_SOURCES:
        path = os.path.join(LIT, f"{src}.jsonl")
        if not os.path.exists(path):
            print(f"  missing {path}")
            continue
        for line in open(path):
            r = json.loads(line)
            if r.get("level", "sent") != "sent" or r["sim"] < MIN_SIM:
                continue
            if not re.search(r"[a-z]{2}", r["tok"]) or not re.search(r"[a-z]{2}", r["en"]) or r["tok"] == r["en"]:
                continue  # sound effects, numbers
            works[src, r["work_tok"]].append(r)
    for rows in works.values():
        rows.sort(key=lambda r: r["bead"])
    splits = {"train": [], "dev": [], "test": []}
    for key, rows in works.items():
        split = "test" if key in TEST_WORKS else "dev" if key in DEV_WORKS else "train"
        splits[split].append((key, rows))
    missing = (TEST_WORKS | DEV_WORKS) - set(works)
    if missing:
        print("  held-out works not found:", missing)

    tables = {key: name_pairs([(r["tok"], r["en"]) for r in rows]) for key, rows in works.items()}
    examples = {"train": [], "dev": []}
    for split in ("train", "dev"):
        for key, rows in splits[split]:
            for _ in range(LIT_PASSES if split == "train" else 1):
                i = 0
                while i < len(rows):
                    if CTX_SINGLE:
                        # context mostly with single-sentence targets, the way the app translates line by line
                        n_ctx = rng.choice([0, 0, 1, 2, 2]) if i else 0
                        k = rng.choice([1, 1, 1, 2]) if n_ctx else rng.choice([1, 2, 3, 4])
                    else:
                        k, n_ctx = rng.choice([1, 1, 2, 2, 3, 4]), rng.choice([0, 0, 1, 2])
                    win = rows[i:i + k]
                    ctx = rows[max(0, i - n_ctx):i]
                    if any(r["sim"] < CTX_MIN_SIM for r in win + ctx):
                        ctx = []
                    for src, tgt in (("tok", "en"), ("en", "tok")):
                        examples[split].append(window_example(src, tgt, win, ctx, glossary_for(win, ctx, tables[key], rng)))
                    i += k
    test = []
    for key, rows in splits["test"]:
        for i, r in enumerate(rows):
            test.append({"source": key[0], "work": key[1], "i": i, "tok": r["tok"], "en": r["en"],
                         "ctx": [{"tok": c["tok"], "en": c["en"]} for c in rows[max(0, i - 2):i]],
                         "names": [[e, s] for t, (e, s) in tables[key].items()
                                   if re.search(rf"\b{re.escape(t)}\b", " ".join(c["tok"] for c in rows[max(0, i - 2):i + 1]))]})
    n_words = {s: sum(len(r["tok"].split()) for _, rows in splits[s] for r in rows) for s in splits}
    print(f"  literature works {[len(splits[s]) for s in splits]}, tok words {n_words}, "
          f"examples train {len(examples['train'])} dev {len(examples['dev'])}, test beads {len(test)}")
    sample = {f"{k[0]}/{k[1]}": v for k, v in tables.items() if k[0] in ("oz_ketami", "potter") and v}
    print("  name table sample:", {k: dict(list(v.items())[:6]) for k, v in list(sample.items())[:2]})
    return examples, test


def synthetic_people(rng, synth):
    given, surname = list(synth["given"].items()), list(synth["surname"].items())
    gold_people = [(en, tok) for en, head, tok in synth["gold"].get("jan", []) if head == "jan"]

    def person(full):
        if rng.random() < 0.25 and gold_people:
            en, tok = rng.choice(gold_people)
            words_en, words_tok = en.split(), tok.split()
            if len(words_en) == len(words_tok):
                return en, tok, words_en[0], words_tok[0]
        g_en, g_tok = rng.choice(given)
        if not full:
            return g_en, g_tok, g_en, g_tok
        s_en, s_tok = rng.choice(surname)
        return f"{g_en} {s_en}", f"{g_tok} {s_tok}", g_en, g_tok
    return person


def parallel(rng, person):
    rows = [r for r in mt_data.load_jsonl("parallel.jsonl") if r["split"] == "train" and r["en"]]
    table = name_pairs([(r["tok"], r["en"]) for r in rows if r["source"].startswith("tatoeba")], min_count=5)
    jan = {t: e for t, (e, surf) in table.items() if surf.startswith("jan ")}
    print(f"  tatoeba name pairs: {len(jan)}, e.g. {dict(list(jan.items())[:10])}")
    rng.shuffle(rows)
    rows = rows[:PARALLEL_ROWS]
    out, swapped, counts = [], 0, Counter()
    for r in rows:
        tok, en = r["tok"], r["en"]
        if r["source"].startswith("tatoeba"):
            for t, e in jan.items():
                if re.search(rf"\bjan {t}\b", tok) and re.search(rf"\b{re.escape(e)}\b", en) and rng.random() < 0.9:
                    new_en, new_tok, _, _ = person(full=False)
                    tok = re.sub(rf"\bjan {t}\b", f"jan {new_tok}", tok)
                    en = re.sub(rf"\b{re.escape(e)}\b", new_en, en)
                    swapped += 1
        counts.update(re.findall(r"\b(?:Tom|Mary|John|Alice)\b", en))
        out.append(plain("tok", "en", tok, en))
        out.append(plain("en", "tok", en, tok))
    print(f"  parallel rows {len(rows)}, names swapped {swapped}, remaining stock names {dict(counts)}")
    return out


def name_templates():
    """[(category, tok_pattern, en_template)] from NetherQuartz proper-name sentences."""
    import pandas as pd
    sys_path = os.path.join(NAMES, "..", "corpus", "raw", "proper-names", "train.parquet")
    df = pd.read_parquet(sys_path)
    out = []
    for (pattern, cat), g in df.groupby(["pattern", "category"]):
        ens = [re.sub(r"([.?!,])$", r" \1", e) for e in g["en"]]
        if len(ens) < 3:
            continue
        split = [e.split() for e in ens]
        pre = 0
        while all(len(w) > pre for w in split) and len({tuple(w[:pre + 1]) for w in split}) == 1:
            pre += 1
        suf = 0
        while all(len(w) > pre + suf for w in split) and len({tuple(w[len(w) - suf - 1:]) for w in split}) == 1:
            suf += 1
        w = split[0]
        en_t = " ".join(w[:pre] + ["{name}"] + (w[len(w) - suf:] if suf else []))
        en_t = re.sub(r" ([.?!,])$", r"\1", en_t)
        out.append((cat, pattern, en_t))
    return out


def names(rng, person, synth):
    templates = name_templates()
    by_cat = defaultdict(list)
    for cat, tp, et in templates:
        by_cat[cat].append((tp, et))
    out = []
    jan_t = by_cat["jan"]
    other = [(c, t) for c in by_cat if c != "jan" for t in by_cat[c] if synth["gold"].get(c)]
    for _ in range(SYNTH_TEMPLATED):
        if rng.random() < 0.6 and jan_t:
            tp, et = rng.choice(jan_t)
            en, tok, _, _ = person(full=rng.random() < 0.5)
            surface = f"jan {tok}"
        else:
            cat, (tp, et) = rng.choice(other)
            en, head, tok = rng.choice(synth["gold"][cat])
            surface = f"{head} {tok}"
        tok_s, en_s = tp.replace("{name}", surface), et.replace("{name}", en)
        glossary = [(en, surface)] if rng.random() < NAMES_P else []
        for src, tgt in (("tok", "en"), ("en", "tok")):
            if src == "tok" and not glossary:
                # no glossary: an unknown name is copied, never replaced by a familiar English one
                target = et.replace("{name}", tok)
                out.append(window_example("tok", "en", [{"tok": tok_s, "en": target}], [], []))
            else:
                out.append(window_example(src, tgt, [{"tok": tok_s, "en": en_s}], [], glossary))
    for _ in range(SYNTH_MULTI):
        (tp1, et1), (tp2, et2) = rng.sample(jan_t, 2)
        en_full, tok_full, en_short, tok_short = person(full=True)
        win = [{"tok": tp1.replace("{name}", f"jan {tok_full}"), "en": et1.replace("{name}", en_full)},
               {"tok": tp2.replace("{name}", f"jan {tok_short}"), "en": et2.replace("{name}", en_short)}]
        glossary = [(en_full, f"jan {tok_full}")] if rng.random() < NAMES_P else []
        out.append(window_example("en", "tok", win, [], glossary))
        if glossary:
            out.append(window_example("tok", "en", win, [], glossary))
        else:
            copy = [{"tok": w["tok"], "en": w["en"].replace(en_full, tok_full).replace(en_short, tok_short)} for w in win]
            out.append(window_example("tok", "en", copy, [], []))
    print(f"  name examples {len(out)} from {len(templates)} templates")
    return out


def dictionary_and_mono(rng):
    out = []
    for d in mt_data.load_jsonl("dictionary.jsonl"):
        for _ in range(DICT_REPEAT):
            if d["en"]:
                out.append(mt_data.example(rng.choice(mt_data.DEFINE["en"]).replace("{word}", "{text}"),
                                           d["word"], d["en"], "define-en"))
        for gloss, weight in d["ku_en"].items():
            if weight >= 60 and d["usage"] in ("core", "common"):
                out.append(mt_data.example(mt_data.REVERSE_DEFINE.replace("{gloss}", "{text}"), gloss, d["word"],
                                           "reverse-define", tp_assistant=True))
    mono = [m for m in mt_data.load_jsonl("mono.jsonl") if m["n_words"] >= 12 and m["source"] != "tatoeba"]
    rng.shuffle(mono)
    for m in mono[:MONO]:
        words = m["text"].split()
        cut = rng.randint(len(words) // 3, 2 * len(words) // 3)
        out.append(mt_data.example(rng.choice(mt_data.CONTINUE), " ".join(words[:cut]), " ".join(words[cut:]),
                                   "continue", tp_user=True, tp_assistant=True))
    return out


def kemeka_split():
    """lipu Kemeka examples; 20% of English keywords are held out as the sense test."""
    rows = [json.loads(line) for line in open(os.path.join(LIT, "kemeka.jsonl"))]
    test_kw = {k for k in {r["keyword"] for r in rows} if zlib_hash(k) % 5 == 0}
    return [r for r in rows if r["keyword"] not in test_kw], [r for r in rows if r["keyword"] in test_kw]


def zlib_hash(s):
    import zlib
    return zlib.crc32(s.encode())


def finetune(rng, replay=40000, base="v2"):
    """cache/<base>ft: back-translation windows (en->tok only) + Kemeka + a replay sample of <base> train."""
    out = os.path.join(HERE, "cache", f"{base}ft")
    os.makedirs(out, exist_ok=True)
    bt = defaultdict(list)
    for line in open(os.path.join(OUT, "bt.jsonl")):
        r = json.loads(line)
        bt[r["source"], r["work_tok"]].append(r)
    exs = []
    for rows in bt.values():
        rows.sort(key=lambda r: r["bead"])
        i = 0
        while i < len(rows):
            k = rng.choice([1, 1, 2, 3])
            # consecutive kept beads only: a gap means the round-trip filter dropped a sentence
            win = [rows[i]]
            while len(win) < k and i + len(win) < len(rows) and rows[i + len(win)]["bead"] == win[-1]["bead"] + 1:
                win.append(rows[i + len(win)])
            ctx = [c for c in rows[max(0, i - 2):i] if c["bead"] >= win[0]["bead"] - 2]
            ex = window_example("en", "tok", win, ctx, [])
            ex["task"] += "-bt"
            exs.append(ex)
            i += len(win)
    n_bt = len(exs)
    ktrain, ktest = kemeka_split()
    for r in ktrain:
        for _ in range(2):
            exs.append(plain("en", "tok", r["en"], r["tok"], "en-tok-sense"))
            exs.append(plain("tok", "en", r["tok"], r["en"], "tok-en-sense"))
    train = [json.loads(line) for line in open(os.path.join(HERE, "cache", base, "train.jsonl"))]
    exs += rng.sample(train, min(replay, len(train)))
    rng.shuffle(exs)
    with open(os.path.join(out, "train.jsonl"), "w") as f:
        for e in exs:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "dev.jsonl"), "w") as f, open(os.path.join(OUT, "dev.jsonl")) as g:
        f.write(g.read())
    print(f"v2ft train {len(exs)}: bt {n_bt}, kemeka {4 * len(ktrain)}, replay {min(replay, len(train))}")


def write_sense_test():
    _, ktest = kemeka_split()
    with open(os.path.join(OUT, "test_sense.jsonl"), "w") as f:
        for r in ktest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"test_sense: {len(ktest)} examples, {len({r['keyword'] for r in ktest})} keywords")


def main():
    global OUT, LIT_PASSES, PARALLEL_ROWS, CTX_SINGLE, CTX_MIN_SIM
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", action="store_true")
    ap.add_argument("--out", default="v2")
    ap.add_argument("--lit-passes", type=int, default=LIT_PASSES)
    ap.add_argument("--parallel-rows", type=int, default=PARALLEL_ROWS, help="0 = all")
    ap.add_argument("--ctx-single", action="store_true", help="context mostly with 1-sentence targets")
    ap.add_argument("--ctx-min-sim", type=float, default=CTX_MIN_SIM)
    args = ap.parse_args()
    rng = random.Random(0)
    if args.ft:
        finetune(rng, base=args.out)
        return
    OUT = os.path.join(HERE, "cache", args.out)
    LIT_PASSES, PARALLEL_ROWS, CTX_SINGLE = args.lit_passes, args.parallel_rows or 10 ** 9, args.ctx_single
    CTX_MIN_SIM = args.ctx_min_sim
    os.makedirs(OUT, exist_ok=True)
    synth = json.load(open(os.path.join(NAMES, "synth_names.json")))
    person = synthetic_people(rng, synth)
    print("literature:")
    lit, test = literature(rng)
    print("parallel:")
    par = parallel(rng, person)
    print("names:")
    nm = names(rng, person, synth)
    misc = dictionary_and_mono(rng)
    train = lit["train"] + par + nm + misc
    rng.shuffle(train)
    dev = lit["dev"] + [e for e in mt_data.build_examples("dev") if e["task"] in ("tok-en", "en-tok")][:600]
    for name, rows in (("train", train), ("dev", dev), ("test_lit", test)):
        with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_sense_test()
    mix = Counter(e["task"] for e in train)
    print(f"train {len(train)}: {dict(mix)}")
    print(f"shares: literature {len(lit['train']) / len(train):.0%}, parallel {len(par) / len(train):.0%}, "
          f"names {len(nm) / len(train):.0%}, dict+mono {len(misc) / len(train):.0%}; dev {len(dev)}, test {len(test)}")


if __name__ == "__main__":
    main()
