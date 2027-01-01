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
import sys
from collections import Counter, defaultdict

import mt_data
import scan_junk

HERE = os.path.dirname(os.path.abspath(__file__))
LIT = os.path.join(HERE, "..", "tp-dataset", "literature", "aligned")
NAMES = os.path.join(HERE, "..", "tp-dataset", "names")
OUT = os.path.join(HERE, "cache", "v2")

LIT_SOURCES = ["potter", "oz_ketami", "sitata", "stories", "jan_ne", "pepper", "bible"]
MIN_SIM = 0.25
TEST_WORKS = {("poki", "dagon"), ("poki", "ecclesiastes"), ("poki_exact", "luke15"), ("potter", "soweli Penjamin"), ("potter", "waso Jonken"), ("oz_ketami", "ch12"),
              ("oz_ketami", "ch20"), ("sitata", "ch04"), ("stories", "amontillado"),
              ("jan_ne", "jan-sama-Kin/meli_lili_pi_len_lawa_loje"), ("jan_ne", "Esopo/soweli_loje_en_kili_loje"),
              ("jan_ne", "Esopo/soweli_wawa_en_soweli_lili"), ("pepper", "ep38_The-Healer"),
              ("pepper", "ep39_The-Tavern")}
# poki Lapo (v3): English originals not used anywhere else in training
POKI_TEST = {("poki", "dagon"), ("poki", "ecclesiastes"), ("poki_exact", "luke15")}
POKI_DEV = {("poki", "ulthar")}
DEV_WORKS = {("poki", "ulthar"), ("potter", "soweli Nija"), ("oz_ketami", "ch06"), ("pepper", "ep37_The-Tears-of-the-Phoenix"),
             ("jan_ne", "Esopo/waso_en_poki")}
LIT_PASSES = 8          # different random segmentations of each training work
PARALLEL_ROWS = 40000   # parallel.jsonl rows kept (each gives two directions)
SYNTH_TEMPLATED = 12000
SYNTH_MULTI = 3000
MONO = 10000
DICT_REPEAT = 2
NAMES_P = 0.5
CTX_SINGLE = False
V3 = False  # --v3: poki Lapo literature, Tatoeba extra references, Discord
V3B = False  # --v3b: learner texts, less Oz, long windows, unpunctuated input, punctuation restoration
LEARNER_SOURCES = ["duostories", "raacz_smooth", "wasona", "lipu_sona", "fingtam"]
SOURCE_PASSES = {"oz_ketami": 2}  # v3b: Oz was over-represented (jan kiwen -> "Dorothy ...")
LONG_P = 0.12      # v3b: windows of 5-15 sentences, so stopping after one sentence is not the safe guess
UNPUNCT_P = 0.3    # v3b: tok->en with OCR-like input (no punctuation, one run-on line)
PUNCT_P = 0.08     # v3b: toki pona punctuation restoration (the app's sentence splitter)
V3C = False  # --v3c: v3b with names/sentences.py pairs instead of the 57 NetherQuartz templates
V3C_ROWS = 36000   # generated rows used for training (one direction each)
V3C_TEST = 400     # held-out-name rows written to test_names.jsonl
CLEAN = False  # --clean (v4): drop wiki_parallel and pairs pair_report.py judged "bad" among machine-translated
               # (silver) English; tag the remaining silver pairs with SILVER_TAG
SILVER_TAG = "[mt-en] "  # prefixed to the instruction; never used at inference
PAIR_TABLE = os.path.join(HERE, "cache", "pair_scores", "table.jsonl")
CLEAN_LIT = False  # --clean-lit: training windows skip literature beads pair_report.py judged "bad"; a dropped bead
                   # is a break, so no window or context spans it. dev/test are unchanged.
PARA = False  # --para: in training works, a paragraph whose sentence split is shaky trains as one unit (the aligner's
              # "para" bead); paragraph beads under PARA_MIN_SIM or matching FRONT_MATTER are dropped. dev/test unchanged.
SHAKY_SIM = 0.4      # a sentence bead under this (or junk, or filtered out) makes its paragraph shaky
PARA_MIN_SIM = 0.3
FRONT_MATTER = re.compile(r"\bISBN\b|public domain|Project Gutenberg|\bAuthor of\b|copyright|all rights reserved", re.I)
MAX_TOKENS = 1024    # train_mt --max-len: longer examples are silently dropped, so --para windows are fitted to it
FIT_TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"  # same vocabulary as the 1.5B
NAME_COPY = False  # --name-copy: swapped Tatoeba names stay in their toki pona spelling in tok->en targets
JUNK_STATS = Counter()
JUNK = False  # --junk: literature beads flagged by scan_junk (other language, credits, lists, 4x length mismatch) are junk
FIT = False  # --fit: no training example may exceed MAX_TOKENS (train_mt would silently drop it)
DECONTAM = False  # --decontam: drop training examples containing held-out text (trusted candidates, test_lit, dev)
TRUSTED_CANDIDATES = os.path.join(HERE, "cache", "trusted", "candidates.jsonl")
DECONTAM_MIN_CHARS = 25  # shorter held-out strings ("mi pona.") occur legitimately everywhere
NEUTRAL = False  # --neutral: tok->en training targets lose gender the toki pona doesn't mark (neutralize.py table);
                 # only when the window's toki pona has no mije / meli. en->tok, dev and test keep the original.
NEUTRAL_TABLE = os.path.join(HERE, "cache", "neutral", "table.jsonl")
NEUTRAL_MAP = {}
GENDER_MARK = re.compile(r"\b(mije|meli)\b")
BIBLE_EN_TOK_ONLY = False  # --bible-en-tok: biblical text trains en->tok only (its archaic English is never a target)
BIBLE_WORKS = {("poki", "song_of_songs"), ("poki", "ecclesiastes")}  # plus every work of source "bible"
NUMBERS = False  # --numbers: tp-dataset/numbers/sentences.py drills (held-out number values -> test_numbers.jsonl)
NUMBERS_FILE = os.path.join(HERE, "..", "tp-dataset", "numbers", "sentences.jsonl")
KEMEKA = False  # --kemeka: lipu Kemeka sense examples in base training (held-out keywords stay in test_sense)
KEMEKA_REPEAT = 2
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

PUNCT_RE = re.compile(r"[.,!?;:\"“”‘’…—–]|(?<!\w)'|'(?!\w)")


def unpunct(text):
    """Toki pona as sitelen pona OCR gives it: no punctuation, no sentence capitals, one line.
    Capitalized names stay capitalized."""
    out, initial = [], True
    for tok in text.split():
        w = PUNCT_RE.sub(" ", tok).split()
        for x in w:
            out.append(x.lower() if initial and x[:1].isupper() and x.lower() in mt_data_words() else x)
            initial = False
        if re.search(r"[.!?:\"“”]$", tok):
            initial = True  # the next word starts a sentence (or a quote)
    return " ".join(out)


def tok_sentences(text):
    return [s for s in re.split(r"(?<=[.!?:])\s+(?=\S)", text.strip()) if s]


def punct_example(win):
    """Unpunctuated toki pona -> the same text punctuated, one sentence per line."""
    sents = [s for b in win for s in tok_sentences(b["tok"])]
    # the {text} slot was missing until 2026-12-23: every tok-punct example in v3b..v4c showed the model only this
    # instruction, so it learned to write toki pona from nothing (and the restore step never worked)
    return mt_data.example("Add punctuation to this toki pona text and put each sentence on its own line.\n\n{text}",
                           unpunct(" ".join(sents)), "\n".join(sents), "tok-punct", tp_user=True, tp_assistant=True)


def held_out(src, work):
    """v3b learner sources: ~10% of works to test, ~5% to dev, by a stable hash of the work."""
    import zlib
    h = zlib.crc32(f"{src}/{work}".encode()) % 100
    return "test" if h < 10 else "dev" if h < 15 else None


def plain(src, tgt, text, target, task=None):
    return mt_data.example(mt_data.translate_prompt(src, tgt), text, target, task or f"{src}-{tgt}",
                           tp_user=src == "tok", tp_assistant=tgt == "tok")


def neutral_en(en):
    return NEUTRAL_MAP.get(re.sub(r"\s+", " ", en.strip()), en)


def window_example(src, tgt, win, ctx, glossary, ocr=False, neutral=False):
    """win / ctx: lists of {"tok", "en"}; glossary: [(en, tok_surface)].
    ocr (tok->en only): the toki pona is unpunctuated and run on, and the English one paragraph.
    neutral (tok->en only): English of every bead replaced by its gender-neutral rewrite when no toki pona bead
    of the window or its context says mije / meli."""
    if neutral and NEUTRAL_MAP and tgt == "en" and not any(GENDER_MARK.search(b["tok"]) for b in win + ctx):
        win = [{**b, "en": neutral_en(b["en"])} for b in win]
        ctx = [{**b, "en": neutral_en(b["en"])} for b in ctx]
    if ocr:
        win = [{"tok": unpunct(" ".join(b["tok"] for b in win)), "en": " ".join(b["en"] for b in win)}]
        ctx = [{"tok": unpunct(b["tok"]), "en": b["en"]} for b in ctx]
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


test_unpunct = []


def literature(rng):
    works = defaultdict(list)
    paras = {}
    junk = set()
    if CLEAN_LIT:
        junk = {t["id"] for t in map(json.loads, open(PAIR_TABLE)) if t["kind"] == "lit" and t["verdict"] == "bad"}
    for src in LIT_SOURCES:
        path = os.path.join(LIT, f"{src}.jsonl")
        if not os.path.exists(path):
            print(f"  missing {path}")
            continue
        cur_para = None
        for line in open(path):
            r = json.loads(line)
            r["junk"] = pair_id(r) in junk
            if JUNK:
                lvl = r.get("level", "sent")
                bnd = scan_junk.band(r["tok"], r["en"], r.get("sim"))
                if set(scan_junk.flags(r["tok"], r["en"])) & scan_junk.JUNK or bnd == "junk":
                    r["junk"] = True
                    JUNK_STATS[src, lvl, "junk"] += 1
                elif bnd == "en_tok_only":
                    r["en_tok_only"] = True  # para_train_windows skips tok->en for windows containing it
                    JUNK_STATS[src, lvl, "en_tok_only"] += 1
            r["tok"], r["en"] = (re.sub(r"^#+\s*", "", r[k]) for k in ("tok", "en"))  # raacz markdown headings
            # a "para" row (one paragraph bead, possibly several paragraphs on either side) is followed by the
            # sentence beads inside it; sentence beads under the aligner's min_sim are simply absent
            if r.get("level") == "para":
                cur_para = r
                paras[src, r["work_tok"], r["bead"]] = r
            elif cur_para is not None and cur_para["work_tok"] == r["work_tok"] and r["tok"] in cur_para["tok"] \
                    and r["en"] in cur_para["en"]:
                r["pgroup"] = cur_para["bead"]
            else:
                cur_para = None
            if r.get("level", "sent") != "sent" or r["sim"] < MIN_SIM:
                continue
            if not re.search(r"[a-z]{2}", r["tok"]) or not re.search(r"[a-z]{2}", r["en"]) or r["tok"] == r["en"]:
                continue  # sound effects, numbers
            if src.startswith("poki") and tp_word_share(r["tok"]) < 0.85:
                continue  # dialect written as misspelt toki pona
            if r.get("refs"):
                r = {**r, "en": rng.choice(r["refs"])}  # lipu sona: "(a/b)" readings
            works[src, r["work_tok"]].append(r)
    for rows in works.values():
        rows.sort(key=lambda r: r["bead"])
    splits = {"train": [], "dev": [], "test": []}
    for key, rows in works.items():
        split = "test" if key in TEST_WORKS else "dev" if key in DEV_WORKS else "train"
        if key[0] in LEARNER_SOURCES:
            split = held_out(*key) or "train"
        splits[split].append((key, rows))
    missing = (TEST_WORKS | DEV_WORKS) - set(works)
    if missing:
        print("  held-out works not found:", missing)
    if JUNK:
        print(f"  junk (scan_junk) beads by source/level: {dict(JUNK_STATS)}")

    tables = {key: name_pairs([(r["tok"], r["en"]) for r in rows]) for key, rows in works.items()}
    examples = {"train": [], "dev": []}
    n_junk, junk_rng = [0], random.Random(1)
    for split in ("train", "dev"):
        for key, rows in splits[split]:
            passes = SOURCE_PASSES.get(key[0], LIT_PASSES) if V3B else LIT_PASSES
            for _ in range(passes if split == "train" else 1):
                i = 0
                while i < len(rows):
                    if V3B and rng.random() < LONG_P:
                        k, n_ctx = rng.randint(5, 15), rng.choice([0, 0, 1])
                    elif CTX_SINGLE:
                        # context mostly with single-sentence targets, the way the app translates line by line
                        n_ctx = rng.choice([0, 0, 1, 2, 2]) if i else 0
                        k = rng.choice([1, 1, 1, 2]) if n_ctx else rng.choice([1, 2, 3, 4])
                    else:
                        k, n_ctx = rng.choice([1, 1, 2, 2, 3, 4]), rng.choice([0, 0, 1, 2])
                    win = rows[i:i + k]
                    ctx = rows[max(0, i - n_ctx):i]
                    if any(r["sim"] < CTX_MIN_SIM for r in win + ctx):
                        ctx = []
                    start = len(examples[split])
                    for src, tgt in (("tok", "en"), ("en", "tok")):
                        ocr = V3B and src == "tok" and rng.random() < UNPUNCT_P
                        examples[split].append(window_example(src, tgt, win, ctx, glossary_for(win, ctx, tables[key], rng),
                                                              ocr=ocr))
                    if V3B and rng.random() < PUNCT_P:
                        examples[split].append(punct_example(win))
                    if split == "train" and any(r["junk"] for r in win + ctx):
                        # rebuild without the junk beads using a separate rng, so the shared stream (and so every
                        # other example, dev and test) is exactly what the uncleaned build gives
                        del examples[split][start:]
                        n_junk[0] += 1
                        segs, cur = [], []
                        for r in win:
                            if r["junk"]:
                                segs, cur = segs + [cur] * bool(cur), []
                            else:
                                cur.append(r)
                        segs += [cur] * bool(cur)
                        c = ctx[max((j + 1 for j, r in enumerate(ctx) if r["junk"]), default=0):]
                        if win[0]["junk"]:
                            c = []
                        for n, seg in enumerate(segs):
                            sc = c if n == 0 else []
                            for src, tgt in (("tok", "en"), ("en", "tok")):
                                ocr = V3B and src == "tok" and junk_rng.random() < UNPUNCT_P
                                examples[split].append(window_example(
                                    src, tgt, seg, sc, glossary_for(seg, sc, tables[key], junk_rng), ocr=ocr))
                            if V3B and junk_rng.random() < PUNCT_P:
                                examples[split].append(punct_example(seg))
                    i += k
    if PARA:
        # rebuild the training windows over paragraph-aware units with a separate rng; the loop above has already
        # consumed the shared stream exactly as the sentence build does, so dev and every test stay identical
        examples["train"] = para_train_windows(splits["train"], paras, tables)
    test = []
    for key, rows in splits["test"]:
        for i, r in enumerate(rows):
            test.append({"source": key[0], "work": key[1], "i": i, "tok": r["tok"], "en": r["en"],
                         "ctx": [{"tok": c["tok"], "en": c["en"]} for c in rows[max(0, i - 2):i]],
                         "names": [[e, s] for t, (e, s) in tables[key].items()
                                   if re.search(rf"\b{re.escape(t)}\b", " ".join(c["tok"] for c in rows[max(0, i - 2):i + 1]))]})
    if V3B:  # passages of 3-8 held-out beads as OCR gives them
        unp = []
        for key, rows in splits["test"]:
            i = 0
            while i + 3 <= len(rows):
                k = min(rng.randint(3, 8), len(rows) - i)
                win = rows[i:i + k]
                unp.append({"source": key[0], "work": key[1], "i": i, "tok": unpunct(" ".join(r["tok"] for r in win)),
                            "tok_punct": "\n".join(r["tok"] for r in win), "en": " ".join(r["en"] for r in win),
                            "n_beads": k})
                i += k
        test_unpunct.extend(unp)
    n_words = {s: sum(len(r["tok"].split()) for _, rows in splits[s] for r in rows) for s in splits}
    print(f"  literature works {[len(splits[s]) for s in splits]}, tok words {n_words}, "
          f"examples train {len(examples['train'])} dev {len(examples['dev'])}, test beads {len(test)}")
    if CLEAN_LIT:
        n_train = sum(r["junk"] for _, rows in splits["train"] for r in rows)
        print(f"  clean-lit: {n_train} junk beads in train works, {n_junk[0]} training windows rebuilt without them")
    sample = {f"{k[0]}/{k[1]}": v for k, v in tables.items() if k[0] in ("oz_ketami", "potter") and v}
    print("  name table sample:", {k: dict(list(v.items())[:6]) for k, v in list(sample.items())[:2]})
    return examples, test


def para_units(key, rows, paras, stats):
    """Training units for one work: segments (no unit spans a gap) of sentence beads or whole paragraphs."""
    groups = defaultdict(list)
    for r in rows:
        groups[r.get("pgroup", ("s", r["bead"]))].append(r)
    segs, cur = [], []

    def brk():
        nonlocal cur
        if cur:
            segs.append(cur)
        cur = []
    for pid in sorted(groups, key=lambda p: groups[p][0]["bead"]):
        g = groups[pid]
        p = paras.get((key[0], key[1], pid)) if not isinstance(pid, tuple) else None
        if p is not None and (p["sim"] < PARA_MIN_SIM or FRONT_MATTER.search(p["en"]) or (JUNK and p["junk"])):
            stats["para_dropped"] += 1
            stats["sent_in_dropped"] += len(g)
            brk()
            continue
        # shaky: a sentence bead is weak or junk, or the beads that survived don't cover the whole paragraph
        shaky = p is not None and (sum(len(r["tok"].split()) for r in g) < len(p["tok"].split())
                                   or sum(len(r["en"].split()) for r in g) < len(p["en"].split())
                                   or any(r["sim"] < SHAKY_SIM or r["junk"] for r in g))
        if p is not None and shaky:
            cur.append({"tok": p["tok"], "en": p["en"], "sim": p["sim"], "junk": False, "para": True,
                        "en_tok_only": p.get("en_tok_only", False),
                        "sents": [r for r in g if not r["junk"]]})
            stats["para_units"] += 1
            stats["sent_replaced"] += len(g)
            continue
        for r in g:
            if r["junk"] or FRONT_MATTER.search(r["en"]):
                stats["sent_dropped"] += 1
                brk()
            else:
                cur.append(r)
                stats["sent_units"] += 1
    brk()
    return segs


def para_train_windows(train_works, paras, tables):
    from transformers import AutoTokenizer
    enc = mt_data.ChatEncoder(AutoTokenizer.from_pretrained(FIT_TOKENIZER), max_len=MAX_TOKENS)
    fits = lambda exs: all(enc.encode(e) is not None for e in exs)  # noqa: E731
    rng, out, stats = random.Random(2), [], Counter()

    def make(win, ctx, key):
        exs = []
        bible = (BIBLE_EN_TOK_ONLY and (key[0] == "bible" or key in BIBLE_WORKS)) \
            or any(u.get("en_tok_only") for u in win)  # --junk: lossy condensations train en->tok only
        for src, tgt in ((("tok", "en"),) if not bible else ()) + (("en", "tok"),):
            ocr = V3B and src == "tok" and rng.random() < UNPUNCT_P
            exs.append(window_example(src, tgt, win, ctx, glossary_for(win, ctx, tables[key], rng), ocr=ocr,
                                      neutral=NEUTRAL))
        if V3B and rng.random() < PUNCT_P:
            exs.append(punct_example(win))
        return exs

    for key, rows in train_works:
        segs = []
        for seg in para_units(key, rows, paras, stats):
            unit_list = []
            for u in seg:  # a paragraph too long to fit on its own falls back to its sentence beads
                if u.get("para") and not fits([plain("tok", "en", u["tok"], u["en"]), plain("en", "tok", u["en"], u["tok"])]):
                    stats["para_too_long"] += 1
                    unit_list += u["sents"]
                else:
                    unit_list.append(u)
            segs.append(unit_list)
        passes = SOURCE_PASSES.get(key[0], LIT_PASSES) if V3B else LIT_PASSES
        for _ in range(passes):
            for seg in segs:
                i = 0
                while i < len(seg):
                    if V3B and rng.random() < LONG_P:
                        k, n_ctx = rng.randint(5, 15), rng.choice([0, 0, 1])
                    elif CTX_SINGLE:
                        n_ctx = rng.choice([0, 0, 1, 2, 2]) if i else 0
                        k = rng.choice([1, 1, 1, 2]) if n_ctx else rng.choice([1, 2, 3, 4])
                    else:
                        k, n_ctx = rng.choice([1, 1, 2, 2, 3, 4]), rng.choice([0, 0, 1, 2])
                    win = seg[i:i + k]
                    ctx = seg[max(0, i - n_ctx):i]
                    if any(r["sim"] < CTX_MIN_SIM for r in win + ctx):
                        ctx = []
                    exs = make(win, ctx, key)
                    while not fits(exs) and (ctx or len(win) > 1):  # shrink: context first, then the window's tail
                        stats["windows_shrunk"] += 1
                        ctx, win = (ctx[1:], win) if ctx else (ctx, win[:-1])
                        exs = make(win, ctx, key)
                    if not fits(exs):
                        stats["windows_still_too_long"] += 1
                    stats["windows"] += 1
                    stats["windows_with_para"] += any(b.get("para") for b in win)
                    out += exs
                    i += len(win)
    print(f"  para: {dict(stats)}, training examples {len(out)}")
    return out


def synthetic_people(rng, synth):
    given, surname = list(synth["given"].items()), list(synth["surname"].items())
    gold_people = [(en, tok) for en, head, tok in synth["gold"].get("jan", []) if head == "jan"]

    def person(full):
        person.gold = False  # True when the name came from the trusted gold list (a fixed, learnable table)
        if rng.random() < 0.25 and gold_people:
            en, tok = rng.choice(gold_people)
            words_en, words_tok = en.split(), tok.split()
            if len(words_en) == len(words_tok):
                person.gold = True
                return en, tok, words_en[0], words_tok[0]
        g_en, g_tok = rng.choice(given)
        if not full:
            return g_en, g_tok, g_en, g_tok
        s_en, s_tok = rng.choice(surname)
        return f"{g_en} {s_en}", f"{g_tok} {s_tok}", g_en, g_tok
    return person


def pair_id(r):
    """Same id as score_pairs.rid (source, tok, en of the corpus row)."""
    import hashlib
    return hashlib.sha1(f"{r['source']}\t{r['tok']}\t{r['en']}".encode()).hexdigest()[:16]


def parallel(rng, person):
    rows = [r for r in mt_data.load_jsonl("parallel.jsonl") if r["split"] == "train" and r["en"]]
    bad = set()
    if CLEAN:
        bad = {t["id"] for t in map(json.loads, open(PAIR_TABLE)) if t["kind"] == "par" and t["verdict"] == "bad"}
    table = name_pairs([(r["tok"], r["en"]) for r in rows if r["source"].startswith("tatoeba")], min_count=5)
    jan = {t: e for t, (e, surf) in table.items() if surf.startswith("jan ")}
    print(f"  tatoeba name pairs: {len(jan)}, e.g. {dict(list(jan.items())[:10])}")
    rng.shuffle(rows)
    rows = rows[:PARALLEL_ROWS]
    alts, norm_key, split = ({}, None, {})
    if V3:
        alts, norm_key = tatoeba_alts()
        split = {norm_key(r["tok"]): r["split"] for r in mt_data.load_jsonl("parallel.jsonl")}
    out, swapped, counts, n_extra = [], 0, Counter(), 0
    dropped, tagged = Counter(), 0
    n_neutral = 0
    for r in rows:
        tok, en = r["tok"], r["en"]
        # tok->en target: the gender-neutral rewrite (looked up by the original English, then given the same name swap)
        neu = neutral_en(en) if NEUTRAL and not GENDER_MARK.search(tok) else en
        # extra gold English references (v3), only for train-split Tatoeba sentences
        extra = [e for e in alts.get(norm_key(tok), []) if e != en] if alts and r["source"] == "tatoeba" \
            and split.get(norm_key(tok)) == "train" else []
        # the same references as tok->en targets: neutral rewrite looked up by the original English (before the
        # name swap, like neu), names copied under --name-copy
        extra_t = [neutral_en(e) if NEUTRAL and not GENDER_MARK.search(tok) else e for e in extra]
        if r["source"].startswith("tatoeba"):
            for t, e in jan.items():
                if re.search(rf"\bjan {t}\b", tok) and re.search(rf"\b{re.escape(e)}\b", en) and rng.random() < 0.9:
                    new_en, new_tok, _, _ = person(full=False)
                    tok = re.sub(rf"\bjan {t}\b", f"jan {new_tok}", tok)
                    en = re.sub(rf"\b{re.escape(e)}\b", new_en, en)
                    # --name-copy: the tok->en target keeps a synthetic name as written in toki pona, as every other
                    # name source does without a glossary (the model cannot know which English name it stands for)
                    # gold-list people (Ringo Starr = jan Winko Sa) are a learnable table and stay English
                    t_name = new_tok if NAME_COPY and not person.gold else new_en
                    neu = re.sub(rf"\b{re.escape(e)}\b", t_name, neu)
                    extra = [re.sub(rf"\b{re.escape(e)}\b", new_en, x) for x in extra]  # same person in every reference
                    extra_t = [re.sub(rf"\b{re.escape(e)}\b", t_name, x) for x in extra_t]
                    swapped += 1
        # filtering happens after the name swap so the random stream (and every other row) matches the uncleaned build
        if BIBLE_EN_TOK_ONLY and r["source"] == "chapters_biblical_text":
            out.append(plain("en", "tok", en, tok))
            continue
        if CLEAN and r["source"] == "wiki_parallel":
            dropped["wiki_parallel"] += 1
            continue
        silver = r["en_quality"] == "silver"
        if CLEAN and silver and pair_id(r) in bad:
            dropped[f"{r['source']}/bad"] += 1
            continue
        counts.update(re.findall(r"\b(?:Tom|Mary|John|Alice)\b", en))
        pair = [plain("tok", "en", tok, neu), plain("en", "tok", en, tok)]
        n_neutral += neu != en
        if CLEAN and silver:
            for e in pair:
                e["prompt"] = SILVER_TAG + e["prompt"]
            tagged += 1
        out += pair
        for x, xt in zip(extra, extra_t):
            out.append(plain("tok", "en", tok, xt))
            out.append(plain("en", "tok", x, tok))
            counts.update(re.findall(r"\b(?:Tom|Mary|John|Alice)\b", x))
            n_extra += 1
    print(f"  parallel rows {len(rows)}, names swapped {swapped}, remaining stock names {dict(counts)}"
          + (f", extra references {n_extra}" if V3 else ""))
    if CLEAN:
        print(f"  clean: dropped {dict(dropped)}, silver-tagged {tagged} rows")
    if NEUTRAL:
        print(f"  neutral: {n_neutral} tok->en targets rewritten")
    return out


def tp_word_share(text):
    """Share of lower-case words that are toki pona dictionary words (names are capitalized)."""
    words = re.findall(r"\b[a-z]+\b", text)
    return sum(w in mt_data_words() for w in words) / len(words) if words else 0.0


def tatoeba_alts():
    """{norm tok: [all gold English translations]} from the raw Tatoeba links. corpus/parallel.jsonl keeps
    one English sentence per toki pona sentence; the others are the "several valid readings"."""
    import bz2, csv
    sys.path.insert(0, os.path.join(HERE, "..", "tp-dataset"))
    from build_corpus import norm_key, read_tatoeba
    tok, en = read_tatoeba("tok"), read_tatoeba("eng")
    raw = os.path.join(HERE, "..", "tp-dataset", "corpus", "raw", "tatoeba", "tok-eng_links.tsv.bz2")
    out = defaultdict(list)
    with bz2.open(raw, "rt") as f:
        for a, b in csv.reader(f, delimiter="\t"):
            a, b = int(a), int(b)
            if a in tok and b in en and en[b] not in out[norm_key(tok[a])]:
                out[norm_key(tok[a])].append(en[b])
    return out, norm_key


def tatoeba_multiref_test():
    """Held-out Tatoeba sentences with >= 2 English translations: test_multiref.jsonl {tok, refs}."""
    alts, norm_key = tatoeba_alts()
    test = [r for r in mt_data.load_jsonl("parallel.jsonl") if r["split"] == "test" and r["source"] == "tatoeba"]
    rows, seen = [], set()
    for r in test:
        k = norm_key(r["tok"])
        if len(alts.get(k, [])) >= 2 and k not in seen:
            seen.add(k)
            rows.append({"tok": r["tok"], "refs": alts[k]})
    return rows


DISCORD = os.path.join(HERE, "..", "discord", "data")
DISCORD_OFF = 0.15   # same cut as discord/build_dataset.py (judge "off" below this score is dropped)


def discord(rng, test_share=0.15):
    """kama sona translation challenges: every accepted toki pona answer to an English prompt, both directions.
    Challenges are split by id; returns (train examples, test rows {en, refs})."""
    judged = {}
    for line in open(os.path.join(DISCORD, "tok_judgments.jsonl")):
        j = json.loads(line)
        judged[j["challenge"], j["tok"]] = j
    rows = [json.loads(line) for line in open(os.path.join(DISCORD, "pairs.jsonl"))]
    rows = [r for r in rows if r["kind"] in ("translation", "reverse")]
    kept = []
    for r in rows:
        j = judged.get((r["challenge"], r["tok"]))
        if j and j["verdict"] == "off" and j["score"] < DISCORD_OFF:
            continue
        if tp_word_share(r["tok"]) < 0.8:
            continue
        kept.append(r)
    test_ids = {c for c in {r["challenge"] for r in kept} if zlib_hash(c) % 100 < test_share * 100}
    train, by_challenge = [], defaultdict(list)
    for r in kept:
        if r["challenge"] in test_ids:
            by_challenge[r["challenge"], r["en"]].append(r["tok"])
            continue
        train.append(plain("en", "tok", r["en"], r["tok"]))
        train.append(plain("tok", "en", r["tok"], r["en"]))
    test = [{"challenge": c, "en": en, "refs": toks} for (c, en), toks in by_challenge.items()]
    print(f"  discord: {len(kept)}/{len(rows)} answers kept, train examples {len(train)}, "
          f"test challenges {len(test)} ({sum(len(t['refs']) for t in test)} answers)")
    return train, test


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


def copy_names(en_lines, names):
    """English with each person's name as written in toki pona (no glossary: never anglicize a name
    the model cannot know); places keep their English names, which are a fixed, learnable table."""
    out = []
    for line in en_lines:
        for n in names:
            if n["type"] != "PERSON":
                continue
            line = re.sub(rf"\b{re.escape(n['en'])}\b", n["tok"][4:], line)
            if "short" in n:
                line = re.sub(rf"\b{re.escape(n['short']['en'])}\b", n["short"]["tok"][4:], line)
        out.append(line)
    return out


def names_v3c(rng):
    """Generated name sentences (../tp-dataset/names/sentences.py): typed slots, 1-4 sentences,
    grammatical by construction. Half get a Names: glossary of the people in them."""
    rows = [json.loads(line) for line in open(os.path.join(NAMES, "sentences.jsonl"))]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    rng.shuffle(train)
    rng.shuffle(test)
    out = []
    for r in train[:V3C_ROWS]:
        people = [n for n in r["names"] if n["type"] == "PERSON"]
        glossary = [(n["en"], n["tok"]) for n in people] if people and rng.random() < NAMES_P else []
        if rng.random() < 0.5:
            win = [{"tok": t, "en": e} for t, e in zip(r["tok"], r["en"])]
            out.append(window_example("en", "tok", win, [], glossary))
        else:
            # tok->en: with --neutral every ona is singular they (en_neutral, sentences.py), as in parallel()
            src_en = r.get("en_neutral", r["en"]) if NEUTRAL else r["en"]
            en = src_en if glossary else copy_names(src_en, people)
            win = [{"tok": t, "en": e} for t, e in zip(r["tok"], en)]
            out.append(window_example("tok", "en", win, [], glossary, ocr=len(win) > 1 and rng.random() < 0.15))
    print(f"  generated name examples {len(out)} (of {len(train)} train rows), test rows {min(V3C_TEST, len(test))}")
    return out, [{**r, "en_copy": copy_names(r["en"], [n for n in r["names"] if n["type"] == "PERSON"])}
                 for r in test[:V3C_TEST]]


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


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[“”\"'‘’]", "", s.lower())).strip()


def example_text(e):
    return "\n".join([e.get("text", ""), e.get("assistant", "")] + [t for t, _ in e.get("parts", [])])


def fit_train(train):
    """Every training example must fit MAX_TOKENS or train_mt drops it without a word. --para windows are fitted
    already; whole-chapter parallel rows (screenplays, Passion narratives), long wiki "continue" passages and
    single over-long beads (a credits list) were not. Two-sided examples whose sides have the same number of
    blank-line paragraphs are cut there into consecutive runs that fit; "continue" keeps the longest continuation
    that fits; anything else is dropped. Counts are printed by task."""
    from transformers import AutoTokenizer
    enc = mt_data.ChatEncoder(AutoTokenizer.from_pretrained(FIT_TOKENIZER), max_len=MAX_TOKENS)
    fits = lambda e: enc.encode(e) is not None  # noqa: E731
    out, stats = [], Counter()
    for e in train:
        # nothing under ~1000 characters comes near 1024 tokens; skip the tokenizer for those
        if len(json.dumps(e, ensure_ascii=False)) < 1000 or fits(e):
            out.append(e)
            continue
        task = e.get("task", "?")
        stats[f"{task}/too_long"] += 1
        if "text" in e and task == "continue":
            words = e["assistant"].split()
            lo, hi = 0, len(words)  # largest prefix of the continuation that fits
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if fits({**e, "assistant": " ".join(words[:mid])}):
                    lo = mid
                else:
                    hi = mid - 1
            if lo >= 8:
                out.append({**e, "assistant": " ".join(words[:lo])})
                stats["continue/trimmed"] += 1
            else:
                stats["continue/dropped"] += 1
            continue
        src, tgt = (e.get("text") or "").split("\n\n"), (e.get("assistant") or "").split("\n\n")
        if "text" not in e or len(src) < 2 or len(src) != len(tgt):
            stats[f"{task}/dropped"] += 1
            continue
        i, pieces = 0, []
        while i < len(src):
            j = i + 1
            while j < len(src) and fits({**e, "text": "\n\n".join(src[i:j + 1]), "assistant": "\n\n".join(tgt[i:j + 1])}):
                j += 1
            piece = {**e, "text": "\n\n".join(src[i:j]), "assistant": "\n\n".join(tgt[i:j])}
            if fits(piece):
                pieces.append(piece)
            else:
                stats[f"{task}/paragraph_dropped"] += 1
            i = j
        out += pieces
        stats[f"{task}/split_pieces"] += len(pieces)
    print(f"  fit: {dict(stats)}; train {len(train)} -> {len(out)}")
    return out


def decontaminate(train, test, dev):
    """Removes training examples whose normalized text contains a held-out tok or en string (same rule as
    build_trusted.py's leak check). Returns the kept examples."""
    import bisect
    needles = set()
    if os.path.exists(TRUSTED_CANDIDATES):
        for c in map(json.loads, open(TRUSTED_CANDIDATES)):
            needles |= {_norm(c["tok"]), _norm(c["en"])} | {_norm(x) for x in c.get("refs") or []}
    else:
        print(f"  decontam: {TRUSTED_CANDIDATES} missing, using test_lit and dev only")
    for r in test:
        needles |= {_norm(r["tok"]), _norm(r["en"])}
    for e in dev:  # the window's own source and target only (parts also hold prompt headers and context)
        src = e.get("text") or (e["parts"][-1][0] if e.get("parts") else "")
        needles |= {_norm(x) for x in (src + "\n" + e.get("assistant", "")).split("\n")}
    needles = [n for n in needles if len(n) >= DECONTAM_MIN_CHARS]
    texts = [_norm(example_text(e)) for e in train]
    starts, pos = [], 0
    for t in texts:
        starts.append(pos)
        pos += len(t) + 1
    blob = "\x00".join(texts)
    hit, generic = set(), []
    for n in needles:
        found, i = set(), blob.find(n)
        while i != -1:
            found.add(bisect.bisect_right(starts, i) - 1)
            i = blob.find(n, i + 1)
        if len(found) > 200:  # a template or stock phrase, not held-out content
            generic.append((n[:60], len(found)))
            continue
        hit |= found
    if generic:
        print(f"  decontam: skipped generic strings {generic[:5]}")
    tasks = Counter(train[i]["task"] for i in hit)
    print(f"  decontam: {len(needles)} held-out strings, dropped {len(hit)} training examples {dict(tasks)}")
    return [e for i, e in enumerate(train) if i not in hit]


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
    global OUT, LIT_PASSES, PARALLEL_ROWS, CTX_SINGLE, CTX_MIN_SIM, V3, V3B, V3C, KEMEKA, CLEAN, CLEAN_LIT, PARA, DECONTAM, FIT, JUNK, NAME_COPY, NEUTRAL, BIBLE_EN_TOK_ONLY, NUMBERS, LIT_SOURCES
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", action="store_true")
    ap.add_argument("--out", default="v2")
    ap.add_argument("--lit-passes", type=int, default=LIT_PASSES)
    ap.add_argument("--parallel-rows", type=int, default=PARALLEL_ROWS, help="0 = all")
    ap.add_argument("--ctx-single", action="store_true", help="context mostly with 1-sentence targets")
    ap.add_argument("--ctx-min-sim", type=float, default=CTX_MIN_SIM)
    ap.add_argument("--v3", action="store_true", help="add poki Lapo, Tatoeba extra references and Discord")
    ap.add_argument("--v3b", action="store_true", help="v3 + learner texts, less Oz, long windows, OCR-like "
                                                      "input and punctuation restoration")
    ap.add_argument("--v3c", action="store_true", help="v3b with generated name sentences (names/sentences.py)")
    ap.add_argument("--kemeka", action="store_true", help="add lipu Kemeka sense examples (train keywords only)")
    ap.add_argument("--clean", action="store_true", help="v4: drop wiki_parallel and bad silver pairs, tag silver")
    ap.add_argument("--clean-lit", action="store_true", help="skip literature beads judged bad (training only)")
    ap.add_argument("--para", action="store_true", help="shaky paragraphs train whole; drop front matter (training only)")
    ap.add_argument("--decontam", action="store_true", help="drop training examples containing held-out text")
    ap.add_argument("--name-copy", action="store_true", help="swapped Tatoeba names are copied, not anglicized, in tok->en")
    ap.add_argument("--junk", action="store_true", help="scan_junk flags make literature beads junk (training only)")
    ap.add_argument("--fit", action="store_true", help="split or drop training examples over MAX_TOKENS (training only)")
    ap.add_argument("--neutral", action="store_true", help="gender-neutral tok->en training targets (neutralize.py)")
    ap.add_argument("--bible-en-tok", action="store_true", help="biblical text trains en->tok only (needs --para)")
    ap.add_argument("--numbers", action="store_true", help="number drills (tp-dataset/numbers/sentences.py)")
    args = ap.parse_args()
    CLEAN = args.clean
    CLEAN_LIT = args.clean_lit
    PARA = args.para
    DECONTAM = args.decontam
    FIT = args.fit
    JUNK = args.junk
    NAME_COPY = args.name_copy
    NEUTRAL = args.neutral
    BIBLE_EN_TOK_ONLY = args.bible_en_tok
    NUMBERS = args.numbers
    if NEUTRAL:
        for r in map(json.loads, open(NEUTRAL_TABLE)):
            if r["accepted"]:
                NEUTRAL_MAP[r["en"]] = r["neutral"]
        print(f"neutral rewrites loaded: {len(NEUTRAL_MAP)}")
    KEMEKA = args.kemeka
    V3C = args.v3c
    V3B = args.v3b or V3C
    V3 = args.v3 or V3B
    if V3B:
        LIT_SOURCES = LIT_SOURCES + LEARNER_SOURCES
    if V3:
        LIT_SOURCES = LIT_SOURCES + ["poki", "poki_exact"]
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
    if V3C:
        nm, test_names = names_v3c(rng)
    else:
        nm = names(rng, person, synth)
    misc = dictionary_and_mono(rng)
    extra_tests = {}
    if V3:
        print("discord:")
        disc, extra_tests["test_discord"] = discord(rng)
        misc += disc
        extra_tests["test_multiref"] = tatoeba_multiref_test()
    if KEMEKA:
        ktrain, _ = kemeka_split()
        kem = [plain(a, b, r[a], r[b], f"{a}-{b}-sense") for r in ktrain for _ in range(KEMEKA_REPEAT)
               for a, b in (("en", "tok"), ("tok", "en"))]
        misc += kem
        print(f"  kemeka: {len(ktrain)} train examples ({len({r['keyword'] for r in ktrain})} keywords), "
              f"{len(kem)} training rows")
    if NUMBERS:
        nrows = [json.loads(line) for line in open(NUMBERS_FILE)]
        num = [plain(a, b, r[a], r[b], f"{a}-{b}") for r in nrows if r["split"] == "train"
               for a, b in (("tok", "en"), ("en", "tok")) if r["dir"] in ("both", f"{a}-{b}")]
        misc += num
        extra_tests["test_numbers"] = [r for r in nrows if r["split"] == "test"]
        print(f"  numbers: {len(num)} training rows, {len(extra_tests['test_numbers'])} test rows")
    if V3B:
        extra_tests["test_unpunct"] = test_unpunct
        print(f"  unpunctuated passages test: {len(test_unpunct)}")
        print(f"  tatoeba multi-reference test: {len(extra_tests['test_multiref'])} sentences")
    if V3C:
        extra_tests["test_names"] = test_names
    train = lit["train"] + par + nm + misc
    rng.shuffle(train)
    dev = lit["dev"] + [e for e in mt_data.build_examples("dev") if e["task"] in ("tok-en", "en-tok")][:600]
    if DECONTAM:
        train = decontaminate(train, test, dev)
    if FIT:
        train = fit_train(train)
    for name, rows in (("train", train), ("dev", dev), ("test_lit", test), *extra_tests.items()):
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
