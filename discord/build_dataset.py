"""Build clean training data from the (already anonymized) kama sona #translation-challenge export.

    python build_dataset.py [raw_dir] [out_dir]        # defaults: raw/ data/

Non-destructive: only reads raw/, rewrites data/ from scratch.

Inputs are DiscordChatExporter JSON (+ --media) files: one for the channel, one per thread.
A thread's channel id equals the id of the challenge post it hangs off, which is the join key.

Outputs (data/):
  translation_challenges.jsonl  one row per text challenge (translation / reverse / listening /
                                bonus): the prompt sentence, its language, and every spoilered
                                answer in the target language
  alt_text.jsonl                one row per image alt-text challenge: image paths, an empty
                                en_label for a vision model to fill, and the tok captions
  pairs.jsonl                   flattened {en, tok} rows from both of the above, ready for MT
  en_labels.json                (input, written by label_images.py) vision-model en_label cache
  en_labels_short.json          (input, optional, judge.py) one-sentence en_label + label_suspect;
                                the vision paragraph is kept as en_description
  tok_judgments.jsonl           (input, optional, judge.py) ok/off/unsure per (challenge, text);
                                confident "off" (score < OFF_DROP_SCORE) is left out of pairs.jsonl;
                                verdicts and scores ride along
  images/                       copies of the challenge images, named <challenge id>_<k>.<ext>
  coverage.json, COVERAGE.md    which challenges have thread exports and which are missing
"""

import collections
import glob
import json
import os
import re
import shutil
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS_DIR = os.path.join(HERE, "..", "tp-dataset", "words")

# common words missing from tp-dataset/words (nimi sin, spelling variants)
EXTRA_TP = {"ali", "oko", "lanpan", "majuna", "apeja", "epiku", "kokosila", "linluwi", "pake",
            "powe", "wuwojiti", "isipin", "kapesi", "nimisin", "jami", "melome", "mijomi"}
EN_STOP = set("""the a an of to and in is it that for you i was on with as are be this have not
but at by from or they we he she his her my me your all do so if what there can will just no
one about would like them their when were been has had more who which out up how its our than
then into some could also only even very did am don't i'm it's""".split())

ALT_MIN_WORDS = 3
# judge.py over-flags free translations as "off"; its correct rejections mostly score below this
# (hand check in L40S_RESULTS.md), so only those are dropped and the rest keep their verdict
OFF_DROP_SCORE = 0.15

SPOILER = re.compile(r"\|\|(.+?)\|\|", re.S)
QUOTE_BLOCK = re.compile(r"^>>> .*", re.S | re.M)
QUOTE_LINE = re.compile(r"^> ?.*$", re.M)
CODE_BLOCK = re.compile(r"```.*?```", re.S)
MARKDOWN = re.compile(r"\*\*|__|~~|(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)|`")
UNICODE_SPACE = re.compile(r"[  -​  　⁠⁦-⁩⁨]")
HEADER_NUM = re.compile(r"(\d+)\s*$")
NON_EN_LETTERS = re.compile(r"[áéíóúñçãõâêôàèìòùäöüßøåæœ¿¡]", re.I)


# ----------------------------------------------------------------------- toki pona lexicon

def load_lexicon():
    """word set + UCSUR codepoint -> word, from tp-dataset/words/*.toml"""
    words, ucsur = set(EXTRA_TP), {}
    for path in glob.glob(os.path.join(WORDS_DIR, "*.toml")):
        with open(path, "rb") as f:
            entry = tomllib.load(f)
        words.add(entry["lemma"])
        for glyph in entry.get("sitelenpona", []):
            if len(glyph) == 1:
                ucsur[glyph] = entry["lemma"]
    return words, ucsur


TP_WORDS, UCSUR = load_lexicon()
UCSUR_RANGE = re.compile("[\U000F1900-\U000F19FF]")
CART_OPEN, CART_CLOSE = "\U000F1990", "\U000F1991"
UCSUR_PUNCT = {"\U000F199C": ".", "\U000F199D": ":", "、": ",", "。": ".", "「": '"', "」": '"'}
UCSUR_CONTROL = re.compile("[\U000F1990-\U000F199F\u200d\ufe00-\ufe0f]")


def ucsur_unknown(text):
    """Glyphs outside tp-dataset (nimi sin, ...): transliterating would silently drop words."""
    return [ch for ch in UCSUR_RANGE.findall(text) if ch not in UCSUR and not UCSUR_CONTROL.match(ch)]


def from_ucsur(text):
    """Transliterate sitelen pona UCSUR to latin; cartouches spell names by initials."""
    out, name = [], None
    for ch in text:
        if ch == CART_OPEN:
            name = []
        elif ch == CART_CLOSE:
            if name:
                out.append(" " + "".join(w[0] for w in name).capitalize())
            name = None
        elif ch in UCSUR:
            if name is not None:
                name.append(UCSUR[ch])
            else:
                out.append(" " + UCSUR[ch])
        elif ch in UCSUR_PUNCT:
            out.append(UCSUR_PUNCT[ch])
        elif UCSUR_RANGE.match(ch) or ch == "‍":
            continue  # stacking/scaling controls, unassigned glyphs, ZWJ
        elif name is None:
            out.append(ch)
    return re.sub(r" +", " ", "".join(out)).replace(" .", ".").replace(" :", ":").strip()


def lang_of(text):
    """'tok', 'en', 'mixed' or 'other' from word-level lexicon hits."""
    toks = re.findall(r"[A-Za-z']+", text)
    if not toks:
        return "other"
    # capitalized non-tp words are names (jan Sonja) in toki pona; don't let them count against it
    content = [t.lower() for t in toks if t.lower() in TP_WORDS or not t[0].isupper()]
    if not content:
        content = [t.lower() for t in toks]
    tp = sum(w in TP_WORDS or re.fullmatch(r"a+|n+|m+u+", w) is not None for w in content) / len(content)
    en = sum(w in EN_STOP for w in content) / len(content)
    if tp >= 0.85:
        return "tok"
    if tp <= 0.45 and not NON_EN_LETTERS.search(text) and (en >= 0.12 or len(content) <= 12):
        return "en"
    if tp >= 0.5 and en >= 0.1:
        return "mixed"
    return "other"


def clean(text):
    text = UNICODE_SPACE.sub(" ", text)
    text = MARKDOWN.sub("", text)
    text = re.sub(r"<a?:(\w+):\d+>", "", text)  # custom emoji
    text = re.sub(r"^-# .*$", "", text, flags=re.M)  # discord subtext: translator's notes
    text = re.sub(r"@\w[\w.]*", "@user", text)  # stray handles (pseudonyms, social media credits)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def n_words(text):
    return len(re.findall(r"\w+", text))


# ----------------------------------------------------------------------- answers in a reply

def spoilers(content):
    """Spoilered spans of a reply, with quoted text (someone else's answer) removed and adjacent
    spoilers that are only separated by whitespace/punctuation merged into one answer."""
    content = CODE_BLOCK.sub(lambda m: m.group().strip("`"), content)
    content = QUOTE_BLOCK.sub("", content)
    content = QUOTE_LINE.sub("", content)
    spans, last_end = [], None
    for m in SPOILER.finditer(content):
        between = content[last_end:m.start()] if last_end is not None else None
        if spans and between is not None and not re.search(r"\w", between):
            spans[-1] += "\n" + m.group(1)
        else:
            spans.append(m.group(1))
        last_end = m.end()
    return spans


def answers(content, target):
    """Cleaned answers in the target language from one reply."""
    out = []
    for span in spoilers(content):
        if UCSUR_RANGE.search(span):
            if ucsur_unknown(span):
                continue
            span = from_ucsur(span)
        span = clean(span)
        if not span:
            continue
        lang = lang_of(span)
        if lang == target:
            out.append(span)
        elif lang == "mixed" and "\n" in span:
            # e.g. a tok answer followed by its own en back-translation on the next line
            keep = [ln for ln in span.split("\n") if lang_of(ln) == target]
            if keep:
                out.append("\n".join(keep))
    return out


# ----------------------------------------------------------------------- challenge posts

def classify(msg):
    """(kind, number) for a challenge post in the channel, or None for chatter."""
    first = re.sub(r"[*_#]", "", msg["content"].strip().split("\n")[0]).strip()
    low = first.lower()
    num = HEADER_NUM.search(first)
    num = int(num.group(1)) if num else None
    if "alt" in low and "text" in low and "challenge" in low and num:
        return "alt_text", num
    if low.startswith("reverse translation"):
        return "reverse", num
    if low.startswith("listening comprehension"):
        return "listening", num
    if "bonus" in low and "challenge" in low:
        return "bonus", None
    if "translation challenge" in low and num is not None and "incorrect" not in low:
        return ("biweekly" if low.startswith("biweekly") else "translation"), num
    return None


def prompt_text(msg):
    """The quoted sentence(s) of a challenge post."""
    content = msg["content"]
    block = re.search(r"^>>> (.*)", content, re.S | re.M)
    if block:
        text = block.group(1)
    else:
        text = "\n".join(re.sub(r"^> ?", "", ln) for ln in content.split("\n") if ln.startswith(">"))
    text = SPOILER.sub(r"\1", text)
    return clean(text) or None


def listening_transcript(msg):
    return clean("\n".join(SPOILER.findall(msg["content"]))) or None


def media(msg):
    """Local media paths of a post: attachments, then embed images (link-only posts)."""
    paths = [a["url"] for a in msg["attachments"]]
    for e in msg["embeds"]:
        paths += [x["url"] for x in [e.get("image"), e.get("thumbnail")] + e.get("images", []) if x]
    return [p for p in paths if "_Files/" in p]


def link_or_copy(src, dst):
    """Hardlink so images/ costs no extra disk; copy across filesystems."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def is_image(path):
    return path.lower().rsplit(".", 1)[-1] in {"png", "jpg", "jpeg", "gif", "webp", "avif"}


# ----------------------------------------------------------------------- build

def load(raw):
    channel, threads = None, {}
    for path in glob.glob(os.path.join(raw, "*.json")):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d["channel"]["type"] == "GuildTextChat":
            channel = d
        elif d["channel"]["type"].endswith("Thread"):
            threads[d["channel"]["id"]] = d
    return channel, threads


def replies(thread):
    """Human messages in a thread, minus the copy of the challenge post it opens with."""
    for m in thread["messages"]:
        if m["id"] == thread["channel"]["id"] or m["author"]["isBot"]:
            continue
        if m["type"] in ("Default", "Reply"):
            yield m


def dedupe(xs):
    seen, out = set(), []
    for x in xs:
        key = re.sub(r"[^\w]+", " ", x.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(x)
    return out


def build(raw, out):
    channel, threads = load(raw)
    assert channel, f"no channel export (GuildTextChat) in {raw}"
    img_dir = os.path.join(out, "images")
    shutil.rmtree(img_dir, ignore_errors=True)
    os.makedirs(img_dir)

    labels = {}
    if os.path.exists(os.path.join(out, "en_labels.json")):
        with open(os.path.join(out, "en_labels.json"), encoding="utf-8") as f:
            labels = json.load(f)
    short, verdicts = load_judge_outputs(out)

    text_rows, alt_rows, pairs, dropped = [], [], [], collections.Counter()
    for msg in channel["messages"]:
        kind = classify(msg)
        if not kind:
            continue
        kind, number = kind
        thread = threads.get(msg["id"])
        base = {"id": msg["id"], "kind": kind, "number": number, "date": msg["timestamp"][:10],
                "has_thread": thread is not None}

        if kind == "alt_text":
            images = []
            for local in media(msg):
                src = os.path.join(raw, local)
                if is_image(local) and os.path.exists(src):
                    name = f"{msg['id']}_{len(images)}.{local.rsplit('.', 1)[-1].lower()}"
                    link_or_copy(src, os.path.join(img_dir, name))
                    images.append(f"images/{name}")
            # en spoilers in alt threads are almost all translator's notes, so only tok is kept
            tok = [a for r in (replies(thread) if thread else []) for a in answers(r["content"], "tok")]
            # one-word captions in alt threads are mostly jokes or word suggestions
            tok = [t for t in tok if n_words(t) >= ALT_MIN_WORDS]
            tok = dedupe(tok)
            long_label = labels.get(msg["id"], {}).get("en_label")
            s = short.get(msg["id"], {})
            row = {**base, "images": images, "en_label": s.get("en_label", long_label), "en_description": long_label,
                   "label_suspect": s.get("label_suspect", False), "tok": tok,
                   "verdicts": [verdicts.get((msg["id"], t), {}).get("verdict") for t in tok]}
            if not images:
                dropped["alt_text: no local image"] += 1
            alt_rows.append(row)
            continue

        if kind == "listening":
            source = listening_transcript(msg)
        else:
            source = prompt_text(msg)
        if not source:
            dropped[f"{kind}: no quoted prompt"] += 1
            continue
        src_lang = lang_of(source)
        if src_lang not in ("tok", "en"):
            dropped[f"{kind}: prompt language {src_lang}"] += 1
            continue
        target = "en" if src_lang == "tok" else "tok"
        resp = []
        for r in replies(thread) if thread else []:
            for a in answers(r["content"], target):
                # one- or two-word spoilers in a long discussion are word choices, not translations
                if n_words(a) >= max(2, 0.3 * n_words(source)):
                    resp.append(a)
                else:
                    dropped["answer too short for prompt"] += 1
        resp = dedupe(resp)
        row = {**base, "src_lang": src_lang, "source": source, "responses": resp,
               "verdicts": [verdicts.get((msg["id"], a), {}).get("verdict") for a in resp]}
        text_rows.append(row)
        for a in row["responses"]:
            v = verdicts.get((msg["id"], a))
            if judged_off(v):
                dropped["answer judged off"] += 1
                continue
            pair = {"en": source, "tok": a} if src_lang == "en" else {"en": a, "tok": source}
            pairs.append({**pair, "src_lang": src_lang, "challenge": msg["id"], "kind": kind, **judged(v)})

    for row in alt_rows:
        for t in row["tok"]:
            v = verdicts.get((row["id"], t))
            if judged_off(v):
                dropped["alt caption judged off"] += 1
                continue
            # en_label is null until label_images.py has described this challenge's images
            pairs.append({"en": row["en_label"], "tok": t, "src_lang": "image", "challenge": row["id"],
                          "kind": "alt_text", "images": row["images"], "label_suspect": row["label_suspect"],
                          **judged(v)})

    write_jsonl(os.path.join(out, "translation_challenges.jsonl"), text_rows)
    write_jsonl(os.path.join(out, "alt_text.jsonl"), alt_rows)
    write_jsonl(os.path.join(out, "pairs.jsonl"), pairs)
    orphans = sorted(t["channel"]["name"] for tid, t in threads.items()
                     if tid not in {m["id"] for m in channel["messages"]})
    write_coverage(out, channel, text_rows + alt_rows, orphans, dropped)

    print(f"{len(text_rows)} text challenges ({sum(r['has_thread'] for r in text_rows)} with threads), "
          f"{sum(len(r['responses']) for r in text_rows)} answers")
    print(f"{len(alt_rows)} alt-text challenges ({sum(r['has_thread'] for r in alt_rows)} with threads), "
          f"{sum(len(r['tok']) for r in alt_rows)} tok captions, "
          f"{sum(len(r['images']) for r in alt_rows)} images")
    print(f"{len(pairs)} pair rows; dropped: {dict(dropped)}")


def load_judge_outputs(out):
    """judge.py results if present: ({challenge: short label row}, {(challenge, text): judgment})."""
    short, verdicts = {}, {}
    path = os.path.join(out, "en_labels_short.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            short = json.load(f)
    path = os.path.join(out, "tok_judgments.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                verdicts[r["challenge"], r["tok"]] = r
    return short, verdicts


def judged_off(v):
    return bool(v) and v["verdict"] == "off" and v["score"] < OFF_DROP_SCORE


def judged(v):
    """verdict + score fields for a pair row, so a score threshold can be applied later."""
    return {"verdict": v["verdict"], "score": v["score"]} if v else {}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------- coverage report

def runs(nums):
    """[1,2,3,7,8] -> '1–3, 7–8'"""
    nums, out = sorted(set(nums)), []
    for n in nums:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(f"{a}" if a == b else f"{a}–{b}" for a, b in out) or "none"


def date_runs(rows):
    """Contiguous stretches (in post order) of has_thread / missing, with date spans."""
    out = []
    for r in sorted(rows, key=lambda r: r["date"]):
        if out and out[-1]["has_thread"] == r["has_thread"]:
            out[-1]["to"] = r["date"]
            out[-1]["count"] += 1
        else:
            out.append({"has_thread": r["has_thread"], "from": r["date"], "to": r["date"], "count": 1})
    return out


def write_coverage(out, channel, rows, orphans, dropped):
    by_kind = collections.defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    cov = {"exported_at": channel["exportedAt"],
           "channel_span": [channel["messages"][0]["timestamp"][:10], channel["messages"][-1]["timestamp"][:10]],
           "kinds": {}, "orphan_threads": orphans, "dropped": dict(dropped)}
    for kind, rs in by_kind.items():
        have = [r for r in rs if r["has_thread"]]
        cov["kinds"][kind] = {
            "total": len(rs), "with_thread": len(have),
            "have_numbers": runs(r["number"] for r in have if r["number"] is not None),
            "missing_numbers": runs(r["number"] for r in rs if not r["has_thread"] and r["number"] is not None),
            "missing_ids": [r["id"] for r in rs if not r["has_thread"]],
            "stretches": date_runs(rs),
        }
    with open(os.path.join(out, "coverage.json"), "w", encoding="utf-8") as f:
        json.dump(cov, f, ensure_ascii=False, indent=2)

    md = [f"# Thread coverage\n",
          f"Channel export {cov['exported_at'][:10]}, posts span {cov['channel_span'][0]} → {cov['channel_span'][1]}.",
          "Generated by `build_dataset.py`; missing post ids are in `coverage.json`.\n",
          "| kind | posts | threads exported | have (#) | missing (#) |", "|---|---|---|---|---|"]
    for kind, c in cov["kinds"].items():
        md.append(f"| {kind} | {c['total']} | {c['with_thread']} | {c['have_numbers']} | {c['missing_numbers']} |")
    for kind, c in cov["kinds"].items():
        md.append(f"\n## {kind}\n")
        for s in c["stretches"]:
            mark = "have" if s["has_thread"] else "**missing**"
            md.append(f"- {s['from']} → {s['to']}: {mark} ({s['count']})")
    if orphans:
        md.append(f"\nThreads not attached to any challenge post (ignored): {', '.join(orphans)}")
    with open(os.path.join(out, "COVERAGE.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


if __name__ == "__main__":
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "raw")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "data")
    os.makedirs(out, exist_ok=True)
    build(raw, out)
