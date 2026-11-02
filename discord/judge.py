"""Short English labels and toki pona answer judgments with a local LLM (see SERVER_HANDOFF.md).

    python judge.py labels       # data/en_labels.json -> data/en_labels_short.json
    python judge.py alt          # alt_text.jsonl captions -> data/tok_judgments.jsonl
    python judge.py translation  # translation_challenges.jsonl answers -> data/tok_judgments.jsonl
    python judge.py all

Reads the tracked .jsonl files and never edits them. Re-runnable: items already in the output
files are skipped, so only new challenges / answers are judged after a fresh export.
Run `labels` before `alt`: caption judging uses the short label and its label_suspect flag.

Needs vLLM and a GPU; runs fully locally (no hosted APIs).
"""

import glob
import json
import os
import re
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
WORDS_DIR = os.path.join(HERE, "..", "tp-dataset", "words")
LABELS_OUT = os.path.join(DATA, "en_labels_short.json")
JUDGE_OUT = os.path.join(DATA, "tok_judgments.jsonl")

MODEL = os.environ.get("JUDGE_MODEL", "Qwen/Qwen3.8-27B-FP8")
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=16000)  # Qwen thinking-mode defaults
CHUNK = 8   # texts per judging prompt; ~20 per prompt often ran out of tokens while reasoning
BATCH = 64  # prompts per vLLM call; results are appended to the output after every batch
TP_WORD = re.compile(r"\b[a-z]+\b")


def load_jsonl(name):
    with open(os.path.join(DATA, name)) as f:
        return [json.loads(line) for line in f]


def load_lexicon():
    lex = {}
    for path in glob.glob(os.path.join(WORDS_DIR, "*.toml")):
        with open(path, "rb") as f:
            entry = tomllib.load(f)
        lex[entry["lemma"]] = entry.get("definitions", {}).get("en", "")
    return lex


def glossary(texts, lex):
    """Definitions of the toki pona words used in texts; unknown lowercase words listed as possible nimi sin."""
    used = {w for t in texts for w in TP_WORD.findall(t)}
    known = sorted(w for w in used if w in lex)
    unknown = sorted(w for w in used if w not in lex and len(w) > 2)
    lines = [f"{w}: {lex[w]}" for w in known]
    if unknown:
        lines.append("Not in the dictionary (rare words / nimi sin / non-toki-pona — do not penalize rare toki pona words): "
                     + ", ".join(unknown[:60]))
    return "\n".join(lines)


def final_json(text):
    """The JSON object after the model's reasoning."""
    text = text.split("</think>")[-1]
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else None


class Judge:
    def __init__(self):
        # FlashInfer's top-k/top-p sampler JIT-compiles with nvcc, which the L40S box doesn't have
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams
        self.llm = LLM(MODEL, max_model_len=32768, gpu_memory_utilization=0.9, enable_prefix_caching=True, max_num_seqs=128,
                       limit_mm_per_prompt={"image": 0, "video": 0})
        self.params = SamplingParams(**SAMPLING)

    def run(self, prompts, retries=2):
        """[str] -> [dict | None]; prompts whose output is not valid JSON are retried."""
        out = [None] * len(prompts)
        todo = list(range(len(prompts)))
        for _ in range(retries + 1):
            if not todo:
                break
            msgs = [[{"role": "user", "content": prompts[i]}] for i in todo]
            gens = self.llm.chat(msgs, self.params, use_tqdm=True)
            failed = []
            truncated = sum(g.outputs[0].finish_reason == "length" for g in gens)
            for i, g in zip(todo, gens):
                try:
                    out[i] = final_json(g.outputs[0].text)
                except json.JSONDecodeError:
                    out[i] = None
                if out[i] is None:
                    failed.append(i)
            print(f"{len(gens) - len(failed)}/{len(gens)} parsed, {truncated} hit max_tokens", flush=True)
            todo = failed
        return out


# ------------------------------------------------------------------------------- job 1

LABEL_PROMPT = """You are writing alt text for an image posted to a toki pona learning community.

You cannot see the image. You have (1) a long English description written by a vision model, which
is usually right but sometimes wrong, and (2) alt text that community members wrote in toki pona
(with a dictionary of the words they used). Most captions are sincere; a few are jokes.

Long description:
{description}

Toki pona captions ({n}):
{captions}

Dictionary:
{gloss}

Task:
1. Write ONE plain English sentence of about 8-20 words stating the image's main subject and action,
   the way a person writes alt text. No inventories of details, no wholesale transcription of text
   (mention visible text only if it is the point, e.g. a sign or a meme caption), no interpretation
   of mood or intent beyond what is obvious.
2. If most captions agree with each other and clearly contradict the description on the main point
   (e.g. which emotion a face shows, what the object is), trust the captions for the sentence and set
   label_suspect to true. Partial or vague captions are not a contradiction. With no captions, set false.

Answer with JSON only: {{"en_label": "...", "label_suspect": true|false, "reason": "one short clause"}}"""


def job_labels(judge, lex):
    labels = json.load(open(os.path.join(DATA, "en_labels.json")))
    alt = {r["id"]: r for r in load_jsonl("alt_text.jsonl")}
    done = json.load(open(LABELS_OUT)) if os.path.exists(LABELS_OUT) else {}
    todo = [cid for cid, v in labels.items() if cid not in done and v.get("en_label")]
    prompts = []
    for cid in todo:
        caps = alt.get(cid, {}).get("tok", [])
        prompts.append(LABEL_PROMPT.format(
            description=labels[cid]["en_label"], n=len(caps),
            captions="\n".join(f"- {c}".replace("\n", " / ") for c in caps) or "(none)",
            gloss=glossary(caps, lex) or "(none)"))
    print(f"labels: {len(todo)} to do, {len(done)} done", flush=True)
    for b in range(0, len(todo), BATCH):  # rewrite the file after every batch
        for cid, res in zip(todo[b:b + BATCH], judge.run(prompts[b:b + BATCH])):
            if res and res.get("en_label"):
                done[cid] = {"en_label": res["en_label"].strip(), "label_suspect": bool(res.get("label_suspect")),
                             "reason": res.get("reason", ""), "model": MODEL}
        with open(LABELS_OUT, "w") as f:
            json.dump(done, f, ensure_ascii=False, indent=1)
    print(f"labels: {len(done)} written, {sum(v['label_suspect'] for v in done.values())} suspect")


# ------------------------------------------------------------------------------- job 2

ALT_PROMPT = """You are checking alt-text captions written in toki pona by members of a learning community.

Image (English, from a vision model; it may be wrong when the captions consistently disagree):
{description}
Short label: {label}{suspect}

Dictionary for the words used:
{gloss}

Captions:
{items}

For each caption give a verdict:
- "ok": describes the image, even loosely, partly, briefly or creatively. Mentioning a resemblance
  the image really has (e.g. a shape that looks like a sitelen pona glyph) is fine.
- "off": unrelated to the image, a joke or insult aimed at someone, meta-commentary (notes about the
  translation, word suggestions, chatting), or not toki pona.
- "unsure": you cannot tell.
Do not penalize rare words, nimi sin, proper names, or odd-looking names (some were transliterated
from sitelen pona). Judge meaning, not style.
score = your probability (0-1) that the caption is genuine alt text for this image.

Answer with JSON only:
{{"items": [{{"i": 1, "verdict": "ok"|"off"|"unsure", "score": 0.0-1.0, "reason": "short clause"}}, ...]}}"""

TR_PROMPT = """You are checking answers to a translation challenge in a toki pona learning community.

Source ({src_lang}): {source}

Dictionary for the toki pona words used:
{gloss}

Answers ({tgt_lang}), with the share of each answer's content words that the other answers to this
challenge (not all shown here) also use:
{items}

Toki pona has ~130 words with very broad meanings, so free, idiomatic or simplified translations are
CORRECT, and dropping minor details is normal. Flag an answer as "off" only if it:
- does not translate the source (a different sentence, only a small fragment of it, commentary, a joke);
- is grammatically broken badly enough to be unreadable;
- is in the wrong language.
Low overlap with other answers is a hint, not proof. Do not penalize rare words, nimi sin, proper
names (jan Sonja, ma Kanata), different valid word choices, or odd-looking names (some answers were
transliterated from sitelen pona). Use "unsure" when you cannot tell.
score = your probability (0-1) that the answer is an acceptable translation of the source.

Answer with JSON only:
{{"items": [{{"i": 1, "verdict": "ok"|"off"|"unsure", "score": 0.0-1.0, "reason": "short clause"}}, ...]}}"""


def overlap(texts):
    """Per text: share of its content words (len > 1) found in at least one other text."""
    sets = [set(TP_WORD.findall(t.lower())) - {"li", "e", "la", "pi", "o", "a"} for t in texts]
    out = []
    for i, s in enumerate(sets):
        others = set().union(*(sets[:i] + sets[i + 1:])) if len(sets) > 1 else set()
        out.append(round(len(s & others) / len(s), 2) if s else 0.0)
    return out


def load_judged():
    if not os.path.exists(JUDGE_OUT):
        return set()
    with open(JUDGE_OUT) as f:
        return {(r["challenge"], r["tok"]) for r in map(json.loads, f)}


def write_judgments(rows):
    with open(JUDGE_OUT, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def collect(groups, judge, make_prompt):
    """groups: [(challenge_id, kind, [text])]; judges the unjudged texts CHUNK per prompt.

    make_prompt(group, idx) gets the whole group and the indices of the texts to judge.
    Results are appended after every BATCH prompts, so an interrupted run loses at most one batch."""
    judged = load_judged()
    jobs = []
    for g in groups:
        idx = [i for i, t in enumerate(g[2]) if (g[0], t) not in judged]
        jobs += [(g, idx[k:k + CHUNK]) for k in range(0, len(idx), CHUNK)]
    print(f"{len(jobs)} prompts to judge", flush=True)
    written = missing = 0
    for b in range(0, len(jobs), BATCH):
        batch = jobs[b:b + BATCH]
        rows = []
        for ((cid, kind, texts), idx), res in zip(batch, judge.run([make_prompt(g, idx) for g, idx in batch])):
            by_i = {it.get("i"): it for it in (res or {}).get("items", []) if isinstance(it, dict)}
            for n, i in enumerate(idx, 1):
                it = by_i.get(n)
                if it is None or it.get("verdict") not in ("ok", "off", "unsure"):
                    missing += 1
                    continue  # left for the next run
                rows.append({"challenge": cid, "kind": kind, "tok": texts[i], "verdict": it["verdict"],
                             "score": float(it.get("score", 0.5)), "reason": it.get("reason", ""), "model": MODEL})
        write_judgments(rows)
        written += len(rows)
        print(f"batch {b // BATCH + 1}/{-(-len(jobs) // BATCH)}: {written} rows written, {missing} unanswered", flush=True)


def job_alt(judge, lex):
    labels = json.load(open(os.path.join(DATA, "en_labels.json")))
    short = json.load(open(LABELS_OUT)) if os.path.exists(LABELS_OUT) else {}
    groups = [(r["id"], "alt_text", r["tok"]) for r in load_jsonl("alt_text.jsonl") if r["tok"]]

    def prompt(g, idx):
        cid, _, caps = g
        caps = [caps[i] for i in idx]
        s = short.get(cid, {})
        return ALT_PROMPT.format(
            description=labels.get(cid, {}).get("en_label") or "(none)", label=s.get("en_label", "(none)"),
            suspect=" (flagged: the captions contradict the description; trust the captions' consensus)"
            if s.get("label_suspect") else "",
            gloss=glossary(caps, lex), items="\n".join(f"{i}. {c}".replace("\n", " / ") for i, c in enumerate(caps, 1)))
    collect(groups, judge, prompt)


def job_translation(judge, lex):
    rows = [r for r in load_jsonl("translation_challenges.jsonl") if r["responses"]]
    groups = [(r["id"], r["kind"], r["responses"]) for r in rows]
    meta = {r["id"]: r for r in rows}
    names = {"en": "English", "tok": "toki pona"}

    def prompt(g, idx):
        cid, _, answers = g
        r = meta[cid]
        tgt = "en" if r["src_lang"] == "tok" else "tok"
        ov = overlap(answers) if tgt == "tok" else [None] * len(answers)  # over all answers, not just this chunk
        answers, ov = [answers[i] for i in idx], [ov[i] for i in idx]
        items = "\n".join(f"{i}. {a}".replace("\n", " / ") + (f"   [overlap {o}]" if o is not None else "")
                          for i, (a, o) in enumerate(zip(answers, ov), 1))
        tp_texts = answers if tgt == "tok" else [r["source"]]
        return TR_PROMPT.format(src_lang=names[r["src_lang"]], source=r["source"].replace("\n", " / "),
                                tgt_lang=names[tgt], gloss=glossary(tp_texts, lex), items=items)
    collect(groups, judge, prompt)


def main():
    jobs = sys.argv[1:] or ["all"]
    if "all" in jobs:
        jobs = ["labels", "alt", "translation"]
    lex = load_lexicon()
    judge = Judge()
    for job in jobs:
        {"labels": job_labels, "alt": job_alt, "translation": job_translation}[job](judge, lex)


if __name__ == "__main__":
    main()
