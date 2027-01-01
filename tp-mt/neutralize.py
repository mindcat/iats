"""Gender-neutral tok->en targets. toki pona marks gender only with mije / meli, so when the toki pona has
neither, an English target with he / she / grandfather / waitress ... teaches the model to guess.
The en->tok direction keeps the original English (losing gender there is normal).

  collect   (tp-mt venv)   unique English sentences used as tok->en targets whose toki pona is unmarked and whose
                           English is gendered -> cache/neutral/todo.jsonl
  rewrite   (vLLM python)  minimal rewrite by the local 27B (singular they, grandparent, server, ...), resumable
                           -> cache/neutral/rewrites.jsonl
  validate  (tp-mt venv)   rule checks (only gender words changed, nothing gendered left, length kept) and a
                           spot-check sample -> cache/neutral/table.jsonl, cache/neutral/spot_check.jsonl

build_v2.py --neutral reads table.jsonl (accepted rows only).
"""
import json
import time
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# NEUTRAL_DIR: a separate working directory, e.g. cache/neutral_test for the test-reference rewrite
OUT = os.path.join(HERE, os.environ.get("NEUTRAL_DIR", os.path.join("cache", "neutral")))
LIT = os.path.join(HERE, "..", "tp-dataset", "literature", "aligned")
sys.path.insert(0, HERE)
from gender_check import GENDERED, MARKED, residual_gender  # noqa: E402

NEUTRAL_WORDS = {"they", "them", "their", "theirs", "themselves", "themself", "person", "people", "child", "children",
                 "kid", "kids", "parent", "parents", "grandparent", "grandparents", "grandchild", "grandchildren",
                 "sibling", "siblings", "spouse", "spouses", "partner", "partners", "relative", "relatives",
                 "ruler", "rulers", "monarch", "royal", "noble", "server", "actor", "officer", "adult", "adults",
                 "someone", "everyone", "friend", "friends", "are", "were", "have", "do", "go", "say", "seem", "'re",
                 "'ve", "is", "was", "has", "does", "goes", "says", "seems", "'s",
                 "'t", "'d", "'ll", "'m", "don", "doesn", "aren", "isn", "weren", "wasn", "haven", "hasn", "fisher",
                 "fishers", "cry", "cries", "want", "wants", "like", "likes", "need", "needs", "know", "knows"}


def key(en):
    return re.sub(r"\s+", " ", en.strip())


def collect():
    import mt_data
    seen, todo = set(), []

    def add(tok, en, source):
        k = key(en)
        if not k or k in seen or MARKED.search(tok) or not GENDERED.search(en):
            return
        seen.add(k)
        todo.append({"en": k, "tok": tok.strip(), "source": source})
    for r in mt_data.load_jsonl("parallel.jsonl"):
        if r["split"] == "train" and r["en"] and r["source"] != "wiki_parallel":
            add(r["tok"], r["en"], r["source"])
    for f in sorted(os.listdir(LIT)):
        if f.endswith(".jsonl") and not f.endswith("_gloss.jsonl"):
            for r in map(json.loads, open(os.path.join(LIT, f))):
                if r.get("tok") and r.get("en"):
                    add(r["tok"], r["en"], "lit/" + r["source"])
    # Tatoeba's other English translations of train-split sentences (build_v2 adds them as extra tok->en
    # references under --v3); corpus/parallel.jsonl keeps only one of them
    import build_v2
    alts, norm_key = build_v2.tatoeba_alts()
    split = {norm_key(r["tok"]): (r["split"], r["tok"]) for r in mt_data.load_jsonl("parallel.jsonl")
             if r["source"] == "tatoeba"}
    for k, ens in alts.items():
        sp, tok = split.get(k, (None, None))
        if sp == "train":
            for e in ens:
                add(tok, e, "tatoeba_alt")
    # names/sentences.jsonl: no rewrite needed, sentences.py writes an en_neutral field (singular they)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "todo.jsonl"), "w") as f:
        for t in todo:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(todo), Counter(t["source"].split("/")[0] for t in todo))


def collect_test():
    """Test references for neutral scoring: tok->en references of the trusted set and test_lit whose toki pona
    has no mije/meli. Run with NEUTRAL_DIR=cache/neutral_test so nothing mixes with the training table
    (build_v2 --neutral reads cache/neutral only)."""
    assert os.path.basename(OUT) != "neutral", "set NEUTRAL_DIR=cache/neutral_test"
    seen, todo = set(), []
    for path, src in ((os.path.join(HERE, "cache", "trusted", "test_trusted.jsonl"), "trusted"),
                      (os.path.join(HERE, "cache", "v4e", "test_lit.jsonl"), "test_lit")):
        for r in map(json.loads, open(path)):
            for en in ([r["en"]] if r.get("en") else []) + list(r.get("refs") or []):
                k = key(en)
                if k and k not in seen and not MARKED.search(r["tok"]) and residual_gender(en):
                    seen.add(k)
                    todo.append({"en": k, "tok": r["tok"].strip(), "source": src})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "todo.jsonl"), "w") as f:
        for t in todo:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(todo), Counter(t["source"] for t in todo))


def neutral_refs(directory=None):
    """{normalized English: accepted neutral rewrite} from a validated table (default: cache/neutral_test)."""
    path = os.path.join(directory or os.path.join(HERE, "cache", "neutral_test"), "table.jsonl")
    if not os.path.exists(path):
        return {}
    return {r["en"]: r["neutral"] for r in map(json.loads, open(path)) if r["accepted"]}


PROMPT = """toki pona marks gender only with the words "mije" (male) and "meli" (female). The toki pona below has
neither, so its English translation must not state a gender either. Rewrite the English with the smallest change
that removes every gender the toki pona does not give:
- he/she -> singular they (fix verb agreement: "she is" -> "they are", "he goes" -> "they go"); his/her -> their;
  him/her -> them; himself/herself -> themselves
- grandfather -> grandparent, father/mother -> parent, son/daughter -> child, brother/sister -> sibling,
  husband/wife -> spouse, boy/girl -> child or kid, man/woman -> person, men/women -> people,
  king/queen -> ruler, prince/princess -> royal child, waitress -> server, actress -> actor,
  Mr/Mrs/Miss + name -> the name alone, sir/madam -> drop or "friend"
- keep personal names exactly as they are, even if a name suggests a gender
- change nothing else: same tense, wording, punctuation and sentence count
If a gendered word is used for something that is not a person's gender (e.g. "Mother Nature", "man!" as an
exclamation), you may keep it.

toki pona: {tok}
English: {en}

Answer with JSON only: {{"neutral": "<rewritten English>"}}"""


def parse_neutral(txt):
    """The answer is {"neutral": "..."}. English with dialogue often comes back with unescaped inner
    quotes, which is invalid JSON; fall back to everything between the opening key and the final quote."""
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            v = json.loads(m.group(0))["neutral"]
            return v if isinstance(v, str) and v.strip() else None
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    m = re.search(r'\{\s*"neutral"\s*:\s*"(.*)"\s*\}', txt, re.S)
    return m.group(1).strip() or None if m else None


def restore_quotes(en, neutral):
    """The lenient parse eats a quote mark at either end; put back the ones the original English had."""
    if neutral is None:
        return None
    e = en.strip()
    if e.startswith('"') and not neutral.startswith('"'):
        neutral = '"' + neutral
    if e.endswith('"') and not neutral.endswith('"'):
        neutral = neutral + '"'
    return neutral


def reparse():
    """Re-read stored raw answers with the lenient parser; drop rows still without output so rewrite retries them."""
    path = os.path.join(OUT, "rewrites.jsonl")
    rows = [json.loads(l) for l in open(path)]
    fixed = kept = dropped = 0
    out = []
    for r in rows:
        if r["neutral"] is None and r.get("raw"):
            r["neutral"] = restore_quotes(r["en"], parse_neutral(r["raw"]))
            if r["neutral"]:
                r["raw"] = None
                fixed += 1
        if r["neutral"] is None:
            dropped += 1
            continue
        kept += 1
        out.append(r)
    bak = f"{path}.bak.{time.strftime('%Y%m%d-%H%M%S')}"
    os.replace(path, bak)
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"reparse: {fixed} recovered, {dropped} dropped for retry, {kept} kept (backup {bak})")


def rewrite():
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    todo = [json.loads(l) for l in open(os.path.join(OUT, "todo.jsonl"))]
    path = os.path.join(OUT, "rewrites.jsonl")
    done = {json.loads(l)["en"] for l in open(path)} if os.path.exists(path) else set()
    todo = [t for t in todo if t["en"] not in done]
    print(f"{len(todo)} to rewrite ({len(done)} done)", flush=True)
    model = os.environ.get("NEUTRAL_MODEL", "Qwen/Qwen3.8-27B-FP8")
    # Literature paragraphs reach ~8.3k chars of English, so the prompt plus a same-length answer needs
    # far more than 4096 tokens (the first run died on a 4097-token prompt). Each request gets an output
    # budget scaled to its own English; prompts that still do not fit are recorded as skipped, not fatal.
    MAXLEN = int(os.environ.get("NEUTRAL_MAXLEN", "16384"))
    llm = LLM(model, max_model_len=MAXLEN, gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.85")),
              enable_prefix_caching=True, max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    B = 512
    for b in range(0, len(todo), B):
        batch = todo[b:b + B]
        keep, msgs, params, skipped = [], [], [], []
        for t in batch:
            m = [{"role": "user", "content": PROMPT.format(tok=t["tok"], en=t["en"])}]
            n_in = len(tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True,
                                               enable_thinking=False))
            budget = 2 * len(tok.encode(t["en"])) + 64
            if n_in + budget > MAXLEN:
                skipped.append(t)
                continue
            keep.append(t); msgs.append(m)
            params.append(SamplingParams(temperature=0.0, max_tokens=budget))
        outs = llm.chat(msgs, params, chat_template_kwargs={"enable_thinking": False},
                        use_tqdm=False) if msgs else []
        with open(path, "a") as f:
            for t, o in zip(keep, outs):
                txt = o.outputs[0].text
                neutral = restore_quotes(t["en"], parse_neutral(txt))
                f.write(json.dumps({"en": t["en"], "neutral": neutral, "raw": None if neutral else txt[:300],
                                    "finish": o.outputs[0].finish_reason, "model": model},
                                   ensure_ascii=False) + "\n")
            for t in skipped:
                f.write(json.dumps({"en": t["en"], "neutral": None, "raw": None, "finish": "too_long",
                                    "model": model}, ensure_ascii=False) + "\n")
        print(f"{min(b + B, len(todo))}/{len(todo)}", flush=True)


def rewrite_api():
    """Same rewrite through an OpenAI-compatible server (default: Qwen4 35B-A3B behind the local llama-swap
    router). Only sends requests; the server's own config is left alone. Concurrency matches its max-num-seqs.
    Appends one row per answer as it arrives, so it is resumable."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor, as_completed
    url = os.environ.get("NEUTRAL_URL", "http://127.0.0.1:9292/v1/chat/completions")
    model = os.environ.get("NEUTRAL_API_MODEL", "qwen4-35b-a3b")
    todo = [json.loads(l) for l in open(os.path.join(OUT, "todo.jsonl"))]
    path = os.path.join(OUT, "rewrites.jsonl")
    done = {json.loads(l)["en"] for l in open(path)} if os.path.exists(path) else set()
    todo = [t for t in todo if t["en"] not in done]
    if len(sys.argv) > 2:
        todo = todo[:int(sys.argv[2])]
    print(f"{len(todo)} to rewrite ({len(done)} done) via {model}", flush=True)

    def ask(t):
        body = {"model": model, "temperature": 0.0, "max_tokens": 2 * len(t["en"]) // 3 + 128,
                "messages": [{"role": "user", "content": PROMPT.format(tok=t["tok"], en=t["en"])}],
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=3600) as r:
                    c = json.load(r)["choices"][0]
                return t, c["message"]["content"] or "", c.get("finish_reason")
            except Exception as ex:  # noqa: BLE001
                err = repr(ex)
                time.sleep(5)
        return t, "", "error: " + err[:200]

    n = 0
    with ThreadPoolExecutor(int(os.environ.get("NEUTRAL_CONC", "16"))) as pool, open(path, "a") as f:
        for fut in as_completed([pool.submit(ask, t) for t in todo]):
            t, txt, finish = fut.result()
            neutral = restore_quotes(t["en"], parse_neutral(txt))
            f.write(json.dumps({"en": t["en"], "neutral": neutral, "raw": None if neutral else txt[:300],
                                "finish": finish, "model": model}, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 200 == 0:
                print(f"{n}/{len(todo)}", flush=True)
    print(f"{n}/{len(todo)} done", flush=True)


def words(s):
    # contractions and possessives split off ("he's" -> "he", "'s"; "doesn't" -> "doesn", "'t") so "he's -> they're"
    # is a gender change, not an "other change"
    return re.findall(r"[a-z]+|'(?:s|t|d|ll|m|re|ve)\b", s.lower().replace("’", "'"))


def check(en, neutral):
    """Reasons the rewrite is rejected (empty list = accepted)."""
    if not neutral:
        return ["no output"]
    why = []
    left = residual_gender(neutral)
    if left:
        why.append("still gendered: " + " ".join(left))
    a, b = words(en), words(neutral)
    if not 0.8 <= (len(b) + 1) / (len(a) + 1) <= 1.25:
        why.append("length changed")
    import difflib
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        old, new = a[i1:i2], b[j1:j2]
        def agrees(w):  # plural verb form of a 3rd-singular word that was replaced: tries/try, likes/like, goes/go
            return any(o in (w + "s", w + "es", w[:-1] + "ies") for o in old)
        if any(not GENDERED.fullmatch(w) and w not in NEUTRAL_WORDS and not w.endswith("s") for w in old) or \
                any(w not in NEUTRAL_WORDS and not GENDERED.fullmatch(w) and w not in old
                    and not any(w.startswith(o[:3]) for o in old) and not agrees(w) for w in new):
            why.append(f"other change: {' '.join(old)} -> {' '.join(new)}")
            break
    return why


def validate():
    todo = {t["en"]: t for t in map(json.loads, open(os.path.join(OUT, "todo.jsonl")))}
    rows = []
    for r in map(json.loads, open(os.path.join(OUT, "rewrites.jsonl"))):
        why = check(r["en"], r["neutral"])
        rows.append({**todo.get(r["en"], {}), "neutral": r["neutral"], "accepted": not why, "why": why})
    with open(os.path.join(OUT, "table.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    acc = [r for r in rows if r["accepted"]]
    rej = [r for r in rows if not r["accepted"]]
    print(f"accepted {len(acc)} / {len(rows)}")
    from collections import Counter
    print("rejections:", Counter(w.split(":")[0] for r in rej for w in r["why"][:1]).most_common())
    rng = random.Random(0)
    with open(os.path.join(OUT, "spot_check.jsonl"), "w") as f:
        for r in rng.sample(acc, min(40, len(acc))) + rng.sample(rej, min(10, len(rej))):
            f.write(json.dumps({k: r.get(k) for k in ("tok", "en", "neutral", "accepted", "why")},
                               ensure_ascii=False) + "\n")


if __name__ == "__main__":
    {"collect": collect, "rewrite": rewrite, "reparse": reparse, "collect-test": collect_test, "rewrite-api": rewrite_api, "validate": validate}[sys.argv[1]]()
