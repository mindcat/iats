"""Trusted test set, step 2: local 27B judge of tok/en pairs (vLLM, Qwen3.8-27B-FP8, see discord/judge.py).

    <vllm-python> judge_trusted.py controls     # validate the judge on exact / shuffled / extended pairs first
    <vllm-python> judge_trusted.py candidates   # literature candidates (lit_sent, lit_para), non-leaked

Needs the whole GPU (gpu_memory_utilization 0.9): run when no training job is up.
Writes cache/trusted/judge_<job>.jsonl, appended every BATCH prompts; reruns skip judged ids.
Each row: {id, verdict, score, missing_in_en, missing_in_tok, reason}
  verdict  match     same content; free or idiomatic translation is fine
           partial   one side has a clause / sentence / significant detail the other lacks
           mismatch  different content (misaligned)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "discord"))
import judge as dj  # noqa: E402  (Judge, glossary, load_lexicon)

OUT = os.path.join(HERE, "cache", "trusted")
BATCH = 128

PROMPT = """You are checking a parallel corpus used as a TEST SET for a toki pona <-> English translator.
Decide whether the toki pona text and the English text say the same thing.

toki pona is a minimalist language: one word covers many English words, names are respelled
(jan Towesi = Dorothy, ma Kansa = Kansas), and literary translations are often free. Free wording,
idioms, simplification of a figure of speech, or a respelled or descriptive name (jan Jelo ike = the
Wicked Witch of the West) are NOT problems. What matters is content: events, participants, claims.

toki pona:
{tok}

English:
{en}

Dictionary for the toki pona words used:
{gloss}

Answer with JSON only:
{{"verdict": "match" | "partial" | "mismatch",
  "score": <0.0-1.0, how well the English serves as a reference translation of the toki pona>,
  "missing_in_en": "<content in the toki pona that the English lacks, or empty>",
  "missing_in_tok": "<content in the English that the toki pona lacks, or empty>",
  "reason": "<one short clause>"}}
- match: same content (minor added or dropped words that a fair translator might add or drop are fine).
- partial: one side has a whole clause, sentence or significant detail the other lacks.
- mismatch: mostly different content (a wrong pairing)."""


class Judge(dj.Judge):
    """dj.Judge with a configurable memory share: other projects' jobs may hold a few GB of the L40S."""

    def __init__(self, util):
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams
        self.llm = LLM(dj.MODEL, max_model_len=32768, gpu_memory_utilization=util, enable_prefix_caching=True,
                       max_num_seqs=128, limit_mm_per_prompt={"image": 0, "video": 0})
        self.params = SamplingParams(**dj.SAMPLING)


def items(job):
    if job == "controls":
        return [json.loads(l) for l in open(os.path.join(OUT, "controls.jsonl"))]
    rows = [json.loads(l) for l in open(os.path.join(OUT, "candidates.jsonl"))]
    return [r for r in rows if r["set"] in ("lit_sent", "lit_para") and not r["leak"]]


def main():
    job = sys.argv[1]
    path = os.path.join(OUT, f"judge_{job}.jsonl")
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    todo = [r for r in items(job) if r["id"] not in done]
    print(f"{job}: {len(todo)} to judge ({len(done)} done)", flush=True)
    if not todo:
        return
    lex = dj.load_lexicon()
    judge = Judge(float(os.environ.get("JUDGE_GPU_UTIL", "0.85")))
    for b in range(0, len(todo), BATCH):
        batch = todo[b:b + BATCH]
        prompts = [PROMPT.format(tok=r["tok"], en=r["en"], gloss=dj.glossary([r["tok"]], lex)) for r in batch]
        res = judge.run(prompts)
        with open(path, "a") as f:
            for r, o in zip(batch, res):
                if o is None:
                    continue
                f.write(json.dumps({"id": r["id"], **{k: o.get(k) for k in
                                    ("verdict", "score", "missing_in_en", "missing_in_tok", "reason")},
                                    "model": dj.MODEL}, ensure_ascii=False) + "\n")
        print(f"{min(b + BATCH, len(todo))}/{len(todo)} judged", flush=True)


if __name__ == "__main__":
    main()
