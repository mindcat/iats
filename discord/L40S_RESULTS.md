# L40S results: short en labels and tok judgments

Work requested in `SERVER_HANDOFF.md`, run on the L40S (2026-11-01/02). Everything ran locally;
no text went to a hosted API. The tracked `.jsonl` files were not edited.

## Model and settings

- `Qwen/Qwen3.8-27B-FP8` via vLLM 0.32.0 (`LLM.chat`), thinking mode, final JSON parsed after `</think>`.
- Sampling: temperature 0.6, top_p 0.95, top_k 20, max_tokens 16000 (labels/alt ran with 12000).
- `max_model_len` 32768, `max_num_seqs` 128 (the hybrid model only has 169 Mamba cache blocks),
  prefix caching on, `VLLM_USE_FLASHINFER_SAMPLER=0` (no nvcc on the box).
- Every prompt carries the toki pona dictionary glosses (`tp-dataset/words/*.toml`) for the words used.
- Translation prompts also show, per answer, the share of its content words that other answers
  to the same challenge use.
- Script: `judge.py` (`labels`, `alt`, `translation`). Results are appended every 64 prompts;
  reruns skip what is already judged.

| Job | Prompts | Wall time |
|---|---|---|
| short labels | 280 | 16 min |
| alt captions (all captions of an image in one prompt) | 111 | 57 min |
| translation answers (≤ 8 answers per prompt) | 389 | 4 h 55 min |

A first translation pass that put all ~20 answers of a challenge in one prompt lost 71 of
137 outputs to the token limit. With 8 answers per prompt, 97% parsed first time and every
retry parsed.

## Outputs

**`data/en_labels_short.json`**: `{challenge id: {en_label, label_suspect, reason, model}}`.
- 280 labels, median 14 words, range 8–20.
- 7 flagged `label_suspect` (the captions contradict the vision description).
- Examples (suspect):
  - "A dark wet patch on concrete resembles a standing person." The captions identify water, not a shadow.
  - "A SpongeBob meme shows Squidward asking a fish which sin it relishes." The captions consistently name Squidward.
  - "A cute yellow emoji face has big eyes and seems to want something." The captions mostly say the face wants something.

**`data/tok_judgments.jsonl`**: one row per `(challenge, tok)`: `{challenge, kind, tok, verdict, score, reason, model}`.

| kind | judged | ok | off | unsure | off with score < 0.15 |
|---|---|---|---|---|---|
| alt_text | 1835 | 1540 (83.9%) | 247 (13.5%) | 48 (2.6%) | 136 (7.4%) |
| translation + reverse | 2680 | 2049 (76.5%) | 454 (16.9%) | 177 (6.6%) | 148 (5.5%) |

Both raw "off" rates are under the handoff's ~20% "too strict" line. The hand check below
shows the judge still over-flags free translations.

## Agreement with hand labels

I labelled a blind random sample (seed 679) of 30 items per task before looking at the model output.

- **Labels, 29/30.** Both flagged #187 as suspect. The model also flagged #271, which I had
  passed. On re-reading, the model is right: the captions say Squidward asks the question.
- **Alt captions, 24/30.** In all 6 disagreements the model was stricter:
  - 4 where I said ok and it said off. Two are jokes about the image that I had let through:
    - "sina o pana e pan tawa mi a! ala la, mi moli e sina!"
    - "mi pakala e jan moli tawa"
  - 2 differ only between unsure and off.
- **Translation answers, 21/30.** Again the model was stricter in every disagreement:
  - 5 where I said ok and it said off, 3 where I said ok and it said unsure, 1 where I said unsure and it said off.
  - The rejected answers were loose but valid translations:
    - *You are what you eat* → "moku jan li nasin e jan."
    - *When spiders weave together, they can bind a lion* → "pipi mute li pali la, soweli suli li awen".

Precision check on the judge's translation rejections: I read 25 random answers it marked "off".

| My call | Count | Scores |
|---|---|---|
| correctly off (wrong meaning, meta-comment, unreadable) | ~9 | mostly ≤ 0.15 |
| actually acceptable free translations | ~8 | mostly 0.2–0.35 |
| borderline | ~8 | mixed |

So `build_dataset.py` drops only confident rejections: `verdict == "off"` and
`score < OFF_DROP_SCORE` (0.15).
- That removes 7.4% of alt captions and 5.5% of translation answers.
- The other "off" and "unsure" rows stay in `pairs.jsonl` with their `verdict` and `score`, so
  training can weight them or apply a different threshold.
- In the hand samples, the 0.15 cut drops 3 alt and 2 translation items:
  - 1 alt caption I called off and 1 I was unsure about;
  - 1 translation I was unsure about;
  - 1 alt caption and 1 translation I had accepted.

## Examples

Alt captions (image label → caption → judge reason):
- **ok 0.78**: *A deer stands on a grassy slope looking down into a hole where a fox peeks out.* →
  "soweli alasa li lon lupa soweli suli li lukin e ona lupa". The reason given: animal in hole and big animal looking at it.
- **unsure 0.35**: *A gray pigeon stands beside a small twig nest containing a single white egg.* →
  "ona li alasa❤️". The reason given: too vague to identify.
- **off 0.05**: *A cute cartoon cat wearing a colorful cap holds a rainbow-swirled lollipop.* →
  "ale li pona... anu seme?". The reason given: a general comment, not a description.

Translation answers (source → answer → judge reason):
- **ok 0.85**: *Oh really? We'll see about that...* → "ni li lon anu seme? tenpo kama la, mi sona".
- **unsure 0.5**: *Do not steal the ducks! You may borrow ducks but please return them by 5PM* →
  "o lanpan ala a e waso! sina ken jo e waso, taso o pana sin e ona lon tenpo suli #LLLT". The reason given: the 5PM time is unclear.
- **off 0.05**: *You can run, but you can't hide!* → "ken weka sina li ken sina ala e selo!". The reason given: unreadable, wrong meaning.
- **off 0.25, kept**: *When spiders weave together, they can bind a lion.* → "jan mute pi wawa lili li ken
  utala pona e jan lili pi wawa mute". This is an idiomatic rendering the judge rejected for not mentioning spiders.

## Notes for next time

- The prompt already says free translations are correct, but the model still demands the
  source's specifics. If this is re-run, the cheaper fix is a score threshold, not a new prompt.
  A prompt change would need another ~5 h run.
- Thinking is the cost: ~8k reasoning tokens per 8-answer prompt at ~200 tok/s aggregate. A
  no-thinking pass would be several times faster but would not match these verdicts.
- `build_dataset.py` was not run here (it needs `raw/`). Run it on the Mac to regenerate
  `alt_text.jsonl` / `translation_challenges.jsonl` / `pairs.jsonl` with the new fields.
