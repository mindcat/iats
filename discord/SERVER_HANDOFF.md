# Handoff: kama sona translation-challenge data → L40S

You're picking up the toki pona Discord dataset on the L40S box. Everything below was built and
checked on the Mac. Two jobs are left for you, and **neither needs the images**:

1. **Shorten the English image labels.** Turn each paragraph-length `en_label` into one short sentence.
2. **Prune inaccurate toki pona.** Score the tok captions and translation answers, and flag the
   ones that don't match their source.

Re-running the vision model is **not** in scope. The images aren't in git, and the existing
descriptions are kept as they are.

## What this data is

It comes from the `#translation-challenge` channel of the kama sona Discord server, a toki pona
learning community, covering 2022-08 → 2026-10. A bot posts a challenge several times a week, and
people answer in the post's thread, hiding their answers in spoiler tags (`||…||`). There are two
kinds of challenge:

- **Text challenges.** An English sentence is posted, usually as a quote, and people answer in toki
  pona. A few go the other way: the reverse challenges (tok → en) and the listening challenges (a
  tok audio transcript → en).
- **Image alt-text challenges.** An image is posted and people write toki pona alt text for it. A
  local vision model (`qwen3.8:27b-mlx` via ollama on the Mac) wrote an English description of every
  image. That description is meant to become the English key for each image's array of tok captions.

The end use is training data for the toki pona ↔ English MT work in `tp-mt/`.

## Privacy rules (non-negotiable)

- The data is **already anonymized**. Users are salted-hash pseudonyms, the salt was discarded, and
  no author fields exist in `discord/data/`. Never try to re-identify anyone.
- The only IDs in the data are Discord **message IDs of challenge posts**. They are the join key for
  thread exports. Don't add author information or answer-level IDs.
- `discord/raw/` (the original exports, 750 MB) and `discord/data/images/` (user photos) are
  **gitignored and local to the Mac**. Neither exists on your machine. Don't recreate or commit them.
- Run models **locally on the L40S**. Don't send this text to hosted APIs.

## Files (all in `discord/data/`, all tracked)

| file | rows | schema |
|---|---|---|
| `translation_challenges.jsonl` | 578 (137 have threads) | `id, kind, number, date, has_thread, src_lang ("en"/"tok"), source, responses: [str]` |
| `alt_text.jsonl` | 280 (111 have threads) | `id, kind, number, date, has_thread, images: [path], en_label: str, tok: [str]` |
| `pairs.jsonl` | 4,515 | `en, tok, src_lang ("en"/"tok"/"image"), challenge, kind[, images]` — flattened from the two files above |
| `en_labels.json` | 280 | `{challenge_id: {en_label, model, images}}`, the vision-model cache that `build_dataset.py` merges in |
| `coverage.json`, `COVERAGE.md` | | which challenge threads were exported (about a third so far) |

Scripts in `discord/`:

- **`anonymize.py`**: destructive and Mac-only. Don't run it.
- **`build_dataset.py`**: needs `raw/`, so it's Mac-only. It rebuilds every `.jsonl` from `raw/`
  and `en_labels.json`. **Don't hand-edit those `.jsonl` files**, because the next rebuild on the
  Mac overwrites them. Put your results in new files next to them (see Deliverables).
- **`label_images.py`**: the vision pass. Already done.

The toki pona lexicon is in `tp-dataset/words/*.toml`, one file per word. Each has
`definitions.en`, the `sitelenpona` UCSUR codepoint, and categories. Put the relevant definitions
in any judging prompt, because models are weak at toki pona. `tp-dataset` on `origin/main` also
has `tp_tokenizer.py`, the `<tp:WORD>` tokenizer used by `tp-mt`.

## Job 1: short English labels

The current `en_label` values run to a median of **63 words** (range 25–141). The tok captions
they key run to a median of **13 words** (90th percentile 39). A paragraph is a poor translation
target: an MT model trained on it learns to make things up.

- **Do:** rewrite each `en_labels.json` entry as **one plain sentence of about 8–20 words** that
  states the main subject and action, the way a person would write alt text. Text visible in the
  image belongs only if it's the point of the image, like a sign or a meme caption.
- **Don't:** keep inventories of details, transcribe text wholesale, or add interpretations of
  mood or intent.
- **Keep the paragraph.** The plan is `en_description` (the long one, unchanged) plus `en_label`
  (the new short one).
- **Known failure modes:**
  - **#211:** the label is mostly a transcription of a cereal box's nutrition panel.
  - **#220:** the vision model was **wrong**. The image is the 🥺 pleading-face emoji, and it said
    "surprised/shocked". The humans' captions ("lukin suwi… wile e ijo", "sweet eyes… wants
    something") were right. If most of an image's tok captions agree with each other and
    contradict the description, trust the captions and flag the row (`label_suspect: true`) rather
    than silently copying the error into the short label.

## Job 2: prune inaccurate toki pona

The goal is to **score and flag answers, not delete them**. Pruning happens at pair-building time
using a threshold, so the threshold can be tuned later.

### Alt-text captions (`alt_text.jsonl` → `tok`)

The threads mix real alt text with **jokes and trolling**. #14, for example, has "mi unpa e mama
sina" next to real captions. There are also translator's notes and stray word suggestions.
Captions with fewer than 3 words were already dropped. Judge each caption against the
`en_description`, which carries more information than the short label:

- `ok`: describes the image, even loosely or partly. Brief and partial captions are fine.
- `off`: unrelated to the image, a joke or insult, or meta-commentary.
- `unsure`: you can't tell.

### Translation answers (`translation_challenges.jsonl` → `responses`)

People translate creatively, so a free or idiomatic translation is **correct** in toki pona. Its
120-odd words cover huge semantic ranges, and a lot gets left out. Flag only answers that:

- don't translate the source: a different sentence, only part of it, or a commentary or joke;
- are grammatically broken badly enough to be unreadable;
- are in the wrong language: these were language-checked with a vocabulary heuristic, but that
  has some error.

**Use agreement between answers.** Each challenge has up to about 25 answers, and an answer that
shares almost no content words with the others is suspect.

**Don't penalize:**

- nimi sin or rare words (`kokosila`, `majuna`, `lanpan`, `oko`, …);
- capitalized proper names (`jan Sonja`, `ma Kanata`);
- different but valid word choices;
- answers transliterated from sitelen pona. Those were converted from UCSUR to Latin script, and
  names inside cartouches were rebuilt from the first letter of each word, so they may look odd.

**Sanity check:** before trusting the judge, hand-label about 30 items per task. Report the
agreement and the share flagged. If more than about 20% of answers come out flagged, the judge is
too strict.

## Deliverables

Put these in `discord/data/` and commit them. Don't touch the existing `.jsonl` files.

- `en_labels_short.json`: `{challenge_id: {"en_label": str, "label_suspect": bool, "model": str}}`
- `tok_judgments.jsonl`: one row per judged item:
  `{"challenge": id, "kind": "alt_text"|"translation"|..., "tok": str, "verdict": "ok"|"off"|"unsure", "score": float, "reason": str, "model": str}`.
  Key on `(challenge, tok)`. The text is the identity, so there are no answer IDs.
- A short `discord/L40S_RESULTS.md` covering: the model and settings used, how many items were
  flagged and kept, agreement on the hand-labelled sample, and examples of each verdict.

Merging into `build_dataset.py` will happen on the Mac afterwards. The plan:

- read `en_labels_short.json`, and write `en_label` (short) plus `en_description` (long);
- drop `off` items from `pairs.jsonl`;
- carry the verdicts on the challenge rows.

You can add that merge code to `build_dataset.py` if you like. It must keep working when those
files are missing, and you can't run it end to end without `raw/`.

## Practical notes

- **Model:** a strong instruct model that fits in 48 GB, served with vLLM. For example, a ~30B
  model at 8-bit or AWQ, run in batch. Run it with low temperature and ask for JSON output.
- **Size:** about 280 labels, about 1,835 alt captions and about 2,680 translation answers. That's
  minutes of work on the L40S.
- **Git:** commit straight to `main`, which is the repo's habit. Leave the `tp-dataset` submodule
  pointer alone. End commit messages with this repo's usual session attribution line, if your
  harness supplies one.
- **Future data:** the channel's thread coverage is only about a third (see `COVERAGE.md`). A
  better export may land later, so keep your scripts re-runnable over updated `.jsonl` files and
  make them skip items they've already judged.
