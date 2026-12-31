# Logbook

What was done, by whom (user or Claude), and how it came out, newest at the bottom.
**Rule: every task gets an entry here when it finishes or fails, committed with the work.**
The open task list is `TASKS.md`; this file is the record.

Entries before 2026-12-23 come from git history and session summaries, so they're coarser.
Dates are commit or session dates.

---

## 2026-03 to 2026-10: glyph recognition and segmentation

- **2026-03-11 (`e71eaab`):** first glyph CNN that recognizes single sitelen pona glyphs. It also works as an
  mlpackage in Swift.
- **2026-10-19 (`f3e4c39`):** everything from the end of the semester committed.
- **2026-10-20 (`6e99ad6`):** glyph CNN v2 with a `not_sitelen_pona` reject class. 99.63% on val, 0.87 MB in CoreML.
- **2026-10-20 (`390e1fa`):** glyph-seg. Synthetic scenes, a YOLOv8 detector and heuristic reading order.

## 2026-10: translator v1 and v2

- **2026-10-20 (`1d3c8f2`):** tp-mt v1.
  - Qwen2.5 with LoRA, translating toki pona to and from English and Chinese.
  - Atomic `<tp:word>` tokens, plus an attention linker (alignment loss).
- **2026-10-27 (`e6f0615`):** tp-mt v2. Adds literature, names and context windows, and drops Chinese
  (tok↔en only).
- **2026-10-27 (tp-dataset `5fb2887`):** literature corpus pipeline (fetch, parse, align) and the name
  tokiponizer.
- **2026-11-01 (`fb6f4fa`):** the model was overfit on Oz. Lang's Oz became test-only.

## 2026-11-01 to 11-02: Discord dataset

- **`9276a8d`:** the kama sona translation-challenge dataset, already anonymized (salted-hash pseudonyms,
  salt discarded).
- **`815b1ce`, `28ba03b`:** English labels for alt-text challenges and tok judgments, from local Qwen3.8 on the L40S.
- **`00d8e55`:** SERVER_HANDOFF notes. Standing rules from them:
  - Run models locally only.
  - Never re-identify anyone.
  - Leave the tp-dataset submodule pointer alone.

## 2026-11 (committed 2026-12-23 as backlog `590964b`): v3 to v4c data and models

- **Builds** (`build_v2.py`):
  - v3, v3b, v3c, v3d: learner texts, long windows, OCR-like unpunctuated input, generated name sentences.
  - `--kemeka`: lipu Kemeka sense examples.
- **Pair scoring** (`score_pairs.py`, `pair_report.py`) and three cleanup flags:
  - `--clean`: drop wiki_parallel and bad pivot pairs; tag silver pairs `[mt-en]`.
  - `--clean-lit`: drop junk literature beads.
  - `--para`: shaky paragraphs train as one unit, fitted to 1024 tokens.
- **Caches built:** v4, v4b, v4c.
- **Trusted test set:** `build_trusted.py`, `judge_trusted.py`, `assemble_trusted.py`, `eval_trusted.py`.
  - Review page: https://claude.ai/artifact/FFhiNakWuAHteiDBjzF5qo
  - **Status:** waiting on the user's review.
- **Training runs:**
  - v3b-1.5b
  - v3c-0.5b
  - **v4c-0.5b-align (2026-11-23, the last training run).** Best checkpoint is step 4000: dev 46.58
    (35.48 tok→en, 57.69 en→tok).
- **v4c@4000 vs v3c@4500 on the trusted set:**
  - Paragraphs tok→en: +4.3 chrF++
  - Literature sentences: +0.8
  - Multiref: −1.7
  - Dev: 46.6 vs 47.6
- **torch-ios-conv (`e97d765`):** Core AI export with the alignment patch, plus on-device notes.

## 2026-12-23: compute wins and data fixes (Claude, from the user's plan items 1, 2, 3, 5)

### Done

- **Task list** (`57b73db`, `417465d`): TASKS.md rewritten, with a section for compute wins and data fixes.
- **Leak fixes** (tp-dataset `d828dbb`, main `5eaa1a4`):
  - `zann.epub` turned out to be a Lovecraft anthology, so it's now cut to the Erich Zann section. Its 27 tok
    paragraphs used to be 125, mean alignment sim went 0.318 → 0.510, and Dagon (a test work) left training.
  - New flag `--decontam` drops training examples that contain held-out text: trusted candidates, test_lit and
    dev. It drops 978 examples, and leaked trusted items go from 285 to 0.
- **Cache v4e:**
  - Command: `--lit-passes 6 --parallel-rows 0 --ctx-single --v3c --clean --clean-lit --para --decontam`.
  - 267,193 rows. Dev and tests are the same as v4c.
  - **Untrained.** There is no v4d; the letter was skipped.
- **Punctuation-prompt bug** (`1206f8c`):
  - The tok-punct prompt had no `{text}` slot from v3b on, so about 2k examples per build had no input. This is
    why punctuation restore never worked.
  - The builder is fixed. Models v3b to v4c still have the bug.
  - eval_v2's punctuation gate also skipped v3c and v4c; fixed too.
- **Decoding grid** (`4e27b1b`, v4c@4000):
  - No-repeat 4-gram for English output: unpunctuated loops 14% → 1%, unpunct raw 29.75 → 30.53.
  - No-repeat 6-gram for toki pona output: literature paragraphs en→tok 46.0 → 47.5.
  - The length cap does nothing.
- **Back-check reranking** (`4e27b1b`). Beam 4, scored by forward plus reverse log-prob.

  | test | greedy | rerank |
  |---|---|---|
  | Tatoeba tok→en | 42.6 | 45.5 |
  | literature sentences tok→en | 26.2 | 27.0 |
  | literature sentences en→tok | 45.3 | 46.8 |
  | Tatoeba en→tok | 65.2 | 66.3 |
  | verse tok→en | 30.2 | 28.8 (a loss) |

  - Confidence AUROC: 0.77 on verse, 0.47 to 0.68 elsewhere.
  - The spec is in TRANSLATOR_ON_DEVICE.md (`cfed59b`).
- **Gender baseline** (`gender_check.py`):
  - On tok sources with no mije/meli, v3c and v4c gender their English 16% of the time on Tatoeba, 45% on
    literature sentences and 62–69% on literature paragraphs.
  - That matches the references, so the models learned it from the English.
  - Reranking doesn't change the rate.
- **New builder flags:**
  - `--neutral` (`a9a169b`): tok→en targets are gender-neutral rewrites, only where the tok has no mije/meli.
  - `--bible-en-tok` (`ca7bedf`): biblical text trains en→tok only.
  - `--numbers` (tp-dataset `8df9241`, main `ca7bedf`):
    - 3,474 drills. tok→en uses nasin nanpa pona; mute and ale alone mean many and all.
    - Produces 3,771 training rows and a 450-row test_numbers set.
- **Benchmark against prior models** (`9b493e9`, `bench_trusted.py`). Trusted post-2023 Tatoeba / literature
  sentences, chrF++:

  | model | tok→en | en→tok | lit tok→en | lit en→tok |
  |---|---|---|---|---|
  | GPT-2 Alpaca | 26.6 | 52.0 | 12.8 | 29.6 |
  | M2M-100 | 36.8 | 58.6 | 19.5 | 37.4 |
  | v4c 0.5B | 40.8 | 63.3 | 26.3 | 45.7 |
  | v3b 1.5B | 44.0 | 65.1 | 27.4 | 46.9 |

- **Name probe:**
  - Ours invent English names for unknown jan X: Mawijo comes out as "Maurice" or "Mao Tzu", where M2M says Mario.
  - Ours say grandfather for mama mama, and He for ona.
  - "ma tomo Paki" is the community's majority form for Paris (122 vs 15 in Tatoeba).

### Fixes after the neutral rewrite crashed ("v5 broke")

- **Crash:** the rewrite with Qwen3.8 27B through offline vLLM did 11,264 of 14,768 rows, then died on a
  4,097-token prompt (the limit was 4096).
- **Second problem:** 124 rows had no output, because unescaped quotes in dialogue broke the JSON answers.
- **Fixes** (`e8b737b`):
  - 16k context and a per-row output budget; rows that are still too long are logged.
  - A lenient parser with quote-mark restore recovered 86 of the 124; the other 38 were retried.
- **Overfull training examples:**
  - train_mt silently dropped 128 v4e examples over 1024 tokens: whole screenplay and Passion chapters, long wiki
    `continue` passages, and a Pepper&Carrot credits-list bead.
  - New flag `--fit` (`b0f3909`) splits them at paragraphs, trims, or drops them. In a dry run on v4e: 56 pieces
    kept, 33 trimmed, 71 dropped, 0 left over the limit.
  - Dev still has 6 over-long context examples, left alone so dev stays comparable.
- **Rest of the rewrite:**
  - Run with Qwen4 35B-A3B through the user's llama-swap router at `127.0.0.1:9292`. Requests only; the router
    config wasn't touched. Code is `54f58ba`.
  - 3,542 rows in about 10 minutes. 142 got HTTP 429 and were retried at concurrency 4.
  - Fixed reparse, which would have reloaded an old backup (`abb9936`).
- **Validation:** 12,964 of 14,768 accepted (27B 88%, Qwen4 86%).
  - Rejected: 1,317 changed something besides gender, 465 still gendered, 21 changed length, 1 had no output.
  - Rejected rows keep their original English.
- **Status:** the user spot-checks `tp-mt/cache/neutral/spot_check.jsonl`.

## 2026-12-30

- **Push:** main (16 commits + this logbook) pushed to mindcat/iats and tp-dataset (4 commits) pushed to
  mindcat/tp-dataset, with the user's OK.
- **This logbook** started.

---

## Gates

- **v5 cache and any v5 training:** NOT until the user's trusted-set review, the neutral spot-check, and every
  data fix are done.
  - Planned command: `build_v2.py --out v5 --lit-passes 6 --parallel-rows 0 --ctx-single --v3c --clean --clean-lit --para --decontam --fit --neutral --bible-en-tok --numbers` (plus `--kemeka`?)
- **1.5B training:** after the user's review.
