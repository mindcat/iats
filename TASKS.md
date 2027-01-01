# Task list (updated 2026-12-23)

The Gregg OCR project shares the GPU (about 14–17 GB). Commit after every step (see memory).

## 0. Compute wins and data fixes (2026-12-23)

- [x] **Decoding** (`eval_decoding.py`; spec in `torch-ios-conv/TRANSLATOR_ON_DEVICE.md`): no-repeat 4-gram for English output, 6-gram for toki pona output. Loops on unpunctuated input drop from 14% to 1%. Literature paragraphs en→tok: 46.0 → 47.5.
- [x] **Back-check reranking** (`rerank.py`): 4 beam candidates, pick by forward + reverse likelihood. Tatoeba tok→en 42.6 → 45.5, literature tok→en +0.8, en→tok +1.1 to +1.5. The confidence score (reverse) catches invented content (Luke 15 AUROC 0.77) but is weak on literature sentences.
- [x] **Bug: tok-punct had no `{text}` slot** from v3b through v4c. About 2k examples per build taught the model to write toki pona from a bare instruction, and punctuation restoration never worked. Fixed in build_v2; existing models are affected.
- [x] **Leaks:** zann.epub is cut to the Zann section and re-aligned (alignment score 0.32 → 0.51). `--decontam` drops 978 training examples containing held-out text. Leaked trusted items: 285 → 0.
- [x] train_mt reports how many examples it drops for `--max-len`.
- [x] **Gender:** `gender_check.py`. Both 0.5B models gender 16% of unmarked Tatoeba sentences and 45–69% of literature, matching the references exactly. `neutralize.py` + `build_v2 --neutral`: 14,768 English targets to rewrite with the 27B (`runs/neutral_queue.sh` waits for 38 GB free; vLLM env at `~/venvs/vllm`). Then validate, and **you spot-check `cache/neutral/spot_check.jsonl`**.
- [x] **Numbers:** `tp-dataset/numbers/sentences.py`. 3.5k drills (nasin nanpa pona tok→en, digits for exact counts en→tok, *mute*/*ale* alone = many/all), with held-out values → `test_numbers.jsonl`. `build_v2 --numbers`.
- [x] **Bible:** `build_v2 --bible-en-tok` (biblical text trains en→tok only).
- [ ] Next cache: `build_v2.py --out v5 --lit-passes 6 --parallel-rows 0 --ctx-single --v3c --clean --clean-lit --para --decontam --junk --fit --name-copy --neutral --bible-en-tok --numbers` (plus `--kemeka`?). NOT before: your trusted-set review, the neutral rewrite validated + spot-checked, and every open data issue fixed. Then the 1.5B run.
- [x] Overfull prompts (2026-12-23): the neutral rewrite died on a 4097-token prompt (fixed: 16k context, per-row budget; 3,542 rows left to rewrite, 38 retries). Training: 128 v4e examples over 1024 tokens were silently dropped by train_mt (whole-chapter screenplay/Passion rows, long wiki continue, a Pepper&Carrot credits list bead). `--fit` cuts them at paragraph breaks or drops them: 0 left over. Dev still has 6 over-long ctx examples (left alone so dev stays comparable).
- [x] Eval: gender rate and neutral-reference chrF++ in eval_trusted (`--rescore` needs no GPU); numbers suite in eval_v2. Neutral test references are queued (`runs/neutral_test_queue.sh`).
- [x] Junk scan (`scan_junk.py`, `--junk`), generated-name gender (`en_neutral`), `--name-copy` (2026-12-31; see LOGBOOK).
- [ ] When the GPU frees up: the queued rewrites run (1,074 Tatoeba alternates, then 746 test references). Then `eval_trusted --rescore` on v3c and v4c for neutral-reference scores, and you spot-check `cache/neutral/spot_check.jsonl`.
- [ ] Later: syllable tokens for names inside cartouches (rule spelling is 0.45).

## 1. Finish the names experiment (v3b vs v3c, 0.5B)

- [x] `tp-dataset/names/sentences.py`: generator. Its output, `names/sentences.jsonl`, has 60k pairs, all passing the grammar check, with 5,906 rows holding held-out names.
- [x] `build_v2.py --v3c`: `cache/v3c` is built (generated names are 12% of training, plus `test_names.jsonl`).
- [x] `eval_v2.py`: new `names2` test on held-out names.
- [x] `runs/v3c-0.5b-align` is trained. All 11 checkpoints are scored, and step-4500 is the best by dev chrF++ (47.6).
- [x] Full tests on v3c@4500: everything except the `unpunct` restore/split part, which was stopped.
- [ ] **Retrain the control `runs/v3b-0.5b-align`.** It was stopped at step ~500, so delete it and start over. Run it alone or with `--grad-ckpt`: it crashed out of memory twice next to other jobs. It takes about 2 hours.
  ```
  cd tp-mt && rm -rf runs/v3b-0.5b-align && .venv/bin/python train_mt.py --model Qwen/Qwen2.5-0.5B-Instruct \
    --data v3b --out runs/v3b-0.5b-align --epochs 2 --label-smoothing 0.1 --align-lambda 0.1 \
    --max-len 1024 --save-every 500 --eval-every 500 --grad-ckpt
  .venv/bin/python ckpt_eval.py runs/v3b-0.5b-align
  .venv/bin/python eval_v2.py runs/v3b-0.5b-align/ckpt/<best> --data v3c --out eval_v3cdata.json
  ```
- [ ] Compare v3b-0.5b and v3c-0.5b on every test. The key question: did names improve without hurting chrF++ elsewhere?
- [ ] If v3c wins, train at 1.5B on **`cache/v3d`**. v3d is exactly v3c plus lipu Kemeka: 1,713 sense pairs × 2 directions × 2 repeats = 6,852 rows, 2.2% of training. The sense test's held-out keywords are excluded. Build command: `build_v2.py --out v3d --lit-passes 6 --parallel-rows 0 --ctx-single --v3c --kemeka`. Training takes about 3 hours, then run `ckpt_eval` and `eval_v2 --data v3d`. The 0.5B control comparison stays v3b vs v3c, without Kemeka.

Results so far (v3c-0.5b@4500, compared with the 1.5B baselines, which are a different model size):

| held-out names test | v2c 1.5B | v3b@4000 1.5B | v3c 0.5B |
|---|---|---|---|
| tok→en: person kept as written | 0.09 | 0.30 | **0.94** |
| tok→en: place in English | 0.56 | 0.54 | **1.00** |
| en→tok: country/language form | 0.69 | 0.77 | **1.00** |
| en→tok: city form | 0.71 | 0.65 | **0.85** |
| en→tok: synthetic person, rule spelling | **0.64** | 0.58 | 0.46 |

- [ ] **Look into this:** the old `names` test still shows tok→en copied = 0.07 for v3c, even though the new test gives 0.94. The old test uses fresh first names in the NetherQuartz templates. Either the model still anglicizes in other sentence frames, or the two tests are scored differently.
- [ ] en→tok rule spelling is weak (0.46). The 0.5B may just be too small, and the 1.5B run will tell. Otherwise, add more en→tok examples without a name list, or a spelling drill ("Spell X in toki pona").

## 1b. Data cleanup (v4)

- [x] `score_pairs.py` + `pair_report.py`: LaBSE and dual cross-entropy scores (v1, v3b) for every pair, written to `cache/pair_scores/table.jsonl`.
- [x] `build_v2.py --clean`: drops wiki_parallel (11,437 rows of machine-translated English with fluent hallucinations) and 1,539 tatoeba_pivot pairs with a "bad" verdict. The 29,903 remaining silver pairs get the prompt prefix `[mt-en] `, which inference never uses. `cache/v4` = v3c settings + `--clean`: 276,292 rows. It is exactly v3c minus 25,952 rows, plus the tag, and every dev and test file is identical. Build command: `build_v2.py --out v4 --lit-passes 6 --parallel-rows 0 --ctx-single --v3c --clean`
- [x] Literature junk: `--clean-lit` skips the 352 "bad" beads in training works and rebuilds the 1,958 affected windows with a separate random generator, so dev and every test file stay byte-identical to v3c. `cache/v4b` = v4 + `--clean-lit`: 276,553 rows. Build command: `build_v2.py --out v4b --lit-passes 6 --parallel-rows 0 --ctx-single --v3c --clean --clean-lit`
- [x] Paragraph level, `--para` (training only): a paragraph bead is "shaky" when any of its sentence beads scores under 0.4, is junk, or the surviving beads don't cover the whole paragraph. A shaky paragraph trains as one unit (1,070 paragraphs replace 4,778 sentence beads). Paragraph beads under 0.3 or matching front matter (ISBN, public domain, "Author of"…) are dropped. Windows are fitted to 1,024 tokens with the real tokenizer: context is dropped first, then the window's tail, and a paragraph too long on its own falls back to its sentences. `cache/v4c` = v4b + `--para`: 267,887 rows. dev and every test file are byte-identical to v3c. Build command: `build_v2.py --out v4c --lit-passes 6 --parallel-rows 0 --ctx-single --v3c --clean --clean-lit --para`
- [ ] Note: train_mt silently drops examples over `--max-len`. That was 335 in v3c and 130 in v4c (mostly `continue` and long parallel rows).
- [ ] A trusted test set (exact sources, a 27B judge and a spot check). **In progress (2026-11-23):**
  - `build_trusted.py`: candidates written to `cache/trusted/candidates.jsonl`, plus judge controls (exact, shuffled and extended pairs). Ecclesiastes is excluded because it's a free abridgement.
  - `judge_trusted.py controls|candidates` uses the vLLM in the old session's scratchpad (`/tmp/claude-1006/-home-maw4678-proj-toki-iats/19bccc58-…/scratchpad/judge/.venv`, which may be cleaned up) at `JUDGE_GPU_UTIL=0.85`.
  - `assemble_trusted.py` gives `test_trusted.jsonl` and `review_sheet.jsonl` (the borderline pairs, for your check: decisions go in `review.jsonl`).
  - `eval_trusted.py <run|ckpt>` scores tatoeba (+post2023), multiref, verse, lit_sent and **lit_para (the paragraph-level test)**.
  - `runs/after_v4c.sh` runs the judge, assembly and ckpt_eval when training ends.
  - **Judge on controls:** of 120 true pairs it calls 95 match and 23 partial. It sorts all 140 shuffled and extended pairs correctly: none are called a match. Rules: keep match or partial at ≥ 0.7; drop mismatch or < 0.5; the borderline rest is excluded unless you keep it.
  - **Current set (judge only):** tatoeba 1390 / lit_sent 436 / lit_para 221 / multiref 178 / verse 27.
  - **Review page:** https://claude.ai/artifact/FFhiNakWuAHteiDBjzF5qo. It has 65 borderline paragraphs, 246 borderline sentences and a 40-item spot check, and decisions go to its db collection `decisions`. To apply them, read them with ArtifactData into `cache/trusted/review.jsonl` (`{id, decision}`), then run `assemble_trusted.py` and `eval_trusted.py`.
  - `runs/eval_trusted_queue.sh` scores v3c@4500 and the best v4c checkpoint on the judge-only set, plus eval_v2 on v4c.
- [ ] **Leaks found by the trusted-set check** (test text inside v4c training): dagon 46 of 76 sentences, amontillado 16, Red Riding Hood 8, Luke 15 5 verses, Tatoeba 166 (mostly the same English sentence under another tok translation), multiref 12. Every existing test shares these, so v3c vs v4c stays fair, but absolute literature scores are inflated. Causes:
  - `literature/raw/stories/tok/zann.epub` is an anthology (*musi nasa tan jan Laka*: Erich Zann + Dagon + Picture in the House), and the whole of it was aligned against Zann's English. So Dagon and Picture toki pona are trained paired with the wrong English (27+ junk beads), and Dagon is a test work. Fix: cut the epub to the *kalama musi pi jan Eli San* section.
  - Monolingual `continue` and `tok-punct` data includes the toki pona of held-out works (luke15, amontillado, meli lili pi len lawa loje, sitata ch04). Fix: exclude TEST_WORKS/DEV_WORKS text from mono.
- [ ] 0.5B: v3c vs v4. **Result (2026-11-24), on the judge-only trusted set, v4c@4000 vs v3c@4500:**
  - **Paragraphs tok→en: +4.3 chrF++** (31.0 vs 26.7; v4c wins in 100% of resamples).
  - Literature sentences tok→en: +0.8 (97%).
  - About even: literature en→tok, paragraphs en→tok and Tatoeba (−0.5 tok→en, not significant). Multiref: −1.7.
  - Dev chrF++ (400 per direction, mostly Tatoeba): 46.6 vs 47.6.
  - Luke 15 tok→en is mostly invented content in both models (0.5B).
  - Old suite (eval_v2, `eval_v4cdata.json`), v4c − v3c: literature tok→en +0.9 to +1.4 (with context, plain, ctx+nm), en→tok flat. Unpunctuated raw +1.5. Tatoeba −0.1/−0.4. Discord −2.0 en→tok / −0.7 tok→en (n=19). Multiref −1.7. Names unchanged except en→tok city 0.85 → 0.80.
  - The scoring queue needs node on its PATH (mise: `~/.local/share/mise/installs/node/22.23.3/bin`) for the grammar check.
  Training details: `runs/v4c-0.5b-align` = v3c settings + `--data v4c --grad-ckpt` (267,757 examples). Compare with v3c@4500 on eval_v2 `--data v4c` (test files identical) and on eval_trusted.

## 2. Pick the app model

- [x] v3b-1.5b is trained, with all checkpoints kept. step-4000 is the best on the tests and roughly matches or beats v2c on everything except names. On unpunctuated input it scores 30.2 chrF++ against 19.4 for v2c, and its output length matches the reference.
- [ ] Decide: v3b@4000 now, or wait for v3c-1.5b.
- [ ] Merge the chosen checkpoint (`merge.py`), then re-export it for Core AI (see 3).

## 3. Core AI (on the device: your side)

- [ ] Smoke test on the Mac: `swift run -c release llm-runner --model .../TokiPonaTranslator --prompt "Hello"`.
- [ ] Apply `torch-ios-conv/coreai/StaticShapeEngine-alignment.patch` to coreai-models `1e59152` and compile it. It hasn't been compiled yet, because the server has no Swift toolchain.
- [ ] Replace the CoreML calls in `IloAnteToki` with `StaticShapeEngine` (see the decode loop in `CORE_AI.md`).
- [ ] On the device, check that every rung loads on the Neural Engine, and note the speed (`llm-benchmark`).
- [ ] After a model is chosen, re-export it on the server: `coreai_align.py <merged> --context 1024`.

## 4. App-side decoding fixes (independent of the model)

- [ ] Split the OCR text into sentences, translating each with the previous 2 sentences as context. Or use v3b's punctuation-restoration task first.
- [ ] Block repeated 4-grams (no-repeat 4-gram) and cap output length at about 2.5× the source.

## 5. Later

- [ ] Context experiments at 0.5B: none / plain / structured / learned soft vectors.
- [ ] Multiple readings: refs / tags / sample-and-group (`readings.py`; top-3 coverage was 0.44 vs 0.31 greedy).
- [ ] Long context, track A: carry a running state across windows (names already decided, who "ona" refers to), plus a document-level test (name consistency, dropped/repeated sentences).
- [ ] Long context, track B: 2–4k-token training examples from whole aligned chapters. Score by aligned sentence pairs plus counts of dropped and unmatched sentences, then preference-tune against repetition and early stopping.
- [ ] Detector: 「 」 quote marks, and point `demo.py` at `glyphs_neg`.
- [ ] Commit (when you ask): the submodule changes in tp-dataset (parse.py, smooth_en.py, places.py, synth.py, sentences.py) and the tp-mt changes (build_v2, eval_v2, train_mt, ckpt_eval, readings). Leave the submodule pointer alone.
- [ ] Clean up: delete the partial `runs/v3b-0.5b-align` before retraining, and check whether `cache/v3b_dry` is gone.
