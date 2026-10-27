# Agent Execution Plan: tp-mt v2 — Literature, Names, and Context

**Project:** toki pona ↔ English edge translation (`ilo sitelen` backend). This follows on from `agent_execution_plan_architecture_guide.md`, Task 3.
**Scope:** tok→en and en→tok **only**. Chinese is dropped from training, evaluation and export.
**Status of v1 (2026-10-20):**
- Qwen2.5-0.5B with guided alignment ships; Qwen2.5-1.5B is the alternate.
- Both beat M2M-100 and GPT-2 on the post-2023 Tatoeba subset.
- Linker top-1 is 75.7% against an 85% target.

---

## 0. Why v2: what the book test showed (2026-10-26)

We photographed three spreads of the Toki Pona edition of *The Wonderful Wizard of Oz*: `test-photos/`, `demo.py`, `test-photos/results.md`.

- **OCR is close to good enough to use.**
  - Body text reads almost glyph-perfect.
  - The errors are in cartouches: Towasi came out as Towaso or Towast, Kansa as Pansa, and Oz as a bare `O`.
- **Translation is not good enough.** The failure modes are:
  1. **Name hallucination.** `jan T` became "Tom", Toto became "Toby", and `ma Kansa` became France or Brunei. 10.7% of the English training pairs (9,322 of 86,717) contain "Tom", because Tatoeba's English sentences use Tom and Mary as stock names.
  2. **No context.** Each line is translated in isolation. Pronouns, ellipsis and *laso* (blue vs green) can't be resolved.
  3. **Domain mismatch.** About 77% of the parallel data is Tatoeba-style short sentences. Literary prose is essentially absent, and the test split is also Tatoeba, so v1's scores overstate real quality.
  4. **Word-sense guessing.** *soweli* alone came out as fox, bear, mouse, dog and ostrich across the same chapter.
  5. **Monolingual data barely used.** 130k mono rows exist, but at most 40k "continue" examples were trained, and no back-translation was done.

**v2 goals, in priority order:**
1. Literary parallel data.
2. Deterministic, consistent name handling.
3. Document context.
4. Back-translation of high-quality monolingual text.
5. A literary evaluation that reflects real use.

---

## 1. Global changes

- Remove the `zh` directions from:
  - `mt_data.build_examples` (the `tok-zh` and `zh-tok` examples and `define-zh`)
  - `DIRECTIONS` in `eval_mt.py`
  - `compare.py` and `eval_baselines.py`

  Keep `zh` columns in `parallel.jsonl`, but nothing reads them.
- Keep the system prompt, but make it say English only: `"You are ilo ante toki, a careful translator between toki pona and English."`
- Licensing does not constrain source selection, because this is a research project. Still record each source's license in its metadata, for the record.
- New data lives under `tp-dataset/literature/`:
  - raw downloads: `raw/<source>/`
  - parsed text: `parsed/<source>.jsonl`
  - alignment output: `aligned/<source>.jsonl`
- Every row carries `source`, `work`, `chapter`, `para_id` and `sent_id`, so that the context windows in section 5 can be rebuilt.

---

## 2. Phase A — Literature acquisition (`tp-dataset/literature/fetch.py`, `parse_<source>.py`)

Index of further works: <https://sona.pona.la/wiki/Literature> and <https://sona.pona.la/wiki/List_of_works_by_length>. The table below is the first batch. Add more works from the index as you go, prioritizing long translations whose English original is available.

| id | Source | toki pona side | English side | Granularity |
|---|---|---|---|---|
| `potter` | **toki soweli**, 22 Beatrix Potter tales, jan Ke Tami & jan Pulepo: <https://archive.org/details/toki-soweli> | DOCX in `beatrix-potter/sitelen Lasina/DOCX/`. Use DOCX, not PDF: the paragraphs come out clean | Potter originals on Gutenberg / en.wikisource | paragraph → sentence |
| `oz_ketami` | **jan Osawi pi ma Osawi** (unabridged, jan Ke Tami): <https://janketami.wordpress.com/2026/02/22/the-wonderful-wizard-of-oz/>. Blog pages, PDF and EPUB; typeset source is `carmine-cassie/osawi-typeset` on GitHub (the repo has moved: follow the redirect) | EPUB or blog HTML | Gutenberg #55 (Baum) | chapter → paragraph → sentence |
| `oz_lang` | **Sonja Lang edition** (abridged, sitelen pona; the user's physical copy, PDF from the user) | OCR via `demo.py`, then hand correction | The book's own English back-translation after each chapter | **TEST ONLY: never in train or dev** |
| `bible` | **lipu sewi**: <https://github.com/PaulieGlot/lipu-sewi>, `bible/full.md` (`## section: book`, `### book N`, lines `V: ! text`). **Sparse:** only 492 verses translated (2026-10-26: Psalms 138, Genesis 135, Exodus 81, Song of Songs 57, Matthew 30, scattered others) | parse verse ids | World English Bible (public domain, verse-numbered) | verse (exact). Small; worth it only because it's exact and cheap |
| `bible_names` | lipu sewi `names/{people,place,animal}-names.csv` and `religious-terms.csv` (columns: head noun, proper noun, english) | — | — | gold name lexicon (section 4) |
| `sitata` | **jan Sitata** (Siddhartha, jan Kala): <https://wikisource.org/wiki/Jan_Sitata> | wikisource API, per section | Gutenberg #2500 | chapter → paragraph |
| `esopo`, `grimm` | jan Ne: <https://jan-ne.github.io/lipu/Esopo>, <https://jan-ne.github.io/lipu/jan-sama-Kin> | HTML | Aesop / Grimm, public-domain English (Gutenberg) | story → sentence |
| `stories` | Omelas (equa.space), Cask of Amontillado (Google Doc), Blue Carbuncle / Tower of the Elephant / Lovecraft (jan Tene, itch.io), *jan lawa Oliki* (wikisource) | per source | originals | paragraph |
| `lawa_lili` | *jan lawa lili* 2023 (jan-lawa-lili.gitlab.io) and 2014 (web.archive) | HTML | an English *Little Prince* translation | chapter → paragraph. Two tok versions of one English text give a paraphrase signal |
| `pepper` | **Pepper&Carrot** (jan Ke Tami): <https://peppercarrot.com/tp/> | episode SVG/text sources (the project publishes per-language text layers) | official English layer | speech bubble (exact) |
| `micro` | Fingtam / jan Ne, *Toki Pona – English Micro Stories* (Google Doc) | doc export | included | story / paragraph |
| `fingtam` | *akesi seli lili*, *meli olin moli*, *kon jan lon tomo* (PDFs; three difficulty levels each) | PDF text | none | monolingual (back-translation) + graded-difficulty paraphrase triples |
| `storyweaver` | StoryWeaver Toki Pona books and One Book One Life | API / HTML | the English original each was translated from (StoryWeaver links translations to their source) | page (exact) |
| `liputenpo` | **lipu tenpo**, all 44 issues: <https://liputenpo.org/>, source at `github.com/lipu-tenpo/liputenpo.org` (11ty, Markdown) | Markdown | none | monolingual (back-translation) |
| `poki` | poki Lapo / lipu.pona.la, 1,753 works: already in `corpus/raw/poki`; refresh from `kulupu-lapo/poki` | Markdown | none, except works tagged as adaptations | monolingual (back-translation) |
| `kemeka` | **lipu Kemeka**: <https://kemeka.pona.la/>, source at `github.com/pona-la/kemeka.pona.la`; about 300 entries and 450 senses. The data is a Google Sheet, so export it or scrape the built site | — | English headword + sense + example | sense supervision + sense eval (section 7) |

**Parsing rules (all sources):**
- Normalize quotes, keep paragraph breaks, and strip page furniture: chapter numbers, headers, translator notes.
- Split sentences on `.!?:` and quote boundaries with a toki-pona-aware splitter. Never split inside a cartouche name.
- Keep the original punctuation; the tokenizer already handles it.

---

## 3. Phase B — Sentence alignment (`tp-dataset/literature/align.py`)

Exact alignment, where ids exist:
- `bible`: book, chapter and verse.
- `pepper`: bubble id.
- `storyweaver`: page.

Everything else is aligned by translation:
1. **Chapter and story level.** Match by title or order, then sanity-check length ratios. The toki pona/English word ratio is about 1.1–1.6; outliers are abridgments, so flag them.
2. **Paragraph and sentence level.**
   - Translate the toki pona side tok→en with the current best model (v1 1.5B, later the v2 model).
   - Align the translation against the real English with **bertalign** or **vecalign**. Use multilingual sentence embeddings (LaBSE or `paraphrase-multilingual-mpnet`) on *English vs English*. This is the Bleualign idea and avoids needing a toki pona encoder.
   - Allow alignments of 1-1, 1-2, 2-1, 1-3 and 3-1. Keep the paragraph ids.
3. **Filters.**
   - Drop pairs with cosine below a threshold tuned on a hand-checked sample of 200, or with length ratio outside [0.5, 3].
   - Keep the scores in the row.
   - Hand-check 50 random pairs per source and record precision in `aligned/README.md`.
4. **Iterate.** After the first v2 model is trained, realign once with it. The bootstrap alignment improves as the model improves.

**Splits:**
- `oz_lang` is test-only.
- From the other literature, hold out whole works:
  - two Potter tales
  - two Siddhartha chapters
  - one Bible book (e.g. Ruth)
  - two Pepper&Carrot episodes

  These form `test_lit`, plus a matching `dev_lit`.
- Never split a work across train and test.

---

## 4. Phase C — Names (`tp-dataset/names/`)

### 4.1 Rule-based tokiponizer (`names/tokiponize.py`)

Reference: wasona, *Make a name*: <https://wasona.com/en/make-a-name/>.

**Pipeline:**

1. **English → phonemes.** Look the name up in CMUdict (the `cmudict` package). For names not in the dictionary, use a G2P model (`g2p_en`). Also keep a **spelling-based** path: the community often tokiponizes from spelling (Toto → Toto, Kansas → Kansa).
2. **Consonants**, per wasona step 1:
   - b, p, f → p
   - d, t → t
   - g, k, χ, ʁ → k
   - θ → t or s (emit both as candidates)
   - s, z, ʃ, ʒ, tʃ, dʒ → s
   - w, v, ɹ → w
   - r, ɾ, l → l
   - h is deleted
   - m before a consonant → n
3. **Vowels and diphthongs.** Map to a, e, i, o, u, with schwa → a or e (both candidates). Diphthongs become a vowel plus j or w (step 2): Jake → Sejk, Ryan → Wajan, Howard → Awat.
4. **Syllable structure (C)V(N)** (step 3):
   - Every consonant except n must be followed by a vowel.
   - A final consonant is dropped (Thomas → Toma).
   - From a cluster, drop one consonant, e.g. Christopher → Kwistapa → Witapa.
   - n may close a syllable (Benjamin → Pensamin, Humphrey → Anpi).
   - Advanced variant, as an alternative candidate: insert a vowel instead of dropping (Ashley → Asuli, Gwen → Kuwen), or move a consonant (Mikhail → Mikali).
5. **Forbidden syllables** (step 4): wu → u, wo → o, ji → i, ti → si (Timmy → Simi, Woodrow → Uso).
6. **Adjacent vowels** (step 5): insert j or w between them (Nihon → Nion → Nijon).
7. **Clean-up.**
   - Collapse a doubled n.
   - Forbid n before m or n.
   - Capitalize the result.
   - Prefer 2–4 syllables. The rules usually keep the syllable count, or change it by about one.

**Output:** an N-best list. Each candidate carries the choices that produced it (θ→t vs s, which consonant was dropped, drop vs insert a vowel, phoneme path vs spelling path).

**Ranking and evaluation:**
- Learn a small scorer (logistic regression over the choice features) on gold pairs.
- Report top-1 and top-3 exact match per gold set in `names/eval.json`.
- **Target:** top-1 ≥ 60%, top-3 ≥ 85% on held-out gold. The community varies, so a single right answer often doesn't exist.

**Gold name pairs (`names/gold.jsonl`: en, tok, head noun, type, source):**
- lipu sewi name CSVs (people, places, animals, religious terms).
- NetherQuartz `tokipona-proper-names-mt`: 6,440 rows with a `pattern` column. Recover each name pair by matching the `{name}` slot on both sides.
- sona.pona.la name lists: countries, languages, cities ("nimi ma", "nimi toki"), and Linku entries for name-like words.
- Names in the aligned literature: Oz (Towesi/Towasi, Toto, Osawi, Kansa, Enwi, Me…), Potter (Pita, Penjamin…), Siddhartha (Sitata…).
  - Extract them by aligning cartouche spans in toki pona to capitalized spans in English within aligned sentence pairs.
  - Count co-occurrence and keep pairs seen at least twice.
- Note variants: `oz_lang` writes Towasi and `oz_ketami` writes Towesi. Both are valid; the gold format stores multiple accepted forms.

### 4.2 Name sources for synthesis

- US SSA given names and Census surnames (frequency-weighted, top ~20k).
- GeoNames: countries, capitals, and cities above 100k population.
- Fictional and fantasy names: a list scraped from Gutenberg character lists, or names generated with `pali nimi` (github.com/ShyPiano/pali-nimi) for the toki-pona-native direction.

### 4.3 Entity types and head nouns (proper adjectives)

Toki pona names are modifiers: a head noun followed by the name. A deterministic table maps entity type to head noun.

| English entity (spaCy NER / gold) | head | example |
|---|---|---|
| PERSON | jan | jan Towesi |
| GPE country/region | ma | ma Kansa |
| GPE city | ma tomo | ma tomo Pali |
| LANGUAGE | toki | toki Inli |
| NORP (nationality adjective) | modifier of the noun phrase, via ma | pan Kanse / pan pi ma Kanse; "French people" → jan Kanse |
| deity | sewi | sewi Jawe |
| animal character | soweli / waso / akesi / kala / pipi | soweli Toto, waso Jonken |
| ORG | kulupu | kulupu Mosilo |
| WORK_OF_ART / book | lipu | lipu Pipi |

- Learned exceptions come from gold: established names such as Inli, Kanse, Nijon and Mewika override the rules.
- **Descriptive names are translated, not tokiponized**, e.g. Tin Woodman → jan kiwen, Scarecrow → jan pi kasi lili, Wicked Witch of the West → meli wawa ike pi suno pini. The glossary has a `mode` field (`transliterate` or `translate`). Translate-mode entries come from the aligned literature only, never from rules.

### 4.4 Document name table (glossary)

**Built per document (or per paragraph window, for short inputs):**
- **en→tok:**
  - Run spaCy NER over the whole English document.
  - Cluster aliases with string containment, title stripping and coreference (`fastcoref` or spaCy-coref): Dorothy Gale / Dorothy / Miss Gale → one entity.
  - Tokiponize once to get `full` (e.g. `jan Towesi Ke`) and `short` (the distinct part, `jan Towesi`).
  - Look up the head noun by type.
- **tok→en:**
  - Collect the cartouche spans from `TokiPonaTokenizer.word_spans`, keeping the head noun in front of each.
  - If a gold or document glossary exists, map each span to English.
  - Otherwise there is no table, and the model must copy the name through (`jan Towesi` → "Towesi").

**Prompt format** (both directions, inserted before the text):

```
Names:
Dorothy Gale = jan Towesi Ke (short: jan Towesi)
Toto = soweli Toto
Kansas = ma Kansa
```

**First mention vs later mentions:**
- The training targets for en→tok come from real literature, so they naturally follow first-full-then-short.
- For synthetic examples (4.5), generate multi-sentence items in which the first mention uses `full` and later mentions use `short`.

**Deterministic post-processing (`tp-mt/names_post.py`):**
- After generation, any capitalized token within edit distance ≤ 2 of a glossary form, and not itself in the glossary, is rewritten to the closest glossary form.
- In tok→en, a name copied through with no glossary entry is left as is; it is never "corrected" to a common English name.
- Log every rewrite. The rewrite rate is a metric (section 8).

### 4.5 Synthetic name data (`names/synth.py`)

- **Template pairs:** cross NetherQuartz `pattern` templates (and new templates mined from aligned literature by masking names) with the synthesized names. Produce both directions. Target about 60k pairs.
- **Name-only pairs:** `"Translate this name into toki pona: Jennifer"` → `jan Seni` (and the reverse, as a separate task). About 20k, with type hints.
- **Multi-sentence items:** 2–4 sentences with 1–3 entities, to teach first-full/later-short and pronoun continuity.
- **Glossary dropout:** include the `Names:` block in 50% of examples. Without the block, tok→en targets copy the toki pona name (`Towesi`), not an English name.

### 4.6 Tatoeba de-biasing

- Detect English names in Tatoeba pairs with NER and gold. Tom, Mary, John and Alice are the bulk.
- Detect the matching toki pona cartouche (e.g. `jan Ton` / `jan Tomu` for Tom).
- Replace both sides consistently with a freshly sampled name pair from 4.1/4.2, varying gender and origin.
- Cap any single English name at 0.2% of examples.
- Keep 10% of the original names unchanged, so that real Tatoeba usage is still represented.

### 4.7 Tokenizer hooks (`tp-dataset/tp_tokenizer.py`)

- Keep `<cartouche>` wrapping. Add `name_spans()`, which returns (head noun, name, character span) for glossary building and post-processing.
- **Optional experiment (ablation, section 6):** entity placeholders.
  - Replace each glossary entity with `<ent1>`, `<ent2>`… in the source and the target, and substitute it back deterministically after generation.
  - This guarantees consistency, at the cost of losing name semantics (gender, which is a place).
  - Compare against the glossary-in-prompt approach on name accuracy and BLEU/chrF.

---

## 5. Phase D — Context (primary modelling change)

**Training example format** (`mt_data.build_examples_v2`):

```
[system]
[user]  Translate this toki pona text into English.
        Names: ...                         (optional, 50%)
        Context (previous, already translated):
        tok: <s_{i-2}> <s_{i-1}>
        en:  <t_{i-2}> <t_{i-1}>
        Text:
        <s_i> ⟨sep⟩ <s_{i+1}> ⟨sep⟩ ... (1–4 sentences)
[assistant] <t_i> ⟨sep⟩ <t_{i+1}> ...
```

- Windows are sampled from the aligned literature and Pepper&Carrot episodes, which have real document order.
- Mix of window sizes: 30% single sentence, 40% 2–3 sentences, 30% full paragraph up to 4 sentences.
- Context length: 0–2 previous sentence pairs, uniformly.
- Tatoeba and synthetic name items stay single-sentence with no context. They are about 40% of the mix, down from about 95%.
- `⟨sep⟩` is a new special token. It lets per-sentence outputs be split back apart, and lets `linker.py` pool attention per sentence. Mask the context region out of the alignment loss.
- `--max-len` goes from 384 to 1024. The token budget is unchanged; just fewer examples per batch.

**Inference (`demo.py`, app):**
- Translate a paragraph at a time.
- Carry the last two (source, translation) pairs as context.
- Build the name table once per document and update it incrementally as new names appear.

**Export:**
- `llm_module.py` currently uses `max_context=512`; raise it to 1024 for CoreML.
- The KV cache doubles. Check memory on device: 0.5B fp16 KV at 1024 is fine. For 1.5B, keep 768 if needed.
- Re-measure decode latency.

---

## 6. Phase E — Training runs

**Data mix v2 (training examples, approximate):**

| component | share |
|---|---|
| literature windows, both directions | 44% |
| Tatoeba, de-biased | 25% |
| Bible verses (492, upsampled ×2) | <1% |
| synthetic names (templates, name-only, multi-sentence) | 15% |
| dictionary / define / reverse-define (en only) | 5% |
| Kemeka sense examples (section 7) | 2% |
| monolingual "continue" (literature-heavy: lipu tenpo, poki) | 8% |

**Runs:**

| run | base | notes |
|---|---|---|
| `v2-0.5b-align` | Qwen2.5-0.5B-Instruct | `--align-lambda 0.1 --max-len 1024 --grad-ckpt` |
| `v2-1.5b-align` | Qwen2.5-1.5B-Instruct | same settings. This is the deferred 1.5B+align run (~5+ GPU-h; longer at 1024 context) |
| `v2-0.5b-noctx` | 0.5B | ablation: same data, no context or windows |
| `v2-0.5b-ent` | 0.5B | ablation: entity placeholders (4.7) instead of the glossary |

- Warm-start from the v1 tp rows (`tp_rows.pt`) as before.
- Run `linker.py` after each run, and `merge.py` / `export_llm.py` for the winner.

---

## 7. Phase F — Back-translation, round-trip, senses

1. **Back-translation.**
   - Use `v2-1.5b-align` tok→en on lipu tenpo (all issues), poki Lapo, tok.wikipedia, the Fingtam stories and monolingual literature.
   - Translate a paragraph at a time with context, sampling n=4 candidates.
2. **Filtering**, keeping a pair only if all of these pass:
   - round-trip: en→tok of the candidate, compared with the original toki pona, has chrF ≥ τ (τ tuned on `dev_lit`)
   - the Huang & Joo Earley grammar accepts the original toki pona sentence (filters malformed input)
   - length ratio within bounds
3. **Fine-tune.**
   - Add the surviving pairs with an explicit `<bt>` tag in the prompt, used only for en→tok targets, i.e. the real toki pona is always the target.
   - Fine-tune one more stage (1 epoch; BT data ≤ 1:1 with real pairs).
   - Evaluate with and without BT.
4. **Inference reranking (cheap, no training).**
   - For en→tok, sample n=4.
   - Score each by round-trip (tok→en back to the source; chrF + COMET) plus the grammaticality flag.
   - Return the best. Measure the gain on `test_lit`.
5. **Kemeka senses.**
   - Convert each sense into:
     - a contextual en→tok example (English sentence → its toki pona example)
     - a contrastive pair (same English headword, different senses)
   - Hold out 20% of senses as a **sense eval**: translate the English example and check that the expected toki pona content words appear.
6. **Huang & Wu categories.**
   - Use the 27 supersense categories as auxiliary define-style prompts: "Which category does *soweli* belong to? → animal".
   - Re-run `export_embeddings.py` and the Huang & Wu suite to check that silhouette and RSA don't regress.

---

## 8. Phase G — Evaluation (`eval_mt.py` v2)

**Test sets (tok↔en only):**
- `test_tatoeba` (v1 gold split; kept for continuity) and the post-2023 subset
- `test_lit`: the held-out literature works from section 3
- `oz_lang`: the Lang edition, OCR'd and corrected, against its English back-translation. Document-level: translate paragraph by paragraph with context. Also report **end-to-end from photos**: `demo.py` OCR → MT.
- `names_test`: held-out gold names, plus templated sentences with unseen synthesized names
- `sense_test`: Kemeka held-out senses

**Metrics:**
- BLEU and chrF++ (both directions)
- COMET (`Unbabel/wmt22-comet-da`) for tok→en
- Grammaticality rate for en→tok
- **Name accuracy:** exact match of glossary entities in the output; copy-through rate when there is no glossary; a **hallucinated-name rate** (an English name in the output with no source counterpart, e.g. "Tom")
- **Name consistency:** the fraction of documents in which each entity has a single surface form; `names_post.py` rewrite rate
- **Context:** a small contrastive test (ContraPro-style)
  - For pronoun and *laso* blue/green cases in `test_lit`, build pairs where only the context disambiguates.
  - Score the model's likelihood of the correct vs incorrect target.

**Acceptance (v2 ships if all hold vs v1 on the same model size):**
- `test_lit` chrF++ +5 or more in both directions; `oz_lang` COMET better than v1
- Hallucinated-name rate under 2% (v1 on the Oz pages: most names wrong)
- `test_tatoeba` chrF++ within 1 point of v1 (no regression from de-biasing)
- Linker top-1 at least 75% (v1 level); the 1.5B+align run aims for the 85% target

---

## 9. Order of work and GPU budget

1. Section 1 (drop zh) and the `oz_lang` test set (needs the user's PDF): ~0.5 day, CPU.
2. Phase A fetch/parse, in order: Potter, Oz (Ke Tami), Siddhartha, jan Ne, Pepper&Carrot, then the rest; Bible verses and name CSVs alongside (small): ~1–2 days, CPU.
3. Phase C 4.1 tokiponizer + gold + evaluation (before generating anything): ~1 day, CPU.
4. Phase B alignment with the v1 1.5B model: ~2–3 GPU-h of translation.
5. Phase C 4.4–4.7 synthesis and Tatoeba de-biasing; Phase D data format: ~1 day.
6. Phase E runs: 0.5B (~2 GPU-h), 1.5B (~6–8 GPU-h at 1024 context), two 0.5B ablations (~4 GPU-h).
7. Realign with the v2 model (Phase B step 4), then Phase F back-translation (~4–6 GPU-h) and the fine-tune.
8. Phase G evaluation, README results table, merge and export of the winner.

The L40S is shared. Run long jobs in the background with logs under `tp-mt/runs_*.log`, and check that `nvidia-smi` shows it free before starting.

---

## 10. Status and deviations (updated 2026-10-26)

**Done:**
- **zh removed** from training, eval, compare and demo. The system prompt is now stored per run (`run.json` / `tp_vocab.json`); v1 runs fall back to `mt_data.SYSTEM_V1`.
- **Tokiponizer** (`tp-dataset/names/`):
  - Wasona rules over CMUdict and spelling front ends, with a perceptron scorer.
  - Features include agreement between spelling and pronunciation, and a character-trigram LM over the 11,464 distinct names in the corpus.
  - Held-out people's names (`names/eval.json`):

    | Measure | Score |
    |---|---|
    | Exact match, top 1 | 53.8% |
    | Exact match, top 3 | 70.0% |
    | Top 1 within one edit of gold | 71.5% |
    | Gold reachable by the rules | 77.7% |

  - The 60/85 target in 4.1 is not met. Most misses are community variation (Donald → Tona / Tana), so the reachability ceiling is the limit, not the scorer.
- **Literature** (`tp-dataset/literature/`, see its README and `aligned/README.md`):
  - Aligned: Potter, Oz (Ke Tami), Siddhartha Part One, 4 short stories, jan Ne's Aesop and Grimm, Pepper&Carrot (39 episodes, exact), Bible (485 verses, exact), and Kemeka (2,181 example pairs, exact).
  - Monolingual: lipu tenpo (220k words), Omelas, Oliki.
- **Data v2** (`tp-mt/build_v2.py` → `cache/v2`):
  - About 176k examples: literature windows 31%, de-biased parallel 46%, synthetic names 17%, dictionary and monolingual 6%.
  - Tatoeba's Ton ↔ Tom and similar pairs were swapped 4,591 times.
  - Held out for test: 11 works (829 beads). Held out for dev: 4 works.
- **Evaluation:** `eval_v2.py` (Tatoeba, literature plain / ctx / ctx+names, fresh-name suite, stock-name rate, Kemeka sense test).
- **Back-translation and fine-tuning:** `bt.py`, `build_v2.py --ft`, and `train_mt.py --init-run` are ready for Phase F.
- **Name handling and demo:** `names_post.py` (document glossary plus consistency enforcement), wired into `demo.py`, which now translates line by line with context and a Names box.

**Deviations:**
- **Sentence separator:** sentences in a window are separated by newlines rather than a new `⟨sep⟩` token. That avoids new embedding rows and export changes. `ChatEncoder.mark_lines` / `decode_tok` keep the newlines, which `tp.mark` and `tp.decode` drop.
- **No `oz_lang` test set:** the Lang edition PDF is unavailable. The literary test is `test_lit` (held-out works, including two Ke Tami Oz chapters, 12 and 20, which share names with training), plus the photographed pages as a qualitative check.
- **Bible:** only 492 verses are translated, so it is a minor exact-aligned source rather than 10% of the mix.
- **Omelas:** used as monolingual only, because the English text is under copyright and no legitimate copy is online.
- **Epochs:** the first v2 runs use 2 epochs instead of v1's 3, for GPU time.

**v1 baseline on `test_lit`** (0.5B-align, plain prompt): tok→en BLEU 2.5 / chrF++ 20.3; en→tok BLEU 13.9 / chrF++ 38.5. On Tatoeba, the same model scores en→tok BLEU 48.2 / chrF++ 65.0, which shows the domain gap.

**First v2 results (2026-10-26; `tp-mt/compare_v2.py`, decoding with a length cap and `<tp:*>` tokens suppressed for English output):**
- **v2-0.5b vs v1 0.5b on `test_lit`:** tok→en chrF++ 20.3 → 24.9 (BLEU 2.5 → 7.8); en→tok 38.5 → 41.7 (BLEU 13.9 → 20.2).
- **Names:** unknown names copied 6% → 91%; glossary names used verbatim 55% → 99% (tok→en) and 50% → 94% (en→tok); stock names (Tom…) in literature output 0.7% → 0.2%.
- **Regression:** Tatoeba tok→en chrF++ 44.0 → 38.9 and en→tok 65.0 → 62.8, also on name-free sentences (43.0 → 38.0). Likely causes: only 40k of 87k parallel rows were kept, 2 epochs, and a literary style shift.
  - Retrying as `v2b`: all parallel rows, 6 literature passes, 3 epochs.
- **Context is used but the prompt format is miscalibrated.**
  - Test-set loss per token (tok→en): no context 3.48, correct context 3.72, context from the wrong passage 4.00. With context + names: 3.68.
  - So context carries information, but the context prompt costs more than it gains. In training, context mostly came with multi-sentence windows, so the model expects more lines.
  - **Next data revision:** single-sentence targets with context, and context present in more single-sentence examples.
- **Back-translation round 1** (v2-0.5b, 30k sentences → 16.6k kept at chrF ≥ 40) plus Kemeka, as a 1-epoch fine-tune: neutral to slightly negative on literature en→tok (41.7 → 40.4), +1.3 sense chrF. Not adopted. Redo the back-translation with the 1.5B model and a stricter filter.
- **Memorization:** on the photographed Lang Oz pages, v2 sometimes reproduces Baum's English from the Ke Tami training chapters instead of translating the line. Expected with the same book in training. Watch for it when judging the photo test.

**Second round (2026-10-26; full table in `runs/comparison_v2.md`, which is not tracked):**
- **v2-1.5b** (v2 data, 2 epochs):
  - test_lit: tok→en 25.7 (BLEU 8.5), en→tok 43.5 (BLEU 22.0).
  - With context and names: 27.0 / 43.5.
  - Tatoeba: 41.6 / 63.4.
- **v2b-0.5b** (all parallel rows, 6 literature passes, 3 epochs):
  - Tatoeba recovers to 42.4 / 65.0, against v1's 44.0 / 65.0.
  - test_lit is unchanged or better: 24.9 / 42.2.
  - This confirms that most of the regression was the reduced parallel data.
- **v2c-0.5b** (v2b + `--ctx-single`):
  - Even with v2b overall. en→tok with context goes 41.2 → 42.5.
  - The test-set loss with context is still higher than without: tok→en 3.65 plain / 4.05 ctx / 4.39 wrong context, and the v2b numbers are similar. So the miscalibration is not about window length.
  - Current hypothesis: context examples come only from literature, whose loosely aligned beads (similarity ≥ 0.25) teach "context → free paraphrase".
  - To test it: restrict context examples to beads with sim ≥ 0.5, and add context to Pepper&Carrot / Bible / Kemeka-style exact pairs and to Tatoeba-style sentence chains.
- **Back-translation round 2:** v2-1.5b, 40k sentences → 15.5k kept at round-trip chrF ≥ 50. The data is in `cache/v2cft`.
- **Final candidate:** `v2c-1.5b-align` (3 epochs), then `v2cft-1.5b-align` (1-epoch fine-tune on the round-2 back-translation, Kemeka, and replay).
- **Result: `v2c-1.5b-align` is adopted.** It is merged at `tp-mt/runs/v2c-1.5b-align/merged` (best attention-linker layer is 19, 75% top-1) and is the `demo.py` default.
  - Tatoeba: 45.1 / 65.4. That matches v1 1.5B's 45.6 / 65.9, so the regression is gone.
  - test_lit plain: 25.6 (BLEU 9.0) / 43.3 (BLEU 21.8).
  - With context and names: 27.4 / 43.8.
  - Sense hit 56.5%; unknown names copied 91%; glossary names 99% / 95%.
- **Back-translation fine-tune, round 2 (`v2cft-1.5b`):** again no gain. en→tok goes 43.3 → 42.0 and Tatoeba drops slightly. Not adopted. Two attempts at back-translation as a fine-tune have now failed. If it is tried again, mix it into the base training instead (tagged, as in Caswell et al. 2019) rather than fine-tuning afterwards.
- **Photo pages (`test-photos/results_v2c.md`):**
  - Short lines are much better than v1, e.g. "Dorothy had no parents.", "I command all the beasts in the forest.".
  - Longer lines often turn into memorized Baum or Aesop prose, more so with the Names box, which signals that the text is Oz.
  - A same-book test overstates this; it should be checked on a held-out book.
- **v2d-0.5b** (v2c + context only on beads with sim ≥ 0.5): tests the loose-alignment hypothesis.
  - The context penalty in test-set loss shrinks: tok→en plain-vs-ctx gap 0.40 → 0.14, en→tok 0.30 → 0.10.
  - But plain loss gets worse (3.65 → 3.87) and chrF drops slightly everywhere: test_lit 24.9 / 41.4, Tatoeba 41.8 / 64.4.
  - So loose beads explain part of the gap, but filtering them costs more than it gains. Not adopted.
  - Context in the model's input still never beats no context on reference likelihood. The remaining lever is probably more context training data that is exact (more Pepper&Carrot-style sources, or document-level synthetic data).
