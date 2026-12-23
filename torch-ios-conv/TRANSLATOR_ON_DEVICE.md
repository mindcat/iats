# TokiPonaTranslator on iOS: issues and options

Status as of 2026-11-02. Device: iPhone 17 (iPhone18,3) running **iOS 27 beta (24A5390f)**, built with Xcode 26.6.
Model: `tp-mt/runs/v2c-1.5b-align/merged` (Qwen2.5-1.5B-Instruct fine-tune, 28 layers, 12 q heads / 2 kv heads,
head_dim 128, vocab 151936, `<tp:*>` tokens at 151665–151798, cartouche 151799/151800, linker layer `[19]`).

## What works

- **Glyph classifier**: `SitelenPonaClassifier.mlpackage` replaced `SitelenPonaModel` in `IloLukin.swift` and the
  Xcode project. The input/output contract is unchanged. `not_sitelen_pona` just never matches a lemma.
- **Swift inference** (`ilo sitelen/IloAnteToki.swift`):
  - Qwen2 byte-level BPE. IDs match HF `tokenizers` exactly, including cartouches, digits and unicode.
  - The `tp_tokenizer.mark/decode` port.
  - The `mt_data` chat prompt and greedy decoding with the `eval_mt` length cap.
  - A word-level linker matrix built from the `alignment` output.
- **The linker output is good.** On a Mac, using the original flexible export:
  - tok→en: `Workers→jan`, `of→pi`, `world,→ma/ale`, `eat→moku`, `Sonia→Sonja`, `is→li`, `good.→pona.`
  - en→tok: `kili→fruit`, `suwi→sweet`
- **UI** (`LukinTokiAnte.swift`):
  - Translation runs after a 500 ms debounce and streams partial output.
  - The swap button also swaps the texts.
  - The real linker matrix replaces the mock only when the on-screen words match the last translation.

## Issues hit, in order

### 1. Flexible-shape export crashes on iOS, on every compute unit

The original export (`export_llm.py`, `RangeDim` q and end) runs fine on macOS. On iOS it aborts inside MPSGraph:

```
model.mil:433: error: 'mps.multiply' op operands don't have broadcast-compatible shapes
MPSRuntime.mm:1515: failed assertion `shape for TensorData is not static'
  (GPURegionRuntime::allocateTensorDataForValue -> MTLReportFailure, com.apple.coreml.DefaultAsyncPredictionQueue)
```

- **Cause:** `model.mil:433` is the RoPE multiply `q * cos`. In `Qwen2Export.forward`, `pos = arange(q_len) + start`
  and `start = causal_mask.shape[-1] - q_len`. So the cos/sin tables come from `range_1d` of a runtime shape, and
  MPSGraph can't prove they broadcast against `q` when it specializes a new shape.
- **Per compute unit on the device:**
  - `cpuAndGPU` and `all`: crash on the first prediction.
  - `cpuAndNeuralEngine`: crashes during load. The ANE can't take flexible shapes, so it falls back to the same MPSGraph path.
  - `cpuOnly`: 2 sentences worked (~0.9 s each), then it crashed on a longer prefill. It's shape-dependent.

### 2. Every new shape gets re-specialized, which costs disk and memory

- Each new `(q, end)` pair compiles a new specialization. One typing session dirtied **17.18 GB of file-backed memory
  in 261 s** (a `diskwrites_resource` report).
- Feeding the prompt one token at a time (q=1, a new `end` each call) avoided the assertion, but memory climbed to
  **~3.6 GB** and jetsam killed the app (`highwater`, around the 3.5 GB app limit, without the
  increased-memory entitlement).

### 3. Static-shape re-export (done; files are on the server)

Server changes in `torch-ios-conv/`:

- **`llm_module.py`** gains `Qwen2StaticExport(Qwen2Export)`:
  - Interface: `forward(input_ids (1,1) int32, position (1,) int32, source_mask (1,C) fp16) -> logits (1,1,V), alignment (1,C)`.
  - RoPE values are gathered from precomputed `rope_cos/rope_sin[position]`.
  - The causal mask is computed in-graph as `(slots > position) * -30000` (finite, for fp16 and the ANE).
  - The KV cache is written with a one-hot blend `cache * (1 - onehot(position)) + k * onehot`, so there's no
    dynamic slice. Every shape is static.
- **`export_llm.py`** gains `--static`. Metadata gets `"static": "1"`.
- Command:
  ```
  CUDA_VISIBLE_DEVICES= uv run --with scikit-learn python export_llm.py \
      ../tp-mt/runs/v2c-1.5b-align/merged --static --out models/TokiPonaTranslator-1.5b-static.mlpackage
  ```
  - `uv` lives at `~/.local/share/mise/installs/aqua-astral-sh-uv/latest/.mise-bins/uv`. It isn't on PATH in
    non-interactive ssh.
  - The venv has no `scikit-learn`, and k-means palettization needs it, hence `--with scikit-learn`.
- **Parity check:** in fp32 on CPU, static token-by-token vs the flexible module gave a max logit diff of `6.6e-5`,
  the same argmax, and an alignment diff of `2e-6`.
- **macOS results for the static model:**

  | units | "jan pali pi ma ale o wan!" | warm time / sentence |
  |---|---|---|
  | cpuOnly | Workers of the world, one and together! | ~3–5 s |
  | cpuAndNeuralEngine | Workers of the world, one and together! | ~1.5 s |
  | cpuAndGPU | International workers' solidarity oath. ! ? =) ? ? ? | ~1.6–3 s |

  The GPU's fp16 path drifts on close tokens. CPU and ANE agree with each other.

### 4. Static model on the iPhone: the Neural Engine fails to load it

```
Failed to build the model execution plan using a model architecture file '.../TokiPonaTranslator.mlmodelc/model.mil'
with error code: -14.
```

Load fails, the view catches the error and only prints it, so **the translator tab shows nothing**. That's the
current state of the app. On the device, `cpuAndGPU`, `all` and `cpuOnly` were **not yet tested** with the static
model.

Likely culprits:
- The embedding gather and the `h @ embed.T` logits over a **151936-wide vocab**. The ANE has per-dimension and
  per-program size limits.
- A 1.5B model compiled as one ANE program.
- iOS 27 beta behavior.

### 5. Model behavior (separate from deployment)

- Greedy decoding can loop on a sentence. Example: en→tok "I want to eat sweet fruit with my friend Sonja." repeated
  `mi en jan pona Sonja li wile moku e ona.` until the cap. The app now cuts a repeated tail of 4+ tokens, which can
  drop the final period.
- `demo.py` v2 translates line by line with context windows. The app sends the whole input as one prompt.

#### Decoding spec (measured 2026-12-23 on v4c-0.5b, trusted set + unpunctuated passages; `tp-mt/eval_decoding.py`, `tp-mt/rerank.py`)

1. **No-repeat n-gram, by output language** (`eval_mt.generate(no_repeat_ngram=...)`). This replaces the app's
   cut-the-repeated-tail hack.
   - English output: 4. On unpunctuated input, loops and runaways go from 14% to 1%, and chrF++ from 29.8 to 30.5.
   - toki pona output: 6. Literature paragraphs go from 46.0 to 47.5. With 4, outputs are too short (length
     ratio 0.93), because toki pona repeats phrases legitimately (*li pali li pali*).
   - A per-output length cap of 2.5× the source added nothing on top of the existing 3× batch cap.
2. **Back-check reranking**: 4 beam candidates, pick the best `log P(out|src) + log P(src|out)` (per token).
   No retraining, but about 3 forward passes of cost per input.

   | test | greedy | beam4 | rerank |
   |---|---|---|---|
   | Tatoeba tok→en | 42.6 | 44.6 | 45.5 |
   | literature sentences tok→en | 26.2 | 26.6 | 27.0 |
   | literature sentences en→tok | 45.3 | 46.3 | 46.8 |
   | Tatoeba en→tok | 65.2 | 66.0 | 66.3 |
3. **Confidence**: the reverse score `log P(src|out)` of the chosen output.
   - The lowest 10% average about 20 chrF++ points below the rest on Tatoeba.
   - On Luke 15, the least confident outputs are exactly the invented passages (AUROC 0.77).
   - Weak on literature sentences (AUROC 0.47). So show low-confidence output as "uncertain", but don't hide it.
4. **Sentence splitting for OCR text**: the punctuation-restoration step does not work in any current model. The
   tok-punct prompt had no `{text}` slot from v3b through v4c (fixed in build_v2, 2026-12-23), so the models
   write unrelated toki pona instead. For now, split only on punctuation the OCR does give. Translating each
   sentence with the previous 2 as context scores 31.9 chrF++, against 29.8 for the whole passage as one input.

### 6. Size

- The 4-bit model is ~745–775 MB and the app is ~841 MB. That matters for TestFlight and cellular downloads.
- Weights look decompressed at run time on the CPU/GPU paths (memory jumps by hundreds of MB once the model loads).

## Options to try on the server (rough priority)

1. **Cheapest: try the static model on the device's GPU and CPU.** With static shapes the MPSGraph assertion should be
   gone. Change the default in `IloAnteToki.init(computeUnits:)` to `.cpuAndGPU` or `.cpuOnly` and run the self-test
   (see below). If the GPU works but drifts, see option 4.
2. **Make the graph ANE-friendly.** These are the patterns from Apple's Core ML Llama write-up, ANEMLL, and
   `apple/coreai-models` `models/ios/qwen2.py`:
   - Move the **embedding out of the model**: do the lookup in Swift from an int8 table, or as a separate tiny model,
     and pass `hidden (1,1,d)` in.
   - **Split the lm_head** into vocab chunks of ≤16384 and argmax/concat outside, or in a separate model.
   - Use **Conv2d 1×1 instead of Linear** with the `(B, C, 1, S)` layout.
   - **Chunk the layers** into 2–4 models that share the KV state, or keep a separate state per chunk.
   - Keep the fp16 overflow guard (the q/k pre-scale is already there).
3. **Prune the vocab.** The translator only needs the English, punctuation and `<tp:*>` tokens it actually emits.
   Remapping 151936 → ~20–40k (the tokens seen in the training corpus plus specials) shrinks the embedding and
   lm_head by ~4–7×. That helps size, memory, ANE limits and speed. It needs an id remap table shipped next to
   `tokenizer.json`, and the Swift tokenizer has to map through it.
4. **GPU precision drift.** Keep RMSNorm/softmax/lm_head in fp32. Options: `compute_precision=ct.transform.FP16ComputePrecision(op_selector=...)`
   to exclude those ops, or export with `ct.precision.FLOAT32` for testing.
5. **Prefill cost** (static q=1 feeds ~40–60 prompt tokens one by one). If latency is bad, add a fixed-length prefill
   function (e.g. 64, padded). Community reports say shared-state multifunction prefill/decode is crash-prone. The
   safer pattern is a stateless prefill that returns K/V as outputs, then copies them into the decode state.
6. **Smaller model.** `v2c-0.5b-align` exists. It's ~3× less memory and compute and more likely to fit an ANE program.
   Check its `linker.json` and `eval_v2.json` against the 1.5B first.
7. **Increased memory limit.** Add the `com.apple.developer.kernel.increased-memory-limit` entitlement if any path
   still gets jetsammed.
8. **Longer term: Core AI (iOS 27, Xcode 27).** `apple/coreai-models` ships a **Qwen2.5-1.5B-Instruct `--platform iOS`
   recipe**: explicit `position_ids`/`in_step`, a RoPE lookup table, BC1S layout, 4-bit palettized, int8 embedding.
   - Fork it to load `merged/` and have layer 19's SDPA also return attention probabilities for `alignment`.
   - `CoreAILanguageModel` + `LanguageModelSession` hide each decoding step, so the linker needs the raw Core AI runtime.
   - Requires an iOS 27 deployment target (the app is on 26.2) and Xcode 27 (installed is 26.6).
9. **Fallback: MLX Swift.** GPU only, with no ANE. Qwen2 is supported out of the box, but `alignment` needs a custom
   attention module. `export_mlx.py` already exists.

## Contract the app expects (static model)

| | name | shape | dtype |
|---|---|---|---|
| in | `inputIds` | (1, 1) | int32 |
| in | `position` | (1,) | int32: cache slot of this token (0-based) |
| in | `sourceMask` | (1, 512) | fp16: 1 on source-word token positions of the payload |
| out | `logits` | (1, 1, 151936) | fp16 |
| out | `alignment` | (1, 512) | fp16: linker distribution over source positions for the token chosen from this step's logits |
| state | `k_cache`, `v_cache` | (28, 2, 512, 128) | fp16 |

- The app feeds prompt tokens at positions `0..n-2` and ignores their outputs. It then feeds the last prompt token at
  `n-1`, and that call's logits give generated token 1.
- Bundle resources it loads: `TokiPonaTranslator.mlmodelc`, `tokenizer.json`, `tp_vocab.json` (needs `words`,
  `tp_offset`, `cartouche_close`, `system`).

If options 2 or 3 change the I/O, the Swift side to update is `IloAnteToki.features(...)`, `argmax(...)`, and the
prompt/prefill loop in `translate(...)`.

## Testing on the device

A temporary self-test is still in the app (`ilo sitelen/IloAnteTokiSelfTest.swift` plus one `init()` line in
`ilo_sitelenApp.swift`). Remove both once things work.

```
# build + install
xcodebuild -project "ilo sitelen.xcodeproj" -scheme "ilo sitelen" -destination "id=00008150-001D241A3685401C" \
  -derivedDataPath /tmp/dd -allowProvisioningUpdates build
xcrun devicectl device install app --device 4C3D60FC-B5A5-5FB7-B3E8-1AD8F5B043C6 "/tmp/dd/Build/Products/Debug-iphoneos/ilo sitelen.app"

# run one compute-unit config (cpuOnly | cpuAndGPU | cpuAndNeuralEngine | all); prints SELFTEST lines with timings + free memory
xcrun devicectl device process launch --device 4C3D60FC-B5A5-5FB7-B3E8-1AD8F5B043C6 --terminate-existing --console \
  mew.koteczek.ilo-sitelen -- -iloSelfTest cpuAndGPU

# crash / jetsam logs
xcrun devicectl device info files --device 4C3D60FC-B5A5-5FB7-B3E8-1AD8F5B043C6 --domain-type systemCrashLogs | grep -i "ilo\|Jetsam"
```

On a Mac, `xcrun coremlcompiler compile X.mlpackage out/` plus a small `swiftc` harness linking `IloAnteToki.swift`
reproduces the whole pipeline without a phone. macOS's MPSGraph is more permissive than iOS's, so treat a Mac pass as
necessary, not sufficient.

## File locations

- App: the static model is now at `models/TokiPonaTranslator.mlpackage`. The original flexible export was moved to
  `/private/tmp/claude-501/-Users-mew-proj-ilo-sitelen/5cb55fbb-9c7b-4f70-a6d6-9d6133c8ee99/scratchpad/old-flexible/TokiPonaTranslator.mlpackage`,
  and the server still has the originals in `torch-ios-conv/models/`.
- Server: `torch-ios-conv/models/TokiPonaTranslator-1.5b-static.mlpackage` (+ `-tokenizer/`, identical to the app's
  tokenizer files).
- UX gap: `LukinTokiAnte.translate()` only `print`s load and inference errors. It should show something in the
  output box so failures like #4 aren't silent.
