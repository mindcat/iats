# Translator on Core AI (iOS 27)

The answer to `TRANSLATOR_ON_DEVICE.md`: export the translator with Apple's own iOS
recipe for Qwen2.5-1.5B (github.com/apple/coreai-models, `models/ios/qwen2.py`), with
one addition, the word-link `alignment` output. This replaces the CoreML static export,
vocab pruning and the hand-made Neural Engine layout. Apple lists this exact
architecture as running on iOS.

## The asset

`models/coreai/TokiPonaTranslator/` (867 MB), made on the server:

```
uv run --project <coreai-models checkout> python coreai_align.py \
    ../tp-mt/runs/v2c-1.5b-align/merged --context 1024 --out models/coreai
```

- `TokiPonaTranslator.aimodel`: four entrypoints, each a ladder of static shapes:
  - `load_embeddings`: int8 table;
  - `gather_embeddings_{8,16,64}`;
  - `extend_<ctx>_<q>` and `prompt_opt_<ctx>_<q>`, for ctx in 256, 512, 1024 and q in 8, 16, 64.
- 4-bit palettized weights (Apple's iOS default), fp16 compute, 1024-token context.
- `tokenizer/`: the merged run's tokenizer. The app keeps its own `TokiPonaTokenizer` for
  the `<tp:…>` marks and only hands token ids to the engine.
- Outputs of `extend` / `prompt_opt`:
  - `out_logits`;
  - `alignment` (1, ctx, 1, q) fp16: layer 19's attention probabilities summed over the 12
    heads, in the same layout as `causal_mask`.
- Checked in PyTorch against Hugging Face:
  - logits max diff 9e-5;
  - alignment max diff 1.4e-5 against HF's layer-19 attention weights.

## Running it

1. **Smoke test on the Mac.** In a coreai-models checkout:
   ```
   swift run -c release llm-runner --model <path>/TokiPonaTranslator --prompt "Hello"
   ```
   This only shows that it loads and generates. The output won't be a translation without
   our prompt format.
2. **App dependency.** Add the coreai-models Swift package (products `CoreAILanguageModels`,
   `CoreAI`) from a local checkout with `coreai/StaticShapeEngine-alignment.patch` applied (made
   against coreai-models commit `1e59152`; it applies cleanly but has not been compiled, since
   there is no Swift toolchain on the server).
   The patch keeps the last decoded position's `alignment` column as
   `StaticShapeEngine.lastAlignment`; Apple's engine otherwise drops every output but
   the logits.
3. **Decode loop.** Keep it in `IloAnteToki`, replacing the CoreML calls with the engine:
   ```swift
   let engine = try await StaticShapeEngine(configuration: config, modelURL: aimodelURL)
   var tokens = promptIds                       // from TokiPonaTokenizer, unchanged
   _ = try await engine.inference(inputTokens: tokens, samplingConfig: greedy, returnsLogits: true)
   // ↑ prefill; the first token's logits come back here, and its alignment from the next call
   while !done {
       let (logits, next) = try await engine.inference(inputTokens: tokens, samplingConfig: greedy,
                                                       returnsLogits: true)
       // mask tp-only ids for English targets from `logits`, as now, then pick the token
       tokens.append(next)
       let a = engine.lastAlignment!            // per cache slot = prompt position
       // linker: keep source-word slots (sourceMask), renormalize, pool tokens -> words
   }
   ```
   - `inference` takes the whole token history and processes only the new tokens. Call
     `engine.reset(to: 0)` between sentences.
   - Per decode step, `lastAlignment` is the attention of the position that predicts the
     next token. The rule is the same as today: the alignment of the step that predicts
     token t is assigned to token t.
4. **Settings.** Deployment target iOS 27 and Xcode 27. Load once and keep the engine
   alive, since the first load compiles for the device.

## Things to watch on the device

- Whether every rung loads on the Neural Engine. If one fails like the old error -14, note
  the function name (`extend_1024_8`, etc.). The ladder can be cut to 512 context.
- Speed: Apple's benchmark is `swift run -c release llm-benchmark --model <path>`.
- Repetition at the end of tok→en output: see the decoding test in the server notes; the
  same settings apply here.
