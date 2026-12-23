"""Core AI (iOS 27) export of the translator with the word-link `alignment` output.

Apple's iOS Qwen2 recipe (github.com/apple/coreai-models, models/ios/qwen2.py) with one
change: the attention layers the linker reads (layer 19 for v2c-1.5b, from
tp-mt/runs/<run>/linker.json) also return their attention probabilities, summed over
heads. The transformer entrypoints (`extend`, `prompt_opt`) gain a second output:

    alignment  (1, cache_len, 1, query_len)  fp16, same layout as `causal_mask`

Swift turns it into word links the same way linker.py does: for each query column, keep
the source-word positions, renormalize, and pool tokens into words. No new input, so the
runner contract is otherwise Apple's.

Run with the Core AI environment (torch 2.9, transformers 5.12, coreai-core):

    uv run --project <coreai-models checkout> python coreai_align.py \
        ../tp-mt/runs/v2c-1.5b-align/merged --context 1024 --out models/coreai
    uv run --project <coreai-models checkout> python coreai_align.py MERGED --check   # eager parity
"""

import argparse
import json
import os
import sys

import torch
from coreai_models.models.ios import qwen2 as apple

ALIGNMENT_OUTPUT_NAME = "alignment"


def sdpa_with_probs(self, query, key, value, causal_mask):
    """apple SDPA.forward (non-CUDA path) that also returns probabilities summed over heads."""
    key = key.transpose(-3, -1) * self._scale_factor
    queries = query.split(self.head_dim, dim=1)
    keys = [k.permute(0, 2, 3, 1) for k in key.split(self.head_dim, dim=-1)]
    n_heads = len(queries)
    group = n_heads // len(keys)
    scores = []
    for h in range(n_heads):
        q = queries[h].permute(0, 2, 3, 1)
        scores.append((q @ keys[h // group]).permute(0, 3, 1, 2))
    probs = (torch.cat(scores, dim=2) + torch.cat([causal_mask] * n_heads, dim=2)).softmax(1)
    values = [v.permute(0, 2, 3, 1).squeeze(1) for v in value.split(self.head_dim, dim=1)]
    per_head = probs.split(1, dim=2)
    out = []
    for h in range(n_heads):
        s = per_head[h].permute(0, 2, 3, 1).squeeze(1)
        out.append((s @ values[h // group]).unsqueeze(1).permute(0, 3, 1, 2))
    # (B, ctx, n_heads, q) -> (B, ctx, 1, q)
    return torch.cat(out, dim=1), probs.sum(dim=2, keepdim=True)


class AlignAttention(apple.Attention):
    """Attention that also returns head-summed probabilities when `emit` is set."""

    emit = False

    def forward(self, x, rope_cos, rope_sin, in_step, causal_mask, cache=None):
        if not self.emit:
            return super().forward(x, rope_cos, rope_sin, in_step, causal_mask, cache), None
        batch_size, query_len, _, _ = x.shape
        x = x.transpose(-3, -1)
        query, key, value = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        query = query.transpose(-3, -1).reshape(batch_size, query_len, self.n_heads, self.head_dim).transpose(-2, -3)
        key = key.transpose(-3, -1).reshape(batch_size, query_len, self.n_kv_heads, self.head_dim).transpose(-2, -3)
        torch._check_is_size(query_len)
        torch._check_is_size(rope_cos.shape[1])
        query = apple.apply_rope(query, rope_cos, rope_sin)
        key = apple.apply_rope(key, rope_cos, rope_sin)
        query = query.transpose(-2, -3).reshape(batch_size, query_len, 1, self.n_heads * self.head_dim).transpose(-3, -1)
        key = key.transpose(-3, -2).reshape(batch_size, query_len, 1, self.n_kv_heads * self.head_dim).transpose(-3, -1)
        if cache is not None:
            key, value = cache.update_and_fetch(self.layer_idx, in_step, key, value, query_len)
        output, probs = sdpa_with_probs(self.sdpa, query, key, value, causal_mask)
        return self.o_proj(output).transpose(-3, -1), probs


class AlignBlock(apple.TransformerBlock):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.self_attn = AlignAttention(config, layer_idx=layer_idx)

    def forward(self, x, rope_cos, rope_sin, in_step, causal_mask, cache=None):
        r, probs = self.self_attn(self.input_layernorm(x), rope_cos, rope_sin, in_step, causal_mask, cache)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h)), probs


class AlignModel(apple.Qwen2Model):
    def __init__(self, config):
        super().__init__(config)
        self.layers = torch.nn.ModuleList([AlignBlock(config, i) for i in range(config.num_hidden_layers)])
        for i in getattr(config, "align_layers", []):
            self.layers[i].self_attn.emit = True

    def forward(self, x, rope_cos, rope_sin, in_step, causal_mask, cache=None):
        align = None
        for layer in self.layers:
            x, probs = layer(x, rope_cos, rope_sin, in_step, causal_mask, cache)
            if probs is not None:
                align = probs if align is None else align + probs
        return self.norm(x), align


class AlignExtend(apple.Qwen2Extend):
    def __init__(self, config):
        super().__init__(config)
        self.model = AlignModel(config)

    def forward(self, transformer_input, position_ids, in_step, causal_mask, key_cache, value_cache,
                embedding_table=None):
        self.kv_cache.register_kv_cache(key_cache, value_cache)
        rope_cos, rope_sin = self.rope.gather_cos_sin(position_ids)
        batch_size, seq_len, _, hidden_dim = transformer_input.shape
        out, align = self.model(transformer_input, rope_cos, rope_sin, in_step, causal_mask, self.kv_cache)
        if self.prefill_mode:
            return self.kv_cache.k_cache[0, 0, 0, 0, 0] + self.kv_cache.v_cache[0, 0, 0, 0, 0], align
        if self.lm_head is not None:
            return self.lm_head(out.transpose(-2, -3)), align
        if embedding_table.dtype == torch.int8:
            embedding_table = apple.dequantize_per_tensor(embedding_table, self.emb_scale, self.emb_zero_point,
                                                          out.dtype)
        embedding_table = embedding_table.reshape(embedding_table.shape[1], embedding_table.shape[0],
                                                  embedding_table.shape[2])
        out = out.transpose(-3, -1).reshape(batch_size, 1, hidden_dim, seq_len)
        return (embedding_table @ out).transpose(-2, -1), align


class Qwen2AlignForiOS(apple.Qwen2ForCausalLMForiOS):
    ALIGN_LAYERS: list[int] = []  # set before loading (see use_align_layers)

    def _init_model(self, config):
        config.align_layers = list(self.ALIGN_LAYERS)
        self.extend = AlignExtend(config)

    def forward(self, input_ids, position_ids, in_step, causal_mask, key_cache, value_cache):
        emb = self.gather_embeddings(input_ids, self.load_embeddings.embedding_table)
        return self.extend(emb, position_ids, in_step, causal_mask, key_cache, value_cache,
                           self.load_embeddings.embedding_table)

    @classmethod
    def export_output_names(cls):
        names = dict(super().export_output_names())
        from coreai_models._constants import EXTEND_FUNCTION_NAME
        names[EXTEND_FUNCTION_NAME] = (*names[EXTEND_FUNCTION_NAME], ALIGNMENT_OUTPUT_NAME)
        return names


def use_align_layers(merged_dir):
    """`align_layers` from merged/tp_vocab.json (written by merge.py, also read by llm_module.py),
    registered as the qwen2 iOS class."""
    with open(os.path.join(merged_dir, "tp_vocab.json")) as f:
        layers = json.load(f).get("align_layers")
    if not layers:
        raise SystemExit("tp_vocab.json has no align_layers; the export would have no alignment output")
    Qwen2AlignForiOS.ALIGN_LAYERS = [int(x) for x in layers]
    from coreai_models.models import registry
    reg = registry._get_registry()
    import dataclasses
    reg["qwen2"] = dataclasses.replace(reg["qwen2"], ios_class=Qwen2AlignForiOS)
    return Qwen2AlignForiOS.ALIGN_LAYERS


def check(merged, n_layers=None):
    """Eager parity against HF: logits of the decode graph and the alignment's shape/mass."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(merged)
    model = Qwen2AlignForiOS.from_hf(merged, max_context_length=256, target_dtype=torch.float32,
                                     disable_embedding_quantization=True).eval()
    hf = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.float32, attn_implementation="eager").eval()
    ids = tok("mi wile moku e kili suwi.", return_tensors="pt").input_ids.to(torch.int32)
    state = model.new_eager_state(dtype=torch.float32, device="cpu")
    with torch.no_grad():
        logits, align = model(*model.eager_forward_args(ids, state))
        hf_out = hf(ids.long(), output_attentions=True)
        ref = hf_out.logits
        # HF attentions: (1, heads, q, k) per layer -> head-summed (k, q)
        ref_align = sum(hf_out.attentions[i][0].sum(0).T for i in Qwen2AlignForiOS.ALIGN_LAYERS)
    logits = logits.reshape(ref.shape) if logits.numel() == ref.numel() else logits
    print("logits", tuple(logits.shape), "max |diff| vs HF", float((logits.reshape(ref.shape) - ref).abs().max()))
    print("alignment", tuple(align.shape), "column sums", align.sum(1).flatten()[:4].tolist(),
          f"(= number of align layers x heads = {len(Qwen2AlignForiOS.ALIGN_LAYERS)} x {model.config.num_attention_heads})")
    n = ids.shape[1]
    print("alignment max |diff| vs HF attentions", float((align[0, :n, 0, :] - ref_align).abs().max()))
    return model, tok, align


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("merged")
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "coreai"))
    ap.add_argument("--name", default="TokiPonaTranslator")
    ap.add_argument("--compression", default=None, help="iOS compression preset (default: Apple's iOS default)")
    ap.add_argument("--check", action="store_true", help="eager parity check only, no export")
    args = ap.parse_args()
    print("align layers", use_align_layers(args.merged))
    if args.check:
        check(args.merged)
        return
    from coreai_models.llm import export as cli
    argv = [args.merged, "--platform", "iOS", "--experimental", "--compute-precision", "float16",
            "--max-context-length", str(args.context), "--output-dir", args.out, "--output-name", args.name,
            "--overwrite"]
    if args.compression:
        argv += ["--compression", args.compression]
    sys.argv = ["coreai.llm.export", *argv]
    cli.main()


if __name__ == "__main__":
    main()
