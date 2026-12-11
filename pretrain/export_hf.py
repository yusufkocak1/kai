"""Convert a run (runs/<name>/ckpt.pt) into a Hugging Face Llama folder.

    python -m pretrain.export_hf --run runs/tr25m-sft --out runs/tr25m-sft/hf
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import GPTConfig, dense_hidden  # noqa: E402

EOT, USER, ASSISTANT = "<|endoftext|>", "<|user|>", "<|assistant|>"
CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'user' %}" + USER + "\n{{ m['content'] | trim }}\n"
    "{% elif m['role'] == 'assistant' %}" + ASSISTANT + "\n{{ m['content'] }}" + EOT + "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}" + ASSISTANT + "\n{% endif %}"
)


def tokenizer_path(run, ck):
    own = run / "tokenizer.json"
    return own if own.exists() else Path(ck["args"]["data"]) / "tokenizer.json"


def rope_order(head_size):
    return torch.cat([torch.arange(0, head_size, 2), torch.arange(1, head_size, 2)])


def convert_state(state, cfg):
    hs, kv_dim = cfg.head_size, cfg.kv_heads * cfg.head_size
    order = rope_order(hs)

    def by_head(t, heads):
        return t.view(heads, hs, *t.shape[1:])[:, order].reshape(t.shape)

    out = {"model.embed_tokens.weight": state["tok_emb.weight"], "model.norm.weight": state["ln_f.weight"]}
    if not cfg.tie_embeddings:
        out["lm_head.weight"] = state["head.weight"]
    for i in range(cfg.n_layer):
        src, dst = f"blocks.{i}.", f"model.layers.{i}."
        for kind in ("weight", "bias"):
            q, k, v = state[src + "attn.qkv." + kind].split([cfg.n_embd, kv_dim, kv_dim])
            out[dst + "self_attn.q_proj." + kind] = by_head(q, cfg.n_head)
            out[dst + "self_attn.k_proj." + kind] = by_head(k, cfg.kv_heads)
            out[dst + "self_attn.v_proj." + kind] = v
            out[dst + "self_attn.o_proj." + kind] = state[src + "attn.proj." + kind]
            out[dst + "mlp.gate_proj." + kind] = state[src + "mlp.fc." + kind]
            out[dst + "mlp.up_proj." + kind] = state[src + "mlp.up." + kind]
            out[dst + "mlp.down_proj." + kind] = state[src + "mlp.proj." + kind]
        out[dst + "input_layernorm.weight"] = state[src + "ln1.weight"]
        out[dst + "post_attention_layernorm.weight"] = state[src + "ln2.weight"]
    return {k: v.detach().float().contiguous().clone() for k, v in out.items()}


def import_state(hf_state, cfg):
    """Inverse of convert_state: Hugging Face Llama weights back to our GPT layout."""
    hs = cfg.head_size
    back = torch.argsort(rope_order(hs))

    def by_head(t, heads):
        return t.view(heads, hs, *t.shape[1:])[:, back].reshape(t.shape)

    src = {k.removeprefix("base_model.model."): v for k, v in hf_state.items()}
    out = {"tok_emb.weight": src["model.embed_tokens.weight"], "ln_f.weight": src["model.norm.weight"]}
    out["head.weight"] = out["tok_emb.weight"] if cfg.tie_embeddings else src["lm_head.weight"]
    for i in range(cfg.n_layer):
        s_, d = f"model.layers.{i}.", f"blocks.{i}."
        for kind in ("weight", "bias"):
            out[d + "attn.qkv." + kind] = torch.cat([by_head(src[s_ + "self_attn.q_proj." + kind], cfg.n_head),
                                                     by_head(src[s_ + "self_attn.k_proj." + kind], cfg.kv_heads),
                                                     src[s_ + "self_attn.v_proj." + kind]])
            out[d + "attn.proj." + kind] = src[s_ + "self_attn.o_proj." + kind]
            out[d + "mlp.fc." + kind] = src[s_ + "mlp.gate_proj." + kind]
            out[d + "mlp.up." + kind] = src[s_ + "mlp.up_proj." + kind]
            out[d + "mlp.proj." + kind] = src[s_ + "mlp.down_proj." + kind]
        out[d + "ln1.weight"] = src[s_ + "input_layernorm.weight"]
        out[d + "ln2.weight"] = src[s_ + "post_attention_layernorm.weight"]
    return {k: v.detach().float().cpu().contiguous().clone() for k, v in out.items()}


def export(run, out):
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    run, out = Path(run), Path(out)
    ck = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["config"])
    if (cfg.norm, cfg.mlp, cfg.pos, cfg.n_expert) != ("rms", "swiglu", "rope", 0):
        raise ValueError("Sadece RMSNorm + SwiGLU + RoPE kullanan, MoE'siz modeller dönüştürülebilir.")
    hf_cfg = LlamaConfig(
        vocab_size=cfg.vocab_size, hidden_size=cfg.n_embd, intermediate_size=dense_hidden(cfg),
        num_hidden_layers=cfg.n_layer, num_attention_heads=cfg.n_head, num_key_value_heads=cfg.kv_heads,
        head_dim=cfg.head_size, max_position_embeddings=cfg.block_size, rms_norm_eps=1e-6,
        rope_theta=10000.0, attention_bias=True, mlp_bias=True, tie_word_embeddings=cfg.tie_embeddings,
        hidden_act="silu", torch_dtype="float32",
    )
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path(run, ck)), eos_token=EOT, pad_token=EOT)
    tok.model_max_length = cfg.block_size
    if USER in tok.get_vocab():
        tok.chat_template = CHAT_TEMPLATE
    hf_cfg.eos_token_id = hf_cfg.pad_token_id = tok.eos_token_id
    hf_cfg.bos_token_id = None
    model = LlamaForCausalLM(hf_cfg)
    missing, unexpected = model.load_state_dict(convert_state(ck["model"], cfg), strict=False)
    missing = [m for m in missing if not (cfg.tie_embeddings and m == "lm_head.weight")]
    if missing or unexpected:
        raise RuntimeError(f"Eşleşmeyen ağırlıklar: {missing or unexpected}")
    if cfg.tie_embeddings:
        model.tie_weights()
    out.mkdir(parents=True, exist_ok=True)
    model.generation_config.eos_token_id = model.generation_config.pad_token_id = tok.eos_token_id
    model.generation_config.bos_token_id = None
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "kai_source.json").write_text(json.dumps({"step": ck.get("step"), "mtime": (run / "ckpt.pt").stat().st_mtime}))
    return out


def is_fresh(run, out):
    meta = Path(out) / "kai_source.json"
    if not meta.exists() or not (Path(out) / "config.json").exists():
        return False
    return json.loads(meta.read_text())["mtime"] == (Path(run) / "ckpt.pt").stat().st_mtime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = export(a.run, a.out or Path(a.run) / "hf")
    print(f"Hugging Face klasörü hazır: {out}")


if __name__ == "__main__":
    main()
