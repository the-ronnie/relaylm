"""A tiny random Qwen2 checkpoint on disk, shaped like the real ones (GQA, biases on q/k/v,
tied embeddings, bf16 weights), so tests run without downloading anything."""

from pathlib import Path

TINY_EOS = 127


def make_tiny_checkpoint(path: Path, num_layers: int = 6, seed: int = 0) -> Path:
    import torch
    import transformers

    torch.manual_seed(seed)
    config = transformers.Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=num_layers,
        num_attention_heads=8, num_key_value_heads=2, max_position_embeddings=512,
        rope_theta=1_000_000.0, rms_norm_eps=1e-6, tie_word_embeddings=True,
        eos_token_id=TINY_EOS, bos_token_id=TINY_EOS,
    )
    model = transformers.Qwen2ForCausalLM(config)
    with torch.no_grad():  # random init leaves biases at zero; make them matter
        for layer in model.model.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                proj.bias.normal_(0, 0.5)
    model.to(torch.bfloat16).save_pretrained(path, safe_serialization=True)
    return path


def load_hf(path: Path):
    import torch
    import transformers

    return transformers.AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float32, attn_implementation="eager").eval()
