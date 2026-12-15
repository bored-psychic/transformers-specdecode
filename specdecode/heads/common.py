import mlx.core as mx


def project_lm_head(target_model, hidden_states: mx.array) -> mx.array:
    """Projects hidden states to full vocabulary logits using Qwen3's frozen LM head."""
    if getattr(target_model.args, "tie_word_embeddings", False) or not hasattr(target_model, "lm_head"):
        return target_model.model.embed_tokens.as_linear(hidden_states)
    return target_model.lm_head(hidden_states)
