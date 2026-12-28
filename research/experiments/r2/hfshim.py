"""transformers' Qwen3ForCausalLM on top of the engine's weights (no second copy), to run submission code exactly as the grader does."""
import torch
from transformers import AutoConfig, AutoModelForCausalLM


def hf_model(E, path):
    cfg = AutoConfig.from_pretrained(path, local_files_only=True); cfg._attn_implementation = "sdpa"
    with torch.device("meta"): model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    sd = {f"model.layers.{i}.{k}": v for i in range(E.n) for k, v in E._views(E.store[i]).items()}; sd.update({"model.embed_tokens.weight": E.embed.cuda(), "model.norm.weight": E.norm, "lm_head.weight": E.head}); missing, extra = model.load_state_dict(sd, assign=True, strict=False); assert not missing and not extra, (missing, extra)
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to("cuda"); assert model.model.rotary_emb.inv_freq.dtype == torch.float32 and not any(p.is_meta for p in model.parameters()); return model.eval()
