"""anchor_kl.py with a tiny random Qwen3 on the CPU: answers unchanged, KL 0 for the same cache, > 0 and growing with noise, agreement with a direct run without a cut cache."""
import sys, tempfile, types
from pathlib import Path
sys.dont_write_bytecode = True; B = Path(__file__).resolve().parents[3] / "benchmark"; sys.path[:0] = [str(B)]
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import custom.model_qa as Q, anchor_kl
torch.manual_seed(0); cfg = Qwen3Config(vocab_size=500, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=4, head_dim=16); model = Qwen3ForCausalLM(cfg).eval(); model.generation_config.eos_token_id = 499
pre, suf = torch.randint(0, 490, (1, 60)), torch.randint(0, 490, (1, 7)); rows = []; plain = Q.generate_masked_with_suffix; R = types.SimpleNamespace(append=lambda p, r: rows.append(dict(r)))
with torch.inference_mode():
    c = model(pre, use_cache=True).past_key_values; kv = [(l.keys.clone(), l.values.clone()) for l in c.layers]; copy = lambda s: [(k + s * torch.randn_like(k) * k.std(), v + s * torch.randn_like(v) * v.std()) for k, v in kv]; base = plain(model, suf, copy(0), 60, 12)[0]
    with tempfile.TemporaryDirectory() as d:
        anchor_kl.install(R, d)
        for name, s in (("bf16", 0), ("same", 0), ("small", .02), ("large", .5)):
            torch.manual_seed(1); x = copy(s); torch.manual_seed(1); want = plain(model, suf, copy(s), 60, 12)[0]; t = Q.generate_masked_with_suffix(model, suf, x, 60, 12)[0]; assert t == want; R.append("x", dict(candidate=name, timing="doc", id="a/1", token_ids=t, status="OK"))
    z = model(torch.cat((pre, suf, torch.tensor([base])), 1)).logits[0, 66:].log_softmax(-1); torch.manual_seed(1); from transformers import DynamicCache
    y = DynamicCache(); [y.update(k, v, i) for i, (k, v) in enumerate(copy(.5))]; w = model(torch.cat((suf, torch.tensor([base])), 1), past_key_values=y).logits[0, 6:].log_softmax(-1); direct = (z.exp() * (z - w)).sum(-1).mean().item()
print([(r["candidate"], r["kl"], r["agree"]) for r in rows], "direct", direct); k = [r["kl"] for r in rows]; assert rows[0]["token_ids"] == base and k[1] < 1e-5 and k[1] < k[2] < k[3] and abs(k[3] - direct) < 2e-3 * max(1, direct); print("PASS")
