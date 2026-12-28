"""Checks of acodec.py that need no real weights: a tiny random Qwen3 with the cache geometry of Qwen3-8B (36 layers, 8 key heads of 128).

  test_acodec.py ASSETS.pt      (any assets of the codec, for example the stand-in ones)

- model passes of the codec agree with transformers (logits, greedy continuation) and its gradient agrees with autograd through transformers
- compress / decompress in both modes, with and without inference mode, weights unchanged, no hooks, no weight references in self
- failure of the model passes falls back to uniform precision"""
import copy, sys, time
import torch
from transformers import AutoTokenizer, DynamicCache, Qwen3Config, Qwen3ForCausalLM
import acodec as C

TOK = "Qwen3-8B" if len(sys.argv) < 3 else sys.argv[2]; tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True); torch.manual_seed(0); dev = "cuda"
cfg = Qwen3Config(vocab_size=151936, hidden_size=96, intermediate_size=128, num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128, rope_theta=1000000.0, max_position_embeddings=40960, tie_word_embeddings=False, attention_bias=False, rms_norm_eps=1e-6)
cfg._attn_implementation = "sdpa"; model = Qwen3ForCausalLM(cfg).to(dev, torch.bfloat16).eval(); fix = lambda m: setattr(m.model, "rotary_emb", type(m.model.rotary_emb)(cfg, device=dev)); fix(model)          # from_pretrained keeps the rotary frequencies in float32, .to() does not
before = {n: p.clone() for n, p in model.named_parameters()}
assert tok.encode("<|im_start|>assistant\n", add_special_tokens=False)[:2] == list(C.HEADER) and tok.encode("<|im_end|>", add_special_tokens=False) == [C.EOS[0]]
text = " ".join(f"The {a} of {b} is {i * 37 % 1009}." for i, (a, b) in enumerate([(x, y) for x in ("height", "weight", "colour", "price", "age") for y in ("Anna", "Boris", "Clara", "David", "Emma", "Frank", "Greta", "Hugo")] * 6))
ask = tok.encode("<|im_start|>user\n" + text + "\n\nWhat is the price of Emma?" + C.ASK, add_special_tokens=False); doc = tok.encode("<|im_start|>user\n" + text, add_special_tokens=False)


def prefill(ids):
    with torch.no_grad(): c = model(torch.tensor([ids], device=dev), use_cache=True, past_key_values=DynamicCache()).past_key_values
    return [(l.keys, l.values) for l in c.layers] if hasattr(c, "layers") else [(k, v) for k, v in zip(c.key_cache, c.value_cache)]


def cache(kv, n):
    c = DynamicCache()
    for i, (k, v) in enumerate(kv): c.update(k[:, :, :n].clone(), v[:, :, :n].clone(), i)
    return c


codec = C.KVCompressor(model, tok, sys.argv[1]); kv = prefill(ask); L = len(ask); at = L - 1; print("prompt", L, "tokens; asks:", codec._asks(ask), codec._asks(doc)); assert codec._asks(ask) and not codec._asks(doc)
seq = [ask[-1], 11, 222, 3333, 44]
with torch.no_grad():
    model.float(); full = [(k.float(), v.float()) for k, v in kv]; pos = torch.arange(at, at + len(seq), device=dev)[None]; z = model(torch.tensor([seq], device=dev), past_key_values=cache(full, at), position_ids=pos, cache_position=pos[0]).logits[0].float().log_softmax(-1); y = codec._score(iter(full), at, seq); print("float32 logits, largest difference", (z - y).abs().max().item(), "(scale", z.std().item(), ")"); assert (z - y).abs().max() < 1e-3 * z.std()
    model.bfloat16(); fix(model); h = model(torch.tensor([seq], device=dev), past_key_values=cache(kv, at), position_ids=pos, cache_position=pos[0]).logits[0].float().log_softmax(-1); y = codec._score(iter(kv), at, seq); e1, e2 = (y - z).abs().mean().item(), (h - z).abs().mean().item(); print("BF16 error against float32: codec", e1, "transformers", e2); assert e1 < 1.5 * e2
    out = codec._continue(kv, at, ask[-1], 6); c = cache(kv, at); t, ref = ask[-1], []
    for i in range(6): r = model(torch.tensor([[t]], device=dev), past_key_values=c, position_ids=torch.tensor([[at + i]], device=dev), cache_position=torch.tensor([at + i], device=dev)); t = int(r.logits[0, -1].argmax()); ref.append(t)
    print("greedy", out, ref); assert out == ref


def reference_gradient(at, seq, target, signs):
    """autograd through transformers with K/V leaves, projected on the synthesis matrix by finite steps of the coefficients (autograd through _group)"""
    leaves = [(k[:, :, :at].float().clone().requires_grad_(), v[:, :, :at].float().clone().requires_grad_()) for k, v in kv]; m = copy.deepcopy(model).float(); c = DynamicCache()
    for i, (k, v) in enumerate(leaves): c.update(k, v, i)
    pos = torch.arange(at, at + len(seq), device=dev)[None]; z = m(torch.tensor([seq], device=dev), past_key_values=c, position_ids=pos, cache_position=pos[0]).logits[0].float(); t = torch.tensor(target, device=dev); lp = z.log_softmax(-1).gather(1, t[:, None])[:, 0]; margin = lp - (z.scatter(1, t[:, None], -torch.inf).logsumexp(-1) - z.logsumexp(-1)); ((signs * margin / margin.detach().abs().clamp_min(1)).sum() / len(t) ** 0.5).backward(); return [(k.grad, v.grad) for k, v in leaves]


import random
target = [7, 8, 9, 10, 11]; r1, r2 = random.Random(3), random.Random(3); w = codec._gradient(kv, at, seq, list(range(5)), target, r1); signs = torch.tensor([r2.choice((-1.0, 1.0)) for _ in range(5)], device=dev); g = reference_gradient(at, seq, target, signs); T = at - 3
c0, s0 = C.rope_tables(torch.arange(3, at), dev); out = 0
with torch.no_grad():
    for i in range(36):          # chain rule for k = unit(x) * 2^ln, written out with autograd for one layer at a time
        gi, j = divmod(i, 6); k = C.rotate(kv[i][0][0, :, 3:at].float(), c0, -s0); q = C.rotate(g[i][0][0, :, 3:], c0, -s0); rms = k.square().mean(-1, keepdim=True).sqrt(); x = (k / rms * codec.nb[i][:, None, None])
        with torch.enable_grad(): xl, ll = x.clone().requires_grad_(), rms.log2().clone().requires_grad_(); kk = xl / xl.square().mean(-1, keepdim=True).sqrt() * ll.exp2(); gx, gl = torch.autograd.grad((kk * q).sum(), (xl, ll))
        D = codec.D[gi].float(); out = out + torch.cat((gx.transpose(0, 1).reshape(T, 1024), g[i][1][0, :, 3:].transpose(0, 1).reshape(T, 1024)), 1) @ D[:, j * 2048:(j + 1) * 2048].T + gl[..., 0].T @ D[:, C.GX + 8 * j:C.GX + 8 * j + 8].T
ref = out.square().sum(1); ref = ref / ref.mean(); model.float(); exact = codec._gradient([(k.float(), v.float()) for k, v in kv], at, seq, list(range(5)), target, random.Random(3)); model.bfloat16(); fix(model); print("token weights in float32: largest relative difference to the autograd reference", ((exact - ref).abs() / ref).max().item()); assert ((exact - ref).abs() / ref).max() < 1e-2
top = ref.topk(len(ref) // 10).indices; err = ((w - ref).abs() / ref)[top]; print("token weights in BF16, 10% most important tokens: median relative error", err.median().item(), "largest", err.max().item()); assert err.median() < 0.1
for name, ids, ctx in (("prompt", ask, torch.no_grad), ("prompt, inference mode", ask, torch.inference_mode), ("document only", doc, torch.no_grad)):
    with ctx():
        kv = prefill(ids); t = time.time(); a = codec.compress(kv, None, dict(input_ids=torch.tensor([ids], device=dev), context_length=len(ids), query_window=1)); log = codec.log; t1 = time.time(); b = codec.compress(kv, None, dict(input_ids=torch.tensor([ids]), context_length=len(ids), query_window=1)); hat = codec.decompress(a)
    assert torch.equal(a, b) and len(hat) == 36 and all(k.shape == p.shape and k.dtype == torch.bfloat16 and torch.isfinite(k).all() and torch.isfinite(v).all() for (k, v), (p, _) in zip(hat, kv)); print(f"{name}: mode {log['mode']} base {log['base']} ratio {147456 * len(ids) / a.numel():.0f} levels {log['levels']} trials {[(b, round(k, 3), round(g, 2)) for b, k, g in log.get('trials', [])]} {log.get('error', '')} {t1 - t:.1f}s"); assert "error" not in log and log["mode"] == (name != "document only")
assert all(torch.equal(p, before[n]) for n, p in model.named_parameters()) and not any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in model.modules()); ptr = {p.untyped_storage().data_ptr() for p in model.parameters()}
def tensors(o): return [o] if isinstance(o, torch.Tensor) else [t for v in (o.values() if isinstance(o, dict) else o) for t in tensors(v)] if isinstance(o, (dict, list, tuple)) else []
assert not any(t.untyped_storage().data_ptr() in ptr for k, v in vars(codec).items() if k != "model" for t in tensors(v)); print("weights unchanged, no hooks, no weight references")
real = codec._gradient; codec._gradient = lambda *a: (_ for _ in ()).throw(RuntimeError("CUDA out of memory (test)")); a = codec.compress(prefill(ask), None, dict(input_ids=torch.tensor([ask]))); print("fallback:", codec.log["error"], codec.log["base"], codec.log["mode"], a.numel()); assert codec.log["mode"] == 0; codec.decompress(a); print("PASS")
