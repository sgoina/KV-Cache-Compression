"""Layer-streaming Qwen3-8B (exact BF16 weights) for a 12 GB GPU.

Whole-document prefill, suffix scoring against an arbitrary KV cache, greedy decoding with draft verification,
and gradients of a suffix loss with respect to the cached K/V (for sensitivity calibration).
No quantization of the model: weights that do not fit stay in pinned host memory and are copied per layer.
"""
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

LAYER_KEYS = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
              "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
              "self_attn.q_norm.weight", "self_attn.k_norm.weight", "mlp.gate_proj.weight",
              "mlp.up_proj.weight", "mlp.down_proj.weight")


def rms(x, weight, eps=1e-6):
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return weight * y.to(x.dtype)


def rot_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


class Engine:
    def __init__(self, path="Qwen3-8B", resident=14, head_on_gpu=True, device="cuda"):
        path = Path(path)
        self.cfg = json.loads((path / "config.json").read_text())
        self.n = self.cfg["num_hidden_layers"]
        self.device = torch.device(device)
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        files = {}

        def tensor(name):
            f = index[name]
            if f not in files:
                files[f] = safe_open(path / f, framework="pt", device="cpu")
            return files[f].get_tensor(name)

        t = time.time()
        self.shapes = [(k, tuple(tensor(f"model.layers.0.{k}").shape)) for k in LAYER_KEYS]
        self.size = sum(math.prod(s) for _, s in self.shapes)
        self.store = []
        resident_ids = set(range(self.n - resident, self.n))
        for i in range(self.n):
            on_gpu = i in resident_ids
            buf = (torch.empty(self.size, dtype=torch.bfloat16, device=self.device) if on_gpu
                   else torch.empty(self.size, dtype=torch.bfloat16, pin_memory=True))
            at = 0
            for k, s in self.shapes:
                x = tensor(f"model.layers.{i}.{k}")
                assert x.dtype == torch.bfloat16
                buf[at:at + x.numel()].copy_(x.reshape(-1))
                at += x.numel()
            self.store.append(buf)
        self.embed = tensor("model.embed_tokens.weight")
        self.norm = tensor("model.norm.weight").to(self.device)
        head = tensor("lm_head.weight")
        self.head = head.to(self.device) if head_on_gpu else head.pin_memory()
        self.stage = [torch.empty(self.size, dtype=torch.bfloat16, device=self.device) for _ in range(2)]
        self.copier = torch.cuda.Stream()
        self.freq = 1.0 / (self.cfg["rope_theta"] ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
        self.freq = self.freq.to(self.device)
        files.clear()
        print(f"engine: {resident} resident layers, {time.time() - t:.1f}s, "
              f"gpu {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

    def _views(self, buf):
        out, at = {}, 0
        for k, s in self.shapes:
            m = math.prod(s)
            out[k] = buf[at:at + m].view(s)
            at += m
        return out

    def weights(self, order):
        """Yield (layer, weights) in the given order with one-layer prefetch."""
        order = list(order)
        ready = {}

        def fetch(pos, slot):
            i = order[pos]
            if self.store[i].is_cuda:
                ready[pos] = (self.store[i], None)
                return
            with torch.cuda.stream(self.copier):
                self.stage[slot].copy_(self.store[i], non_blocking=True)
                event = self.copier.record_event()
            ready[pos] = (self.stage[slot], event)

        slot = 0
        for pos, i in enumerate(order):
            if pos not in ready:
                fetch(pos, slot)
                slot ^= 1
            buf, event = ready.pop(pos)
            if event is not None:
                torch.cuda.current_stream().wait_event(event)
            if pos + 1 < len(order) and not self.store[order[pos + 1]].is_cuda:
                # the other staging buffer is free once the previous layer finished on the compute stream
                self.copier.wait_stream(torch.cuda.current_stream())
                fetch(pos + 1, slot)
                slot ^= 1
            yield i, self._views(buf)

    def rope(self, positions):
        phase = positions.to(self.device).float()[:, None] * self.freq
        emb = torch.cat((phase, phase), -1)
        return emb.cos().bfloat16(), emb.sin().bfloat16()

    @staticmethod
    def layer(w, x, cos, sin, past=None, mask=None, mlp_chunk=4096):
        b, t, _ = x.shape
        h = rms(x, w["input_layernorm.weight"])
        q = rms(F.linear(h, w["self_attn.q_proj.weight"]).view(b, t, 32, 128), w["self_attn.q_norm.weight"]).transpose(1, 2)
        k = rms(F.linear(h, w["self_attn.k_proj.weight"]).view(b, t, 8, 128), w["self_attn.k_norm.weight"]).transpose(1, 2)
        v = F.linear(h, w["self_attn.v_proj.weight"]).view(b, t, 8, 128).transpose(1, 2)
        q = q * cos + rot_half(q) * sin
        k = k * cos + rot_half(k) * sin
        key, value = (k, v) if past is None else (torch.cat((past[0].expand(b, -1, -1, -1), k), 2),
                                                  torch.cat((past[1].expand(b, -1, -1, -1), v), 2))
        a = F.scaled_dot_product_attention(q, key.repeat_interleave(4, 1), value.repeat_interleave(4, 1),
                                           attn_mask=mask, is_causal=mask is None)
        x = x + F.linear(a.transpose(1, 2).reshape(b, t, 4096), w["self_attn.o_proj.weight"])
        h = rms(x, w["post_attention_layernorm.weight"])
        parts = []
        for piece in h.split(mlp_chunk, 1):
            parts.append(F.linear(F.silu(F.linear(piece, w["mlp.gate_proj.weight"]))
                                  * F.linear(piece, w["mlp.up_proj.weight"]), w["mlp.down_proj.weight"]))
        return x + (parts[0] if len(parts) == 1 else torch.cat(parts, 1)), k, v

    def embed_ids(self, ids):
        return self.embed[torch.as_tensor(ids, dtype=torch.long)].to(self.device).view(1, -1, 4096)

    @torch.inference_mode()
    def prefill(self, ids):
        """Full-document prefill. Returns the 36 BF16 (K, V) pairs [1, 8, L, 128] on the GPU."""
        x = self.embed_ids(ids)
        cos, sin = self.rope(torch.arange(x.size(1)))
        kv = []
        for i, w in self.weights(range(self.n)):
            x, k, v = self.layer(w, x, cos, sin)
            kv.append((k.contiguous(), v.contiguous()))
        return kv

    def _mask(self, past, t):
        mask = torch.ones(t, past + t, dtype=torch.bool, device=self.device)
        mask[:, past:] = torch.ones(t, t, dtype=torch.bool, device=self.device).tril()
        return mask

    @torch.inference_mode()
    def suffix_logits(self, kv, ids, tail=None, keep=None):
        """Logits (float32) of the last `tail` suffix positions given a document cache kv.

        kv: list of (K, V) or (K, V, mask[1, 8, L]) with a common physical length equal to the document length."""
        past = kv[0][0].size(2)
        x = self.embed_ids(ids)
        t = x.size(1)
        cos, sin = self.rope(torch.arange(past, past + t))
        base = self._mask(past, t)
        for i, w in self.weights(range(self.n)):
            mask = base
            if len(kv[i]) == 3 and kv[i][2] is not None:
                visible = torch.cat((kv[i][2].repeat_interleave(4, 1),
                                     torch.ones(1, 32, t, dtype=torch.bool, device=self.device)), -1)
                mask = base[None, None] & visible[:, :, None]
            x, k, v = self.layer(w, x, cos, sin, past=kv[i][:2], mask=mask)
            if keep is not None:
                keep.append((k, v))
        x = rms(x[:, -tail:] if tail else x, self.norm)
        return F.linear(x, self.head if self.head.is_cuda else self.head.to(self.device))[0].float()

    @torch.inference_mode()
    def greedy(self, kv, question, eos, cap, draft=(), document=None, ngram=3, look=12):
        """Greedy answer (token list). Verifies `draft` first, then prompt-lookup drafts; exact greedy output."""
        out, passes, draft = [], 0, list(draft)[:cap]
        context = list(document or []) + list(question)
        first = None
        while len(out) < cap:
            ids = list(question) + out + draft
            tail = len(draft) + 1
            logits = self.suffix_logits(kv, ids, tail=tail)
            passes += 1
            best = logits.argmax(-1).tolist()
            if first is None:
                first = logits
            take = 0
            while take < len(draft) and best[take] == draft[take]:
                take += 1
            new = draft[:take] + [best[take]]
            for token in new:
                out.append(token)
                if token in eos or len(out) >= cap:
                    return out, passes, first
            draft = []
            text = context + out
            for n in range(ngram, 0, -1):
                key = text[-n:]
                for s in range(len(text) - n - 1, -1, -1):
                    if text[s:s + n] == key:
                        draft = text[s + n:s + n + look]
                        break
                if draft:
                    break
            draft = draft[:cap - len(out) - 1]
        return out, passes, first

    def kv_gradient(self, kv, ids, labels_from, seed=0, targets=None):
        """Gradients of the summed suffix cross entropy with respect to each layer's cached K and V.

        Labels are sampled from the model itself (true Fisher) unless targets are given.
        Yields (layer, gK, gV) from the last layer to the first. Positions >= labels_from contribute."""
        past = kv[0][0].size(2)
        with torch.no_grad():
            x = self.embed_ids(ids)
            t = x.size(1)
            cos, sin = self.rope(torch.arange(past, past + t))
            mask = self._mask(past, t)
            inputs = []
            for i, w in self.weights(range(self.n)):
                inputs.append(x)
                x, _, _ = self.layer(w, x, cos, sin, past=kv[i][:2], mask=mask)
        with torch.enable_grad():
            leaf = x.detach().requires_grad_()
            head = self.head if self.head.is_cuda else self.head.to(self.device)
            logits = F.linear(rms(leaf[:, labels_from:], self.norm), head)[0].float()
            if targets is None:
                g = torch.Generator(device=self.device).manual_seed(seed)
                targets = torch.multinomial(logits.detach().softmax(-1), 1, generator=g).flatten()
            loss = F.cross_entropy(logits, targets, reduction="sum")
            back = torch.autograd.grad(loss, leaf)[0]
        for i, w in self.weights(range(self.n - 1, -1, -1)):
            with torch.enable_grad():
                leaf = inputs.pop().detach().requires_grad_()
                key = kv[i][0].detach().requires_grad_()
                value = kv[i][1].detach().requires_grad_()
                y, _, _ = self.layer(w, leaf, cos, sin, past=(key, value), mask=mask)
                back, gk, gv = torch.autograd.grad(y, (leaf, key, value), grad_outputs=back)
            yield i, gk, gv
