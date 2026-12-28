"""Evaluation helpers for the job server: query-agnostic flow, teacher-forced agreement with the BF16 answer, real greedy scores."""
import json, time
import torch


class Kit:
    def __init__(self, E, R, cases, tok, eos):
        self.E, self.R, self.cases, self.tok, self.eos = E, R, cases, tok, eos
        self.refs = {}
        self.kv = (None, None)
        self.out = R / ".cache/r2/results.jsonl"

    def ref(self, n):
        if n not in self.refs:
            self.refs[n] = torch.load(self.R / f".cache/r2/refs/{n:02d}.pt")
        return self.refs[n]

    def bf16(self, n):
        if self.kv[0] != n:
            self.kv = (None, None)
            self.kv = (n, self.E.prefill(self.cases[n]["pre"]))
        return self.kv[1]

    @torch.inference_mode()
    def force(self, kv, n):
        """One pass over the BF16 greedy answer: summed KL, agreement, smallest margin of the BF16 token."""
        ref = self.ref(n); out = ref["out"]
        logits = self.E.suffix_logits(kv, self.cases[n]["suf"] + out[:-1], tail=len(out))
        lq = logits.log_softmax(-1); lp = ref["logp"].cuda().float()
        kl = (lp.exp() * (lp - lq)).nan_to_num(0).sum(-1)
        target = torch.tensor(out, device="cuda")
        agree = logits.argmax(-1) == target
        own = lq.gather(1, target[:, None])[:, 0]
        other = lq.scatter(1, target[:, None], -torch.inf).amax(-1)
        return dict(kl=kl.mean().item(), klmax=kl.max().item(), agree=agree.float().mean().item(), exact=bool(agree.all()), margin=(own - other).min().item())

    @torch.inference_mode()
    def answer(self, kv, n):
        out, passes, _ = self.E.greedy(kv, self.cases[n]["suf"], self.eos, self.cases[n]["cap"], draft=self.ref(n)["out"], document=self.cases[n]["pre"])
        return self.tok.decode(out, skip_special_tokens=True)

    def raw(self, n):
        return 147456 * len(self.cases[n]["pre"])

    def test(self, name, codec, ns, greedy=False, quiet=False):
        """codec(kv) -> (kv_hat, payload_bytes)"""
        for n in ns:
            kv = self.bf16(n); t = time.time()
            hat, size = codec(kv); torch.cuda.synchronize(); t = time.time() - t
            row = dict(name=name, case=n, id=self.cases[n]["id"], ratio=self.raw(n) / size, bytes=int(size), sec=round(t, 2), **self.force(hat, n))
            if greedy and not row["exact"]:
                row["text"] = self.answer(hat, n)
            del hat
            with self.out.open("a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not quiet:
                print(f"{name:14s} {n:2d} {row['id'][:28]:28s} {row['ratio']:7.1f}x kl {row['kl']:.4f} max {row['klmax']:.3f} agree {row['agree']:.3f} margin {row['margin']:+.2f} {'EXACT' if row['exact'] else ''} {t:.1f}s", flush=True)
