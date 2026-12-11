"""Compare cache codecs on public document QA and held-out text continuation."""

import argparse
from collections import Counter
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import string
import tempfile
import time
from urllib.request import Request, urlopen
import zipfile

import torch

from benchmark import cast_cache, greedy, load_model, prefill, run_worker, synchronize
from compress import KVCompressor, ScalarKVCompressor


QA_RANGES = (
    ("qasper", 4096, 6144),
    ("hotpotqa", 8192, 11264),
    ("multifieldqa_en", 12288, 16384),
    ("multifieldqa_en", 4096, 6144),
    ("qasper", 7168, 11264),
    ("musique", 12288, 16384),
)
CONTINUATIONS = (
    ("carroll.txt", "https://www.gutenberg.org/cache/epub/11/pg11.txt", 4096),
    ("ast.py.txt", "https://raw.githubusercontent.com/python/cpython/v3.13.5/Lib/ast.py", 8193),
    ("shelley.txt", "https://www.gutenberg.org/cache/epub/84/pg84.txt", 16384),
)
ARCHIVE_URL = "https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip"


def download(path, url):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".partial")
        options = Request(url, headers={"User-Agent": "KV-Cache-Compression evaluation"})
        with urlopen(options, timeout=60) as source, temporary.open("wb") as output:
            while block := source.read(1024 * 1024):
                output.write(block)
        temporary.replace(path)
    with path.open("rb") as source:
        print(f"{path.name}: sha256={hashlib.file_digest(source, 'sha256').hexdigest()} {url}", flush=True)
    return path


def qa_cases(tokenizer, archive, quick):
    with zipfile.ZipFile(archive) as corpus:
        for dataset, lower, upper in QA_RANGES[:3] if quick else QA_RANGES:
            with corpus.open(f"data/{dataset}.jsonl") as rows:
                for index, line in enumerate(rows):
                    row = json.loads(line)
                    messages = [
                        {"role": "system", "content": "Answer the question using the provided documents. Give a short answer."},
                        {"role": "user", "content": f"Documents:\n{row['context']}\n\nQuestion: {row['input']}"},
                    ]
                    prompt = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                    ids = tokenizer.encode(prompt, add_special_tokens=False)
                    if lower <= len(ids) - 1 <= upper:
                        yield (f"{dataset}/{index}", "qa", ids[:-1], ids[-1:], row["answers"])
                        break
                else:
                    raise ValueError(f"No {dataset} row fits {lower}–{upper} tokens")


def text_cases(tokenizer, directory, quick):
    for name, url, length in CONTINUATIONS[:1] if quick else CONTINUATIONS:
        path = download(directory / name, url)
        ids = tokenizer.encode(path.read_text(encoding="utf-8-sig"), add_special_tokens=False)
        offset = 1024
        continuation = ids[offset + length:offset + length + 65]
        if len(continuation) != 65:
            raise ValueError(f"Insufficient tokens in {name} for the continuation probe")
        yield (name, "lm", ids[offset:offset + length], continuation[:-1], continuation[1:])


def normalize(text):
    text = text.casefold().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def qa_score(prediction, answers):
    predicted = normalize(prediction)
    scores = []
    for answer in answers:
        expected = normalize(answer)
        shared = sum((Counter(predicted) & Counter(expected)).values())
        scores.append(2 * shared / max(1, len(predicted) + len(expected)))
    return max(scores, default=0.0)


def run_continuation(model, cache, inputs, targets, reference=None):
    from transformers import DynamicCache

    cache = DynamicCache(ddp_cache_data=cache, config=model.config)
    device = model.model.embed_tokens.weight.device
    tokens = torch.tensor([inputs], device=device)
    labels = torch.tensor(targets, device=device)
    logits = model(input_ids=tokens, past_key_values=cache, use_cache=True).logits[0].float()
    probabilities = logits.log_softmax(-1)
    metrics = {"nll": torch.nn.functional.nll_loss(probabilities, labels).item()}
    if reference is not None:
        reference = reference.to(device).float()
        metrics["kl"] = torch.nn.functional.kl_div(
            probabilities, reference, reduction="batchmean", log_target=True,
        ).item()
        metrics["top1"] = (probabilities.argmax(-1) == reference.argmax(-1)).float().mean().item()
    return metrics, probabilities


def profile_name(profile):
    if profile is None:
        return "scalar K3V2"
    key_rank, value_rank, key_bits, value_bits = profile
    return f"PCA K{key_rank}/{key_bits} V{value_rank}/{value_bits}"


def codec_for(profile, model, tokenizer):
    if profile is None:
        return ScalarKVCompressor(model, tokenizer)
    codec = KVCompressor(model, tokenizer)
    codec.profile = tuple(profile)
    return codec


@torch.inference_mode()
def encode_cases(args, profiles, directory):
    model, tokenizer, devices = load_model(args)
    device = model.model.embed_tokens.weight.device
    cases = list(qa_cases(tokenizer, args.data / "longbench.zip", args.quick))
    cases.extend(text_cases(tokenizer, args.data, args.quick))
    codecs = [codec_for(profile, model, tokenizer) for profile in profiles]
    records = []
    for index, (name, kind, ids, inputs, targets) in enumerate(cases):
        start = time.perf_counter()
        kv, queries = prefill(model, torch.tensor([ids], device=device), 64, args.prefill_chunk_size)
        cast_cache(kv, torch.bfloat16)
        queries = [query.to(dtype=torch.bfloat16) for query in queries]
        synchronize(*devices)
        prefill_seconds = time.perf_counter() - start
        raw = sum(tensor.nbytes for layer in kv for tensor in layer)
        files = []
        for offset, (profile, codec) in enumerate(zip(profiles, codecs, strict=True)):
            path = directory / f"{index}-{offset}.pt"
            start = time.perf_counter()
            payload = codec.compress(kv, queries, {"context_length": len(ids)})
            synchronize(*devices)
            encode = time.perf_counter() - start
            start = time.perf_counter()
            torch.save(payload, path)
            save = time.perf_counter() - start
            del payload
            files.append(dict(profile=profile, path=path.name, size=path.stat().st_size, encode=encode, save=save))
        del queries
        cast_cache(kv, model.dtype)
        if kind == "qa":
            prediction = greedy(model, torch.tensor([inputs], device=device), kv, args.max_new_tokens)
            reference = {"f1": qa_score(tokenizer.decode(prediction), targets)}
        else:
            reference, logits = run_continuation(model, kv, inputs, targets)
            torch.save(logits.cpu(), directory / f"{index}-reference.pt")
            del logits, kv
        print(f"{name}, {len(ids)} tokens: reference={reference}, prefill={prefill_seconds:.3f}s", flush=True)
        records.append(dict(name=name, kind=kind, inputs=inputs, targets=targets, length=len(ids),
                            raw=raw, prefill=prefill_seconds, reference=reference, files=files))
    (directory / "records.json").write_text(json.dumps(records), encoding="utf-8")


@torch.inference_mode()
def decode_cases(args, profiles, directory):
    model, tokenizer, devices = load_model(args)
    device = model.model.embed_tokens.weight.device
    records = json.loads((directory / "records.json").read_text(encoding="utf-8"))
    codecs = [codec_for(profile, model, tokenizer) for profile in profiles]
    results = {profile_name(profile): Counter() for profile in profiles}
    for index, record in enumerate(records):
        kind = record["kind"]
        reference = (torch.load(directory / f"{index}-reference.pt", weights_only=True)
                     if kind == "lm" else None)
        for codec, entry in zip(codecs, record["files"], strict=True):
            path = directory / entry["path"]
            start = time.perf_counter()
            payload = torch.load(path, weights_only=True)
            synchronize(*devices)
            load = time.perf_counter() - start
            start = time.perf_counter()
            cache = codec.decompress(payload)
            synchronize(*devices)
            decode = time.perf_counter() - start
            assert len(cache) == 36
            assert all(tensor.shape == (1, 8, record["length"], 128) and tensor.dtype == torch.bfloat16
                       for layer in cache for tensor in layer)
            del payload
            path.unlink()
            start = time.perf_counter()
            cast_cache(cache, model.dtype)
            if kind == "qa":
                seed = torch.tensor([record["inputs"]], device=device)
                prediction = greedy(model, seed, cache, args.max_new_tokens)
                metrics = {"f1": qa_score(tokenizer.decode(prediction), record["targets"])}
            else:
                metrics, _ = run_continuation(model, cache, record["inputs"], record["targets"], reference)
            del cache
            synchronize(*devices)
            generate = time.perf_counter() - start
            name = profile_name(entry["profile"])
            stats = results[name]
            stats.update(metrics)
            stats[kind] += 1
            io_seconds = entry["save"] + load
            codec_seconds = entry["encode"] + decode
            stats.update(raw=record["raw"], size=entry["size"], codec=codec_seconds, io=io_seconds)
            total = record["prefill"] + codec_seconds + io_seconds + generate
            rendered = ", ".join(f"{key}={value:.4f}" for key, value in metrics.items())
            print(f"{record['name']}, {record['length']} tokens, {name}: "
                  f"{record['raw'] / entry['size']:.3f}x, {rendered}, codec={codec_seconds:.3f}s, "
                  f"save+load={io_seconds:.3f}s, total={total:.2f}s", flush=True)
    qa = [record["reference"]["f1"] for record in records if record["kind"] == "qa"]
    lm = [record["reference"]["nll"] for record in records if record["kind"] == "lm"]
    print(f"Uncompressed: QA F1={sum(qa)/len(qa):.4f} over {len(qa)}, NLL={sum(lm)/len(lm):.4f} over {len(lm)}")
    for name, stats in results.items():
        print(f"{name}: {stats['raw']/stats['size']:.3f}x, QA F1={stats['f1']/stats['qa']:.4f}, "
              f"NLL={stats['nll']/stats['lm']:.4f}, KL={stats['kl']/stats['lm']:.4f}, "
              f"top1={stats['top1']/stats['lm']:.4f}, mean codec={stats['codec']/len(records):.3f}s, "
              f"mean save+load={stats['io']/len(records):.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--data", type=Path, default=Path(".cache/transform-data"))
    parser.add_argument("--gpu-memory", default="10GiB")
    parser.add_argument("--cpu-memory", default="12GiB")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-dtype", default="auto")
    parser.add_argument("--prefill-chunk-size", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--quick", action="store_true", help="Three QA cases and one continuation")
    parser.add_argument("--profile", nargs=4, type=int, action="append",
                        metavar=("KEY_RANK", "VALUE_RANK", "KEY_BITS", "VALUE_BITS"))
    args = parser.parse_args()
    download(args.data / "longbench.zip", ARCHIVE_URL)
    profiles = [None, *map(tuple, args.profile or [KVCompressor.profile])]
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        run_worker(context, encode_cases, args, profiles, directory)
        run_worker(context, decode_cases, args, profiles, directory)
