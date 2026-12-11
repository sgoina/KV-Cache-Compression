"""Compare full-context codecs on retrieval, LongBench and held-out continuation."""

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

from benchmark import (
    cache_from_pairs, cast_cache, greedy, load_model, make_prompt, prefill, report_cuda_peaks, run_worker, synchronize,
)
from compress import JointPCAKVCompressor, KVCompressor, ScalarKVCompressor, TransformKVCompressor


QA_RANGES = (
    ("qasper", 4096, 6144),
    ("hotpotqa", 8192, 11264),
    ("multifieldqa_en", 12288, 16384),
    ("multifieldqa_en", 4096, 6144),
    ("qasper", 7168, 11264),
    ("musique", 12288, 16384),
)
HOLDOUT_QA_RANGES = (
    ("2wikimqa", 4096, 6144),
    ("2wikimqa", 8192, 12288),
    ("hotpotqa", 12288, 16384),
    ("triviaqa", 4096, 6144),
    ("multifieldqa_en", 8192, 12000),
    ("musique", 14336, 16384),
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


def qa_cases(tokenizer, archive, quick, ranges=QA_RANGES):
    with zipfile.ZipFile(archive) as corpus:
        for dataset, lower, upper in ranges[:3] if quick else ranges:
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


def run_qa(model, tokenizer, cache, inputs, targets, limit):
    device = model.get_input_embeddings().weight.device
    tokens = greedy(model, torch.tensor([inputs], device=device), cache, limit)
    text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    folded = text.casefold()
    match = any(answer.strip().casefold() in folded for answer in targets if answer.strip())
    return dict(f1=qa_score(text, targets), match=match, text=text, tokens=tokens)


def run_continuation(model, cache, inputs, targets, reference=None):
    cache = cache_from_pairs(model.config, cache)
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
    if profile[0] == "KVTC":
        _, path, mode = profile
        return f"KVTC+TurboQuant+ {Path(path).stem} ({mode})"
    kind, key_rank, value_rank, key_bits, value_bits, *extras = profile
    label = f"{kind} K{key_rank}/{key_bits} V{value_rank}/{value_bits}"
    if extras:
        mixed, residual, anchors = extras
        label += f" mix={mixed} residual={residual} anchors={anchors}"
    return label


def codec_for(profile, model, tokenizer, args):
    if profile is None:
        return ScalarKVCompressor(model, tokenizer)
    kind, *settings = profile
    if kind == "KVTC":
        path, mode = settings
        return KVCompressor(model, tokenizer, assets_path=path, gqa_anchors=mode != "global", deflate=mode == "deflate")
    if kind == "PCA":
        codec = TransformKVCompressor(model, tokenizer, assets_path=args.pca_assets)
    else:
        codec = JointPCAKVCompressor(model, tokenizer, assets_path=args.svd_assets)
    codec.profile = tuple(settings)
    return codec


def benchmark_cases(args, tokenizer):
    for length in args.lengths:
        for index in range(args.case_start, args.case_start + args.retrieval):
            ids, answer = make_prompt(tokenizer, length, index)
            yield f"retrieval/{length}/{index}", "retrieval", ids[:-1], ids[-1:], [answer]
    ranges = HOLDOUT_QA_RANGES if args.holdout else QA_RANGES
    yield from qa_cases(tokenizer, args.data / "longbench.zip", args.quick, ranges)
    if not args.no_continuation:
        yield from text_cases(tokenizer, args.data, args.quick)


@torch.inference_mode()
def encode_cases(args, profiles, directory):
    model, tokenizer, devices = load_model(args)
    device = model.model.embed_tokens.weight.device
    codecs = [codec_for(profile, model, tokenizer, args) for profile in profiles]
    manifest = directory / "records.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if args.resume_encode else []
    if records and [entry["profile"] for entry in records[0]["files"]] != json.loads(json.dumps(profiles)):
        raise ValueError("Resume encoding with the same ordered benchmark profiles")
    for index, (name, kind, ids, inputs, targets) in enumerate(benchmark_cases(args, tokenizer)):
        if index < len(records):
            recorded = records[index]
            if (recorded["name"], recorded["length"], recorded["inputs"]) != (name, len(ids), inputs):
                raise ValueError("Resume encoding with the same benchmark cases")
            continue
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
            print(f"{name} {profile_name(profile)} bytes={files[-1]['size']} encode={encode:.3f}s save={save:.3f}s",
                  flush=True)
        del queries
        start = time.perf_counter()
        cast_cache(kv, model.dtype)
        if kind != "lm":
            reference = run_qa(model, tokenizer, kv, inputs, targets, args.max_new_tokens)
        else:
            reference, logits = run_continuation(model, kv, inputs, targets)
            torch.save(logits.cpu(), directory / f"{index}-reference.pt")
            del logits, kv
        synchronize(*devices)
        generate = time.perf_counter() - start
        print(f"{name}, {len(ids)} tokens: reference={reference}, prefill={prefill_seconds:.3f}s, "
              f"generate={generate:.3f}s targets={targets if kind != 'lm' else len(targets)}", flush=True)
        records.append(dict(name=name, kind=kind, inputs=inputs, targets=targets, length=len(ids),
                            raw=raw, prefill=prefill_seconds, reference=reference, files=files))
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(records), encoding="utf-8")
        temporary.replace(manifest)
    report_cuda_peaks(devices)


@torch.inference_mode()
def decode_cases(args, profiles, directory):
    model, tokenizer, devices = load_model(args)
    records = json.loads((directory / "records.json").read_text(encoding="utf-8"))
    codecs = [codec_for(profile, model, tokenizer, args) for profile in profiles]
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
            start = time.perf_counter()
            cast_cache(cache, model.dtype)
            if kind != "lm":
                output = run_qa(model, tokenizer, cache, record["inputs"], record["targets"], args.max_new_tokens)
                metrics = {f"{kind}_f1": output["f1"], f"{kind}_hits": int(output["match"]),
                           "same": int(output["tokens"] == record["reference"]["tokens"]),
                           "preserved": int(output["match"] and record["reference"]["match"])}
                detail = f" answer={output['text']!r}"
            else:
                metrics, _ = run_continuation(model, cache, record["inputs"], record["targets"], reference)
                detail = ""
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
            if index or len(records) == 1:
                stats.update(warm=1, warm_codec=codec_seconds, warm_io=io_seconds, warm_total=total)
            rendered = ", ".join(f"{key}={value:.4f}" for key, value in metrics.items())
            print(f"{record['name']}, {record['length']} tokens, {name}: "
                  f"{record['raw'] / entry['size']:.3f}x, {rendered}, codec={codec_seconds:.3f}s, "
                  f"save+load={io_seconds:.3f}s, generate={generate:.3f}s, total={total:.2f}s{detail}", flush=True)
    qa = [record["reference"] for record in records if record["kind"] == "qa"]
    retrieval = [record["reference"] for record in records if record["kind"] == "retrieval"]
    lm = [record["reference"]["nll"] for record in records if record["kind"] == "lm"]
    matches = sum(result["match"] for result in qa + retrieval)
    print(f"Uncompressed: QA hits={sum(row['match'] for row in qa)}/{len(qa)}, "
          f"QA F1={sum(row['f1'] for row in qa) / len(qa):.4f}, "
          f"retrieval hits={sum(row['match'] for row in retrieval)}/{len(retrieval)}, "
          f"NLL={sum(lm) / len(lm) if lm else 0:.4f} over {len(lm)}")
    for name, stats in results.items():
        ratio = stats["raw"] / stats["size"]
        relative = 100 * (stats["qa_hits"] + stats["retrieval_hits"]) / matches if matches else float("nan")
        warm = stats["warm"]
        continuation = (f"NLL={stats['nll']/stats['lm']:.4f}, KL={stats['kl']/stats['lm']:.4f}, "
                        f"top1={stats['top1']/stats['lm']:.4f}, ") if stats["lm"] else ""
        print(f"{name}: {ratio:.3f}x, QA F1={stats['qa_f1']/stats['qa']:.4f}, "
              f"QA hits={stats['qa_hits']}/{stats['qa']}, retrieval={stats['retrieval_hits']}/{stats['retrieval']}, "
              f"relative={relative:.2f}, preserved={stats['preserved']}/{matches}, same={stats['same']}, "
              f"{continuation} codec={stats['warm_codec']/warm:.3f}s, "
              f"save+load={stats['warm_io']/warm:.3f}s, total={stats['warm_total']/warm:.3f}s, warm={warm}", flush=True)
    report_cuda_peaks(devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--data", type=Path, default=Path(".cache/transform-data"))
    parser.add_argument("--gpu-memory", default="10GiB")
    parser.add_argument("--first-gpu-layers", type=int, help="Place this many layers and the LM head on the first of two GPUs")
    parser.add_argument("--cpu-memory", default="12GiB")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-dtype", default="auto")
    parser.add_argument("--prefill-chunk-size", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--quick", action="store_true", help="Three QA cases and one continuation")
    parser.add_argument("--holdout", action="store_true", help="Use the six LongBench cases from the Ada-CAKE comparison")
    parser.add_argument("--no-continuation", action="store_true")
    parser.add_argument("--retrieval", type=int, default=0, help="Catalogue questions per context length")
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096, 8193, 16384])
    parser.add_argument("--case-start", type=int, default=0)
    parser.add_argument("--payload-directory", type=Path, help="Keep serialized cases in this directory for separate decoding")
    parser.add_argument("--decode-only", action="store_true", help="Decode the cases saved by a previous run")
    parser.add_argument("--resume-encode", action="store_true", help="Continue encoding after the cases in the saved manifest")
    parser.add_argument("--pca-assets", type=Path, help="Original #247 PCA asset")
    parser.add_argument("--svd-assets", type=Path, help="Joint PCA projection asset for the #503 codec")
    parser.add_argument("--kvtc-assets", type=Path, action="append", help="KVTC projection and learned bit plan")
    parser.add_argument("--kvtc-ablation", nargs=2, action="append", metavar=("MODE", "ASSETS"),
                        help="Test a KVTC asset in global or deflate mode")
    parser.add_argument("--profile", nargs=4, type=int, action="append",
                        metavar=("KEY_RANK", "VALUE_RANK", "KEY_BITS", "VALUE_BITS"))
    parser.add_argument("--svd-profile", nargs=7, type=int, action="append",
                        metavar=("KEY_RANK", "VALUE_RANK", "KEY_BITS", "VALUE_BITS", "MIXED", "RESIDUAL", "ANCHORS"))
    args = parser.parse_args()
    if min(args.lengths) < 1 or args.retrieval < 0 or args.case_start < 0:
        parser.error("Require positive context lengths and non-negative retrieval count and starting index")
    if args.resume_encode and (args.payload_directory is None or args.decode_only):
        parser.error("Resuming encoding requires --payload-directory and an encoding run")
    if args.profile and args.pca_assets is None:
        parser.error("Provide --pca-assets for the original PCA profiles")
    pca = args.profile or ([TransformKVCompressor.profile] if args.pca_assets else [])
    if args.svd_profile and args.svd_assets is None:
        parser.error("Provide --svd-assets for the joint PCA profiles")
    svd = args.svd_profile or ([JointPCAKVCompressor.profile] if args.svd_assets else [])
    kvtc = args.kvtc_assets or ([] if args.svd_assets else [KVCompressor.assets_path])
    for key, value, key_bits, value_bits, mixed, residual, anchors in svd:
        if min(key, value) <= 0 or any(rank % 8 for rank in (key, value, residual)) or min(residual, anchors) < 0:
            parser.error("Ranks must be multiples of eight and anchor counts non-negative")
        if key_bits not in (2, 3, 4) or value_bits not in (2, 3, 4) or mixed not in (0, 1):
            parser.error("Use two to four bits and a mixed precision flag of zero or one")
    ablations = args.kvtc_ablation or []
    if any(mode not in ("global", "deflate") for mode, _ in ablations):
        parser.error("Use global or deflate for the KVTC ablation mode")
    profiles = [None, *(("PCA", *p) for p in pca), *(("SVD", *p) for p in svd),
                *(("KVTC", str(path), "gqa") for path in kvtc), *(("KVTC", path, mode) for mode, path in ablations)]
    context = multiprocessing.get_context("spawn")
    if args.decode_only:
        if args.payload_directory is None:
            parser.error("--decode-only requires --payload-directory")
        records = json.loads((args.payload_directory / "records.json").read_text(encoding="utf-8"))
        profiles = [entry["profile"] for entry in records[0]["files"]]
        run_worker(context, decode_cases, args, profiles, args.payload_directory)
        raise SystemExit
    download(args.data / "longbench.zip", ARCHIVE_URL)
    print(f"Profiles: {[profile_name(profile) for profile in profiles]}", flush=True)
    if args.payload_directory is not None:
        args.payload_directory.mkdir(parents=True, exist_ok=True)
        if args.resume_encode and not (args.payload_directory / "records.json").is_file():
            parser.error("Provide the directory containing the prior encoding manifest")
        if not args.resume_encode and any(args.payload_directory.iterdir()):
            parser.error("Choose an empty directory when encoding benchmark cases")
        run_worker(context, encode_cases, args, profiles, args.payload_directory)
        run_worker(context, decode_cases, args, profiles, args.payload_directory)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            run_worker(context, encode_cases, args, profiles, directory)
            run_worker(context, decode_cases, args, profiles, directory)
