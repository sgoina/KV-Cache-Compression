"""Compare codecs on long-context QA, retrieval and held-out continuation."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import multiprocessing
from pathlib import Path
import random
import re
import string
import sys
import tempfile
import time
from urllib.request import Request, urlopen
import zipfile

import torch

from benchmark import (
    cast_cache, decoding_cache, greedy, grouped_decode_attention, load_model, make_prompt, measure_cache, prefill,
    report_cuda_peaks, run_worker, synchronize,
)
from benchmark_ledger import ledger_prompt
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
QA_LIMITS = {"qasper": 96, "hotpotqa": 96, "multifieldqa_en": 128, "musique": 96, "2wikimqa": 96, "triviaqa": 64}
PROMPT_PROTOCOL = "full-prompt-replay"


@dataclass(frozen=True)
class EvaluationCase:
    name: str
    kind: str
    ids: list[int]
    inputs: list[int]
    targets: list[str] | list[int]
    limit: int = 0
    short_ids: list[int] | None = None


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


def qa_cases(tokenizer, archive, quick, ranges=QA_RANGES, *, samples=1, seed=None, exclude=(), tail_tokens=0):
    used = set(exclude)
    marker = "__BENCHMARK_DOCUMENTS__"
    with zipfile.ZipFile(archive) as corpus:
        for dataset, lower, upper in ranges[:3] if quick else ranges:
            with corpus.open(f"data/{dataset}.jsonl") as rows:
                indexed = enumerate(rows)
                if seed is not None:
                    indexed = list(indexed)
                    random.Random(f"{seed}/{dataset}/{lower}/{upper}").shuffle(indexed)
                count = 0
                for index, line in indexed:
                    name = f"{dataset}/{index}"
                    if name in used:
                        continue
                    row = json.loads(line)
                    messages = [
                        {"role": "system", "content": "Answer the question using the provided documents. Give a short answer."},
                        {"role": "user", "content": f"Documents:\n{marker}\n\nQuestion: {row['input']}"},
                    ]
                    prompt = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
                    )
                    head, tail = prompt.split(marker, 1)
                    ids = tokenizer.encode(head + row["context"] + tail, add_special_tokens=False, verbose=False)
                    if lower <= len(ids) <= upper:
                        short = None
                        if tail_tokens:
                            context = tokenizer.encode(row["context"], add_special_tokens=False, verbose=False)
                            short = (tokenizer.encode(head, add_special_tokens=False) + context[-tail_tokens:]
                                     + tokenizer.encode(tail, add_special_tokens=False))
                        used.add(name)
                        count += 1
                        yield EvaluationCase(name, "qa", ids, ids[-1:], row["answers"], QA_LIMITS[dataset], short)
                        if count == samples:
                            break
                else:
                    raise ValueError(f"Found {count}/{samples} unused {dataset} rows in {lower}–{upper} tokens")


def text_cases(tokenizer, directory, quick):
    for name, url, length in CONTINUATIONS[:1] if quick else CONTINUATIONS:
        path = download(directory / name, url)
        ids = tokenizer.encode(path.read_text(encoding="utf-8-sig"), add_special_tokens=False)
        offset = 1024
        continuation = ids[offset + length:offset + length + 65]
        if len(continuation) != 65:
            raise ValueError(f"Insufficient tokens in {name} for the continuation probe")
        yield EvaluationCase(name, "lm", ids[offset:offset + length], continuation[:-1], continuation[1:])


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


def answer_scores(text, targets, kind):
    references = [", ".join(targets)] if kind == "ledger" else targets
    folded = text.strip().casefold()
    expected = [answer.strip().casefold() for answer in references if answer.strip()]
    exact = folded in expected
    match = any(answer in folded for answer in expected)
    task_score = float(match)
    if kind == "ledger":
        actual_codes = re.findall(r"(?<!\d)\d{5}(?!\d)", text)
        aligned = sum(actual == target for actual, target in zip(actual_codes, targets))
        task_score = aligned / max(1, len(targets), len(actual_codes))
        text = " ".join(actual_codes)
    return dict(exact=exact, match=match, f1=qa_score(text, references), task=task_score)


def run_qa(model, tokenizer, cache, inputs, targets, limit, position_start, kind, *, replay_prompt=True):
    device = model.get_input_embeddings().weight.device
    tokens = greedy(model, torch.tensor([inputs], device=device), cache, limit, position_start=position_start,
                    replay_prompt=replay_prompt)
    text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    return dict(**answer_scores(text, targets, kind), text=text, tokens=tokens, capped=len(tokens) == limit)


def run_continuation(model, cache, inputs, targets, position_start, reference=None):
    device = model.model.embed_tokens.weight.device
    tokens = torch.tensor([inputs], device=device)
    labels = torch.tensor(targets, device=device)
    position_ids = torch.arange(position_start, position_start + len(inputs), device=device)[None]
    with decoding_cache(model, cache, len(inputs), query_length=len(inputs)) as dynamic:
        logits = model(input_ids=tokens, past_key_values=dynamic, position_ids=position_ids,
                       attention_mask={"full_attention": None}, use_cache=True).logits[0].float()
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
    if profile[0] == "package":
        return str(profile[1])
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
    if kind == "package":
        source = Path(settings[0], "compress.py").resolve()
        module_name = "benchmark_submission_" + hashlib.sha256(str(source).encode()).hexdigest()[:16]
        if module_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(module_name, source)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        return sys.modules[module_name].KVCompressor(model, tokenizer)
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
            yield EvaluationCase(f"retrieval/{length}/{index}", "retrieval", ids, ids[-1:], [answer], 16)
        for index in range(args.case_start, args.case_start + args.ledger):
            name, ids, targets, limit, short = ledger_prompt(tokenizer, length, index, args.seed, args.tail_tokens)
            yield EvaluationCase(name, "ledger", ids, ids[-1:], targets, limit, short)
    if args.qa_samples:
        archive = args.data / "longbench.zip"
        ranges = HOLDOUT_QA_RANGES if args.holdout else QA_RANGES
        legacy = {case.name for group in (QA_RANGES, HOLDOUT_QA_RANGES)
                  for case in qa_cases(tokenizer, archive, False, group)} if args.qa_seed is not None else ()
        yield from qa_cases(tokenizer, archive, args.quick, ranges, samples=args.qa_samples, seed=args.qa_seed,
                            exclude=legacy, tail_tokens=args.tail_tokens)
    if not args.no_continuation:
        yield from text_cases(tokenizer, args.data, args.quick)


@torch.inference_mode()
def encode_cases(args, profiles, directory):
    model, tokenizer, devices = load_model(args)
    device = model.model.embed_tokens.weight.device
    codecs = [codec_for(profile, model, tokenizer, args) for profile in profiles]
    observers = tuple(codec.observe_prefill for codec in codecs if callable(getattr(codec, "observe_prefill", None)))
    if observers:
        print(f"Shared prefill timing includes {len(observers)} codec observer(s)", flush=True)
    windows = [getattr(codec, "query_window", 64) for codec in codecs]
    references = None
    if args.reference_manifest is not None:
        references = {row["name"]: row for row in json.loads(args.reference_manifest.read_text(encoding="utf-8"))}
        print(f"Reusing uncompressed answers from {args.reference_manifest}", flush=True)
    manifest = directory / "records.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if args.resume_encode else []
    if records and [entry["profile"] for entry in records[0]["files"]] != json.loads(json.dumps(profiles)):
        raise ValueError("Resume encoding with the same ordered benchmark profiles")
    case_count = 0
    for index, case in enumerate(benchmark_cases(args, tokenizer)):
        case_count += 1
        name, kind, ids, inputs, targets = case.name, case.kind, case.ids, case.inputs, case.targets
        length = len(ids)
        limit = (args.max_new_tokens or case.limit) if kind != "lm" else 0
        digest = hashlib.sha256(json.dumps([name, kind, ids, inputs, targets, case.short_ids]).encode()).hexdigest()
        if index < len(records):
            recorded = records[index]
            if (recorded.get("protocol"), recorded.get("case_sha256"), recorded.get("max_new_tokens")) != (
                    PROMPT_PROTOCOL, digest, limit):
                raise ValueError("Resume encoding with the same prompt protocol, cases and generation limits")
            continue
        reused = None
        if references is not None:
            reused = references.get(name, {})
            if (reused.get("protocol"), reused.get("case_sha256"), reused.get("max_new_tokens")) != (
                    PROMPT_PROTOCOL, digest, limit):
                raise ValueError(f"Saved reference does not match the prompt and generation limit for {name}")
        start = time.perf_counter()
        input_ids = torch.tensor([ids], device=device)
        effective_windows = [min(window, length) if window > 0 else length for window in windows]
        kv, queries = prefill(model, input_ids, max(effective_windows), args.prefill_chunk_size, observers=observers)
        cast_cache(kv, torch.bfloat16)
        queries = [query.to(dtype=torch.bfloat16) for query in queries]
        synchronize(*devices)
        prefill_seconds = time.perf_counter() - start
        raw = sum(tensor.nbytes for layer in kv for tensor in layer)
        if reused is not None and reused["raw"] != raw:
            raise ValueError(f"Saved reference was built with different cache dimensions for {name}")
        files = []
        for offset, (profile, codec, window) in enumerate(zip(profiles, codecs, effective_windows, strict=True)):
            path = directory / f"{index}-{offset}.pt"
            start = time.perf_counter()
            recent = [query[..., -window:, :].contiguous() for query in queries]
            payload = codec.compress(kv, recent, dict(input_ids=input_ids, context_length=length, query_window=window))
            synchronize(*devices)
            encode = time.perf_counter() - start
            start = time.perf_counter()
            torch.save(payload, path)
            save = time.perf_counter() - start
            del payload, recent
            files.append(dict(profile=profile, path=path.name, size=path.stat().st_size, encode=encode, save=save))
            print(f"{name} {profile_name(profile)} bytes={files[-1]['size']} encode={encode:.3f}s save={save:.3f}s",
                  flush=True)
        del queries
        if reused is not None:
            del kv
            reference, tail_reference = reused["reference"], reused["tail"]
            print(f"{name}, {length} tokens: verified saved reference, prefill={prefill_seconds:.3f}s, "
                  f"limit={limit}", flush=True)
        else:
            start = time.perf_counter()
            cast_cache(kv, model.dtype)
            if kind != "lm":
                reference = run_qa(model, tokenizer, kv, inputs, targets, limit, length, kind)
            else:
                reference, logits = run_continuation(model, kv, inputs, targets, length)
                torch.save(logits.cpu(), directory / f"{index}-reference.pt")
                del logits, kv
            synchronize(*devices)
            generate = time.perf_counter() - start
            tail_reference = None
            if case.short_ids is not None:
                short = case.short_ids
                short_cache, _ = prefill(model, torch.tensor([short], device=device), 1, args.prefill_chunk_size)
                cast_cache(short_cache, torch.bfloat16)
                cast_cache(short_cache, model.dtype)
                tail_reference = run_qa(model, tokenizer, short_cache, short[-1:], targets, limit, len(short), kind)
                print(f"{name}, {len(short)} tokens: tail score={tail_reference['task']:.4f} "
                      f"answer={tail_reference['text']!r}", flush=True)
            details = {key: value for key, value in reference.items() if key != "tokens"}
            print(f"{name}, {length} tokens: reference={details}, prefill={prefill_seconds:.3f}s, "
                  f"generate={generate:.3f}s, limit={limit}, targets={targets if kind != 'lm' else len(targets)}",
                  flush=True)
        records.append(dict(name=name, kind=kind, inputs=inputs, targets=targets, length=length,
                            raw=raw, prefill=prefill_seconds, reference=reference, files=files,
                            protocol=PROMPT_PROTOCOL, case_sha256=digest, max_new_tokens=limit, tail=tail_reference))
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(records), encoding="utf-8")
        temporary.replace(manifest)
    if case_count != len(records):
        raise ValueError("Resume encoding with the same number of benchmark cases")
    report_cuda_peaks(devices)


@torch.inference_mode()
def decode_cases(args, profiles, directory):
    records = json.loads((directory / "records.json").read_text(encoding="utf-8"))
    if not records:
        raise ValueError("No encoded benchmark cases")
    if args.max_new_tokens is not None and any(
        row.get("max_new_tokens", args.max_new_tokens) != args.max_new_tokens for row in records if row["kind"] != "lm"
    ):
        raise ValueError("Decode with the same generation limit as the saved uncompressed baseline")
    if any("protocol" not in row for row in records):
        print("Legacy manifest: replaying with its held-out prompt token and saved limit (fallback: 24)", flush=True)
    model, tokenizer, devices = load_model(args)
    embeddings = model.get_input_embeddings()
    input_device = embeddings.weight.device
    if getattr(args, "grouped_decode", False):
        from transformers import AttentionInterface

        AttentionInterface.register("grouped_decode", grouped_decode_attention)
        model.set_attn_implementation("grouped_decode")
        print("Single-token SDPA shares K/V across Qwen query groups.", flush=True)
    layer_devices = [layer.self_attn.q_proj.weight.device for layer in model.model.layers]
    # Accelerate runs the CPU-offloaded layers with meta weights on the model's first GPU.
    layer_devices = [input_device if device.type == "meta" else device for device in layer_devices]
    staged = ()
    if getattr(args, "stage_io_weights", False):
        staged = ((embeddings, input_device), (model.lm_head, model.lm_head.weight.device))
        print("Staging embedding and LM weights on CPU during cache restore. Timings exclude weight transfers.",
              flush=True)
    codecs = [codec_for(profile, model, tokenizer, args) for profile in profiles]
    results = {profile_name(profile): Counter() for profile in profiles}
    baseline = Counter()
    for index, record in enumerate(records):
        kind = record["kind"]
        limit = record.get("max_new_tokens", args.max_new_tokens or 24)
        before = record["reference"]
        if kind == "lm":
            reference = torch.load(directory / f"{index}-reference.pt", weights_only=True)
            baseline.update(nll=before["nll"], lm=1)
        else:
            before.update(answer_scores(before["text"], record["targets"], kind))
            baseline.update(exact=int(before["exact"]), match=int(before["match"]), f1=before["f1"],
                            task=before["task"])
            baseline.update(answers=1, capped=int(len(before["tokens"]) == limit))
            baseline[f"{kind}_full"] += int(before["task"] == 1)
            baseline[kind] += 1
            tail = record.get("tail")
            dependent = tail is not None and before["task"] > tail["task"]
            if tail is not None:
                baseline.update(controls=1, tail=tail["task"], full_with_tail=before["task"])
            if dependent:
                baseline.update(dependent_cases=1, dependent=before["task"])
        for codec, entry in zip(codecs, record["files"], strict=True):
            path = directory / entry["path"]
            if staged:
                for module, _ in staged:
                    module.to("cpu")
                synchronize(*devices)
            start = time.perf_counter()
            payload = torch.load(path, weights_only=True)
            synchronize(*devices)
            load = time.perf_counter() - start
            start = time.perf_counter()
            cache = list(codec.decompress(payload))
            cast_cache(cache, torch.bfloat16)
            synchronize(*devices)
            decode = time.perf_counter() - start
            kept, padded = measure_cache(cache, model.config, record["length"])
            del payload
            cast_seconds = 0
            start = time.perf_counter()
            cast_cache(cache, model.dtype, layer_devices)
            if staged:
                synchronize(*devices)
                cast_seconds = time.perf_counter() - start
                torch.cuda.empty_cache()
                for module, device in staged:
                    module.to(device)
                synchronize(*devices)
                start = time.perf_counter()
            if kind != "lm":
                output = run_qa(model, tokenizer, cache, record["inputs"], record["targets"], limit, record["length"],
                                kind, replay_prompt=record.get("protocol") == PROMPT_PROTOCOL)
                metrics = {"exact": int(output["exact"]), "match": int(output["match"]), "f1": output["f1"],
                           "task": output["task"], "capped": int(output["capped"])}
                metrics.update({f"{kind}_full": int(output["task"] == 1),
                                "same": int(output["tokens"] == before["tokens"]),
                                "same_first": int(output["tokens"][:1] == before["tokens"][:1]),
                                "lost": int(output["task"] < before["task"]),
                                "gained": int(output["task"] > before["task"])})
                if dependent:
                    metrics["dependent"] = output["task"]
                detail = f" limit={limit} answer={output['text']!r}"
            else:
                metrics, _ = run_continuation(model, cache, record["inputs"], record["targets"],
                                              record["length"], reference)
                detail = ""
            del cache
            synchronize(*devices)
            generate = cast_seconds + (time.perf_counter() - start)
            name = profile_name(entry["profile"])
            stats = results[name]
            stats.update(metrics)
            stats[kind] += 1
            io_seconds = entry["save"] + load
            codec_seconds = entry["encode"] + decode
            stats.update(raw=record["raw"], size=entry["size"], kept=kept, padded=padded)
            total = record["prefill"] + codec_seconds + io_seconds + generate
            if index or len(records) == 1:
                stats.update(warm=1, warm_codec=codec_seconds, warm_io=io_seconds, warm_total=total)
            rendered = ", ".join(f"{key}={value:.4f}" for key, value in metrics.items())
            print(f"{record['name']}, {record['length']} tokens, {name}: "
                  f"{record['raw'] / entry['size']:.3f}x, {rendered}, codec={codec_seconds:.3f}s, "
                  f"save+load={io_seconds:.3f}s, generate={generate:.3f}s, total={total:.2f}s, "
                  f"visible={kept:.2%}, slots={padded:.2%}{detail}", flush=True)

    def full_credit(stats):
        return ", ".join(f"{kind} full={stats[f'{kind}_full']}/{baseline[kind]}"
                         for kind in ("qa", "ledger", "retrieval") if baseline[kind])

    answer_count = baseline["answers"]
    if answer_count:
        print(f"Uncompressed: {full_credit(baseline)}, score sums exact={baseline['exact']}, "
              f"substring={baseline['match']}, F1={baseline['f1']:.4f}, rubric={baseline['task']:.4f} "
              f"over {answer_count} answers, capped={baseline['capped']}", flush=True)
    if baseline["controls"]:
        print(f"Context control: full={baseline['full_with_tail']:.4f}, tail={baseline['tail']:.4f} "
              f"over {baseline['controls']} cases, full scored higher on {baseline['dependent_cases']}, "
              f"full score on those cases={baseline['dependent']:.4f}", flush=True)
    if baseline["lm"]:
        print(f"Uncompressed: NLL={baseline['nll'] / baseline['lm']:.4f} over {baseline['lm']} continuations", flush=True)

    for name, stats in results.items():
        ratio = stats["raw"] / stats["size"]
        warm = stats["warm"]
        print(f"{name}: {ratio:.3f}x, visible={stats['kept'] / len(records):.2%}, "
              f"slots={stats['padded'] / len(records):.2%}, codec={stats['warm_codec']/warm:.3f}s, "
              f"save+load={stats['warm_io']/warm:.3f}s, total={stats['warm_total']/warm:.3f}s, warm={warm}", flush=True)
        if answer_count:
            relative = {key: f"{100 * stats[key] / baseline[key]:.2f}" if baseline[key] else "n/a"
                        for key in ("exact", "match", "f1", "task", "dependent")}
            print(f"  {full_credit(stats)}, task sum={stats['task']:.4f}, "
                  f"local relative exact={relative['exact']}, substring={relative['match']}, F1={relative['f1']}, "
                  f"rubric={relative['task']}, context-dependent={relative['dependent']}, "
                  f"lost={stats['lost']}, gained={stats['gained']}, capped={stats['capped']}, "
                  f"same tokens={stats['same']}/{answer_count}, same first={stats['same_first']}/{answer_count}", flush=True)
        if stats["lm"]:
            print(f"  NLL={stats['nll']/stats['lm']:.4f}, KL={stats['kl']/stats['lm']:.4f}, "
                  f"top1={stats['top1']/stats['lm']:.4f}", flush=True)
    report_cuda_peaks(devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--data", type=Path, default=Path(".cache/transform-data"))
    parser.add_argument("--gpu-memory", default="10GiB")
    parser.add_argument("--first-gpu-layers", type=int, help="Place this many decoder layers on the first of two GPUs")
    parser.add_argument("--last-gpu-logits", action="store_true", help="Place final norm and LM head on the second GPU")
    parser.add_argument("--stage-io-weights", action="store_true",
                        help="Park embedding and LM weights on CPU during restore")
    parser.add_argument("--grouped-decode", action="store_true", help="Share K/V across query groups in single-token SDPA")
    parser.add_argument("--cpu-memory", default="12GiB")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-dtype", default="auto")
    parser.add_argument("--prefill-chunk-size", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, help="Override the local per-case greedy generation limits")
    parser.add_argument("--quick", action="store_true", help="Three QA cases and one continuation")
    parser.add_argument("--holdout", action="store_true", help="Use the six LongBench cases from the Ada-CAKE comparison")
    parser.add_argument("--qa-samples", type=int, default=1, help="LongBench cases per dataset and length range")
    parser.add_argument("--qa-seed", type=int, help="Sample LongBench rows outside the two historical selections")
    parser.add_argument("--no-continuation", action="store_true")
    parser.add_argument("--retrieval", type=int, default=0, help="Catalogue questions per context length")
    parser.add_argument("--ledger", type=int, default=0, help="Interleaved ledger questions per context length")
    parser.add_argument("--seed", type=int, default=20261212, help="Seed for ledger cases")
    parser.add_argument("--tail-tokens", type=int, default=0,
                        help="Tokens of document or ledger body to retain for the short-context control")
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096, 8193, 16384])
    parser.add_argument("--case-start", type=int, default=0)
    parser.add_argument("--payload-directory", type=Path, help="Keep serialized cases in this directory for separate decoding")
    parser.add_argument("--reference-manifest", type=Path, help="Reuse uncompressed QA answers with identical prompts and caps")
    parser.add_argument("--decode-only", action="store_true", help="Decode the cases saved by a previous run")
    parser.add_argument("--resume-encode", action="store_true", help="Continue encoding after the cases in the saved manifest")
    parser.add_argument("--pca-assets", type=Path, help="Original #247 PCA asset")
    parser.add_argument("--svd-assets", type=Path, help="Joint PCA projection asset for the #503 codec")
    parser.add_argument("--kvtc-assets", type=Path, action="append", help="KVTC projection and learned bit plan")
    parser.add_argument("--codec-package", type=Path, action="append", help="Trusted local submission directory")
    parser.add_argument("--no-scalar", action="store_true", help="Skip the scalar K3V2 comparison")
    parser.add_argument("--kvtc-ablation", nargs=2, action="append", metavar=("MODE", "ASSETS"),
                        help="Test a KVTC asset in global or deflate mode")
    parser.add_argument("--profile", nargs=4, type=int, action="append",
                        metavar=("KEY_RANK", "VALUE_RANK", "KEY_BITS", "VALUE_BITS"))
    parser.add_argument("--svd-profile", nargs=7, type=int, action="append",
                        metavar=("KEY_RANK", "VALUE_RANK", "KEY_BITS", "VALUE_BITS", "MIXED", "RESIDUAL", "ANCHORS"))
    args = parser.parse_args()
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("Require a positive generation limit")
    if args.last_gpu_logits and args.first_gpu_layers is None:
        parser.error("Use --first-gpu-layers with --last-gpu-logits")
    if args.stage_io_weights and not args.last_gpu_logits:
        parser.error("Use --last-gpu-logits when staging embedding and LM weights")
    if min(args.lengths) < 1 or min(args.retrieval, args.ledger, args.case_start, args.qa_samples,
                                    args.tail_tokens, args.prefill_chunk_size) < 0:
        parser.error("Require positive context lengths and non-negative counts and prefill chunk size")
    if not args.decode_only and not (args.retrieval or args.ledger or args.qa_samples or not args.no_continuation):
        parser.error("Select at least one benchmark case")
    if args.reference_manifest is not None and (not args.no_continuation or not args.reference_manifest.is_file()):
        parser.error("Provide an existing reference manifest and use --no-continuation to reuse answers")
    packages = list(dict.fromkeys(package.resolve() for package in (args.codec_package or [])))
    if any(not (package / "compress.py").is_file() for package in packages):
        parser.error("Each --codec-package directory must contain compress.py")
    if args.resume_encode and (args.payload_directory is None or args.decode_only):
        parser.error("Resuming encoding requires --payload-directory and an encoding run")
    if args.profile and args.pca_assets is None:
        parser.error("Provide --pca-assets for the original PCA profiles")
    pca = args.profile or ([TransformKVCompressor.profile] if args.pca_assets else [])
    if args.svd_profile and args.svd_assets is None:
        parser.error("Provide --svd-assets for the joint PCA profiles")
    svd = args.svd_profile or ([JointPCAKVCompressor.profile] if args.svd_assets else [])
    kvtc = args.kvtc_assets or ([] if args.svd_assets or packages else [KVCompressor.assets_path])
    for key, value, key_bits, value_bits, mixed, residual, anchors in svd:
        if min(key, value) <= 0 or any(rank % 8 for rank in (key, value, residual)) or min(residual, anchors) < 0:
            parser.error("Ranks must be multiples of eight and anchor counts non-negative")
        if key_bits not in (2, 3, 4) or value_bits not in (2, 3, 4) or mixed not in (0, 1):
            parser.error("Use two to four bits and a mixed precision flag of zero or one")
    ablations = args.kvtc_ablation or []
    if any(mode not in ("global", "deflate") for mode, _ in ablations):
        parser.error("Use global or deflate for the KVTC ablation mode")
    profiles = [*(() if args.no_scalar else (None,)), *(("PCA", *p) for p in pca), *(("SVD", *p) for p in svd),
                *(("KVTC", str(path), "gqa") for path in kvtc), *(("KVTC", path, mode) for mode, path in ablations),
                *(("package", str(path)) for path in packages)]
    context = multiprocessing.get_context("spawn")
    if args.decode_only:
        if args.payload_directory is None:
            parser.error("--decode-only requires --payload-directory")
        records = json.loads((args.payload_directory / "records.json").read_text(encoding="utf-8"))
        if not records:
            parser.error("No encoded benchmark cases")
        profiles = [entry["profile"] for entry in records[0]["files"]]
        run_worker(context, decode_cases, args, profiles, args.payload_directory)
        raise SystemExit
    if not profiles:
        parser.error("Select at least one codec")
    if args.qa_samples:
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
