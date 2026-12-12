"""Compare serialized document-only caches on the paired RULER and LongBench samples."""

import argparse
from collections import defaultdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
from statistics import mean
import time

import torch

from benchmark import (cast_cache, decoder_devices, greedy_after_question, load_model, measure_cache, prefill,
                       report_cuda_peaks, run_worker, synchronize)
from evaluate_transform import ARCHIVE_URL, HOLDOUT_QA_RANGES, codec_for, download, qa_cases, qa_score


PROTOCOL = "document-cache-then-question"


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def scores(suite, task, text, targets):
    folded = re.sub(r"[\x00-\x1f]", "\n", text).strip().lower()
    matches = [answer.lower() in folded for answer in targets]
    if suite == "RULER":
        score = float(any(matches)) if task.startswith("qa_") else mean(matches)
        return dict(score=score, match=float(any(matches)))
    return dict(score=qa_score(text, targets), match=float(any(matches)))


def cases_for(args, tokenizer):
    ruler = json.loads(args.ruler_data.read_text(encoding="utf-8"))
    if any(not 0 < row.get("context_length", 0) < row["length"] for row in ruler):
        raise ValueError("Rebuild the RULER manifest with document boundaries using ruler_cases.py")
    cases = [dict(row, suite="RULER") for row in ruler]
    if args.longbench is not None:
        ranges = (HOLDOUT_QA_RANGES[0], *HOLDOUT_QA_RANGES[2:], ("qasper", 4096, 6144))
        archive = download(args.longbench, ARCHIVE_URL)
        for row in qa_cases(tokenizer, archive, False, ranges, samples=1, seed=args.seed, split_context=True):
            digest = hashlib.sha256(json.dumps([row.ids, row.targets, row.limit], ensure_ascii=False).encode()).hexdigest()
            cases.append(dict(name=row.name, task=row.name.split("/")[0], ids=row.ids, targets=row.targets,
                              limit=row.limit, length=len(row.ids), context_length=row.context_length,
                              sha256=digest, suite="LongBench"))
    return cases


def generate(model, tokenizer, kv, row):
    device = model.get_input_embeddings().weight.device
    question = torch.tensor([row["question_ids"]], device=device)
    output = greedy_after_question(model, question, kv, row["limit"], context_length=row["context_length"])
    text = tokenizer.decode(output, skip_special_tokens=True).strip()
    return dict(text=text, first_token=output[0] if output else None, tokens=len(output),
                **scores(row["suite"], row["task"], text, row["targets"]))


def gpu_model(args):
    model, tokenizer, devices = load_model(args)
    if any(not parameter.is_cuda for parameter in model.parameters()):
        raise ValueError("Choose a GPU split that keeps model parameters on both GPUs")
    return model, tokenizer, devices


@torch.inference_mode()
def encode(args):
    model, tokenizer, devices = gpu_model(args)
    placements = decoder_devices(model)
    input_device = model.get_input_embeddings().weight.device
    codecs = [codec_for(("package", str(path)), model, tokenizer, args) for path in args.package]
    names = [path.name for path in args.package]
    window = max(1, *(getattr(codec, "query_window", 0) for codec in codecs))
    observers = tuple(codec.observe_prefill for codec in codecs if hasattr(codec, "observe_prefill"))
    manifest = args.output / "records.json"
    records = json.loads(manifest.read_text(encoding="utf-8")) if args.resume_encode else []
    cases = cases_for(args, tokenizer)
    if len(records) > len(cases):
        raise ValueError("The saved benchmark has more cases than the requested suites")
    for index, case in enumerate(cases):
        if index < len(records):
            saved = records[index]
            if (saved["sha256"] != case["sha256"] or list(saved["files"]) != names
                    or saved.get("protocol") != PROTOCOL or saved.get("context_length") != case["context_length"]):
                raise ValueError("Resume with the same ordered cases, document boundaries and packages")
            continue
        ids = case["ids"]
        length = case["context_length"]
        prompt = torch.tensor([ids[:length]], device=input_device)
        row = dict({key: value for key, value in case.items() if key != "ids"},
                   question_ids=ids[length:], protocol=PROTOCOL)
        start = time.perf_counter()
        kv, queries = prefill(model, prompt, window, args.prefill_chunk_size, observers=observers, preallocate=True)
        cast_cache(kv, torch.bfloat16)
        queries = [query.bfloat16() for query in queries]
        synchronize(*devices)
        elapsed = time.perf_counter() - start
        size = sum(tensor.nbytes for layer in kv for tensor in layer)
        row.update(raw=size, prefill=elapsed, files={})
        for name, codec in zip(names, codecs, strict=True):
            query_window = getattr(codec, "query_window", 0)
            recent = [query[..., -query_window:, :] for query in queries] if query_window else []
            start = time.perf_counter()
            payload = codec.compress(kv, recent, {"input_ids": prompt, "context_length": length,
                                                  "query_window": query_window})
            synchronize(*devices)
            elapsed = time.perf_counter() - start
            path = args.output / f"{index}-{name}.pt"
            start = time.perf_counter()
            torch.save(payload, path)
            save = time.perf_counter() - start
            del payload
            row["files"][name] = dict(path=path.name, size=path.stat().st_size, encode=elapsed, save=save)
        del recent, queries
        start = time.perf_counter()
        cast_cache(kv, model.dtype, placements)
        row["BF16"] = generate(model, tokenizer, kv, row)
        synchronize(*devices)
        row["BF16"]["generate"] = time.perf_counter() - start
        records.append(row)
        write_json(manifest, records)
        rendered = ", ".join(f"{name}={size / entry['size']:.3f}x" for name, entry in row["files"].items())
        print(f"{row['suite']} {row['name']} ({length}+{len(row['question_ids'])} tokens): {rendered}, "
              f"BF16={row['BF16']['score']:.4f}, prefill={row['prefill']:.3f}s", flush=True)
    report_cuda_peaks(devices)


@torch.inference_mode()
def decode(args):
    records = json.loads((args.output / "records.json").read_text(encoding="utf-8"))
    if any(row.get("protocol") != PROTOCOL for row in records):
        raise ValueError("Decode requires a document-only cache manifest")
    model, tokenizer, devices = gpu_model(args)
    placements = decoder_devices(model)
    names = [path.name for path in args.package]
    codecs = [codec_for(("package", str(path)), model, tokenizer, args) for path in args.package]
    destination = args.output / "results.json"
    results = json.loads(destination.read_text(encoding="utf-8")) if destination.exists() else []
    if len(results) > len(records):
        raise ValueError("The saved replay contains more cases than the payload manifest")
    for index, row in enumerate(records):
        if list(row["files"]) != names:
            raise ValueError("Decode with the same ordered packages")
        if index < len(results):
            if (results[index]["sha256"] != row["sha256"] or list(results[index]["candidates"]) != names
                    or results[index].get("protocol") != PROTOCOL
                    or results[index].get("context_length") != row["context_length"]):
                raise ValueError("Resume with the same case order and packages")
            continue
        outputs = {}
        for name, codec in zip(names, codecs, strict=True):
            entry = row["files"][name]
            start = time.perf_counter()
            payload = torch.load(args.output / entry["path"], weights_only=True)
            synchronize(*devices)
            load = time.perf_counter() - start
            start = time.perf_counter()
            restored = list(codec.decompress(payload))
            synchronize(*devices)
            restore = time.perf_counter() - start
            kept, physical = measure_cache(restored, model.config, row["context_length"])
            if kept != 1 or physical != 1:
                raise ValueError(f"{name} did not restore all {row['context_length']} visible positions")
            del payload
            start = time.perf_counter()
            cast_cache(restored, model.dtype, placements)
            output = generate(model, tokenizer, restored, row)
            synchronize(*devices)
            output.update(generate=time.perf_counter() - start, retained=kept, slots=physical,
                          load=load, restore=restore, first_equal=output["first_token"] == row["BF16"]["first_token"])
            outputs[name] = output
            print(f"{row['suite']} {row['name']} {name}: score={output['score']:.4f}, "
                  f"ratio={row['raw'] / entry['size']:.3f}x, retained={kept:.2%}, answer={output['text']!r}", flush=True)
        results.append(dict(row, candidates=outputs))
        write_json(destination, results)
    report_cuda_peaks(devices)
    summarize(results)


def summarize(rows):
    suites = defaultdict(list)
    for row in rows:
        suites[row["suite"]].append(row)
        if row["suite"] == "RULER":
            suites[f"RULER requested {row['nominal']}"].append(row)
    for suite, subset in suites.items():
        raw = mean(row["BF16"]["score"] for row in subset)
        print(f"{suite} ({len(subset)} cases): BF16={100 * raw:.2f}", flush=True)
        for name in subset[0]["candidates"]:
            score = mean(row["candidates"][name]["score"] for row in subset)
            matches = mean(row["candidates"][name]["match"] for row in subset)
            ratio = sum(row["raw"] for row in subset) / sum(row["files"][name]["size"] for row in subset)
            kept = mean(row["candidates"][name]["retained"] for row in subset)
            timings = subset[1:] or subset
            codec_time = mean(row["files"][name]["encode"] + row["candidates"][name]["restore"] for row in timings)
            relative = f"{100 * score / raw:.2f}" if raw else "n/a"
            print(f"  {name}: score={100 * score:.2f}, relative={relative}, substring={100 * matches:.2f}, "
                  f"ratio={ratio:.3f}x, retained={kept:.2%}, mean codec={codec_time:.3f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ruler-data", type=Path)
    parser.add_argument("--longbench", type=Path, help="LongBench archive for the separate QA probe")
    parser.add_argument("--package", type=Path, action="append", required=True)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--first-gpu-layers", type=int, help="Qwen layers on the first GPU (default 20 on two GPUs)")
    parser.add_argument("--prefill-chunk-size", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--resume-encode", action="store_true")
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--encode-only", action="store_true")
    phases.add_argument("--decode-only", action="store_true")
    parser.set_defaults(device="cuda", model_dtype="auto", gpu_memory=None, last_gpu_logits=True, grouped_attention=True)
    args = parser.parse_args()
    if args.first_gpu_layers is None and torch.cuda.device_count() == 2:
        args.first_gpu_layers = 20
    args.package = [path.resolve() for path in args.package]
    if len({path.name for path in args.package}) != len(args.package):
        parser.error("Use unique names for codec package directories")
    if not args.decode_only and (args.ruler_data is None or not args.ruler_data.is_file()):
        parser.error("Pass a RULER case manifest when encoding")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.decode_only and not args.resume_encode and (args.output / "records.json").exists():
        parser.error("Select a fresh output directory or explicitly resume encoding")
    context = multiprocessing.get_context("spawn")
    if not args.decode_only:
        run_worker(context, encode, args)
    if not args.encode_only:
        run_worker(context, decode, args)


if __name__ == "__main__":
    main()
