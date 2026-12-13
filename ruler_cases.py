"""Select a length-matched Qwen3 sample from NVIDIA KVPress's RULER dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from benchmark import tokenize_with_context_boundary


DATASET = "simonjegou/ruler"
REVISION = "24adceac8a0e6532936e8d721cd9e9084d2e4686"
TASKS = frozenset(("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
                   "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2"))


def read_json(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                return json.load(response)
        except (HTTPError, URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def fetch_case(tokenizer, nominal, source, index):
    query = urlencode(dict(dataset=DATASET, config=source, split="test", offset=index, length=1))
    row, = read_json(f"https://datasets-server.huggingface.co/rows?{query}")["rows"]
    if row["row_idx"] != index or row["truncated_cells"]:
        raise ValueError(f"The RULER viewer returned a different or truncated row at {source}/{index}")
    entry = row["row"]
    content = entry["context"] + entry["question"]
    text = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    context_end = text.index(content) + len(entry["context"])
    ids, context_length = tokenize_with_context_boundary(tokenizer, text + entry["answer_prefix"], context_end)
    answers = entry["answer"]
    limit = entry["max_new_tokens"]
    digest = hashlib.sha256(json.dumps([ids, answers, limit], ensure_ascii=False).encode()).hexdigest()
    return dict(name=f"{entry['task']}/{source}/{index}", task=entry["task"], nominal=nominal, source=source,
                row=index, ids=ids, length=len(ids), context_length=context_length, targets=answers, limit=limit,
                sha256=digest)


def make_case(tokenizer, nominal, group, seed):
    offsets = random.Random(f"{seed}/{nominal}/{group}").sample(range(500), 6)
    short_offsets = random.Random(f"{seed}/8192/{group}").sample(range(500), 6)
    sources = [(nominal, offsets)]
    if nominal == 16384:
        fallback = random.Random(f"{seed}/fallback/{group}").sample([i for i in range(500) if i not in short_offsets], 6)
        sources.append((8192, fallback))
    for source, positions in sources:
        for offset in positions:
            index = group * 500 + offset
            case = fetch_case(tokenizer, nominal, source, index)
            if 4096 <= case["length"] <= 16384:
                return case
    raise ValueError(f"No intact RULER prompt in 4096–16384 tokens for nominal {nominal}, block {group}")


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path("Qwen3-8B"))
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--source-manifest", type=Path, help="reuse earlier RULER rows from a JSON or JSONL manifest")
    args = parser.parse_args()
    if read_json(f"https://huggingface.co/api/datasets/{DATASET}")["sha"] != REVISION:
        raise ValueError("The RULER viewer dataset changed. Verify its source revision before sampling.")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        if args.source_manifest is None:
            pending = [pool.submit(make_case, tokenizer, nominal, block, args.seed)
                       for nominal in (8192, 16384) for block in range(13)]
        else:
            manifest = args.source_manifest.read_text(encoding="utf-8")
            if args.source_manifest.suffix == ".jsonl":
                previous = [json.loads(line) for line in manifest.splitlines() if line.strip()]
            else:
                previous = json.loads(manifest)
            previous = [row for row in previous if row.get("suite", "RULER") == "RULER"]
            if not previous:
                raise ValueError("The source manifest contains no RULER rows")
            pending = [pool.submit(fetch_case, tokenizer, case["nominal"], case["source"], case["row"])
                       for case in previous]
        cases = [sample.result() for sample in pending]
    if args.source_manifest is not None:
        for old, new in zip(previous, cases, strict=True):
            if (old["name"], old["sha256"]) != (new["name"], new["sha256"]):
                raise ValueError(f"Rebuilding the boundary changed the full prompt for {old['name']}")
    else:
        for nominal in (8192, 16384):
            if {case["task"] for case in cases if case["nominal"] == nominal} != TASKS:
                raise ValueError(f"Unexpected task coverage at {nominal}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    for case in cases:
        print(f"{case['name']} context={case['context_length']} full={case['length']} "
              f"cap={case['limit']} sha256={case['sha256']}")


if __name__ == "__main__":
    main()
