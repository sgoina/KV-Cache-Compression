"""Verify the saved document-cache replay and summarize paired scores and timings."""

import argparse
import json
from pathlib import Path
from statistics import mean


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(directory):
    records = read_json(directory / "records.json")
    rows = read_json(directory / "results.json")
    if not rows or len(rows) != len(records):
        raise ValueError(f"Expected {len(records)} completed replays, found {len(rows)}")
    names = list(records[0]["files"])
    for saved, row in zip(records, rows, strict=True):
        name = row["name"]
        outcomes = row["candidates"]
        if {key: value for key, value in row.items() if key != "candidates"} != saved or list(outcomes) != names:
            raise ValueError(f"Replay and encode records disagree for {name}")
        length = row["context_length"]
        if (row["protocol"] != "document-cache-then-question"
                or not 0 < length < row["length"]
                or length + len(row["question_ids"]) != row["length"]
                or row["raw"] != length * 36 * 8 * 128 * 4):
            raise ValueError(f"Invalid document cache boundary or raw size for {name}")
        for package, outcome in outcomes.items():
            if (outcome["slots"] != 1 or outcome["retained"] != 1
                    or not 0 <= outcome["tokens"] <= row["limit"]
                    or not 0 <= outcome["score"] <= 1):
                raise ValueError(f"Invalid restored length or score for {name} ({package})")
            payload = row["files"][package]
            if (directory / payload["path"]).stat().st_size != payload["size"]:
                raise ValueError(f"Payload size changed for {name} ({package})")
    return rows, names


def compare_reference(rows, path):
    if path.suffix == ".jsonl":
        reference = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        reference = read_json(path)
    for current, previous in zip(rows, reference, strict=True):
        if (current["name"], current["sha256"]) != (previous["name"], previous["sha256"]):
            raise ValueError(f"Reference prompt, answer, or cap changed for {current['name']}")
    print(f"Matched {len(rows)} prompt, answer, and cap hashes against the reference manifest.")
    for field in ("score", "first_token", "text"):
        matches = sum(row["BF16"][field] == old["BF16"][field] for row, old in zip(rows, reference, strict=True))
        print(f"BF16 {field} agrees on {matches}/{len(rows)} cases")


def summarize_scores(rows, names):
    ruler = [row for row in rows if row["suite"] == "RULER"]
    subsets = {
        "RULER": ruler,
        "LongBench": [row for row in rows if row["suite"] == "LongBench"],
        "RULER retrieval": [row for row in ruler if row["task"].startswith("niah_")],
        "RULER with at least 12,000 document tokens": [row for row in ruler if row["context_length"] >= 12000],
    }
    for title, cases in subsets.items():
        if not cases:
            continue
        reference = mean(row["BF16"]["score"] for row in cases)
        print(f"{title} ({len(cases)} cases), BF16={100 * reference:.4f}")
        for name in names:
            outcomes = [row["candidates"][name] for row in cases]
            score = mean(outcome["score"] for outcome in outcomes)
            factor = sum(row["raw"] for row in cases) / sum(row["files"][name]["size"] for row in cases)
            relative = f"{100 * score / reference:.4f}" if reference else "n/a"
            match = mean(outcome["match"] for outcome in outcomes)
            first = sum(outcome["first_equal"] for outcome in outcomes)
            print(f"  {name}: score={100 * score:.4f}, relative={relative}, ratio={factor:.4f}x, "
                  f"substring={100 * match:.2f}%, first_token={first}/{len(cases)}")


def summarize_timings(rows, names):
    print("Mean seconds excluding the first case. Maximum and timeout count use every case.")
    for name in names:
        encode, restore, io, total = [], [], [], []
        for row in rows:
            outcome, payload = row["candidates"][name], row["files"][name]
            encode.append(payload["encode"])
            restore.append(outcome["restore"])
            io.append(payload["save"] + outcome["load"])
            total.append(row["prefill"] + encode[-1] + restore[-1] + io[-1] + outcome["generate"])
        averages = [mean(values[1:] or values) for values in (encode, restore, io, total)]
        print(f"  {name}: encode={averages[0]:.3f}, restore={averages[1]:.3f}, "
              f"codec={sum(averages[:2]):.3f}, save+load={averages[2]:.3f}, total={averages[3]:.3f}, "
              f"max={max(total):.3f}, over_60={sum(seconds > 60 for seconds in total)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--export", type=Path, help="write per-case JSONL without the question token IDs")
    args = parser.parse_args()
    rows, names = verify(args.run_directory)
    print(f"Verified {len(rows)} replays with all document positions present for {', '.join(names)}.")
    if args.reference is not None:
        compare_reference(rows, args.reference)
    summarize_scores(rows, names)
    summarize_timings(rows, names)
    if args.export is not None:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        with args.export.open("w", encoding="utf-8") as handle:
            for row in rows:
                record = dict(row)
                record["question_length"] = len(record.pop("question_ids"))
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
