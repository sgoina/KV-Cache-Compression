# Evidence and reproduction

## Source and scoring

- **Reported H-family L4 comparison** includes BF16 plus AC70, AC100Z, AC125H, AC150H and AC200H. The two summary CSVs transcribe the team-provided runner and console values. The original H-family CSV, JSONL, manifest and log were unavailable when this snapshot was built.
- **Related L4 checkpoint** matched its raw CSV to its JSONL and confirmed 22 unique cases, BF16, query-agnostic mode, and no errors for the three exported timing arms. It verified AC70 and AC100Z against both candidate/asset hashes in the manifest and recomputed total-byte ratios from per-case bytes. Its other two arms were AC150T and AC200T. It offers supporting AC70/AC100Z runtime and ratio measurements. Original QA records, prompt contents and logs are excluded from the release.
- **Historical CPU validator** records completed two-process synthetic tests at 4,100, 8,192 and 16,384 tokens, as recorded in the original candidate validator logs. The copied timing CSV preserves measurements. CPU timings and quality are separate from official evaluation.

## Rerun

1. Start from the team's existing benchmark worktree and Qwen3-8B BF16 environment. Use the team's vetted Suite v2 inputs for its 22-case query-agnostic comparison. For an exact reproduction obtain the original H-family manifest and dataset, including case ordering and runner revision.
2. Export each candidate with `scripts/package.py`. In your evaluation worktree place each standalone export under the `source` folder from `MANIFEST.json` and use the corresponding alias in your benchmark registry.
3. Use the existing `research_claude/colab/colab_qa_v2.py` runner with BF16, query-agnostic timing and the matching dataset. Check its help in the benchmark worktree before running. Preserve the output CSV, JSONL, manifest, summary and log. This release contains the candidate artifacts and reproducibility metadata. The team's benchmarking environment remains in its own worktree.

To add a candidate, allocate a new directory, copy its frozen source, reuse the asset by SHA only if it is byte-identical, and extend `MANIFEST.json` with source, asset digest and byte counts. Run the verify-only and standalone export checks. If adding measurements, update the summary tables and chart sources from the matched run.
