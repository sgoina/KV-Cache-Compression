# AC Series · AutoCache KV compression

This research snapshot packages byte-identical Qwen3-8B KV codecs derived from the team's full-length AutoCache baseline. It retains every token position, including in the experimental settings. **AC100Z is the leading candidate among the higher-ratio variants on the reported local QA set.**

## Original baseline and architecture

AC70 preserves the team's AutoCache 70× implementation and fixed calibration assets. This is the codec associated with official submission **#1328, 71.50× / Performance 97.11**. The official report records a mean of **7.854 s for compression plus decompression**. [Team baseline and artifact provenance](https://github.com/sgoina/KV-Cache-Compression/blob/80e4c89aa948b9e53c0f39c853f6b4d67a543a04/reports/autocache-50-70x.md)

The codec groups K/V across layers, undoes RoPE on keys, and projects into a fixed joint K/V dictionary. The encoder quantizes latent coefficients within the target byte budget and stores the coded coefficients, scales and the prefix sink values. The decoder reconstructs all positions and reapplies RoPE. Each candidate exports as an independent `compress.py` plus `assets.pt`.

| Candidate | Change visible in source | Research status |
|---|---|---|
| **AC70 · Original AutoCache** | Target 70, DEFLATE coefficients, original BF16 sinks, patch allocation 0.22 and key norm power 0.8 | Official baseline |
| **AC100Z** | Target 100, uses the existing rANS coefficient path, zero patch allocation and key norm power 1.0 | Best local quality evidence among the higher-ratio variants |
| **AC125H** | H-family target 125, quantized int8 sinks and log key norms, dead-zone coefficient path, rANS with 8,192-symbol chunks | More local quality and generalization evidence needed |
| **AC150H** | Same H path and 1/32 norm step, with target 150 | More local quality and generalization evidence needed |
| **AC200H** | H path at target 200 with coarser 1/16 norm step | Experimental, substantial local QA degradation |

## Colab L4 QA

The team supplied the 22-case query-agnostic H-family summary, covering six arms and 132 evaluations with zero errors. Relative scores use the BF16 arm. Aggregate ratio is total raw BF16 KV bytes divided by total actual serialized bytes. **Local QA ≠ Official Performance.** AC70 is the only candidate in this snapshot with an official result.

| Candidate | Aggregate ratio | Relative Task | Relative F1 |
|---|---:|---:|---:|
| BF16 | 1.000× | 100.00% | 100.00% |
| AC70 | 71.505× | 99.70% | 91.73% |
| AC100Z | 100.147× | 103.28% | 93.58% |
| AC125H | 125.375× | 84.48% | 75.12% |
| AC150H | 150.563× | 82.24% | 76.79% |
| AC200H | 200.938× | 35.07% | 45.09% |

![Relative task, BF16 as reference](results/relative_task.svg)

![Relative F1, BF16 as reference](results/relative_f1.svg)

![Compression ratio, AC70 as reference](results/compression_ratio.svg)

[Runner summary](results/runner_summary.csv) and [console Exact, Substring, F1 and QAProxy](results/console_summary.csv) preserve their separate scoring conventions. [Evidence and reproduction](docs/reproduction.md) explains which rows can be cross-checked against the available per-case artifacts.

## Runtime

The related downloaded L4 run captured **4.885 / 0.481 s** mean encode/decode at AC70 and **5.436 / 1.774 s** at AC100Z, with peak GPU allocation about **18,179 MiB** for each. Aggregate bytes and both candidate hashes match the requested snapshot for those two arms. That downloaded run contains T variants for its higher-ratio arms. H-family runtime from the 22-case comparison is unavailable. [Related L4 runtime](results/related_l4_runtime.csv) · [Historical CPU validator timings](results/historical_cpu_validator.csv)

## Standalone packaging

Run with Python 3.11+ from this worktree. The packaging tool checks exact SHA-256 and the 1 MiB source / 100 MiB assets limits before export.

```bash
python scripts/package.py AC100Z --verify-only
python scripts/package.py AC100Z dist/AC100Z
```

`dist/AC100Z` contains exactly `compress.py` and `assets.pt`. The codec uses Torch, NumPy and the standard library. The checked-in asset is shared by all five candidates and sits alongside the source in exported packages. [Candidate paths and exact digests](MANIFEST.json)

## Limitations and next research

The local set uses one GPU class and one question timing. Higher L4 ratios do not establish official quality or latency. Compare AC125H and AC150H on more diverse held-out tasks before spending submission slots. AC200H remains experimental. Research at 300–400× is ongoing. AC300H is outside this snapshot pending reconciliation of its recorded digest.

## Contributions and access

Credit the original AutoCache implementation, calibration assets and official baseline to the **KV-Cache-Compression team**, including the upstream authors and maintainers. The AC variants and historical validation were developed during the Claude-assisted follow-up. This snapshot's packaging, evidence audit and documentation are release engineering work. See the [upstream baseline source](https://github.com/sgoina/KV-Cache-Compression/tree/80e4c89aa948b9e53c0f39c853f6b4d67a543a04/submissions/autocache-70x) for project context. Confirm team authorization and asset redistribution rights before sharing outside the approved audience.
