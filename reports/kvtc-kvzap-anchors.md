# KVTC × TurboQuant+ × KVzap 全長快取

候選從 `3e0ed4d` 開出 `feature/kvtc-kvzap-anchors`，沿用 `364a5f7` 的每組每 token 232／248 bytes、128 維區塊的 KVTC 投影與 TurboQuant+ 碼表。每層仍還原完整 BF16 K/V，前 4、末 32 位置和既有 8 個 GQA 錨點逐元素保存。

KVzap 的 Qwen3-8B 線性評分器從每層 attention 輸入為各 KV head 的 token 打分。候選將中段分成 8-token 區段，以區段最高分加 0.25 倍平均分排序，跳過已有 GQA 錨點的區段。每約 2,048 個 prompt tokens 額外選一個區段，以 BF16 存下整段 K/V。所選區段與原有錨點使用同一種序列化格式。解壓依 payload 與固定投影完成。PCA 來自公開文本，線性權重固定為 `bfb0a91`，30 道新題用於驗證。 [KVzap 論文](https://arxiv.org/abs/2601.07891) · [固定權重](https://huggingface.co/nvidia/KVzap-linear-Qwen3-8B/tree/bfb0a91)

## 歷史 40× KVzap 與官方比較

使用者回報 `45eb18a` 的官方 Performance 為 **59.13**。其在新版 30 題的本機相對分數為 **70.10**，高出 10.97 分。在依賴全文的 16 題得 **53.83**，低 5.30 分。同一包的子字串相對分數為 **57.14**，接近這份官方結果。#430 的子字串相對分數為 100.00，官方為 14.36。 [同批歷史版本紀錄](2026-12-12.md#30-題同批結果)

## 實測方式

沿用 18 道台帳與 12 道 LongBench 題、逐題 greedy 上限和唯讀首 token 重算。兩張 T4 放置 16／20 層的 FP16 Qwen3-8B，以 1,536-token 分塊 prefill，向 codec 提供 BF16 K/V。30 題逐題比對先前 manifest 的 prompt 雜湊、快取大小和生成上限後，重用其未壓縮與短版答案。每題重新 prefill 一次，候選與官方通過的 #503 共用該次快取並各自壓縮與解壓。`observe_prefill` 只需要 hidden states，本機逐塊計算 KVzap 分數並按層串接。官方可同樣用一次整層回呼。暖機計時排除第一題，兩個版本共用的 prefill 含本機觀察開銷。

## 30 題結果

| 版本 | 壓縮率 | 本機相對分數 | 依賴全文的 16 題 | 官方 Performance |
| --- | ---: | ---: | ---: | ---: |
| 歷史 KVzap `45eb18a` | 40.081× | 70.10 | 53.83 | 59.13 |
| 純 KVTC × TurboQuant+ `364a5f7` | 15.941× | 105.33 | 99.51 | 待回報 |
| #503 同批重跑 | 11.872× | 104.38 | 98.27 | 96.81 |
| **#783 全長 KVzap 錨點版** | **15.039×** | **98.67** | **98.27** | **99.87** |

本機分數依未壓縮版正規化。全長 KVzap 錨點版在台帳得 10.27/18、LongBench 命中 7/12。#503 的台帳同為 10.27/18，LongBench 命中 8/12。兩版在依賴全文的題目同為 13.27/13.50。候選漏掉 `ledger/revision/16384/3`，第一個答案 token 也與未壓縮版不同。候選的首 token 與未壓縮版相同的題數為 22/30，歷史 KVzap 為 16/30。候選與 #503 各有 2 題達生成上限。 [本輪逐題結果](logs/kvtc-kvzap-anchors-paired.log)

純 KVTC 先前在同樣的 30 題總分較高。新版用來測試全長還原搭配 KVzap 精確錨點在官方的表現，尤其對照歷史 KVzap 的 59.13。新版跨記錄查找答對 4/6，歷史版本為 1/6。 [前一輪同題比較](2026-12-12.md#30-題同批結果)

| 同批計時 | 平均 codec（秒） | 平均儲存加載入（秒） | 平均端到端（秒） | 最長單題（秒） |
| --- | ---: | ---: | ---: | ---: |
| #503 | 0.358 | 0.440 | 19.752 | 48.81 |
| **全長 KVzap 錨點版** | **0.286** | **0.362** | **18.574** | **48.59** |

相較 #503，同批 codec 時間減少 20.1%，儲存加載入減少 17.7%，端到端減少 6.0%。

## 官方評測與發布

使用者提供的官方畫面顯示 #783 評分完成，該列時間為 `2026/12/12 15:04:21`。提交使用 `c09e839` 的兩個繳交檔。#783 的 KVzap 分數用於選擇 BF16 錨點，每層在解壓後保留所有 token 位置，官方平均保留率為 100.00%。#503 的官方計時取自 `0bbc816` 的評測紀錄。

| 投稿 | 實作 commit | 官方壓縮率 | Performance | 平均保留 token | 平均 codec | 評分總時間 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| #503 全長聯合 PCA | `a8fbbe7` | 11.87× | 96.81 | 100.00% | 0.196 秒 | 142 秒 |
| **#783 全長 KVzap 錨點** | `c09e839` | **15.14×** | **99.87** | **100.00%** | **0.147 秒** | **117.4 秒** |

依兩份官方評分畫面的同一口徑，#783 的平均壓縮加解壓時間縮短 **0.049 秒（25.0%）**，評分總時間縮短 **24.6 秒（17.3%）**。#783 的本機 30 題相對分數為 98.67，較官方低 1.20 分。#783 已達 Performance 95.00 和可比加速的條件，發布分支為 `feature/kvtc-kvzap-anchors`。 [#503 官方紀錄](2026-12-11.md#官方成績) · [發布規則](../AGENTS.md)

## 繳交檔案

上傳同一版的 `compress.py` 與 `assets.pt`。兩個檔案都在專用目錄 `.cache/kvtc-kvzap-anchors-submission/`，也可以從這個分支解出這兩個檔名。

| 檔案 | 大小（bytes） | SHA-256 |
| --- | ---: | --- |
| `compress.py` | 40,393 | `20d65ee5b60430ef8e46b1d56fdc3215b5b17821f6c1dcc17beec3522e51addb` |
| `assets.pt` | 69,723,391 | `401f83366c7a37465dc9232b0551ac28cfb9fd382dc5da82320962e97128dcae` |

19 項 CUDA 環境單元測試通過。用上表的兩個檔案分程序測試 4,096、8,193、16,384 tokens，在只提供模型設定的情況下還原 36 層完整 BF16 K/V。逐層檢查有限值、每個 head 的唯一位置，以及前後綴和中段錨點的逐元素一致性。每個 head 分別精確保存 24、40 和 72 個中段位置。兩檔大小、UTF-8、`KVCompressor` 入口與匯入符合競賽規格。 [單元測試與兩檔封裝驗證](logs/kvtc-kvzap-anchors-checks.log)

## 重現

```sh
git show 364a5f7:assets.pt > .cache/kvtc-full-base.pt
.venv/bin/python prepare_kvzap.py --base .cache/kvtc-full-base.pt --output assets.pt
anchor_package=$(mktemp -d .cache/kvtc-kvzap-package.XXXXXX)
svd_package=$(mktemp -d .cache/svd-503-package.XXXXXX)
anchor_run=$(mktemp -d .cache/kvtc-kvzap-anchors.XXXXXX)
cp compress.py assets.pt "$anchor_package/"
git archive a8fbbe7 compress.py assets.pt | tar -x -C "$svd_package"
CUDA_VISIBLE_DEVICES=1,0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True \
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python evaluate_transform.py --first-gpu-layers 16 --prefill-chunk-size 1536 \
  --ledger 6 --seed 20261212 --holdout --qa-seed 20261212 --qa-samples 2 --tail-tokens 256 --no-continuation \
  --no-scalar --codec-package "$anchor_package" --codec-package "$svd_package" --payload-directory "$anchor_run"
```

如要重用基準，可加 `--reference-manifest` 並傳入前一輪保留的 `records.json`。 [前一輪重現命令](2026-12-12.md#環境與重現)
