# KVzap × KVTC × TurboQuant+ 的 50× 試驗

從 `main` 的 `dc8bcc7` 建立 `feature/kvtc-kvzap-50x`。歷史 40× 裁剪分支已刪除，以本地標籤 `archive/kvzap-40x` 保留 `45eb18a` 和原實驗紀錄。官方通過的 #783 全長錨點版作為配對對照。 [#783 的官方結果](kvtc-kvzap-anchors.md#官方評測與發布)

## 裁剪與位元分配

- Qwen3-8B 的 32 個 query head 共用八個 KV head。每個 query head 選出一個高注意力錨點，按 KV head 合併為四個以 BF16 保存的位置。同時用 KVzap 線性分數和最近 query 的注意力為連續八個 token 的區段評分。每組投影把各層各 head 的重要度按照最高分及平均分混合，保留最近 128 個位置和錨點所在區段。低分區段由回傳的 KV 省略，生成時的位置編號沿用原 `seq_len`。 [KVzap](https://arxiv.org/abs/2601.07891)
- 用公開文本的 Qwen3-8B 前填資料做跨四層的聯合 PCA/SVD，對照四個或八個 KV head 一組。八 head 試驗先把八頭特徵共同投影，還原時再拆回原本的各頭。保留區段依重要度分成兩種精度，共用一套固定的 PCA 字典。用較細的 64 維 Hadamard 區塊，在公開文本上量測 0–4 bits 的失真，以動態規劃分配每個 PCA 區塊的位寬。量化保留每個區塊的 FP16 尺度及 TurboQuant+ 碼表。 [KVTC](https://arxiv.org/abs/2511.01815) · [TurboQuant](https://arxiv.org/abs/2504.19874)
- 每題的位元組預算以原始 BF16 快取除以 50 計算，扣除中心、索引、BF16 錨點、前後綴與序列化開銷後決定保留區段數。保留的位置使用原本 256-token 網格的中心與 RoPE 位置。倍率以 `torch.save` 的實際位元組計算。

| 試驗設定 | 各投影組 KV head 數 | 低精度 K／V bytes 上限 | 高精度 K／V bytes 上限 | 高精度目標比例 |
| --- | ---: | ---: | ---: | ---: |
| 四頭投影 | 4 | 78／96 | 150／172 | 10% |
| 四頭投影，增加高精度區段 | 4 | 72／84 | 168／184 | 14% |
| 八頭共同投影 | 8 | 156／192 | 300／344 | 10% |

三種設定在 4,096、8,193、16,384-token 的實際 Qwen3 KV 上，合計九筆的序列化倍率介於 **50.01×–50.08×**，保留比例介於 **58.59%–75.00%**。檢查還原後每層長度、八個 KV head、BF16 格式與有限值。這批測試使用快取的查找題 K/V、實際 query 和合成觀察 hidden states。真實問答評測使用模型前填的 hidden states。 [校準與尺寸測試](logs/kvtc-kvzap-50x-calibration.log)

## 30 題評測方式

沿用 18 道台帳與 12 道 LongBench。雙 Tesla T4 上以 16／20 層切分 Qwen3-8B FP16，使用 1,536-token 分塊 prefill，向 codec 提供 BF16 快取。四個版本共用每題的前填。先比對各題雜湊、快取大小及逐題 greedy 上限，再重用 #783 評測的未壓縮與短版答案。壓縮與還原使用各自的程序，首 token 由還原後的唯讀 KV 重算。 [30 題壓縮紀錄](logs/kvtc-kvzap-50x-encode.log)

選版先比較下列 12 題，再為選定候選還原並生成完整 30 題。其餘 18 題用於比較選版後的表現。下輪可直接讀取保留在 repo 的 30 題基準。 [題集與計分](2026-12-12.md#題集與計分) · [未壓縮及短版基準](data/qa-reference-2026-12-12.json)

- 4,096-token 台帳題 `revision/0`、`join/1`、`list/2`
- 8,193-token 台帳題 `join/4`、`list/5`
- 16,384-token 台帳題 `revision/3`、`join/1`、`list/2`
- LongBench `2wikimqa/147`、`triviaqa/84`、`multifieldqa_en/118`、`musique/33`

| 12 題選版 | 實際壓縮率 | 平均保留位置 | 本機相對分數 | 依賴全文的 10 題 |
| --- | ---: | ---: | ---: | ---: |
| **四頭投影** | **50.077×** | **67.94%** | **88.32** | **85.77** |
| 四頭投影，增加高精度區段 | 50.077× | 65.20% | 79.34 | 74.82 |
| 八頭共同投影 | 50.073× | 65.44% | 82.04 | 78.10 |

以本機相對分數選出四頭投影。八頭版在 `ledger/revision/4096/0` 取回正確版本，兩組四頭版在同題選到已過期的代碼。四頭版在 16,384-token `revision/3` 答對，另兩組漏答。 [12 題逐題結果](logs/kvtc-kvzap-50x-screen.log)

## 30 題完整結果

四頭候選將 43,118,051,328 bytes 的原始 BF16 K/V 壓至 861,044,618 bytes，合計 **50.076×**。逐題平均保留 **68.64%**，按原始長度加權平均保留 **71.17%**。每一層的每個 KV head 在 30 題合計有 292,413 個原始槽位，還原後剩 208,109 個。依這個口徑，裁剪貢獻 **1.405×**，其餘 BF16 槽位的大小除以實際序列化大小為 **35.639×**。

| 版本 | 本機壓縮率 | 本機相對分數 | 依賴全文的 16 題 | 官方 Performance |
| --- | ---: | ---: | ---: | ---: |
| 歷史 KVzap `45eb18a` | 40.081× | 70.10 | 53.83 | 59.13 |
| #783 全長 KVzap 錨點 | 15.039× | 98.67 | 98.27 | 99.87 |
| **50× 四頭候選** | **50.076×** | **101.52** | **87.16** | 待評分 |

本機依未壓縮版正規化。候選整體得 17.7667/30，未壓縮得 17.5000/30。18 題未參與選版，候選得 7.9333，未壓縮得 6.3667。候選在台帳得 12.7667/18，LongBench 命中 5/12。依賴全文指未壓縮版全文分數高於只保留文件末 256 tokens 的題目。這 16 題的分數是 11.7667/13.5000，掉分題包含取到過期代碼及錯誤的地區。首 token 有 24/30 與未壓縮版相同，一題達生成上限。 [逐題生成與分數](logs/kvtc-kvzap-50x-final.log) · [歷史成績](kvtc-kvzap-anchors.md#30-題結果)

30 題還原使用共享 T4 上的 18／18 層切分。單 token SDPA 在各組 query 間共用 K/V，還原時暫存輸入與輸出權重。#783 全長版在配對回跑遇到顯存不足，表中的 #783 問答採用先前同一套 30 題的結果。這次 50× 候選的解碼沿用同一套首 token 重算與後續位置規則。 [解碼紀錄](logs/kvtc-kvzap-50x-final.log)

## 計時

排除第一題編碼和第一題解碼後，候選的 28 題平均 codec 為 **0.345 秒**，平均端到端為 **16.218 秒**，30 題最長為 **34.53 秒**。端到端為本機各階段計時加總，扣除模型載入及暫存權重傳輸。 [逐階段計時](logs/kvtc-kvzap-50x-final.log)

另在單張共享 T4 上為兩版提供同一批真實 K/V、實際 query 和合成觀察 hidden states。每個長度、每個版本先暖機一次，再交錯量三次。各版表中的 codec 為 `compress()`、`decompress()` 各自中位數之和。 [配對 codec 計時](logs/kvtc-kvzap-50x-codec.log)

| Prompt tokens | #783 codec（秒） | 50× codec（秒） | 時間縮短 |
| ---: | ---: | ---: | ---: |
| 4,096 | 0.4081 | 0.3573 | 12.4% |
| 8,193 | 0.8873 | 0.7602 | 14.3% |
| 16,384 | 0.8971 | 0.7619 | 15.1% |

## 繳交檔案與發布狀態

正式試投使用本分支根目錄同一版的兩個檔案。兩個檔案可各自對照下列雜湊。

| 檔案 | 大小（bytes） | SHA-256 |
| --- | ---: | --- |
| [`compress.py`](../compress.py) | 51,581 | `15cff35dee1aa8c5e464ebbcaa191d6c1e40a39bf42f2d5b16a1bd2e50244523` |
| [`assets.pt`](../assets.pt) | 46,894,911 | `011dd8166ab03bbe60d8e8862a38ccf58fe1284e46e5d4876c206802137134cf` |

21 項單元測試通過。用這兩個檔案及 Qwen3 模型設定，在不同程序壓縮及還原 4,096、8,193、16,384-token 的快取，檢查全部 36 層的 BF16、尺寸、有限值、唯一槽位和逐元素一致的錨點。 [單元測試與兩檔封裝驗證](logs/kvtc-kvzap-50x-checks.log)

官方投稿 ID、Performance 與同口徑計時仍待取得。成果留在本地 `feature/kvtc-kvzap-50x`，發布門檻是官方 Performance ≥95.00 及可比計時加速。 [發布規則](../AGENTS.md)

## 重現

repo 根目錄的 `compress.py` 與 `assets.pt` 是實測的 50× 雙檔。以下指令用已提交的基準重新編碼並比較 #783。LongBench 資料首次執行會下載到 `.cache/transform-data`。

```sh
mkdir -p .cache
anchor_package=$(mktemp -d .cache/kvzap-783.XXXXXX)
comparison_run=$(mktemp -d .cache/kvzap-50x-replay.XXXXXX)
git archive c09e839 compress.py assets.pt | tar -x -C "$anchor_package"
CUDA_VISIBLE_DEVICES=1,0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python evaluate_transform.py --first-gpu-layers 16 --prefill-chunk-size 1536 \
  --ledger 6 --seed 20261212 --holdout --qa-seed 20261212 --qa-samples 2 --tail-tokens 256 --no-continuation \
  --reference-manifest reports/data/qa-reference-2026-12-12.json --no-scalar \
  --kvtc-assets assets.pt --codec-package "$anchor_package" --payload-directory "$comparison_run"
```

編碼完畢後，可在共享 GPU 上調整還原時的模型配置。用 `--decode-only --payload-directory "$comparison_run" --first-gpu-layers 18 --last-gpu-logits --stage-io-weights --grouped-decode` 重新還原。前兩個 GPU 分配選項將輸入和輸出權重分置兩張卡，`--stage-io-weights` 在還原期間暫存這些權重，`--grouped-decode` 讓單 token SDPA 的四個 query 共用同一份 K/V。逐題計時扣除本機暫存權重的資料傳輸。

校準可先執行 `calibrate_svd.py` 取得公開文本樣本與投影，再以 `calibrate_kvtc_tiers.py --projection .cache/svd-assets.pt --low 78 96 --high 150 172 --output .cache/kvtc-tier-base.pt` 產生四頭版本，最後以 `prepare_kvzap.py --base .cache/kvtc-tier-base.pt --output .cache/kvtc-tier-assets.pt` 加入線性評分器。八頭試驗使用 `calibrate_svd.py --heads 8 --key-rank 1152 --value-rank 1408`，位元預算見上表。固定資產的精確位元組以 commit 中的 `assets.pt` 為準。 [校準紀錄](logs/kvtc-kvzap-50x-calibration.log)
