# 約 100× 的 DCKV 與 AutoCache 全長壓縮

對照使用官方提交 **#783** 的同一組檔案，取自 Git commit `c09e839`。#783 的官方壓縮率為 **15.14×**，Performance 為 **99.87**，平均壓縮加解壓為 **0.147 秒**。本報告的成績與時間取自雙 Tesla T4 的同批本機回放。 [#783 官方紀錄](kvtc-kvzap-anchors.md#官方評測與發布)

## 實作

1. 保留前四個 sink token 的原始 BF16。Key 在變換前逆轉 RoPE，每組聯合六層的 Key 和 Value。
2. 用公開文本和獨立生成的校準記錄擬合 PCA 字典，再以凍結的 Qwen3-8B 續寫 logits 的 KL 蒸餾獨立的分析與重建矩陣。訓練有 30 步、每筆文件 2,048 tokens。最終字典每組有 640 個方向。這是從 DCKV 取用的部分。 [DCKV §3](https://arxiv.org/html/2610.36950v1#S3)
3. 依 AutoCache 附錄 A 的候選基底與殘差預算做文件內選擇。每組比較固定方向和其低秩線性組合，以相同位元組上限比較加權重建誤差。文件 token 的語境重複度影響係數配置和殘差份額。 [AutoCache 附錄 A](https://arxiv.org/html/2612.03651v1)
4. 對變換係數與殘差均勻量化。以 DEFLATE 壓縮符號，比較可逆差分和稀疏符號格式。反排序後還原所有位置的 K/V，依原始序號套回 RoPE。解壓只讀 payload、固定資產與模型設定。完成後才從位置 T 接上問題。

## 選參與本機口徑

先用八道較難的 RULER 和三道 LongBench 選擇配置。蒸餾版在該批 RULER 得 **96.88**，固定 PCA 得 **68.75**，加入文件自適應後得 **81.25**。#783 同批得 **100.00**。蒸餾版的 LongBench F1 為 **5.33**，#783 為 **42.57**。八道 RULER 小批重用在主要對跑，另外保留與本輪選參題目無重疊的複驗。 [首輪選參](logs/dckv-autocache-100x-initial-pilot.log) · [蒸餾比較](logs/dckv-autocache-100x-pilot.log)

主要對跑採用 26 道 RULER 和 6 道 LongBench。複驗採用另外 8 道 RULER 和 6 道 LongBench。兩版本共用文件 prefill，每個候選在新程序載入自己的實際 `torch.save` payload，還原後再加入問題。模型以 FP16 執行，cache 輸入與還原以 BF16 驗證。模型層切為 18／18，prefill 分塊 1,536 tokens。RULER 相對分數以同批 BF16 作答成績為 100。LongBench 報告 F1。壓縮率用原始 BF16 K/V 位元組總和除以序列化後總和，固定資產依競賽規格單獨計算。 [競賽規格](http://edgeai.hackathon.cs.nycu.edu.tw/#docs) · [先前評測題型和截斷規則](full-length-kvtc-70x.md#評測口徑)

## 同批結果

| 版本 | 32 題壓縮率 | RULER 原始分數 | RULER 相對分數 | LongBench F1 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 1.00× | 87.31 | 100.00 | 32.38 |
| #783 | 15.20× | 86.92 | 99.56 | 30.90 |
| DCKV ＋ AutoCache | **104.12×** | 67.88 | **77.75** | 5.63 |

32 題的題目、答案與生成上限雜湊均與上一輪一致，BF16 的分數、首 token 和生成文字也全部一致。候選在 16 道檢索題得 **79.69**，#783 為 **100.00**。主要失分在多鍵檢索、常用詞統計和自然問答。77.75 的 RULER 相對分數低於本輪 90 分目標。 [逐題結果](data/dckv-autocache-100x.jsonl) · [評測日誌](logs/dckv-autocache-100x-benchmark.log)

| 版本 | 平均壓縮＋解壓 | 平均儲存＋載入 | 平均端到端 | 最長端到端 | 超過 60 秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| #783 | 0.513 秒 | 0.391 秒 | 15.231 秒 | 30.825 秒 | 0／32 |
| DCKV ＋ AutoCache | 9.234 秒 | 0.071 秒 | 25.112 秒 | 47.563 秒 | 0／32 |

端到端包含共用 prefill、壓縮、儲存、載入、解壓和生成。平均排除首題暖機，最長和超時數納入所有題目。共用 prefill 包含 #783 的觀察回呼，模型載入時間獨立記錄。候選平均解壓耗時 0.629 秒，平均端到端比 #783 增加 9.881 秒。

## 獨立複驗

| 版本 | 14 題壓縮率 | RULER 相對分數 | LongBench F1 | 平均端到端 | 最長端到端 |
| --- | ---: | ---: | ---: | ---: | ---: |
| #783 | 15.12× | 87.50 | 32.24 | 14.817 秒 | 28.510 秒 |
| DCKV ＋ AutoCache | **103.02×** | **87.50** | 6.15 | 25.358 秒 | 46.013 秒 |

複驗的 14 個題目雜湊均與主測不同，並與上一輪複驗清單完全一致。兩版都答對六道檢索題和一道變數追蹤題，也都漏答同一道長篇問答。六道 LongBench 的候選分數均低於 #783。 [逐題結果](data/dckv-autocache-100x-heldout.jsonl) · [複驗日誌](logs/dckv-autocache-100x-heldout.log)

合計 46 題的壓縮率為 **103.80×**，單題範圍 **100.53×–128.27×**。34 道 RULER 相對分數為 **80.29**，12 道 LongBench F1 為 **5.89**，#783 同批分別為 **96.42** 和 **31.57**。每題均還原全部文件位置，最長端到端 **47.563 秒**，60 秒超時數 **0／46**。 [合計與失分題](logs/dckv-autocache-100x-totals.log)

## 追加的條件式預測試驗

用公開校準資料為 1,024 個常見 token 擬合固定原型，依文件內的係數調整預測強度，並將剩餘位元組用於重建殘差。這版資產為 93.93 MiB。以主測七道失分的 RULER、一道答對的對照和三道 LongBench 做配對回放。

| 版本 | 11 題壓縮率 | RULER 相對分數 | LongBench F1 | 最長端到端 |
| --- | ---: | ---: | ---: | ---: |
| 本次繳交包 | 102.01× | 34.42 | 5.33 | 47.070 秒 |
| 加入固定原型與重新分配殘差 | 100.61× | 44.16 | 5.64 | 48.081 秒 |

追加版找回一個多查詢答案，並讓一道常用詞統計題的命中數從三個增到八個。三道原先答錯的多鍵題仍失分。兩道最長的 RULER 題在兩版均為零分，其中追加版的單題壓縮率低於 100×。分支採用完成 46 題主測與複驗的 90.16 MiB 套件。 [追加試驗日誌](logs/dckv-autocache-100x-contextual-pilot.log)

## 位置與格式驗證

26 項單元測試全部通過。另在單張 Tesla T4 上，以獨立程序往返三種長度的合成 BF16 cache。解壓程序只使用模型設定，核對 36 層完整形狀、dtype、有限值與四個原始 sink 的逐元素雜湊。已驗證繳交包檔名、大小、UTF-8、`KVCompressor` 入口與匯入項目。 [位置、格式與單元測試日誌](logs/dckv-autocache-100x-validation.log)

| Tokens | 原始位元組 | 序列化位元組 | 壓縮率 | 獨立解壓 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 603,979,776 | 5,920,213 | 102.02× | 1.126 秒 |
| 8,193 | 1,208,107,008 | 11,694,037 | 103.31× | 1.533 秒 |
| 16,384 | 2,415,919,104 | 23,531,987 | 102.67× | 2.276 秒 |

## 檔案與重跑

繳交包位於 `submissions/dckv-autocache-100x`。本輪依使用者指定，以本機驗證作為分支發布依據。新候選的官方投稿 ID、Performance 與官方耗時待取得。 [繳交包](../submissions/dckv-autocache-100x) · [發布規則](../AGENTS.md)

| 檔案 | 位元組 | SHA-256 |
| --- | ---: | --- |
| `compress.py` | 19,257 | `c2e21014ee5b85511bd05753455ac333835fc46b930713189dff207358636bc1` |
| `assets.pt` | 94,543,949 | `5beb49edda01213e4ec2e3d23be235a7fed043ebee81ee8d043c2e797c51617f` |

以現有資產執行完整對照與複驗，詳細日誌和逐題結果會寫入指定的工作目錄。

```sh
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_ALLOC_CONF=expandable_segments:True \
  sh benchmark_dckv_autocache.sh "$(mktemp -d)" Qwen3-8B
```

用下列命令重新校準字典和蒸餾矩陣。已隨分支附上本次實測的固定權重。校準及蒸餾的資料雜湊、抽樣與訓練輸出保存在日誌。最終 codec 在訓練使用的位元組估算之後加入稀疏符號編碼和量化步長下限，重訓會使用最新的估算器。 [校準紀錄](logs/dckv-autocache-100x-calibration.log) · [蒸餾紀錄](logs/dckv-autocache-100x-distill.log)

```sh
dckv_work=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=2
export PYTORCH_ALLOC_CONF=expandable_segments:True
.venv/bin/python calibrate_dckv.py --data "$dckv_work/corpus" --output "$dckv_work/initial.pt"
.venv/bin/python train_dckv.py --data "$dckv_work/corpus" \
  --initial "$dckv_work/initial.pt" --output "$dckv_work/assets.pt"
```
