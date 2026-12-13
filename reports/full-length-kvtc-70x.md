# 70× 全長 KVTC 與文章先填評測

本輪從 `main` 的 `dc8bcc7` 建立 `feature/full-length-kvtc-70x`，實作 commit 為 `a7bdd0d`。對照套件取自 #783 的 `c09e839`。#783 官方 Performance 為 **99.87**，壓縮率為 **15.14×**，平均壓縮加解壓為 **0.147 秒**。 [#783 官方紀錄](kvtc-kvzap-anchors.md#官方評測與發布)

## 壓縮流程

- 保留前四個 sink token 的 BF16 K/V。其餘位置按原順序分為 256-token 區塊，每區保存量化的中心。Key 在計算區塊中心及投影前先逆轉 RoPE。固定 PCA 基底聯合四層和四個 KV heads，沿用 `a8fbbe7` 的公開書籍與程式碼校準資產。 [基底校準紀錄](logs/svd-calibration.log)
- Key 和 Value 的 PCA 係數各用一個均勻量化步長，依實際 DEFLATE 串流大小調整步長。每組用原始 BF16 位元組除以 70，扣除 sink、中心和序列化預留空間，再按 Key 43%、Value 57% 分配。標準函式庫的 `zlib` 提供 DEFLATE 熵編碼。 [KVTC 論文](https://openreview.net/pdf?id=aNVKROYpLB)
- 解壓在固定基底反投影、加回區塊中心，並按原位置重新套用 RoPE。每層回傳長度 T 的 BF16 K/V。解壓器只讀投影資產、模型設定和壓縮資料。

## 評測口徑

評測先對文章與聊天前綴做 prefill。壓縮器和 prefill observer 只取得這段快取與資訊。解壓後，問題與回答前綴從位置 T 接上。第一個答案 token 取自問題段最後一個位置的 logits。Greedy decode 依題目原有上限停止。與上一輪完整 prompt 流程相比，32 題未壓縮 BF16 的得分和首答案 token 逐題一致，31 題的生成文字一致。

RULER 是主測，共 26 題，13 類各含名義 8K 和 16K 各一題。沿用上一輪選到的資料列，完整問題與文件合併後的 token、參考答案和生成上限雜湊逐題一致。文章長度為 6,037–16,278 tokens，生成上限為 30、32、50、120 或 128 tokens。RULER 逐題做小寫子字串比對，QA 接受任一答案別名，其餘任務依命中的參考答案比例計分。 [RULER 資料版本](https://huggingface.co/datasets/simonjegou/ruler/tree/24adceac8a0e6532936e8d721cd9e9084d2e4686) · [RULER 計分](https://raw.githubusercontent.com/NVIDIA/RULER/main/scripts/eval/synthetic/constants.py) · [文章邊界與題目雜湊](logs/full-length-kvtc-70x-cases.log)

LongBench 是輔測，沿用 2WikiMQA、HotpotQA、TriviaQA、MultiFieldQA-en、MuSiQue 和 Qasper 各一題，合計 32 題的完整 prompt、參考答案與生成上限雜湊均與上一輪相同。分數取生成文字和各答案別名之間最高的英文 token F1，另記小寫子字串命中。F1 正規化移除 ASCII 標點、英文冠詞與多餘空白。相對分數以同套未壓縮 BF16 的分數為 100。 [LongBench 資料](https://huggingface.co/datasets/zai-org/LongBench) · [逐題長度與雜湊](logs/full-length-kvtc-70x-cases.log)

本機使用雙 Tesla T4、torch 2.11.0+cu128 和 transformers 4.57.6，Qwen3-8B 以 FP16 和 20／16 層切分，全模型位於 GPU。權重以直接 I/O 逐分片讀取至暫存記憶體，驗證 SHA-256 後載入 GPU。壓縮與解壓各在獨立程序執行，模型載入時間排除於單題計時。

## 同批品質比較

| 版本 | RULER 原始分數 | RULER 相對分數 | RULER 壓縮率 | LongBench F1 | LongBench 壓縮率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 87.31 | 100.00 | 1.00× | 32.38 | 1.00× |
| #783 | 86.92 | 99.56 | 15.24× | 30.90 | 14.99× |
| **70× 全長候選** | **19.49** | **22.32** | **71.84×** | **4.96** | **71.57×** |

壓縮率以各套題的原始位元組總和除以實際序列化位元組總和。兩個套件都完整通過 32 題的逐層 BF16 尺寸、可見位置及實體槽位檢查，保留率皆為 **100.00%**。#783 的 RULER 相對分數與官方 **99.87** 相差 **0.31 分**。70× 候選與同批 #783 相差 **77.24 分**，LongBench F1 低 **25.93 分**。 [逐題分數與計時](data/full-length-kvtc-70x.jsonl) · [執行紀錄](logs/full-length-kvtc-70x-replay.log)

RULER 的 16 題 NIAH 檢索裡，#783 得 **100.00**，70× 候選得 **6.25**。在多值檢索 `niah_multivalue/8192/5113`，#783 找出四個完整數字，候選只輸出不完整的數字，該題得 0。文件長度至少 12,000 tokens 的 10 題中，兩個套件相對 BF16 分別得 **100.00** 與 **20.00**。候選的首答案 token 和 BF16 相同的題數為 RULER **18／26**、LongBench **5／6**。 [逐題答案](data/full-length-kvtc-70x.jsonl)

576 個主要 K/V 係數串流都有非零碼。逐題結果顯示，即使按原位置還原全長，這組 70× 量化設定仍未保住多數檢索答案。 [係數串流檢查](logs/full-length-kvtc-70x-streams.log)

## 本機同批計時

| 版本 | 平均壓縮 | 平均解壓 | 平均 codec | 平均儲存＋載入 | 平均端到端 | 最長 | 超過 60 秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| #783 | 0.312 秒 | 0.248 秒 | 0.559 秒 | 0.414 秒 | 27.778 秒 | 62.713 秒 | 1／32 |
| 70× 全長候選 | 16.794 秒 | 2.596 秒 | 19.390 秒 | 0.149 秒 | 58.473 秒 | 95.844 秒 | 16／32 |

平均值排除暖機首題。最長與超時統計納入全部 32 題。端到端包含共用 prefill、壓縮、儲存、載入、解壓、接上問題與生成。候選較小的序列化檔縮短了儲存加載入時間，整體 codec 及端到端時間均高於 #783。本機雙 T4 的端到端分布和正式 RTX 5090 的時限判定分開看待。 [逐題計時](data/full-length-kvtc-70x.jsonl) · [官方硬體與時限](<../KV Cache Compression Hackathon · Qwen3-8B.pdf>)

## 尺寸與還原驗證

以一張 Tesla T4 對合成 BF16 K/V 輸入做 4,096-token 往返。原始 603,979,776 bytes，`torch.save` 後為 8,494,239 bytes，實測 **71.1046×**。重新載入後，36 層均為完整 BF16、所有元素有限，前四個 sink 逐元素一致。該次冷啟動壓縮和解壓分別耗時 58.644 秒和 1.210 秒。這筆測量只涵蓋合成輸入的 codec，與 #783 的官方計時口徑不同。 [尺寸測試紀錄](logs/full-length-kvtc-70x-geometry.log)

## 試投檔案

取用同一目錄下面兩個檔案。

| 檔案 | 大小（bytes） | SHA-256 |
| --- | ---: | --- |
| [`compress.py`](../submissions/full-length-70x/compress.py) | 10,172 | `c26fed3996e9c29e511e1a33c97e022e7e99ba0e9d06dd1b29276a5e4ac5f1fc` |
| [`assets.pt`](../submissions/full-length-70x/assets.pt) | 58,022,993 | `96023ec2bb6b8c44c385e51d2972eca49f519d1c5c571ba3d9d83b3d495da81d` |

22 項單元測試通過。新增測試涵蓋序列化後以新 codec 還原、BF16 sink 逐元素一致、還原後的 RoPE 位置，以及問題和生成 token 的 cache 長度與 position IDs。 [單元測試紀錄](logs/full-length-kvtc-70x-unit.log)

兩檔通過檔名、大小、UTF-8、`KVCompressor` 類別與 import 檢查。候選只匯入 `torch` 與 Python 標準函式庫。 [競賽規格](<../KV Cache Compression Hackathon · Qwen3-8B.pdf>)

## 發布條件

本輪結果保存在本地分支。官方投稿 ID、Performance 及同口徑計時待取得。發布條件是官方 Performance 至少 95.00，且記錄可比的計時改善。 [發布規則](../AGENTS.md)
