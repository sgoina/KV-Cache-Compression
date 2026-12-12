# 70× 全長 KVTC 與文章先填評測

本輪從 `main` 的 `dc8bcc7` 建立 `feature/full-length-kvtc-70x`，實作 commit 為 `a7bdd0d`。對照套件取自 #783 的 `c09e839`。#783 官方 Performance 為 **99.87**，壓縮率為 **15.14×**，平均壓縮加解壓為 **0.147 秒**。 [#783 官方紀錄](kvtc-kvzap-anchors.md#官方評測與發布)

## 壓縮流程

- 保留前四個 sink token 的 BF16 K/V。其餘位置按原順序分為 256-token 區塊，每區保存量化的中心。Key 在計算區塊中心及投影前先逆轉 RoPE。固定 PCA 基底聯合四層和四個 KV heads，由公開文本的校準資料建立，取自 `a8fbbe7`。
- Key 和 Value 的 PCA 係數各用一個均勻量化步長，依實際 DEFLATE 串流大小調整步長。每組用原始 BF16 位元組除以 70，扣除 sink、中心和序列化預留空間，再按 Key 43%、Value 57% 分配。 DEFLATE 是本候選的熵編碼器。 [KVTC 論文](https://openreview.net/pdf?id=aNVKROYpLB)
- 解壓在固定基底反投影、加回區塊中心，並按原位置重新套用 RoPE。每層回傳長度 T 的 BF16 K/V。解壓器只讀投影資產、模型設定和壓縮資料。

## 評測口徑

文章先填只包含文件邊界前方的 token。壓縮器和 prefill observer 只取得這段快取與資訊。解壓後，問題與回答前綴從位置 T 接上。第一個答案 token 取自問題段最後一個位置的 logits。greedy decode 依題目原有上限停止。

RULER 是主測，共 26 題，13 類各含名義 8K 和 16K 各一題。沿用上一輪選到的資料列，完整問題與文件合併後的 token、參考答案和生成上限雜湊逐題一致。文章長度為 6,037–16,278 tokens，生成上限為 30、32、50、120 或 128 tokens。RULER 逐題做小寫子字串比對，QA 接受任一答案別名，其餘任務依命中的參考答案比例計分。 [RULER 資料版本](https://huggingface.co/datasets/simonjegou/ruler/tree/24adceac8a0e6532936e8d721cd9e9084d2e4686) · [RULER 計分](https://raw.githubusercontent.com/NVIDIA/RULER/main/scripts/eval/synthetic/constants.py) · [文章邊界與題目雜湊](logs/full-length-kvtc-70x-cases.log)

LongBench 是輔測，沿用 2WikiMQA、HotpotQA、TriviaQA、MultiFieldQA-en、MuSiQue 和 Qasper 各一題。分數取生成文字和各答案別名之間最高的英文 token F1，另記小寫子字串命中。F1 正規化移除 ASCII 標點、英文冠詞與多餘空白。相對分數以同套未壓縮 BF16 的分數為 100。 [LongBench 資料](https://huggingface.co/datasets/zai-org/LongBench)

## 尺寸與還原驗證

以一張 Tesla T4 對合成 BF16 K/V 輸入做 4,096-token 往返。原始 603,979,776 bytes，`torch.save` 後為 8,494,239 bytes，實測 **71.1046×**。重新載入後，36 層均為完整 BF16、所有元素有限，前四個 sink 逐元素一致。該次冷啟動壓縮和解壓分別耗時 58.644 秒和 1.210 秒。這筆測量只涵蓋合成輸入的 codec，與 #783 的官方計時口徑不同。 [尺寸測試紀錄](logs/full-length-kvtc-70x-geometry.log)

## 試投檔案

取用同一目錄下面兩個檔案。

| 檔案 | 大小（bytes） | SHA-256 |
| --- | ---: | --- |
| [`compress.py`](../submissions/full-length-70x/compress.py) | 10,172 | `c26fed3996e9c29e511e1a33c97e022e7e99ba0e9d06dd1b29276a5e4ac5f1fc` |
| [`assets.pt`](../submissions/full-length-70x/assets.pt) | 58,022,993 | `96023ec2bb6b8c44c385e51d2972eca49f519d1c5c571ba3d9d83b3d495da81d` |

22 項單元測試通過。新增測試涵蓋序列化後以新 codec 還原、BF16 sink 逐元素一致、還原後的 RoPE 位置，以及問題和生成 token 的 cache 長度與 position IDs。 [單元測試紀錄](logs/full-length-kvtc-70x-unit.log)

## 發布條件

本輪官方投稿 ID、Performance 及同口徑計時待取得。本地分支的發布條件是官方 Performance 至少 95.00，且記錄可比的計時改善。 [發布規則](../AGENTS.md)
