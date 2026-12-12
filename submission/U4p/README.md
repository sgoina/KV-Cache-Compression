# U4p · 把部分 BF16 改成 INT8

沿用 U3p 的分段配置與局部殘差。前 4 個位置保持 BF16，尾端 K 按通道、V 按 token 量化。原本高精度的 K/V 修補改用逐向量 INT8 和 FP16 尺度。封包標記改為 ru-hybrid-fjlt-v1q8。

## 參數與流程

每 4 層、4 個 KV heads 為一組。每組的固定 PCA 投影維度為 K 672、V 896。全模型分成三個深度區間，K 和 V 的低秩目標依序為 384、256、384。前 4 個位置與最後 8 個位置另行儲存。

|群組（從 0 起算）|K 計畫|V 計畫|
|---|---|---|
|2 至 6|(384, 128)|(512, 128)|
|0、1、7、8|(320, 0)|(384, 0)|

每對數字的第一項是局部殘差編碼寬度，第二項是額外記錄 1-bit 半徑選擇的前段寬度。每 8 維為一個 E8 向量。第二項為 0 時使用共用尺度。

原始 BF16 KV → 解除 K 的 RoPE 與分組置中 → 逐段完成 PCA、SVD、預測與局部殘差 → 注意力修補及 Value Refit → 打包。解碼重建相同長度的 BF16 K/V。Token Retention 100%。

## 測試結果

本機 GPU QA 的兩道 4K Ledger 題均答對，合計 34.94×，平均編碼 4.63 秒、解碼 0.75 秒。 本版沒有已核對的官方 Performance。

歷史 4K CPU 合成測試為 17371063 bytes，34.7693×。編碼測試 16.11 秒，解碼測試 5.46 秒，包含測試開銷。 詳見[測試口徑](../../report/2026-12-13.md)。

## 使用

在專案根目錄執行下列命令。

```bash
python -B benchmark/probe.py U4p --device cpu --length 4096
```

整合到評測器時將同目錄的 [compress.py](compress.py) 和 [assets.pt](assets.pt) 放在一起。以模型和 tokenizer 建立 KVCompressor，按層呼叫 observe_prefill，再將 K/V、最後 64 個 query 及上下文資訊傳入 compress。解壓時在另一個程序用同版類別建立實例，將序列化後重新載入的 payload 傳入 decompress。請勿混用其他版本的 payload。

[共用架構及資產來源](../../README.md) · [QA 指令](../../benchmark/README.md)
