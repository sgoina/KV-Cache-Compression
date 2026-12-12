# U3p · 分段縮減暫存

沿用 U3 的預測方式與局部殘差配置。把投影、正規化、低秩重建和局部殘差按深度分段執行，減少同時存在的張量。8K CPU 歷史測試的張量峰值約少 31%。

## 參數與流程

每 4 層、4 個 KV heads 為一組。每組的固定 PCA 投影維度為 K 672、V 896。全模型分成三個深度區間，K 和 V 的低秩目標依序為 384、256、384。前 4 個位置與最後 8 個位置另行儲存。

|群組（從 0 起算）|K 計畫|V 計畫|
|---|---|---|
|2 至 6|(384, 128)|(512, 128)|
|0、1、7、8|(320, 0)|(384, 0)|

每對數字的第一項是局部殘差編碼寬度，第二項是額外記錄 1-bit 半徑選擇的前段寬度。每 8 維為一個 E8 向量。第二項為 0 時使用共用尺度。

原始 BF16 KV → 解除 K 的 RoPE 與分組置中 → 逐段完成 PCA、SVD、預測與局部殘差 → 注意力修補及 Value Refit → 打包。解碼重建相同長度的 BF16 K/V。Token Retention 100%。

## 測試結果

官方 Compression Ratio 約 39×，Performance 87.70，低於 95。另一次本機 8K Ledger 三題 GPU QA 為 38.46×，Relative Task 93.75，平均編碼 6.38 秒、解碼 1.01 秒。

歷史 4K CPU 合成測試為 17893559 bytes，33.754×。編碼測試 14.89 秒，解碼測試 4.36 秒，包含測試開銷。 詳見[測試口徑](../../report/2026-12-13.md)。

## 使用

在專案根目錄執行下列命令。

```bash
python -B benchmark/probe.py U3p --device cpu --length 4096
```

整合到評測器時將同目錄的 [compress.py](compress.py) 和 [assets.pt](assets.pt) 放在一起。以模型和 tokenizer 建立 KVCompressor，按層呼叫 observe_prefill，再將 K/V、最後 64 個 query 及上下文資訊傳入 compress。解壓時在另一個程序用同版類別建立實例，將序列化後重新載入的 payload 傳入 decompress。請勿混用其他版本的 payload。

[共用架構及資產來源](../../README.md) · [QA 指令](../../benchmark/README.md)
