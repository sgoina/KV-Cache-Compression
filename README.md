# U 系列 · Qwen3-8B KV Cache Compression

模型讀完長文件後，會把各層的 Key 與 Value 留給後續回答使用。U 系列嘗試把這份 KV Cache 存得更小，方便儲存和傳輸。五個版本都保留 100% token 位置，不做 Token Eviction，也不修改模型權重。解壓後的數值是近似值。

**U3p 官方壓縮率約 39×，Performance 87.70，尚未達到 95 的門檻。** 成績依團隊收到的官方評測結果。壓縮率是所有題目的原始 BF16 KV 總位元組數除以序列化 payload 總位元組數，固定資產不計入分母。解壓後仍須容納全長 BF16 KV。39× 的儲存壓縮率不代表推論時 GPU 記憶體減少 39 倍。

## 從哪個版本開始？

|版本與說明|主要差異|已知結果及來源|
|---|---|---|
|[U1](submission/U1/README.md)|中間層加寬局部殘差|4K CPU Proxy，注意力 KL 0.0835|
|[U2](submission/U2/README.md)|所有群組加強，末端保留 16 個位置|4K CPU Proxy，注意力 KL 0.0793|
|[U3](submission/U3/README.md)|降低局部殘差預算|4K CPU Proxy，注意力 KL 0.0886|
|[U3p](submission/U3p/README.md)|分段處理，縮短暫存張量生命週期|官方約 39× / 87.70，未達標|
|[U4p](submission/U4p/README.md)|末端與部分修補改用 INT8|本機 GPU 兩題 4K Ledger 34.94×，兩題都答對|

各列來源不同。CPU Proxy 使用同一份真實 KV 比較注意力分布，KL 越低代表分布越接近。QA 則檢查生成答案。這些數字不能直接拿來排官方名次。相同設定的合成測試見[比較表](report/2026-12-13.md)。

## 目錄及快速開始

- [submission/](submission/) 每版提供獨立的 `compress.py`、`assets.pt` 及 README。使用時把同一版本的程式和資產放在一起。歷史程式內部名稱及註解保留原貌，請以目錄與實測表辨識版本。
- [benchmark/](benchmark/README.md) 提供 CPU / CUDA Codec Probe、Ledger、LongBench、兩種問題時序與 GitHub Reference。
- [report/](report/README.md) 整理版本演進、記憶體實驗、評測與限制。

已具備 Python 3.13、PyTorch 2.11、NumPy 及標準函式庫的 zlib 和 lzma 時，可在根目錄直接執行下列測試，不必下載模型。

```bash
python -B benchmark/probe.py U3p --device cpu --length 4096
```

## 壓縮哪些資訊？

| 方法 | 做法 | U 系列 |
|---|---|---|
| Quantization（量化） | 用較少位元表示數字或向量 | 使用 |
| Dimension Reduction（維度壓縮） | 用少數方向近似高維特徵 | 使用 |
| Token Eviction（刪除 Token） | 移除部分位置的 K/V | 不使用 |
| Data Sharing（資料共享與冗餘利用） | 讓多層、多個 head 共用表示，只存差異 | 使用 |

還有兩個不同層次。GQA 讓多個 query head 共用 KV head，MLA 改變注意力內部的表示，兩者屬於模型架構設計。各版均沿用 Qwen3-8B 原有的 GQA。Lossless / Entropy Coding 則在量化完成後，無損壓縮部分資料流。它只能還原已編碼的資料，無法補回量化前的精度。

## U 系列共同流程

```mermaid
flowchart TD
    A["Original BF16 KV Cache"] --> B["保護前 4 個位置和末 8 或 16 個位置"]
    A --> C["中間位置：K 做 Inverse RoPE，K/V 分組並扣除區塊中心"]
    C --> D["固定 PCA 投影"]
    D --> E["按深度分段，逐題做 randomized SVD"]
    E --> F["Predictive Coding：前段 V 預測本段 V，本段 V 預測 K"]
    F --> G["Hadamard 混合與 E8 向量量化"]
    D --> H["Local Residual Coding"]
    G --> H
    H --> I["重建初稿，選出 Attention-aware Patches"]
    A --> I
    Q["Prefill Queries"] --> I
    I --> J["修補 K，透過 Attention Matching 調整 V"]
    J --> K["Bit Packing 與選擇性 Lossless Compression"]
    B --> K
    G --> K
    H --> K
    K --> L["Compressed Payload"]
    L --> M["Decompression：還原投影、中心與 RoPE，套用修補"]
    M --> N["全長 BF16 KV Cache"]
```

### 1. 找出可共享的方向

Key 已套用位置旋轉。先用 Inverse RoPE 移除旋轉，讓不同位置的特徵較容易比較。每 4 層、4 個 KV heads 共用一組表示，這就是 Cross-layer / Cross-head Compression。每 256 個位置另外記錄區塊中心。

PCA 使用預先校準的方向，把每組 2,048 維特徵分別投影到 K 的 672 維、V 的 896 維。接著把 36 層分成三段，對當前輸入做隨機化 SVD，找出這篇文本特有的共同結構。PCA 的基底隨檔提供，逐題 SVD 所需的還原資訊則存入 payload。

### 2. 預測後再編碼差異

第一段先編碼 V。後續各段用前一段已重建的 V 係數預測當前 V，再由當前 V 預測 K。Predictive Coding 讓編碼器能集中描述預測誤差。預測矩陣也需要儲存，U3p 用 6-bit 編碼控制這項成本。

Hadamard 變換將能量分散到多個維度。E8 Vector Quantization 把每 8 個分量視為一組，用方向索引及尺度近似向量。Mixed Precision 讓不同資料使用不同精度，例如 BF16 邊界、低位元預測矩陣及向量碼。

### 3. 針對還原誤差補強

各版都會先在編碼端重建初稿，再編碼每組 PCA 係數與初稿的差額。以 U3p 為例，Adaptive Residual 使用固定的深度配置，第 9 至 28 層採用較寬的局部殘差表示。

Attention-aware Patching 利用 query 估計哪些誤差容易影響注意力，對少數位置保存高精度值或額外殘差。修補 K 後，Value Refit 以帶正則化的最小平方法調整部分 V，讓注意力輸出更接近原始結果。保留全部位置仍可能出現數字錯誤或回答不完整。

### 4. 打包與還原

索引以差分和位元打包節省空間。部分資料流嘗試 zlib 或 LZMA，E8 方向碼直接儲存。解碼器用相同的固定參數與 payload 重建每一層的 K/V，不需要原始 prompt 或編碼程序的記憶體。

## Assets Provenance

固定參數沿用團隊全長 PCA 版本的校準結果。校準文字來自 Project Gutenberg 的 [1342](https://www.gutenberg.org/ebooks/1342)、[1228](https://www.gutenberg.org/ebooks/1228)、[2701](https://www.gutenberg.org/ebooks/2701)、[23950](https://www.gutenberg.org/ebooks/23950) 及 [CPython 3.13.5 的 argparse.py](https://github.com/python/cpython/blob/v3.13.5/Lib/argparse.py)。

校準流程對公開文字做 prefill，抽樣 K/V 以估計共變異矩陣，再將主要方向存為 int8 基底及 FP16 尺度。固定檔案沒有逐題答案、原始文字或模型權重。每次輸入專屬的參數都隨 payload 儲存。

## 限制與下一步

目前針對 Qwen3-8B 的層數、head 配置及 RoPE 設計。逐題 SVD、線性求解和修補都有時間與暫存成本。未來可研究如何降低編碼峰值，以及如何在固定生成長度下保留多項答案和簡短輸出的格式。

## Related Work

以下是相關技術背景，各方法的使用情境與實作細節均有差異。

- [KV Cache Transform Coding for Compact Storage in LLM Inference](https://arxiv.org/abs/2511.01815) 介紹 KVTC 的變換、量化與熵編碼。U 系列另外加入逐題低秩近似、跨段預測與局部修補。
- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750) 討論 K/V 特性差異及非對稱量化。
- [Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions](https://arxiv.org/abs/0909.4061) 介紹隨機化低秩近似。
- [QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks](https://arxiv.org/abs/2402.04396) 研究 Hadamard 與格點碼本在權重量化中的應用。U3p 將相關概念用在 KV 表示。
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) 與 [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) 分別提供 GQA、MLA 的架構背景。
