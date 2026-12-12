# Benchmark 使用方式

從專案根目錄執行。建議使用 Linux、Python 3.13、PyTorch 2.11、NumPy，並確認 Python 能載入標準庫 lzma。模型 QA 另需 transformers 4.57.6、accelerate、safetensors 與 Triton 3.6。請依 CUDA 版本選擇相容的 PyTorch。以下命令一次跑一個版本。

## 1. 不載入模型的 Codec Probe

```bash
python -B benchmark/probe.py U3p --device cpu --length 4096
python -B benchmark/probe.py U4p --device cuda --length 8192
```

可用 U1、U2、U3、U3p、U4p，長度為 4096、8192 或 16384。每個命令建立兩個獨立 Python 程序，固定以長度為亂數種子，建立 36 層 BF16 K/V 和尾端 query。這裡沒有完整 prefill observer。程式實測 torch.save 位元組、編碼與解碼時間，並檢查 shape、dtype、有限值及重建摘要。Linux 顯示程序最高 RSS，CUDA 顯示各階段 peak allocated。Codec 時間不含序列化、模型載入與生成。隨機資料無法測量回答品質。

## 2. 準備公開資料

```bash
python -B benchmark/qa.py prepare
hf download Qwen/Qwen3-8B --local-dir .cache/Qwen3-8B
```

第一行會從 [GitHub Reference](https://github.com/sgoina/KV-Cache-Compression/tree/dc8bcc708cd93564b68f217e6ba514085f6d4f8a) 下載四個固定版本的 Python 檔案，並從 [LongBench v1](https://huggingface.co/datasets/zai-org/LongBench) 下載 data.zip。檔案只放在本機 .cache。程式在匯入前比對 SHA-256。請先查看上游程式及資料的授權條件。第二行使用 Hugging Face CLI，已有相容模型可改用自己的目錄。請預留模型、序列化暫存及推論所需空間。

若已離線下載，可將該 commit 的 benchmark.py、benchmark_ledger.py、evaluate_transform.py、compress.py 放到 .cache/dc8bcc708cd93564b68f217e6ba514085f6d4f8a/，將原始 data.zip 存為 .cache/longbench.zip。prepare 會驗證已有檔案，不覆寫不符的資料。單用 smoke 只需上游程式和模型，不用 LongBench。

## 3. 先確認題目，再選評測模式

```bash
python -B benchmark/qa.py check --model .cache/Qwen3-8B --suite quick --timing aware
python -B benchmark/qa.py check --model .cache/Qwen3-8B --suite full --timing agnostic
python -B benchmark/qa.py split --model .cache/Qwen3-8B --version U3p --suite smoke --timing aware
python -B benchmark/qa.py split --model .cache/Qwen3-8B --version U3p --suite quick --timing agnostic
```

check 只建立題目並顯示 ID、前綴長度、後綴長度與生成上限。split 先做 prefill，將同一份 KV 的複本送給 BF16 基準，另一份經序列化並由新 codec 實例還原，再輸入剩餘 prompt，以 greedy decoding 回答。aware 在壓縮前讀到問題，agnostic 在解壓後才讀到問題。兩者各自統計。split 在同一程序中執行，可用來做快速研究。單張 GPU 預設須能容納整個模型與暫存，若要使用 CPU offload 可加 `--gpu-memory 6GiB --cpu-memory 12GiB`，仍須留意主記憶體與換頁成本。

|題組|內容|
|---|---|
|smoke|兩題 4096-token Ledger，檢查流程與短答案|
|quick|探索性八題，七題 Ledger 加一題 LongBench，4096 至 8193 tokens|
|full|18 題 Ledger、12 題 LongBench，最長 16384 tokens|

Quick 題單固定在 qa.py 的 QUICK。選題使用歷史全文和短文本對照及留一候選驗證，詳見[研究日誌](../report/2026-12-13.md)。它仍可能錯放未達標候選，沒有完成獨立的官方預測校準。

## 4. GitHub Reference Full

```bash
python -B benchmark/qa.py reference --suite full --version U3p --model .cache/Qwen3-8B --chunk 1536
```

這條命令直接呼叫鎖定版本的 evaluate_transform.py，以獨立程序編碼與解碼。保留全文 prompt，重送最後一個 token 計算首步 logits，問題已在 prefill 中。不與 split 合併。環境與裝置配置仍會影響生成及延遲。

## 分數

seed 20261212，關閉 thinking。Ledger 比對依序出現的五位碼，分母為預期及輸出數量中較大者。LongBench 使用不分大小寫的子字串命中。另列字串完全一致、substring 及 token F1。split 的最後一行是總原始 bytes / 總 payload bytes 及各指標的 100 × 候選總分 / 未壓縮總分，分母為零顯示 null。未壓縮也可能答錯，因此相對分數能超過 100。這些是本機指標，官方部分給分方式未完整公開。
