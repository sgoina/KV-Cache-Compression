# Qwen3-8B KV Cache 壓縮黑客松

`compress.py` 的 `KVCompressor` 以 KVTC 的校準式 PCA 與位寬分配搭配 TurboQuant+，用 KVzap 挑選以 BF16 精確保存的區段。各層保留全部 token 位置並還原 BF16 K/V。上傳時需要同一版的 **`compress.py` 和 `assets.pt`**。K3V2、#247 與 #503 的 codec 可用於本機比較。 [全長 KVzap 候選報告](reports/kvtc-kvzap-anchors.md)

## 競賽規格

- 輸入為 4k–16k tokens。Qwen3-8B 有 36 層，每層 K/V 的形狀各為 `[1, 8, L, 128]`，輸入 dtype 為 BF16。
- 壓縮與解壓各自在獨立程序執行。壓縮率是全體原始 BF16 cache 的位元組總數除以 `torch.save` 序列化後的位元組總數。
- PDF 所列排名門檻為 Performance 95，通過門檻後依壓縮率排序。官方 RTX 5090 的單筆時限為 60 秒，涵蓋 prefill、壓縮、序列化、解壓及生成。
- `assets.pt` 包含以公開文本校準的固定投影、正規化係數、位寬表及公開的 Qwen3-8B KVzap 線性權重。解壓依賴序列化資料、固定參數與模型設定。PDF 的上限為 `compress.py` 1 MiB、`assets.pt` 100 MiB。 [KVzap 權重來源](https://huggingface.co/nvidia/KVzap-linear-Qwen3-8B)

## AutoCache 50× 與 70× 全長候選

兩個預算共用 90.02 MiB 的校準字典。壓縮端逆轉 RoPE，依 head 敏感度調整尺度，再做聯合投影、係數預測、均勻量化與熵編碼。前四個 sink 精確保留，解壓恢復所有原始位置。RULER 與 LongBench 都以 #783 同批對照。 [實測與繳交方法](reports/autocache-50-70x.md) · [套件匯出工具](package_autocache.py)

```sh
CUDA_VISIBLE_DEVICES=0,1 sh benchmark_autocache.sh "$(mktemp -d)" Qwen3-8B
```

## 約 100× DCKV 與 AutoCache 全長候選

每六層使用聯合 K/V 字典。離線以 Qwen3-8B 續寫 logits 蒸餾投影與重建矩陣。壓縮端先逆轉 RoPE，再選字典或文件內線性組合、均勻量化與 DEFLATE 熵編碼。前四個 sink 保留原始 BF16，解壓以相同位置還原全部文件 token。繳交檔是候選目錄內的 `compress.py` 和 90.16 MiB 的 `assets.pt`。 [繳交包](submissions/dckv-autocache-100x) · [成績、時間與校準方法](reports/dckv-autocache-100x.md)

下列批次用 #783 的 `c09e839` 對跑先前兩批 RULER 與 LongBench。指定的工作目錄會保存詳細日誌、逐題結果與序列化 payload。

```sh
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_ALLOC_CONF=expandable_segments:True \
  sh benchmark_dckv_autocache.sh "$(mktemp -d)" Qwen3-8B
```

## 約 70× 全長文件預測候選

候選採用 AutoCache 的低秩投影、預測和熵編碼，以文件重複度調整預算。Key 先逆轉 RoPE，前四個 sink 保留原始 BF16。解壓還原每層的全部位置，測試從位置 T 接入問題。同批對照使用 #783 的 `c09e839`。候選只需上傳目錄內的 `compress.py`。 [候選程式](submissions/full-length-dckv-70x/compress.py) · [評測報告](reports/full-length-dckv-70x.md)

```sh
mkdir -p .cache/783
git archive c09e839 compress.py assets.pt | tar -x -C .cache/783
CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
  KV_BENCHMARK_BASELINE=.cache/783 sh benchmark_full_length.sh run \
  .cache/document-predictive-run submissions/full-length-dckv-70x --first-gpu-layers 20
```

## 70× 全長 xKV

每篇文章依四個相鄰層動態計算 xKV 共享因子。Key 投影前逆轉 RoPE，前四個 sink 保留原始 BF16。以均勻量化、DEFLATE 和 TurboQuant 式殘差保存全部位置。問題從還原後的文章末端接續輸入。 [xKV 評測報告](reports/full-length-xkv-70x.md)

```sh
CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
  sh benchmark_full_length.sh run .cache/document-xkv-run submissions/full-length-xkv-70x
```

## 70× 全長固定 PCA 候選

候選把 Key 逆轉 RoPE 後投影到聯合 PCA 基底，將 Key 與 Value 係數均勻量化並以 DEFLATE 壓縮，精確保留前四個 sink token。解壓僅使用模型設定與投影資產，按原位置還原完整長度的 BF16 K/V。 [繳交檔案](submissions/full-length-70x) · [評測報告](reports/full-length-kvtc-70x.md)

`evaluate_ruler.py` 先對文件做 prefill，再用解壓後的 cache 接上問題。RULER 是主測，LongBench QA 是輔測。用根目錄的 #783 套件做同批對照。

```sh
CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
  sh benchmark_full_length.sh run .cache/document-run submissions/full-length-70x
```

腳本準備樣本、跑完整評測與單元測試，並將詳細日誌儲存在執行目錄。以 `KV_RULER_DATA` 指定既有 RULER 清單，或用 `sh benchmark_full_length.sh verify .cache/document-run` 驗證已完成的執行。

## 安裝環境

使用具備 NVIDIA GPU 的 Linux x86-64 或 WSL2 Ubuntu。在 Windows 初次安裝 WSL2 時，於 PowerShell 執行 `wsl --install -d Ubuntu-24.04`，完成 Ubuntu 帳號設定後用 `wsl -d Ubuntu-24.04` 進入 Ubuntu。用 `nvidia-smi` 確認 Linux 可看到 GPU。下列 PyTorch wheel 包含 CUDA 12.8 runtime，已於驅動 535.230.02 的雙 Tesla T4 實測。[NVIDIA CUDA 次版本相容性](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

以下命令使用 uv 建立虛擬環境。`KV_LOCAL_DIR` 預設是 repo 目錄，可改到空間充足的磁碟。模型約 16.4 GB。[uv 安裝說明](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/sgoina/KV-Cache-Compression.git
cd KV-Cache-Compression

export KV_LOCAL_DIR="${KV_LOCAL_DIR:-$PWD}"
mkdir -p "$KV_LOCAL_DIR"
uv python install 3.13.5
uv venv --python 3.13.5 "$KV_LOCAL_DIR/.venv"
. "$KV_LOCAL_DIR/.venv/bin/activate"

uv pip install --index https://download.pytorch.org/whl/cu128 \
  'torch==2.11.0+cu128' 'triton==3.6.0'
uv pip install 'transformers==4.57.6' 'tokenizers==0.22.2' 'safetensors==0.8.0' \
  'accelerate==1.16.0' 'huggingface-hub==0.36.2' 'numpy==2.5.5'
uv pip check
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda); print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'
```

## 驗證原始 K3V2 對照

用 36 層合成 BF16 cache 實測 4096、8193 及 16384 tokens 的 `torch.save` 大小和顯存峰值。在新程序檢查解壓形狀、dtype、有限數值與逐元素一致的 BF16 保留位置。8193 tokens 涵蓋 Key 量化尾端不足一組的情況。

```bash
python -m unittest discover -s tests -v
python benchmark.py
```

## 用 Qwen3-8B 比較答案

先下載官方權重到本機。下載完成後，模型驗證只讀本機檔案。[Qwen3-8B 固定版本](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

```bash
export HF_HOME="$KV_LOCAL_DIR/.cache/huggingface"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
python - <<'PY'
import os
from pathlib import Path

from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen3-8B",
    revision="b968826d9c46dd6066d109eabc6255188de91218",
    local_dir=Path(os.environ["KV_LOCAL_DIR"]) / "Qwen3-8B",
    allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja", "LICENSE"],
    max_workers=5,
)
PY

HF_HUB_OFFLINE=1 python benchmark.py --model "$KV_LOCAL_DIR/Qwen3-8B" \
  --gpu-memory 10GiB --cases 3 --bits 3 2 --bits 2 2 --bits 3 3 --bits 4 3
```

多卡時使用 Accelerate 分配模型層。`--gpu-memory` 可用單一值限制每張卡的權重預算，也可按可見 GPU 順序用逗號分隔各卡預算。單卡可搭配 `--cpu-memory` 使用 CPU offload。`benchmark.py` 的 prefill 預設分為 4096-token 區塊，`--prefill-chunk-size 0` 可執行整段。Tesla T4 的省記憶體 SDPA 路徑使用 FP16 模型，由 benchmark 將 KV 和 query 轉成 BF16 後交給壓縮器。`--model-dtype bf16` 可在支援原生 BF16 的 GPU 固定以 BF16 驗證。

`--bits K V` 可重複指定，以同一份 prefill cache 比較位寬。壓縮程序結束後，新程序重新載入模型與序列化資料，再執行 greedy decode。上例約需 10 GB 暫存空間，可用 `TMPDIR` 指定目錄。測試使用自製的長文本查找題、`enable_thinking=False`，並記錄實際壓縮率、逐階段耗時、顯存峰值、正確題數及與未壓縮版本完全一致的 token 序列數。

競賽 Performance 與 60 秒限制由主辦方評定。本機測試數據見 [開發報告](reports/2026-12-11.md)。

## 全長 KVTC 與 TurboQuant+

固定基底聯合四層及四個 KV head，每組 Key 與 Value 各有 2,048 維。Key 在投影前逆轉 RoPE。校準用動態規劃在不同的 Key 和 Value 預算內挑選主成分位寬。TurboQuant+ 使用帶符號的 Hadamard 旋轉、區塊尺度與 Lloyd–Max 碼表。Qwen3-8B 共用同一 KV head 的四個 query head 都可影響 BF16 錨點。各版共用同一筆 prefill，並在新程序載入實際的 `torch.save` 資料。

```bash
python -m unittest discover -s tests -v
mkdir -p .cache
git show a8fbbe7:assets.pt > .cache/svd-503-assets.pt
HF_HUB_OFFLINE=1 python evaluate_transform.py --model "$KV_LOCAL_DIR/Qwen3-8B" \
  --kvtc-assets assets.pt --svd-assets .cache/svd-503-assets.pt \
  --holdout --retrieval 3 --no-continuation --max-new-tokens 32
```

用 `calibrate_svd.py` 取得公開文本樣本和聯合 PCA 基底，再以 `calibrate_kvtc.py` 設定每 token 的 Key 和 Value 位元組預算。重複指定 `--kvtc-assets` 可比較多個預算，`--kvtc-ablation global assets.pt` 可測試合併各 query head 的注意力峰值。輸出包含答案字串命中率、LongBench F1、續寫 NLL 和 KL、實際壓縮率及分階段耗時。校準與對照命令見開發報告。[本輪紀錄](reports/2026-12-11.md#kvtc--turboquant-與-gqa-錨點)

可用 `--payload-directory` 保存逐題壓縮檔。重用相同模型、GPU 排列和投影資產後，`--resume-encode` 可繼續前填，`--decode-only` 可從記錄中的資料重跑還原與生成。雙卡可用 `--first-gpu-layers` 指定首卡放置的模型層數。

## 先前的完整 prompt 評測

`evaluate_transform.py` 的歷史流程將包含問題與 chat template 的整份 prompt 送進 `compress()`，`info["context_length"]` 等於原始 `seq_len`。還原後用最後一個 prompt token 在 `seq_len - 1` 重算首 token 的 logits。生成 token 從 `seq_len` 接續 RoPE，快取接在每層各自的 `L` 個槽位後。歷史評測支援縮短的快取、重複槽位和每個 KV head 的可見 mask。

下例使用 18 道交錯台帳題和 12 道 LongBench 題。台帳題包含版本辨識、跨記錄連結和有序多值查找。全文與只留文件末 256 tokens 的對照都重新 prefill，並保留同一問題。可用 `--codec-package` 加入本機歷史繳交包，讓各版本共用同一批題和未壓縮基準。

```sh
CUDA_VISIBLE_DEVICES=1,0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python evaluate_transform.py --first-gpu-layers 16 --prefill-chunk-size 1536 \
  --ledger 6 --seed 20261212 --holdout --qa-seed 20261212 --qa-samples 2 \
  --tail-tokens 256 --no-continuation --kvtc-assets assets.pt
```

本機 greedy 上限依題型設定，可用 `--max-new-tokens` 覆寫並檢查達到上限的題數。輸出同時列出忽略大小寫與頭尾空白的全文相等、子字串命中、F1 和台帳逐欄部分分數。官方字串正規化與部分給分細節尚未公開在這份問答中。歷史 manifest 可以依原本保留最後一個 prompt token 的方式 `--decode-only`，續跑新協定須使用同一套題與生成上限。[設定、對照與逐題結果](reports/2026-12-12.md)

重用相同模型、dtype 和 GPU 配置時，可用 `--reference-manifest` 讀取上一輪保存的未壓縮及短版答案。評測以完整題目的雜湊與生成上限核對每筆基準，重新 prefill 並量測這次的候選。只測所指定的 codec 時可加 `--no-scalar`。
