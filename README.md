# Qwen3-8B KV Cache 壓縮黑客松

`compress.py` 實作競賽的 `KVCompressor`，預設使用 3-bit Key 和 2-bit Value，保留首尾及高注意力位置的 BF16 資料。注意力評估按 query head 分批、Key 直接依分組量化，2-bit packing 使用 `uint8` 暫存，以降低壓縮顯存峰值。解壓會還原每一層原始長度的 BF16 cache，供 greedy decode 使用。

## 競賽規格

- 輸入為 4k–16k tokens。Qwen3-8B 有 36 層，每層 K/V 的形狀各為 `[1, 8, L, 128]`，輸入 dtype 為 BF16。
- 壓縮與解壓各自在獨立程序執行。壓縮率是全體原始 BF16 cache 的位元組總數除以 `torch.save` 序列化後的位元組總數。
- PDF 所列排名門檻為 Performance 95，通過門檻後依壓縮率排序。官方 RTX 5090 的單筆時限為 60 秒，涵蓋 prefill、壓縮、序列化、解壓及生成。
- 此版本在競賽網站上傳 `compress.py` 即可。檔案只使用 PyTorch，解壓依賴序列化資料及從模型設定建立的固定參數。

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

## 驗證壓縮和解壓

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

多卡時使用 Accelerate 分配模型層。`--gpu-memory` 限制每張可見 GPU 的權重預算，單卡也可搭配 `--cpu-memory` 使用 CPU offload。`--prefill-chunk-size` 預設為 4096 tokens，設為 0 可執行整段 prefill。Tesla T4 的省記憶體 SDPA 路徑使用 FP16 模型，由 benchmark 將 KV 和 query 轉為 BF16 後交給壓縮器。`--model-dtype bf16` 可在支援原生 BF16 的 GPU 固定以 BF16 驗證。

`--bits K V` 可重複指定，以同一份 prefill cache 比較位寬。壓縮程序結束後，新程序重新載入模型與序列化資料，再執行 greedy decode。上例約需 10 GB 暫存空間，可用 `TMPDIR` 指定目錄。測試使用自製的長文本查找題、`enable_thinking=False`，並記錄實際壓縮率、逐階段耗時、顯存峰值、正確題數及與未壓縮版本完全一致的 token 序列數。

競賽 Performance 與 60 秒限制由主辦方評定。本機測試數據見 [雙 T4 開發報告](reports/2026-12-10-dual-t4.md) 與 [RTX 3060 初版開發報告](reports/2026-12-11.md)。
