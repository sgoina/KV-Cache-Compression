# Qwen3-8B KV Cache 壓縮黑客松

`compress.py` 實作競賽的 `KVCompressor`，預設使用 3-bit Key 和 2-bit Value，保留首尾及高注意力位置的 BF16 資料。解壓會還原每一層原始長度的 BF16 cache，供 greedy decode 使用。`benchmark.py` 可測跨程序還原、實際序列化大小，以及 Qwen3-8B 壓縮前後的答案。

## 競賽規格

- 輸入為 4k–16k tokens。Qwen3-8B 有 36 層，每層 K/V 的形狀各為 `[1, 8, L, 128]`，輸入 dtype 為 BF16。
- 壓縮與解壓各自在獨立程序執行。壓縮率是全體原始 BF16 cache 的位元組總數除以 `torch.save` 序列化後的位元組總數。
- PDF 所列排名門檻為 Performance 95，通過門檻後依壓縮率排序。官方 RTX 5090 的單筆時限為 60 秒，涵蓋 prefill、壓縮、序列化、解壓及生成。
- 此版本在競賽網站上傳 `compress.py` 即可。檔案只使用 PyTorch，解壓依賴序列化資料及從模型設定建立的固定參數。

## 安裝環境

使用具備 NVIDIA GPU 的 Linux x86-64 或 WSL2 Ubuntu 24.04。在 Windows 初次安裝 WSL2 時，於 PowerShell 執行 `wsl --install -d Ubuntu-24.04`，完成 Ubuntu 帳號設定後用 `wsl -d Ubuntu-24.04` 進入 Ubuntu。安裝支援 CUDA 12.8 的 NVIDIA 驅動後，用 `nvidia-smi` 確認 Linux 可看到 GPU。PyTorch wheel 已包含所需的 CUDA runtime。[NVIDIA 的 WSL CUDA 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

以下命令在 Linux 或 WSL 的 Bash 執行。`KV_LOCAL_DIR` 用於虛擬環境、下載快取和模型權重。模型約 16.4 GB。若 WSL 的系統碟空間較小，可先執行 `export KV_LOCAL_DIR=/mnt/d/KV-Cache-Compression-local` 以使用 D 槽。

```bash
git clone https://github.com/sgoina/KV-Cache-Compression.git
cd KV-Cache-Compression

export KV_LOCAL_DIR="${KV_LOCAL_DIR:-$HOME/.local/share/kv-cache-compression}"
export UV_CACHE_DIR="$KV_LOCAL_DIR/uv-cache"
export UV_PYTHON_INSTALL_DIR="$KV_LOCAL_DIR/python"
export UV_LINK_MODE=copy
export TMPDIR="$KV_LOCAL_DIR/tmp"
mkdir -p "$TMPDIR"

curl -fsSL https://astral.sh/uv/0.13.14/install.sh -o "$TMPDIR/uv-install.sh"
UV_UNMANAGED_INSTALL="$KV_LOCAL_DIR/bin" sh "$TMPDIR/uv-install.sh"
export PATH="$KV_LOCAL_DIR/bin:$PATH"

uv python install 3.13.5
uv venv --python 3.13.5 "$KV_LOCAL_DIR/.venv"
source "$KV_LOCAL_DIR/.venv/bin/activate"

uv pip install --index https://download.pytorch.org/whl/cu128 \
  'torch==2.11.0+cu128' 'triton==3.6.0'
uv pip install 'transformers==4.57.6' 'tokenizers==0.22.2' 'safetensors==0.8.0' \
  'accelerate==1.16.0' 'huggingface-hub==0.36.2' 'numpy==2.5.5'
uv pip check
python -c 'import sys, torch; print(sys.version); print(torch.__version__, torch.version.cuda); assert torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())'
```

套件版本對照競賽 PDF。[uv 安裝說明](https://docs.astral.sh/uv/getting-started/installation/)

## 驗證壓縮和解壓

使用 36 層競賽形狀的合成 BF16 cache，實測 4096、8193 和 16384 tokens 的 `torch.save` 檔案大小，並在新的程序載入及解壓。8193 tokens 會測到 K 量化分組的尾端不足一組時的路徑。

```bash
python benchmark.py
```

## 用 Qwen3-8B 比較答案

先下載官方權重到本機。下載完成後，模型驗證只讀本機檔案。[Qwen3-8B 固定版本](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

```bash
export HF_HOME="$KV_LOCAL_DIR/hf-cache"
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

python benchmark.py --model "$KV_LOCAL_DIR/Qwen3-8B"
```

本機 RTX 3060 有 12 GB VRAM，使用 Accelerate 將部分 BF16 權重卸載至 CPU。以下命令重現本機已完成的 4096 和 8193 tokens 測試。16384 tokens 的 BF16 baseline 在本機載入輸出層時遇到 CUDA 記憶體不足。

```bash
python benchmark.py --model "$KV_LOCAL_DIR/Qwen3-8B" --gpu-memory 4GiB --cpu-memory 14GiB \
  --lengths 4096 8193 --bits 2 2 --bits 3 2 --bits 3 3 --bits 4 3
```

`--bits K V` 可重複指定，以同一份 prefill cache 比較位寬。模型驗證使用自行生成的長文本查找題，採 `enable_thinking=False` 和 greedy decode，並記錄答案正確數及與 BF16 baseline 的 token 一致數。競賽 Performance 與 60 秒限制由主辦方環境評定。

實作取捨及第一輪數據見[中文開發報告](reports/2026-12-11.md)。
