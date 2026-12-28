# dm1u · Qwen3-8B KV Cache 壓縮（約 770×）

`dm1u` 把 Qwen3-8B 讀完長文後的 KV Cache 壓成約 1/770，保留全部 token 位置，不修改模型權重，也不讀取問題內容。

| 項目 | 結果 |
|---|---|
| 壓縮倍率 | **771×**（實際 `torch.save` 檔案，1,278 筆） |
| 相對分數（未壓縮模型 = 100） | **101.2**，90% 信賴區間 99.7–102.8 |
| 只計掉分、不計意外加分 | 95.3 |
| 與 AutoCache #1328（官方 71.5×／97.11）比較同樣 754 筆 | **dm1u 100.0，AutoCache 96.3** |
| 官方成績 | **尚未提交，沒有官方分數** |

以上都是我們自己的測試，不能當成官方 Performance。弱點見[限制](#限制)。

## 繳交檔案

| 檔案 | 大小 | SHA-256 |
|---|---:|---|
| [submission/compress.py](submission/compress.py) | 41,034 bytes | `40decd88a6fdbcfa935fa9f2b658063504cd3486a8b84cc2a794ce2439475c23` |
| [submission/assets.pt](submission/assets.pt) | 93,239,049 bytes | `6d55553cfaec7ed7ab1497b975a44a5b31339cc13612083e02821ae114f4aecd` |

兩個檔案要一起使用。下載後可以先執行快速檢查，不需要模型，CPU 約 40 秒：

```bash
python tests/check_submission.py 64
```

它會核對雜湊、檔案大小，並確認另一個程序能還原出相同的結果。

## 方法

```mermaid
flowchart LR
    A["KV Cache<br/>36 層 K/V"] --> B["還原 RoPE<br/>分出 Key 長度"]
    B --> C["36 層合併轉換<br/>74,016 → 2,560 個係數"]
    C --> D["用前面的 token 預測<br/>再查碼本修正"]
    D --> E["格狀量化<br/>只存預測誤差"]
    E --> F["rANS 熵編碼"]
    F --> G["一個 uint8 張量"]
```

| 步驟 | 做法 | 為什麼有用 |
|---|---|---|
| 1. 整理 | 還原 Key 的 RoPE 旋轉，並把每個 head 的 Key 長度分開存；各 head 依敏感度加權 | 不同位置的 Key 變得相似，誤差也優先放在影響小的地方 |
| 2. 降維 | 每個 token 在 36 層的 K 和 V 合成一列，用固定的兩段式 PCA 轉成 2,560 個係數 | 層與層之間重複很多，一起處理比分層處理省很多 |
| 3. 預測 | 用前兩個 token 和一個相似的舊 token 預測目前的係數，再用兩本 8,192 項的碼本修正 | 只需要存「猜錯的部分」；編碼與解碼看到相同的已還原資料，誤差不會一路累積 |
| 4. 量化 | 8 個狀態的 trellis-coded quantization，依失真和位元成本一起選擇 | 同樣大小下誤差比逐一四捨五入小 |
| 5. 熵編碼 | 靜態 rANS | 常見的數值用較少位元，這一步無損 |
| 6. 尾端保護 | 最後 48 個 token 使用較細的精度，並補存第 18–29 層（從 0 起算）的 Value 誤差 | 模型從尾端讀取任務，尾端的誤差影響最大。只看位置，不看內容 |
| 7. 還原 | Value 乘上 1.3 的補償（尾端 48 個不乘） | 粗量化會讓 Value 變小，補償後答案較接近原模型 |

**`assets.pt` 放了什麼：** 轉換矩陣、預測矩陣、碼本、head 權重、平均值、機率表，以及聊天模板開頭 3 個 token 的 K/V（user 和 system 兩種）。`compress()` 會先比對開頭；如果不符，就把開頭原樣存進壓縮檔。前面各項用公開文字和自行產生的通用紀錄統計而來，沒有使用測試題或答案，也沒有訓練或修改 Qwen3 權重。

## 測試結果

相對分數 = 100 ×（壓縮後得分總和 ÷ 未壓縮 BF16 得分總和）。分數可以超過 100，因為有些題目未壓縮模型答錯、壓縮後反而答對。中括號是 90% 信賴區間。

### 測試環境

| | Colab | 本機 |
|---|---|---|
| 平台 | Google Colab Pro | 個人電腦，Windows 11 + WSL2 |
| GPU | **NVIDIA L4 24 GB** × 1 | **NVIDIA GeForce RTX 3060 12 GB** × 1 |
| 筆數 | 956 | 322 |
| PyTorch | 2.11.0+cu130 | 2.11.0+cu128 |
| Transformers | 4.57.6 | 4.57.6 |
| 模型精度 | Qwen3-8B BF16 | Qwen3-8B BF16，部分權重放在 RAM |
| dm1u 相對分數 | 102.1 [100.3, 104.0] | 98.7 [95.9, 101.5] |

兩台機器跑的題目不同，分數差異不代表 GPU 的影響。競賽評分機是 RTX 5090，我們沒有在上面測過。

### 各組結果

「解壓後才問」表示壓縮時只有文件，解壓後才輸入問題；「整段提示」表示問題也在被壓縮的內容裡。

| 測試 | GPU／平台 | 筆數 | 倍率 | dm1u | 只計掉分 | AutoCache（同題） |
|---|---|---:|---:|---:|---:|---:|
| ①a 團隊 GitHub 46 題，解壓後才問 | L4／Colab | 46 | 809× | 97.8 [95.0, 100.2] | 97.0 | 96.0 |
| ①b 團隊 GitHub 30 題，整段提示 | L4／Colab | 30 | 694× | **82.9** [64.7, 102.3] | 76.0 | 74.0 |
| ② Custom Full28，解壓後才問 | RTX 3060／本機 | 28 | 768× | **85.4** [69.5, 100.0] | 84.2 | 81.7 |
| ③ 自建題庫，解壓後才問 | L4／Colab | 335 | 771× | 100.3 [97.4, 103.2] | 95.1 | 98.1 |
| ③ 自建題庫，整段提示 | L4／Colab | 179 | 774× | 102.7 [98.6, 107.0] | 95.3 | 93.3（36 題；dm1u 107.5） |
| ③ 第三批短題，解壓後才問 | RTX 3060／本機 | 147 | 777× | 99.5 [95.8, 103.1] | 96.2 | 95.4 |
| ③ 第三批短題，整段提示 | RTX 3060／本機 | 147 | 780× | 99.5 [95.2, 103.9] | 95.5 | 未測 |
| ③ MRCR 多輪對話 | L4／Colab | 54 | 843× | 115.1 [88.8, 154.0] | 79.4 | 89.6 |
| ④ RULER 保留題（只用一次） | L4／Colab | 312 | 756× | 104.6 [102.0, 107.5] | 97.9 | 104.0（78 題；dm1u 102.3） |
| **全部** | | **1,278** | **771×** | **101.2 [99.7, 102.8]** | **95.3** | **96.3（754 題；dm1u 100.0）** |

- 同一批題目有些用兩種問法各測一次，所以 1,278 是測試筆數，不是不同題目的數量。
- 754 筆同題比較中，dm1u 高 3.7 分 [1.6, 6.0]。
- MRCR 的未壓縮模型只拿到約 30% 的分數，所以相對分數波動很大，不代表 dm1u 比原模型好。
- ③、④ 的計分是我們的重現版本；① 使用團隊原本的題目與計分方式。

### 與歷代繳交版本比較

後三欄都是我們自己的測試，問題在解壓後才輸入，未壓縮模型 = 100。同一欄的所有版本使用完全相同的題目。

| 版本 | 官方倍率 | 官方公開分數 | 36 題 | 140 題 | Custom 28 題 |
|---|---:|---:|---:|---:|---:|
| #79 K3V2 | 5.65× | 99.44 | 100.2 | – | 80.8 |
| #344 B Aggressive | 8.44× | 58.10 | 68.8 | – | – |
| #247 跨層 PCA（對應關係為推定） | 10.37× | 83.64 | 93.3 | – | – |
| #503 聯合 PCA | 11.87× | 96.81 | 92.1 | – | 76.6 |
| #783 KVTC + KVzap | 15.14× | 99.87 | 95.8 | 98.5 | 82.2 |
| #508 G E8（對應關係為推定） | 18.56× | 79.80 | 86.3 | – | – |
| #579 J Aggressive | 29.01× | 21.79 | 34.7 | 39.6 | – |
| V26X | 29.9× | 66.73 | 77.3 | 75.5 | 63.3 |
| U3p | 約 39× | 87.70 | 77.9 | – | 79.4 |
| #1328 AutoCache | 71.5× | 97.11 | 95.1 | 95.8 | 81.7 |
| #1410 AutoCache + Entropy（目前最佳） | 88.5× | 97.11 | – | – | – |
| **dm1u（尚未提交）** | **自測 771×** | **尚無** | **102.0** | **98.0** | **85.4** |

- 36 題和 140 題是自建題庫中的短題，在 Colab L4 測試；Custom 28 題在 RTX 3060 測試。「–」表示沒有測。
- 官方低於 70 分的版本在這些題目上也明顯較低，但官方 95 分以上的版本分不出高低。36 題的誤差約 ±4 到 ±15 分。
- Custom 28 題的高低順序和官方不一致，不適合用來推估官方分數。
- 完整數字與信賴區間在 [results/history.csv](results/history.csv)。

### 依類型與長度

| 分組 | 筆數 | 倍率 | dm1u | 同題數 | dm1u（同題） | AutoCache（同題） |
|---|---:|---:|---:|---:|---:|---:|
| RULER | 862 | 759× | 102.5 [101.1, 104.0] | 448 | 102.1 | 99.0 |
| RULER 以外 | 416 | 795× | 96.7 [92.1, 101.6] | 306 | 94.8 | 89.5 |
| 12,000 token 以上 | 414 | 777× | 99.1 [96.7, 101.5] | 245 | 97.1 | 97.4 |

### 團隊 GitHub 題庫：與過去紀錄對照

過去紀錄來自 [autocache-50-70x.md](https://github.com/sgoina/KV-Cache-Compression/blob/9571503/reports/autocache-50-70x.md)。重測使用同一份 `compress.py` 和同樣的題目。

| 46 題，解壓後才問 | GPU | RULER 34 題 | LongBench 12 題 | 倍率 |
|---|---|---:|---:|---:|
| AutoCache，過去紀錄 | Tesla T4 × 2，模型 FP16 | 98.6 | 80.7 | 71.63× |
| AutoCache，這次重測 | L4 × 1，模型 BF16 | 99.2 | 71.4 | 71.61× |
| **dm1u** | L4 × 1，模型 BF16 | **99.2** | **87.0** | **809×** |

| 30 題，整段提示 | GPU | Ledger 18 題 | LongBench 12 題 | 倍率 |
|---|---|---:|---:|---:|
| AutoCache，這次測試（未找到過去紀錄） | L4 × 1 | 66.1 | 85.7 | 71.7× |
| **dm1u** | L4 × 1 | **90.6** | **71.4** | **694×** |

LongBench 每組只有 12 題，一兩題就會改變結果，不能用來判斷哪個版本較好。

### 速度與記憶體

L4、壓縮與解壓分開執行。每題時間包含 prefill、壓縮、存檔、讀檔、解壓和生成，不含模型載入。

| 測試 | 每題平均 | 最久 | 壓縮最久 | 解壓最久 | GPU 記憶體峰值 |
|---|---:|---:|---:|---:|---:|
| RULER 保留題（312） | 31.4 秒 | 53.9 秒 | 24.7 秒 | 5.1 秒 | 21.5 GiB |
| 長題（259，最長約 22K token） | 36.7 秒 | 53.9 秒 | 24.7 秒 | 5.2 秒 | 21.5 GiB |
| GitHub 題庫（76） | 29.2 秒 | 42.0 秒 | 22.3 秒 | 4.2 秒 | 20.1 GiB |
| MRCR（54） | 56.2 秒 | **86.0 秒** | 22.4 秒 | 4.3 秒 | 20.4 GiB |

競賽限制為每題 60 秒。MRCR 超過是因為答案長達數百個 token，生成時間較久。

## 限制

- **①b 和 ② 低於 95。** 需要逐字精確細節的題目較弱，例如人名、多跳問答和長編號。AutoCache 在這兩組的總分也低於 95。
- **RULER 變數追蹤（vt）** 在保留題只剩未壓縮模型的 67.7%。
- **長文沒有領先 AutoCache。** 12,000 token 以上是 97.1 對 97.4，差距在誤差內。
- **題數少時運氣影響大。** 用我們的結果模擬 30 題（RULER 和其他各半），達到 95 的機會約 79%，最差 10% 的情況約 91.7 分。這是模擬，不是官方預測。
- **規則解讀。** 聊天模板開頭的 K/V 是固定內容，與測試題無關，我們判斷屬於規則允許的通用參數，但沒有向助教確認。

## 資料夾

| 位置 | 內容 |
|---|---|
| [submission/](submission/) | 繳交用的兩個檔案 |
| [tests/check_submission.py](tests/check_submission.py) | 不需模型的快速檢查 |
| [results/summary.csv](results/summary.csv) | 本頁各組數字，含信賴區間和 GPU |
| [results/history.csv](results/history.csv) | 與歷代繳交版本的比較 |
| [results/items.csv](results/items.csv) | 1,278 筆逐題分數，含 GPU、平台、token 數和檔案大小 |
| [results/raw/](results/raw/) | 模型輸出、時間和記憶體的原始紀錄 |
| [results/make_tables.py](results/make_tables.py) | 從原始紀錄重算三個 CSV：`python results/make_tables.py` |
| [research/experiments/r2/LOG.md](research/experiments/r2/LOG.md) | 實驗紀錄（英文），包含失敗和放棄的做法 |
| [research/experiments/r2/](research/experiments/r2/) | 研究程式 |

原始紀錄裡的 `dm1t` 是 `dm1u` 的前一版。提示以 user 訊息開頭時，兩版產生的壓縮檔完全相同，因此這些筆數可以沿用。

### 主要程式

| 用途 | 檔案（位於 `research/experiments/r2/`） |
|---|---|
| 壓縮器本體，與 `submission/compress.py` 相同 | `fcodec.py` |
| 版本演進 | `acodec.py`（v4）→ `bcodec.py`（v6，加入碼本）→ `ecodec.py`（v7，尾端保護）→ `fcodec.py`（v8，開頭檢查） |
| 校準資料、轉換矩陣和碼本 | `fetch_corpora.py`、`calib_docs.py`、`bigcalib.py`、`wcalib.py`、`latfisher.py`、`fisher2.py`、`bbuild.py` |
| 組成最後版本 | `mk_ecodec.py`、`mk_fcodec.py`、`mk_heads.py` |
| 模擬官方流程的評測 | `official_like.py`、`anchor_eval.py` |
| 題庫 | `suite.py`、`suite720.py`、`long_items.py`、`heldout_items.py`、`mrcr_items.py`、`github_items.py` |
| 繳交檔的完整檢查 | `test_ship.py`、`test_heads.py` |

研究程式保留實驗當時的寫法，部分需要未上傳的校準中間檔、題庫或團隊 `benchmark/` 資料夾，不能只靠這個分支從頭重建 `assets.pt`。

用自己的題目測試時，準備 Qwen3-8B 和符合 `official_like.py` 說明格式的 `items.jsonl`：

```bash
cd research/experiments/r2
python official_like.py bf16       /path/to/Qwen3-8B -                   items.jsonl out
python official_like.py compress   /path/to/Qwen3-8B ../../../submission items.jsonl out
python official_like.py decompress /path/to/Qwen3-8B ../../../submission items.jsonl out
python official_like.py table      out
```

## 相關研究

- [AutoCache](https://arxiv.org/abs/2612.03651)：團隊 #1328 的基礎，也是本版的比較對象
- [KV Cache Transform Coding (KVTC)](https://arxiv.org/abs/2511.01815)：轉換、量化加熵編碼的整體架構
- [SnapKV](https://arxiv.org/abs/2404.14469)、[KIVI](https://arxiv.org/abs/2402.02750)：Token 選擇與 K/V 量化的背景
- [Asymmetric Numeral Systems](https://arxiv.org/abs/1311.2540)：rANS 的來源
