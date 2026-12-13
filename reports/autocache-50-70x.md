# 全長 AutoCache 的 50× 與 70× 對照

本輪同時追蹤 RULER 與 LongBench，主對照使用官方提交 **#783** 的 `c09e839` 套件。#783 的官方壓縮率為 15.14×，Performance 為 99.87。上一輪 103.80× 的 DCKV 與 AutoCache 候選在同一組 46 題的 RULER 相對分數為 80.29，LongBench F1 為 5.89。 [#783 官方紀錄](kvtc-kvzap-anchors.md#官方評測與發布) · [上一輪評測](dckv-autocache-100x.md)

## 實作

1. 逐層保留前四個 BF16 sink，依原位置逆轉 Key 的 RoPE。逐位置記錄量化後的 Key 對數範數，再中心化 Key 與 Value。每六層將兩者放進同一個投影。依公開文本續寫的模型輸出敏感度調整各 head 的尺度。 [AutoCache 附錄 A.1–A.2](https://arxiv.org/html/2612.03651v1#A1)
2. 從六段公開文本與三段獨立生成的記錄擬合共享的固定 PCA 字典。六組各取 26,606 列校準資料，保留 1,280 個方向。以當篇文件的係數找到更早的相似列，在同一位元組預算內選擇量化步長和預測模式。預測差值是對已量化符號做可逆差分，各區段可獨立解壓。 [AutoCache 附錄 A.3](https://arxiv.org/html/2612.03651v1#A3) · [校準日誌](logs/autocache-50-70x-calibration.log)
3. 校正各 head 的重建能量與平均值，再將剩餘位元組用在重建誤差較大的 head 區段。補償用均勻量化與熵編碼保存。解壓使用 payload、固定資產與模型設定，依原位置還原 `L = T` 的 BF16 K/V。問題從位置 T 接續。 [AutoCache 附錄 A.4](https://arxiv.org/html/2612.03651v1#A4)

## 評測方式

開發選參使用與驗證兩批雜湊互異的 RULER 與 LongBench 題。完整主測採用先前的 26 道 RULER 和 6 道 LongBench，獨立複驗採用另外 8 道 RULER 和 6 道 LongBench。各版共用文件 prefill。壓縮程序退出後，新程序從實際 `torch.save` 檔案還原，之後才接上問題。測試用雙 Tesla T4，Qwen3-8B FP16 層切為 18／18，prefill 分塊 1,536 tokens，壓縮輸入與解壓輸出為 BF16。

壓縮率用原始 BF16 K/V 的位元組總和除以實際 payload 的位元組總和。RULER 相對分數以同批未壓縮 BF16 作答為 100。LongBench 使用 F1。兩個評分分開比較。端到端時間包含共用 prefill、壓縮、儲存、讀取、解壓與生成，平均排除首題暖機。 [競賽規格](http://edgeai.hackathon.cs.nycu.edu.tw/#docs) · [題目及評分方式](full-length-kvtc-70x.md#評測口徑)

## 開發選參

第一批使用 8 道 RULER 和 6 道 LongBench，比較固定字典與字典線性組合。線性組合版逐組比較相同位元組預算下的重建誤差，再選擇固定字典或該文件估計的基底。 [開發樣本與回放](logs/autocache-50-70x-development.log)

| 配置 | RULER 原始分數 | LongBench F1 | 最長端到端 |
| --- | ---: | ---: | ---: |
| #783 | 86.25 | 33.21 | 21.722 秒 |
| 50× 固定字典，DEFLATE | 87.50 | 28.85 | 48.980 秒 |
| 70× 固定字典，DEFLATE | 87.50 | 29.14 | 38.898 秒 |
| 70× 字典可混合，DEFLATE | 86.25 | 29.73 | 53.002 秒 |

把同一題的量化係數改用 rANS 編碼，小批 RULER 與 LongBench 的係數串流分別少用 11.27%–13.52% 與 10.67%–13.12% 的位元組。接著在相同預算內重新選擇量化步長，測量作答差異。 [係數熵編碼比較](logs/autocache-50-70x-entropy.log)

追加回放涵蓋第一批中的 5 道 RULER 和 4 道 LongBench。每個預算以 RULER 與 LongBench 各自對 #783 的分數比例較低者決定排序。

| 配置 | 9 題壓縮率 | RULER 原始分數 | LongBench F1 |
| --- | ---: | ---: | ---: |
| #783 | 14.89× | 98.00 | 36.35 |
| 50× 固定字典，DEFLATE | 51.14× | 100.00 | 29.09 |
| **50× 固定字典，rANS** | **51.10×** | **98.00** | **37.40** |
| 70× 固定字典，DEFLATE | 71.51× | 100.00 | 27.35 |
| 70× 固定字典，rANS | 71.46× | 100.00 | 28.83 |
| **70× 字典可混合，DEFLATE** | **71.51×** | **98.00** | **36.39** |

完整回放採用表中兩個選定配置。不同 GPU 上的層組並行壓縮，再依原層序封包。

## 同批主測

| 配置 | 32 題壓縮率 | RULER 原始分數 | RULER 相對分數 | LongBench F1 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 1.00× | 87.31 | 100.00 | 32.38 |
| #783 | 15.20× | 86.92 | 99.56 | 30.90 |
| AutoCache 50× | **51.21×** | 85.64 | **98.09** | **21.99** |
| AutoCache 70× | **71.66×** | 85.64 | **98.09** | **25.11** |

32 題的題目、答案與生成上限雜湊均與上一輪一致。BF16 評分、首 token 和生成文字也全部一致。兩版在 16 道檢索都得 100，與 #783 同分。RULER 的分差來自一道長篇詞頻題，兩版找到三個答案中的兩個。 [逐題結果](data/autocache-50-70x.jsonl) · [主測日誌](logs/autocache-50-70x-benchmark.log)

在一道 TriviaQA 中，50× 的回答包含正確的 River Trent，也包含其餘敘述，整段回答的 F1 為 9.52。70× 與 #783 都給出簡短答案，F1 為 66.67。50× 在該批 HotpotQA 得 22.22，較接近 #783 的 23.53。兩個預算在這批自然問答的失分題不同。

## 獨立複驗

| 配置 | 14 題壓縮率 | RULER 相對分數 | LongBench F1 | 平均端到端 | 最長端到端 |
| --- | ---: | ---: | ---: | ---: | ---: |
| #783 | 15.12× | 87.50 | 32.24 | 14.748 秒 | 28.289 秒 |
| AutoCache 50× | **51.14×** | **100.00** | **32.93** | 25.737 秒 | 48.648 秒 |
| AutoCache 70× | **71.56×** | **100.00** | **31.97** | 24.002 秒 | 49.161 秒 |

複驗題目的雜湊均與主測不同，且與上一輪複驗清單完全一致。BF16 評分、首 token 和生成文字均一致。兩版答對 8 道 RULER，其中一道長篇問答是 #783 漏答的題目。兩批合計的 22 道檢索，三版均得滿分。 [複驗逐題結果](data/autocache-50-70x-heldout.jsonl) · [複驗日誌](logs/autocache-50-70x-heldout.log)

| 配置 | 46 題壓縮率 | 34 題 RULER 相對分數 | 12 題 LongBench F1 | LongBench 對 #783 |
| --- | ---: | ---: | ---: | ---: |
| #783 | 15.18× | 96.42 | 31.57 | 100.00% |
| AutoCache 50× | **51.19×** | **98.59** | **27.46** | 86.98% |
| AutoCache 70× | **71.63×** | **98.59** | **28.54** | 90.41% |

兩版的合計 RULER 都高於 #783，LongBench 仍有差距。70× 的合計 LongBench 比 #783 少 3.03 分，較前一輪 103.80× 候選增加 22.65 分。 [合計結果](logs/autocache-50-70x-pooled.log)

## 位置與時間

| 主測配置 | 平均壓縮＋解壓 | 平均儲存＋載入 | 平均端到端 | 最長端到端 | 超過 60 秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| #783 | 0.508 秒 | 0.420 秒 | 15.082 秒 | 30.601 秒 | 0／32 |
| AutoCache 50× | 12.710 秒 | 0.116 秒 | 27.499 秒 | 50.199 秒 | 0／32 |
| AutoCache 70× | 11.978 秒 | 0.096 秒 | 26.679 秒 | 47.593 秒 | 0／32 |

46 道實際模型回放均還原全部文件位置，兩版超過 60 秒的題數都是 0／46。合計平均端到端時間為 26.978 秒和 25.888 秒，#783 為 14.983 秒。平均各排除兩批首題。29 項單元測試通過，涵蓋預測符號往返、rANS 尾端、RoPE 位置與 BF16 sink。雙卡合成樣本的並行編碼和逐組編碼產生相同的 payload。

在單張 Tesla T4 上，獨立解壓程序只用模型設定初始化。三種長度、兩個預算都還原 36 層完整 BF16 cache，四個 sink 的逐元素雜湊均與原值一致。 [位置及格式日誌](logs/autocache-50-70x-validation.log)

| Tokens | 50× 實測壓縮率 | 50× 獨立解壓 | 70× 實測壓縮率 | 70× 獨立解壓 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 51.02× | 2.280 秒 | 71.35× | 0.613 秒 |
| 8,193 | 51.07× | 3.276 秒 | 71.42× | 0.810 秒 |
| 16,384 | 51.09× | 5.165 秒 | 71.50× | 1.557 秒 |

## 重跑與繳交

每個預算以同一份固定資產搭配一份獨立的 `compress.py`。下列命令輸出兩個可單獨使用的套件。

```sh
auto_work=$(mktemp -d)
.venv/bin/python package_autocache.py 50 "$auto_work/autocache-50x"
.venv/bin/python package_autocache.py 70 "$auto_work/autocache-70x"
```

| 匯出的檔案 | 位元組 | SHA-256 |
| --- | ---: | --- |
| 50× `compress.py` | 27,390 | `0f4ccbb422e8c2dc07b39d8ba834defd167bbf09e5e21637a02361567dacc9ae` |
| 70× `compress.py` | 27,396 | `380cd0548a53168176ff8c83e1b00ea032ac017a1bac86c14cd564dfbb7be3b9` |
| 共用 `assets.pt` | 94,393,385 | `1411c1007dd65c8d0d25024a8c2fa1fa8b1c24a548aef3c6e952f385b8cff15e` |

成果保存在本機分支 `feature/autocache-50-70x`。新候選的官方投稿 ID、Performance 和官方耗時待取得。

完整對照會保留逐題 JSONL、詳細日誌與序列化 payload 在指定工作目錄。

```sh
CUDA_VISIBLE_DEVICES=0,1 sh benchmark_autocache.sh "$auto_work" Qwen3-8B
```

可用公開校準資料重新擬合固定字典和敏感度。

```sh
CUDA_VISIBLE_DEVICES=0,1 PYTORCH_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python calibrate_autocache.py --data "$auto_work/calibration" \
    --output "$auto_work/rebuilt-assets.pt"
```
