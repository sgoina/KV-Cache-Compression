# 70× 全長 xKV 測試

本輪從前一輪文章先填評測的 `647232e` 開出 `feature/full-length-xkv-70x`。對照包是官方 #783 的 `c09e839`，官方 Performance 為 99.87、壓縮率為 15.14×。兩個資料集沿用上一輪的資料列與 prompt 雜湊。 [#783 官方紀錄](kvtc-kvzap-anchors.md#官方評測與發布) · [上一輪文章先填結果](full-length-kvtc-70x.md)

## 實作

- 前四個 sink token 保留原始 BF16 K/V。其餘 Key 先逆轉 RoPE。Key 和 Value 分別拼接四個相鄰層，對當題文章做加權 randomized SVD。每組各有一份共享 token 因子，並用解碼後的重建因子回算最小平方係數。 [xKV](https://proceedings.mlr.press/v306/chang26d.html)
- 共享 token 因子採均勻量化，依實際 DEFLATE 串流大小調整步長。排序使用文章中的 token 歷史，解碼依序列化的排列恢復原順序。重建因子的前 32 個方向採 int8，其餘用帶符號的 Hadamard 旋轉、RMS 和四位元 Lloyd–Max。 [TurboQuant](https://arxiv.org/abs/2504.19874)
- 從各組位元組預算留出容量，為文章裡重建誤差較大的連續區段另存三位元旋轉量化殘差。選擇依據為文章本身與 K/V 殘差。所有位置都有共享因子係數，解壓後回傳完整 BF16 K/V，Key 按原位置套回 RoPE。
- 壓縮目標從 70× 開始。每組的預算包含 sink、兩個因子、殘差索引、統計量與序列化預留空間。解壓器只讀模型設定和壓縮物件。

## 評測

評測只對文章 prefill。問題和回答前綴在解壓後從位置 T 接上，答案首 token 取自問題段最後的 logits。RULER 26 題為主，LongBench QA 6 題為輔，評分規則沿用文章先填評測。 [評測口徑與題目來源](full-length-kvtc-70x.md#評測口徑)

4,096-token 真實 Qwen3 K/V 往返驗證為 **72.4599×**。序列化後由新 codec 還原 36 層完整 BF16，前四個 sink 逐元素一致，所有數值有限。這筆快取用於尺寸與格式驗證。 [尺寸驗證](logs/full-length-xkv-70x-geometry.log)

## 繳交規格與發布

本候選的繳交包是單一 `compress.py`。投影與殘差由當題的文章 K/V 產生，固定量化旋轉由確定性種子初始化。正式投稿 ID、Performance 和可比的加速紀錄待取得。 [候選程式](../submissions/full-length-xkv-70x/compress.py) · [發布規則](../AGENTS.md)
