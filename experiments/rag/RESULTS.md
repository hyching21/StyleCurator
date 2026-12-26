# 外部畫作檢索（RAG）處理硬配對：五個版本整理

## 問題設定
StyleGallery 會把內容圖的每個區域（cluster）配對到圖庫裡最相似的風格區域。如果圖庫裡沒有對應的東西（配對分數 < τ = 0.35），區域就會被硬配對到錯誤的來源，例如臉配到天空，結果出現顏色錯誤或結構扭曲。

- **基準**：固定 23 組（`experiments/jobs_rag.txt`）
  - A 類 12 組：硬配對，而且圖庫風格在 WikiArt 有對應。
  - B 類 7 組：硬配對，但風格在 WikiArt 沒有對應（像素、Cyberpunk、刺繡）。
  - C 類 4 組：正常配對的對照組。
- **比較基準**：
  - **原版**：StyleGallery 原本的結果。
  - **fallback**：低分區域改用整體風格損失（`--fb_tau 0.35 --fb_mode global`）。
  - **oracle**：把圖庫刻意拿掉的對應畫放回去，只有 4 組。
- **外部畫庫**：WikiArt 81,444 張，事先建好 CLIP ViT-L/14 和 VGG16 風格統計的索引。

## 五個版本的方法

| 版本 | 檢索 | 加入前處理 | 驗證 | 失敗時 |
|---|---|---|---|---|
| **1. RAG** | 先用 WikiArt 風格標籤篩選，分數 = 0.8·語意 (CLIP 圖片) + 0.2·風格 (CLIP 圖庫平均)，取前 5 | 無 | 把候選畫加進圖庫，重跑配對；該區域改配到候選畫且分數 ≥ τ 才接受 | fallback |
| **2. RAG + 調色** | 同 1 | 候選畫用 Reinhard 色彩轉換，Lab 平均和標準差對齊原圖庫 | 同 1（用調色後的畫） | fallback |
| **3. RAG 先篩風格** | 先用 VGG16 通道統計篩出風格在原圖庫自己範圍內的畫（最多 2000 張），再用文字語意排序（「a painting of a cat」） | 無 | 同 1 | fallback |
| **4. RAG + 調色 + Gram 門檻** | 同 2 | 同 2 | 同 1，再加：調色後的畫，Gram 距離不能超過原圖庫成員離圖庫平均的最遠距離 | fallback |
| **5. fallback + 顏色分離** | 不用 RAG | — | — | 在 fallback 結果上，低分區域保留紋理和明暗細節，顏色改成「物件原色對應到原圖庫色盤（k=12）」，色度不超過圖庫的範圍 |

## 結果（A 類 12 組平均）

| 指標 | 方向 | 原版 | fallback | 1. RAG | 2. +調色 | 3. 先篩風格 | 4. +調色+門檻 | 5. 顏色分離 |
|---|---|---|---|---|---|---|---|---|
| content_lpips | ↓ | 0.529 | 0.519 | 0.500 | 0.500 | 0.514 | **0.481** | 0.503 |
| content_ssim | ↑ | 0.631 | 0.623 | 0.678 | 0.670 | 0.606 | **0.682** | 0.621 |
| reg_lpips | ↓ | 0.524 | 0.501 | 0.500 | 0.499 | **0.475** | 0.479 | 0.488 |
| style_gram | ↓ | 1.10 | **0.93** | 2.07 | 1.63 | 1.68 | 1.48 | 1.18 |
| reg_gram | ↓ | 2.07 | **1.44** | 3.16 | 2.48 | 2.19 | 2.06 | 1.76 |
| palette_dist | ↓ | 14.1 | **11.3** | 22.6 | 12.4 | 15.3 | 12.2 | 15.2 |

reg_src_dist 不列入排名：只要改了顏色或加了新畫，這個指標就會理所當然地提升。B 類的數字見 `outputs/rag/summary_all.md`。

### 排名（6 個指標的平均名次，含原版共 7 個方法，越小越好）

| 排名 | A 類 | 平均名次 | B 類 | 平均名次 |
|---|---|---|---|---|
| 1 | **RAG + 調色 + 門檻** | 2.17 | **fallback** | 3.00 |
| 2 | fallback | 3.33 | RAG + 調色 + 門檻 | 3.50 |
| 3 | fallback + 顏色分離 | 3.83 | 原版 | 3.67 |
| 4 | RAG + 調色 | 3.92 | fallback + 顏色分離 | 4.17 |
| 5 | 原版 | 4.67 | RAG + 調色 | 4.33 |
| 6 | RAG 先篩風格 | 5.00 | RAG / RAG 先篩風格 | 4.67 |
| 7 | RAG | 5.08 | | |

## 各版本的效果

1. **RAG**
   - 語意配對修好了，A05、A04、A02 的臉不再扭曲。
   - 但加入的畫會把畫風整個帶偏：A11 的貓變成平塗紅色，A13 素描圖庫生出彩色的貓。
   - 畫風和色調的三個指標都顯著變差。
2. **RAG + 調色**
   - 色調問題大致解決：palette_dist 從 22.6 降到 12.4。
   - 筆觸和質感仍然被帶偏，例如 A13、A33。
3. **RAG 先篩風格**
   - 選到的畫紋理一致，低分區域的內容保留（reg_lpips）是所有方法裡最好的。
   - 但沒有調色，色調中等；而且被配對的局部區域顏色仍可能跑掉，例如 A35 變成紫貓。
4. **RAG + 調色 + 門檻**
   - 是 RAG 各版本中最平衡的。
   - 內容保留顯著贏 fallback：content_ssim +0.059，p=0.02。
   - reg_gram 回到原版的程度；A13 變成自然的灰色素描。
   - 門檻擋掉了 28/57 張驗證通過的畫，例如 A35、B02、B04，都退回 fallback。
   - 整張圖的畫風（style_gram）仍然 12 組都輸 fallback。
   - 對多樣性高的圖庫，門檻太寬鬆：A33 還是平塗的狗。
5. **fallback + 顏色分離**
   - 不用外部資料。低分區域的畫風（reg_gram 1.76）是 fallback 以外最好的，A30、A26 的臉變乾淨。
   - 但把物件拉回原色會讓整張圖色調離圖庫平均較遠（palette 15.2）。
   - 低分區域如果包含背景，背景也會被拉回照片的顏色（A05）。

## 結論
- **整張圖的畫風一致性**：fallback 仍然最好。但 style_gram 和 palette_dist 衡量的正是 fallback 的整體風格損失直接最佳化的東西，所以對 fallback 有利。
- **整體表現**：RAG + 調色 + 門檻在 A 類綜合排名第一。內容保留顯著贏 fallback，也能修好語意錯誤。純 RAG 的內容保留同樣顯著贏 fallback（content_ssim +0.055，p=0.02），但畫風和色調明顯被帶偏。檢索不到合適的畫時，它本身就會退回 fallback。
- **限制**：
  - WikiArt 沒有的風格（B 類）幫助有限，大多退回 fallback。
  - 整張畫的 Gram 門檻，對多樣的圖庫不夠嚴格。

## 檔案
- 整理表格（全部版本）：`outputs/rag/summary_all.md`（由 `experiments/rag/summary_table.py` 產生）
- 最終比較圖：`outputs/rag/final_A.png`、`outputs/rag/final_B.png`（`experiments/rag/final_sheet.py`）
  - 欄位：content | 圖庫 | 原版 | fallback | RAG+調色+門檻 | 加入的畫 | fallback+顏色分離
- 各版本詳細數據（含成對檢定）：`outputs/rag/{bench, bench_recolor, bench_stylefirst, bench_recolor_gate, bench_colorsep}/rag_table.md`
- 各版本比較圖：`outputs/rag/bench/sheet_{A,B}.png`、`outputs/rag/bench_recolor/compare_{A,B}.png`、`outputs/rag/bench_stylefirst/compare_{A,B}.png`
