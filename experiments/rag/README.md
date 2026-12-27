# RAG：替風格庫沒有對應的區域補一張 WikiArt 畫

StyleGallery 會把內容圖分成幾個區域，再替每個區域在風格庫裡找最像的畫。如果某個區域在風格庫裡找不到對應（例如風格庫全是風景，內容圖卻有人臉），配對分數會很低，結果常常失真。

這個方法替這些區域從 WikiArt 找一張「內容相近、風格也接近」的畫補進風格庫：

1. **找低分區域**：配對分數 < 0.35、面積 ≥ 10 % 的區域，**不限區數**。
2. **檢索**：用 CLIP 比對區域裁切和 WikiArt 畫作。分數 = 0.8 × 內容相似度 + 0.2 × 和風格庫的風格相似度；只在同畫派的 WikiArt 畫裡找（例如 Monet 風格庫只找 Impressionism；WikiArt 沒有的類別如 PixelArt 則不限制）。每區取前 5 名。
3. **調色**：把候選畫的顏色（Lab 平均與標準差）調成風格庫的色調。
4. **驗證**：把候選畫加進風格庫重新配對，只有「這個區域真的改配到這張畫，且分數 ≥ 0.35」才接受。
5. **Gram 門檻**：候選畫的 Gram 風格距離不能超過風格庫裡最不像的那張，避免補進風格差太多的畫。風格庫只有 1 張時無法定門檻，一律不補。
6. **生成**：補進的畫**只能給它被找來的那個區域用**，其他區域照原本的風格庫配對。仍然找不到畫的區域改用 global style loss（fallback）。

## 準備（只需做一次）

WikiArt 約 81,000 張，下載縮圖後約 4 到 5 GB。**授權不明，不要放進 repo**（`data/` 已在 `.gitignore`）。

```bash
# 1. 下載 WikiArt（HF huggan/wikiart，可中斷後重跑接續）→ data/wikiart/images/、meta.csv
python experiments/rag/download_wikiart.py --out data/wikiart

# 2. CLIP ViT-L/14 索引（約 2 到 3 GB GPU 記憶體）→ data/wikiart/clip_L14.npy
CUDA_VISIBLE_DEVICES=0 python experiments/rag/build_index.py --wikiart data/wikiart
```

WikiArt 放在別處時，設定 `WIKIART_DIR=/path/to/wikiart` 即可，所有腳本都會讀這個變數。

`build_style_index.py`（VGG 風格索引）只有 `retrieve.py --order style_first` 這個實驗選項需要，最終方法用不到。

## 執行最終方法

一行一組：`<名稱> <內容圖> <風格圖或 glob ...>`，例如 `my_jobs.txt`：

```
dog_monet    content/rag/walking_dog.png  style/Monet/Monet001.png style/Monet/Monet003.png style/Monet/Monet006.png
c0005_EX     content/0005.png             style/Expressionism/*.png
```

```bash
# 最後的數字是 GPU 編號，可給多張平行跑；加 BASE=1 會同時跑原版當對照
BASE=1 bash experiments/run_rag.sh my_jobs.txt outputs/my_rag 0 1
```

已完成的步驟會跳過，中斷後用同一行指令重跑即可接續。每組約 2 到 5 分鐘（找畫 1.5 到 3 分鐘，生成 1 到 2 分鐘）。

### 輸出（`outputs/my_rag/`）

| 位置 | 內容 |
|---|---|
| `rag/<名稱>/result.png` | **最終結果** |
| `rag/<名稱>/matches.json` | 每個區域最後配到哪張畫、分數多少、是否走 fallback |
| `base/<名稱>/result.png` | 原版 StyleGallery（只有 `BASE=1` 時才有） |
| `scan/<名稱>/` | 原版的分群和配對（`clusters.npy`、`matches.json`、`match_vis.png`） |
| `ret/<名稱>/<名稱>/retrieval.png` | 每個低分區域的裁切和前 5 名候選畫 |
| `ret/<名稱>/<名稱>/gated.json` | 候選、驗證分數、Gram 門檻，以及每區最後採用的畫 |
| `ret/<名稱>/<名稱>/recolored/` | 調色後的候選畫 |
| `jobs_rag10.txt` | 有補畫的組合：風格庫 + 補進的畫 |

沒有任何區域低於 0.35 的組合不會補畫，結果和原版相同；有低分區域但沒有畫通過檢查的組合，結果等於 fallback。

### 分步驟執行

`run_rag.sh` 依序做下面四步，也可以自己單獨跑：

```bash
# 1. 只做分群和配對
EXTRA_ARGS="--match_only" bash experiments/run_jobs.sh 0 my_jobs.txt outputs/my_rag/scan
# 2. 檢索 + 調色 + 驗證
CUDA_VISIBLE_DEVICES=0 python experiments/rag/retrieve.py --jobs my_jobs.txt --scan outputs/my_rag/scan \
  --out outputs/my_rag/ret/all --verify --recolor
# 3. Gram 門檻，寫出 outputs/my_rag/jobs_rag10.txt（rag10 = 面積 ≥ 10 %、不限區數）
CUDA_VISIBLE_DEVICES=0 python experiments/rag/gate_jobs.py outputs/my_rag
# 4. 生成：--rag_dir 讓每張補進的畫只給它的區域用；其餘低分區域走 fallback
EXTRA_ARGS="--fb_tau 0.35 --fb_mode global --rag_dir outputs/my_rag/ret" \
  bash experiments/run_jobs.sh 0 outputs/my_rag/jobs_rag10.txt outputs/my_rag/rag
# 4b. 沒補到畫的組合：同樣參數跑原本的 job 檔（上一步已完成的會跳過，所以順序不能反）
EXTRA_ARGS="--fb_tau 0.35 --fb_mode global --rag_dir outputs/my_rag/ret" \
  bash experiments/run_jobs.sh 0 my_jobs.txt outputs/my_rag/rag
```

## 主要參數（`retrieve.py`）

| 參數 | 預設 | 說明 |
|---|---|---|
| `--tau` | 0.35 | 配對分數低於這個值的區域才找畫 |
| `--min_area` | 0.10 | 區域面積至少佔整張圖的比例 |
| `--max_clusters` | 0（不限） | 最多替幾個區域找畫；舊版實驗用 2 |
| `--alpha` | 0.8 | 內容相似度的權重，其餘是風格相似度 |
| `--k` | 5 | 每個區域驗證幾張候選 |
| `--no_style_filter` | 關 | 不限制畫派 |

## 檔案

| 檔案 | 用途 |
|---|---|
| `../run_rag.sh` | 一鍵執行最終方法 |
| `download_wikiart.py`、`build_index.py` | 下載 WikiArt、建 CLIP 索引 |
| `retrieve.py` | 找低分區域、檢索、調色、驗證 |
| `gram_gate.py`、`gate_jobs.py` | Gram 門檻與生成用的 job 檔 |
| `../fallback_pipeline.py`、`../run_match_test.py` | 生成：fallback 與「補進的畫只給對應區域」（`--rag_dir` / `--added_for`） |
| `style_metrics.py` | Style Score、Block Gram、CSD 指標 |
| `eval_rag.py`、`summary_table.py`、`final_sheet.py` | 實驗評估、總表與對照圖（讀本機 `outputs/` 下的實驗結果） |
| `eval40.py`、`final_eval.py` | 40 個困難案例的評估（需要另外準備 `outputs/` 下的案例清單與實驗結果） |
| `color_sep.py` | `RESULTS.md` 方法 5：fallback + 顏色分離 |
| `RESULTS.md` | 實驗紀錄 |

`../jobs_rag.txt` 是實驗用的 23 組（A：WikiArt 有對應畫派；B：沒有；O：對照組），其中 A01、A02、A26 需要自備人像照，在檔案中已註解，`../jobs_rag_candidates.txt` 是挑選前的候選組合。
