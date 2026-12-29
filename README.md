# StyleGallery：硬配對分析、低信心 Fallback、RAG、Generator、語意分群與 Painterly Harmonization

本 repo 基於 [iiiiiiiword/StyleGallery](https://github.com/iiiiiiiword/StyleGallery)（CVPR 2026，MIT License）修改。
原作者的說明保留在 [docs/README_upstream.md](docs/README_upstream.md)。

我們在原方法上做了這些事：

1. **分析弱點**：原方法對每個 content 區域都取相似度最高的 style 區域（argmax，沒有門檻）。當 gallery 裡沒有對應語意時，區域會被「硬配」到錯的地方。
2. **低信心 fallback**：相似度 < τ（0.35）的區域，改用整個 gallery 的 global style loss（`global`），或降低風格強度（`weak`）。
3. **物件區域 content 權重**（`--c_ratio_obj`）：mask 內外使用不同的 content loss 權重。
4. **應用：painterly harmonization**：把去背物件貼進名畫，讓物件畫風融入畫作，背景保持原畫。
5. **RAG**：替風格庫沒有對應的區域，從 WikiArt 檢索一張畫補進來。見 [experiments/rag/README.md](experiments/rag/README.md)。
6. **Reference Generator**：替沒有對應的區域，用 SDXL 生成一張同風格的參考圖。見 [generator/README.md](generator/README.md)。
7. **語意分群**（預設關閉）：配對前用 Qwen3-VL、Grounding DINO 和 SAM 修正 content 的分群，另有固定詞表版可供比較。見 [clustering/README.md](clustering/README.md)。

---

## 1. 環境安裝

在以下環境測試過：Ubuntu、CUDA 12.4、Python 3.10、PyTorch 2.6.0，以及 RTX 3090 / 4090。

```bash
conda create -n StyleGallery python=3.10
conda activate StyleGallery
pip install -r requirements_min.txt
```

- **`requirements_min.txt`**：從原本的 `requirements.txt` 拿掉了程式沒有用到、又難以安裝的套件（basicsr、gfpgan、realesrgan、facexlib、txt2panoimg、piq、decord、hydra-core、pyrallis、py360convert、scikit-image），並加入評估用的 `lpips`。
  - 其中 scikit-image 需要 numpy ≥ 1.24，會和 numpy==1.23.5 衝突。
- (optional) **home 磁碟空間不夠時**：先把暫存和快取目錄指到大硬碟，再執行 pip。

  ```bash
  export TMPDIR=/big_disk/tmp PIP_CACHE_DIR=/big_disk/pip_cache HF_HOME=/big_disk/hf-cache TORCH_HOME=/big_disk/torch_cache
  ```

### 下載模型權重（約 7GB）

在 repo 根目錄執行（`hf` 指令隨 `huggingface_hub` 一起安裝）：

```bash
# 1. Stable Diffusion 1.5（diffusers 格式，排除 .ckpt / fp16 / non-ema 等用不到的大檔）
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 --local-dir pretrained_models/runwayml_stable-diffusion-v1-5 \
  --exclude "*.ckpt" "v1-5-*" "*.bin" "*fp16*" "*non_ema*"

# 2. DINOv2-base
hf download facebook/dinov2-base --local-dir pretrained_models/facebook/dinov2-base

# 3. Depth-Anything V2：程式碼（pipeline 會 import）+ ViT-L 權重
git clone https://github.com/DepthAnything/Depth-Anything-V2 pretrained_models/dpv2
hf download depth-anything/Depth-Anything-V2-Large depth_anything_v2_vitl.pth --local-dir pretrained_models/dpv2/ckpts
```

完成後的結構：

```
pretrained_models/
├── runwayml_stable-diffusion-v1-5/   # unet/ vae/ text_encoder/ tokenizer/ scheduler/ ...
├── facebook/dinov2-base/
└── dpv2/
    ├── depth_anything_v2/
    └── ckpts/depth_anything_v2_vitl.pth
```

- 原本的 `runwayml/stable-diffusion-v1-5` 已從 Hugging Face 下架，上面用的是官方鏡像 `stable-diffusion-v1-5/stable-diffusion-v1-5`。資料夾名稱維持 `runwayml_stable-diffusion-v1-5`，因為程式碼寫死這個路徑。

- **RAG、Generator、語意分群**：需要另外下載資料或模型，步驟在各自的 README。只用原方法、fallback 或 harmonization 時不需要。
- **LPIPS / VGG16**：評估腳本第一次執行時，會自動下載到 `$TORCH_HOME`。
- **前處理快取**：pipeline 的前處理結果（DDIM inversion、分群）會存在圖檔旁邊的 `processed_data/`，下次自動重用。這些也不在 repo 內。

---

## 2. 快速使用

```bash
# 原方法：一張 content + 一組 style
CUDA_VISIBLE_DEVICES=0 python experiments/run_match_test.py \
  --content_image content/a.png --style_images style/Monet/*.png --output_folder outputs/my_run

# 加上 fallback（相似度 < 0.35 的區域改用 global style）
CUDA_VISIBLE_DEVICES=0 python experiments/run_match_test.py \
  --content_image content/a.png --style_images style/Monet/*.png --output_folder outputs/my_run_fb \
  --fb_tau 0.35 --fb_mode global

# Gradio 介面（已修正多執行緒同時使用 GPU 造成的 "lazy wrapper" 錯誤）
python app.py
```

`run_match_test.py` 的輸出：

| 檔案 | 內容 |
|---|---|
| `result.png` | 風格化結果 |
| `matches.json` | 每個 content cluster 配到哪張 style 圖、哪個 cluster、相似度多少、是否觸發 fallback |
| `match_vis.png` | 配對視覺化 |
| `args.json` | 這次執行的參數 |

主要參數：

| 參數 | 說明 |
|---|---|
| `--c_ratio` | content loss 權重（原方法預設 0.26）。越大越像原圖，越小風格越重 |
| `--fb_tau` / `--fb_mode {global,weak}` / `--fb_weight` | fallback 的門檻、模式，以及 weak 模式的風格權重。不給 `--fb_tau` 等於原方法 |
| `--content_mask_path` | 512×512 彩色 mask。黑色 = 交給自動分群，其他每種顏色各自成為一個 cluster |
| `--c_ratio_obj` | mask 內（非黑色區域）的 content 權重，mask 外使用 `--c_ratio` |
| `--refresh_cache` | 刪掉 content 的前處理快取後重算。換 mask 時必須加，否則會沿用舊的分群 |
| `--match_only` | 只做分群和配對，不跑風格轉換 |

### RAG、Generator 與語意分群

先依各自的 README 下載資料和模型，再從 repo 根目錄執行：

```bash
# RAG：my_jobs.txt 每行是「名稱 content style...」，最後的 0 是 GPU 編號
bash experiments/run_rag.sh my_jobs.txt outputs/my_rag 0

# Reference Generator
CUDA_VISIBLE_DEVICES=0 python -m generator.run \
  --content_image content/0001.png --style_images style/Cyberpunk/Cyberpunk00[1-5].png \
  --output_folder outputs/generator/cat_cyberpunk
```

語意分群是開關，不是獨立的流程：在指令前加上 `SEMANTIC_CLUSTERING=1`（VLM 版）或 `SEMANTIC_CLUSTERING=fixed`（固定詞表版），就能搭配原方法、fallback、RAG 或 Generator。
切換開關時請換一個輸出資料夾，否則批次腳本會跳過已完成的結果。

RAG 和 Generator 是兩種各自獨立的補參考圖方法，目前沒有同時使用兩者的流程。

### 復現各實驗

先 `conda activate` 環境（`.sh` 腳本會使用目前的 `python`，也可以用 `PY=/path/to/python bash ...` 指定）。以下的 `0` 都是 GPU 編號。結果寫到 `outputs/` 下，已跑過的 run 會自動跳過。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# (1) 硬配對：PixelArt（content 0004/0005 × PA001/PA004/PA009/全部）→ outputs/match_test/
bash experiments/run_match_test.sh 0 0004 0005

# (2) 硬配對：中國風、抽象畫配建築和人物 → outputs/match_test/
bash experiments/run_jobs.sh 0 experiments/jobs_cn_ab.txt outputs/match_test

# (3) 線稿上色（c_ratio 0.26 與 0.15）→ outputs/lineart/
bash experiments/run_jobs.sh 0 experiments/jobs_lineart.txt outputs/lineart
EXTRA_ARGS="--c_ratio 0.15" NAME_SUFFIX=_c0.15 bash experiments/run_jobs.sh 0 experiments/jobs_lineart.txt outputs/lineart

# (4) 人像照轉 OilPainting / LineDrawing → outputs/model/（需自備人像照，見下方說明）
bash experiments/run_jobs.sh 0 experiments/jobs_model.txt outputs/model

# (5) Fallback：每個 case 跑 base / global / weak → outputs/fallback/，然後評估
bash experiments/run_fallback.sh 0 .
python experiments/eval_fallback.py                  # → outputs/fallback/metrics.csv 和成對差異
python experiments/score_distribution.py             # 需要先跑完 (1)(2)(5)；→ 分數分布圖、AUROC
python experiments/vis_fallback.py outputs/fallback/gB_c0010_AB_nomatch   # 單一 case 的詳細對照圖

# (6) Painterly harmonization（15 組，合成圖已放在 content/harmony/）→ outputs/harmony/
bash experiments/run_harmony_all.sh 0
python experiments/eval_harmony.py                   # → harmony_metrics.csv、每組的 <name>_variants.png
python experiments/harmony_table.py                  # → harmony_table.md
python experiments/harmony_overview.py               # → overview.png（全部 15 組）
```

- job 檔中以 `#-` 開頭的行需要 `model.jpg`、`model_2.jpg` 或 `ania.jpg`。這三張圖的授權未確認，所以不放在 repo；沒有自備圖片時，重跑的組數會比第 4 節的結果少。
- 單跑一組 harmonization：`bash experiments/run_harmony_all.sh 0 chicken_MO011`（第二個參數是名稱的 regex）。
- 自己做新的合成圖：

  ```bash
  python experiments/whitebg_to_alpha.py content/my_photo.png objects/my_obj.png   # 白底照片 → 去背（已經去背可省略）
  python experiments/make_composite.py --object objects/my_obj.png --background style/Monet/Monet011.png \
    --name my_obj_MO011 --scale 0.3 --x 0.4 --y 0.78
  bash experiments/run_harmony.sh 0 my_obj_MO011 fb_obj0.30_bg0.18 \
    "--fb_tau 0.35 --fb_mode global --c_ratio 0.18 --c_ratio_obj 0.30" style/Monet/*.png
  ```

- 多張 GPU 可以平行跑：把不同的 job 檔或 regex 分給不同的 GPU，各開一個終端機。

---

## 3. `experiments/` 檔案說明

### 核心

| 檔案 | 用途 |
|---|---|
| `fallback_pipeline.py` | `FallbackStyleGallery`，繼承原本的 `StyleGallery`：(1) `configure_fallback()`：低相似度區域改用 global 或 weak style loss；(2) `configure_region_content()`：mask 內外使用不同的 content 權重（兩個權重相同時等於原方法） |
| `run_match_test.py` | 主要的 inference 腳本，流程和 `demo.py` 相同，另外輸出配對資訊並支援以上所有參數。配對階段包在 `torch.no_grad()` 裡，避免 20 張以上 style 圖時 OOM |

### 批次執行

| 檔案 | 用途 |
|---|---|
| `run_jobs.sh` | 讀 job 檔（每行：`名稱 content style...`）批次執行。`bash experiments/run_jobs.sh <gpu> <jobfile> [out_root] [filter]`，可用環境變數 `EXTRA_ARGS` / `NAME_SUFFIX` 加參數 |
| `jobs_*.txt` | job 清單：`jobs_cn_ab`（建築配人等硬配對）、`jobs_lineart`（線稿）、`jobs_model`（人像照）、`jobs_fallback`（fallback 評估用的硬配對 case） |
| `run_match_test.sh` | 第一個實驗：content 0004、0005 × PixelArt 子集或全部 |
| `run_fallback.sh` | 對 `jobs_fallback.txt` 的每個 case 跑 base、global、weak 三種 → `outputs/fallback/` |

### 分析與評估

| 檔案 | 用途 |
|---|---|
| `score_distribution.py` | 收集所有 cluster 的配對分數，依實驗設計標記「有對應物 / 硬配對」，畫分布圖並計算 AUROC 和最佳門檻 |
| `eval_fallback.py` | base vs fallback 的量化指標 → `metrics.csv` 和成對差異 Δ |
| `vis_fallback.py` | 單一 case 的 base vs global 詳細對照圖（fallback 區域、差異熱圖、放大圖、錯配來源） |

### Painterly harmonization

| 檔案 | 用途 |
|---|---|
| `whitebg_to_alpha.py` | 白底商品照 → 真正的去背 PNG。從邊界 flood fill 近白色像素，把手和腿之間的封閉白色區域也去掉 |
| `make_composite.py` | 把去背物件貼到畫上，輸出 `content/harmony/<name>{,_mask,_bg,_alpha}.png`（512×512）。`--scale/--x/--y` 控制大小和位置 |
| `run_harmony.sh` | 單次 harmonization：帶 mask 跑 StyleGallery，再執行 paste_back → `outputs/harmony/<name>__<tag>/` |
| `paste_back.py` | 只保留風格化後的物件（alpha 外擴 6px、羽化 4px），背景還原成原畫 |
| `run_harmony_all.sh` | 重現 README 表格的全部 harmonization run（15 組 × 4 種設定，加上 6 組 × 3 種 fallback 設定） |
| `eval_harmony.py` | 計算 obj_lpips 和 obj_gram，並輸出每組的對照圖 `<name>_variants.png` |
| `harmony_table.py` | 產生量化總表 → `outputs/harmony/harmony_table.md` |
| `harmony_overview.py` | 多組合成的總覽圖。可用環境變數 `HCOLS` 指定要放哪些欄位 |

### RAG

`run_rag.sh` 是最終方法的執行入口，其餘程式在 `rag/`，說明見 [experiments/rag/README.md](experiments/rag/README.md)，結果見 [experiments/rag/RESULTS.md](experiments/rag/RESULTS.md)。

其他資料夾：
- `generator/`：Reference Generator。
- `clustering/`：語意分群。
- `objects/`：去背後的物件。
- `content/harmony/`：15 組合成圖和 mask。
- `content/trans_*.png`：原始物件照片。

---

## 4. 結果摘要

完整的圖在 [`docs/figures/`](docs/figures)，完整的 harmonization 數據在 [`docs/harmony_table.md`](docs/harmony_table.md)。

### 4.1 硬配對與分數分布

- **現象**：content 中沒有對應語意的區域（例如天空、人物配上只有建築的 gallery），會被硬配到錯的 style 區域。
- **分數差異**：硬配對的分數約 0.12–0.36，有對應物的約 0.38–0.92。
- **可偵測性**：AUROC = 0.995，最佳門檻約 0.375，所以**配對分數本身就能偵測配錯**。
- **例外**：分群失敗時，高分也可能是錯的配對（例如方格紙背景的線稿）。

![](docs/figures/03_score_distribution.png)

### 4.2 Fallback（10 個有 base / global / weak 三種結果的硬配對 case，相對於 base 的成對差異）

| 模式 | content_lpips ↓ | content_ssim ↑ | style_gram ↓ | reg_src_dist ↑ |
|---|---|---|---|---|
| global | −0.012（7/10 變好） | +0.012（5/10） | −0.37（6/10） | **+3.5（9/10）** |
| weak (w=0.3) | −0.352（10/10） | +0.116（10/10） | **+2.07（0/10）** | +16.5（10/10） |

- **global**：錯配區域明顯不再帶有錯誤來源的顏色（reg_src_dist 變大），content 保留程度不變，屬於雜訊範圍。
- **weak**：等於關掉風格化，不建議使用。
- **雜訊參考**：同設定重跑一次，content_lpips 約 ±0.05，reg_src_dist 約 ±1。

### 4.3 Painterly harmonization（15 組物件 × 畫作）

依物件的配對分數分組，取平均（obj_lpips ↓ / obj_gram ↓）：

| 組別 | n | 原方法 c0.26 | c0.18 | obj0.30 | obj0.40 |
|---|---|---|---|---|---|
| 有對應物（match ≥ 0.44） | 8 | .335 / 8.48 | .477 / 6.95 | **.290 / 8.81** | .205 / 11.09 |
| 硬配對（match < 0.37） | 7 | .424 / 5.34 | .615 / 4.83 | .452 / 5.56 | **.266 / 6.57** |

Fallback 開 vs 關（6 組有觸發 fallback 的合成圖）：

| | c0.26 | obj0.30 | obj0.40 |
|---|---|---|---|
| 平均 Δ obj_lpips（負 = 物件保留更好） | −0.074（5/6） | **−0.155（6/6）** | −0.024（6/6） |
| 平均 Δ obj_gram | +0.94 | +0.53 | +0.62 |

- **硬配對時**：物件會配到畫作自己的背景，被畫成背景（例如雞變成草地）。開 fallback 加上 obj0.30 能救回物件。
- **例外**：kettle_R004 在 fallback + c0.26 時物件被抹掉，因為 gallery 只有 6 張畫，global style 幾乎全是花和背景色。
- **建議設定**：`--fb_tau 0.35 --fb_mode global --c_ratio 0.18 --c_ratio_obj 0.30`。

![](docs/figures/10_harmony_fallback.png)

### 指標定義

| 指標 | 定義 | 方向 |
|---|---|---|
| match | 物件 cluster 對最佳 style 區域的相似度：0.25·Transformer cos + 1.0·DINOv2 cos + 0.125·外接圓 IoU。背景配到自己的畫時 > 1 | 越大越好（有真正的對應物） |
| obj_lpips | 物件 mask 內，結果和合成圖之間的 LPIPS-VGG | 越小越好（物件身分保留） |
| obj_gram | 物件區域和整張背景畫之間的 VGG16 Gram 距離 | 越小越像畫。物件被背景吃掉時也會變小，要搭配 obj_lpips 一起看 |
| content_lpips / content_ssim | 整張結果和 content 的比較 | lpips 越小越好、ssim 越大越好 |
| style_gram | 結果和 gallery 平均 Gram 的距離 | 越小越好 |
| reg_src_dist | 錯配區域和「錯配來源區域」的 Lab 色彩統計距離 | 越大越好（越不像錯的來源） |

### `docs/figures/` 圖表索引

| 圖 | 內容 |
|---|---|
| 01, 02 | 硬配對案例：PixelArt；中國風、抽象畫配建築和人物 |
| 03 | 配對分數分布（有對應物 vs 硬配對） |
| 04, 05 | fallback base / global / weak 總覽；model_2 × Romanticism 的詳細對照 |
| 06 | 線稿上色（瓶頸是分群依線條密度而非語意） |
| 07 | 人像照轉 OilPainting / LineDrawing |
| 08, 09 | harmonization 15 組 × 4 種 c_ratio 設定 |
| 10 | harmonization 的 fallback 開 vs 關 |

---

## 5. 已知限制

- 每張圖約需 1.5–2.5 分鐘（RTX 3090 / 4090，150 步優化），無法即時處理。
- 配對分數高不代表結果好：例如 apple_PR004 配到黑色為主的鳳梨區域，蘋果被塗黑。
- 線稿上色受限於 K-means 分群，特徵反映的是線條密度而非語意。
- 數據都只跑一個 seed，差距小於雜訊（約 ±0.05 lpips）的結果不應解讀為差異。

## Credits

- 原方法：Boyu He et al., *StyleGallery: Training-free and Semantic-aware Personalized Style Transfer from Arbitrary Image References*, CVPR 2026。[Code](https://github.com/iiiiiiiword/StyleGallery)
- 使用的預訓練模型：Stable Diffusion 1.5、DINOv2、Depth-Anything V2、LPIPS。
- RAG、Generator 和語意分群另外使用：CLIP ViT-L/14、SDXL、IP-Adapter（InstantStyle）、ControlNet Canny、Qwen3-VL-2B、Grounding DINO、Segment Anything。
